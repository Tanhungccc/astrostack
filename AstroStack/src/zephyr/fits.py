r"""Minimal FITS plumbing for the standalone engine.

Only what ZEPHYR needs to run on real files, and nothing from ``astrostack``:
discovery, one-plane reads, a research-grade phase-correlation registrar, and
a master writer that stamps the provenance the acceptance tests read.  Stamping
provenance is not decoration — card 39/48 taught this repo that an engine
without a header contract cannot be audited after the fact.
"""

from __future__ import annotations

from pathlib import Path
import math

import numpy as np

from zephyr.types import ZephyrError, ZephyrConfig, ZephyrResult

__all__ = ["discover_lights", "read_frame", "estimate_shifts", "write_master",
           "SATURATION_KEYS"]

_SUFFIXES = (".fit", ".fits", ".fts")
#: Keys that tell where the detector stops being linear (same set the repo's
#: ``fits_io.integer_saturation_limit`` uses, re-derived here to stay isolated).
SATURATION_KEYS = ("SATURATE", "MAXLIN", "HIERARCH MAXPixelValue")


def discover_lights(target: str | Path) -> list[Path]:
    """Sorted light files from a directory or a glob pattern."""
    text = str(target)
    if any(ch in text for ch in "*?["):
        paths = [Path(p) for p in sorted(_glob(text))]
    else:
        root = Path(target)
        if not root.exists():
            raise ZephyrError(f"path does not exist: {root}")
        if root.is_file():
            paths = [root]
        else:
            paths = sorted(p for p in root.iterdir()
                           if p.suffix.lower() in _SUFFIXES and p.is_file())
    return [p for p in paths if p.suffix.lower() in _SUFFIXES]


def _glob(pattern: str):
    import glob as _g

    return [p for p in _g.glob(pattern, recursive=True) if Path(p).is_file()]


def _primary(fits):
    for hdu in fits:
        if hdu.data is not None:
            return hdu
    return fits[0]


def read_frame(path: str | Path) -> tuple[np.ndarray, dict]:
    """Return ``(plane float64, header subset)`` for one light frame.

    Multi-extension files use the first HDU with data; 3-D files are returned
    as-is so :func:`zephyr.cli.cmd_stack` can refuse them loudly instead of
    silently taking channel 0.
    """
    from astropy.io import fits

    p = Path(path)
    if not p.exists():
        raise ZephyrError(f"frame not found: {p}")
    try:
        with fits.open(p, memmap=False) as hdul:
            hdu = _primary(hdul)
            if hdu.data is None:
                raise ZephyrError(f"{p} has no image data")
            data = np.array(hdu.data, dtype=np.float64)
            hdr = {k: hdu.header.get(k) for k in
                   ("EXPTIME", "INTERVAL", "NIGHT", "DATE-OBS", "FILTER",
                    "BAYERPAT", "XBAYROFF", "YBAYROFF", "GAIN", "EGAIN",
                    *SATURATION_KEYS)}
            hdr["__file__"] = p.name
            hdr["__naxis__"] = list(data.shape)
    except ZephyrError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced as a domain error
        raise ZephyrError(f"cannot read {p} as an image: {exc}") from exc
    return data, hdr


def gamma_shot_from_headers(headers: list) -> float | None:
    r"""Camera gain -> the shot-noise coefficient ``gamma_shot`` [1/ADU].

    For a sensor calibrated in e-/ADU the shot variance of an ADU measurement
    is ``signal / gain``, so the fractional coefficient of the noise variance
    is ``gamma_shot = 1/gain`` (R4: on emission-line sky the read-noise-only
    model ``gamma_shot = 0`` under-explains the bright-background variance and
    the pilot gate then rejects ~37 % of genuinely flat pixels).

    Returns ``None`` when no frame carries a gain — the caller keeps the
    documented ``gamma_shot = 0`` model.  Raises on garbage or **mixed**
    cameras: silently picking one gain for a heterogeneous set is a
    wrong-answer path, not a default.
    """
    gains: list[float] = []
    for h in headers:
        raw = h.get("GAIN") if h.get("GAIN") is not None else h.get("EGAIN")
        if raw is None:
            continue
        try:
            g = float(raw)
        except (TypeError, ValueError):
            raise ZephyrError(f"non-numeric camera gain {raw!r}")
        if not math.isfinite(g) or g <= 0.0:
            raise ZephyrError(f"camera gain must be finite and > 0, got {g!r}")
        gains.append(g)
    if not gains:
        return None
    if max(gains) - min(gains) > 1e-6 * max(gains):
        raise ZephyrError(
            f"frames carry mixed camera gains {sorted(set(gains))} — refuse to "
            "pick one"
        )
    return 1.0 / gains[0]


def estimate_shifts(planes, max_dim: int = 1024) -> list[tuple[float, float]]:
    r"""Research registrar: phase correlation of each frame against frame 0.

    Cross-power spectrum ``P = F1 conj(F0)/|F1 conj(F0)|`` (a whitened
    cross-correlation, so the peak is sharp even on a star-poor field), peak +
    a 3-point parabolic refinement in each axis for sub-pixel position.  This
    is **not** the production path: it has no star-support arbitration, so a
    rotation, a large dither or a focus change can hand it a wrong peak with no
    complaint — the repo measured exactly that failure family in card 48
    (15/16 pairs returning ``(0,0)`` at 2-5 min baselines).  It is here so
    ``zephyr stack --shifts auto`` can be run on a bench set, and it prints its
    own caveat.

    **Contract (the one convention end-to-end):** returns the displacement to
    APPLY to each frame so it registers onto frame 0 — exactly what
    ``zephyr_stack``/``--shifts`` consume.  It is the NEGATION of the measured
    content displacement: content that moved +d needs a warp of -d.  A first
    version returned the raw content displacement and ``--shifts auto`` then
    warped every frame the wrong way, smearing real stacks by twice the dither
    (measured on Helix LP 20 frames: 9 stars vs Siril's 342 — pinned by
    ``test_estimate_shifts_returns_applied_displacement``).

    Accuracy on sub-pixel dithers of a static field: ~0.05-0.1 px.
    """
    if not planes:
        raise ZephyrError("no planes to register")
    ref = _downsample(np.asarray(planes[0], dtype=np.float64), max_dim)
    fref = np.fft.fft2(ref - ref.mean())
    out: list[tuple[float, float]] = []
    for i, plane in enumerate(planes):
        a = _downsample(np.asarray(plane, dtype=np.float64), max_dim)
        fa = np.fft.fft2(a - a.mean())
        cp = fa * np.conj(fref)
        mag = np.abs(cp)
        cpw = np.where(mag > 0, cp / np.maximum(mag, 1e-30), 0.0)
        corr = np.fft.ifft2(cpw).real
        iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
        # Sub-pixel refinement on the UNWHITENED correlation: whitening
        # flattens the peak (it is what sharpens the integer argmax), which
        # biases a 3-point parabola; the raw peak is smooth and parabolic-safe
        # (audit M5 second round: whitened refinement still read 0.245 px for a
        # true 0.35 px shift; raw reads it to < 0.05 px).
        corr_raw = np.fft.ifft2(fa * np.conj(fref)).real
        dy = _parabolic(corr_raw, iy, 0)
        dx = _parabolic(corr_raw, ix, 1)
        factor = (np.asarray(planes[0]).shape[0] / ref.shape[0],
                  np.asarray(planes[0]).shape[1] / ref.shape[1])
        sy = (dy if dy <= ref.shape[0] / 2 else dy - ref.shape[0]) * factor[0]
        sx = (dx if dx <= ref.shape[1] / 2 else dx - ref.shape[1]) * factor[1]
        # contract: applied displacement = -(content displacement)
        out.append((float(-sx), float(-sy)))
    return out


def _downsample(a: np.ndarray, max_dim: int) -> np.ndarray:
    if max(a.shape) <= max_dim:
        return a
    fy = max(1, int(np.ceil(a.shape[0] / max_dim)))
    fx = max(1, int(np.ceil(a.shape[1] / max_dim)))
    h = (a.shape[0] // fy) * fy
    w = (a.shape[1] // fx) * fx
    return a[:h, :w].reshape(h // fy, fy, w // fx, fx).mean(axis=(1, 3))


def _parabolic(corr: np.ndarray, idx: int, axis: int) -> float:
    """3-point parabolic refinement of the correlation peak along ``axis``.

    Audit M5: the first version averaged the refinement coefficient over the
    whole perpendicular line instead of reading the peak COLUMN/ROW, biasing
    every sub-pixel shift (measured up to 0.58 px error against the 0.05-0.1 px
    the docstring promised).
    """
    n = corr.shape[axis]
    lo = (idx - 1) % n
    hi = (idx + 1) % n
    if axis == 0:
        col = np.argmax(corr[idx])
        a0, a1, a2 = float(corr[lo, col]), float(corr[idx, col]), float(corr[hi, col])
    else:
        row = np.argmax(corr[:, idx])
        a0, a1, a2 = float(corr[row, lo]), float(corr[row, idx]), float(corr[row, hi])
    denom = a0 - 2.0 * a1 + a2
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return float(idx)
    return float(idx + 0.5 * (a0 - a2) / denom)


def write_master(path, image, *, weight, params: ZephyrConfig,
                 res: ZephyrResult, headers, shifts, elapsed_s: float,
                 bitpix: int = 32) -> None:
    """Write the master (+ ``.wt.fits``) with the full ZEPHYR provenance."""
    from astropy.io import fits

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    if bitpix == 16:
        if not np.all(np.isfinite(arr)):
            raise ZephyrError(
                "bitpix=16 cannot represent NaN (audit N11): the unsigned path "
                "used to conflate NaN, +inf and negatives into 0 and a bogus "
                "ZEPHISCL. Write bitpix=32 to keep NaN a state."
            )
        finite = np.isfinite(arr)
        hi = float(np.max(arr)) if finite.any() else 1.0
        arr16 = np.where(finite, np.clip(arr / max(hi, 1e-9) * 65535.0, 0, 65535),
                         0).astype(np.uint16)
        data = arr16
        scale_kw = {"ZEPHISCL": (hi, "full-scale ADU before uint16")}
    else:
        data = arr
        scale_kw = {}
    hdul = fits.HDUList([fits.PrimaryHDU(data)])
    h = hdul[0].header
    exptimes = [float(x.get("EXPTIME") or x.get("INTERVAL") or 0.0) for x in headers]
    h["ENGINE"] = ("ZEPHYR", "reconstruction engine (standalone)")
    h["ZKERN"] = ("FV-WENO6-SYM", "stage-1 kernel: symmetric 6th-order FV flux")
    h["ZCOMBINE"] = ("ADAPTIVE-DRIZZLE", "stage-2: exact-area square drop")
    h["NSTACK"] = (len(headers), "frames input")
    h["ZEXPTIME"] = (float(np.nansum(exptimes)), "total exposure s")
    h["ZSCALE"] = (float(params.scale), "drizzle output scale S (out/in)")
    h["ZPIXFRA"] = (str([round(x, 4) for x in res.pixfrac]), "adaptive pixfrac per channel")
    h["ZNOISER"] = (str([round(x, 4) for x in res.noise_correlation_r]),
                    "Fruchter&Hook 2002 eq.11 noise correlation R")
    h["ZENTROPY"] = (round(res.dither_entropy, 4), "phase entropy of the dither")
    h["ZGATE"] = (bool(res.stats.get("blot_gate", False)), "derivative-aware Blot gate")
    h["ZCLAMPED"] = (int(res.n_clamped), "samples winsorized to the Blot bound")
    h["ZREJECT"] = (int(res.n_rejected), "samples zero-weighted (CR / hot)")
    h["ZFNORM"] = (str(res.stats.get("frame_norm", "none")),
                   "per-frame normalization class before stacking")
    _eq = res.stats.get("eq_gains")
    if _eq is not None and any(abs(float(g) - 1.0) > 1e-12 for g in _eq):
        h["ZEQGAIN"] = (str([round(float(g), 6) for g in _eq]),
                        "grey-field channel gains (grey_field_equalize)")
    h["ZGAMMA"] = (float(res.stats.get("gamma_shot", 0.0)),
                   "shot term gamma=1/gain [1/ADU]; 0 = read-noise-only")
    if res.stats.get("aperture_correction") is not None:
        h["ZAPCORR"] = (float(res.stats["aperture_correction"]),
                        "aperture correction at ZAPCRAD (phot_aperture_correction)")
        h["ZAPCRAD"] = (float(res.stats.get("apcor_radius", 0.0)),
                        "aperture correction radius [output px]")
    h["ZUNITS"] = (params.units, "counts = flux conserving, cps = surface brightness")
    h["ZCFA"] = (str(params.cfa or "MONO"), "channel routing basis")
    h["ZNANFRAC"] = (float(res.stats.get("nan_fraction", 0.0)), "uncovered fraction")
    h["ZELAPSED"] = (round(float(elapsed_s), 3), "seconds in stage 2")
    h["ZPROVEXT"] = (True, "per-frame shifts live in <name>.frames.fits")
    for k, v in scale_kw.items():
        h[k] = v
    h.add_comment("ZEPHYR: no negative kernel weight exists in stage 1 or 2,")
    h.add_comment("so ringing is absent by construction, not clamped away.")
    hdul.writeto(p, overwrite=True)

    wpath = p.with_suffix(p.suffix + ".wt.fits") if p.suffix else Path(str(p) + ".wt.fits")
    fits.PrimaryHDU(np.asarray(weight, dtype=np.float32)).writeto(wpath, overwrite=True)

    # Per-frame provenance goes in a table extension, not in 200 HIERARCH
    # cards: a 987-frame Helix sequence would otherwise blow the 3600-byte
    # header block, and an auditable engine that cannot write its audit trail
    # is not auditable (card 39/48 lesson, restated for scale).
    names = np.array([str(hd.get("__file__", ""))[:68] for hd in headers], dtype="U68")
    cols = fits.ColDefs([
        fits.Column(name="FRAME", format="68A", array=names),
        fits.Column(name="DX", format="D", array=np.array([s[0] for s in shifts])),
        fits.Column(name="DY", format="D", array=np.array([s[1] for s in shifts])),
        fits.Column(name="EXPTIME", format="D",
                    array=np.array([float(hd.get("EXPTIME") or hd.get("INTERVAL") or 0.0)
                                    for hd in headers])),
    ])
    tbpath = p.with_suffix(p.suffix + ".frames.fits") if p.suffix else Path(str(p) + ".frames.fits")
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(
        tbpath, overwrite=True)
