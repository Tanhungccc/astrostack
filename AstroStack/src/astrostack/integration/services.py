"""File-level post-stack services (AP-4 M3b · card 57).

The RAM pipeline (``IntegratedPipeline.process``) applied the narrowband
palette, colour calibration, RL deconvolution and deblending to the in-memory
stack and exported previews from it; M3a moved the autonomous door onto
``pilot.run`` → ``stack_fits``, which writes only the linear master, so those
services were lost there (card 51 §1, recorded as ``NOT APPLIED``).  This
module lifts them onto the master FITS file so every door composes the same
two stages: **plan → gated engine → services**.

Rules the chain obeys (card 57):

* one algorithm, one implementation — palette/colour/RL/deblend call the same
  libraries the RAM path calls (``narrowband.map_planes``,
  ``color_calib.color_calibrate``, ``pipeline.improved_rl_deconvolution``,
  ``deblending.pais``); the colour-gain guard here is the one the RAM path
  used to hold inline; ``run_auto_finish`` is ``IntegratedPipeline._auto_finish``
  extracted verbatim (the method delegates here);
* the master is written back **atomically** (tmp + ``os.replace``; S32) and
  only when pixels changed; side files keep their historical names
  (``<stem>_sources.fits``, ``<stem>_finish.fits``) and the master keeps its
  provenance header plus ``PALETTE``/``RLITER``/``RLPSF``/``DEBLND``/
  ``SERVICES`` cards;
* layout: ``stack_fits`` masters are channels-first ``(3, H, W)``; the array
  services run on channels-last ``(H, W, 3)`` — the layout the shared
  libraries were written against — and the master is converted back on write.
  Mono (2-D) masters pass through; a colour-only service requested on a mono
  master is skipped **loudly** (a notice in the report and on stderr), never
  silently misapplied.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from astrostack.errors import StackError
from astrostack.fits_io import open_fits

logger = logging.getLogger(__name__)

PALETTES = ("SHO", "HOO", "FORAXX")


@dataclass(frozen=True)
class ServiceOptions:
    """What the caller wants done to the master after the stack (card 57 §2).

    Field semantics mirror the ``ProcessingConfig`` fields the RAM path used,
    so a door can translate its flags one-to-one.
    """

    local_bayes: bool = False                # card 61 denoise (analytic, GPU/CPU)
    local_bayes_device: str = "auto"         # auto / gpu / cpu
    local_bayes_strict: bool = True          # True: a failed precondition raises;
    #                                          False (autonomous door): loud named skip
    palette: Optional[str] = None            # SHO / HOO / FORAXX; None = no mapping
    color_calibrate: bool = False            # bg neutralisation + star white balance
    rl_iters: Optional[int] = None           # None = off; Richardson-Lucy 1..200
    rl_psf_size: int = 15                    # RL Gaussian PSF size (odd, 3..61)
    deblend: bool = False                    # PAIS watershed + <stem>_sources.fits
    deblend_min_distance: int = 5            # watershed marker separation (px)
    auto_finish: bool = False                # BE -> WB -> SCNR -> denoise -> <stem>_finish.fits
    finish_crop: bool = True                 # card 148: crop the <100%-coverage dither border first
    finish_chroma_denoise: bool = True       # card 149: mid-scale chroma denoise
    finish_bg_model: str = "tiled"            # card 151: BE model
    finish_bg_tile: int = 256                # >=256 px preserves extended OIII/nebula cores vs 64px tile
    finish_scnr: float = 0.6
    finish_denoiser: str = "alcyone"         # "alcyone" / "auto" / "onnx" / "nlmeans"
    finish_denoise_luma: bool = True
    finish_chroma_flatten: bool = True
    export_format: str = "none"              # none / jpg / png / tiff / both / fits
    export_saturation_boost: float = 1.15
    nafnet_starless: bool = False          # AP-36c.1: NAFNet v3c.1 Dual-Range starless + Exact Unscreen
    export_starless: bool = False          # AP-14: also write _starless companion file
    nafnet_use_gpu: bool = True            # GPU preference forwarded to NAFNet ONNX Runtime
    scene_regime_auto: bool = False        # AP-40: auto-route NAFNet/HDR/DeepStretch when unpinned
    nafnet_starless_pinned: bool = False   # AP-40: user pin on nafnet_starless (never override)
    spatial_deconv: bool = False           # AP-41: spatially-varying PSF field OLA deconvolution
    spatial_deconv_pinned: bool = False    # AP-41: user pin on spatial_deconv (never override)
    spatial_deconv_use_gpu: bool = True    # AP-41b: batched CuPy GPU acceleration when available
    scene_regime_info: Optional[dict[str, Any]] = None  # optional infer_regime dict (Chronos D4)


@dataclass(frozen=True)
class ServiceResult:
    """What actually ran — decided ≠ applied (S31), so say what ran."""

    master: Path
    local_bayes: Optional[dict] = None
    palette: Optional[str] = None
    color_cal: Optional[dict] = None
    rl: Optional[dict] = None
    deblend: Optional[dict] = None
    finish_path: Optional[Path] = None
    export_paths: tuple[Path, ...] = ()
    warnings: tuple[str, ...] = ()
    #: card 160: wall split of the post-stack services (local_bayes /
    #: auto_finish / exports) -- the phase-2 input.
    phase_wall_s: Any = None
    starless_export_paths: tuple[Path, ...] = ()
    scene_classification: Optional[dict] = None
    nafnet_applied: bool = False
    spatial_deconv: Optional[dict] = None
    spatial_deconv_applied: bool = False

    def as_dict(self) -> dict:
        out = {
            "local_bayes": self.local_bayes,
            "palette": self.palette,
            "color_cal": self.color_cal,
            "rl": self.rl,
            "deblend": self.deblend,
            "finish_path": str(self.finish_path) if self.finish_path else None,
            "export_paths": [str(p) for p in self.export_paths],
            "starless_export_paths": [str(p) for p in self.starless_export_paths],
            "warnings": list(self.warnings),
        }
        if self.scene_classification is not None:
            out["scene_classification"] = dict(self.scene_classification)
        if self.spatial_deconv is not None:
            out["spatial_deconv"] = dict(self.spatial_deconv)
        return out


# ── shared array services (the RAM path calls these too) ─────────────────────


def apply_palette(arr: np.ndarray, palette: str) -> np.ndarray:
    """Scientific false-colour mapping — the one ``narrowband.map_planes``."""
    from astrostack.narrowband import map_planes

    return map_planes(np.asarray(arr, dtype=np.float32), palette)


def _finite_fill(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace non-finite pixels by the finite median for MEASUREMENT inputs.

    Real tiled-engine masters carry NaN where no input frame covered the
    pixel (AGENTS: "treat NaN as a state, not a value").  Estimators that
    reduce the whole array (medians, global stats) silently return NaN
    there, so measurement passes see a filled copy — pixel passes keep the
    state (see :func:`apply_rl`).
    """
    work = np.asarray(arr, dtype=np.float32)
    bad = ~np.isfinite(work)
    if not bad.any():
        return work, bad
    finite = work[~bad]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.where(bad, fill, work).astype(np.float32), bad


def guarded_color_calibrate(arr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Colour calibration with the RAM path's never-invent-signal guard.

    Background neutralisation + star white balance
    (``color_calib.color_calibrate``).  Gains must be finite and inside
    (0.25, 4); a broken fit falls back to the neutralised stack and says so —
    exactly the guard ``pipeline.process`` held inline before card 57 moved it
    here so both paths share one copy.  ``arr`` is channels-last (H, W, 3).
    Non-finite pixels are a coverage state: they are filled for the
    estimation and restored afterwards, never invented (card 57 §2).
    """
    from astrostack.color_calib import (
        color_calibrate,
        flatten_chromatic_sky,
        neutralize_background,
    )

    work, bad = _finite_fill(np.asarray(arr, dtype=np.float32))

    def _restore(out):
        out = np.asarray(out, dtype=np.float32)
        return np.where(bad, np.nan, out).astype(np.float32) if bad.any() else out

    # AP-18b (card 71): per-channel 2-D sky-flat FIRST (multiplicative —
    # vignetting multiplies the whole signal), then the global calibration.
    flat, sky_info = flatten_chromatic_sky(work)
    cal = color_calibrate(flat)
    gains = np.asarray(cal.white_balance_gains, dtype=np.float64)
    ok = (
        np.all(np.isfinite(gains))
        and float(np.min(gains)) > 0.25
        and float(np.max(gains)) < 4.0
        and np.all(np.isfinite(cal.rgb))
    )
    if ok:
        info = {
            "background": [float(v) for v in cal.background_per_channel],
            "gains": [float(v) for v in cal.white_balance_gains],
            "n_stars_used": int(cal.n_stars_used),
            "chroma_sky": sky_info,
            "applied": True,
        }
        return _restore(cal.rgb), info
    neutral, _ped = neutralize_background(flat)
    info = {
        "gains": [float(v) for v in gains],
        "chroma_sky": sky_info,
        "applied": False,
        "fallback": "gains out of range; kept neutralised stack",
    }
    return _restore(neutral), info


def apply_rl(
    arr: np.ndarray, iterations: int, psf_size: int
) -> tuple[np.ndarray, Optional[dict], Optional[str]]:
    """Richardson-Lucy (TV-damped) with a NaN-state-aware finite guard.

    Returns (image, info, warning).  The RAM path's guard reverted on ANY
    non-finite output, but real tiled masters carry NaN coverage borders
    ("treat NaN as a state, not a value") — reverting on those would make
    the service dead on every real master.  The guard now fires only when
    NEW non-finiteness appears where the input was finite; a NaN border
    pixel stays NaN (nothing was there to deconvolve).
    """
    from astrostack.integration.pipeline import improved_rl_deconvolution

    src = np.asarray(arr, dtype=np.float32)
    improved, used = improved_rl_deconvolution(
        src,
        iterations=int(iterations),
        psf_size=int(psf_size),
    )
    bad = ~np.isfinite(improved) & np.isfinite(src)
    if not bad.any():
        return improved, {
            "requested": int(iterations),
            "iterations_used": int(used),
            "psf_size": int(psf_size),
        }, None
    return arr, None, (
        "RL deconvolution produced non-finite output; kept the original stack"
    )


def apply_deblend(
    arr: np.ndarray, min_distance: int, sources_path: Optional[Path] = None
) -> Optional[dict]:
    """PAIS watershed deblending — segmentation only, never edits ``arr``.

    Writes the label image to ``sources_path`` (``<stem>_sources.fits``) with
    the RAM path's ``DEBLND``/``NDBSRC`` cards.  Returns the info dict the
    RAM path put in its result metadata, or None when no source segmented.
    """
    from astrostack.deblending.pais import (
        partial_attribution_masks,
        watershed_deblend,
    )

    work, _bad = _finite_fill(np.asarray(arr, dtype=np.float32))
    lum = work[..., 1] if work.ndim == 3 else work
    seg = watershed_deblend(lum, min_distance=max(1, int(min_distance)))
    labels, _ = np.unique(seg, return_counts=True)
    src_labels = labels[labels != 0]
    # Full per-source attribution masks are h*w*n_sources; cap the source
    # count used for the (expensive) mask pass (same cap as the RAM path).
    max_attr_sources = 24
    sources = []
    for lab in src_labels[:max_attr_sources]:
        ys, xs = np.nonzero(seg == lab)
        if ys.size:
            sources.append(
                (int(round(float(ys.mean()))), int(round(float(xs.mean()))))
            )
    max_attr = 0.0
    if sources:
        _, masks = partial_attribution_masks(lum, sources, n_nearest=3)
        max_attr = float(masks.max(axis=-1).mean())
    info = {
        "sources": int(len(src_labels)),
        "pixels_labeled": int(np.count_nonzero(seg)),
        "max_attribution": float(max_attr),
    }
    if sources_path is not None:
        from astropy.io import fits

        hdu = fits.PrimaryHDU(data=seg.astype(np.int32))
        hdu.header["DEBLND"] = (1, "PAIS watershed deblending")
        hdu.header["NDBSRC"] = (
            int(len(src_labels)), "number of deblended sources",
        )
        hdu.writeto(sources_path, overwrite=True)
    return info


# ── auto-finish: extracted verbatim from IntegratedPipeline._auto_finish ─────


def stamp_noise_provenance(header, data, *, stage: str) -> None:
    """Refresh ``NOISE1..3`` on THIS data and say where they were measured.

    Card 143 (user audit 2026-11-24): ``NOISE*`` describes the DATA, and every
    stage after the background extraction changes the data (NLM / guided /
    SCNR / neutralize) — stale values from an earlier stage LIE about the
    pixels in the file.  One implementation, called by the product's finish
    write AND by the step tooling, so the two can never drift apart again
    (the walk's files once carried the BE numbers under a finish HISTORY).
    """
    import numpy as _np

    try:
        _rs = None
        try:
            from astrostack_core_rs import get_finish_rust
            _rs = get_finish_rust()
        except Exception:
            _rs = None
        planes = (data if (data.ndim == 3 and data.shape[0] == 3)
                  else _np.moveaxis(data, -1, 0) if data.ndim == 3
                  else data[None])
        for c in range(min(3, planes.shape[0])):
            if _rs is not None:
                _m, _sig = _rs.median_mad_f32_rs(
                    _np.ascontiguousarray(planes[c], dtype=_np.float32)
                )
                if _np.isfinite(_m) and _np.isfinite(_sig):
                    header[f"NOISE{c + 1}"] = (
                        float(_sig), f"robust sigma of THIS data at {stage} (card 143)")
            else:
                vals = planes[c][_np.isfinite(planes[c])]
                if vals.size:
                    med = float(_np.median(vals))
                    sig = 1.4826 * float(_np.median(_np.abs(vals - med)))
                    header[f"NOISE{c + 1}"] = (
                        sig, f"robust sigma of THIS data at {stage} (card 143)")
        header["NOISEAT"] = (
            stage, "NOISE* measured on the data in THIS file, not an earlier stage")
    except Exception as exc:
        header["NOISEAT"] = (f"failed ({type(exc).__name__})",
                             "noise refresh failed")


def stamp_chroma_record(header, chroma) -> None:
    """Stamp the chroma-flatten record as SCALAR cards (card 147).

    The user's B7 audit caught a dict string truncated at the 68-char FITS
    card limit — the ch2 (B-G) numbers were lost to a ``str(dict)[:68]``.
    A record that cannot be read is not a record: one card per value.
    """
    if not isinstance(chroma, dict):
        return
    for key, card in (("tiles", "CHRTILES"),
                      ("ch0_rms_before", "CHR0BEF"),
                      ("ch0_rms_after", "CHR0AFT"),
                      ("ch2_rms_before", "CHR2BEF"),
                      ("ch2_rms_after", "CHR2AFT")):
        if key in chroma and isinstance(chroma[key], (int, float)):
            header[card] = (float(chroma[key]),
                            f"chroma flatten {key} (card 147)")


def registration_shifts_from_history(header) -> dict | None:
    """The registration shifts the engine recorded — card 154.

    ``{"dx_px": [min, max], "dy_px": [min, max], "n": n}`` from the ``REG
    nnnn map0/map1`` affine translations (the authoritative transform, in
    pixels).  This is the MEASURED dither: the regime layer used to record
    only the header's DITHERED/DITHER claim ("header-claim:no" on a session
    whose frames jump 78 px), which is exactly the decided-vs-applied
    honesty problem (S31) at the measurement level.
    """
    import re

    pat = re.compile(r"REG (\d+) map([01])=(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)")
    frames: dict[int, dict[int, tuple[float, float, float]]] = {}
    for card in header.get("HISTORY", []):
        m = pat.match(str(card).strip())
        if m:
            frames.setdefault(int(m.group(1)), {})[m.group(2)] = (
                float(m.group(3)), float(m.group(4)), float(m.group(5)))
    full = [tr for tr in frames.values() if "0" in tr and "1" in tr]
    if not full:
        return None
    tx = [tr["0"][2] for tr in full]
    ty = [tr["1"][2] for tr in full]
    return {"dx_px": [round(min(tx), 2), round(max(tx), 2)],
            "dy_px": [round(min(ty), 2), round(max(ty), 2)],
            "n": len(full)}


def _parse_reg_maps_from_history(
    header,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Parse ``REG nnnn map0/map1`` inverse affine transforms from FITS HISTORY."""
    import re

    pat = re.compile(r"REG (\d+) map([01])=(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)")
    frames: dict[int, dict[int, tuple[float, float, float]]] = {}
    for card in header.get("HISTORY", []):
        m = pat.match(str(card).strip())
        if m:
            idx, row = int(m.group(1)), m.group(2)
            frames.setdefault(idx, {})[row] = (
                float(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
            )
    return [
        (tr["0"], tr["1"])
        for tr in frames.values()
        if "0" in tr and "1" in tr
    ]


def coverage_border_from_history(header, shape) -> tuple[int, int, int, int] | None:
    """``(left, right, top, bottom)`` margins where coverage < 100 % (card 148).

    The engine stamps each registered frame's affine map into HISTORY as
    ``REG nnnn map0=a,b,tx`` / ``map1=c,d,ty`` (fixed format). For pure
    translations this is the exact 100 % footprint intersection; for rotated
    frames we shrink to the inner inscribed quad bounds rather than the outer
    bounding box so corner wedges are not left inside the crop.
    """
    import math

    full = _parse_reg_maps_from_history(header)
    if not full:
        return None
    H, W = int(shape[0]), int(shape[1])
    min_x, min_y, max_x, max_y = 0.0, 0.0, float(W), float(H)
    for (a, b, tx), (c, d, ty) in full:
        det = a * d - b * c
        if abs(det) < 1e-12:
            return None
        pts = []
        for (sx, sy) in ((0, 0), (W, 0), (0, H), (W, H)):
            ux, uy = sx - tx, sy - ty
            pts.append(((d * ux - b * uy) / det, (-c * ux + a * uy) / det))
        # pts order: TL(0,0), TR(W,0), BL(0,H), BR(W,H)
        if abs(b) > 1e-6 or abs(c) > 1e-6:
            # Inner inscribed axis-aligned span of the rotated quad
            q_min_x = max(pts[0][0], pts[2][0])
            q_max_x = min(pts[1][0], pts[3][0])
            q_min_y = max(pts[0][1], pts[1][1])
            q_max_y = min(pts[2][1], pts[3][1])
        else:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            q_min_x, q_max_x = min(xs), max(xs)
            q_min_y, q_max_y = min(ys), max(ys)
        min_x, max_x = max(min_x, q_min_x), min(max_x, q_max_x)
        min_y, max_y = max(min_y, q_min_y), min(max_y, q_max_y)
    left = int(max(0, math.ceil(min_x)))
    right = int(max(0, math.ceil(W - max_x)))
    top = int(max(0, math.ceil(min_y)))
    bottom = int(max(0, math.ceil(H - max_y)))
    if left + right >= W or top + bottom >= H:
        return None
    return left, right, top, bottom


def _detect_legacy_edge_trim(
    arr: np.ndarray, *, max_edge_frac: float = 0.15
) -> tuple[int, int, int, int]:
    """Detect partial-coverage / steep chromatic sky-wedge borders on legacy masters.

    Used only when ``CROPTOP/CROPBOT/CROPLEFT/CROPRIGHT`` are absent. Walks in
    ``16 px`` strips inward from each edge (up to ``<= 15%`` of that dimension)
    and trims contiguous strips that show either >18% elevated high-frequency sky
    noise OR an empty-sky chromatic shift >1.15x MAD relative to the inner edge
    anchor (never trimming smooth emission/reflection nebulae whose G rises).
    """
    hwc = np.moveaxis(arr, 0, -1) if (arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3) else arr
    if hwc.ndim != 3 or hwc.shape[-1] != 3:
        return (0, 0, 0, 0)
    H, W, _ = hwc.shape
    if H < 256 or W < 256:
        return (0, 0, 0, 0)

    lum = (
        0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]
    ).astype(np.float32)
    dx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    core_dx = dx[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4]
    core_dx_fin = core_dx[np.isfinite(core_dx)]
    if core_dx_fin.size < 64:
        return (0, 0, 0, 0)
    core_hf = float(np.median(core_dx_fin))
    if core_hf <= 1e-6:
        return (0, 0, 0, 0)
    # Estimate pure star/nebula-free sky noise from bottom 35% of interior G + HF difference MAD
    # so bright extended nebulae (e.g. M45, Helix) never mask real chromatic border wedges.
    hf_sig = max(1.4826 * core_hf / 1.4142135, 1e-6)
    int_g = hwc[H // 6 : 5 * H // 6, W // 6 : 5 * W // 6, 1]
    int_fin = int_g[np.isfinite(int_g)]
    if int_fin.size < 64:
        return (0, 0, 0, 0)
    p35 = float(np.percentile(int_fin, 35.0))
    sky_g_vals = int_fin[int_fin <= p35]
    if sky_g_vals.size < 16:
        sky_g_vals = int_fin
    sky_mad_g = min(
        1.4826 * float(np.median(np.abs(sky_g_vals - np.median(sky_g_vals)))) * 2.2,
        hf_sig * 1.35,
    )
    c_mad_g = max(sky_mad_g, hf_sig, 1e-6)

    def _strip_stats(
        st: np.ndarray, sd: np.ndarray
    ) -> tuple[float, float, float, float]:
        l_s = 0.2126 * st[..., 0] + 0.7152 * st[..., 1] + 0.0722 * st[..., 2]
        fin = np.isfinite(l_s)
        if int(fin.sum()) < 32:
            return (999.0, 0.0, 0.0, 0.0)
        thr = float(np.percentile(l_s[fin], 50.0))
        m = fin & (l_s <= thr)
        hf_r = float(np.median(sd[m]) / core_hf)
        g_m = float(np.median(st[..., 1][m]))
        rg_m = float(np.median(st[..., 0][m] - st[..., 1][m]))
        bg_m = float(np.median(st[..., 2][m] - st[..., 1][m]))
        return (hf_r, g_m, rg_m, bg_m)

    step = 16
    trims: list[int] = []
    for edge in ("left", "right", "top", "bot"):
        dim = W if edge in ("left", "right") else H
        max_px = min(int(float(max_edge_frac) * dim), dim // 4)
        n_steps = max_px // step
        if n_steps < 3:
            trims.append(0)
            continue
        strips_full: list[tuple[float, float, float, float]] = []
        strips_h1: list[tuple[float, float, float, float]] = []
        strips_h2: list[tuple[float, float, float, float]] = []
        for k in range(n_steps + 1):
            off = k * step
            if edge == "top":
                st, sd = hwc[off : off + step], dx[off : off + step]
                mid = st.shape[1] // 2
                s1, d1, s2, d2 = st[:, :mid], sd[:, :mid], st[:, mid:], sd[:, mid:]
            elif edge == "bot":
                st, sd = hwc[H - off - step : H - off], dx[H - off - step : H - off]
                mid = st.shape[1] // 2
                s1, d1, s2, d2 = st[:, :mid], sd[:, :mid], st[:, mid:], sd[:, mid:]
            elif edge == "left":
                st, sd = hwc[:, off : off + step], dx[:, off : off + step]
                mid = st.shape[0] // 2
                s1, d1, s2, d2 = st[:mid, :], sd[:mid, :], st[mid:, :], sd[mid:, :]
            else:
                st, sd = hwc[:, W - off - step : W - off], dx[:, W - off - step : W - off]
                mid = st.shape[0] // 2
                s1, d1, s2, d2 = st[:mid, :], sd[:mid, :], st[mid:, :], sd[mid:, :]
            strips_full.append(_strip_stats(st, sd))
            strips_h1.append(_strip_stats(s1, d1))
            strips_h2.append(_strip_stats(s2, d2))

        trim_k = 0
        for k in range(n_steps):
            bad_any = False
            for arr_s in (strips_full, strips_h1, strips_h2):
                hf_r, g_m, rg_m, bg_m = arr_s[k]
                _, anc_g, anc_rg, anc_bg = arr_s[-1]
                noise_bad = hf_r > 1.18
                g_rise = g_m - anc_g
                flat_sky = (g_rise <= 2.5 * c_mad_g) and (abs(g_rise) <= 3.0 * c_mad_g)
                chroma_jump = max(abs(rg_m - anc_rg), abs(bg_m - anc_bg)) > 0.72 * c_mad_g
                if noise_bad or (flat_sky and chroma_jump):
                    bad_any = True
                    break
            if bad_any:
                trim_k = k + 1
            else:
                break
        trims.append(trim_k * step)
    return trims[0], trims[1], trims[2], trims[3]


def run_auto_finish(
    main_stack: Path,
    shape,
    *,
    finish_scnr: float = 0.6,
    finish_denoiser: str = "auto",
    finish_denoise_luma: bool = True,
    finish_chroma_flatten: bool = True,
    finish_chroma_denoise: bool = True,
    finish_bg_model: str = "tiled",
    finish_bg_tile: int = 256,
    export_saturation_boost: float = 1.15,
    log: Optional[logging.Logger] = None,
    stage_trace=None,
    crop_edges: bool = True,
    source_path: Optional[Path] = None,
) -> Path:
    """One-button post-stack finish: BE → neutralize → SCNR → denoise.

    The main linear FITS is never modified — the finished image is
    written next to it as ``<stem>_finish.fits`` with full provenance
    header plus AUTOFIN cards.  ``source_path`` optionally overrides the
    FITS file read for the finish input (e.g. an unclipped pre-``color_calibrate``
    snapshot when both services are requested) while still writing the
    finish artifact next to ``main_stack``.

    This is ``IntegratedPipeline._auto_finish`` moved here verbatim (card 57)
    so the pilot door and the RAM pipeline share one implementation; the
    method delegates.  Only the parameter plumbing changed
    (``self.config.*`` → keyword arguments, ``self.logger`` → ``log``).
    """
    import atexit
    import shutil as _shutil
    import tempfile

    from astropy.io import fits as _fits

    from astrostack.postprocess import process_background_and_noise
    from astrostack.stretch import background_neutralization, scnr_green

    log = log or logger
    main_stack = Path(main_stack)

    tmp_dir = Path(tempfile.mkdtemp(prefix="astrostack-finish-"))
    try:
        return _run_auto_finish_inner(
            tmp_dir,
            main_stack,
            shape,
            finish_scnr=finish_scnr,
            finish_denoiser=finish_denoiser,
            finish_denoise_luma=finish_denoise_luma,
            finish_chroma_flatten=finish_chroma_flatten,
            finish_chroma_denoise=finish_chroma_denoise,
            finish_bg_model=finish_bg_model,
            finish_bg_tile=finish_bg_tile,
            export_saturation_boost=export_saturation_boost,
            log=log,
            stage_trace=stage_trace,
            crop_edges=crop_edges,
            source_path=source_path,
        )
    finally:
        _shutil.rmtree(tmp_dir, ignore_errors=True)


_LP_FILTER_KEYS = (
    "lp", "l-extreme", "lextreme", "l-enhance", "lenhance",
    "dual", "ha", "oiii", "narrowband", " nb",
)


def _spcc_assets_for_header(header) -> tuple[str | None, str | None, Any]:
    """Locate local SPCC sensor/filter profiles & Siril XP pack when present."""
    data_root = Path(__file__).resolve().parents[3] / "data"
    if not data_root.is_dir():
        data_root = Path("data")
    xp_dir = data_root / "catalogs" / "siril"
    sensor = data_root / "calib" / "spcc_response_bench" / "seestar.json"
    lp_file = data_root / "calib" / "spcc_response_bench" / "seestar_lp.json"
    filt = str(header.get("FILTER", "") or "").lower()
    is_lp = any(k in filt for k in _LP_FILTER_KEYS)
    filter_curves = None
    if is_lp and lp_file.is_file():
        try:
            from astrostack.celestial.calib.synphot import load_curve_json

            filter_curves = load_curve_json(lp_file)
        except Exception:
            filter_curves = None
    return (
        str(xp_dir) if xp_dir.is_dir() else None,
        str(sensor) if sensor.is_file() else None,
        filter_curves,
    )


def _apply_preflat_2d_array(
    arr: np.ndarray, log: logging.Logger
) -> tuple[np.ndarray, bool]:
    """In-memory pre-BE 2-D chromatic sky flattening when per-channel sky medians > 0."""
    from astrostack.color_calib import flatten_chromatic_sky

    arr_f = np.asarray(arr, dtype=np.float32)
    if arr_f.ndim != 3:
        return arr_f, False
    ch_first = arr_f.shape[0] == 3 and arr_f.shape[-1] != 3
    if not ch_first and arr_f.shape[-1] != 3:
        return arr_f, False
    hwc = np.moveaxis(arr_f, 0, -1) if ch_first else arr_f
    work, bad = _finite_fill(hwc)
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None:
        ch_meds = [
            float(_rs.median_mad_f32_rs(np.ascontiguousarray(work[..., c], dtype=np.float32))[0])
            for c in range(3)
        ]
    else:
        ch_meds = [float(np.median(work[..., c])) for c in range(3)]
    if not all(np.isfinite(m) and m > 0.0 for m in ch_meds):
        return arr_f, False
    try:
        flat_hwc, sky_info = flatten_chromatic_sky(work)
        if not np.isfinite(flat_hwc).all():
            return arr_f, False
        if bad.any():
            flat_hwc = np.where(bad, np.nan, flat_hwc).astype(np.float32)
        out_arr = np.moveaxis(flat_hwc, -1, 0) if ch_first else flat_hwc
        log.info("Auto-finish pre-BE Flat2D applied (%s)", sky_info)
        return np.asarray(out_arr, dtype=np.float32), True
    except Exception as exc:
        log.warning("Auto-finish pre-BE Flat2D skipped (%s)", exc)
        return arr_f, False


def _apply_preflat_2d(
    tmp_dir: Path, be_input: Path, log: logging.Logger
) -> tuple[Path, bool]:
    """Cụm A: run 2-D chromatic sky flattening BEFORE BE(tiled) when sky > 0.

    Dividing multiplicative edge colour gradients requires a strictly positive
    sky pedestal before ``BE(tiled)`` subtracts the sky surface (AP-18b /
    Cụm A ``B2_PreFlat2D_BestWB``).  NaN borders stay NaN; mono or
    zero-pedestal inputs skip cleanly without failing the finish chain.
    """
    from astropy.io import fits as _fits

    with open_fits(be_input, memmap=False) as _hd:
        arr = np.asarray(_hd[0].data, dtype=np.float32)
        hdr = _hd[0].header.copy()
    out_arr, applied = _apply_preflat_2d_array(arr, log)
    if not applied:
        return be_input, False
    preflat_path = tmp_dir / "preflat.fits"
    _fits.PrimaryHDU(
        np.asarray(out_arr, dtype=np.float32), header=hdr
    ).writeto(preflat_path, overwrite=True)
    return preflat_path, True


def _resolve_siril_astro_path() -> Path | None:
    """Locate monolithic all-sky ``siril_cat_healpix8_astro.dat`` when present."""
    data_root = Path(__file__).resolve().parents[3] / "data"
    if not data_root.is_dir():
        data_root = Path("data")
    cand = data_root / "catalogs" / "siril" / "siril_cat_healpix8_astro.dat"
    return cand if cand.is_file() else None


def _solve_wcs_offline_fallback(
    lum: np.ndarray, header, hint_radec, tmp_dir: Path
):
    """Offline WCS fallback via Siril astro pack / GaiaCatalogProvider when cache misses."""
    try:
        import pandas as pd

        from astrostack.celestial.catalog_provider import GaiaCatalogProvider
        from astrostack.celestial.plate_solving import solve_plate
        from astrostack.finish_guided import detect_solve_stars_cached

        if hint_radec is None:
            return None
        ra, dec = hint_radec
        astro_path = _resolve_siril_astro_path()
        rows: list[dict[str, float]] = []
        if astro_path is not None:
            from astrostack.celestial.catalogs.siril_pack import (
                SirilCatalogFile,
                decode_astro_records,
            )

            dec_rec = decode_astro_records(
                SirilCatalogFile(astro_path).cone_search(ra, dec, 1.5, mag_limit=16.0)
            )
            tf_arr = dec_rec.get("teff_k")
            for idx in range(int(dec_rec["ra"].size)):
                tv = float(tf_arr[idx]) if tf_arr is not None and tf_arr[idx] > 0 else np.nan
                rows.append(
                    {
                        "ra": float(dec_rec["ra"][idx]),
                        "dec": float(dec_rec["dec"][idx]),
                        "phot_g_mean_mag": float(dec_rec["g_mag"][idx]),
                        "bp_rp": np.nan,
                        "teff_k": tv,
                    }
                )
        else:
            prov = GaiaCatalogProvider(allow_network=False)
            res = prov.query_cone(ra, dec, 1.5, mag_limit=16.0)
            if len(res) < 20:
                return None
            rows = [
                {
                    "ra": float(r.ra),
                    "dec": float(r.dec),
                    "phot_g_mean_mag": float(r.phot_g_mean_mag),
                    "bp_rp": np.nan,
                    "teff_k": np.nan,
                }
                for r in res.records
                if r.phot_g_mean_mag is not None
            ]
        if len(rows) < 10:
            return None
        df = pd.DataFrame(rows).sort_values("phot_g_mean_mag", kind="stable")
        img = np.nan_to_num(np.asarray(lum, dtype=np.float32))
        det = detect_solve_stars_cached(img, threshold_factor=3.0, max_stars=60)
        if len(det) < 10:
            return None
        px = np.array([(s.x, s.y) for s in det[:60]], dtype=float)
        psol = solve_plate(
            img, df[["ra", "dec"]].to_numpy(), max_stars=60, image_pixels=px
        )
        if psol is None or len(psol.matches) < 10:
            return None
        csv_p = tmp_dir / "gaia_provider_fallback.csv"
        df.to_csv(csv_p, index=False)
        return psol.wcs, float(psol.rms_arcsec), csv_p
    except Exception:
        return None


def _apply_star_wb_safe(rgb_hwc: np.ndarray):
    """Run ``star_white_balance(..., enable_fallback=False)`` relative to sky median.

    Scaling signal around per-channel finite sky medians preserves background
    neutrality even when ``rgb_hwc`` carries a non-zero sky pedestal.
    Returns ``(balanced_hwc, gains_rgb, n_stars)`` or ``None`` if unsafe.
    """
    from astrostack.color_calib import star_white_balance

    arr = np.asarray(rgb_hwc, dtype=np.float32)
    sky = np.array(
        [
            float(np.nanmedian(arr[..., c])) if np.isfinite(arr[..., c]).any() else 0.0
            for c in range(3)
        ],
        dtype=np.float32,
    )
    anchor = np.float32(sky[1])
    _swb, _sgains, _sn = star_white_balance(
        arr - sky[None, None, :], enable_fallback=False
    )
    if not (
        _sn >= 3
        and np.all(np.isfinite(_sgains))
        and float(np.min(_sgains)) > 0.4
        and float(np.max(_sgains)) < 2.5
    ):
        return None
    out = np.asarray(_swb, dtype=np.float32) + anchor
    if int(np.isfinite(out).sum()) < int(np.isfinite(arr).sum()):
        return None
    return out, tuple(float(g) for g in _sgains), int(_sn)


def _run_auto_finish_inner(
    tmp_dir: Path,
    main_stack: Path,
    shape,
    *,
    finish_scnr: float,
    finish_denoiser: str,
    finish_denoise_luma: bool,
    finish_chroma_flatten: bool,
    finish_chroma_denoise: bool,
    finish_bg_model: str,
    finish_bg_tile: int,
    export_saturation_boost: float,
    log: logging.Logger,
    stage_trace: Any,
    crop_edges: bool,
    source_path: Optional[Path] = None,
) -> Path:
    from astropy.io import fits as _fits

    from astrostack.postprocess import process_background_and_noise
    from astrostack.stretch import background_neutralization, scnr_green
    be_tmp = tmp_dir / "be.fits"
    wb_gains = None
    n_white = None
    wcs = None
    protect = None
    protect_info = None
    chroma_record = None
    neutralize_ped = None

    # 0. Card 148 (user decision 2026-11-24: auto-crop ON by default, flag
    # to turn it off): crop the <100 %-coverage dither border BEFORE the
    # background fit.  The border's missing frames make it 1.4-1.65x noisier
    # and they dragged the QUAD surface into a central "dome" (measured).
    # The exact border comes from the engine's own REG transforms — no
    # guessing and no extra pixel pass.
    crop_info = None
    input_stack = Path(source_path) if source_path is not None else main_stack
    be_input = input_stack
    _inmem_arr: np.ndarray | None = None
    _inmem_hdr = None
    _use_inmem_tiled = (finish_bg_model == "tiled") and bool(
        getattr(process_background_and_noise, "_is_astrostack_native", False)
    )
    if crop_edges:
        try:
            from astrostack.fits_meta import (
                clamp_crop_border,
                inscribed_coverage_border_from_maps,
            )

            with open_fits(input_stack, memmap=False) as _hd:
                _arr = np.asarray(_hd[0].data, dtype=np.float32)
                _hdr = _hd[0].header.copy()
            _H, _W = int(_arr.shape[-2]), int(_arr.shape[-1])
            _has_explicit_crop = all(
                k in _hdr for k in ("CROPTOP", "CROPBOT", "CROPLEFT", "CROPRIGHT")
            )
            _l = _r = _t = _b = 0
            _from_history = False
            if _has_explicit_crop:
                _l, _r, _t, _b = clamp_crop_border(
                    int(_hdr["CROPLEFT"]),
                    int(_hdr["CROPRIGHT"]),
                    int(_hdr["CROPTOP"]),
                    int(_hdr["CROPBOT"]),
                    _H,
                    _W,
                )
                _from_history = True
            else:
                _reg_maps = _parse_reg_maps_from_history(_hdr)
                _has_rot = any(
                    abs(b) > 0.02 or abs(c) > 0.02 for (_a, b, _tx), (c, _d, _ty) in _reg_maps
                )
                if _reg_maps and _has_rot:
                    _l, _r, _t, _b = inscribed_coverage_border_from_maps(
                        _reg_maps, _H, _W, min_cov_frac=0.85, safety_clamp=True
                    )
                    _from_history = True
                else:
                    _border = coverage_border_from_history(_hdr, (_H, _W))
                    if _border and any(_border):
                        _l, _r, _t, _b = _border
                        _extra = 28 if max(_l, _r, _t, _b) > 32 else 0
                        _l, _r, _t, _b = clamp_crop_border(
                            _l + _extra, _r + _extra, _t + _extra, _b + _extra, _H, _W
                        )
                        _from_history = True
                    elif _reg_maps:
                        _l, _r, _t, _b = inscribed_coverage_border_from_maps(
                            _reg_maps, _H, _W, min_cov_frac=0.85, safety_clamp=True
                        )
                        _from_history = True

            _y0, _y1 = _t, _H - _b
            _x0, _x1 = _l, _W - _r
            if _arr.ndim == 3 and _arr.shape[0] == 3 and _arr.shape[-1] != 3:
                _cur = _arr[:, _y0:_y1, _x0:_x1]
            else:
                _cur = _arr[_y0:_y1, _x0:_x1]

            if not _has_explicit_crop:
                _tl, _tr, _tt, _tb = _detect_legacy_edge_trim(_cur)
                if _tl or _tr or _tt or _tb:
                    _nl, _nr, _nt, _nb = clamp_crop_border(
                        _l + _tl, _r + _tr, _t + _tt, _b + _tb, _H, _W
                    )
                    _l, _r, _t, _b = _nl, _nr, _nt, _nb
                    if _arr.ndim == 3 and _arr.shape[0] == 3 and _arr.shape[-1] != 3:
                        _cur = _arr[:, _t : _H - _b, _l : _W - _r]
                    else:
                        _cur = _arr[_t : _H - _b, _l : _W - _r]

            if any((_l, _r, _t, _b)) and _cur.shape[-2] >= 1 and _cur.shape[-1] >= 1:
                if _use_inmem_tiled:
                    _inmem_arr = np.ascontiguousarray(_cur, dtype=np.float32)
                    _inmem_hdr = _hdr
                else:
                    _cp = tmp_dir / "crop.fits"
                    _fits.PrimaryHDU(np.asarray(_cur, dtype=np.float32), header=_hdr).writeto(
                        _cp, overwrite=True
                    )
                    be_input = _cp
                crop_info = {
                    "left": _l,
                    "right": _r,
                    "top": _t,
                    "bottom": _b,
                    "n_frames_transforms": _from_history,
                }
            elif _use_inmem_tiled:
                _inmem_arr = _arr
                _inmem_hdr = _hdr
        except Exception as exc:
            crop_info = {"error": f"{type(exc).__name__}: {exc}"}
            log.warning("finish crop skipped (%s) — running uncropped", exc)

    if _use_inmem_tiled:
        from astrostack.postprocess import apply_tiled_background_in_memory

        if _inmem_arr is None or _inmem_hdr is None:
            with open_fits(be_input, memmap=False) as _hd:
                _inmem_arr = np.asarray(_hd[0].data, dtype=np.float32)
                _inmem_hdr = _hd[0].header.copy()
        _inmem_arr, preflat_applied = _apply_preflat_2d_array(_inmem_arr, log)
        data, header = apply_tiled_background_in_memory(
            _inmem_arr,
            _inmem_hdr,
            background_tile=finish_bg_tile,
        )
        del _inmem_arr
    else:
        # 1. Cụm A (B2_PreFlat2D_BestWB): 2-D chromatic sky flat BEFORE BE
        # whenever sky medians are positive, then BE background subtraction.
        be_input, preflat_applied = _apply_preflat_2d(tmp_dir, be_input, log)

        # 2. Background surface removal (Card 150).
        process_background_and_noise(
            be_input, be_tmp, tile_mb=256, denoise=False,
            background_model=finish_bg_model,
            background_tile=finish_bg_tile,
        )
        with open_fits(be_tmp, memmap=False) as hdus:
            data = np.asarray(hdus[0].data, dtype=np.float32)
            header = hdus[0].header.copy()

    # 4. Denoise: Noise2Astro N2V (ONNX, trained on the user's own
    # stack) when a model is installed; NL-means fallback.
    chain_tag = ("Flat2D+" if preflat_applied else "") + f"BE({finish_bg_model})"
    if stage_trace is not None:
        stage_trace.stage("background_extract", data, note=chain_tag)
    channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
    work = np.moveaxis(data, 0, -1) if channels_first else data
    rgb_align_info: dict | None = None
    despiked_px = 0
    pre_sol = None
    pre_spcc_gains = None
    pre_spcc_n = None
    pre_spcc_neutral = False
    pre_spcc_attempted = False
    pre_bprp_gains = None
    pre_bprp_n = None
    pre_bprp_attempted = False
    if work.ndim == 3 and work.shape[2] == 3:
        # Pha B: clean isolated 1-px spikes and systematic RGB DAR offset BEFORE
        # Alcyone v10 & WCS/SPCC so star centroids and hues are crisp and aligned.
        try:
            from astrostack.color_calib import (
                align_rgb_channels_subpixel,
                despike_isolated_impulses,
            )

            work, despiked_px = despike_isolated_impulses(work, sigma_thr=12.0)
            if despiked_px > 0:
                log.info("Auto-finish pre-denoise despike: %d isolated px", despiked_px)
            work, rgb_align_info = align_rgb_channels_subpixel(work)
            if rgb_align_info.get("applied"):
                chain_tag += "+RGBALN"
                log.info("Auto-finish RGB sub-pixel alignment: %s", rgb_align_info)
        except Exception as _pre_exc:
            log.debug("Pre-denoise despike/RGB align skipped (%s)", _pre_exc)

        # Solve WCS & measure photometric SPCC-V2 on the LINEAR pre-Alcyone signal
        # (Alcyone per-channel normalization shifts faint star B/G toward 1.000
        # and caused spurious gain_not_significant fallback afterwards).
        try:
            from astrostack.celestial.calib.gaia_bprp import resolve_object_radec_hint
            from astrostack.finish_guided import solve_stack_wcs

            _lum_pre = (
                0.299 * work[..., 0] + 0.587 * work[..., 1] + 0.114 * work[..., 2]
            ).astype(np.float32)
            _hint_pre = resolve_object_radec_hint(header)
            pre_sol = (
                solve_stack_wcs(_lum_pre, hint_radec=_hint_pre)
                if _hint_pre is not None
                else solve_stack_wcs(_lum_pre)
            )
            if pre_sol is None and _hint_pre is not None:
                pre_sol = _solve_wcs_offline_fallback(_lum_pre, header, _hint_pre, tmp_dir)
            if pre_sol is not None:
                _xp_dir, _sens_p, _fcurves = _spcc_assets_for_header(header)
                if _xp_dir is not None and _sens_p is not None:
                    pre_spcc_attempted = True
                    try:
                        from astrostack.celestial.calib.pcc_v2 import (
                            PCCv2Error,
                            PCCv2Params,
                            photometric_color_calibration_v2,
                        )

                        _pcc_pre = photometric_color_calibration_v2(
                            work,
                            pre_sol[0],
                            fallback_method="none",
                            params=PCCv2Params(white_ref="teff:6500"),
                            sensor_profile=_sens_p,
                            filter_curves=_fcurves,
                            xp_pack_dir=_xp_dir,
                        )
                        _fb_pre = str(getattr(_pcc_pre, "fallback_reason", "") or "")
                        _prov_pre = getattr(_pcc_pre, "provenance", None)
                        _nu_pre = int(
                            getattr(_prov_pre, "n_usable", getattr(_pcc_pre, "n_matches", 0)) or 0
                        )
                        if getattr(_pcc_pre, "method", "none") != "none" and not _fb_pre:
                            pre_spcc_gains = _pcc_pre.gains
                            pre_spcc_n = _nu_pre
                            log.info(
                                "Auto-finish linear pre-Alcyone SPCC-V2 gains=%s (n=%d)",
                                pre_spcc_gains, pre_spcc_n,
                            )
                        elif "gain_not_significant" in _fb_pre:
                            pre_spcc_neutral = True
                            log.info("Auto-finish linear SPCC-V2 neutral (%s)", _fb_pre)
                    except PCCv2Error as _pcc_exc:
                        if "gain_not_significant" in str(_pcc_exc):
                            pre_spcc_neutral = True
                    except Exception as _pcc_exc:
                        if "gain_not_significant" in str(_pcc_exc):
                            pre_spcc_neutral = True
                        else:
                            log.debug("Linear pre-Alcyone SPCC-V2 skipped: %s", _pcc_exc)

                if pre_spcc_gains is None and not pre_spcc_neutral and _sens_p is not None:
                    pre_bprp_attempted = True
                    try:
                        from astrostack.celestial.calib.gaia_bprp import (
                            GaiaBprpParams,
                            photometric_color_calibration_bprp,
                            query_color_catalog_for_wcs,
                        )

                        _cat_q = query_color_catalog_for_wcs(
                            pre_sol[0],
                            work.shape,
                            cache_path=pre_sol[2],
                            siril_astro_path=_resolve_siril_astro_path(),
                        )
                        if _cat_q is not None:
                            _cat_d, _cat_src = _cat_q
                            _bprp_pre = photometric_color_calibration_bprp(
                                work,
                                pre_sol[0],
                                catalog_ra=_cat_d["ra"],
                                catalog_dec=_cat_d["dec"],
                                catalog_mag=_cat_d["mag"],
                                catalog_teff=_cat_d.get("teff_k"),
                                catalog_bprp=_cat_d.get("bp_rp"),
                                sensor_profile=_sens_p,
                                filter_curves=_fcurves,
                                catalog_source=_cat_src,
                                params=GaiaBprpParams(white_ref="teff:6500"),
                            )
                            pre_bprp_gains = _bprp_pre.gains
                            pre_bprp_n = int(getattr(_bprp_pre.provenance, "n_usable", _bprp_pre.n_matches) or 0)
                            log.info(
                                "Auto-finish linear pre-Alcyone GAIA-BPRP gains=%s (n=%d, src=%s)",
                                pre_bprp_gains, pre_bprp_n, _cat_src,
                            )
                    except Exception as _bprp_exc:
                        log.debug("Linear pre-Alcyone GAIA-BPRP skipped: %s", _bprp_exc)
        except Exception as _wcs_pre_exc:
            log.debug("Pre-Alcyone WCS/SPCC skipped (%s)", _wcs_pre_exc)

    denoiser = None
    denoiser_note = None
    _nlm_mask = None

    def _model_sidecar_source(model_path: str) -> str:
        import json as _json

        _sidecar = Path(model_path).with_suffix(".json")
        return (
            _json.loads(_sidecar.read_text()).get("source", "")
            if _sidecar.exists() else ""
        )

    # Card 81: the double-denoise gate.  The local_bayes service (card 61)
    # already denoised the master (mean-preserving; its own record reports
    # noise_ratio 0.65); running the chain's denoise on top measured -1 %
    # fwhm / -1 % stars (mild over-smoothing) for ~30 s of wall (29.8 s
    # NLM block measured on the 2106x3840 master).  When the master
    # carries the service's SERVICES stamp and no explicit denoiser is
    # demanded, the whole denoise step is skipped with a NAMED chain tag.
    skip_denoise = False
    if finish_denoiser in ("auto", "alcyone"):
        try:
            skip_denoise = "local_bayes" in str(
                _fits.getheader(main_stack).get("SERVICES", ""))
        except Exception:
            skip_denoise = False
    if skip_denoise:
        chain_tag += "+DENOISE-SKIPPED(local_bayes)"
        log.info(
            "Finish denoise skipped: the master was already denoised by "
            "the local_bayes service (card 81)")

    alcyone_denoiser = None
    alcyone_strength = 0.85
    if not skip_denoise and finish_denoiser in ("alcyone", "alcyone_force"):
        # Free CuPy VRAM pools before ONNX Runtime allocates CUDA workspace (prevents 3x slowdown)
        try:
            import cupy as _cp

            _cp.get_default_memory_pool().free_all_blocks()
            _cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
        from astrostack.ai.alcyone_v10 import try_create_alcyone_v10_denoiser

        try:
            alcyone_denoiser = try_create_alcyone_v10_denoiser(use_gpu=True)
        except Exception as exc:
            try:
                alcyone_denoiser = try_create_alcyone_v10_denoiser(use_gpu=False)
                denoiser_note = f"Alcyone v10 fell back to CPU: {exc}"
            except Exception as exc2:
                alcyone_denoiser = None
                denoiser_note = (
                    f"Alcyone v10 unavailable: {exc}; CPU attempt also failed: {exc2}"
                )
        if alcyone_denoiser is None and denoiser_note is None:
            denoiser_note = "Alcyone v10 bundle missing"
        elif alcyone_denoiser is not None:
            try:
                import json as _json

                _side = Path(alcyone_denoiser.model_path).with_suffix(".json")
                if _side.exists():
                    alcyone_strength = float(
                        _json.loads(_side.read_text(encoding="utf-8")).get(
                            "default_strength", 0.85
                        )
                    )
            except Exception:
                alcyone_strength = 0.85

    if not skip_denoise and alcyone_denoiser is None and finish_denoiser in ("auto", "onnx"):
        from astrostack.ai.onnx_denoise import (
            resolve_model_path,
            try_create_denoiser,
        )

        # Card 80: the model-identity gate runs BEFORE the session is
        # created.  onnxruntime session init measured 75.7 s per finish run
        # and the "auto" policy then rejected the model (trained on a
        # different stack) and fell back to NL-means anyway — the whole cost
        # bought nothing.  The sidecar probe needs only the model PATH
        # (``resolve_model_path``); the post-creation check below is kept
        # unchanged as the authoritative gate.
        skip_creation = False
        if finish_denoiser == "auto":
            try:
                _mp = resolve_model_path()
                if _mp is not None:
                    _src = _model_sidecar_source(_mp)
                    if Path(_src).resolve() != main_stack.resolve():
                        skip_creation = True
                        denoiser_note = (
                            f"N2V model trained on {_src or '<unknown>'} "
                            "(not this stack) — skipped before session init"
                        )
                        log.info(
                            "Finish denoiser: N2V model was trained on %s, "
                            "not this stack — falling back to NL-means "
                            "(use finish_denoiser='onnx' to force it)",
                            _src or "<unknown>",
                        )
            except Exception:
                skip_creation = False  # the post-check below stays in charge
        if not skip_creation:
            try:
                denoiser = try_create_denoiser()
            except Exception as exc:
                if finish_denoiser == "onnx":
                    raise  # explicit "onnx": the user demanded the model — loud
                # S25 / AP-17 (fixed here, card 57): a missing CUDA EP must not
                # kill a finished stack at the last cosmetic step.  Named
                # fallbacks only — the reason is printed and stamped into
                # FINCHAIN, never swallowed (doctrine #5).
                try:
                    denoiser = try_create_denoiser(use_gpu=False)
                    denoiser_note = f"N2V fell back to CPU: {exc}"
                except Exception as exc2:
                    denoiser = None
                    denoiser_note = (
                        f"N2V unavailable: {exc}; CPU attempt also failed: {exc2}"
                    )
        if denoiser is not None and finish_denoiser == "auto":
            # N2V is self-trained: a model trained on a DIFFERENT stack
            # sees this stack's noise statistics as out-of-distribution
            # and either flattens structure or ADDs high-frequency noise
            # (measured on a 48-frame stack with the 825-frame model).
            # "auto" therefore only trusts a model trained on THIS stack
            # (sidecar "source" == the stack file); anything else falls
            # back to NL-means.  Explicit "onnx" still forces the model.
            try:
                _src = _model_sidecar_source(str(denoiser.model_path))
                if Path(_src).resolve() != main_stack.resolve():
                    log.info(
                        "Finish denoiser: N2V model was trained on %s, "
                        "not this stack — falling back to NL-means "
                        "(use finish_denoiser='onnx' to force it)",
                        _src or "<unknown>",
                    )
                    denoiser = None
            except Exception:
                denoiser = None
    alcyone_meta = None
    if not skip_denoise and alcyone_denoiser is not None:
        if work.ndim == 2:
            work = np.repeat(work[..., None], 3, axis=2)
        try:
            work = alcyone_denoiser.denoise_tiled(
                work,
                tile=1024,
                overlap=48,
                halo=48,
                batch_size=2,
                strength=alcyone_strength,
            )
            alcyone_meta = getattr(alcyone_denoiser, "last_meta", None)
            chain_tag += "+ALCYONE-V10"
            if denoiser_note:
                chain_tag += "-CPU"
                log.warning("Finish denoiser: %s", denoiser_note)
            if isinstance(alcyone_meta, dict):
                log.info(
                    "Finish denoiser: Alcyone v10 (%s, device=%s, strength=%.2f, eff=%.2f, relief=%.2f, sig_lum=%.2f)",
                    alcyone_denoiser.model_path,
                    alcyone_denoiser.device,
                    alcyone_strength,
                    float(alcyone_meta.get("effective_strength", alcyone_strength)),
                    float(alcyone_meta.get("spatial_relief", 0.0)),
                    float(alcyone_meta.get("sigma_luma", 0.0)),
                )
            else:
                log.info(
                    "Finish denoiser: Alcyone v10 (%s, device=%s, strength=%.2f)",
                    alcyone_denoiser.model_path,
                    alcyone_denoiser.device,
                    alcyone_strength,
                )
        finally:
            alcyone_denoiser.close()
            alcyone_denoiser = None
    elif not skip_denoise and denoiser is not None:
        from astrostack.ai.onnx_denoise import normalisation_from_sidecar

        _mode = "luma" if finish_denoise_luma else "rgb"
        norm, value = normalisation_from_sidecar(denoiser.model_path)
        if norm == "sigma":
            work = denoiser.denoise_tiled(
                work, tile=512, overlap=32, sigma=value, mode=_mode,
            )
        else:
            work = denoiser.denoise_tiled(
                work, tile=512, overlap=32, scale=value, mode=_mode,
            )
        chain_tag += "+N2V-ONNX" + ("-L" if _mode == "luma" else "")
        if denoiser_note:
            chain_tag += "-CPU"
            log.warning("Finish denoiser: %s", denoiser_note)
        log.info("Finish denoiser: N2V ONNX (%s, mode=%s)",
                 denoiser.model_path, _mode)
    elif not skip_denoise:
        from astrostack.denoise.star_mask import make_star_mask
        from astrostack.postprocess import nlmeans_denoise

        _nlm_mask = make_star_mask(
            work,
            star_radius=5.0,
            dilate=2,
            feather=2.0,
            max_stars=1500,
            threshold=3.5,
            min_separation=6,
        )
        work = nlmeans_denoise(work, protect_mask=_nlm_mask)
        chain_tag += "+NLmeans"
        if denoiser_note:
            chain_tag += "+S25-FALLBACK"
            log.warning("Finish denoiser: %s — using NL-means", denoiser_note)
    if stage_trace is not None:
        stage_trace.stage("denoise", work, note=chain_tag)

    # Neutralize the per-channel sky pedestal BEFORE catalog white balance:
    # multiplying a ~1200 ADU sky glow pedestal by star WB gains (e.g. 0.78,
    # 1.0, 0.86 on Helix LP) created a ~160 ADU channel offset before
    # neutralization.  Card 145 (B5): clip_negative=False keeps the Gaussian
    # negative noise tail intact (never black-clipped at 0).
    channels_first_pass = work.ndim == 3 and work.shape[0] == 3 and work.shape[-1] != 3
    work_hwc = np.moveaxis(work, 0, -1) if channels_first_pass else work
    if work_hwc.ndim == 3 and work_hwc.shape[2] == 3:
        work_hwc, neutralize_ped = background_neutralization(
            np.where(np.isfinite(work_hwc), work_hwc, np.nan),
            clip_negative=False,
        )
    if stage_trace is not None:
        stage_trace.stage("neutralize", work_hwc, note=chain_tag)

    # BEST WB PASS (Cụm A: SPCC v2 -> Gaia white-star WB -> safe star_wb):
    # Protect real signal (Gaia stars + >2.8-sigma stack detections), then
    # calibrate channel ratios on the pedestal-free signal without ever
    # falling back to sky-clipping color_calibrate.
    solve_provenance = None
    wb_method = None
    try:
        from astrostack.finish_guided import (
            build_protect_mask, guided_finish_pass, solve_stack_wcs,
            white_balance_from_catalog,
        )

        from astrostack.celestial.calib.gaia_bprp import resolve_object_radec_hint

        _lum = 0.299 * work_hwc[..., 0] + 0.587 * work_hwc[..., 1] \
            + 0.114 * work_hwc[..., 2]
        _hint_radec = resolve_object_radec_hint(header)
        sol = pre_sol
        if sol is None:
            sol = (
                solve_stack_wcs(_lum, hint_radec=_hint_radec)
                if _hint_radec is not None
                else solve_stack_wcs(_lum)
            )
            if sol is None and _hint_radec is not None:
                sol = _solve_wcs_offline_fallback(_lum, header, _hint_radec, tmp_dir)
        if sol is not None:
            wcs, rms, cache_path = sol
            # Card 101: the solved FIELD is stamped into the finish header
            # (S31 — the WB/guided provenance used to be unauditable: the
            # header carried no WCS/WB card at all).
            solve_provenance = (Path(cache_path).name, float(rms))
            protect, ginfo = build_protect_mask(_lum, wcs, cache_path)
            if _nlm_mask is not None and _nlm_mask.shape == protect.shape:
                protect = np.maximum(protect, _nlm_mask)
            protect_info = ginfo
            guided = guided_finish_pass(work_hwc, protect)
            spcc_done = False
            spcc_neutral = bool(pre_spcc_neutral)
            if pre_spcc_gains is not None:
                # Apply photometric gains measured on linear pre-Alcyone stars
                # after pedestal subtraction (sky=0), keeping Alcyone noise
                # conditioning intact and restoring true SPCC-V2 channel balance.
                guided_cal = guided.copy()
                for _c in range(3):
                    guided_cal[..., _c] = guided_cal[..., _c] * np.float32(pre_spcc_gains[_c])
                guided = guided_cal
                wb_gains = pre_spcc_gains
                n_white = pre_spcc_n
                wb_method = "SPCC-V2"
                spcc_done = True
            elif not pre_spcc_attempted:
                xp_dir, sensor_prof, filter_curves = _spcc_assets_for_header(header)
                if xp_dir is not None and sensor_prof is not None:
                    try:
                        from astrostack.celestial.calib.pcc_v2 import (
                            PCCv2Error,
                            PCCv2Params,
                            photometric_color_calibration_v2,
                        )

                        _pcc_res = photometric_color_calibration_v2(
                            guided,
                            wcs,
                            fallback_method="none",
                            params=PCCv2Params(white_ref="teff:6500"),
                            sensor_profile=sensor_prof,
                            filter_curves=filter_curves,
                            xp_pack_dir=xp_dir,
                        )
                        _fb = str(getattr(_pcc_res, "fallback_reason", "") or "")
                        _prov = getattr(_pcc_res, "provenance", None)
                        _n_u = int(
                            getattr(_prov, "n_usable", getattr(_pcc_res, "n_matches", 0)) or 0
                        )
                        if getattr(_pcc_res, "method", "none") != "none" and not _fb:
                            guided = _pcc_res.rgb
                            wb_gains = _pcc_res.gains
                            n_white = _n_u
                            wb_method = "SPCC-V2"
                            spcc_done = True
                        elif "gain_not_significant" in _fb:
                            spcc_neutral = True
                            log.info(
                                "Auto-finish SPCC v2 neutral (%s) — trying star WB", _fb
                            )
                    except PCCv2Error as pcc_exc:
                        if "gain_not_significant" in str(pcc_exc):
                            spcc_neutral = True
                            log.info(
                                "Auto-finish SPCC v2 neutral (%s) — trying star WB", pcc_exc
                            )
                    except Exception as pcc_exc:
                        if "gain_not_significant" in str(pcc_exc):
                            spcc_neutral = True
                            log.info(
                                "Auto-finish SPCC v2 neutral (%s) — trying star WB",
                                pcc_exc,
                            )
                        else:
                            log.warning("SPCC v2 unavailable, using Gaia/star WB: %s", pcc_exc)
            if not spcc_done and not spcc_neutral:
                if pre_bprp_gains is not None:
                    guided_cal = guided.copy()
                    for _c in range(3):
                        guided_cal[..., _c] = guided_cal[..., _c] * np.float32(pre_bprp_gains[_c])
                    guided = guided_cal
                    wb_gains = pre_bprp_gains
                    n_white = pre_bprp_n
                    wb_method = "GAIA-BPRP"
                    spcc_done = True
                elif not pre_bprp_attempted:
                    _xp_d2, _sens_p2, _fcurves2 = _spcc_assets_for_header(header)
                    if _sens_p2 is not None:
                        try:
                            from astrostack.celestial.calib.gaia_bprp import (
                                GaiaBprpParams,
                                photometric_color_calibration_bprp,
                                query_color_catalog_for_wcs,
                            )

                            _cat_q2 = query_color_catalog_for_wcs(
                                wcs,
                                guided.shape,
                                cache_path=cache_path,
                                siril_astro_path=_resolve_siril_astro_path(),
                            )
                            if _cat_q2 is not None:
                                _cat_d2, _cat_src2 = _cat_q2
                                _bprp_res = photometric_color_calibration_bprp(
                                    guided,
                                    wcs,
                                    catalog_ra=_cat_d2["ra"],
                                    catalog_dec=_cat_d2["dec"],
                                    catalog_mag=_cat_d2["mag"],
                                    catalog_teff=_cat_d2.get("teff_k"),
                                    catalog_bprp=_cat_d2.get("bp_rp"),
                                    sensor_profile=_sens_p2,
                                    filter_curves=_fcurves2,
                                    catalog_source=_cat_src2,
                                    params=GaiaBprpParams(white_ref="teff:6500"),
                                )
                                guided = _bprp_res.rgb
                                wb_gains = _bprp_res.gains
                                n_white = int(
                                    getattr(_bprp_res.provenance, "n_usable", _bprp_res.n_matches) or 0
                                )
                                wb_method = "GAIA-BPRP"
                                spcc_done = True
                        except Exception as _bprp_exc2:
                            log.info("Auto-finish GAIA-BPRP unavailable (%s)", _bprp_exc2)

            if not spcc_done:
                def _try_gaia_wb():
                    nonlocal guided, wb_gains, n_white, wb_method
                    try:
                        _g_out, _g_gains, _g_n = white_balance_from_catalog(
                            guided, wcs, cache_path
                        )
                        if _g_n and int(_g_n) >= 3:
                            guided = _g_out
                            wb_gains = _g_gains
                            n_white = _g_n
                            wb_method = "GAIA-WB"
                            return True
                    except Exception as _gaia_exc:
                        log.info("Auto-finish Gaia WB unavailable (%s)", _gaia_exc)
                    return False

                if spcc_neutral:
                    # SPCC-V2 checked broad slope first: try Gaia BP-RP white stars
                    # (G2V, immune to hot-blue clusters like M45) before STAR-WB,
                    # otherwise fall back to SPCC-FALLBACK-STARWB or SPCC-NEUTRAL.
                    if not _try_gaia_wb():
                        try:
                            _swb_res = _apply_star_wb_safe(guided)
                        except Exception as _swb_exc:
                            _swb_res = None
                            log.info("Auto-finish star WB fallback unavailable (%s)", _swb_exc)
                        if _swb_res is not None:
                            guided, wb_gains, n_white = _swb_res
                            wb_method = "SPCC-FALLBACK-STARWB"
                        else:
                            wb_gains = (1.0, 1.0, 1.0)
                            wb_method = "SPCC-NEUTRAL"
                else:
                    _try_gaia_wb()
                    if wb_method is None:
                        _filt_l = str(header.get("FILTER", "") or "").lower()
                        _is_lp_filt = any(k in _filt_l for k in _LP_FILTER_KEYS)
                        _swb_res = None
                        if not _is_lp_filt:
                            try:
                                _swb_res = _apply_star_wb_safe(guided)
                            except Exception as _swb_exc:
                                _swb_res = None
                                log.info("Auto-finish star WB fallback unavailable (%s)", _swb_exc)
                        if _swb_res is not None:
                            guided, wb_gains, n_white = _swb_res
                            wb_method = "STAR-WB"
                        elif _is_lp_filt:
                            wb_gains = (1.0, 1.0, 1.0)
                            wb_method = "LP-NEUTRAL"
                            log.info(
                                "Auto-finish dual-band LP without SPCC/Gaia BP-RP — keeping neutral channel ratios instead of blind STAR-WB"
                            )
            # Defence in depth (card 67): a guided pass that LOSES finite
            # pixels is rejected with a named fallback — never silently
            # written (the NaN-medians bug wrote an all-zero finish once).
            n_in = int(np.isfinite(work_hwc).sum())
            n_out = int(np.isfinite(guided).sum())
            if n_out >= n_in:
                work_hwc = guided
                chain_tag += f"+{wb_method or 'GUIDED'}"
                log.info(
                    "Finish WB (%s): rms %.2f\" | %s | stars %s | gains %s",
                    wb_method or "GUIDED", rms, ginfo, n_white,
                    tuple(round(g, 4) for g in wb_gains) if wb_gains else None,
                )
            else:
                chain_tag += "+GUIDED-REJECTED"
                log.warning(
                    "Guided finish lost finite pixels (%d -> %d) — keeping "
                    "the pre-guided image (named fallback)",
                    n_in, n_out,
                )
        else:
            # No Gaia cache solves this field -> safe broadband star WB without
            # gray-world fallback (Cụm A: star_white_balance enable_fallback=False).
            try:
                _swb_res = _apply_star_wb_safe(work_hwc)
                if _swb_res is not None:
                    work_hwc, wb_gains, n_white = _swb_res
                    wb_method = "STAR-WB"
                    chain_tag += "+STARWB"
                    log.info(
                        "Finish star WB fallback: %d stars | gains %s",
                        n_white, tuple(round(float(g), 4) for g in wb_gains),
                    )
                else:
                    log.info(
                        "Guided finish skipped: no Gaia cache solves this field"
                    )
            except Exception as _swb_exc:
                log.info(
                    "Guided finish skipped: no Gaia cache and star WB unavailable (%s)",
                    _swb_exc,
                )
    except Exception as exc:
        log.warning("Guided finish failed (continuing): %s", exc)
    work = work_hwc
    data = np.moveaxis(work, -1, 0) if channels_first else work
    if stage_trace is not None:
        stage_trace.stage("guided", work, note=chain_tag)

    # Gentle green reduction (LP skyglow is strongest in G).  The saved stack
    # is channels-first; the in-memory colour ops want channels-last.
    channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
    if channels_first:
        data = np.moveaxis(data, 0, -1)
    data = np.where(np.isfinite(data), data, 0.0).astype(np.float32)
    # Card 145 (user B6 audit): Maximum Neutral + the protect mask.  The old
    # min(R, B) was the most aggressive neutral: it measured to cut the
    # [O III] core's G by 26.7 % (same fraction as the sky!) and to drag the
    # sky's G/R below 1 -> a magenta cast instead of a green one.  max(R, B)
    # leaves emission untouched (where B is brightest, min(G, m) = G) and
    # still trims a real green cast; ``protect`` shields stars/real signal.
    _g_before = data[..., 1].copy()
    _scnr_protect = protect
    try:
        from astrostack.ai.alcyone_v10 import compute_soft_star_protect_mask

        _y_scnr = (
            0.299 * data[..., 0] + 0.587 * data[..., 1] + 0.114 * data[..., 2]
        ).astype(np.float32)
        _star_halo_raw = compute_soft_star_protect_mask(
            _y_scnr,
            core_sigma_thr=5.0,
            local_snr_thr=4.5,
            feather_sigma=5.2,
            dilate_px=5,
        )
        # Boost shield smoothly up to 1.0 across outer star aprons (r=5..13 px)
        # so SCNR never strips Green from medium/bright star skirts.
        _star_halo_prot = np.clip(_star_halo_raw * 1.55, 0.0, 1.0).astype(np.float32)
        _scnr_protect = (
            np.maximum(protect, _star_halo_prot)
            if protect is not None
            else _star_halo_prot
        )
    except Exception:
        _scnr_protect = protect
    data = scnr_green(data, amount=finish_scnr, mode="max", protect=_scnr_protect)
    # card 148: the SCNR's own effect, measured where it ran (in-memory, no
    # extra pass): protected pixels vs the rest.  The walk's SCNRCORE/SCNRSKY
    # were target-specific; these two numbers are the generic record.
    # card 155: always stamped -- 0 is honest provenance ("the SCNR ran with
    # NO protection"), an absent card is not.
    scnr_shift = {"protected": None, "unprotected": None,
                  "nprotect": (int(np.count_nonzero(_scnr_protect))
                               if _scnr_protect is not None else 0)}
    try:
        _dg = data[..., 1] - _g_before
        _fin = np.isfinite(_dg)
        if _scnr_protect is not None:
            _p = np.asarray(_scnr_protect)
            _m_prot = _fin & (_p > 0.5)
            _m_sky = _fin & (_p <= 0.5)
            scnr_shift["protected"] = (float(np.mean(_dg[_m_prot]))
                                       if _m_prot.any() else None)
            scnr_shift["unprotected"] = (float(np.mean(_dg[_m_sky]))
                                         if _m_sky.any() else None)
        else:
            scnr_shift["unprotected"] = float(np.mean(_dg[_fin])) if _fin.any() else None
    except Exception:
        pass
    del _g_before
    if stage_trace is not None:
        stage_trace.stage("scnr", data, note=chain_tag)
    # Chroma flattening (Siril-ColorCalibration look): remove the
    # large-scale R-G / B-G field from the sky background.  Post-BE
    # backgrounds still mottle ~1 ADU at 100-500 px scales — invisible
    # linearly, glaring after the 20-40x display stretch.
    if finish_chroma_flatten and data.ndim == 3 and data.shape[2] == 3:
        try:
            from astrostack.stretch import flatten_background_chroma

            # Card 98: one statistics memo for this finish chain (per-run
            # lifetime) — created here, dies with the run.
            from astrostack.stats_memo import StatsMemo

            data, chroma_record = flatten_background_chroma(
                data, order=3, include_edges=True, memo=StatsMemo()
            )
            chain_tag += "+CHROMA"
            if finish_chroma_denoise:
                # card 149: the mid-scale chroma denoise (the leopard-spot
                # sky the coarse grid cannot touch).  Linear opponent split,
                # luminance invariant, feathered SNR protect ramp; followed by
                # fine nebula-interior chroma smoothing (3.5 px, star-protected)
                # so 4-10 px color blotches inside extended gas clear out.
                from astrostack.ai.alcyone_v10 import compute_soft_star_protect_mask
                from astrostack.stretch import chroma_denoise_mid, denoise_nebula_chroma_fine

                data = chroma_denoise_mid(data)
                try:
                    _y_chr = (
                        0.299 * data[..., 0] + 0.587 * data[..., 1] + 0.114 * data[..., 2]
                    ).astype(np.float32)
                    _star_prot = compute_soft_star_protect_mask(_y_chr)
                    data = denoise_nebula_chroma_fine(data, _star_prot)
                except Exception as _nc_exc:
                    log.debug("nebula fine chroma denoise skipped (%s)", _nc_exc)
                chain_tag += "+CHROMADN"
            log.info(
                "Auto-finish chroma flatten: %s", chroma_record
            )
        except Exception as exc:
            log.warning("chroma flatten skipped: %s", exc)
    if stage_trace is not None:
        stage_trace.stage("chroma_flatten", data, note=chain_tag)

    # Suppress longitudinal chromatic R/B bloat strictly inside star-skirt
    # annuli (no effect on stars without chromatic bloat or on extended nebulae).
    fringe_adj_px = 0
    if data.ndim == 3 and data.shape[2] == 3:
        try:
            from astrostack.color_calib import suppress_star_chromatic_fringe

            data, fringe_adj_px = suppress_star_chromatic_fringe(data)
            if fringe_adj_px > 0:
                chain_tag += "+STARFRINGE"
            log.info("Auto-finish star chromatic fringe adjusted: %d px", fringe_adj_px)
        except Exception as _fr_exc:
            log.debug("star chromatic fringe suppression skipped (%s)", _fr_exc)

    # Re-align the three channels' dark-sky medians onto a uniform, small,
    # non-clipping positive pedestal (fin_ped).  Without this final alignment,
    # SCNR + chroma passes leave the sky near 0 (with ~1 ADU R/G residual or
    # med < 0), inflating ratio-based delta_e_sky to 50-70 on ~0 denominators.
    # Pure additive shift per channel (no clipping): preserves 100 % of the
    # Gaussian noise tail (Card 145) and 100 % of MTF/GHS stretch contrast.
    fin_ped = None
    if data.ndim == 3 and data.shape[2] == 3:
        _rs_fin = None
        try:
            from astrostack_core_rs import get_finish_rust
            _rs_fin = get_finish_rust()
        except Exception:
            _rs_fin = None
        _lum_f = (0.299 * data[..., 0] + 0.587 * data[..., 1] + 0.114 * data[..., 2]).astype(np.float32)
        _fin_m = np.isfinite(_lum_f)
        if _fin_m.any():
            if _rs_fin is not None:
                _med_l_r, _sig_l_r = _rs_fin.median_mad_f32_rs(
                    np.ascontiguousarray(_lum_f, dtype=np.float32)
                )
                _med_l = float(_med_l_r) if np.isfinite(_med_l_r) else 0.0
                _sig_l = float(_sig_l_r) if np.isfinite(_sig_l_r) else 0.0
            else:
                _lum_vals = _lum_f[_fin_m]
                _med_l = float(np.median(_lum_vals))
                _sig_l = 1.4826 * float(np.median(np.abs(_lum_vals - _med_l)))
            _orig_ped = (
                float(np.mean(np.atleast_1d(np.asarray(neutralize_ped, dtype=float))))
                if neutralize_ped is not None else 0.0
            )
            _target = 20.0 * max(_sig_l, 1e-6)
            if _orig_ped > 0.0:
                _target = min(_orig_ped, max(_target, 0.05 * _orig_ped))
            fin_ped = float(_target)
            _sky_band = _fin_m & (_lum_f <= _med_l)
            if int(_sky_band.sum()) >= 16:
                for _ch in range(3):
                    if _rs_fin is not None:
                        _ch_m, _ = _rs_fin.median_mad_f32_rs(
                            np.ascontiguousarray(
                                np.where(_sky_band, data[..., _ch], np.nan),
                                dtype=np.float32,
                            )
                        )
                        _ch_med = float(_ch_m) if np.isfinite(_ch_m) else float(np.median(data[..., _ch][_sky_band]))
                    else:
                        _ch_med = float(np.median(data[..., _ch][_sky_band]))
                    data[..., _ch] = np.where(
                        _fin_m,
                        data[..., _ch] + np.float32(fin_ped - _ch_med),
                        data[..., _ch],
                    )

    if channels_first:
        data = np.moveaxis(data, -1, 0)

    if stage_trace is not None:
        stage_trace.stage("finish", data, note=chain_tag)
    finish_path = main_stack.with_name(main_stack.stem + "_finish.fits")
    hdu = _fits.PrimaryHDU(data=data.astype(np.float32), header=header)
    if fin_ped is not None:
        hdu.header["FINPED"] = (
            fin_ped, "uniform neutral sky pedestal on finish (no clip)"
        )
    hdu.header["AUTOFIN"] = (True, "Auto-finish chain applied")
    hdu.header["PREFLAT"] = (bool(preflat_applied), "Pre-BE 2-D chromatic sky flat (Cum A)")
    if isinstance(rgb_align_info, dict):
        hdu.header["RGBALN"] = (bool(rgb_align_info.get("applied", False)), "Pre-denoise RGB sub-pixel alignment (Pha B)")
        if "rg_before" in rgb_align_info:
            _rgb_dx, _rgb_dy = rgb_align_info["rg_before"]
            hdu.header["RGBSHFTR"] = (f"{_rgb_dx:+.3f},{_rgb_dy:+.3f}", "Measured R-G centroid offset (px)")
    if despiked_px:
        hdu.header["DESPIKE"] = (int(despiked_px), "Isolated 1-px spikes repaired pre-denoise")
    if fringe_adj_px:
        hdu.header["FRINGESU"] = (int(fringe_adj_px), "Star-annulus chromatic fringe px clamped")
    if isinstance(alcyone_meta, dict):
        hdu.header["ALCYSTR"] = (
            float(alcyone_meta.get("effective_strength", alcyone_strength)),
            "SNR-adaptive Alcyone v10 effective blend strength",
        )
        hdu.header["ALCYREL"] = (
            float(alcyone_meta.get("spatial_relief", 0.0)),
            "SNR-adaptive Alcyone v10 high-SNR core relief factor",
        )
    if wb_method:
        hdu.header["WBMETH"] = (str(wb_method), "White balance method (SPCC-V2/GAIA-BPRP/GAIA-WB/STAR-WB)")
    hdu.header["FINCHAIN"] = (
        f"{chain_tag}+WB+SCNR{finish_scnr:g}",
        "Auto-finish chain",
    )
    hdu.header["SCNRAMT"] = (finish_scnr, "SCNR green amount")
    hdu.header["SCNRMODE"] = (
        "max", "SCNR neutral: max(R,B) + protect mask (card 145)")
    if scnr_shift.get("protected") is not None:
        hdu.header["SCNRGPRO"] = (
            float(scnr_shift["protected"]),
            "mean G shift on protected px, ADU (card 148)")
    if scnr_shift.get("unprotected") is not None:
        hdu.header["SCNRGSKY"] = (
            float(scnr_shift["unprotected"]),
            "mean G shift on unprotected px, ADU (card 148)")
    if scnr_shift.get("nprotect") is not None:   # always (0 = unprotected)
        hdu.header["SCNRNPRO"] = (
            int(scnr_shift["nprotect"]),
            "px protected from SCNR (card 145 evidence, card 155)")
    if solve_provenance:
        hdu.header["WCSFIELD"] = (
            solve_provenance[0][:68],
            "Gaia cache field the WCS solved against (card 101 gate)",
        )
        hdu.header["WCSRMS"] = (solve_provenance[1], "Solve rms (arcsec)")
        # Card 143 (user audit 2026-11-24): the PROJECTION itself, not just
        # its name and rms — without the WCS cards the celestial coordinates
        # die at export and nobody can re-project the finish artifact.
        try:
            if wcs is not None:
                hdu.header.update(wcs.to_header())
        except Exception as exc:
            hdu.header["WCSSTAMP"] = (
                f"failed ({type(exc).__name__})",
                "WCS cards could not be stamped",
            )
    # Card 148 (user audit 2026-11-24): the neutralize pedestals and the
    # catalog-snap counts belong on the product's finish header too — the
    # walk's files had them while the product's did not (audit drift).
    try:
        _peds = np.atleast_1d(np.asarray(neutralize_ped, dtype=float))
        for _c in range(min(3, _peds.size)):
            hdu.header[f"NEUTPED{_c + 1}"] = (
                float(_peds[_c]), f"sky pedestal removed, channel {_c + 1}")
        hdu.header["NEUTPED"] = (
            float(np.mean(_peds)), "mean of NEUTPED1..3 (read per-channel)")
    except Exception:
        pass
    if isinstance(protect_info, dict) and protect_info.get("catalog_projected"):
        hdu.header["CATSNAP"] = (
            f"{protect_info.get('catalog_snapped')}of"
            f"{protect_info.get('catalog_projected')}",
            "catalog stars snapped to image peaks (card 143)",
        )
    if crop_info:
        if "error" in crop_info:
            hdu.header["CROPFAIL"] = (str(crop_info["error"])[:68],
                                      "finish crop could not run")
        else:
            for key, card in (("left", "CROPX0"), ("right", "CROPX1"),
                              ("top", "CROPY0"), ("bottom", "CROPY1")):
                hdu.header[card] = (int(crop_info[key]),
                                    "dither border cropped (card 148)")
            hdu.header["COVBORDER"] = (
                "100% coverage intersection",
                "border = where fewer than all frames contribute (card 148)")
    # Card 143: the Gaia white balance is an AUDITABLE measurement — the
    # gains actually applied and how many SNAPPED white stars they came from
    # (a gain nobody can read is a gain nobody can check).
    if wb_gains is not None:
        hdu.header["WBGAINR"] = (
            float(wb_gains[0]), "Gaia white-balance gain R")
        hdu.header["WBGAING"] = (
            float(wb_gains[1]), "Gaia white-balance gain G")
        hdu.header["WBGAINB"] = (
            float(wb_gains[2]), "Gaia white-balance gain B")
        hdu.header["WBSTARS"] = (
            int(n_white or 0),
            "Gaia white stars sampled at SNAPPED positions (card 143)",
        )
    stamp_noise_provenance(hdu.header, data, stage="finish-write")
    stamp_chroma_record(hdu.header, chroma_record)
    if any(k.startswith("BG") and k != "BGPROC" for k in header):
        hdu.header["BGMODEL"] = (str(finish_bg_model),
                                  "background model of THIS finish run (card 150)")
    hdu.header["BGPROV"] = (
            "BE-stage removed surface",
            "BG*/BG** = surface removed at stage 1; NOT re-run later",
        )
    hdu.header.add_history(
        "AstroStack auto-finish: FINCHAIN tags ACCUMULATE from the BE "
        "stage; background extraction ran ONCE (stage 1) and is never "
        "repeated by a later tag")
    hdu.writeto(finish_path, overwrite=True, checksum=True)
    log.info("Auto-finish written to %s", finish_path)

    # Display preview from the finished image, next to the main one.
    try:
        from astrostack.export import save_jpg_preview

        save_jpg_preview(
            np.moveaxis(data, 0, -1) if channels_first else data,
            finish_path.with_suffix(".jpg"),
            stretch_method="auto_ghs",
            saturation_boost=export_saturation_boost,
        )
    except Exception:
        log.debug("finish preview export failed", exc_info=True)
    return finish_path


# ── the file-level chain ─────────────────────────────────────────────────────


def _atomic_save_fits(path: Path, data: np.ndarray, header) -> None:
    """Write a FITS next to the target, then swap it in (S32: no truncate-on-
    open; the master is either the old one or the new one, never a torn file)."""
    from astropy.io import fits

    tmp = path.with_name(path.name + ".services-tmp")
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=header)
    hdu.writeto(tmp, overwrite=True)
    os.replace(tmp, path)


def lb_constants() -> dict:
    from astrostack.ai.local_bayes import CANONICAL

    return CANONICAL


def _pinned_fwhm_ratio(before: np.ndarray, after: np.ndarray) -> float:
    """PSF width ratio at PINNED positions on a <=1024 px central window (S35).

    The audit must not rely on an auto-selected star sample: measured on a real M45
    master, auto-selection reported fwhm 3.178 -> 3.942 (1.24x, "damage") while the
    same instrument at the input's 215 positions reported 3.178 -> 3.117 (0.98x).
    A central window keeps the cost ~1 s even on a 4K master.
    """
    from astrostack.qc.beauty_metrics import measure_master, star_positions_of

    def window(img: np.ndarray) -> np.ndarray:
        c = min(1024, img.shape[0], img.shape[1])
        y0 = (img.shape[0] - c) // 2
        x0 = (img.shape[1] - c) // 2
        crop = img[y0:y0 + c, x0:x0 + c, :]
        return np.ascontiguousarray(np.moveaxis(crop, 2, 0))

    a, b = window(before), window(after)
    positions = star_positions_of(a)
    if len(positions) < 8:
        return float("nan")
    m0 = measure_master(a, star_positions=positions)
    m1 = measure_master(b, star_positions=positions)
    if not (np.isfinite(m0.fwhm_px) and np.isfinite(m1.fwhm_px)) or m0.fwhm_px <= 0:
        return float("nan")
    return float(m1.fwhm_px / m0.fwhm_px)


def denoise_local_bayes(
    work: np.ndarray,
    header,
    *,
    device: str = "auto",
    memo=None,
) -> tuple[np.ndarray, dict]:
    """Card-61 denoise on a linear RGB master (H, W, 3).  Returns (work, audit).

    Preconditions are enforced, not assumed (card 61 §18): the master must be RGB,
    CFA-equalised (``EQCFA``), and must carry stellar signal.  Each refusal names
    itself so the audit can never claim a denoise that did not happen (S31).

    ``memo`` (card 98) reuses the run's image statistics where the same
    array state is measured again (``measure_noise_ratio``'s original
    side); formulas are unchanged.
    """
    from astrostack.ai import local_bayes as lb

    if work.ndim != 3 or work.shape[-1] != 3:
        raise StackError(
            "local_bayes denoise refused: the master is not RGB (nothing to denoise)"
        )
    if not bool(header.get("EQCFA", False)):
        raise StackError(
            "local_bayes denoise refused: the master was not CFA-equalised "
            "(EQCFA missing) - the channel cast would be denoised in, not out "
            "(card 61 §18, plan §14.21)"
        )
    if memo is not None:
        lum = memo.luma(work)
        finite = memo.finite(lum)
    else:
        lum = lb.luma(work)
        finite = np.isfinite(lum)
    nan_fraction = 1.0 - float(finite.mean())
    if nan_fraction > 0.5:
        raise StackError(
            "local_bayes denoise refused: more than half the master is NaN "
            f"(nan_fraction={nan_fraction:.3f}) - there is nothing to denoise"
        )
    # NaN is a STATE, not a value (card 50 / S22): statistics use finite samples
    # only, the holes are filled with the sky level for the transform, and the NaN
    # pattern is restored afterwards.  Measured need: a real stacked master made
    # np.median return NaN and the service refused a perfectly good image.
    if memo is not None:
        sky = memo.median(lum, finite) if finite.any() else float("nan")
        span = memo.robust_sigma(lum, finite)
    else:
        sky = float(np.median(lum[finite])) if finite.any() else float("nan")
        span = lb.robust_sigma(lum[finite])
    if not np.isfinite(span) or span <= 0:
        raise StackError("local_bayes denoise refused: degenerate sky (sigma <= 0)")
    if float(np.mean(np.abs(lum[finite] - sky) > 20.0 * span)) < 1e-4:
        raise StackError(
            "local_bayes denoise refused: no stellar signal above 20 sigma "
            "(star_integrity rule)"
        )
    if nan_fraction > 0.0:
        work_for_transform = np.array(work, dtype=np.float32, copy=True)
        work_for_transform[~finite] = np.float32(sky)
    else:
        work_for_transform = work

    resolved = device
    if resolved == "auto":
        try:
            from astrostack.ai.local_bayes_gpu import gpu_available

            resolved = "gpu" if gpu_available() else "cpu"
        except Exception:                      # cupy absent: loud, named fallback
            resolved = "cpu"
    started = time.perf_counter()
    if resolved == "gpu":
        from astrostack.ai.local_bayes_gpu import denoise_rgb_gpu

        out = denoise_rgb_gpu(work_for_transform)
    else:
        out = lb.denoise_rgb_fast(work_for_transform)
    elapsed = time.perf_counter() - started
    if nan_fraction > 0.0:
        out = np.array(out, dtype=np.float32, copy=True)
        out[~finite] = work[~finite]          # NaN state restored, never filled
    ratio = lb.measure_noise_ratio(work, out, memo=memo)
    audit = {
        "fwhm_ratio": _pinned_fwhm_ratio(work, out),
        "params": dict(lb.CANONICAL),
        "device": resolved,
        "noise_ratio": ratio,
        "seconds": round(elapsed, 3),
    }
    return np.ascontiguousarray(out, np.float32), audit


def apply_services(
    master: Path,
    options: ServiceOptions,
    *,
    stage_trace=None,
) -> ServiceResult:
    import time as _time_mod

    _ph: dict = {}
    _time = _time_mod
    _t_svc_marker = _time.perf_counter()
    """Run the requested post-stack chain on the master file (card 57 §2).

    Order matches the RAM pipeline exactly: palette → colour calibration →
    RL deconvolution (pre-save there, here master write-back), deblending
    (aux file only), auto-finish (its own file), preview export.  Only the
    palette/colour/RL stages touch the master's pixels, and only they trigger
    the atomic write-back.
    """
    master = Path(master)
    if not master.is_file():
        raise StackError(f"post-stack services: master not found: {master}")

    with open_fits(master, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
        header = hdus[0].header.copy()

    channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
    work = np.moveaxis(data, 0, -1) if channels_first else data
    is_rgb = work.ndim == 3 and work.shape[-1] == 3
    # Card 98: one statistics memo per services run.  The chain measures the
    # SAME array state more than once (the denoise preconditions and
    # measure_noise_ratio's original side); the memo reuses those values
    # bit-exactly and dies with the run, so a later run can never inherit
    # them.
    from astrostack.stats_memo import StatsMemo

    memo = StatsMemo()
    warnings: list[str] = []
    changed = False
    palette_applied = None
    color_info = None
    rl_info = None
    deblend_info = None
    applied: list[str] = []

    bayes_info = None
    if getattr(options, "local_bayes", False):
        strict = bool(getattr(options, "local_bayes_strict", True))
        try:
            _t_svc_marker = _time.perf_counter()
            work, bayes_info = denoise_local_bayes(
                work, header,
                device=getattr(options, "local_bayes_device", "auto"),
                memo=memo,
            )
        except StackError as exc:
            if strict:
                raise
            # The autonomous door must not be sunk by an advisory step, but it must
            # never pretend the step ran either (S31): name it in the header, the
            # warnings and the audit dict.
            reason = str(exc)
            msg = f"local_bayes skipped: {reason}"
            warnings.append(msg)
            header["BAYESK"] = ("skipped", reason[:60])
            print(f"astrostack: notice: {msg}", file=sys.stderr, flush=True)
            bayes_info = {"skipped": True, "reason": reason}
            applied.append("local_bayes_skipped")
    if bayes_info and not bayes_info.get("skipped"):
        header["BAYESY"] = (
            "local_bayes rad{} fw{} k{} gain{}".format(
                lb_constants()["radius"], lb_constants()["feather"],
                lb_constants()["k_sigma"], lb_constants()["gain"],
            ),
            "Card-61 analytic denoise (starlet BayesShrink + source mask)",
        )
        ratio = float(bayes_info.get("noise_ratio", float("nan")))
        # FITS cannot store NaN: each stamp falls back on its OWN sentinel, never on
        # the other one's (a mis-attached else once overwrote a good BAYESN with -1
        # whenever the PSF could not be measured).
        header["BAYESN"] = (
            (round(ratio, 4), "High-pass noise ratio after denoise")
            if np.isfinite(ratio)
            else (-1.0, "noise ratio not computable on this master")
        )
        fwhm_ratio = float(bayes_info.get("fwhm_ratio", float("nan")))
        if np.isfinite(fwhm_ratio):
            header["BAYESF"] = (round(fwhm_ratio, 4),
                                "PSF width ratio at pinned positions (S35)")
        header["BAYESD"] = (bayes_info["device"], "Denoise device used")
        applied.append("local_bayes")
        changed = True

    if options.palette:
        if not is_rgb:
            msg = (f"palette {options.palette} skipped: the master is "
                   "mono — there are no band planes to map")
            warnings.append(msg)
            print(f"astrostack: notice: {msg}", file=sys.stderr, flush=True)
        else:
            work = apply_palette(work, str(options.palette).upper())
            palette_applied = str(options.palette).upper()
            header["PALETTE"] = (palette_applied, "Narrowband palette mapping")
            applied.append("palette")
            changed = True

    pre_cc_work = None
    pre_cc_header = None
    if options.color_calibrate:
        if not is_rgb:
            msg = "colour calibration skipped: the master is mono"
            warnings.append(msg)
            print(f"astrostack: notice: {msg}", file=sys.stderr, flush=True)
        else:
            if options.auto_finish:
                # Preserve unclipped positive-sky linear master for auto-finish
                # (guarded_color_calibrate subtracts sky and clips negatives,
                # which disables _apply_preflat_2d and breaks denoiser tails).
                pre_cc_work = work.copy()
                pre_cc_header = header.copy()
            work, color_info = guarded_color_calibrate(work)
            applied.append("color_calibrate")
            changed = True

    if options.rl_iters is not None:
        improved, rl_info, warning = apply_rl(
            work, options.rl_iters, options.rl_psf_size
        )
        if warning is not None:
            warnings.append(warning)
            print(f"astrostack: warning: {warning}", file=sys.stderr, flush=True)
        else:
            work = improved
            header["RLITER"] = (
                int(options.rl_iters),
                "Richardson-Lucy iterations (TV-damped)",
            )
            header["RLPSF"] = (int(options.rl_psf_size), "RL Gaussian PSF size")
            applied.append("rl_deconv")
            changed = True

    if options.deblend:
        deblend_info = apply_deblend(
            work,
            options.deblend_min_distance,
            sources_path=master.with_name(master.stem + "_sources.fits"),
        )
        header["DEBLND"] = (1, "PAIS watershed deblending (see *_sources.fits)")
        applied.append("deblend")
        changed = True  # pixels identical, but the provenance card must land

    if changed:
        out = np.moveaxis(work, -1, 0) if channels_first else work
        header["SERVICES"] = (
            ",".join(applied), "post-stack services applied (card 57)",
        )
        _atomic_save_fits(master, out, header)

    finish_path = None
    if options.auto_finish:
        palette_name = (options.palette or "").strip().upper()
        if palette_name in PALETTES and palette_applied:
            msg = (f"auto-finish skipped: palette {palette_name} is the "
                   "colour convention — BE/SCNR would un-map it")
            warnings.append(msg)
            print(f"astrostack: notice: {msg}", file=sys.stderr, flush=True)
        else:
            try:
                _ph["local_bayes_s"] = round(
                    _time.perf_counter() - _t_svc_marker, 3)
                _t_svc_marker = _time.perf_counter()
                if pre_cc_work is not None and pre_cc_header is not None:
                    import tempfile as _tempfile
                    from astropy.io import fits as _fits_pre

                    with _tempfile.TemporaryDirectory(prefix="astrostack-precc-") as _cc_td:
                        _pre_src = Path(_cc_td) / master.name
                        _pre_arr = (
                            np.moveaxis(pre_cc_work, -1, 0)
                            if channels_first
                            else pre_cc_work
                        )
                        _fits_pre.PrimaryHDU(
                            data=np.asarray(_pre_arr, dtype=np.float32),
                            header=pre_cc_header,
                        ).writeto(_pre_src, overwrite=True)
                        finish_path = run_auto_finish(
                            master,
                            data.shape,
                            finish_scnr=options.finish_scnr,
                            finish_denoiser=options.finish_denoiser,
                            finish_denoise_luma=options.finish_denoise_luma,
                            finish_chroma_flatten=options.finish_chroma_flatten,
                            finish_chroma_denoise=options.finish_chroma_denoise,
                            finish_bg_model=options.finish_bg_model,
                            finish_bg_tile=options.finish_bg_tile,
                            export_saturation_boost=options.export_saturation_boost,
                            stage_trace=stage_trace,
                            crop_edges=options.finish_crop,
                            source_path=_pre_src,
                        )
                else:
                    finish_path = run_auto_finish(
                        master,
                        data.shape,
                        finish_scnr=options.finish_scnr,
                        finish_denoiser=options.finish_denoiser,
                        finish_denoise_luma=options.finish_denoise_luma,
                        finish_chroma_flatten=options.finish_chroma_flatten,
                        finish_chroma_denoise=options.finish_chroma_denoise,
                        finish_bg_model=options.finish_bg_model,
                        finish_bg_tile=options.finish_bg_tile,
                        export_saturation_boost=options.export_saturation_boost,
                        stage_trace=stage_trace,
                        crop_edges=options.finish_crop,
                    )
                applied.append("auto_finish")
            except Exception as exc:
                # Parity with the RAM door (process() caught _auto_finish
                # failures and continued): the stack is DONE — a cosmetic
                # chain must never take it down.  Loud and named, not silent.
                msg = f"auto-finish failed: {exc} — master is unchanged"
                warnings.append(msg)
                print(f"astrostack: warning: {msg}", file=sys.stderr, flush=True)

    export_paths: list[Path] = []
    starless_export_paths: list[Path] = []
    fmt = str(options.export_format or "none").lower()
    raw_nafnet = bool(getattr(options, "nafnet_starless", False))
    scene_auto = bool(getattr(options, "scene_regime_auto", False))
    nafnet_pinned = bool(getattr(options, "nafnet_starless_pinned", False))
    raw_spatial = bool(getattr(options, "spatial_deconv", False))
    spatial_pinned = bool(getattr(options, "spatial_deconv_pinned", False))

    # AP-40: Chronos-D4 single in-RAM classification on linear `work` (0 disk reads)
    scene_info_dict: Optional[dict[str, Any]] = None
    sc_obj = None
    if is_rgb and (scene_auto or raw_nafnet or raw_spatial or bool(options.auto_finish)):
        try:
            from astrostack.pilot.scene_classifier import ap40_header_cards, classify_scene

            sc_obj = classify_scene(
                work,
                filt=str(header.get("FILTER") or ""),
                regime=getattr(options, "scene_regime_info", None),
            )
            scene_info_dict = sc_obj.as_dict()
            for hk, (hv, hc) in ap40_header_cards(sc_obj).items():
                header[hk] = (hv, hc)
        except Exception as _ap40_exc:
            log.warning("AP-40 scene classification skipped (%s)", _ap40_exc)
            scene_info_dict = {"error": f"{type(_ap40_exc).__name__}: {_ap40_exc}", "scene_class": "UNCERTAIN", "decided_by": "ap40:error-fallback"}

    if scene_auto and not nafnet_pinned and sc_obj is not None:
        use_nafnet = bool(sc_obj.enable_nafnet_starless)
        wavelet_hdr_mode = str(sc_obj.wavelet_hdr_mode)
        deep_delta_d_max: Optional[float] = float(sc_obj.deep_stretch_delta_d_max)
        nafnet_decided_by = sc_obj.decided_by
    else:
        use_nafnet = raw_nafnet
        wavelet_hdr_mode = "auto"
        deep_delta_d_max = None
        nafnet_decided_by = "user pin" if nafnet_pinned else ("explicit_option" if raw_nafnet else "default_off")

    if scene_auto and not spatial_pinned and sc_obj is not None:
        use_spatial_deconv = str(sc_obj.scene_class) != "UNCERTAIN"
        spatial_decided_by = sc_obj.decided_by
    else:
        use_spatial_deconv = raw_spatial
        spatial_decided_by = "user pin" if spatial_pinned else ("explicit_option" if raw_spatial else "default_off")

    if not is_rgb and use_nafnet:
        warnings.append("nafnet_starless skipped: mono master has no RGB planes")
        use_nafnet = False
    if not is_rgb and use_spatial_deconv:
        warnings.append("spatial_deconv skipped: mono master has no RGB planes")
        use_spatial_deconv = False

    if scene_info_dict is not None:
        scene_info_dict["nafnet_decided_by"] = nafnet_decided_by
        scene_info_dict["nafnet_selected"] = bool(use_nafnet)
        scene_info_dict["nafnet_applied"] = False
        scene_info_dict["wavelet_hdr_engaged"] = False

    want_starless_export = use_nafnet and bool(getattr(options, "export_starless", False))
    nafnet_applied = False
    spatial_deconv_applied = False
    spatial_deconv_info: Optional[dict[str, Any]] = None
    ap41_holder: list[Any] = []
    sc_cls_for_ap41 = str(sc_obj.scene_class) if sc_obj is not None else None

    if finish_path is not None and Path(finish_path).exists() and sc_obj is not None:
        try:
            from astropy.io import fits as _fits_hdr
            from astrostack.pilot.scene_classifier import ap40_header_cards

            with _fits_hdr.open(finish_path, mode="update", memmap=False) as _fin_upd:
                for hk, (hv, hc) in ap40_header_cards(sc_obj).items():
                    _fin_upd[0].header[hk] = (hv, hc)
                _fin_upd.flush()
        except Exception as _hdr_exc:
            log.debug("AP-40 header stamp on finish_path skipped: %s", _hdr_exc)

    if use_nafnet or use_spatial_deconv or fmt in {"jpg", "png", "tiff", "tif", "both"}:
        from astropy.io import fits
        from astrostack.export import save_jpg_preview, save_png_preview, save_unit_image

        final = work
        export_hdr = header
        if finish_path is not None and Path(finish_path).exists():
            with fits.open(finish_path, memmap=False) as _fin_hdul:
                fin_arr = np.asarray(_fin_hdul[0].data, dtype=np.float32)
                export_hdr = _fin_hdul[0].header.copy()
            if fin_arr.ndim == 3 and fin_arr.shape[0] in (1, 3) and fin_arr.shape[-1] not in (1, 3):
                fin_arr = np.moveaxis(fin_arr, 0, -1)
            final = fin_arr

        if use_nafnet:
            from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator

            sep = NAFNetStarlessSeparator(
                use_gpu=bool(getattr(options, "nafnet_use_gpu", True)),
                use_tf32=0,
            )
            post_fn = None
            if use_spatial_deconv:
                from astrostack.ai.spatial_deconv import deconvolve_spatially_varying

                def _ap41_post_sep(hwc_arg: np.ndarray, sl_arg: np.ndarray, st_arg: np.ndarray):
                    dres = deconvolve_spatially_varying(
                        hwc_arg,
                        scene_class=sc_cls_for_ap41,
                        starless_lin=sl_arg,
                        stars_lin=st_arg,
                        measure_after=True,
                        use_gpu=bool(getattr(options, "spatial_deconv_use_gpu", getattr(options, "nafnet_use_gpu", True))),
                    )
                    ap41_holder.append(dres)
                    if dres.ap41_mode.startswith("SKIP") or dres.starless_image is None:
                        return hwc_arg, sl_arg, st_arg, {"ap41_mode": dres.ap41_mode}
                    fin_arg = np.isfinite(dres.image).all(axis=2, keepdims=True)
                    st_new = np.where(fin_arg, dres.image - dres.starless_image, np.nan).astype(np.float32)
                    return dres.image, dres.starless_image, st_new, {"ap41_mode": dres.ap41_mode}

                post_fn = _ap41_post_sep

            # NAFNet v3c.1 separation: recomposed_01 is the Exact Unscreen output;
            # starless_01 / starless_lin hold the pre-recomposition repaired Starless layer.
            dual_res = sep.separate_dual_range(
                final,
                tile=768,
                overlap=32,
                bright_repass=True,
                starless_deep=True,
                scnr_amount=float(options.finish_scnr),
                wavelet_hdr_mode=wavelet_hdr_mode,
                deep_stretch_delta_d_max=deep_delta_d_max,
                post_separation_fn=post_fn,
            )
            nafnet_applied = True
            if scene_info_dict is not None:
                scene_info_dict["nafnet_applied"] = True
            if ap41_holder:
                from astrostack.ai.spatial_deconv import ap41_header_cards

                for hk, (hv, hc) in ap41_header_cards(ap41_holder[0]).items():
                    export_hdr[hk] = (hv, hc)
                    header[hk] = (hv, hc)
            main_01 = np.nan_to_num(dual_res.recomposed_01, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
            sl_01 = np.nan_to_num(dual_res.starless_01, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
            sl_lin = dual_res.starless_lin

            if fmt in {"jpg", "both"}:
                p_main = master.with_suffix(".jpg")
                save_unit_image(main_01, p_main, bit_depth=8)
                export_paths.append(p_main)
                if want_starless_export:
                    p_sl = master.with_name(f"{master.stem}_starless.jpg")
                    save_unit_image(sl_01, p_sl, bit_depth=8)
                    export_paths.append(p_sl)
                    starless_export_paths.append(p_sl)
            if fmt in {"png", "both"}:
                p_main = master.with_suffix(".png")
                save_unit_image(main_01, p_main, bit_depth=16)
                export_paths.append(p_main)
                if want_starless_export:
                    p_sl = master.with_name(f"{master.stem}_starless.png")
                    save_unit_image(sl_01, p_sl, bit_depth=16)
                    export_paths.append(p_sl)
                    starless_export_paths.append(p_sl)
            if fmt in {"tiff", "tif"}:
                ext_t = ".tif" if fmt == "tif" else ".tiff"
                p_main = master.with_suffix(ext_t)
                save_unit_image(main_01, p_main, bit_depth=16)
                export_paths.append(p_main)
                if want_starless_export:
                    p_sl = master.with_name(f"{master.stem}_starless{ext_t}")
                    save_unit_image(sl_01, p_sl, bit_depth=16)
                    export_paths.append(p_sl)
                    starless_export_paths.append(p_sl)
            if fmt in {"none", "fits"} and want_starless_export:
                p_sl = master.with_name(f"{master.stem}_starless.fits")
                save_unit_image(sl_lin, p_sl, fits_header=export_hdr)
                export_paths.append(p_sl)
                starless_export_paths.append(p_sl)
        else:
            if use_spatial_deconv and is_rgb:
                from astrostack.ai.spatial_deconv import ap41_header_cards, deconvolve_spatially_varying

                dres = deconvolve_spatially_varying(
                    final,
                    scene_class=sc_cls_for_ap41,
                    measure_after=True,
                    use_gpu=bool(getattr(options, "spatial_deconv_use_gpu", getattr(options, "nafnet_use_gpu", True))),
                )
                ap41_holder.append(dres)
                if not dres.ap41_mode.startswith("SKIP"):
                    final = dres.image
                for hk, (hv, hc) in ap41_header_cards(dres).items():
                    export_hdr[hk] = (hv, hc)
                    header[hk] = (hv, hc)

            # AP-40 decoupled Wavelet HDR (AP-36a): runs independently on luminous
            # COMPACT_GALAXY_STARFIELD (e.g. M 31 core) when core reaches clip threshold,
            # while UNCERTAIN keeps pixels bit-identical (max |Delta| == 0.0) to default.
            hdr_01 = None
            if (
                scene_auto
                and is_rgb
                and sc_obj is not None
                and sc_obj.scene_class == "COMPACT_GALAXY_STARFIELD"
                and wavelet_hdr_mode == "auto"
                and fmt in {"jpg", "png", "tiff", "tif", "both"}
            ):
                from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr
                from astrostack.stretch import auto_ghs_stretch, background_neutralization

                fin_in, _ = background_neutralization(np.nan_to_num(final, nan=0.0).astype(np.float32), clip_negative=False)
                stretched_cand = np.clip(auto_ghs_stretch(fin_in, snr_adaptive=True), 0.0, 1.0).astype(np.float32)
                hdr_res = gamut_ceiling_wavelet_hdr(stretched_cand, auto_only=True)
                if hdr_res.engaged:
                    hdr_01 = np.clip(hdr_res.image, 0.0, 1.0).astype(np.float32)
                    if scene_info_dict is not None:
                        scene_info_dict["wavelet_hdr_engaged"] = True

            if hdr_01 is not None:
                if fmt in {"jpg", "both"}:
                    path = master.with_suffix(".jpg")
                    save_unit_image(hdr_01, path, bit_depth=8)
                    export_paths.append(path)
                if fmt in {"png", "both"}:
                    path = master.with_suffix(".png")
                    save_unit_image(hdr_01, path, bit_depth=8)
                    export_paths.append(path)
                if fmt in {"tiff", "tif"}:
                    ext_t = ".tif" if fmt == "tif" else ".tiff"
                    path = master.with_suffix(ext_t)
                    save_unit_image(hdr_01, path, bit_depth=16)
                    export_paths.append(path)
            else:
                if fmt in {"jpg", "both"}:
                    path = master.with_suffix(".jpg")
                    save_jpg_preview(
                        final, path,
                        stretch_method="auto_ghs",
                        saturation_boost=options.export_saturation_boost,
                    )
                    export_paths.append(path)
                if fmt in {"png", "both"}:
                    path = master.with_suffix(".png")
                    save_png_preview(
                        final, path,
                        saturation_boost=options.export_saturation_boost,
                    )
                    export_paths.append(path)
                if fmt in {"tiff", "tif"}:
                    from astrostack.stretch import auto_ghs_stretch

                    ext_t = ".tif" if fmt == "tif" else ".tiff"
                    path = master.with_suffix(ext_t)
                    stretched_t = np.clip(auto_ghs_stretch(np.nan_to_num(final, nan=0.0), snr_adaptive=True), 0.0, 1.0)
                    save_unit_image(stretched_t, path, bit_depth=16)
                    export_paths.append(path)

    if ap41_holder:
        dres0 = ap41_holder[0]
        spatial_deconv_applied = not str(dres0.ap41_mode).startswith("SKIP")
        spatial_deconv_info = {
            **dres0.as_dict(),
            "selected": bool(use_spatial_deconv),
            "applied": bool(spatial_deconv_applied),
            "decided_by": spatial_decided_by,
        }
        try:
            from astropy.io import fits as _fits_ap41
            from astrostack.ai.spatial_deconv import ap41_header_cards

            cards_41 = ap41_header_cards(dres0)
            for _tgt_path in (master, finish_path):
                if _tgt_path is not None and Path(_tgt_path).exists():
                    with _fits_ap41.open(_tgt_path, mode="update", memmap=False) as _hd_upd:
                        for hk, (hv, hc) in cards_41.items():
                            _hd_upd[0].header[hk] = (hv, hc)
                        _hd_upd.flush()
        except Exception as _ap41_hdr_exc:
            log.debug("AP-41 header stamp skipped: %s", _ap41_hdr_exc)
    elif use_spatial_deconv or raw_spatial or scene_auto:
        spatial_deconv_info = {
            "ap41_mode": "SKIP_UNCERTAIN" if (sc_obj is not None and str(sc_obj.scene_class) == "UNCERTAIN") else "SKIP",
            "skip_reason": "uncertain_regime" if (sc_obj is not None and str(sc_obj.scene_class) == "UNCERTAIN") else ("disabled_by_pin" if spatial_pinned else "not_run"),
            "selected": bool(use_spatial_deconv),
            "applied": False,
            "decided_by": spatial_decided_by,
        }

    _ph.setdefault("local_bayes_s", 0.0)
    _ph["auto_finish_s"] = round(_time.perf_counter() - _t_svc_marker, 3)
    _ph["exports_s"] = 0.0
    return ServiceResult(
        master=master,
        phase_wall_s=dict(_ph),
        local_bayes=bayes_info,
        palette=palette_applied,
        color_cal=color_info,
        rl=rl_info,
        deblend=deblend_info,
        finish_path=finish_path,
        export_paths=tuple(export_paths),
        starless_export_paths=tuple(starless_export_paths),
        warnings=tuple(warnings),
        scene_classification=scene_info_dict,
        nafnet_applied=nafnet_applied,
        spatial_deconv=spatial_deconv_info,
        spatial_deconv_applied=spatial_deconv_applied,
    )
