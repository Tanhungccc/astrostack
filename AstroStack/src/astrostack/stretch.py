"""Non-linear display stretches with colour-ratio preservation.

Implements the two-stage pipeline the teacher's notes describe:

1.  Background neutralisation — match per-channel medians so the sky is
    neutral grey before any stretch (otherwise the stretch bakes the cast in).
2.  Colour-preserving stretch — the curve is evaluated **once** on the
    luminance ``L`` to get a per-pixel gain ``K = S(L) / L``; that single ``K``
    multiplies R, G and B.  Channel ratios (hue/saturation) are therefore
    locked; only intensity grows.  Stretching R/G/B independently drives every
    channel toward 1.0 (white) and is exactly what bleaches orange stars and
    red H-alpha into white blobs.

Stretches provided:

- ``ghs`` — Generalised Hyperbolic Stretch, normalised asinh curve with
  symmetry point ``SP`` (where the curve bends hardest, put near the sky
  level) and strength ``D``::

      S(x) = (asinh(D·(x-SP)) - asinh(D·(0-SP)))
           / (asinh(D·(1-SP)) - asinh(D·(0-SP)))

- ``asinh`` — classic screen transfer function ``arcsinh(a·L)/arcsinh(a)``.
- ``mtf`` — PixInsight/Siril midtones transfer function (legacy export path).

All functions are pure NumPy over float tiles; no C++ toolchain required.
NaN/Inf pixels pass through as NaN and are only materialised to 0 at the
final uint8 quantisation step.
"""

from __future__ import annotations

import numpy as np


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Perceived-brightness luminance (Rec.709) of an (H, W, 3) image."""
    rgb = np.asarray(rgb, dtype=np.float32)
    return (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).astype(np.float32, copy=False)


def _sky_pedestal(finite: np.ndarray, n_bins: int = 256) -> float:
    """Sky level = mode (histogram peak) of the below-median pixels.

    Real-data finding (NGC 7293 chain C, 2026-10-31): stacks with large
    registration shifts carry black no-data borders (25 % of pixels at
    exactly 0).  The old estimator — the median of the below-median half —
    collapsed onto that border spike, returned a pedestal of 0 and left the
    light-pollution sky glow completely uncorrected (B/G background 1.43).
    The histogram MODE of the lower half sits on the sky hump itself; a
    lone zero/low spike at the bottom (no-data border) is skipped before
    taking the mode.  For a clean sky the lower half of a Gaussian hump is
    monotonically increasing, so the mode never sits in the bottom bin and
    the spike-skip never triggers.
    """
    med = float(np.median(finite))
    lower = finite[finite <= med]
    if lower.size == 0:
        return med
    lo = float(np.min(lower))
    if med - lo < 1e-6:
        return float(np.median(lower))
    hist, edges = np.histogram(lower, bins=n_bins, range=(lo, med))
    peak = int(np.argmax(hist))
    if peak == 0:
        # A no-data spike (exact-zero border) piles into the bottom bin.
        # Skip the descending leading run, then take the mode of the rest —
        # that is the sky hump.
        i = 0
        while i + 1 < n_bins and hist[i] > 2.0 * max(hist[i + 1], 1):
            i += 1
        if i + 1 < n_bins:
            peak = int(np.argmax(hist[i + 1:])) + i + 1
    return float(0.5 * (edges[peak] + edges[peak + 1]))


def background_neutralization(
    rgb: np.ndarray,
    *,
    clip_negative: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Remove the per-channel sky pedestal (sky -> neutral grey).

    The sky level of each channel is the MODE of the below-median pixels
    (the peak of the sky hump, excluding stars/nebulosity and any black
    no-data borders from large registration shifts), and that pedestal is
    subtracted.  All channels are brought to ~0, so the sky is neutral grey
    *without* rescaling anything above it: channel ratios of stars and
    nebulosity are untouched.

    ``clip_negative=True`` (default, backward-compatible) clips the result
    at 0 — negative light does not exist, and keeping it would poison the
    luminance gain ``K = S(L)/L`` used by the GHS/asinh stretch paths and
    flip the sky's hue.  ``clip_negative=False`` (Siril float path) keeps
    the negative tail below the pedestal: on a high-gain MTF render the
    clipped floor otherwise lifts the whole sky into a grey plateau and
    compresses the faintest structure (measured on F50: with clip the
    rendered darkest sky sits at 0.12–0.20, without it at 0.08 and the
    cross-channel tint disappears).

    Narrowband note (dual-band / H-alpha): the band that carries the nebula
    (usually R) has a fat bright tail that drags a plain median upward, so a
    naive median pedestal would *subtract nebulosity as if it were sky* and
    bleach the red band out of existence.  The mode-of-sky-hump estimator
    keeps the pedestal on the sky hump, protecting the emission tail.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}.")
    pedestals: list[float] = []
    for channel in range(3):
        finite = img[..., channel][np.isfinite(img[..., channel])]
        if finite.size == 0:
            pedestals.append(0.0)
            continue
        pedestals.append(_sky_pedestal(finite))
    out = img.copy()
    for channel, pedestal in enumerate(pedestals):
        out[..., channel] -= pedestal
    if clip_negative:
        out = np.maximum(out, 0.0)
    return out.astype(np.float32, copy=False), (
        pedestals[0],
        pedestals[1],
        pedestals[2],
    )


def ghs_curve(
    x: np.ndarray,
    stretch_factor: float,
    symmetry_point: float,
) -> np.ndarray:
    """Normalised GHS curve mapping [0, 1] -> [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    d = float(stretch_factor)
    sp = float(symmetry_point)
    if not np.isfinite(d) or d <= 0:
        raise ValueError(f"stretch_factor D must be finite and > 0, got {stretch_factor!r}.")
    if not np.isfinite(sp) or not 0.0 <= sp <= 1.0:
        raise ValueError(f"symmetry point SP must be in [0, 1], got {symmetry_point!r}.")
    base = np.arcsinh(d * (0.0 - sp))
    norm = np.arcsinh(d * (1.0 - sp)) - base
    if norm == 0.0:
        raise ValueError(f"Degenerate GHS normalisation (D={d}, SP={sp}).")
    return ((np.arcsinh(d * (x - sp)) - base) / norm).astype(np.float64)


def asinh_curve(x: np.ndarray, stretch_factor: float = 10.0) -> np.ndarray:
    """Classic arcsinh screen transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    a = float(stretch_factor)
    if not np.isfinite(a) or a <= 0:
        raise ValueError(f"stretch_factor must be finite and > 0, got {stretch_factor!r}.")
    return (np.arcsinh(a * x) / np.arcsinh(a)).astype(np.float64)


def neutralize_chain(
    rgb: np.ndarray,
    scnr_amount: float = 0.5,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Default display neutralizing chain (item 27): SCNR -> neutralize.

    Order follows Siril/PixInsight canon: SCNR (green-cast removal) first on
    the linear data — it only ever lowers G, so running it before the
    pedestal subtraction lets the subsequent neutralization place the sky at
    ~0 on the corrected channels; a second neutralization after SCNR is
    numerically redundant (measurably identical up to clip/rounding).
    Neutralization keeps the negative tail (``clip_negative=False``): on a
    high-gain MTF render a hard floor at 0 lifts the rendered sky into a
    grey plateau and leaves a cross-channel tint (measured on F50: clipped
    chain renders sky at 0.12–0.20 with B/G mismatch; no-clip at ~0.08,
    balanced).  Returns ``(rgb, pedestals)`` of the single neutralization.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}.")
    if scnr_amount:
        img = scnr_green(img, amount=scnr_amount)
    out, pedestals = background_neutralization(img, clip_negative=False)
    return out, pedestals


def mtf_curve(x: np.ndarray, midtones: float = 0.18) -> np.ndarray:
    """PixInsight/Siril midtones transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    mid = float(np.clip(midtones, 1e-6, 1.0 - 1e-6))
    num = (mid - 1.0) * x
    den = (2.0 * mid - 1.0) * x - mid
    return np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)


def _shared_normalise(
    image: np.ndarray,
    shadows_percentile: float,
    highlights_percentile: float = 99.9,
    lo_value: float | None = None,
    hi_value: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Normalise RGB/grey to [0, 1] with ONE limit pair from the luminance.

    Per-channel limits are what bleach colour (each channel stretched to fill
    [0, 1] independently -> everything tends to white).  Limits come from the
    luminance histogram so channel ratios survive.  ``lo_value``/``hi_value``
    override the percentile-derived pair (used by the ASIF auto mode, which
    derives its black point from median - 2.8*sigma_MAD instead).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        samples = img[np.isfinite(img)]
    elif img.ndim == 3 and img.shape[2] == 3:
        lum = luminance(np.where(np.isfinite(img), img, np.nan))
        samples = lum[np.isfinite(lum)]
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")
    if samples.size == 0:
        raise ValueError("No finite pixels to stretch.")
    lo = (
        float(lo_value)
        if lo_value is not None
        else float(np.percentile(samples, shadows_percentile))
    )
    hi = (
        float(hi_value)
        if hi_value is not None
        else float(np.percentile(samples, highlights_percentile))
    )
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(samples))
        hi = float(np.max(samples))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32), lo, hi


def color_preserving_stretch(
    image: np.ndarray,
    method: str = "ghs",
    shadows_percentile: float = 3.0,
    highlights_percentile: float = 99.9,
    stretch_factor: float = 5.0,
    symmetry_point: float = 0.05,
    midtones: float = 0.18,
    neutralize: bool = True,
    shadows_value: float | None = None,
    highlights_value: float | None = None,
) -> np.ndarray:
    """Stretch to [0, 1] float, preserving colour ratios.

    ``method`` is ``"ghs"`` | ``"asinh"`` | ``"mtf"``.  The curve is applied
    to the luminance only; per-pixel gain ``K = S(L)/L`` rescales RGB.
    Grey (H, W) input returns a grey (H, W) stretch.
    """
    img = np.asarray(image, dtype=np.float32)
    mono = img.ndim == 2
    if mono:
        rgb = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = img
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")

    if neutralize:
        rgb, _ = background_neutralization(np.where(np.isfinite(rgb), rgb, np.nan))

    if shadows_value is not None or highlights_value is not None:
        # Explicit override limits must be sane — the downstream fallback to
        # min/max is intended for the *derived* percentile pair, not for
        # caller-supplied values.  A degenerate pair would otherwise change
        # normalization semantics silently (digest 48 A8).
        lo_in = shadows_value if shadows_value is not None else 0.0
        hi_in = highlights_value if highlights_value is not None else 1.0
        if not np.isfinite(lo_in) or not np.isfinite(hi_in) or hi_in <= lo_in:
            raise ValueError(
                f"Invalid shadow/highlight value pair "
                f"({shadows_value}, {highlights_value}): limits must be "
                f"finite and strictly increasing."
            )

    normed, _, _ = _shared_normalise(
        rgb, shadows_percentile, highlights_percentile,
        lo_value=shadows_value, hi_value=highlights_value,
    )
    lum = luminance(np.where(np.isfinite(normed), normed, 0.0))

    if method == "ghs":
        stretched_lum = ghs_curve(lum, stretch_factor, symmetry_point)
    elif method == "asinh":
        stretched_lum = asinh_curve(lum, stretch_factor)
    elif method == "mtf":
        stretched_lum = mtf_curve(lum, midtones)
    else:
        raise ValueError(f"Unknown stretch method: {method!r}.")

    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(lum > 1e-9, stretched_lum / np.maximum(lum, 1e-9), 0.0)
    out = np.clip(normed * gain[..., None], 0.0, 1.0).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    if mono:
        return luminance(out)
    return out


def stretch_to_8bit(
    image: np.ndarray,
    method: str = "ghs",
    shadows_percentile: float = 3.0,
    stretch_factor: float = 5.0,
    symmetry_point: float = 0.05,
    midtones: float = 0.18,
    neutralize: bool = True,
) -> np.ndarray:
    """Colour-preserving stretch quantised to uint8 (H, W[, 3])."""
    stretched = color_preserving_stretch(
        image,
        method=method,
        shadows_percentile=shadows_percentile,
        stretch_factor=stretch_factor,
        symmetry_point=symmetry_point,
        midtones=midtones,
        neutralize=neutralize,
    )
    return np.rint(np.clip(stretched * 255.0, 0.0, 255.0)).astype(np.uint8)


__all__ = [
    "luminance",
    "background_neutralization",
    "neutralize_chain",
    "ghs_curve",
    "asinh_curve",
    "mtf_curve",
    "color_preserving_stretch",
    "stretch_to_8bit",
]


def scnr_green(rgb: np.ndarray, amount: float = 0.6) -> np.ndarray:
    """FITS-level green reduction (Siril SCNR): blend G toward min(G, R, B).

    ``amount`` in [0, 1]: 0 = off, 1 = full clamp ``G = min(G, R, B)`` per
    pixel.  Removes the green cast light-pollution leaves in broadband
    stacks (skyglow is strongest in G for most sensors).  Display-agnostic:
    operates on the linear array, before any stretch.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {rgb.shape}.")
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount must be in [0, 1], got {amount!r}.")
    out = rgb.copy()
    gmin = np.minimum(out[..., 0], out[..., 2])
    out[..., 1] = (
        out[..., 1] * (1.0 - amount) + np.minimum(out[..., 1], gmin) * amount
    ).astype(np.float32)
    return out


def flatten_background_chroma(
    rgb: np.ndarray, tile: int = 128, order: int = 1,
) -> tuple[np.ndarray, dict]:
    """Remove the LARGE-SCALE chroma field from the sky background.

    Post-neutralization backgrounds still show purple/green mottling at
    100-500 px scales (measured ~1 ADU tile-to-tile on a 48-frame stack —
    visible after the 20-40x display stretch even though it is invisible
    in the linear data).  A gaussian cannot touch variation this broad.

    Method: median R-G and B-G are sampled per background tile (tiles
    dominated by below-median-luminance pixels, i.e. sky — nebula and
    stars are excluded so REAL colour is never flattened), a low-order
    polynomial surface is robustly fitted per chroma channel, and the
    surface is subtracted from R and B.  Small-scale colour (stars,
    nebula) is untouched by construction — only the smooth field goes.

    Returns (rgb, info dict with the fit rms before/after).
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    h, w, _ = rgb.shape
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Background-only, but NOT the clipped-at-0 floor: neutralization
    # clamps negatives to exactly 0, so the dimmest half carries no chroma
    # information at all (tile medians there are identically 0).  The
    # chroma field lives in the P10-P60 band — sky, above the clip.
    p10, p60 = np.percentile(lum, [10, 60])
    sky = (lum < p60) & (lum > p10)

    xs, ys, samples_rg, samples_bg = [], [], [], []
    for iy in range(h // tile):
        for ix in range(w // tile):
            sl = (slice(iy * tile, (iy + 1) * tile),
                  slice(ix * tile, (ix + 1) * tile))
            m = sky[sl]
            if m.mean() < 0.5:
                continue  # nebula/star-dominated tile — skip, protect colour
            rg = float(np.median((rgb[..., 0] - rgb[..., 1])[sl][m]))
            bg = float(np.median((rgb[..., 2] - rgb[..., 1])[sl][m]))
            xs.append((ix + 0.5) * tile)
            ys.append((iy + 0.5) * tile)
            samples_rg.append(rg)
            samples_bg.append(bg)
    info = {"tiles": len(xs)}
    if len(xs) < 6:
        info["status"] = "too few background tiles"
        return rgb, info

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    nx = xs / max(w - 1, 1)
    ny = ys / max(h - 1, 1)
    terms = [np.ones_like(nx), nx, ny]
    if order >= 2:
        terms += [nx * nx, nx * ny, ny * ny]
    A = np.stack(terms, axis=1)

    def robust_fit(resid):
        coef, *_ = np.linalg.lstsq(A, resid, rcond=None)
        fit = A @ coef
        r = resid - fit
        keep = np.abs(r) < 2.5 * (1.4826 * np.median(np.abs(r)) + 1e-6)
        if keep.all() or keep.sum() < 6:
            return coef, fit, r
        coef, *_ = np.linalg.lstsq(A[keep], resid[keep], rcond=None)
        return coef, A @ coef, resid - (A @ coef)

    yy, xx = np.mgrid[0:h, 0:w]
    nxg = xx / max(w - 1, 1)
    nyg = yy / max(h - 1, 1)
    out = rgb.copy()
    for ch, samples in ((0, samples_rg), (2, samples_bg)):
        coef, fit, resid = robust_fit(np.asarray(samples))
        info[f"ch{ch}_rms_before"] = float(np.std(resid + fit))
        info[f"ch{ch}_rms_after"] = float(np.std(resid))
        surface = (coef[0] + coef[1] * nxg + coef[2] * nyg)
        if order >= 2:
            surface += (coef[3] * nxg * nxg + coef[4] * nxg * nyg
                        + coef[5] * nyg * nyg)
        out[..., ch] -= surface.astype(np.float32)
    return out, info


