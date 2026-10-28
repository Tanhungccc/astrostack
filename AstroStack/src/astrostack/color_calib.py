"""Color calibration for OSC astrophotography stacks.

Two stages, mirroring Siril's workflow:
1. Background neutralization: model the sky background per channel
   (median of low-brightness pixels, excluding star pixels) and equalize
   the three channels so the sky is neutral gray.
2. Star white balance: measure the R/G/B flux ratios of the brightest
   stars and rescale so the star-mean color matches the expected
   stellar photospheric ratio (solar-like, close to the green channel).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ColorCalibrationResult:
    rgb: np.ndarray
    background_per_channel: tuple[float, float, float]
    white_balance_gains: tuple[float, float, float]
    n_stars_used: int


def _background_estimate(channel: np.ndarray, clip_percentile: float = 25.0) -> float:
    """Robust sky background: median of pixels below the clip percentile
    of the image brightness, avoiding stars and nebulosity."""
    lum = channel
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return 0.0
    thresh = np.percentile(finite, clip_percentile)
    sky = finite[finite <= thresh]
    if sky.size == 0:
        return float(np.median(finite))
    return float(np.median(sky))


def neutralize_background(rgb: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Equalize channel backgrounds by subtracting each channel's own
    sky pedestal so the sky sits at a common level (zero).

    This preserves the relative channel balance of the stars and
    nebulosity — it only removes the additive sky offset, not the
    multiplicative channel imbalance (handled by star_white_balance).
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    bg = tuple(_background_estimate(rgb[..., c]) for c in range(3))

    out = rgb.astype(np.float32, copy=True)
    for c in range(3):
        out[..., c] = out[..., c] - bg[c]

    return out, bg


def _detect_bright_stars(
    luminance: np.ndarray,
    n_stars: int = 200,
    min_separation: int = 20,
    bg_sigma: float = 5.0,
) -> list[tuple[float, float]]:
    """Detect star centroids on the luminance image via local-maximum
    detection above bg + bg_sigma * MAD. Returns (x, y) list sorted by
    brightness desc."""
    from scipy.ndimage import maximum_filter

    finite = luminance[np.isfinite(luminance)]
    if finite.size == 0:
        return []
    bg = float(np.median(finite))
    mad = float(np.median(np.abs(finite - bg))) * 1.4826
    thresh = bg + bg_sigma * max(mad, 1e-6)

    mask = luminance > thresh
    local_max = maximum_filter(luminance, size=min_separation)
    peaks = mask & (luminance == local_max) & np.isfinite(luminance)

    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        return []
    intensities = luminance[ys, xs]
    order = np.argsort(intensities)[::-1][:n_stars]
    return [(float(xs[i]), float(ys[i])) for i in order]


def _aperture_flux(rgb: np.ndarray, x: float, y: float, r_apt: int = 6, r_ann: int = 12) -> tuple[float, float, float] | None:
    """Aperture photometry: sum inside r_apt minus scaled annulus
    (r_apt..r_ann) background, per channel."""
    h, w = rgb.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if xi - r_ann < 0 or yi - r_ann < 0 or xi + r_ann >= w or yi + r_ann >= h:
        return None

    yy, xx = np.ogrid[yi - r_ann:yi + r_ann + 1, xi - r_ann:xi + r_ann + 1]
    dist2 = (xx - x) ** 2 + (yy - y) ** 2
    apt = dist2 <= r_apt * r_apt
    ann = (dist2 > r_apt * r_apt) & (dist2 <= r_ann * r_ann)

    fluxes = []
    for c in range(3):
        sub = rgb[yi - r_ann:yi + r_ann + 1, xi - r_ann:xi + r_ann + 1, c]
        sky = float(np.median(sub[ann])) if np.any(ann) else 0.0
        flux = float(np.sum(sub[apt] - sky))
        if not np.isfinite(flux) or flux <= 0:
            return None
        fluxes.append(flux)
    return fluxes[0], fluxes[1], fluxes[2]


def _gray_world_fallback(rgb: np.ndarray, clip_high: float = 0.95) -> tuple[float, float, float]:
    """Gray world fallback for the post-neutralization image.

    After background neutralization the sky sits near zero, so we compare the
    per-channel mean of *positive* (above-sky) signal — i.e. the object flux —
    instead of the image mean. Works for nebula-dominated fields with no
    detectable stars. Uniform images collapse to identity gains (nothing to
    balance)."""
    gains = []
    for c in range(3):
        finite = rgb[..., c][np.isfinite(rgb[..., c])]
        positive = finite[finite > 0]
        if positive.size < 10:
            gains.append(0.0)
            continue
        hi = np.percentile(positive, clip_high * 100)
        core = positive[positive <= hi]
        gains.append(float(np.mean(core)) if core.size else float(np.mean(positive)))

    max_gain = max(gains)
    if not np.isfinite(max_gain) or max_gain < 1e-6:
        return (1.0, 1.0, 1.0)
    return tuple(max_gain / g if g > 1e-6 else 1.0 for g in gains)


def star_white_balance(
    rgb: np.ndarray,
    n_stars: int = 200,
    reference_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    enable_fallback: bool = True,
    bg_sigma_fallback: float = 3.0,
) -> tuple[np.ndarray, tuple[float, float, float], int]:
    """Measure mean flux ratios of the brightest stars and rescale so
    the average star matches the reference color (default: equal-energy
    white, i.e. mean star = neutral).

    For most RGB stacks a neutral average is a good first-order fix —
    the same as Siril's "average reference" option.

    New: Falls back to relaxed detection + gray world if < 10 stars found."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    luminance = rgb[..., 1].copy()
    stars = _detect_bright_stars(luminance, n_stars=n_stars)

    # First fallback: retry with lower threshold
    if len(stars) < 10 and enable_fallback and bg_sigma_fallback < 5.0:
        logger.info("Only %d stars at sigma=5.0, retrying with sigma=%.1f", len(stars), bg_sigma_fallback)
        stars = _detect_bright_stars(luminance, n_stars=n_stars, bg_sigma=bg_sigma_fallback)

    if len(stars) < 10:
        if enable_fallback:
            logger.warning("Star WB: only %d stars found; falling back to gray world assumption", len(stars))
            # Gray world must run on pre-neutralization data (raw rgb argument),
            # not on the already-subtracted image — pass the caller's array.
            gray_gains = _gray_world_fallback(rgb)
            out = rgb.astype(np.float32, copy=True)
            for c in range(3):
                out[..., c] *= gray_gains[c]
            return out, gray_gains, len(stars)
        else:
            logger.warning("Star WB: only %d stars found; skipping", len(stars))
            return rgb, (1.0, 1.0, 1.0), len(stars)

    ratios = []
    for x, y in stars:
        f = _aperture_flux(rgb, x, y)
        if f is None:
            continue
        ratios.append((f[0] / f[1], f[2] / f[1]))  # R/G, B/G

    if len(ratios) < 10:
        logger.warning("Star WB: only %d photometric stars; skipping", len(ratios))
        return rgb, (1.0, 1.0, 1.0), len(ratios)

    ratios = np.asarray(ratios)
    # Robust mean via trimmed median (drop 10% tails)
    def robust(v):
        lo, hi = np.percentile(v, (10.0, 90.0))
        core = v[(v >= lo) & (v <= hi)]
        return float(np.median(core)) if core.size else float(np.median(v))

    r_over_g = robust(ratios[:, 0])
    b_over_g = robust(ratios[:, 1])

    target_r_over_g = reference_color[0] / reference_color[1]
    target_b_over_g = reference_color[2] / reference_color[1]

    gain_r = target_r_over_g / max(r_over_g, 1e-6)
    gain_b = target_b_over_g / max(b_over_g, 1e-6)
    gain_g = 1.0

    out = rgb.astype(np.float32, copy=True)
    out[..., 0] *= gain_r
    out[..., 1] *= gain_g
    out[..., 2] *= gain_b

    return out, (gain_r, gain_g, gain_b), len(ratios)


def color_calibrate(
    rgb: np.ndarray,
    n_stars: int = 200,
    reference_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    enable_fallback: bool = True,
    bg_sigma_fallback: float = 3.0,
) -> ColorCalibrationResult:
    """Full color calibration: background neutralization + star WB.

    Args:
        enable_fallback: If True (default), use gray world when < 10 stars found
        bg_sigma_fallback: Retry star detection with this sigma if first attempt fails (default 3.0)
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    neutralized, bg = neutralize_background(rgb)
    calibrated, gains, n_used = star_white_balance(
        neutralized,
        n_stars=n_stars,
        reference_color=reference_color,
        enable_fallback=enable_fallback,
        bg_sigma_fallback=bg_sigma_fallback,
    )
    return ColorCalibrationResult(
        rgb=calibrated,
        background_per_channel=bg,
        white_balance_gains=gains,
        n_stars_used=n_used,
    )


__all__ = [
    "ColorCalibrationResult",
    "neutralize_background",
    "star_white_balance",
    "color_calibrate",
]
