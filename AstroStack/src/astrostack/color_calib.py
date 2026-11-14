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
    Delegates to :func:`astrostack.stretch.background_neutralization`
    (below-median sky estimator); the pedestals are returned for the
    FITS header, most-negative first.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    from astrostack.stretch import background_neutralization as _neutralize

    out, bg = _neutralize(np.asarray(rgb, dtype=np.float32))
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
    (r_apt..r_ann) background, per channel.

    Legacy-compatible wrapper over :func:`astrostack.photometry.measure_star_photometry`.
    Returns None when the measurement is unusable or any channel flux is
    non-finite/non-positive (matching historical behavior).
    """
    from astrostack.photometry import PhotometryParams, measure_star_photometry

    params = PhotometryParams(
        r_aperture=float(r_apt),
        r_in_annulus=float(r_apt),
        r_out_annulus=float(r_ann),
        min_snr=0.0,
        crowd_sep_px=None,
    )
    m = measure_star_photometry(rgb, [(float(x), float(y))], params=params)[0]
    if not m.usable:
        return None
    flux = m.flux
    if any((not np.isfinite(f)) or f <= 0.0 for f in flux):
        return None
    return (float(flux[0]), float(flux[1]), float(flux[2]))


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


def apply_post_colour(
    input_path, output_path, method: str = "star-wb", wcs=None, overwrite: bool = True,
    plate_rms_arcsec: float | None = None, gaia_mag_limit: float = 18.0,
):
    """Post-process colour calibration on a saved FITS (Siril CC/SPCC step).

    Methods:
    - ``"star-wb"``: offline star white balance + background neutralisation.
    - ``"pcc"``: Gaia photometric colour calibration — needs a WCS (from the
      FITS header or an offline plate solve) and ``astroquery`` for the
      catalog query (Gaia results are cached locally after the first
      online query); falls back to ``"star-wb"`` automatically when the
      query or matching fails.

    ``plate_rms_arcsec``: rms of the plate solution — the PCC match radius
    auto-scales to 3x this value (floored at 3") so pixel-scale solutions
    still match.

    The provenance header is preserved and a COLMETH card records the
    method actually used.
    """
    from pathlib import Path as _Path

    import numpy as np
    from astropy.io import fits as _fits

    src = _Path(input_path)
    dst = _Path(output_path)
    with _fits.open(src, mode="readonly", memmap=False) as hdus:
        data = hdus[0].data
        header = hdus[0].header.copy()
    if data is None:
        raise ValueError(f"No image data in {src}")
    data = np.asarray(data, dtype=np.float32)
    channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
    rgb = np.moveaxis(data, 0, -1) if channels_first else data

    method_used = method
    if method == "pcc":
        if wcs is None and any(k in header for k in ("CTYPE1", "CRVAL1")):
            from astropy.wcs import WCS

            wcs = WCS(header)
        if wcs is None:
            logger.warning("PCC needs a WCS — falling back to star-wb")
            method_used = "star-wb"
        else:
            try:
                from astrostack.photometric_calib import (
                    photometric_color_calibration,
                )

                # Match radius scales with the plate solution: 3" floor,
                # else 3x the solve rms (a 4.6"-rms solve cannot match at 3").
                match_r = (
                    max(3.0, 3.0 * float(plate_rms_arcsec))
                    if plate_rms_arcsec else 3.0
                )
                result = photometric_color_calibration(
                    rgb, wcs, match_radius_arcsec=match_r,
                    gaia_mag_limit=gaia_mag_limit,
                    fallback_method="star_wb",
                )
                rgb = result.rgb
                method_used = f"pcc-{result.method}"
                header["PCCNMT"] = int(result.n_matches)
                header["PCCMAG"] = float(gaia_mag_limit)
                logger.info(
                    "PCC: method=%s matches=%d", result.method, result.n_matches
                )
            except Exception as exc:
                logger.warning("PCC failed (%s) — falling back to star-wb", exc)
                method_used = "star-wb"
    if method_used == "star-wb":
        result = color_calibrate(rgb)
        rgb = result.rgb
        header["COLNST"] = int(result.n_stars_used)

    header["COLMETH"] = str(method_used)
    out = np.moveaxis(rgb, -1, 0).astype(np.float32) if channels_first else rgb
    _fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(
        dst, overwrite=overwrite
    )
    return dst, method_used
