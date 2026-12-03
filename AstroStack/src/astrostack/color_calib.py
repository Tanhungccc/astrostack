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


def flatten_chromatic_sky(
    rgb: np.ndarray,
    *,
    tiles: int = 12,
    max_gain: float = 1.10,
) -> tuple[np.ndarray, dict]:
    """Per-channel 2-D sky model — the AP-18b cure (card 71).

    After the global equalisation the mean ratios are as neutral as Siril's
    (R/G 0.99955 vs 0.99890, card 54 §7); what remains is a SPATIAL field
    concentrated at the frame edges (B/G sd 0.00246 edge vs 0.00176 centre,
    worst tile at a corner 3.6x the sd, Siril shows none) — the signature of
    chromatic vignetting / dust, which no per-frame scalar gain can touch.
    Vignetting is multiplicative, so the model is a per-channel sky-flat:

        r_c(i,j) = sky_c(i,j) / sky_G(i,j)      on a coarse tile grid
        g_c(x,y) = median(r_c) / smooth(r_c)    (the SPATIAL field only —
                                                the global colour is kept)
        out_c    = rgb_c * g_c

    Nebulosity safety: only tiles at or below the luminance median (the sky,
    not the target — the same trick ``_delta_e_sky`` uses) enter the fit;
    brighter tiles receive the interpolated field.  Non-finite / non-positive
    tiles are excluded and filled from the smooth field.  Degenerate cases
    (too few sky tiles, frame too small) return the input UNCHANGED with a
    named reason — never a silent guess.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {img.shape}.")
    height, width = img.shape[:2]
    info: dict = {"tiles": int(tiles)}
    if height < tiles * 2 or width < tiles * 2:
        info.update(status="skipped(frame_too_small)")
        return img.copy(), info

    ys = np.linspace(0, height, tiles + 1).astype(int)
    xs = np.linspace(0, width, tiles + 1).astype(int)
    fin_all = np.isfinite(img).all(axis=2) & (img > 0).all(axis=2)
    lum_full = (
        np.float32(0.299) * img[..., 0]
        + np.float32(0.587) * img[..., 1]
        + np.float32(0.114) * img[..., 2]
    )
    sky = np.full((tiles, tiles, 3), np.nan, dtype=np.float64)
    for i in range(tiles):
        y0, y1 = ys[i], ys[i + 1]
        for j in range(tiles):
            x0, x1 = xs[j], xs[j + 1]
            m_b = fin_all[y0:y1, x0:x1]
            if int(m_b.sum()) < 32:
                continue
            sel = img[y0:y1, x0:x1][m_b]
            lum_pix = lum_full[y0:y1, x0:x1][m_b]
            dark = sel[lum_pix <= float(np.median(lum_pix))]
            if dark.shape[0] < 16:
                dark = sel
            sky[i, j] = np.median(dark, axis=0)
    usable = np.isfinite(sky).all(axis=2)
    if usable.sum() < max(6, tiles):
        info.update(status="skipped(too_few_sky_tiles)")
        return img.copy(), info

    with np.errstate(all="ignore"):
        ratio_r = sky[..., 0] / sky[..., 1]
        ratio_b = sky[..., 2] / sky[..., 1]

    # Tile centres in [-1, 1] for a well-conditioned quadratic basis.
    ny = ((np.arange(tiles) + 0.5) / tiles) * 2.0 - 1.0
    nx = ((np.arange(tiles) + 0.5) / tiles) * 2.0 - 1.0
    TY, TX = np.meshgrid(ny, nx, indexing="ij")
    BASIS_T = np.stack([np.ones_like(TX), TX, TY, TX * TX, TY * TY, TX * TY],
                       axis=-1)  # (tiles, tiles, 6)

    # Separable 1D pixel axes in float32 (avoids allocating 64-bit planes)
    py = (((np.arange(height, dtype=np.float32) + np.float32(0.5)) / np.float32(height)) * np.float32(2.0) - np.float32(1.0))[:, None]
    px = (((np.arange(width, dtype=np.float32) + np.float32(0.5)) / np.float32(width)) * np.float32(2.0) - np.float32(1.0))[None, :]
    px2 = px * px
    py2 = py * py
    pxpy = px * py

    def _field(ratio: np.ndarray):
        valid = usable & np.isfinite(ratio) & (ratio > 0)
        if valid.sum() < 6:
            return np.ones((height, width), dtype=np.float32), float("nan"), 0
        A = BASIS_T[valid]
        yv = ratio[valid]
        w = np.ones(yv.shape[0])
        coef = np.zeros(A.shape[1])
        coef[0] = float(np.median(yv))
        for _ in range(12):
            resid = yv - A @ coef
            centre = float(np.median(resid))
            scale = 1.4826 * float(np.median(np.abs(resid - centre)))
            if not np.isfinite(scale) or scale <= 0:
                break
            u = (resid - centre) / (4.685 * scale)
            w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            if w.sum() < 6:
                w = np.ones(yv.shape[0])
                break
            sw = np.sqrt(w)
            coef, *_ = np.linalg.lstsq(A * sw[:, None], yv * sw, rcond=None)
        kept = w > 0
        target = float(np.median(yv[kept])) if kept.any() else float("nan")
        field = (
            np.float32(coef[0])
            + np.float32(coef[1]) * px
            + np.float32(coef[2]) * py
            + np.float32(coef[3]) * px2
            + np.float32(coef[4]) * py2
            + np.float32(coef[5]) * pxpy
        )
        gain = np.clip(np.float32(target) / np.maximum(field, np.float32(1e-6)), np.float32(1.0 / max_gain), np.float32(max_gain))
        return gain.astype(np.float32, copy=False), target, int(kept.sum())

    gain_r, target_r, kept_r = _field(ratio_r)
    gain_b, target_b, kept_b = _field(ratio_b)

    out = img.copy()
    out[..., 0] = img[..., 0] * gain_r
    out[..., 2] = img[..., 2] * gain_b

    info.update(
        status="applied",
        sky_tiles=int(min(kept_r, kept_b)),
        target_rg=float(target_r) if np.isfinite(target_r) else None,
        target_bg=float(target_b) if np.isfinite(target_b) else None,
        max_abs_gain=float(max(np.max(np.abs(gain_r - 1)),
                               np.max(np.abs(gain_b - 1)))),
    )
    return out.astype(np.float32, copy=False), info


def despike_isolated_impulses(
    rgb: np.ndarray,
    *,
    sigma_thr: float = 12.0,
) -> tuple[np.ndarray, int]:
    """Remove isolated single-pixel hot/cold impulse spikes while preserving stars.

    A pixel is replaced by its 3x3 median only if ALL three hold:
      1. ``|pixel - median3| > sigma_thr * mad_3x3``,
      2. At most ONE of its 8 neighbours shares the same-sign excursion above
         ``0.35 * |pixel - median3|`` (a real star PSF spans >= 2-3 px so its
         core always has >= 2 bright neighbours; single-pixel cosmic/hot spikes
         have <= 1),
      3. The pixel is finite (NaN coverage state is preserved untouched).
    """
    import cv2

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {arr.shape}.")
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
        if _rs is not None:
            return _rs.despike_isolated_impulses_rs(
                np.ascontiguousarray(arr, dtype=np.float32), float(sigma_thr)
            )
    except Exception:
        pass
    out = arr.copy()
    total_repaired = 0
    for c in range(3):
        ch = arr[..., c]
        fin = np.isfinite(ch)
        if int(fin.sum()) < 16:
            continue
        fill = float(np.median(ch[fin]))
        safe = np.where(fin, ch, fill).astype(np.float32)
        med3 = cv2.medianBlur(safe, 3)
        resid = safe - med3
        abs_r = np.abs(resid)
        mad = max(1.4826 * float(np.median(abs_r[fin])), 1e-6)
        cand = fin & (abs_r > float(sigma_thr) * mad)
        if not cand.any():
            continue
        # Count 8-neighbours supporting the CENTER excursion (same sign & >= 35% of |resid[center]|)
        pad_r = np.pad(resid, 1, mode="edge")
        h_c, w_c = resid.shape
        thr_c = 0.35 * abs_r
        sup = np.zeros(resid.shape, dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad_r[1 + dy : 1 + dy + h_c, 1 + dx : 1 + dx + w_c]
                sup += ((nb * resid >= 0.0) & (np.abs(nb) >= thr_c)).astype(np.int32)
        isolated = cand & (sup <= 1)
        if isolated.any():
            out[..., c] = np.where(isolated, med3, ch)
            total_repaired += int(isolated.sum())
    return out, total_repaired


def _measure_rgb_channel_centroids(
    hwc: np.ndarray,
    *,
    return_xy: bool = False,
):
    """Measure unsaturated field-star centroid offsets (R-G, B-G) in pixels."""
    import cv2

    h, w, _ = hwc.shape
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    G_f32 = np.ascontiguousarray(hwc[..., 1], dtype=np.float32)
    fin_g = np.isfinite(G_f32)
    if int(fin_g.sum()) < 64:
        empty = np.empty((0, 2), dtype=np.float64)
        return (empty, empty, 0, empty) if return_xy else (empty, empty, 0)
    if _rs is not None:
        _fg_m, _ = _rs.median_mad_f32_rs(G_f32)
        fill_g = float(_fg_m) if np.isfinite(_fg_m) else 0.0
    else:
        fill_g = float(np.median(G_f32[fin_g]))
    g_safe = np.where(fin_g, G_f32, fill_g).astype(np.float32)
    small = cv2.resize(g_safe, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    bg15 = cv2.resize(cv2.medianBlur(small, 3), (w, h), interpolation=cv2.INTER_LINEAR)
    hp = cv2.GaussianBlur(g_safe - bg15, (0, 0), sigmaX=1.2)
    step = 2 if max(h, w) >= 1024 else 1
    hp_sub = np.ascontiguousarray(hp[::step, ::step], dtype=np.float32)
    if _rs is not None:
        p75 = float(_rs.percentile_f32_rs(hp_sub, 75.0))
        sky_hp = np.ascontiguousarray(np.where(hp_sub <= p75, hp_sub, np.nan), dtype=np.float32)
        _m_s, _sig_s = _rs.median_mad_f32_rs(sky_hp)
        sig = max(float(_sig_s) if np.isfinite(_sig_s) else 0.0, 0.5)
    else:
        p75 = float(np.percentile(hp_sub, 75.0))
        sky_hp = hp_sub[hp_sub <= p75]
        sig = max(1.4826 * float(np.median(np.abs(sky_hp - np.median(sky_hp)))), 0.5)
    det = (hp > 15.0 * sig).astype(np.uint8)
    n_l, _, st, cen = cv2.connectedComponentsWithStats(det, 8)
    g_max = float(np.max(g_safe))
    sat_cut = 55000.0 if g_max > 20000.0 else float("inf")

    if _rs is not None:
        centers = [
            (float(round(cen[i, 0])), float(round(cen[i, 1])))
            for i in range(1, n_l)
            if 4 <= int(st[i, cv2.CC_STAT_AREA]) <= 250
        ]
        if not centers:
            empty = np.empty((0, 2), dtype=np.float64)
            return (empty, empty, 0, empty) if return_xy else (empty, empty, 0)
        centers_arr = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        rg_a, bg_a, xy_a = _rs.measure_rgb_centroid_offsets_rs(
            np.ascontiguousarray(hwc, dtype=np.float32), centers_arr, float(sat_cut)
        )
        rg_a = np.asarray(rg_a, dtype=np.float64)
        bg_a = np.asarray(bg_a, dtype=np.float64)
        xy_a = np.asarray(xy_a, dtype=np.float64)
        n_used = int(rg_a.shape[0])
        if return_xy:
            return rg_a, bg_a, n_used, xy_a
        return rg_a, bg_a, n_used

    R = hwc[..., 0].astype(np.float64)
    G = hwc[..., 1].astype(np.float64)
    B = hwc[..., 2].astype(np.float64)
    rg_pts: list[tuple[float, float]] = []
    bg_pts: list[tuple[float, float]] = []
    xy_pts: list[tuple[float, float]] = []
    for i in range(1, n_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 4 or area > 250:
            continue
        xi, yi = int(round(cen[i, 0])), int(round(cen[i, 1]))
        if xi < 8 or yi < 8 or xi >= w - 8 or yi >= h - 8:
            continue
        patch_r = R[yi - 4 : yi + 5, xi - 4 : xi + 5]
        patch_g = G[yi - 4 : yi + 5, xi - 4 : xi + 5]
        patch_b = B[yi - 4 : yi + 5, xi - 4 : xi + 5]
        if not (np.isfinite(patch_r).all() and np.isfinite(patch_g).all() and np.isfinite(patch_b).all()):
            continue
        if max(float(patch_r.max()), float(patch_g.max()), float(patch_b.max())) >= sat_cut:
            continue
        yy_p, xx_p = np.mgrid[yi - 4 : yi + 5, xi - 4 : xi + 5]

        def _c(sub: np.ndarray) -> tuple[float, float] | None:
            bg = float(np.percentile(sub, 20.0))
            wt = np.maximum(sub - bg, 0.0)
            s = float(wt.sum())
            if s <= 0.0:
                return None
            return (float((wt * xx_p).sum() / s), float((wt * yy_p).sum() / s))

        cg, cr_c, cb_c = _c(patch_g), _c(patch_r), _c(patch_b)
        if cg is None or cr_c is None or cb_c is None:
            continue
        drx, dry = cr_c[0] - cg[0], cr_c[1] - cg[1]
        dbx, dby = cb_c[0] - cg[0], cb_c[1] - cg[1]
        if abs(drx) < 3.0 and abs(dry) < 3.0 and abs(dbx) < 3.0 and abs(dby) < 3.0:
            rg_pts.append((drx, dry))
            bg_pts.append((dbx, dby))
            xy_pts.append((cg[0], cg[1]))
    rg_a = np.asarray(rg_pts, dtype=np.float64)
    bg_a = np.asarray(bg_pts, dtype=np.float64)
    xy_a = np.asarray(xy_pts, dtype=np.float64)
    if return_xy:
        return rg_a, bg_a, len(rg_pts), xy_a
    return rg_a, bg_a, len(rg_pts)


def _fit_constrained_affine_shift(
    xy: np.ndarray,
    dxy: np.ndarray,
    h: int,
    w: int,
    *,
    max_scale_dev: float = 0.005,
) -> tuple[np.ndarray, float, bool]:
    """Fit constrained 2D affine warp correcting shift + radial lateral CA.

    Model around image center ``(cx, cy)``:
      ``dx(x,y) = a0*nx + a1*ny + tx``, ``dy(x,y) = b0*nx + b1*ny + ty``
    where ``nx = (x - w/2) / max(w/2, 1)``, ``ny = (y - h/2) / max(h/2, 1)``.
    Returns ``(M_2x3_cv2, corner_max_disp_px, used_affine)``.
    """
    med = np.median(dxy, axis=0)
    M_trans = np.array(
        [[1.0, 0.0, -float(med[0])], [0.0, 1.0, -float(med[1])]], dtype=np.float32
    )
    trans_disp = float(np.hypot(med[0], med[1]))
    if xy.shape[0] < 24:
        return M_trans, trans_disp, False
    sx_std = float(np.std(xy[:, 0])) / max(float(w), 1.0)
    sy_std = float(np.std(xy[:, 1])) / max(float(h), 1.0)
    if sx_std < 0.16 or sy_std < 0.16:
        return M_trans, trans_disp, False

    hw = max(0.5 * float(w), 1.0)
    hh = max(0.5 * float(h), 1.0)
    nx = (xy[:, 0] - hw) / hw
    ny = (xy[:, 1] - hh) / hh
    A = np.stack([nx, ny, np.ones_like(nx)], axis=1)

    # 2-pass Huber/MAD trimmed OLS against outlier stars
    keep = np.ones(xy.shape[0], dtype=bool)
    coef_x = np.array([0.0, 0.0, float(med[0])], dtype=np.float64)
    coef_y = np.array([0.0, 0.0, float(med[1])], dtype=np.float64)
    for _ in range(2):
        if int(keep.sum()) < 16:
            return M_trans, trans_disp, False
        Ak = A[keep]
        cx_fit, _, _, _ = np.linalg.lstsq(Ak, dxy[keep, 0], rcond=None)
        cy_fit, _, _, _ = np.linalg.lstsq(Ak, dxy[keep, 1], rcond=None)
        rx = dxy[:, 0] - A @ cx_fit
        ry = dxy[:, 1] - A @ cy_fit
        dist = np.hypot(rx, ry)
        mad = max(1.4826 * float(np.median(dist[keep])), 0.03)
        keep = dist <= 3.0 * mad
        coef_x, coef_y = cx_fit, cy_fit

    # Reject unstable linear terms exceeding tight optical lateral-CA bounds
    ax_s, ay_r, tx = float(coef_x[0]) / hw, float(coef_x[1]) / hh, float(coef_x[2])
    bx_r, by_s, ty = float(coef_y[0]) / hw, float(coef_y[1]) / hh, float(coef_y[2])
    if (
        abs(ax_s) > max_scale_dev
        or abs(by_s) > max_scale_dev
        or abs(ay_r) > max_scale_dev
        or abs(bx_r) > max_scale_dev
    ):
        return M_trans, trans_disp, False

    # Forward channel map: dst = ch(x + dx, y + dy) => inverse warp M maps
    # target (x_g, y_g) to source (x_c = x_g + dx, y_c = y_g + dy). With
    # WARP_INVERSE_MAP we map directly dst(x, y) <- src(x + dx(x, y), y + dy(x, y)).
    m00 = 1.0 + ax_s
    m01 = ay_r
    m02 = tx - ax_s * hw - ay_r * hh
    m10 = bx_r
    m11 = 1.0 + by_s
    m12 = ty - bx_r * hw - by_s * hh
    M_inv = np.array([[m00, m01, m02], [m10, m11, m12]], dtype=np.float64)

    # Check max displacement at all 4 corners + center
    corners = np.array(
        [[0.0, 0.0], [float(w), 0.0], [0.0, float(h)], [float(w), float(h)], [hw, hh]],
        dtype=np.float64,
    )
    dx_c = (corners[:, 0] - hw) * ax_s + (corners[:, 1] - hh) * ay_r + tx
    dy_c = (corners[:, 0] - hw) * bx_r + (corners[:, 1] - hh) * by_s + ty
    max_disp = float(np.max(np.hypot(dx_c, dy_c)))
    return M_inv.astype(np.float32), max_disp, True


def align_rgb_channels_subpixel(
    rgb: np.ndarray,
    *,
    min_shift_px: float = 0.15,
    max_shift_px: float = 2.5,
    min_stars: int = 12,
    max_fwhm_ratio: float = 1.02,
) -> tuple[np.ndarray, dict]:
    """Correct systematic RGB sub-pixel chromatic shift & lateral CA relative to G.

    Measures unsaturated field-star centroid offsets ``(dx, dy)`` across the
    frame. When >= 24 stars span the field cleanly, fits a constrained 2D affine
    model (translation + radial lateral-CA scale/shear <= 0.5%) so all 4 corners
    stay < 0.08 px; otherwise applies sub-pixel translation via Lanczos-4.
    """
    import cv2

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {arr.shape}.")
    h, w, _ = arr.shape
    rg_pts, bg_pts, n_stars, xy_pts = _measure_rgb_channel_centroids(arr, return_xy=True)
    info: dict = {"applied": False, "n_stars": int(n_stars)}
    if n_stars < int(min_stars):
        info["status"] = "skipped(too_few_stars)"
        return arr.copy(), info

    rg_med = np.median(rg_pts, axis=0)
    bg_med = np.median(bg_pts, axis=0)
    info["rg_before"] = (float(rg_med[0]), float(rg_med[1]))
    info["bg_before"] = (float(bg_med[0]), float(bg_med[1]))

    M_r, max_disp_r, aff_r = _fit_constrained_affine_shift(xy_pts, rg_pts, h, w)
    M_b, max_disp_b, aff_b = _fit_constrained_affine_shift(xy_pts, bg_pts, h, w)

    need_r = float(min_shift_px) <= max_disp_r <= float(max_shift_px)
    need_b = float(min_shift_px) <= max_disp_b <= float(max_shift_px)
    if not need_r and not need_b:
        info["status"] = "skipped(below_threshold_or_out_of_bounds)"
        return arr.copy(), info

    def _median_star_radius(hwc: np.ndarray) -> float:
        if xy_pts.shape[0] >= 4:
            lum_r = (
                0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]
            ).astype(np.float32)
            half = 5
            fwhms: list[float] = []
            step_s = max(1, xy_pts.shape[0] // 64)
            yy_k, xx_k = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
            rr_k2 = xx_k * xx_k + yy_k * yy_k
            for sx, sy in xy_pts[::step_s][:64]:
                xi, yi = int(round(float(sx))), int(round(float(sy)))
                if xi < half or yi < half or xi + half >= w or yi + half >= h:
                    continue
                patch = lum_r[yi - half : yi + half + 1, xi - half : xi + half + 1]
                if not np.isfinite(patch).all():
                    continue
                bg_p = float(np.percentile(patch, 20.0))
                w_p = np.maximum(patch.astype(np.float64) - bg_p, 0.0)
                s_p = float(w_p.sum())
                if s_p <= 0.0:
                    continue
                mx_p = float((w_p * xx_k).sum() / s_p)
                my_p = float((w_p * yy_k).sum() / s_p)
                r2 = max(float((w_p * rr_k2).sum() / s_p) - mx_p * mx_p - my_p * my_p, 0.0)
                fwhms.append(2.35482 * float(np.sqrt(0.5 * r2)))
            if len(fwhms) >= 4:
                return float(np.median(fwhms))
        try:
            from astrostack.qc.beauty_metrics import measure_master
            mm = measure_master(np.ascontiguousarray(np.moveaxis(hwc, 2, 0)))
            return float(mm.fwhm_px) if mm.fwhm_px is not None else float("nan")
        except Exception:
            return float("nan")

    fwhm_before = _median_star_radius(arr)
    out = arr.copy()
    for do_shift, ch, M_mat, is_aff, d_med in (
        (need_r, 0, M_r, aff_r, rg_med),
        (need_b, 2, M_b, aff_b, bg_med),
    ):
        if not do_shift:
            continue
        plane = arr[..., ch]
        fin = np.isfinite(plane)
        fill = float(np.median(plane[fin])) if fin.any() else 0.0
        safe = np.where(fin, plane, fill).astype(np.float32)
        if is_aff:
            warped = cv2.warpAffine(
                safe,
                M_mat,
                (w, h),
                flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT101,
            )
        else:
            M_t = np.array(
                [[1.0, 0.0, -float(d_med[0])], [0.0, 1.0, -float(d_med[1])]],
                dtype=np.float32,
            )
            warped = cv2.warpAffine(
                safe, M_t, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101
            )
        out[..., ch] = np.where(fin, warped, np.nan) if not fin.all() else warped

    fwhm_after = _median_star_radius(out)
    if np.isfinite(fwhm_before) and np.isfinite(fwhm_after) and fwhm_before > 0.0:
        ratio = float(fwhm_after / fwhm_before)
        info["fwhm_ratio"] = ratio
        if ratio > float(max_fwhm_ratio):
            info["status"] = "reverted(fwhm_widened)"
            return arr.copy(), info

    rg_aft, bg_aft, _ = _measure_rgb_channel_centroids(out)
    if rg_aft.size:
        rg_m2 = np.median(rg_aft, axis=0)
        bg_m2 = np.median(bg_aft, axis=0)
        info["rg_after"] = (float(rg_m2[0]), float(rg_m2[1]))
        info["bg_after"] = (float(bg_m2[0]), float(bg_m2[1]))
    info["applied"] = True
    info["model"] = "affine2d" if (aff_r and need_r) or (aff_b and need_b) else "translation"
    info["status"] = "applied"
    info["shifted_channels"] = [c for ok, c in ((need_r, "R"), (need_b, "B")) if ok]
    return out.astype(np.float32, copy=False), info


def suppress_star_chromatic_fringe(
    rgb: np.ndarray,
    *,
    r_tol: float = 1.05,
    b_tol: float = 1.14,
    strength: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Suppress longitudinal chromatic R/B bloat strictly inside star-apron annuli.

    Because small APO optics focus sharpest in G (``FWHM_R/G ~ 1.15..1.23``,
    ``FWHM_B/G ~ 1.10..1.20``), star aprons at ``r = 4..12 px`` develop bloated
    red/violet fringes even when centroids align. Using local sky-subtracted
    star cores (excluding saturated centers >42k ADU) as per-star color anchors,
    this pass clamps excess R and B strictly inside star-skirt annuli while
    leaving extended nebulae (H-alpha/OIII) and true red/blue star cores untouched.
    """
    import cv2

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {arr.shape}.")
    h, w, _ = arr.shape
    fin_all = np.isfinite(arr).all(axis=2)
    if int(fin_all.sum()) < 64:
        return arr.copy(), 0

    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None:
        _med_c = [float(_rs.median_mad_f32_rs(np.ascontiguousarray(arr[..., c], dtype=np.float32))[0]) for c in range(3)]
        med_rgb = np.array([m if np.isfinite(m) else 0.0 for m in _med_c], dtype=np.float32)
    else:
        med_rgb = np.array(
            [float(np.nanmedian(arr[..., c])) if np.isfinite(arr[..., c]).any() else 0.0 for c in range(3)],
            dtype=np.float32,
        )
    safe = np.where(np.isfinite(arr), arr, med_rgb[None, None, :]).astype(np.float32)

    from concurrent.futures import ThreadPoolExecutor

    # Local 8x-downsampled median sky+nebula surface per channel (~40 px kernel):
    # tracks nebular filaments while staying immune to 15-20 px bloated star aprons.
    bg_local = np.empty_like(safe)
    sh, sw = max(8, h // 8), max(8, w // 8)
    def _bg_loc_ch(c: int) -> None:
        sm_c = cv2.resize(safe[..., c], (sw, sh), interpolation=cv2.INTER_AREA)
        bg_local[..., c] = cv2.resize(cv2.medianBlur(sm_c, 5), (w, h), interpolation=cv2.INTER_LINEAR)

    with ThreadPoolExecutor(max_workers=3) as _pool:
        list(_pool.map(_bg_loc_ch, range(3)))

    lum = (0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]).astype(np.float32)
    bg_l = (0.2126 * bg_local[..., 0] + 0.7152 * bg_local[..., 1] + 0.0722 * bg_local[..., 2]).astype(np.float32)
    lum_s = np.maximum(lum - bg_l, 0.0).astype(np.float32)

    def _branch_tight():
        l_hp = np.maximum(lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=4.5), 0.0).astype(np.float32)
        h_t = cv2.GaussianBlur(l_hp, (0, 0), sigmaX=1.1)
        ls_t = cv2.boxFilter(np.abs(h_t), -1, (31, 31), borderType=cv2.BORDER_REFLECT) * np.float32(1.4826 * 1.25)
        return h_t, ls_t

    with ThreadPoolExecutor(max_workers=2) as _pool:
        _f_tight = _pool.submit(_branch_tight)
        hp_psf = cv2.GaussianBlur(lum_s, (0, 0), sigmaX=1.2)
        local_sig_raw = cv2.boxFilter(np.abs(hp_psf), -1, (31, 31), borderType=cv2.BORDER_REFLECT) * np.float32(1.4826 * 1.25)
        hp_tight, lsig_tight_raw = _f_tight.result()

    step = 2 if max(h, w) >= 1024 else 1
    hp_sub = np.ascontiguousarray(hp_psf[::step, ::step], dtype=np.float32)
    if _rs is not None:
        p70 = float(_rs.percentile_f32_rs(hp_sub, 70.0))
        sky_hp = np.ascontiguousarray(np.where(hp_sub <= p70, hp_sub, np.nan), dtype=np.float32)
        _, _sp = _rs.median_mad_f32_rs(sky_hp)
        sig_psf = max(float(_sp) if np.isfinite(_sp) else 0.0, 1e-3)
    else:
        p70 = float(np.percentile(hp_sub, 70.0))
        sky_hp = hp_sub[hp_sub <= p70]
        sig_psf = max(1.4826 * float(np.median(np.abs(sky_hp - np.median(sky_hp)))), 1e-3)
    local_sig = np.maximum(local_sig_raw, sig_psf)
    lsig_tight = np.maximum(lsig_tight_raw, sig_psf)
    det_bg = (hp_psf > 5.5 * sig_psf) & (hp_psf > 5.0 * local_sig)
    det = (det_bg | ((hp_tight > 5.5 * sig_psf) & (hp_tight > 4.0 * lsig_tight))).astype(np.uint8)
    if not det.any():
        return arr.copy(), 0

    img_max = float(np.max(safe))
    sat_limit = 42000.0 if img_max > 20000.0 else float("inf")
    unsat = np.max(safe, axis=2) < sat_limit

    k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k23 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bright_det = (det > 0) & (lum_s > 25.0 * sig_psf)
    with ThreadPoolExecutor(max_workers=3) as _pool:
        _f_peak = _pool.submit(cv2.dilate, lum_s, k13)
        _f_h17 = _pool.submit(cv2.dilate, det, k17)
        _f_h23 = _pool.submit(cv2.dilate, bright_det.astype(np.uint8), k23) if bright_det.any() else None
        loc_peak = _f_peak.result()
        halo_seed = _f_h17.result().astype(np.float32)
        if _f_h23 is not None:
            halo_seed = np.maximum(halo_seed, _f_h23.result().astype(np.float32))

    core_seed = ((det > 0) & ((lum_s > 0.28 * loc_peak) | (~unsat))).astype(np.float32)
    with ThreadPoolExecutor(max_workers=2) as _pool:
        _f_cp = _pool.submit(cv2.GaussianBlur, core_seed, (0, 0), 0.8)
        _f_hm = _pool.submit(cv2.GaussianBlur, halo_seed, (0, 0), 2.8)
        core_prot = np.clip(_f_cp.result() * 1.2, 0.0, 1.0)
        halo_mask = np.clip(_f_hm.result() * 1.65, 0.0, 1.0)
    annulus_w = np.clip(halo_mask - 0.95 * core_prot, 0.0, 1.0).astype(np.float32)

    sub_s = safe[::step, ::step]
    if _rs is not None:
        _, _sg_f = _rs.median_mad_f32_rs(np.ascontiguousarray(safe[..., 1], dtype=np.float32))
        sig_g = max(float(_sg_f) if np.isfinite(_sg_f) else 0.0, sig_psf)
        sky_rgb = np.array(
            [
                float(_rs.percentile_f32_rs(np.ascontiguousarray(sub_s[..., c], dtype=np.float32), 20.0))
                for c in range(3)
            ],
            dtype=np.float32,
        )
    else:
        sig_g = max(1.4826 * float(np.median(np.abs(safe[..., 1] - float(np.median(safe[..., 1]))))), sig_psf)
        sky_rgb = np.array([float(np.percentile(sub_s[..., c], 20.0)) for c in range(3)], dtype=np.float32)
    bg_cons = bg_local.copy()
    has_neb_bg = np.max(bg_local - sky_rgb[None, None, :], axis=2) > 8.0 * sig_g
    from concurrent.futures import ThreadPoolExecutor

    def _gblur(plane: np.ndarray, sx: float) -> np.ndarray:
        return cv2.GaussianBlur(plane, (0, 0), sigmaX=sx)

    if has_neb_bg.any():
        w_neb = (fin_all & (halo_mask < 0.05)).astype(np.float32)
        with ThreadPoolExecutor(max_workers=4) as _pool:
            _f_dn = _pool.submit(_gblur, w_neb, 4.5)
            _f_nc = [_pool.submit(_gblur, w_neb * safe[..., c], 4.5) for c in range(3)]
            den_neb = _f_dn.result()
            has_neb = has_neb_bg & (den_neb > 1e-3)
            den_n_safe = np.maximum(den_neb, 1e-6)
            for c in range(3):
                num_neb = _f_nc[c].result()
                neb_surf = np.where(has_neb, num_neb / den_n_safe, bg_local[..., c])
                bg_cons[..., c] = np.where(has_neb_bg, np.maximum(bg_local[..., c], neb_surf), bg_local[..., c])
        # On convex bright red H-alpha ridges (e.g. M42 Trapezium), reconstruct the G
        # ridge hump outside tight star cores (5x5) and lift R by local neb_R/G.
        neb_ex_r = np.maximum(bg_cons[..., 0] - sky_rgb[0], 0.0)
        neb_ex_g = np.maximum(bg_cons[..., 1] - sky_rgb[1], 0.0)
        in_red_neb = (neb_ex_r > 8.0 * sig_g) & (neb_ex_r > 1.25 * np.maximum(neb_ex_g, sig_g))
        if in_red_neb.any():
            core_tight = cv2.dilate((core_seed > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            w_inner = (fin_all & (~core_tight)).astype(np.float32)
            with ThreadPoolExecutor(max_workers=2) as _pool:
                _f_di = _pool.submit(_gblur, w_inner, 1.6)
                _f_gi = _pool.submit(_gblur, w_inner * safe[..., 1], 1.6)
                den_in = _f_di.result()
                g_in = _f_gi.result()
            g_ridge = np.where(den_in > 1e-3, g_in / np.maximum(den_in, 1e-6), bg_cons[..., 1])
            neb_rg = np.clip(neb_ex_r / np.maximum(neb_ex_g, sig_g), 1.0, 6.0)
            delta_neb_g = np.maximum(g_ridge - bg_cons[..., 1], 0.0)
            bg_cons[..., 1] = np.where(in_red_neb, bg_cons[..., 1] + delta_neb_g, bg_cons[..., 1])
            bg_cons[..., 0] = np.where(in_red_neb, bg_cons[..., 0] + delta_neb_g * neb_rg, bg_cons[..., 0])
    S = np.maximum(safe - bg_cons, 0.0).astype(np.float32)

    # Estimate per-star R/G and B/G from tight inner core (>0.45*peak) first, falling back to inner shoulder if clipped
    g_valid = unsat & (S[..., 1] > 4.0 * sig_g)
    inner_core = (det > 0) & (lum_s > 0.45 * loc_peak) & g_valid
    w_core = inner_core.astype(np.float32)
    w_shoulder = ((cv2.dilate(det, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0) & g_valid).astype(np.float32)

    with ThreadPoolExecutor(max_workers=4) as _pool:
        _f_dc = _pool.submit(_gblur, w_core * S[..., 1], 5.5)
        _f_rc = _pool.submit(_gblur, w_core * S[..., 0], 5.5)
        _f_bc = _pool.submit(_gblur, w_core * S[..., 2], 5.5)
        _f_ds = _pool.submit(_gblur, w_shoulder * S[..., 1], 7.0)
        _f_rs = _pool.submit(_gblur, w_shoulder * S[..., 0], 7.0)
        _f_bs = _pool.submit(_gblur, w_shoulder * S[..., 2], 7.0)
        den_core = _f_dc.result()
        num_r_core = _f_rc.result()
        num_b_core = _f_bc.result()
        den_sh = _f_ds.result()
        num_r_sh = _f_rs.result()
        num_b_sh = _f_bs.result()

    use_core = den_core > 0.05 * np.maximum(den_sh, 1e-4)
    den_ref = np.where(use_core, den_core, den_sh)
    num_r = np.where(use_core, num_r_core, num_r_sh)
    num_b = np.where(use_core, num_b_core, num_b_sh)
    has_ref = den_ref > 1e-4
    # Lock R/G anchor floor at 0.92 (>= 0.92 * 1.05 ~ 0.966) so blue/LP-neutral stars
    # never over-cut Red into a gray-green ring around the star skirt.
    rg_ref = np.where(has_ref, np.clip(num_r / np.maximum(den_ref, 1e-6), 0.92, 3.5), 1.0).astype(np.float32)
    bg_ref = np.where(has_ref, np.clip(num_b / np.maximum(den_ref, 1e-6), 0.35, 3.5), 1.0).astype(np.float32)

    if _rs is not None:
        min_abs_adj = 0.5 if img_max > 20.0 else 1e-4
        ann_eff = np.where(has_ref, annulus_w, np.float32(0.0)).astype(np.float32)
        return _rs.apply_fringe_clamp_rs(
            np.ascontiguousarray(arr, dtype=np.float32),
            np.ascontiguousarray(safe, dtype=np.float32),
            np.ascontiguousarray(bg_cons, dtype=np.float32),
            np.ascontiguousarray(rg_ref, dtype=np.float32),
            np.ascontiguousarray(bg_ref, dtype=np.float32),
            np.ascontiguousarray(ann_eff, dtype=np.float32),
            float(sig_psf),
            float(r_tol),
            float(b_tol),
            float(strength),
            float(min_abs_adj),
        )

    s_g_pos = np.maximum(S[..., 1], 0.0)
    active = (
        (annulus_w > 0.04)
        & has_ref
        & ((S[..., 0] > 1.8 * sig_psf) | (S[..., 2] > 1.8 * sig_psf))
        & fin_all
    )
    if not active.any():
        return arr.copy(), 0

    str_w = np.float32(np.clip(strength, 0.0, 1.0)) * annulus_w
    out = arr.copy()
    n_adj = 0
    min_abs_adj = np.float32(0.5 if img_max > 20.0 else 1e-4)
    for ch, ref_ratio, tol in ((0, rg_ref, float(r_tol)), (2, bg_ref, float(b_tol))):
        s_ch = S[..., ch]
        cap = s_g_pos * ref_ratio * np.float32(tol)
        excess = active & (s_ch > cap)
        if excess.any():
            delta = (s_ch - cap) * str_w
            new_plane = safe[..., ch] - np.where(excess, delta, 0.0)
            if ch == 0:
                # Floor R at conservative local nebula surface & 0.95*G (never below input)
                floor_r = np.minimum(
                    safe[..., 0],
                    np.maximum(bg_cons[..., 0], safe[..., 1] * np.float32(0.95)),
                )
                new_plane = np.maximum(new_plane, floor_r)
            out[..., ch] = np.where(fin_all, new_plane, arr[..., ch])
            diff_ch = safe[..., ch] - out[..., ch]
            sig_thr = np.maximum(min_abs_adj, np.float32(0.01) * np.abs(safe[..., ch]))
            n_adj += int((fin_all & (diff_ch > sig_thr)).sum())
    return out.astype(np.float32, copy=False), n_adj
