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
    sky = np.full((tiles, tiles, 3), np.nan, dtype=np.float64)
    for i in range(tiles):
        for j in range(tiles):
            block = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3)
            finite = np.isfinite(block).all(axis=1) & (block > 0).all(axis=1)
            if finite.sum() < 32:
                continue
            sel = block[finite]
            lum_pix = (0.299 * sel[:, 0] + 0.587 * sel[:, 1]
                       + 0.114 * sel[:, 2])
            dark = sel[lum_pix <= float(np.median(lum_pix))]
            if dark.shape[0] < 16:
                dark = sel
            # the DARK HALF of the tile is sky, not nebulosity (the same
            # trick _delta_e_sky uses) — a tile median over ALL pixels lets
            # extended emission bend the per-channel field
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

    # Separable 1D pixel axes (avoids allocating (H, W, 6) float64 meshgrid)
    py = (((np.arange(height, dtype=np.float64) + 0.5) / height) * 2.0 - 1.0)[:, None]
    px = (((np.arange(width, dtype=np.float64) + 0.5) / width) * 2.0 - 1.0)[None, :]

    def _field(ratio: np.ndarray):
        valid = usable & np.isfinite(ratio) & (ratio > 0)
        if valid.sum() < 6:
            return np.ones((height, width), dtype=np.float32), float("nan"), 0
        A = BASIS_T[valid]
        yv = ratio[valid]
        # Tukey-bisquare IRLS over the quadratic basis: extended nebulosity
        # bends its tiles' sky ratios and a plain lstsq follows the bump
        # (measured: a 3x-sky H-alpha blob cost 15-20 % of its own flux);
        # bisquare downweights those tiles and keeps the smooth vignetting
        # field.  (The luminance-half sky selection was tried first and is
        # BIASED under the very vignetting being corrected — the dimmed
        # edges ARE the "darker half", so the fit never saw the centre.)
        w = np.ones(yv.shape[0])
        # start from the CONSTANT median, not from lstsq: a least-squares
        # start bends toward a big nebula before the weights can react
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
            coef[0]
            + coef[1] * px
            + coef[2] * py
            + coef[3] * (px * px)
            + coef[4] * (py * py)
            + coef[5] * (px * py)
        )
        gain = np.clip(target / np.maximum(field, 1e-6), 1.0 / max_gain, max_gain)
        return gain.astype(np.float32), target, int(kept.sum())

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


def _measure_rgb_channel_centroids(hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Measure unsaturated field-star centroid offsets (R-G, B-G) in pixels."""
    import cv2

    h, w, _ = hwc.shape
    R = hwc[..., 0].astype(np.float64)
    G = hwc[..., 1].astype(np.float64)
    B = hwc[..., 2].astype(np.float64)
    fin_g = np.isfinite(G)
    if int(fin_g.sum()) < 64:
        return np.empty((0, 2)), np.empty((0, 2)), 0
    fill_g = float(np.median(G[fin_g]))
    g_safe = np.where(fin_g, G, fill_g).astype(np.float32)
    small = cv2.resize(g_safe, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    bg15 = cv2.resize(cv2.medianBlur(small, 3), (w, h), interpolation=cv2.INTER_LINEAR)
    hp = cv2.GaussianBlur(g_safe - bg15, (0, 0), sigmaX=1.2)
    step = 2 if max(h, w) >= 1024 else 1
    hp_sub = hp[::step, ::step]
    p75 = float(np.percentile(hp_sub, 75.0))
    sky_hp = hp_sub[hp_sub <= p75]
    sig = max(1.4826 * float(np.median(np.abs(sky_hp - np.median(sky_hp)))), 0.5)
    det = (hp > 15.0 * sig).astype(np.uint8)
    n_l, _, st, cen = cv2.connectedComponentsWithStats(det, 8)
    g_max = float(np.max(g_safe))
    sat_cut = 55000.0 if g_max > 20000.0 else float("inf")

    rg_pts: list[tuple[float, float]] = []
    bg_pts: list[tuple[float, float]] = []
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
    return (
        np.asarray(rg_pts, dtype=np.float64),
        np.asarray(bg_pts, dtype=np.float64),
        len(rg_pts),
    )


def align_rgb_channels_subpixel(
    rgb: np.ndarray,
    *,
    min_shift_px: float = 0.15,
    max_shift_px: float = 2.5,
    min_stars: int = 12,
    max_fwhm_ratio: float = 1.02,
) -> tuple[np.ndarray, dict]:
    """Correct systematic RGB sub-pixel chromatic shift (e.g. DAR) relative to G.

    Measures field-wide median centroid shifts ``(dx_rg, dy_rg)`` and
    ``(dx_bg, dy_bg)`` on unsaturated stars.  When ``n_stars >= min_stars`` and
    ``min_shift_px <= hypot(dx, dy) <= max_shift_px``, shifts the affected channel
    using Lanczos-4 affine resampling (preserving NaN borders) and verifies that
    luminance star FWHM does not widen by more than ``max_fwhm_ratio``.
    """
    import math
    import cv2

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {arr.shape}.")
    h, w, _ = arr.shape
    rg_pts, bg_pts, n_stars = _measure_rgb_channel_centroids(arr)
    info: dict = {"applied": False, "n_stars": int(n_stars)}
    if n_stars < int(min_stars):
        info["status"] = "skipped(too_few_stars)"
        return arr.copy(), info

    rg_med = np.median(rg_pts, axis=0)
    bg_med = np.median(bg_pts, axis=0)
    rg_norm = float(math.hypot(rg_med[0], rg_med[1]))
    bg_norm = float(math.hypot(bg_med[0], bg_med[1]))
    info["rg_before"] = (float(rg_med[0]), float(rg_med[1]))
    info["bg_before"] = (float(bg_med[0]), float(bg_med[1]))

    need_r = float(min_shift_px) <= rg_norm <= float(max_shift_px)
    need_b = float(min_shift_px) <= bg_norm <= float(max_shift_px)
    if not need_r and not need_b:
        info["status"] = "skipped(below_threshold_or_out_of_bounds)"
        return arr.copy(), info

    def _median_star_radius(hwc: np.ndarray) -> float:
        try:
            from astrostack.qc.beauty_metrics import measure_master
            mm = measure_master(np.ascontiguousarray(np.moveaxis(hwc, 2, 0)))
            return float(mm.fwhm_px) if mm.fwhm_px is not None else float("nan")
        except Exception:
            return float("nan")

    fwhm_before = _median_star_radius(arr)
    out = arr.copy()
    for do_shift, ch, shift in ((need_r, 0, rg_med), (need_b, 2, bg_med)):
        if not do_shift:
            continue
        plane = arr[..., ch]
        fin = np.isfinite(plane)
        fill = float(np.median(plane[fin])) if fin.any() else 0.0
        safe = np.where(fin, plane, fill).astype(np.float32)
        M = np.array([[1.0, 0.0, -float(shift[0])], [0.0, 1.0, -float(shift[1])]], dtype=np.float32)
        warped = cv2.warpAffine(safe, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101)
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
    info["status"] = "applied"
    info["shifted_channels"] = [c for ok, c in ((need_r, "R"), (need_b, "B")) if ok]
    return out.astype(np.float32, copy=False), info
