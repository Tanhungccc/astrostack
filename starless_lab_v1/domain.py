"""Invertible Asinh photometric domain for AP-36b NAFNet starless training & inference.

All transforms preserve exact energy additivity in the stretched working space:
    ``starless + stars == original`` (to float32 epsilon),
while compressing huge stellar core dynamic ranges (1e4-1e5 ADU) smoothly so
additive star residuals can be predicted cleanly without linear highlight clipping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_ASINH_SOFTNESS = 24.0
DEFAULT_ADU_CEIL = 65535.0


def ensure_adu_scale(
    rgb_hwc: np.ndarray,
    *,
    adu_ceil: float = DEFAULT_ADU_CEIL,
) -> np.ndarray:
    """Lift normalized [0, 1] linear masters (e.g. Siril 32-bit float) to 16-bit ADU scale."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    hwc = np.moveaxis(arr, 0, -1) if (arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3) else arr
    sub = hwc[::4, ::4]
    fin = np.isfinite(sub)
    if not fin.any():
        return arr
    vals = sub[fin]
    if 0.0 < float(np.max(vals)) <= 2.5 and float(np.percentile(vals, 99.9)) <= 1.5:
        return (arr * np.float32(adu_ceil)).astype(np.float32)
    return arr


@dataclass(frozen=True)
class AsinhDomainParams:
    """Calibrated per-image / global parameters for invertible ``asinh`` mapping."""

    black: tuple[float, float, float]
    scale: float
    softness: float = DEFAULT_ASINH_SOFTNESS  # k in asinh(k * x) / asinh(k)

    def norm_denom(self) -> float:
        return float(np.arcsinh(max(float(self.softness), 1e-3)))


def calibrate_asinh_domain(
    rgb_hwc: np.ndarray,
    *,
    softness: float = DEFAULT_ASINH_SOFTNESS,
    black_pct: float = 5.0,
    scale_pct: float = 99.85,
    min_scale: float = 1.0,
) -> AsinhDomainParams:
    """Estimate robust (black, scale) strictly read-only from linear HWC/CHW data."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        hwc = np.moveaxis(arr, 0, -1)
    else:
        hwc = arr
    step = max(1, max(hwc.shape[0], hwc.shape[1]) // 512)
    sub = hwc[::step, ::step, :]
    blacks = []
    highs = []
    for c in range(3):
        vals = sub[..., c]
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            blacks.append(0.0)
            highs.append(min_scale)
        else:
            b = float(np.percentile(fin, black_pct))
            h = float(np.percentile(fin, scale_pct))
            blacks.append(b)
            highs.append(max(h - b, min_scale))
    return AsinhDomainParams(
        black=(blacks[0], blacks[1], blacks[2]),
        scale=float(max(max(highs), min_scale)),
        softness=float(softness),
    )


def calibrate_hdr_asinh_domain(
    rgb_hwc: np.ndarray,
    *,
    softness: float = DEFAULT_ASINH_SOFTNESS,
    min_scale: float = 1.0,
    sky_pedestal_norm: float = 0.010,
) -> AsinhDomainParams:
    """Calibrate HDR-aware invertible asinh domain for linear masters (v2).

    Prevents extreme bright nebula cores (e.g. M 42 Trapezium 200-1000 sigma) from
    being compressed onto the [0.95, 1.0] saturated star plateau by anchoring ``scale``
    with a star-free 4x median-smoothed nebula envelope (`ext_max`, `ext_high`), while
    preserving faint filament slope (~+0.016 asinh at +6 sigma) and anchoring the median
    sky near ~0.061 asinh (matching synthetic training).
    """
    import cv2

    arr = np.asarray(rgb_hwc, dtype=np.float32)
    hwc = np.moveaxis(arr, 0, -1) if (arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3) else arr
    fin = np.isfinite(hwc).all(axis=2)
    med_rgb = tuple(
        float(np.nanmedian(hwc[::2, ::2, c])) if fin.any() else 0.0
        for c in range(3)
    )
    med_arr = np.asarray(med_rgb, dtype=np.float32)[None, None, :]
    safe = np.where(fin[..., None], hwc, med_arr).astype(np.float32)
    lum = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
    sub = lum[::2, ::2]
    p50 = float(np.median(sub))
    # Use lower-quartile sky floor (p20) as reference baseline so nebula-filled regions or
    # cropped patches anchor consistently near ~0.055-0.061 asinh without crushing dark lanes.
    p_sky = float(np.percentile(sub, 20.0))
    sky_rgb = tuple(
        float(np.nanpercentile(hwc[::2, ::2, c], 20.0)) if fin.any() else 0.0
        for c in range(3)
    )
    dx_n = lum[:, 1:] - lum[:, :-1]
    sig = max(1.4826 * float(np.median(np.abs(dx_n))) / 1.4142135, 1e-6)
    sm_w = max(8, lum.shape[1] // 4)
    sm_h = max(8, lum.shape[0] // 4)
    sm = cv2.medianBlur(cv2.resize(lum, (sm_w, sm_h), interpolation=cv2.INTER_AREA), 5)
    ext_max = float(np.percentile(sm - p_sky, 99.95))
    ext_high = float(np.percentile(sm - p_sky, 99.80))
    p_neb = float(np.percentile(sub - p_sky, 99.65))
    is_unit_norm = (0.0 < float(np.max(sub)) <= 2.5) and (float(np.percentile(sub, 99.9)) <= 1.5)
    min_scale_eff = (float(min_scale) / DEFAULT_ADU_CEIL) if is_unit_norm else float(min_scale)
    scale = float(max(ext_max * 4.8, ext_high * 5.5, p_neb * 6.0, 2600.0 * sig, min_scale_eff))
    black = tuple(m - float(sky_pedestal_norm) * scale for m in sky_rgb)
    return AsinhDomainParams(black=black, scale=scale, softness=float(softness))


def linear_to_asinh_unit(
    rgb: np.ndarray,
    params: AsinhDomainParams,
    *,
    clip_unit: bool = True,
) -> np.ndarray:
    """Transform linear pixels -> compressed ``[0, 1]`` (or unbounded) asinh domain."""
    arr = np.asarray(rgb, dtype=np.float32)
    ch_first = arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3
    hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
    black = np.asarray(params.black, dtype=np.float32)[None, None, :]
    x_norm = np.maximum((hwc - black) / np.float32(max(params.scale, 1e-6)), 0.0)
    k = np.float32(max(params.softness, 1e-3))
    denom = np.float32(params.norm_denom())
    y = np.arcsinh(k * x_norm) / denom
    if clip_unit:
        y = np.clip(y, 0.0, 1.0)
    y = np.where(np.isfinite(hwc), y, hwc).astype(np.float32, copy=False)
    return np.moveaxis(y, -1, 0) if ch_first else y


def asinh_unit_to_linear(
    y_rgb: np.ndarray,
    params: AsinhDomainParams,
) -> np.ndarray:
    """Exact analytical inverse of :func:`linear_to_asinh_unit` back to linear units."""
    arr = np.asarray(y_rgb, dtype=np.float32)
    ch_first = arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3
    hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
    k = np.float32(max(params.softness, 1e-3))
    denom = np.float32(params.norm_denom())
    y_safe = np.maximum(hwc, 0.0)
    x_norm = np.sinh(y_safe * denom) / k
    black = np.asarray(params.black, dtype=np.float32)[None, None, :]
    x = x_norm * np.float32(max(params.scale, 1e-6)) + black
    x = np.where(np.isfinite(hwc), x, hwc).astype(np.float32, copy=False)
    return np.moveaxis(x, -1, 0) if ch_first else x


def reconstruct_linear_conservation(
    orig_linear: np.ndarray,
    starless_asinh: np.ndarray,
    params: AsinhDomainParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(starless_lin, stars_lin)`` with exact ``starless + stars == orig``."""
    orig = np.asarray(orig_linear, dtype=np.float32)
    sl_raw = asinh_unit_to_linear(starless_asinh, params)
    fin = np.isfinite(orig)
    sl_lin = np.where(fin, np.clip(sl_raw, np.minimum(orig, 0.0), np.maximum(orig, 0.0)), np.nan)
    st_lin = np.where(fin, orig - sl_lin, np.nan)
    return sl_lin.astype(np.float32), st_lin.astype(np.float32)


def make_dual_range_input(
    rgb: np.ndarray,
    params: AsinhDomainParams,
    *,
    sky_pedestal_norm: float = 0.010,
) -> np.ndarray:
    """Build 6-channel Dual-Range tensor: 3-ch ``y_asinh`` + 3-ch unclipped ``y_hdr_log`` [0..65535]."""
    arr = np.asarray(rgb, dtype=np.float32)
    ch_first = arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3
    hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
    y_asinh = np.clip(linear_to_asinh_unit(hwc, params, clip_unit=True), 0.0, 1.0)
    sky_rgb = (
        np.asarray(params.black, dtype=np.float32) + np.float32(sky_pedestal_norm * params.scale)
    )[None, None, :]
    ceil_ref = np.float32(1.0 if (0.0 < float(params.scale) < 10.0) else DEFAULT_ADU_CEIL)
    s_hdr = np.float32(max(0.25 * float(params.scale), 0.005 * float(ceil_ref)))
    excess = np.maximum(hwc - sky_rgb, 0.0)
    y_hdr = np.log1p(excess / s_hdr) / np.float32(np.log1p(float(ceil_ref) / float(s_hdr)))
    y_hdr = np.where(np.isfinite(hwc), np.clip(y_hdr, 0.0, 1.0), hwc).astype(np.float32)
    dual_hwc = np.concatenate([y_asinh, y_hdr], axis=2).astype(np.float32)
    return np.moveaxis(dual_hwc, -1, 0) if ch_first else dual_hwc


def ghs_matched_star_stretch(
    stars_lin_hwc: np.ndarray,
    sky_rgb: tuple[float, float, float] | np.ndarray,
    stretch_fn,
    *,
    star_gamma: float = 1.0,
) -> np.ndarray:
    """Stretch linear ``stars_lin`` using exact anchor GHS ``T`` matched to ``sky`` so Screen matches single-layer."""
    st = np.asarray(stars_lin_hwc, dtype=np.float32)
    fin = np.isfinite(st).all(axis=2)
    st_safe = np.maximum(np.where(fin[..., None], st, 0.0), 0.0).astype(np.float32)
    sky_vec = np.asarray(sky_rgb, dtype=np.float32).reshape(1, 1, 3)
    sky_hwc = np.broadcast_to(sky_vec, st_safe.shape).astype(np.float32)
    t_sky = np.clip(np.asarray(stretch_fn(sky_hwc), dtype=np.float32), 0.0, 0.999)
    t_sum = np.clip(np.asarray(stretch_fn(sky_hwc + st_safe), dtype=np.float32), 0.0, 1.0)
    t_star = np.clip((t_sum - t_sky) / np.maximum(1.0 - t_sky, np.float32(1e-4)), 0.0, 1.0)
    if abs(float(star_gamma) - 1.0) > 1e-4:
        t_star = np.power(t_star, np.float32(star_gamma))
    return np.where(fin[..., None], t_star, np.nan).astype(np.float32)


def exact_unscreen_star_stretch(
    orig_st_01: np.ndarray,
    sl_st_anchor_01: np.ndarray,
    *,
    denom_floor: float = 0.05,
) -> np.ndarray:
    """Recover exact Screen star layer so ``Screen(T(S_lin), T_star) == T(S_lin + Delta_stars)``.

    Eliminates double-stretching whenever NAFNet splits bright HDR nebula peaks
    or bright star aprons across both ``S_lin`` and ``Delta_stars``. Uses a smooth
    denominator floor ``denom_floor`` (default ``0.05``) to prevent amplifying noise
    in saturated HDR cores.
    """
    orig = np.asarray(orig_st_01, dtype=np.float32)
    sl = np.asarray(sl_st_anchor_01, dtype=np.float32)
    fin = np.isfinite(orig).all(axis=2) & np.isfinite(sl).all(axis=2)
    orig_c = np.clip(np.where(fin[..., None], orig, 0.0), 0.0, 1.0)
    sl_c = np.clip(np.where(fin[..., None], sl, 0.0), 0.0, 1.0)
    den = np.maximum(np.float32(1.0) - sl_c, np.float32(max(float(denom_floor), 1e-4)))
    t_star = np.clip((orig_c - sl_c) / den, 0.0, 1.0).astype(np.float32)
    if not fin.all():
        t_star[~fin] = np.nan
    return t_star


def suppress_stars_fringe_warm_safe(stars_lin_hwc: np.ndarray) -> tuple[np.ndarray, int]:
    """Run ``suppress_star_chromatic_fringe`` while protecting channel B on warm K/M stars.

    Preserves violet/blue chromatic-fringe trimming on hot A/B/F stars and red halo
    clamping, while keeping original linear B intact wherever local smoothed or pixel
    star light is warm yellow-orange (``R > 1.05 * G`` and ``B < G``) so K/M stars
    like 52 Cygni retain rich natural colour without muddy depleted-B aprons.
    """
    import cv2
    from astrostack.color_calib import suppress_star_chromatic_fringe

    arr = np.asarray(stars_lin_hwc, dtype=np.float32)
    fin = np.isfinite(arr).all(axis=2)
    safe = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    fr, n_px = suppress_star_chromatic_fringe(safe)
    sm = cv2.GaussianBlur(safe, (0, 0), sigmaX=2.5)
    warm_km = (
        ((sm[..., 0] > 1.05 * np.maximum(sm[..., 1], 1e-6)) & (sm[..., 2] < 0.96 * sm[..., 1]))
        | ((safe[..., 0] > 1.05 * np.maximum(safe[..., 1], 1e-6)) & (safe[..., 2] < safe[..., 1]))
    )
    out = fr.copy()
    out[..., 2] = np.where(warm_km, safe[..., 2], fr[..., 2])
    if not fin.all():
        out[~fin] = np.nan
    return out.astype(np.float32), int(n_px)


@dataclass(frozen=True)
class StarlessDeepResult:
    """SNR-adaptive ``Starless-Deep`` stretch output & diagnostics."""

    image: np.ndarray
    params: object
    b0: float
    sig_sky: float
    f_neb: float
    snr_faint: float
    g_smooth: float
    delta_d: float
    sigma_out: float
    sig_mottle: float = 0.0
    sig_eff: float = 0.0
    delta_d_local: float = 0.0


def _smoothstep(x: float, edge0: float, edge1: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _measure_background_mottle_30_120(
    interior: np.ndarray,
    b0: float,
    mad0: float,
    sig_sky: float,
) -> float:
    """Measure low-frequency 30-120 px DoG mottling RMS strictly on sky-only background pixels."""
    import cv2

    ih, iw = interior.shape
    if ih < 24 or iw < 24:
        return 0.0
    med_i = float(np.median(interior))
    sky_thr = max(b0 + 3.5 * max(sig_sky, 0.0), med_i + 2.5 * max(mad0, 0.0))
    if sky_thr <= b0:
        return 0.0
    obj_u8 = (interior > sky_thr).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    sky_mask = cv2.dilate(obj_u8, k_dil) == 0
    if int(sky_mask.sum()) < max(64, int(0.05 * interior.size)):
        return 0.0
    # Replace object/nebula pixels with sky median b0 so 19 px Gaussian never bleeds real objects into sky mottling
    sky_clean = np.where(sky_mask, interior, np.float32(b0)).astype(np.float32)
    if min(ih, iw) >= 1024:
        sh, sw = max(64, ih // 2), max(64, iw // 2)
        sc2 = cv2.resize(sky_clean, (sw, sh), interpolation=cv2.INTER_AREA)
        sm2 = cv2.resize(sky_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        g_lo = cv2.GaussianBlur(sc2, (0, 0), sigmaX=2.385, borderType=cv2.BORDER_REFLECT101)
        g_hi = cv2.GaussianBlur(sc2, (0, 0), sigmaX=9.55, borderType=cv2.BORDER_REFLECT101)
        vals = (g_lo - g_hi)[sm2]
        return float(np.sqrt(np.mean(vals * vals))) if vals.size else 0.0
    g_lo = cv2.GaussianBlur(sky_clean, (0, 0), sigmaX=4.77, borderType=cv2.BORDER_REFLECT101)
    g_hi = cv2.GaussianBlur(sky_clean, (0, 0), sigmaX=19.10, borderType=cv2.BORDER_REFLECT101)
    dog = g_lo - g_hi
    vals = dog[sky_mask]
    return float(np.sqrt(np.mean(vals * vals))) if vals.size else 0.0


def _build_signal_gated_mask(
    lum: np.ndarray,
    b0: float,
    sig_eff: float,
) -> np.ndarray:
    """Build smooth macro-feathered ``M_sig in [0, 1]`` isolating real nebula/signal from sky."""
    import cv2

    h, w = lum.shape
    if h < 16 or w < 16:
        return np.zeros((h, w), dtype=np.float32)
    # Compute small-scale smoothing and morphological opening at 2x downsample for 4K speed
    sw, sh = max(8, w // 2), max(8, h // 2)
    lum2 = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
    lum_sm = cv2.GaussianBlur(lum2, (0, 0), sigmaX=1.5, borderType=cv2.BORDER_REPLICATE)
    thr_lo = float(b0 + 3.8 * sig_eff)
    thr_hi = float(b0 + 7.2 * sig_eff)
    active = (lum_sm > thr_lo).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(active, cv2.MORPH_OPEN, k_open)
    if not opened.any():
        return np.zeros((h, w), dtype=np.float32)
    # Dilate surviving signal regions slightly so soft nebula skirts stay contiguous,
    # then gate soft ramp and macro-feather with sigma=18 px (BORDER_REPLICATE == edge).
    k_keep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = cv2.dilate(opened, k_keep) > 0
    soft = np.clip((lum_sm - thr_lo) / max(thr_hi - thr_lo, 1e-6), 0.0, 1.0).astype(np.float32)
    soft = np.where(keep, soft, np.float32(0.0))
    sm2 = cv2.GaussianBlur(soft, (0, 0), sigmaX=9.0, borderType=cv2.BORDER_REPLICATE)
    m_sig = cv2.resize(sm2, (w, h), interpolation=cv2.INTER_LINEAR)
    m_sig = np.where(m_sig < 0.02, np.float32(0.0), m_sig)
    return np.clip(m_sig, 0.0, 1.0).astype(np.float32)


def _hdr_core_rolloff_weight(
    anchor_01: np.ndarray,
    delta_d: float,
) -> np.ndarray:
    """Compute smooth highlight roll-off weight in ``[0, 0.94]`` preserving red/white HDR cores."""
    import cv2

    if delta_d <= 1.0:
        return np.zeros(anchor_01.shape[:2], dtype=np.float32)
    alpha_hdr = 0.94 * _smoothstep(delta_d, 1.0, 1.8)
    lum_a = (
        0.2126 * anchor_01[..., 0] + 0.7152 * anchor_01[..., 1] + 0.0722 * anchor_01[..., 2]
    ).astype(np.float32)
    max_a = np.max(anchor_01, axis=2).astype(np.float32)
    val_a = (0.5 * (lum_a + max_a)).astype(np.float32)
    val_sm = cv2.GaussianBlur(val_a, (0, 0), sigmaX=2.0, borderType=cv2.BORDER_REPLICATE)
    t = np.clip((val_sm - 0.30) / (0.60 - 0.30), 0.0, 1.0)
    roll = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return (np.float32(alpha_hdr) * roll).astype(np.float32)


def stretch_starless_deep(
    starless_lin_hwc: np.ndarray,
    anchor_params,
    *,
    delta_d_max: float = 3.5,
    noise_budget: float = 0.020,
    hp_per_delta_d: float = 0.04,
    hp_floor: float = 0.66,
    border_frac: float = 0.06,
) -> StarlessDeepResult:
    """Apply SNR-adaptive ``Starless-Deep`` GHS stretch (mottle-cap + signal-gated + HDR core).

    - Measures ``sig_eff = sqrt(sig_sky^2 + (2.5 * sig_mottle)^2)`` for global budget.
    - When global ``delta_d < 0.25`` and ``snr_faint > 3.5``, applies signal-gated local
      deep stretch ``delta_d_local`` strictly inside macro-feathered ``M_sig`` leaving sky at ``I_anchor``.
    - When global ``delta_d > 1.0``, rolls bright highlights (>0.38..0.72 anchor) smoothly
      toward ``I_anchor`` so HDR core micro-contrast is preserved with 0% clip >= 0.99.
    """
    from dataclasses import replace
    from astrostack.stretch import auto_ghs_stretch, ghs_payne_curve, luminance

    arr = np.asarray(starless_lin_hwc, dtype=np.float32)
    fin = np.isfinite(arr).all(axis=2)
    safe = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    lum = luminance(safe).astype(np.float32, copy=False)
    h, w = lum.shape
    y0 = int(round(border_frac * h)) if h >= 24 else 0
    x0 = int(round(border_frac * w)) if w >= 24 else 0
    interior = np.ascontiguousarray(lum[y0 : max(y0 + 1, h - y0), x0 : max(x0 + 1, w - x0)], dtype=np.float32)

    _rs = None
    try:
        import astrostack  # noqa: F401
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None

    stat_arr = np.ascontiguousarray(interior[::2, ::2], dtype=np.float32) if interior.size >= 1_500_000 else interior
    if _rs is not None and stat_arr.size >= 16:
        med0, mad0 = _rs.median_mad_f32_rs(stat_arr)
        mad0_f = float(mad0)
        sky_sample = stat_arr[stat_arr <= float(med0) + 2.5 * mad0_f] if mad0_f > 0.0 else stat_arr
        if sky_sample.size < 16:
            sky_sample = stat_arr
        b0_f, sig_f = _rs.median_mad_f32_rs(np.ascontiguousarray(sky_sample, dtype=np.float32))
        b0, sig_sky = float(b0_f), float(sig_f)
        sig_sky_pos = max(sig_sky, 1e-6)
        frac_active = float(np.mean(stat_arr > (b0 + 3.0 * sig_sky_pos)))
        if frac_active > 0.003:
            p_neb = float(_rs.percentile_f32_rs(stat_arr, 99.5))
        else:
            p_neb = float(_rs.percentile_f32_rs(stat_arr, 95.0))
    else:
        med0 = float(np.median(stat_arr))
        mad0_f = 1.4826 * float(np.median(np.abs(stat_arr - med0)))
        sky_sample = stat_arr[stat_arr <= med0 + 2.5 * mad0_f] if mad0_f > 0.0 else stat_arr
        if sky_sample.size < 16:
            sky_sample = stat_arr
        b0 = float(np.median(sky_sample))
        sig_sky = 1.4826 * float(np.median(np.abs(sky_sample - b0)))
        sig_sky_pos = max(sig_sky, 1e-6)
        frac_active = float(np.mean(stat_arr > (b0 + 3.0 * sig_sky_pos)))
        p_neb = float(np.percentile(stat_arr, 99.5 if frac_active > 0.003 else 95.0))

    sig_mottle = _measure_background_mottle_30_120(interior, b0, mad0_f, sig_sky)
    sig_eff = max(float(np.hypot(sig_sky, 2.5 * sig_mottle)), 1e-6)

    f_neb = max(p_neb - b0, 0.0)
    snr_faint = f_neb / sig_sky_pos
    g_smooth = _smoothstep(snr_faint, 2.0, 8.0)

    eff_budget = float(max(noise_budget, 0.022)) if float(getattr(anchor_params, "high_snr_damp", 0.0)) >= 0.20 else float(noise_budget)

    span = max(float(anchor_params.hi) - float(anchor_params.lo), 1e-6)
    h_step = max(0.05 * sig_eff, 1e-5 * span)
    xs = np.power(
        np.clip(
            [(b0 - h_step - float(anchor_params.lo)) / span, (b0 + h_step - float(anchor_params.lo)) / span],
            0.0,
            1.0,
        ),
        float(anchor_params.gamma),
    )

    def _sigma_out(dd: float) -> float:
        d_eff = float(np.clip(float(anchor_params.d1) + dd, 1e-3, 10.0))
        hp_eff = float(np.clip(float(anchor_params.hp) - hp_per_delta_d * dd, hp_floor, 1.0))
        ys = ghs_payne_curve(xs, d_eff, float(anchor_params.sp1), float(anchor_params.b1), 0.0, hp_eff)
        return float(((ys[1] - ys[0]) / (2.0 * h_step)) * sig_eff)

    hi_dd = min(float(delta_d_max) * g_smooth, max(0.0, 10.0 - float(anchor_params.d1)))
    sig_out_0 = _sigma_out(0.0)
    if hi_dd <= 1e-5 or sig_out_0 >= eff_budget:
        delta_d = 0.0
        sig_out_final = sig_out_0
    elif _sigma_out(hi_dd) <= eff_budget:
        delta_d = hi_dd
        sig_out_final = _sigma_out(hi_dd)
    else:
        lo_d, hi_d = 0.0, hi_dd
        for _ in range(26):
            mid = 0.5 * (lo_d + hi_d)
            if _sigma_out(mid) <= eff_budget:
                lo_d = mid
            else:
                hi_d = mid
        delta_d = lo_d
        sig_out_final = _sigma_out(delta_d)

    deep_params = replace(
        anchor_params,
        d1=float(np.clip(float(anchor_params.d1) + delta_d, 1e-3, 10.0)),
        hp=float(np.clip(float(anchor_params.hp) - hp_per_delta_d * delta_d, hp_floor, 1.0)),
    )
    sat_b = 1.08 if delta_d > 0.25 else 1.15
    stretched = auto_ghs_stretch(safe, params=deep_params, sat_boost=sat_b, snr_adaptive=True)
    out01 = np.clip(stretched, 0.0, 1.0).astype(np.float32)

    delta_d_local = 0.0
    if delta_d < 0.25 and snr_faint > 3.5:
        m_sig = _build_signal_gated_mask(lum, b0, sig_eff)
        if float(np.max(m_sig)) > 0.05:
            delta_d_local = float(min(0.55, max(0.38, 0.52 * g_smooth)))
            local_params = replace(
                anchor_params,
                d1=float(np.clip(float(anchor_params.d1) + delta_d_local, 1e-3, 10.0)),
                hp=float(np.clip(float(anchor_params.hp) - hp_per_delta_d * delta_d_local, hp_floor, 1.0)),
            )
            anchor_01 = out01 if delta_d <= 1e-5 else np.clip(
                auto_ghs_stretch(safe, params=anchor_params, sat_boost=1.15, snr_adaptive=True), 0.0, 1.0
            ).astype(np.float32)
            local_01 = np.clip(
                auto_ghs_stretch(safe, params=local_params, sat_boost=1.08, snr_adaptive=True), 0.0, 1.0
            ).astype(np.float32)
            out01 = np.clip((1.0 - m_sig[..., None]) * anchor_01 + m_sig[..., None] * local_01, 0.0, 1.0).astype(np.float32)
    elif delta_d > 1.0:
        anchor_01 = np.clip(
            auto_ghs_stretch(safe, params=anchor_params, sat_boost=1.15, snr_adaptive=True), 0.0, 1.0
        ).astype(np.float32)
        w_hdr = _hdr_core_rolloff_weight(anchor_01, delta_d)
        if float(np.max(w_hdr)) > 1e-4:
            out01 = np.clip((1.0 - w_hdr[..., None]) * out01 + w_hdr[..., None] * anchor_01, 0.0, 1.0).astype(np.float32)

    if not fin.all():
        out01[~fin] = np.nan
    return StarlessDeepResult(
        image=out01,
        params=deep_params,
        b0=b0,
        sig_sky=sig_sky,
        f_neb=f_neb,
        snr_faint=snr_faint,
        g_smooth=g_smooth,
        delta_d=delta_d,
        sigma_out=sig_out_final,
        sig_mottle=sig_mottle,
        sig_eff=sig_eff,
        delta_d_local=delta_d_local,
    )


def _repair_wide_halo_filament_patch(
    sl_p: np.ndarray,
    fin_p: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    rr: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    *,
    r_core: float = 18.0,
) -> np.ndarray:
    """Two-phase wide-halo subtraction + directional filament-aware core infill + grain match."""
    import cv2

    ph, pw, _ = sl_p.shape
    theta = np.arctan2(dy, dx)

    m_far = fin_p & (rr >= 56.0) & (rr <= 74.0)
    r_fade_start, r_fade_end = 56.0, 64.0
    if int(m_far.sum()) < 60:
        max_r = float(np.max(rr[fin_p])) if fin_p.any() else 48.0
        r_fade_start = max(34.0, max_r - 12.0)
        r_fade_end = max(r_fade_start + 6.0, max_r - 4.0)
        m_far = fin_p & (rr >= r_fade_start) & (rr <= max_r)
    if int(m_far.sum()) < 30:
        return sl_p

    b_far = np.percentile(sl_p[m_far], 25.0, axis=0).astype(np.float32)
    far_lum = np.mean(sl_p[m_far], axis=1)
    far_med = float(np.median(far_lum))
    dark_far = far_lum[far_lum <= far_med]
    sig_sky = max(1.4826 * float(np.median(np.abs(dark_far - far_med))) if dark_far.size else 1.0, 0.5)

    # Phase A: concentric 2-px P25(r) halo pedestal subtraction (strictly no change where h_map == 0!)
    r_max_bin = float(int(np.ceil(r_fade_end + 12.0)))
    radii = np.arange(0.0, r_max_bin, 2.0, dtype=np.float32)
    r_centers = radii + 1.0
    t_fade = np.clip((radii - r_fade_start) / max(r_fade_end - r_fade_start, 1e-3), 0.0, 1.0)
    fade_w = ((0.5 * (1.0 + np.cos(np.pi * t_fade))) * (radii < r_fade_end)).astype(np.float32)

    p_a = sl_p.copy()
    fin_f = fin_p.ravel()
    rr_f = rr.ravel()[fin_f]
    bin_f = np.clip((rr_f * np.float32(0.5)).astype(np.int32), 0, len(radii) - 1)
    order_r = np.argsort(bin_f, kind="mergesort")
    bins_sorted = bin_f[order_r]
    starts = np.searchsorted(bins_sorted, np.arange(len(radii)), side="left")
    ends = np.searchsorted(bins_sorted, np.arange(len(radii)), side="right")
    sl_f = sl_p.reshape(-1, 3)[fin_f][order_r]

    for c in range(3):
        prof = np.zeros(len(radii), dtype=np.float32)
        col_c = sl_f[:, c]
        bf_c = float(b_far[c])
        for i in range(len(radii)):
            s0, s1 = int(starts[i]), int(ends[i])
            if s1 > s0:
                prof[i] = max(0.0, float(np.percentile(col_c[s0:s1], 25.0)) - bf_c)
        for j in range(len(prof) - 2, -1, -1):
            prof[j] = max(prof[j], prof[j + 1])
        prof = cv2.GaussianBlur(prof.reshape(1, -1), (1, 0), sigmaX=1.25, borderType=cv2.BORDER_REPLICATE).ravel()
        prof = prof * fade_w
        h_map = np.interp(rr.ravel(), r_centers, prof, left=prof[0], right=0.0).reshape(rr.shape).astype(np.float32)
        floor_c = np.float32(bf_c - 1.5 * sig_sky)
        sub_allowed = np.minimum(h_map, np.maximum(sl_p[..., c] - floor_c, np.float32(0.0)))
        p_a[..., c] = sl_p[..., c] - sub_allowed

    # Phase B: directional filament-aware infill over r <= r_core
    r_ref_hi = r_core + 22.0
    m_ref = fin_p & (rr >= r_core + 2.0) & (rr <= r_ref_hi)
    if int(m_ref.sum()) < 60:
        return p_a

    lum_a = np.mean(np.nan_to_num(p_a, nan=0.0), axis=2)
    med_ref = float(np.median(lum_a[m_ref]))
    mad_ref = max(1.4826 * float(np.median(np.abs(lum_a[m_ref] - med_ref))), 1.0)
    fit_mask = m_ref & (np.abs(lum_a - med_ref) <= 3.5 * mad_ref)
    if int(fit_mask.sum()) < 60:
        fit_mask = m_ref

    p98_ref = float(np.percentile(lum_a[m_ref], 98.5))
    m_dir = m_ref & (lum_a <= p98_ref + 2.0 * mad_ref)
    p25_ref = float(np.percentile(lum_a[m_dir], 25.0))
    w_ang = np.maximum(lum_a[m_dir] - p25_ref, 0.0)
    w_sum = float(np.sum(w_ang))
    if w_sum > 1e-6:
        c2 = float(np.sum(w_ang * np.cos(2.0 * theta[m_dir]))) / w_sum
        s2 = float(np.sum(w_ang * np.sin(2.0 * theta[m_dir]))) / w_sum
        theta0 = 0.5 * float(np.arctan2(s2, c2))
        aniso = float(np.clip(np.hypot(c2, s2) / 0.55, 0.0, 1.0))
    else:
        theta0, aniso = 0.0, 0.0

    nx, ny = dx / np.float32(r_ref_hi), dy / np.float32(r_ref_hi)
    design = np.stack([np.ones_like(nx), nx, ny], axis=-1)
    A = design[fit_mask].astype(np.float64)
    reg = np.diag([0.0, 1e-2, 1e-2])
    AtA = A.T @ A + reg
    i_plane = np.empty_like(p_a)
    for c in range(3):
        yv = p_a[fit_mask, c].astype(np.float64)
        cf = np.linalg.solve(AtA, A.T @ yv)
        res = yv - (A @ cf)
        mr = max(1.4826 * float(np.median(np.abs(res))), 1.0)
        wi = np.minimum(1.0, (2.0 * mr) / np.maximum(np.abs(res), 1e-6))
        Aw = A * wi[:, None]
        cf = np.linalg.solve(Aw.T @ A + reg, Aw.T @ yv)
        i_plane[..., c] = np.tensordot(design.astype(np.float64), cf, axes=([2], [0])).astype(np.float32)

    cos_t, sin_t = np.float32(np.cos(theta0)), np.float32(np.sin(theta0))
    uu = dx * cos_t + dy * sin_t
    vv = -dx * sin_t + dy * cos_t
    r_b = float(r_core + 4.0)
    v_grid = np.arange(-int(np.ceil(r_b)), int(np.ceil(r_b)) + 1, dtype=np.float32)
    neg_end = np.zeros((len(v_grid), 3), dtype=np.float32)
    pos_end = np.zeros((len(v_grid), 3), dtype=np.float32)
    offsets = np.arange(0.5, 7.5, 1.0, dtype=np.float32)
    for idx_v, vg in enumerate(v_grid):
        u_edge = float(np.sqrt(max(r_b * r_b - float(vg) * float(vg), 1.0)))
        for sgn, dst in [(-1.0, neg_end), (1.0, pos_end)]:
            us = sgn * (u_edge + offsets)
            xs = np.clip(np.rint(cx_loc + us * cos_t - vg * sin_t).astype(np.int32), 0, pw - 1)
            ys = np.clip(np.rint(cy_loc + us * sin_t + vg * cos_t).astype(np.int32), 0, ph - 1)
            dst[idx_v] = np.median(p_a[ys, xs], axis=0)

    u_lim = np.sqrt(np.maximum(np.float32(r_b * r_b) - vv * vv, np.float32(1.0)))
    t_chord = np.clip((uu + u_lim) / (2.0 * u_lim), 0.0, 1.0)
    v_clip = np.clip(vv, v_grid[0], v_grid[-1])
    i_chord = np.empty_like(p_a)
    for c in range(3):
        c_neg = np.interp(v_clip.ravel(), v_grid, neg_end[:, c]).reshape(vv.shape).astype(np.float32)
        c_pos = np.interp(v_clip.ravel(), v_grid, pos_end[:, c]).reshape(vv.shape).astype(np.float32)
        i_chord[..., c] = (1.0 - t_chord) * c_neg + t_chord * c_pos

    i_fill = np.float32(aniso) * i_chord + np.float32(1.0 - aniso) * i_plane
    q_lo, q_hi = np.percentile(p_a[m_ref], [1.0, 99.0], axis=0)
    i_fill = np.clip(i_fill, q_lo - 2.0 * mad_ref, q_hi + 2.0 * mad_ref).astype(np.float32)

    # Synthesize spatially matched sky grain from high-pass residuals of clean annulus so infill is not smooth putty
    hp_p = p_a - cv2.GaussianBlur(p_a, (0, 0), sigmaX=3.5, borderType=cv2.BORDER_REPLICATE)
    rng_g = np.random.default_rng(int(round(cx_loc * 131 + cy_loc * 17)) & 0x7FFFFFFF)
    grain_raw = rng_g.normal(0.0, 1.0, size=(ph, pw, 3)).astype(np.float32)
    grain_corr = cv2.GaussianBlur(grain_raw, (0, 0), sigmaX=0.85, borderType=cv2.BORDER_REPLICATE)
    for c in range(3):
        hp_c = hp_p[fit_mask, c]
        sd_hp = float(1.4826 * np.median(np.abs(hp_c - np.median(hp_c)))) if hp_c.size else 0.0
        sd_gn = max(float(np.std(grain_corr[..., c])), 1e-6)
        i_fill[..., c] += grain_corr[..., c] * np.float32(sd_hp / sd_gn)

    t_w = np.clip((rr - (r_core - 6.0)) / 10.0, 0.0, 1.0)
    w_core = (0.5 * (1.0 + np.cos(np.pi * t_w))) * (rr < (r_core + 4.0)) * fin_p
    return np.maximum((1.0 - w_core[..., None]) * p_a + w_core[..., None] * i_fill, 0.0).astype(np.float32)


def radial_chroma_clamped_core_repair(
    sl_lin: np.ndarray,
    pre_lin: np.ndarray,
    *,
    sat_adu: float = 0.75 * 65535.0,
    peak_adu: float = 0.88 * 65535.0,
    max_candidates: int = 16,
) -> tuple[np.ndarray, int]:
    """Repair residual saturated-star scars + wide halo pedestal in linear Starless.

    Strict multi-stage safety gates ensure zero modification of extended targets
    (e.g. M 42 Trapezium, M 87 core, NGC 7023/7293) or healthy bright stars (Alcyone).
    When triggered on a saturated point-source scar, runs ``_repair_wide_halo_filament_patch``
    (Phase A concentric P25(r) halo pedestal subtraction + Phase B directional filament infill).
    """
    sl_arr = np.asarray(sl_lin, dtype=np.float32)
    pre_arr = np.asarray(pre_lin, dtype=np.float32)
    if sl_arr.shape != pre_arr.shape or sl_arr.ndim != 3 or sl_arr.shape[2] != 3:
        raise ValueError(f"Expected matching (H,W,3) arrays, got {sl_arr.shape} vs {pre_arr.shape}")

    # Fast 2x-strided single-pass peak screen (catches >=3 px cores, zero full-res copy when skipped)
    sub = pre_arr[::2, ::2]
    max_sub = np.max(sub, axis=2)
    if not np.any(max_sub >= float(0.70 * peak_adu)):
        return sl_arr.copy(), 0
    sat_sub = max_sub >= float(0.85 * sat_adu)

    import cv2

    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(sat_sub.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return sl_arr.copy(), 0

    h, w, _ = sl_arr.shape
    comp_ids = sorted(range(1, n_labels), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)[:max_candidates]
    repaired = 0
    out: np.ndarray | None = None
    r_screen = 50
    r_patch = 80

    for cid in comp_ids:
        area_full = int(stats[cid, cv2.CC_STAT_AREA]) * 4
        if area_full < 2 or area_full > 4096:
            continue
        cx0 = float(centroids[cid, 0]) * 2.0
        cy0 = float(centroids[cid, 1]) * 2.0

        # Refine saturated component centroid accurately at native 1x inside 25x25 core window
        rx0, rx1 = max(0, int(round(cx0)) - 12), min(w, int(round(cx0)) + 13)
        ry0, ry1 = max(0, int(round(cy0)) - 12), min(h, int(round(cy0)) + 13)
        pre_core = pre_arr[ry0:ry1, rx0:rx1]
        max_core = np.max(np.nan_to_num(pre_core, nan=0.0), axis=2)
        if float(np.max(max_core)) < float(peak_adu):
            continue
        sat_local = max_core >= float(sat_adu)
        if int(sat_local.sum()) < 3:
            continue
        ys_l, xs_l = np.nonzero(sat_local)
        cx = float(rx0) + float(np.mean(xs_l))
        cy = float(ry0) + float(np.mean(ys_l))

        # Stage 1: cheap 101x101 screening patch before running wide-halo Phase A/B
        sx0, sx1 = max(0, int(np.floor(cx)) - r_screen), min(w, int(np.ceil(cx)) + r_screen + 1)
        sy0, sy1 = max(0, int(np.floor(cy)) - r_screen), min(h, int(np.ceil(cy)) + r_screen + 1)
        if (sx1 - sx0) < 32 or (sy1 - sy0) < 32:
            continue

        pre_s = pre_arr[sy0:sy1, sx0:sx1]
        pre_s_lum = np.max(pre_s, axis=2)
        sl_s = (out if out is not None else sl_arr)[sy0:sy1, sx0:sx1]
        fin_s = np.isfinite(sl_s).all(axis=2) & np.isfinite(pre_s).all(axis=2)

        yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1]
        rr_s = np.hypot(xx_s.astype(np.float32) - np.float32(cx), yy_s.astype(np.float32) - np.float32(cy))

        m_outer = fin_s & (rr_s >= 35.0) & (rr_s <= 48.0)
        m_ring7 = fin_s & (rr_s >= 7.0) & (rr_s <= 11.0)
        m_core3 = fin_s & (rr_s <= 3.0)
        m_core8 = fin_s & (rr_s <= 8.0)
        m_ridge = fin_s & (rr_s >= 10.0) & (rr_s <= 16.0)
        if int(m_outer.sum()) < 80 or int(m_ring7.sum()) < 16 or int(m_core3.sum()) < 4:
            continue

        pre_lum = np.nan_to_num(pre_s_lum, nan=0.0)
        sl_lum = np.mean(np.nan_to_num(sl_s, nan=0.0), axis=2)
        bg_outer = float(np.median(pre_lum[m_outer]))
        core_pk = float(np.max(pre_lum[m_core3]))
        ring7_med = float(np.median(pre_lum[m_ring7]))
        sl_core_med = float(np.median(sl_lum[m_core8]))

        if core_pk < float(peak_adu):
            continue
        steepness = (core_pk - bg_outer) / max(ring7_med - bg_outer, 1.0)
        if steepness < 12.0 or sl_core_med > 0.15 * core_pk:
            continue

        outer_rgb = np.median(sl_s[m_outer], axis=0)
        core_rgb = np.median(sl_s[m_core8], axis=0)
        ridge_rgb = np.median(sl_s[m_ridge], axis=0)
        d_core = core_rgb - outer_rgb
        d_ridge = ridge_rgb - outer_rgb

        span_ridge = float(np.max(d_ridge) - np.min(d_ridge))
        has_red_bullseye = (
            float(d_ridge[0]) > 10.0
            and float(d_ridge[0]) >= float(max(d_ridge[1], d_ridge[2]))
            and span_ridge > 6.0
        )
        has_core_dip = float(np.mean(d_core)) < -8.0
        if not (has_red_bullseye or has_core_dip):
            continue

        # Stage 2: allocate copy lazily and apply 161x161 Phase A + Phase B repair
        if out is None:
            out = sl_arr.copy()
        x0, x1 = max(0, int(np.floor(cx)) - r_patch), min(w, int(np.ceil(cx)) + r_patch + 1)
        y0, y1 = max(0, int(np.floor(cy)) - r_patch), min(h, int(np.ceil(cy)) + r_patch + 1)
        sl_p = out[y0:y1, x0:x1]
        pre_p = pre_arr[y0:y1, x0:x1]
        fin_p = np.isfinite(sl_p).all(axis=2) & np.isfinite(pre_p).all(axis=2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx.astype(np.float32) - np.float32(cx)
        dy = yy.astype(np.float32) - np.float32(cy)
        rr = np.hypot(dx, dy)

        repaired_patch = _repair_wide_halo_filament_patch(
            sl_p, fin_p, dx, dy, rr, cx - float(x0), cy - float(y0), r_core=18.0
        )
        out[y0:y1, x0:x1] = np.where(fin_p[..., None], repaired_patch, sl_p)
        repaired += 1

    return (out if out is not None else sl_arr.copy()), repaired
