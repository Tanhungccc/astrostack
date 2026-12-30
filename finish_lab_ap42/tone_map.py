"""Pure global monotonic 2-stage GHS tone-mapping and compact star stretch."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sky_mask import robust_med_mad
from hdr_oklab import guided_log_base_hdr_compress, oklab_adaptive_l0_gamut_clip


def _remap_x_toe(xv: np.ndarray, x_sky: float, sp_val: float) -> np.ndarray:
    if x_sky <= sp_val + 1e-6:
        return xv
    u = np.clip(xv / x_sky, 0.0, 1.0)
    lo_part = sp_val * (0.30 * u + 0.70 * u * u)
    hi_part = sp_val + (1.0 - sp_val) * ((xv - x_sky) / max(1.0 - x_sky, 1e-6))
    return np.where(xv <= x_sky, lo_part, hi_part).astype(np.float32)


def _bisect_upper(pred, lo: float, hi: float, steps: int, take_mid: bool = False) -> float:
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) if take_mid else lo


def _solve_2stage_ghs_params(
    x_sky: float,
    span: float,
    sig_eff_cap: float,
    sig_multi: float,
    target_bg: float,
    mottle_slope_cap: float,
    hp: float,
    *,
    d2_init: float = 2.65,
    sp2_sigma: float = 8.0,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Solve 2-stage 1D global monotonic Payne GHS parameters locking background & noise slope."""
    from astrostack.stretch import ghs_payne_curve

    def _solve_d_for_bg(tbg: float, b_val: float, sp_val: float) -> float:
        sp_a = np.array([sp_val], dtype=np.float32)
        return _bisect_upper(lambda m: float(ghs_payne_curve(sp_a, m, sp_val, b_val, 0.0, hp)[0]) < tbg, 0.05, 10.0, 28, True)

    dx_sig = 0.25 * sig_eff_cap / span
    x_piv = min(0.85, x_sky + float(sp2_sigma) * max(sig_multi, 1e-6) / span)
    x2_sky = np.array([x_sky, min(1.0, x_sky + 2.0 * dx_sig), x_piv], dtype=np.float32)

    def _sky_noise_out(d_val: float, b_val: float, sp_val: float) -> float:
        y2 = ghs_payne_curve(_remap_x_toe(x2_sky[:2], x_sky, sp_val), d_val, sp_val, b_val, 0.0, hp)
        return float(y2[1] - y2[0]) / max(0.5 * sig_eff_cap, 1e-9) * sig_eff_cap

    def _solve_stage(tbg1: float, d2_val: float) -> tuple[float, float, float, float, float, float, float]:
        sp_lo_t = min(x_sky, 0.78 * tbg1)
        sp_hi_t = min(max(x_sky, sp_lo_t), 0.94 * tbg1) if x_sky > sp_lo_t else sp_lo_t
        sp_t, b_t = sp_lo_t, 1.65
        d_t = _solve_d_for_bg(tbg1, b_t, sp_t)
        cap1 = 1.15 * mottle_slope_cap
        if _sky_noise_out(d_t, b_t, sp_t) > cap1:
            for bt in (1.45, 1.20):
                b_t = bt
                d_hi = _solve_d_for_bg(tbg1, b_t, sp_hi_t)
                if _sky_noise_out(d_hi, b_t, sp_hi_t) <= cap1:
                    a_s, b_s = sp_lo_t, sp_hi_t
                    for _ in range(14):
                        m_s = 0.5 * (a_s + b_s)
                        if _sky_noise_out(_solve_d_for_bg(tbg1, b_t, m_s), b_t, m_s) <= cap1:
                            b_s = m_s
                        else:
                            a_s = m_s
                    sp_t, d_t = b_s, _solve_d_for_bg(tbg1, b_t, b_s)
                    break
                sp_t, d_t = sp_hi_t, d_hi
            if _sky_noise_out(d_t, b_t, sp_t) > cap1:
                d_t = _bisect_upper(lambda m: _sky_noise_out(m, b_t, sp_t) <= cap1, 0.05, d_t, 16)

        y1_s = ghs_payne_curve(_remap_x_toe(x2_sky, x_sky, sp_t), d_t, sp_t, b_t, 0.0, hp)
        lp2 = float(np.clip(float(y1_s[0]) + 0.010, 0.020, 0.095))
        sp2 = float(np.clip(float(y1_s[2]), lp2 + 0.025, 0.22))
        d2_eff = float(np.clip(d2_val - 0.14 * min(d_t, 2.0), 1.30, 3.05))
        y2_s = ghs_payne_curve(y1_s[:2].astype(np.float32), d2_eff, sp2, 1.25, lp2, 0.93)
        sky_slope = float(y2_s[1] - y2_s[0]) / max(0.5 * sig_eff_cap, 1e-9) * sig_eff_cap
        return float(y2_s[0]), sky_slope, d_t, sp_t, b_t, d2_eff, sp2

    def _solve_tbg1(d2_val: float):
        tbg1_opt = _bisect_upper(lambda m: _solve_stage(m, d2_val)[0] < target_bg, 0.014, min(0.095, target_bg + 0.015), 14, True)
        return tbg1_opt, _solve_stage(tbg1_opt, d2_val)

    d2_base = float(d2_init)
    tbg1_opt, stg = _solve_tbg1(d2_base)
    if stg[1] > mottle_slope_cap:
        d2_base = _bisect_upper(lambda m: _solve_tbg1(m)[1][1] <= mottle_slope_cap, 1.10, d2_base, 10)
        tbg1_opt, stg = _solve_tbg1(d2_base)
    _, _, d1, sp1, b1, d2_eff, sp2 = stg
    return tbg1_opt, d2_base, d1, sp1, b1, d2_eff, sp2, x_sky / max(sp1, 1e-6)


def _eval_lut_shoulder(
    x_raw: np.ndarray,
    x_sky: float,
    y_lut: np.ndarray,
    slope_top: float,
    knee_y: float,
    ceil_y: float,
    d_k: float,
    fin: np.ndarray,
) -> np.ndarray:
    idx = np.where(fin, np.clip(x_raw, 0.0, 1.0), x_sky) * 65535.0
    i0 = idx.astype(np.int32)
    y = (y_lut[i0] + (idx - i0).astype(np.float32) * (y_lut[np.minimum(i0 + 1, 65535)] - y_lut[i0])).astype(np.float32)
    over = fin & (x_raw > 1.0)
    if over.any():
        y[over] = (float(y_lut[-1]) + 0.35 * np.log1p(np.maximum(x_raw[over] - 1.0, 0.0) * (slope_top / 0.35))).astype(np.float32)
    over_k = fin & (y > knee_y)
    if over_k.any():
        dv = y[over_k] - knee_y
        y[over_k] = (knee_y + (ceil_y - knee_y) * (dv / (dv + d_k))).astype(np.float32)
    return y
def rgbblend_01(
    sf_rgb: np.ndarray,
    tf_rgb: np.ndarray,
    fin: np.ndarray,
    *,
    ceil_c: float = 0.965,
    m_cb: float = 1.0,
) -> np.ndarray:
    """Siril 1.4.5 `rgbblend` (`core/arithm.h:66`): transition `sf -> tf` cleanly when `max(sf) > ceil_c`."""
    sf = np.maximum(sf_rgb, 0.0).astype(np.float32)
    tf = np.clip(tf_rgb, 0.0, ceil_c).astype(np.float32)
    sfmax = np.max(sf, axis=2)
    tfmax = np.max(tf, axis=2)
    d = sfmax - tfmax
    need = fin & ((tfmax + m_cb * d) > ceil_c) & (np.abs(d) > 1e-6)
    k = np.full(sf.shape[:2], m_cb, dtype=np.float32)
    if need.any():
        cand = (ceil_c - tfmax[need]) / d[need]
        k[need] = np.clip(np.minimum(m_cb, cand), 0.0, 1.0).astype(np.float32)
    out = (1.0 - k[..., None]) * tf + k[..., None] * sf
    return np.clip(out, 0.0, ceil_c).astype(np.float32)


def tone_map_color_preserving(
    rgb_hwc: np.ndarray,
    mad_sky_post: float,
    sig_multi: float,
    *,
    target_bg: float = 0.043,
    sat_boost: float = 1.14,
    mottle_slope_cap: float = 0.042,
    sig_mottle: float = 0.0,
    is_split_starless: bool = False,
    is_lp: bool = False,
    sky_med_ref: float | None = None,
    star_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Pure 1D global monotonic 2-stage Payne GHS LUT + Guided-Filter HDR + Oklab gamut fit."""
    from astrostack.stretch import ghs_payne_curve

    hwc = np.asarray(rgb_hwc, dtype=np.float32)
    fin = np.isfinite(hwc).all(axis=2)
    lum = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)
    lum_f = lum[fin]
    med0, mad0 = robust_med_mad(lum_f)
    sky_vals = lum_f[lum_f <= med0 + 1.8 * mad0]
    est_med, sky_mad_actual = robust_med_mad(sky_vals if sky_vals.size >= 64 else lum_f)
    sky_med = float(sky_med_ref) if (sky_med_ref is not None and np.isfinite(sky_med_ref)) else est_med
    sig_blk_pre = max(sky_mad_actual, mad_sky_post, 0.45 * sig_mottle, 1e-5)

    hwc_hdr, hdr_base_info = guided_log_base_hdr_compress(
        hwc,
        fin,
        sky_med=sky_med,
        sig_blk=sig_blk_pre,
        is_split_starless=is_split_starless,
        star_mask=star_mask,
    )
    if hdr_base_info.get("hdr_guided_frac", 0.0) > 0.0:
        hwc = hwc_hdr
        lum = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)
        lum_f = lum[fin]

    h, w = lum.shape
    m_dim = min(h, w)
    s4 = cv2.resize(np.where(fin, lum, sky_med), (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
    bg_s4 = cv2.medianBlur(s4.astype(np.float32), 5)
    p9985 = float(np.percentile(cv2.medianBlur(np.where(fin, lum, sky_med), 3), 99.85))
    p999 = float(np.percentile(lum_f, 99.9))
    p9999 = float(np.percentile(lum_f, 99.99))

    diff4 = s4 - bg_s4
    _, d4_sig = robust_med_mad(diff4)
    star4 = (diff4 > max(12.0 * d4_sig, 4.0 * sig_multi)).astype(np.uint8)
    if star4.any():
        st4_k = max(5, int(round(0.0033 * m_dim)) | 1)
        st4_m = cv2.dilate(star4, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (st4_k, st4_k))) > 0
        ns4 = s4[~st4_m]
        p999_ns = float(np.percentile(ns4, 99.9)) if ns4.size >= 32 else p999
    else:
        p999_ns = p999

    sig_blk = max(sky_mad_actual, mad_sky_post, 0.45 * sig_mottle, 1e-5)
    s_blur = cv2.GaussianBlur(s4, (0, 0), max(1.5, 0.002 * m_dim))
    _, s_b_sig = robust_med_mad(s_blur[s_blur <= med0 + 1.8 * mad0] if np.any(s_blur <= med0 + 1.8 * mad0) else s_blur)
    sh_s, sw_s = s_blur.shape
    s_int = s_blur[sh_s // 10 : (9 * sh_s) // 10, sw_s // 10 : (9 * sw_s) // 10]
    fin_int = fin[h // 10 : (9 * h) // 10, w // 10 : (9 * w) // 10]
    lum_int = lum[h // 10 : (9 * h) // 10, w // 10 : (9 * w) // 10][fin_int] if fin_int.any() else lum_f
    dust_neg_sig = (sky_med - float(np.percentile(s_int if s_int.size >= 64 else s_blur, 0.45))) / max(s_b_sig, sig_mottle, 1e-6)
    # Interior smoothed 0.45% dip separates true interior dust (M42) from outer dither/edge dips (C34/M45/M87)
    has_dark_dust = dust_neg_sig > 2.35

    heavy_dust_dome = bool(is_split_starless and (sig_mottle > 0.34 * max(mad_sky_post, 1e-6)))
    hi_raw = max(p999, p9985)
    ns_span = max(p999_ns - sky_med, 1e-6)
    if (hi_raw - sky_med) >= (12.0 if has_dark_dust else 7.5) * ns_span:
        hi = min(hi_raw, sky_med + (10.0 if has_dark_dust else 6.0) * ns_span)
    else:
        hi = hi_raw
    extreme_dr_snr = (p9999 - sky_med) / max(sig_blk, 1e-6)
    if has_dark_dust and extreme_dr_snr > 1200.0:
        hi = max(hi, min(float(np.percentile(lum_f, 99.96)), sky_med + 12.0 * ns_span))
    if heavy_dust_dome or is_split_starless:
        # Exclude compact star cores so bright Pleiades/Iris stars never inflate `hi` & crush dust midtones
        ns_full = fin & (~(np.asarray(star_mask, dtype=bool))) if (star_mask is not None and np.any(star_mask)) else fin
        p9985_sl = float(np.percentile(lum[ns_full] if int(ns_full.sum()) >= 256 else lum_f, 99.85))
        hi = max(hi, sky_med + max(1.16 * max(p9985_sl - sky_med, 0.0), 125.0 * max(sig_multi, 1e-5), 210.0 * max(sig_mottle, 1e-5)))
    elif not is_split_starless and hdr_base_info.get("hdr_guided_frac", 0.0) > 0.0:
        # High-DR galaxy bulges (M31): preserve pinpoint nucleus & outer blue arms without flattening core
        hi_cap = min(float(np.percentile(lum_f, 99.88)), sky_med + max(6.0 * ns_span, 80.0 * max(sig_multi, 1e-5)))
        hi = min(hi, max(hi_cap, sky_med + 52.0 * max(sig_multi, sky_mad_actual, 1e-5)))
    hi = max(hi, sky_med + 52.0 * max(sig_multi, sky_mad_actual, 1e-5))

    protect_dust = has_dark_dust or heavy_dust_dome
    k_black = 4.4 if protect_dust else 3.9
    dust_floor = float(np.percentile(lum_int, 0.25 if protect_dust else 0.15))
    lo = sky_med - k_black * sig_blk
    if protect_dust:
        lo = min(lo, dust_floor - 1.8 * sig_blk)
    else:
        # Guard against edge craters or negative RL dips inflating x_sky (e.g. C34_LP)
        lo = max(min(lo, dust_floor - 0.8 * sig_blk), sky_med - 4.6 * sig_blk)
    span = max(hi - lo, 1e-6)
    x_sky = float(np.clip((sky_med - lo) / span, 1e-5, 0.85))

    core_snr = max(0.0, (p9985 - sky_med) / max(sig_blk, 1e-6))
    t_hdr = float(np.clip((math.log10(max(core_snr, 1.0)) - 1.40) / 0.90, 0.0, 1.0))
    hp = 0.91 - 0.17 * t_hdr
    sig_eff_cap = max(sig_multi, 1.05 * sig_mottle, sig_blk, 1e-6)

    is_single_hdr = bool((not is_split_starless) and hdr_base_info.get("hdr_guided_frac", 0.0) >= 0.00018)
    is_clean_emission = bool(is_split_starless and is_lp and (not heavy_dust_dome) and hdr_base_info.get("hdr_guided_frac", 0.0) == 0.0)
    d2_target = 2.08 if heavy_dust_dome else (2.52 if is_single_hdr else (2.48 if is_clean_emission else (2.15 if (is_split_starless and hdr_base_info.get("hdr_guided_frac", 0.0) == 0.0) else (2.68 if is_split_starless else 3.15))))
    slope_cap_eff = float(mottle_slope_cap) * (1.25 if heavy_dust_dome else (2.85 if is_single_hdr else (1.42 if is_clean_emission else (1.22 if (is_split_starless and hdr_base_info.get("hdr_guided_frac", 0.0) == 0.0) else (1.42 if is_split_starless else 2.25)))))
    target_bg_eff = float(target_bg) * (0.90 if heavy_dust_dome else 1.0)
    _, d2_base, d1, sp1, b1, d2_eff, sp2, toe_ratio = _solve_2stage_ghs_params(
        x_sky, span, sig_eff_cap, sig_multi, target_bg_eff, slope_cap_eff, hp, d2_init=d2_target, sp2_sigma=(3.4 if is_single_hdr else (4.8 if (not is_split_starless) else 8.0))
    )

    grid = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
    y1_grid = ghs_payne_curve(_remap_x_toe(grid, x_sky, sp1), d1, sp1, b1, 0.0, hp).astype(np.float32)
    y_sky1 = float(np.interp(x_sky, grid, y1_grid))
    lp2 = float(np.clip(y_sky1 + 0.010, 0.020, 0.095))
    y2_grid = ghs_payne_curve(y1_grid, d2_eff, sp2, 1.25, lp2, 0.93).astype(np.float32)
    y_lut = np.clip(np.maximum.accumulate(y2_grid), 0.0, 1.0).astype(np.float32)
    y_at_sp = float(np.interp(x_sky, grid, y_lut))

    safe_hwc = np.where(fin[..., None], hwc, sky_med).astype(np.float32)
    x_lum_raw = np.maximum((lum - lo) / span, 0.0)
    slope_top = max(float(y_lut[-1] - y_lut[-129]) / (128.0 / 65535.0), 0.12)
    y_lum = _eval_lut_shoulder(x_lum_raw, x_sky, y_lut, slope_top, 1.0, 1.0, 0.30, fin)
    core_probe = cv2.resize((y_lum > 0.50).astype(np.uint8), (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_NEAREST)
    nl_c, _, st_c, _ = cv2.connectedComponentsWithStats(core_probe, connectivity=8)
    largest_cc_frac = (int(st_c[1:, cv2.CC_STAT_AREA].max()) / core_probe.size) if nl_c > 1 else 0.0
    hdr_core_active = bool(((p9999 - lo) / span > 3.8 or ((p999 - sky_med) / max(sig_blk, 1e-6) > 120.0)) and largest_cc_frac >= 0.00050)
    knee_y, ceil_y, d_k = ((0.76, 0.968, 0.20) if hdr_core_active else (0.80, 0.978, 0.22)) if is_split_starless else ((0.74, 0.976, 0.30) if hdr_core_active else (0.80, 0.988, 0.34))
    over_k = fin & (y_lum > knee_y)
    if over_k.any():
        dv = y_lum[over_k] - knee_y
        y_lum[over_k] = (knee_y + (ceil_y - knee_y) * (dv / (dv + d_k))).astype(np.float32)

    rgb_pos = np.maximum((safe_hwc - lo) / span, 0.0)
    sky_floor_x = max(0.32 * x_sky, 1e-4)
    out_sky_safe = np.where(
        x_lum_raw[..., None] > sky_floor_x,
        rgb_pos * (y_lum / np.maximum(x_lum_raw, sky_floor_x))[..., None],
        y_lum[..., None] + (rgb_pos - x_lum_raw[..., None]) * np.float32(y_at_sp / sky_floor_x * 0.55),
    ).astype(np.float32)
    # Keep empty sky noise suppressed globally while preserving faint outer arms earlier on single-layer HDR galaxies
    sig_col = max(min(float(mad_sky_post), sig_blk), 1e-5)
    dlum = lum - sky_med
    sig_scale = np.maximum(y_lum - y_at_sp, 0.0) / np.maximum(dlum, max((0.75 if is_single_hdr else 1.2) * sig_col, 1e-5))
    out_sig_true = np.maximum(y_at_sp + (safe_hwc - sky_med) * sig_scale[..., None], 0.0).astype(np.float32)
    t_col_on = 0.25 if is_single_hdr else 1.75
    t_col_w = 1.25 if is_single_hdr else 2.40
    t_col = np.clip((dlum - t_col_on * sig_col) / max(t_col_w * sig_col, 1e-5), 0.0, 1.0)
    w_col = (t_col * t_col * (3.0 - 2.0 * t_col))[..., None].astype(np.float32)
    out_raw = ((1.0 - w_col) * out_sky_safe + w_col * out_sig_true).astype(np.float32)

    if abs(sat_boost - 1.0) > 1e-4:
        snr_px = np.maximum(0.0, (lum - sky_med) / max(sig_col, 1e-6))
        sat_on = 0.45 if is_single_hdr else 1.55
        sat_w = 1.45 if is_single_hdr else 2.35
        w_sat = np.clip((snr_px - sat_on) / sat_w, 0.0, 1.0) * np.clip((0.76 - y_lum) / 0.25, 0.0, 1.0)
        out_raw = np.maximum(y_lum[..., None] + (out_raw - y_lum[..., None]) * (1.0 + (sat_boost - 1.0) * w_sat[..., None]), 0.0).astype(np.float32)

    tf_rgb = np.empty_like(out_raw)
    for c in range(3):
        tf_rgb[..., c] = _eval_lut_shoulder(rgb_pos[..., c], x_sky, y_lut, slope_top, knee_y, ceil_y, d_k, fin)

    n_oog = 0
    if is_split_starless:
        ceil_sl = 0.960 if hdr_core_active else 0.972
        out_blend = rgbblend_01(out_raw, tf_rgb, fin, ceil_c=ceil_sl, m_cb=1.0)
        out_rgb, n_oog = oklab_adaptive_l0_gamut_clip(out_blend, fin, ceil_c=ceil_sl, alpha=0.32)
    else:
        out_blend = rgbblend_01(out_raw, tf_rgb, fin, ceil_c=0.988, m_cb=1.0)
        out_rgb, n_oog = oklab_adaptive_l0_gamut_clip(out_blend, fin, ceil_c=0.994, alpha=0.25)
    if not fin.all():
        out_rgb[~fin] = np.nan
    return out_rgb, {
        "d1": round(float(d1), 4),
        "b1": round(float(b1), 4),
        "gamma": round(float(toe_ratio), 3),
        "hp": round(float(hp), 4),
        "sky_med": round(float(sky_med), 4),
        "hi": round(float(hi), 4),
        "black_pt_sigma": k_black,
        "hdr_core": bool(hdr_core_active),
        "hdr_guided_frac": float(hdr_base_info.get("hdr_guided_frac", 0.0)),
        "oklab_oog_px": int(n_oog),
        "dark_dust": bool(has_dark_dust),
        "d_mid": round(float(d2_base), 3),
    }


def stretch_stars_compact(
    st_lin_hwc: np.ndarray,
    ref_sky_sig: float,
    *,
    star_strength: float = 0.82,
    star_chroma_boost: float = 0.22,
    star_chroma_keep: float = 1.0,
) -> np.ndarray:
    """Compact high-dynamic-range star curve keeping faint stars crisp and bright cores gradated."""
    st = np.asarray(st_lin_hwc, dtype=np.float32)
    fin = np.isfinite(st).all(axis=2)
    st_pos = np.maximum(np.nan_to_num(st, nan=0.0), 0.0).astype(np.float32)
    lum = (0.2126 * st_pos[..., 0] + 0.7152 * st_pos[..., 1] + 0.0722 * st_pos[..., 2]).astype(np.float32)

    thr = 0.50 * max(ref_sky_sig, 1e-6)
    l_eff = np.maximum(lum - thr, 0.0)
    # Anchor asinh knee `soft` to sky noise SNR so 100-500 ADU field stars lift to 0.75-0.92 instead of muddy 0.45
    hi_s = float(np.clip(np.nanpercentile(lum[fin], 99.97) if fin.any() else 2200.0, 2200.0, 24000.0))
    soft = float(np.clip(30.0 * max(ref_sky_sig, 0.25), 14.0, 64.0))
    y_base = (np.arcsinh(l_eff / soft) / max(math.asinh(hi_s / soft), 1e-4)) * float(star_strength)
    y_mid = y_base + 0.14 * y_base * np.square(np.clip(1.0 - y_base, 0.0, 1.0))
    y_raw = y_mid + 0.22 * np.power(np.clip(1.0 - y_mid, 0.0, 1.0), 6.0) * (l_eff / (l_eff + 2.4 * max(ref_sky_sig, 1e-4)))
    y_l = np.clip(np.where(y_raw <= 0.72, y_raw, 0.72 + 0.278 * ((y_raw - 0.72) / ((y_raw - 0.72) + 0.32))), 0.0, 0.996).astype(np.float32)

    rgb_s = np.where(lum[..., None] > thr, st_pos * (y_l / np.maximum(lum, 1e-6))[..., None], 0.0).astype(np.float32)
    if float(star_chroma_keep) < 0.999:
        rgb_s = np.maximum(y_l[..., None] + float(star_chroma_keep) * (rgb_s - y_l[..., None]), 0.0).astype(np.float32)
    pk_pre = np.max(rgb_s, axis=2)
    w_scol = float(star_chroma_boost) * np.clip((0.84 - pk_pre) / 0.35, 0.0, 1.0)[..., None].astype(np.float32)
    rgb_s = np.clip(np.maximum(rgb_s + w_scol * (rgb_s - y_l[..., None]), 0.0), 0.0, 0.996).astype(np.float32)
    pk_star = np.max(rgb_s, axis=2)
    w_white = (0.85 * np.power(np.clip((pk_star - 0.80) / 0.19, 0.0, 1.0), 1.4))[..., None].astype(np.float32)
    lum_st = (0.2126 * rgb_s[..., 0] + 0.7152 * rgb_s[..., 1] + 0.0722 * rgb_s[..., 2])[..., None]
    core_white = np.clip(0.30 * lum_st + 0.70 * pk_star[..., None], 0.0, 0.997).astype(np.float32)
    rgb_s = ((1.0 - w_white) * rgb_s + w_white * core_white).astype(np.float32)
    l_sm = cv2.GaussianBlur(lum, (0, 0), 1.6)
    skirt_w = np.clip((l_sm - 9.0 * ref_sky_sig) / max(18.0 * ref_sky_sig, 1e-4), 0.0, 1.0) * np.clip((0.82 - y_l) / 0.32, 0.0, 1.0)
    magenta_ex = np.maximum(np.minimum(rgb_s[..., 0] - rgb_s[..., 1], rgb_s[..., 2] - rgb_s[..., 1]), 0.0)
    if np.any(magenta_ex > 0):
        damp = 0.85 * skirt_w * magenta_ex
        rgb_s[..., 0] = np.maximum(rgb_s[..., 0] - damp, 0.0)
        rgb_s[..., 2] = np.maximum(rgb_s[..., 2] - damp, 0.0)
    rgb_s, _ = oklab_adaptive_l0_gamut_clip(rgb_s, fin, ceil_c=0.985, alpha=0.05)
    return (np.where(fin[..., None], rgb_s, np.nan) if not fin.all() else rgb_s).astype(np.float32)
