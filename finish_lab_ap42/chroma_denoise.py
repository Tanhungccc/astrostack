"""CIE Lab sky-only chroma denoising using finite-normalized Gaussian convolution."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sky_mask import robust_med_mad


def _srgb_to_lab(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bgr = np.clip(rgb01[..., ::-1], 0.0, 1.0).astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    return lab[..., 0], lab[..., 1], lab[..., 2]


def _lab_to_srgb(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lab = np.stack([L, a, b], axis=-1).astype(np.float32)
    bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    return np.clip(bgr[..., ::-1], 0.0, 1.0).astype(np.float32)


def normalized_gaussian_blur(
    arr: np.ndarray,
    fin: np.ndarray,
    sigma: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Gaussian blur 2D/3D restricted to finite pixels `fin` via normalized convolution."""
    mask_f = np.asarray(fin, dtype=np.float32)
    weight = cv2.GaussianBlur(
        mask_f,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    denom = np.maximum(weight, eps)
    if arr.ndim == 2:
        filled = np.where(fin, arr, 0.0).astype(np.float32)
        num = cv2.GaussianBlur(
            filled,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        out = np.where(weight > eps, num / denom, np.nan)
        return out.astype(arr.dtype, copy=False)

    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        filled = np.where(fin, arr[..., c], 0.0).astype(np.float32)
        num = cv2.GaussianBlur(
            filled,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        out[..., c] = np.where(weight > eps, num / denom, np.nan)
    return out.astype(arr.dtype, copy=False)


def lab_multiscale_chroma_denoise_01(
    rgb01: np.ndarray,
    *,
    snr_low: float = 1.45,
    snr_high: float = 2.75,
    sky_desat_floor: float = 0.035,
    obj_mask: np.ndarray | None = None,
    star_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Protect extended nebulae and stars while erasing empty-sky chroma clouds in CIE Lab."""
    arr = np.asarray(rgb01, dtype=np.float32)
    fin = np.isfinite(arr).all(axis=2)
    if not fin.any():
        return arr.copy()
    safe = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)
    L, a, b = _srgb_to_lab(safe)
    L = np.where(fin, L, np.nan).astype(np.float32)
    a = np.where(fin, a, 0.0).astype(np.float32)
    b = np.where(fin, b, 0.0).astype(np.float32)

    h, w = L.shape
    m_dim = min(h, w)
    y0, y1, x0, x1 = h // 10, (9 * h) // 10, w // 10, (9 * w) // 10
    L_int = L[y0:y1, x0:x1]
    fin_int = fin[y0:y1, x0:x1]
    L_int_fin = L_int[fin_int] if fin_int.any() else L[fin]
    med_L, mad_L = robust_med_mad(L_int_fin)
    sky_L = L_int_fin[L_int_fin <= med_L + 1.5 * mad_L]
    l_sky_m, l_sky_mad = robust_med_mad(sky_L if sky_L.size >= 64 else L_int_fin)

    dx = np.abs(L_int[:, 1:] - L_int[:, :-1])
    dx_f = fin_int[:, 1:] & fin_int[:, :-1]
    dx_valid = dx[dx_f] if dx_f.any() else dx[np.isfinite(dx)]
    sig_l_hi = max(1.4826 * (float(np.median(dx_valid)) if dx_valid.size else 0.25) / math.sqrt(2.0), 0.25)

    sig_neb_L = float(np.clip(0.005 * m_dim, 4.5, 14.0))
    sig_bg_L = float(np.clip(0.004 * m_dim, 4.0, 10.0))
    L_smooth10 = normalized_gaussian_blur(L, fin, sig_neb_L)
    L_smooth3 = normalized_gaussian_blur(L, fin, 3.0)
    L_smooth16 = normalized_gaussian_blur(L, fin, 1.6)
    L_bg8 = normalized_gaussian_blur(L, fin, sig_bg_L)
    L_smooth10 = np.where(np.isfinite(L_smooth10), L_smooth10, l_sky_m)
    L_smooth3 = np.where(np.isfinite(L_smooth3), L_smooth3, l_sky_m)
    L_smooth16 = np.where(np.isfinite(L_smooth16), L_smooth16, l_sky_m)
    L_bg8 = np.where(np.isfinite(L_bg8), L_bg8, l_sky_m)

    # Measure true 10px sky-mottle noise from explicit ~obj_mask or lower 55% quiet floor (fixes 25% empty-sky leak)
    obj_bool = (np.asarray(obj_mask, dtype=bool) & fin) if obj_mask is not None else None
    sky_ref_m = (fin & (~obj_bool)) if (obj_bool is not None and int((fin & (~obj_bool)).sum()) >= 1024) else None
    if sky_ref_m is not None:
        l_sky_m, _ = robust_med_mad(L[sky_ref_m])
        l10_sky_m, l10_sig_m = robust_med_mad(L_smooth10[sky_ref_m])
    else:
        p55_thr = float(np.percentile(L_smooth10[fin], 55.0))
        low_pool = L_smooth10[fin & (L_smooth10 <= p55_thr)]
        l10_sky_m, l10_sig_m = robust_med_mad(low_pool if low_pool.size >= 64 else L_smooth10[fin])
        l_sky_m = l10_sky_m
    sig_l_neb = max(1.08 * l10_sig_m, 1.35 * sig_l_hi, 0.55)

    neb_ref = np.maximum(L_smooth10, np.where(L_smooth3 > l10_sky_m + np.float32(3.4 * sig_l_neb), L_smooth3, L_smooth10))
    snr_neb = np.maximum(0.0, (neb_ref - l10_sky_m) / sig_l_neb)
    snr_star = np.maximum(0.0, (L_smooth16 - L_bg8) / max(sig_l_hi, 0.28))
    if obj_bool is not None:
        w_neb_sky = np.clip((snr_neb - max(snr_low, 2.65)) / 1.55, 0.0, 1.0)
        w_neb_obj = np.clip((snr_neb - 0.85) / 1.35, 0.0, 1.0)
        w_neb = np.where(obj_bool, w_neb_obj, w_neb_sky)
        obj_guard = cv2.GaussianBlur(obj_bool.astype(np.float32), (0, 0), 10.0)
    else:
        w_neb = np.clip((snr_neb - max(snr_low, 2.45)) / max(snr_high - snr_low, 1.45), 0.0, 1.0)
        obj_guard = cv2.GaussianBlur(w_neb.astype(np.float32), (0, 0), 8.0)
    # Gate star chroma above 2.95*sig so 1.4-sigma empty-sky grain confetti stays strictly neutralized
    w_star = np.clip((snr_star - 2.45) / 1.75, 0.0, 1.0) * np.clip((L_smooth16 - (l_sky_m + 1.5 * sig_l_hi)) / max(1.4 * sig_l_hi, 0.30), 0.0, 1.0)
    if star_mask is not None and np.any(star_mask):
        st_f = cv2.GaussianBlur((np.asarray(star_mask, dtype=np.float32) > 0).astype(np.float32), (0, 0), 2.2)
        w_star = np.maximum(w_star, np.clip(st_f * 1.4, 0.0, 1.0))
    t_sig = np.maximum(w_neb, w_star)
    w_sig = np.where(fin, t_sig * t_sig * (3.0 - 2.0 * t_sig), 1.0).astype(np.float32)

    # Zero out amber bulge/nebula contribution to sky-wide averages so outer blue arms never turn warm sepia
    w_sky = np.where(fin, np.square(np.maximum(1.0 - w_sig, 0.0)), 0.0).astype(np.float32)

    def _masked_blur(ch: np.ndarray, sig_px: float) -> np.ndarray:
        num = cv2.GaussianBlur(ch * w_sky, (0, 0), sig_px, borderType=cv2.BORDER_REFLECT101)
        den = cv2.GaussianBlur(w_sky, (0, 0), sig_px, borderType=cv2.BORDER_REFLECT101)
        return num / np.maximum(den, 1e-5)

    sig_fine = float(np.clip(0.0028 * m_dim, 2.8, 5.5))
    sig_mid = float(np.clip(0.011 * m_dim, 10.0, 30.0))
    sig_wide = float(np.clip(0.035 * m_dim, 32.0, 96.0))
    a_fine = _masked_blur(a, sig_fine)
    b_fine = _masked_blur(b, sig_fine)
    a_mid = _masked_blur(a, sig_mid)
    b_mid = _masked_blur(b, sig_mid)
    a_wide = _masked_blur(a, sig_wide)
    b_wide = _masked_blur(b, sig_wide)

    sky_core = (sky_ref_m & (w_sig < 0.08)) if sky_ref_m is not None else (fin & (w_sig < 0.08))
    if not np.any(sky_core):
        sky_core = fin & (w_sig < 0.08)
    a_off = float(np.median(a_wide[sky_core])) if int(sky_core.sum()) >= 64 else 0.0
    b_off = float(np.median(b_wide[sky_core])) if int(sky_core.sum()) >= 64 else 0.0

    # Erase raw pixel RGB chroma confetti & mottle blotches on empty sky completely
    a_sky_clean = (a_wide - a_off) * np.float32(sky_desat_floor) + (a_mid - a_wide) * np.float32(0.012) + (a_fine - a_mid) * np.float32(0.025)
    b_sky_clean = (b_wide - b_off) * np.float32(sky_desat_floor) + (b_mid - b_wide) * np.float32(0.012) + (b_fine - b_mid) * np.float32(0.025)

    a_out = w_sig * a + (1.0 - w_sig) * a_sky_clean
    b_out = w_sig * b + (1.0 - w_sig) * b_sky_clean

    # Smooth object guard (zero patchy neb_buf holes) + sky-clamped L_ref prevent +0.005 sky lift & +2.5x curdled mottle
    w_sky_luma = np.where(fin, np.clip(1.0 - np.maximum(w_neb, obj_guard) / 0.28, 0.0, 1.0) ** 2, 0.0).astype(np.float32)
    star_keep = np.maximum(np.clip((snr_star - 0.95) / 1.15, 0.0, 1.0), w_star)
    w_sky_ns = (w_sky_luma * (1.0 - star_keep)).astype(np.float32)
    w_pure_safe = np.maximum(w_sky_ns, 1e-4) if fin.all() else np.where(fin, np.maximum(w_sky_ns, 1e-4), 0.0).astype(np.float32)

    def _sky_only_blur(ch: np.ndarray, sig_px: float) -> np.ndarray:
        num = cv2.GaussianBlur(ch * w_pure_safe, (0, 0), sig_px, borderType=cv2.BORDER_REFLECT101)
        den = cv2.GaussianBlur(w_pure_safe, (0, 0), sig_px, borderType=cv2.BORDER_REFLECT101)
        return num / np.maximum(den, 1e-5)

    L_fin = np.where(fin, L, l_sky_m).astype(np.float32)
    L_sky_clamp = np.clip(L_fin, l_sky_m - 3.2 * max(sig_l_hi, 0.35), l_sky_m + 3.2 * max(sig_l_hi, 0.35)).astype(np.float32)
    l_sky_calm1 = _sky_only_blur(L_sky_clamp, 1.5)
    l_sky_calm3 = _sky_only_blur(L_sky_clamp, 4.2)
    l_base_step = L_fin + np.float32(0.45) * w_sky_ns * (l_sky_calm1 - L_fin) + np.float32(0.48) * w_sky_ns * (l_sky_calm3 - l_sky_calm1)
    l_sk_mid = _sky_only_blur(L_sky_clamp, float(np.clip(0.011 * m_dim, 12.0, 26.0)))
    l_sk_wide = _sky_only_blur(L_sky_clamp, float(np.clip(0.055 * m_dim, 48.0, 130.0)))
    L_out = np.where(fin, np.clip(l_base_step - np.float32(0.90) * w_sky_ns * (l_sk_mid - l_sk_wide), 0.0, 100.0), 0.0).astype(np.float32)

    out = _lab_to_srgb(L_out, a_out, b_out)
    if not fin.all():
        out[~fin] = np.nan
    return out


def suppress_saturated_star_halo_mottling_01(
    rgb01: np.ndarray,
    *,
    core_thresh: float = 0.82,
    halo_radius_px: int = 44,
    strength: float = 0.88,
) -> np.ndarray:
    """Smooth high-frequency green/magenta chroma grain inside bright star halo rings in [0, 1] CIE Lab."""
    arr = np.asarray(rgb01, dtype=np.float32)
    fin = np.isfinite(arr).all(axis=2)
    if not fin.any() or strength <= 0.0:
        return arr.copy()

    safe = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)
    max_ch = np.where(fin, np.max(safe, axis=2), 0.0).astype(np.float32)
    sat_raw = (max_ch >= core_thresh).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sat_cores = cv2.morphologyEx(sat_raw, cv2.MORPH_OPEN, k_open)
    if not np.any(sat_cores):
        return arr.copy()

    # Keep only compact bright star cores (< 2400 px area so bright nebulae like M 42 core are excluded)
    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(sat_cores, connectivity=8)
    star_cores = np.zeros_like(sat_cores)
    for idx in range(1, n_lbl):
        if 36 <= int(stats[idx, cv2.CC_STAT_AREA]) <= 2400:
            star_cores[lbl_map == idx] = 1
    if not np.any(star_cores):
        return arr.copy()

    dist = cv2.distanceTransform((1 - star_cores).astype(np.uint8), cv2.DIST_L2, maskSize=5)
    radial_w = np.clip(1.0 - dist / float(max(halo_radius_px, 1)), 0.0, 1.0)
    radial_w[star_cores > 0] = 0.0

    lum = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
    bg_med, bg_mad = robust_med_mad(lum[fin])
    halo_sig_w = np.clip((lum - (bg_med + 4.5 * bg_mad)) / max(bg_med * 1.2, 6.0 * bg_mad, 0.025), 0.0, 1.0)
    w_halo = np.clip(radial_w * halo_sig_w * float(strength), 0.0, 1.0)
    w_halo[~fin] = 0.0
    if float(np.max(w_halo)) < 1e-3:
        return arr.copy()

    L, a, b = _srgb_to_lab(safe)
    a_sm = normalized_gaussian_blur(np.where(fin, a, np.nan), fin, 4.5)
    b_sm = normalized_gaussian_blur(np.where(fin, b, np.nan), fin, 4.5)
    a_sm = np.where(np.isfinite(a_sm), a_sm, a)
    b_sm = np.where(np.isfinite(b_sm), b_sm, b)

    a_out = (1.0 - w_halo) * a + w_halo * a_sm
    b_out = (1.0 - w_halo) * b + w_halo * b_sm
    out = _lab_to_srgb(L, a_out, b_out)
    if not fin.all():
        out[~fin] = np.nan
    return out
