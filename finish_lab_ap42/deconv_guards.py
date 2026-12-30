"""Linear Poisson-shot Alcyone high-pass denoising, moat clamps, and bright-star halo bridging."""
from __future__ import annotations

import math

import cv2
import numpy as np

from chroma_denoise import normalized_gaussian_blur


def alcyone_poisson_highpass_denoise(
    rgb_hwc: np.ndarray,
    alcy_denoiser,
    pedestal: float,
    sig_hi: float,
    *,
    strength: float = 0.65,
    hp_sigma: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Alcyone high-pass denoise (<hp_sigma); locks >=hp_sigma base, shields pinpoint stars, tracks Poisson alpha."""
    fin = np.isfinite(rgb_hwc).all(axis=2)
    if not fin.any():
        return rgb_hwc, 0.0

    den = alcy_denoiser.denoise_tiled(
        rgb_hwc, tile=1024, overlap=48, halo=48, batch_size=2, strength=strength, adaptive_snr=True
    )
    work = np.where(fin[..., None], rgb_hwc, float(pedestal)).astype(np.float32)
    den_f = np.where(fin[..., None], den, float(pedestal)).astype(np.float32)

    lum = (0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]).astype(np.float32)
    lum_b = cv2.GaussianBlur(lum, (0, 0), sigmaX=2.2, borderType=cv2.BORDER_REPLICATE)
    s2 = cv2.resize(lum, (max(8, lum.shape[1] // 2), max(8, lum.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    lum_med9 = cv2.resize(
        cv2.medianBlur(s2.astype(np.float32), 5),
        (lum.shape[1], lum.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    lum_slow = cv2.GaussianBlur(lum_med9, (0, 0), sigmaX=4.5, borderType=cv2.BORDER_REPLICATE)
    hp_fast = lum - lum_b
    abv = np.maximum(lum_slow - np.float32(pedestal), 0.0)
    # Include both positive nebulosity and negative dark-dust absorption so Alcyone never fills in dust lanes
    sig_dev = np.abs(lum_slow - np.float32(pedestal))

    sky_hf_m = fin & (sig_dev <= np.float32(3.0 * sig_hi))
    sky_hf_sig = max(
        1.4826 * float(np.median(np.abs(hp_fast[sky_hf_m]))) if sky_hf_m.any() else sig_hi,
        sig_hi,
        1e-4,
    )
    neb_pool = fin & (abv > np.float32(8.0 * sig_hi)) & (np.abs(hp_fast) < np.float32(6.0) * np.sqrt(np.float32(sig_hi * sig_hi) + abv))
    alpha_g = 0.0
    if int(neb_pool.sum()) >= 512:
        ex_var = np.maximum((np.float32(1.4826) * np.abs(hp_fast[neb_pool])) ** 2 - np.float32(sky_hf_sig * sky_hf_sig), 0.0)
        alpha_g = float(np.clip(np.median(ex_var / np.maximum(abv[neb_pool], 1e-3)), 0.0, 2.5))

    # Protect pinpoint star peaks against LOCAL Poisson shot sigma (never disable denoising inside bright nebula wings!)
    sig_loc = np.sqrt(np.float32(sky_hf_sig * sky_hf_sig) + np.float32(max(alpha_g, 0.15)) * abv)
    sharp_z = np.maximum(0.0, (lum - lum_b) / np.maximum(sig_loc, np.float32(max(sig_hi, 1e-4))))
    w_prot = np.clip(1.0 - (sharp_z - 14.0) / 14.0, 0.0, 1.0)[..., None].astype(np.float32)

    # Chroma-lock >=hp_sigma base ONLY inside coherent objects/dust/spiral arms (sig_dev > 1.8*sig_hi);
    # keep empty sky (`w_neb_hp == 0`) 100% denoised (`den_f`) so zero >=8px color blotches leak back.
    w_neb_hp = np.clip((sig_dev - np.float32(1.8 * sig_hi)) / np.float32(max(2.6 * sig_hi, 1e-4)), 0.0, 1.0)
    out = np.empty_like(work)
    sky_eq_m = fin & (sig_dev <= np.float32(2.2 * sig_hi))
    for c in range(3):
        w_lo = cv2.GaussianBlur(work[..., c], (0, 0), sigmaX=hp_sigma, borderType=cv2.BORDER_REPLICATE)
        d_lo = cv2.GaussianBlur(den_f[..., c], (0, 0), sigmaX=hp_sigma, borderType=cv2.BORDER_REPLICATE)
        sky_full = den_f[..., c].copy()
        if int(sky_eq_m.sum()) >= 256:
            d_off = float(np.median(sky_full[sky_eq_m]) - np.median(work[..., c][sky_eq_m]))
            sky_full = sky_full - np.float32(d_off)
        neb_hp = w_lo + (den_f[..., c] - d_lo)
        blended = (1.0 - w_neb_hp) * sky_full + w_neb_hp * neb_hp
        out[..., c] = work[..., c] + w_prot[..., 0] * (blended - work[..., c])
    return np.where(fin[..., None], out, np.nan).astype(np.float32), round(alpha_g, 4)


def polish_starless_luma_rl_grain(
    sl_deconv: np.ndarray,
    fin: np.ndarray,
    pedestal: float,
    sig_hi: float,
    poisson_alpha: float,
) -> np.ndarray:
    """Luminance-only edge-aware micro-grain suppression on post-AP41 starless (zero chroma/FWHM drift)."""
    from hdr_oklab import guided_filter_2d

    if not fin.any():
        return sl_deconv
    work = np.where(fin[..., None], sl_deconv, float(pedestal)).astype(np.float32)
    lum = (0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]).astype(np.float32)
    s2 = cv2.resize(lum, (max(8, lum.shape[1] // 2), max(8, lum.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    lum_slow = cv2.resize(
        cv2.medianBlur(s2.astype(np.float32), 5),
        (lum.shape[1], lum.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    abv = np.maximum(lum_slow - np.float32(pedestal), 0.0)
    # Polish empty sky lightly (0.42) to calm post-RL sky grain + strongly (0.92) across >=2.2 sigma nebula wings
    w_neb = np.clip((abv - np.float32(2.2 * sig_hi)) / np.float32(max(7.0 * sig_hi, 1e-4)), 0.0, 1.0)
    sky_gf = guided_filter_2d(cv2.medianBlur(lum, 3), lum, radius=2, eps=(1.55 * max(sig_hi, 1e-4)) ** 2)
    if float(np.max(w_neb)) < 1e-3:
        l_new = np.maximum(lum + np.float32(0.42) * (sky_gf - lum), 0.0)
    else:
        eff_alpha = max(float(poisson_alpha), 0.50)
        abv_hi = abv[w_neb > 0.2]
        sig_lo = float(np.percentile(np.sqrt(sig_hi * sig_hi + eff_alpha * abv_hi), 25.0))
        sig_hi_n = float(np.percentile(np.sqrt(sig_hi * sig_hi + eff_alpha * abv_hi), 75.0))
        # Rolling despeckled guide + per-pixel Poisson shot-pebble clamp so bright cores (M42) calm without blurring Iris filaments
        sig_loc = np.sqrt(np.float32(sig_hi * sig_hi) + np.float32(max(eff_alpha, 0.70)) * abv)
        lum_m3 = cv2.medianBlur(lum, 3)
        lum_despeck = lum - np.float32(0.55) * w_neb * np.clip(lum - lum_m3, -np.float32(2.2) * sig_loc, np.float32(2.2) * sig_loc)
        guide_i = (0.30 * lum_despeck + 0.70 * cv2.medianBlur(lum_despeck.astype(np.float32), 3)).astype(np.float32)
        l_gf_wing = guided_filter_2d(guide_i, lum_despeck, radius=2, eps=(2.05 * max(sig_lo, sig_hi)) ** 2)
        l_gf_body = guided_filter_2d(guide_i, lum_despeck, radius=3, eps=(2.55 * max(sig_hi_n, sig_hi)) ** 2)
        # Calm 2-5 px RL coral/emission stipple in bright bodies while preserving strong ionization fronts
        l_bilat = cv2.bilateralFilter(l_gf_body.astype(np.float32), d=11, sigmaColor=float(max(8.5 * sig_hi_n, 9.0 * sig_hi)), sigmaSpace=5.5)
        t_bilat = np.clip((abv - np.float32(16.0 * sig_hi)) / np.float32(max(32.0 * sig_hi, 1e-4)), 0.0, 1.0)
        l_body_clean = (1.0 - np.float32(0.92) * t_bilat) * l_gf_body + np.float32(0.92) * t_bilat * l_bilat
        t_body = np.clip((abv - np.float32(8.0 * sig_hi)) / np.float32(max(24.0 * sig_hi, 1e-4)), 0.0, 1.0)
        l_gf = (1.0 - t_body) * l_gf_wing + t_body * l_body_clean
        w_eff = np.float32(0.42) * (1.0 - w_neb) + np.float32(0.88) * w_neb
        target_l = (1.0 - w_neb) * sky_gf + w_neb * l_gf
        l_new = np.maximum(lum + w_eff * (target_l - lum), 0.0)
    scale = (l_new / np.maximum(lum, 1e-4)).astype(np.float32)
    out = work * scale[..., None]
    # Calm fine chroma shot noise in bright nebula bodies smoothly via Gaussian residual (zero bilateral posterization)
    w_chr_pol = np.clip((abv - np.float32(14.0 * sig_hi)) / np.float32(max(24.0 * sig_hi, 1e-4)), 0.0, 1.0)
    if float(np.max(w_chr_pol)) > 0.05:
        chr_w = (0.55 * w_chr_pol)[..., None].astype(np.float32)
        for c_idx in (0, 1, 2):
            res_c = out[..., c_idx] - l_new
            res_sm = cv2.GaussianBlur(res_c.astype(np.float32), (0, 0), sigmaX=1.35, sigmaY=1.35, borderType=cv2.BORDER_REPLICATE)
            out[..., c_idx] = (1.0 - chr_w[..., 0]) * out[..., c_idx] + chr_w[..., 0] * np.maximum(l_new + res_sm, 0.0)
    return np.where(fin[..., None], out, np.nan).astype(np.float32)


def bridge_saturated_star_halo_shelves(
    sl_deconv: np.ndarray,
    work_fin: np.ndarray,
    fin: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Smooth subtle NAFNet halo-cutoff shelves around bright saturated stars (r in [9..42 px]) only."""
    arr = np.asarray(sl_deconv, dtype=np.float32)
    pk_in = np.max(np.nan_to_num(work_fin, nan=0.0), axis=2)
    sat_thr = 0.35 * 65535.0
    sat_bin = (fin & (pk_in >= sat_thr)).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(sat_bin, connectivity=8)
    big_sat = np.zeros_like(sat_bin)
    n_bright = 0
    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if 9 <= area <= 4500:
            big_sat[lbl == idx] = 1
            n_bright += 1
    if n_bright == 0:
        return arr, 0

    dist = cv2.distanceTransform((1 - big_sat).astype(np.uint8), cv2.DIST_L2, maskSize=5)
    ring = np.clip(1.0 - np.maximum(dist - 2.0, 0.0) / 44.0, 0.0, 1.0) * (dist >= 2.0).astype(np.float32)
    w_bridge = np.clip(0.68 * ring, 0.0, 0.68)
    w_bridge[~fin] = 0.0
    if float(np.max(w_bridge)) < 1e-3:
        return arr, 0
    sl_sm = normalized_gaussian_blur(arr, fin, 8.5)
    sl_sm = np.where(np.isfinite(sl_sm), sl_sm, arr)
    out = (1.0 - w_bridge[..., None]) * arr + w_bridge[..., None] * sl_sm
    return np.where(fin[..., None], out, np.nan).astype(np.float32), n_bright


def suppress_deconv_moats(
    deconv_hwc: np.ndarray,
    orig_hwc: np.ndarray,
    star_cores_mask: np.ndarray,
    pedestal: float,
    sig_hi: float,
    *,
    is_split_starless: bool = False,
) -> np.ndarray:
    """Block dark deconvolution craters below sky floor & inside bright-star removal skirts."""
    fin = np.isfinite(deconv_hwc).all(axis=2) & np.isfinite(orig_hwc).all(axis=2)
    if not fin.any():
        return deconv_hwc
    k_sz = 15 if is_split_starless else 11
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    skirt = (cv2.dilate(star_cores_mask.astype(np.uint8), kern) > 0) & (~star_cores_mask)
    lum_orig = (0.2126 * orig_hwc[..., 0] + 0.7152 * orig_hwc[..., 1] + 0.0722 * orig_hwc[..., 2]).astype(np.float32)
    on_signal = lum_orig > (float(pedestal) + 1.8 * max(sig_hi, 1e-4))
    guard = fin & (skirt | on_signal)
    if not guard.any():
        return deconv_hwc

    sky_cap = np.float32(float(pedestal) + 0.75 * max(sig_hi, 1e-4))
    floor_slack = np.float32(0.30 * max(sig_hi, 1e-4))
    sky_ref = np.minimum(orig_hwc, sky_cap) - floor_slack
    if is_split_starless:
        # Also block RL craters inside bright nebula directly under removed bright stars (e.g. HD 200775)
        sl_sm = cv2.GaussianBlur(np.nan_to_num(orig_hwc, nan=pedestal), (0, 0), 2.5)
        star_skirt_ref = np.minimum(orig_hwc, sl_sm) - np.float32(0.32 * max(sig_hi, 1e-4))
        ref = np.where((skirt & on_signal)[..., None], star_skirt_ref, sky_ref)
    else:
        ref = sky_ref
    min_allowed = np.where(guard[..., None], ref, deconv_hwc)
    return np.where(fin[..., None], np.maximum(deconv_hwc, min_allowed), np.nan).astype(np.float32)
