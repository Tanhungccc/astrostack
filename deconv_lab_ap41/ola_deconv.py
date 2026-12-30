"""AP-41 Stage 1 Lab — Fast Spatially-Varying OLA Wavelet-RL Deconvolution Engine.

Implements:
- Smooth 2D sky background estimation (sky_bg_2d) + noise sigma (sig_sky)
- Target-PSF regularized RL (mode="target_psf") vs Classic anisotropic RL (mode="classic_rl")
- Shared-Luma PSF vs Per-Channel (R,G,B) Target-PSF equalizing chromatic blur (G4)
- Float32 scipy.fft pocketfft + cached edgetaper + extended crop + Hann OLA
- Masked Weighted RL (W_valid) for saturated cores + Soft SNR gate (w_sig) -> G1=0 moat
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from scipy.fft import irfft2 as sp_irfft2, next_fast_len, rfft2 as sp_rfft2

from astrostack.deconvolution.rl_deconv import tv_weighting
from deconv_lab_ap41.psf_field import SpatialPSFField, synthesize_anisotropic_moffat


@dataclass(frozen=True)
class OLAConfig:
    mode: str = "target_psf"       # "target_psf" | "classic_rl"
    target_c: float = 0.80         # FWHM_tgt = max(fwhm_floor, target_c * fwhm_center)
    fwhm_floor: float = 2.02       # hard Nyquist safety floor (px) -> guarantees min_cell >= 1.80
    tile: int = 384
    overlap: int = 48
    pad: int = 24
    iterations: int = 12
    iters_per_ch: Optional[tuple[int, int, int]] = None
    reg_lambda: float = 1.0 / 800.0
    stop_criterion: float = 0.0018
    snr_gate_lo: float = 2.0
    snr_gate_hi: float = 4.8
    snr_dilate_ksize: int = 11
    snr_blur_sigma: float = 2.3
    sat_frac_ref: float = 0.85
    bright_damp: bool = True       # BrightDamp step attenuation + 6x TV on >100*sig_lum stars
    wavelet_grain_snr_hi: float = 22.0  # suppress 1-px sharpening grain below this SNR
    wavelet_grain_ksize: int = 3
    wavelet_grain_sigma: float = 0.85


def estimate_sky_and_noise(hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth 2D sky pedestal (H, W, 3) and robust per-channel noise sig_sky (3,)."""
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    sky_grid_h, sky_grid_w = 12, 16

    g_med = np.array(
        [float(np.nanmedian(hwc[::4, ::4, c])) if fin.any() else 0.0 for c in range(3)],
        dtype=np.float32,
    )
    safe = np.where(fin[..., None], hwc, g_med[None, None, :]).astype(np.float32)

    coarse = np.zeros((sky_grid_h, sky_grid_w, 3), dtype=np.float32)
    for r in range(sky_grid_h):
        y0 = (r * h) // sky_grid_h
        y1 = ((r + 1) * h) // sky_grid_h
        for c in range(sky_grid_w):
            x0 = (c * w) // sky_grid_w
            x1 = ((c + 1) * w) // sky_grid_w
            blk_f = fin[y0:y1:2, x0:x1:2]
            if np.count_nonzero(blk_f) >= 16:
                for ch in range(3):
                    vals = safe[y0:y1:2, x0:x1:2, ch][blk_f]
                    coarse[r, c, ch] = float(np.percentile(vals, 20.0))
            else:
                coarse[r, c, :] = g_med

    for ch in range(3):
        coarse[..., ch] = cv2.GaussianBlur(coarse[..., ch], (3, 3), sigmaX=0.9, borderType=cv2.BORDER_REPLICATE)

    sky_2d = np.empty_like(safe)
    for ch in range(3):
        sky_2d[..., ch] = cv2.resize(coarse[..., ch], (w, h), interpolation=cv2.INTER_CUBIC)

    y_i0, y_i1 = h // 10, (9 * h) // 10
    x_i0, x_i1 = w // 10, (9 * w) // 10
    sub_int = safe[y_i0:y_i1:2, x_i0:x_i1:2, :]
    sig_sky = np.zeros(3, dtype=np.float32)
    for ch in range(3):
        dx = sub_int[:, 1:, ch] - sub_int[:, :-1, ch]
        dy = sub_int[1:, :, ch] - sub_int[:-1, :, ch]
        d_all = np.concatenate([dx.ravel(), dy.ravel()])
        sig_sky[ch] = max(1.4826 * float(np.median(np.abs(d_all))) / 1.4142135, 1e-6)

    return sky_2d, sig_sky


def factor_relative_kernel(
    psf_meas: np.ndarray,
    psf_tgt: np.ndarray,
    *,
    iters: int = 18,
) -> np.ndarray:
    """Solve non-negative relative PSF K_rel >= 0 (sum=1) such that psf_tgt * K_rel ~= psf_meas."""
    p_m = np.maximum(np.asarray(psf_meas, dtype=np.float64), 0.0)
    p_m /= max(float(p_m.sum()), 1e-12)
    p_t = np.maximum(np.asarray(psf_tgt, dtype=np.float64), 0.0)
    p_t /= max(float(p_t.sum()), 1e-12)

    ksize = p_m.shape[0]
    fft_sz = next_fast_len(ksize * 2)
    pad = fft_sz // 2 - ksize // 2

    em = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    em[:ksize, :ksize] = p_t
    em = np.roll(em, (-(ksize // 2), -(ksize // 2)), axis=(0, 1))
    otf_t = sp_rfft2(em)
    otf_t_conj = np.conj(otf_t)

    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    k_rel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * 0.7 ** 2))
    k_rel /= k_rel.sum()

    y_emb = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    y_emb[pad : pad + ksize, pad : pad + ksize] = p_m
    est = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    est[pad : pad + ksize, pad : pad + ksize] = k_rel

    eps = 1e-9
    for _ in range(iters):
        conv = sp_irfft2(sp_rfft2(est) * otf_t, s=(fft_sz, fft_sz))
        ratio = np.where(conv > eps, y_emb / (conv + eps), 0.0)
        corr = sp_irfft2(sp_rfft2(ratio) * otf_t_conj, s=(fft_sz, fft_sz))
        est = np.maximum(est * corr, 0.0)
        sub = est[pad : pad + ksize, pad : pad + ksize].copy()
        s = float(sub.sum())
        est.fill(0.0)
        if s > eps:
            est[pad : pad + ksize, pad : pad + ksize] = sub / s
        else:
            est[pad + half, pad + half] = 1.0
            break

    out = est[pad : pad + ksize, pad : pad + ksize].astype(np.float32)
    s_out = float(out.sum())
    if s_out <= 0.0:
        out = np.zeros((ksize, ksize), dtype=np.float32)
        out[half, half] = 1.0
        return out
    return (out / s_out).astype(np.float32)


def build_tile_kernel(
    psf_field: SpatialPSFField,
    cx_px: float,
    cy_px: float,
    cfg: OLAConfig,
    *,
    fwhm_target_override: Optional[float] = None,
) -> tuple[np.ndarray, float, float]:
    """Return (kernel_2d, local_meas_fwhm, target_fwhm) for a tile centered at (cx_px, cy_px)."""
    fwhm_loc, ab_loc, theta_loc, beta_med = psf_field.eval_at_px(cx_px, cy_px)
    ks = int(np.clip(int(math.ceil(4.2 * max(fwhm_loc, 3.0))) | 1, 15, 39))
    psf_meas = synthesize_anisotropic_moffat(fwhm_loc, ab_loc, theta_loc, beta_med, size=ks)

    if cfg.mode == "classic_rl":
        return psf_meas, fwhm_loc, fwhm_loc

    base_tgt = (
        float(fwhm_target_override)
        if fwhm_target_override is not None
        else max(float(cfg.fwhm_floor), float(cfg.target_c) * float(psf_field.fwhm_center))
    )
    fwhm_tgt_eff = min(base_tgt, max(1.75, 0.96 * fwhm_loc))
    if fwhm_loc <= fwhm_tgt_eff + 0.04 and ab_loc <= 1.04:
        ident = np.zeros((ks, ks), dtype=np.float32)
        ident[ks // 2, ks // 2] = 1.0
        return ident, fwhm_loc, fwhm_tgt_eff

    psf_tgt = synthesize_anisotropic_moffat(fwhm_tgt_eff, 1.0, 0.0, beta_med, size=ks)
    k_rel = factor_relative_kernel(psf_meas, psf_tgt, iters=50)
    return k_rel, fwhm_loc, fwhm_tgt_eff


@lru_cache(maxsize=16)
def _taper_weights_2d(height: int, width: int, kh: int, kw: int) -> np.ndarray:
    rows = np.arange(height, dtype=np.float64)
    cols = np.arange(width, dtype=np.float64)
    wy = np.ones(height, dtype=np.float64)
    wx = np.ones(width, dtype=np.float64)
    top = rows < kh
    bottom = rows > height - kh
    left = cols < kw
    right = cols > width - kw
    wy[top] = np.sin(rows[top] * np.pi / (2 * kh - 1)) ** 2
    wy[bottom] = np.sin((height - 1 - rows[bottom]) * np.pi / (2 * kh - 1)) ** 2
    wx[left] = np.sin(cols[left] * np.pi / (2 * kw - 1)) ** 2
    wx[right] = np.sin((width - 1 - cols[right]) * np.pi / (2 * kw - 1)) ** 2
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def _otf_fast(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    kh, kw = kernel.shape
    em = np.zeros(shape, dtype=np.float32)
    em[:kh, :kw] = kernel
    em = np.roll(em, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return sp_rfft2(em, workers=1)


def _rl_patch_weighted_3ch(
    patch_hw3: np.ndarray,
    valid_w: np.ndarray,
    kernels_3: list[np.ndarray],
    *,
    iterations: int,
    iters_per_ch: Optional[tuple[int, int, int]],
    reg_lambda: float,
    stop_criterion: float,
    act_mask: Optional[np.ndarray],
    step_map: Optional[np.ndarray] = None,
    sb_map: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Batched 3-channel Masked FFT Richardson-Lucy on a zero-sky non-negative tile."""
    # Ensure common kernel size across 3 channels for vectorized batched FFT if needed
    ks_max = max(k.shape[0] for k in kernels_3)
    half = ks_max // 2
    norm_kernels = []
    skip_ch = []
    for k in kernels_3:
        kh = k.shape[0]
        if k[kh // 2, kh // 2] > 0.995:
            skip_ch.append(True)
            kk = np.zeros((ks_max, ks_max), dtype=np.float32)
            kk[half, half] = 1.0
            norm_kernels.append(kk)
        else:
            skip_ch.append(False)
            if kh < ks_max:
                dp = (ks_max - kh) // 2
                kk = np.pad(k, ((dp, dp), (dp, dp)), mode="constant")
                norm_kernels.append(kk)
            else:
                norm_kernels.append(k)

    if all(skip_ch):
        return patch_hw3.astype(np.float32, copy=False), 0

    hp, wp, _ = patch_hw3.shape
    dmax = np.array([float(np.max(patch_hw3[..., c])) for c in range(3)], dtype=np.float32)
    if np.all(dmax <= 1e-7):
        return patch_hw3.astype(np.float32, copy=False), 0
    dmax_safe = np.maximum(dmax, np.float32(1e-7))

    # Padded shape snapped to fast FFT length (keep padding around right/bottom edges cleanly)
    h_pad = hp + 2 * half
    w_pad = wp + 2 * half
    fft_h = next_fast_len(h_pad)
    fft_w = next_fast_len(w_pad)
    rb_h = fft_h - hp - half
    rb_w = fft_w - wp - half

    # Build (3, fft_h, fft_w) float32 normalized stack
    f_pad = np.empty((3, fft_h, fft_w), dtype=np.float32)
    for c in range(3):
        p_norm = (patch_hw3[..., c] / dmax_safe[c]).astype(np.float32)
        f_pad[c] = np.pad(p_norm, ((half, rb_h), (half, rb_w)), mode="edge")
    w_pad = np.pad(valid_w.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge")

    otf_3 = np.stack([_otf_fast(norm_kernels[c], (fft_h, fft_w)) for c in range(3)], axis=0)
    otf_conj = np.conj(otf_3)

    # Fast 2-pass edgetaper on f_pad
    tw = _taper_weights_2d(fft_h, fft_w, ks_max, ks_max)
    for _ in range(2):
        blurred = sp_irfft2(sp_rfft2(f_pad, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
        f_pad = tw[None, :, :] * f_pad + (1.0 - tw[None, :, :]) * blurred
    f_pad = np.maximum(f_pad, np.float32(0.0))

    # Compute W_valid normalization denominator per channel
    w_fft = sp_rfft2(w_pad, workers=1)[None, :, :]
    norm_den = np.maximum(
        sp_irfft2(w_fft * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2),
        np.float32(1e-4),
    ).astype(np.float32)

    est = np.maximum(f_pad, np.float32(1e-7)).astype(np.float32)
    real_lam = np.float32(0.5 * float(reg_lambda))
    eps = np.float32(1e-7)

    step_pad = np.pad(step_map.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge") if step_map is not None else None
    if sb_map is not None:
        sb_pad = np.pad(sb_map.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge")
        lam_pad = real_lam * (np.float32(1.0) + np.float32(8.0) * sb_pad)
    else:
        lam_pad = real_lam

    ch_iters = iters_per_ch if iters_per_ch is not None else (int(iterations), int(iterations), int(iterations))
    max_iters = max(ch_iters)

    act_pad = None
    if act_mask is not None:
        act_pad = np.pad(act_mask, ((half, rb_h), (half, rb_w)), mode="constant", constant_values=False)

    wf_pad = w_pad[None, :, :] * f_pad
    w_valid_mask = (w_pad > 0.01)[None, :, :]

    used = 0
    for it in range(max_iters):
        used = it + 1
        conv = np.maximum(
            sp_irfft2(sp_rfft2(est, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2),
            eps,
        )
        # Masked RL: ratio MUST be 0 where W==0 so numerator H^T(W * y / conv)
        # matches denominator norm_den = H^T(W) exactly when y == conv!
        ratio = np.where(w_valid_mask, wf_pad / conv, np.float32(0.0)).astype(np.float32)
        num = sp_irfft2(sp_rfft2(ratio, axes=(-2, -1), workers=2) * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
        corr = np.where(norm_den > np.float32(0.02), num / norm_den, np.float32(1.0)).astype(np.float32)

        upd = est.copy()
        for c in range(3):
            if it >= ch_iters[c] or skip_ch[c] or dmax[c] <= 1e-7:
                continue
            if float(reg_lambda) > 0.0:
                tv = np.float32(1.0) - lam_pad * tv_weighting(est[c])
                tv = np.where(np.abs(tv) > eps, tv, np.float32(1.0))
                cand = np.maximum(est[c] * (corr[c] / tv), np.float32(0.0))
            else:
                cand = np.maximum(est[c] * corr[c], np.float32(0.0))
            if step_pad is not None:
                upd[c] = est[c] + step_pad * (cand - est[c])
            else:
                upd[c] = cand

        if stop_criterion > 0.0 and it >= 3:
            max_rel = 0.0
            for c in range(3):
                if it >= ch_iters[c] or skip_ch[c] or dmax[c] <= 1e-7:
                    continue
                if act_pad is not None and np.any(act_pad):
                    diff = float(np.mean(np.abs(upd[c, act_pad] - est[c, act_pad])))
                    ref = float(np.mean(est[c, act_pad])) + 1e-6
                else:
                    diff = float(np.mean(np.abs(upd[c] - est[c])))
                    ref = float(np.mean(est[c])) + 1e-6
                max_rel = max(max_rel, diff / ref)
            est = upd
            if max_rel < stop_criterion:
                break
        else:
            est = upd

    out = np.empty_like(patch_hw3, dtype=np.float32)
    for c in range(3):
        if skip_ch[c] or dmax[c] <= 1e-7:
            out[..., c] = patch_hw3[..., c]
        else:
            out[..., c] = est[c, half : half + hp, half : half + wp] * dmax_safe[c]
    return out, used


def _raised_cosine_1d(length: int, overlap: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if overlap <= 0:
        return w
    ov = min(overlap, length // 2)
    t = np.linspace(0.0, math.pi, ov + 2, dtype=np.float32)[1:-1]
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:ov] = ramp
    w[-ov:] = ramp[::-1]
    return w


def _tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    if total <= tile:
        return [0]
    step = max(tile - overlap, 16)
    starts = list(range(0, max(total - tile, 0) + 1, step))
    if starts[-1] + tile < total:
        starts.append(total - tile)
    return starts


def deconvolve_spatial_ola(
    hwc_in: np.ndarray,
    psf_field: SpatialPSFField,
    cfg: OLAConfig = OLAConfig(),
    *,
    is_stars_only: bool = False,
    protect_mask_2d: Optional[np.ndarray] = None,
    sky_bg_override: Optional[np.ndarray] = None,
    sig_sky_override: Optional[np.ndarray] = None,
    per_channel_fields: Optional[tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]] = None,
) -> tuple[np.ndarray, dict]:
    """Spatially-varying OLA deconvolution on linear `(H, W, 3)` float32."""
    t_start = time.perf_counter()
    arr = np.asarray(hwc_in, dtype=np.float32)
    h, w, _ = arr.shape
    fin = np.isfinite(arr).all(axis=2)

    if sky_bg_override is not None and sig_sky_override is not None:
        sky_2d = np.asarray(sky_bg_override, dtype=np.float32)
        sig_sky = np.asarray(sig_sky_override, dtype=np.float32)
    elif is_stars_only:
        sky_2d = np.zeros_like(arr, dtype=np.float32)
        _, sig_sky = estimate_sky_and_noise(arr)
    else:
        sky_2d, sig_sky = estimate_sky_and_noise(arr)

    t_bg = time.perf_counter()

    g_fill = np.where(fin[..., None], arr, sky_2d).astype(np.float32)
    rel = g_fill - sky_2d
    y_zero = np.maximum(rel, 0.0).astype(np.float32)

    max_v = float(np.max(g_fill))
    if max_v > 100.0:
        sat_ref = 0.95 * max_v if max_v >= 40000.0 else 65535.0
    else:
        sat_ref = max(1.0, float(np.percentile(g_fill[::2, ::2, :], 99.999)))
    sat_lim = float(cfg.sat_frac_ref) * sat_ref
    sat_2d = np.max(g_fill, axis=2) >= sat_lim
    if np.any(sat_2d):
        # Hard mask only the saturated plateau in RL denominator W_valid,
        # and feather w_sig outward across the FULL bright-star halo (r~12px) so
        # no ring cliff ever forms at the saturation boundary!
        sat_dil = cv2.dilate(sat_2d.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        sat_halo = cv2.dilate(sat_2d.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        alpha_sat = cv2.GaussianBlur(sat_halo.astype(np.float32), (21, 21), sigmaX=4.5, borderType=cv2.BORDER_REPLICATE)
    else:
        sat_dil = sat_2d
        alpha_sat = None
    valid_w_full = np.where(sat_dil | (~fin), 0.0, 1.0).astype(np.float32)

    sig_lum = float(0.2126 * sig_sky[0] + 0.7152 * sig_sky[1] + 0.0722 * sig_sky[2])
    rel_lum = 0.2126 * y_zero[..., 0] + 0.7152 * y_zero[..., 1] + 0.0722 * y_zero[..., 2]

    # Per-channel extended SNR envelope (r ~ 8 px) so wide R/B star skirts stay inside w_sig == 1.0
    dk = int(cfg.snr_dilate_ksize) | 1
    ker_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
    w_sig_3 = np.empty_like(y_zero)
    for c in range(3):
        sm_c = cv2.dilate(cv2.GaussianBlur(y_zero[..., c], (5, 5), sigmaX=1.0), ker_dil)
        sm_c = cv2.GaussianBlur(sm_c, (dk, dk), sigmaX=float(cfg.snr_blur_sigma), borderType=cv2.BORDER_REPLICATE)
        lo_c = float(cfg.snr_gate_lo) * float(sig_sky[c])
        hi_c = float(cfg.snr_gate_hi) * float(sig_sky[c])
        ttc = np.clip((sm_c - lo_c) / max(hi_c - lo_c, 1e-6), 0.0, 1.0)
        w_sig_3[..., c] = (ttc * ttc * (3.0 - 2.0 * ttc)).astype(np.float32)

    sm_lum = np.max(w_sig_3, axis=2)  # 0..1 active envelope across RGB
    if alpha_sat is not None:
        w_sig_3 = w_sig_3 * (np.float32(1.0) - np.clip(alpha_sat, 0.0, 1.0))[..., None]
    if protect_mask_2d is not None:
        w_sig_3 = w_sig_3 * (1.0 - np.clip(protect_mask_2d.astype(np.float32), 0.0, 1.0))[..., None]

    tile = min(int(cfg.tile), h, w)
    ov = min(int(cfg.overlap), tile // 3)
    pad = int(cfg.pad)

    # Tile-invariant BrightDamp maps on bright stars (> 100..900 * sig_lum)
    # Use high-pass star-above-nebula/galaxy signal when not already star-separated
    # so diffuse galaxy disks (M 33, M 87) never trip star damping!
    if cfg.bright_damp:
        if is_stars_only:
            damp_src = rel_lum
        else:
            bg_lp = cv2.GaussianBlur(rel_lum, (31, 31), sigmaX=6.5, borderType=cv2.BORDER_REPLICATE)
            damp_src = np.maximum(rel_lum - bg_lp, np.float32(0.0))
        sm_bright = cv2.dilate(damp_src, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        sm_bright = cv2.GaussianBlur(sm_bright, (15, 15), sigmaX=3.0, borderType=cv2.BORDER_REPLICATE)
        fb = np.clip((sm_bright - 100.0 * sig_lum) / max(800.0 * sig_lum, 1.0), 0.0, 1.0)
        sb_full = (fb * fb * (3.0 - 2.0 * fb)).astype(np.float32)
        step_full = (np.float32(1.0) - np.float32(0.78) * sb_full).astype(np.float32)
        sb_ext = np.pad(sb_full, ((pad, pad), (pad, pad)), mode="edge")
        step_ext = np.pad(step_full, ((pad, pad), (pad, pad)), mode="edge")
    else:
        sb_ext = None
        step_ext = None

    ys = _tile_starts(h, tile, ov)
    xs = _tile_starts(w, tile, ov)

    wy = _raised_cosine_1d(tile, ov)
    wx = _raised_cosine_1d(tile, ov)
    win2d = (wy[:, None] * wx[None, :]).astype(np.float32)

    accum = np.zeros_like(y_zero, dtype=np.float32)
    w_sum = np.zeros((h, w), dtype=np.float32)

    y_ext = np.pad(y_zero, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    vw_ext = np.pad(valid_w_full, ((pad, pad), (pad, pad)), mode="edge")
    wsig_ext = np.pad(sm_lum > 0.25, ((pad, pad), (pad, pad)), mode="edge")

    # Shared scalar target anchored to G/Luma center when equalizing R/G/B chromatic blur!
    ref_fld = per_channel_fields[1] if per_channel_fields is not None else psf_field
    shared_tgt_fwhm = max(float(cfg.fwhm_floor), float(cfg.target_c) * float(ref_fld.fwhm_center))

    t_ola_start = time.perf_counter()
    iters_list = []
    n_tiles = len(ys) * len(xs)

    for y0 in ys:
        y1 = y0 + tile
        ey0, ey1 = y0, y1 + 2 * pad
        for x0 in xs:
            x1 = x0 + tile
            ex0, ex1 = x0, x1 + 2 * pad
            cx = x0 + 0.5 * tile
            cy = y0 + 0.5 * tile

            vw_p = vw_ext[ey0:ey1, ex0:ex1]
            act_p = wsig_ext[ey0:ey1, ex0:ex1]

            if not np.any(act_p):
                accum[y0:y1, x0:x1, :] += y_zero[y0:y1, x0:x1, :] * win2d[..., None]
                w_sum[y0:y1, x0:x1] += win2d
                continue

            if per_channel_fields is None:
                ker, _, _ = build_tile_kernel(
                    psf_field, cx, cy, cfg, fwhm_target_override=shared_tgt_fwhm
                )
                kernels_3 = [ker, ker, ker]
            else:
                kernels_3 = [
                    build_tile_kernel(
                        per_channel_fields[ch], cx, cy, cfg, fwhm_target_override=shared_tgt_fwhm
                    )[0]
                    for ch in range(3)
                ]

            p_in3 = y_ext[ey0:ey1, ex0:ex1, :]
            p_step = step_ext[ey0:ey1, ex0:ex1] if step_ext is not None else None
            p_sb = sb_ext[ey0:ey1, ex0:ex1] if sb_ext is not None else None
            p_dec3, used = _rl_patch_weighted_3ch(
                p_in3,
                vw_p,
                kernels_3,
                iterations=cfg.iterations,
                iters_per_ch=cfg.iters_per_ch,
                reg_lambda=cfg.reg_lambda,
                stop_criterion=cfg.stop_criterion,
                act_mask=act_p,
                step_map=p_step,
                sb_map=p_sb,
            )
            iters_list.append(used)
            p_crop3 = p_dec3[pad : pad + tile, pad : pad + tile, :]
            accum[y0:y1, x0:x1, :] += p_crop3 * win2d[..., None]
            w_sum[y0:y1, x0:x1] += win2d

    t_ola_end = time.perf_counter()

    est_zero = accum / np.maximum(w_sum[..., None], 1e-6)
    delta = est_zero - rel

    # Wavelet scale-1 photon-grain suppression for moderate-SNR diffuse nebula/galaxy
    # (< wavelet_grain_snr_hi * sig_lum), preserving scale-2+ filaments & bright stars!
    if float(cfg.wavelet_grain_snr_hi) > float(cfg.snr_gate_hi):
        gk = int(cfg.wavelet_grain_ksize) | 1
        delta_sm = cv2.GaussianBlur(delta, (gk, gk), sigmaX=float(cfg.wavelet_grain_sigma), borderType=cv2.BORDER_REPLICATE)
        d1 = delta - delta_sm
        g_lo = float(cfg.snr_gate_hi) * sig_lum
        g_hi = float(cfg.wavelet_grain_snr_hi) * sig_lum
        sm_raw = cv2.GaussianBlur(rel_lum, (5, 5), sigmaX=1.0, borderType=cv2.BORDER_REPLICATE)
        tg = np.clip((sm_raw - g_lo) / max(g_hi - g_lo, 1e-6), 0.0, 1.0)
        w_d1 = (tg * tg * (3.0 - 2.0 * tg)).astype(np.float32)
        delta = delta_sm + w_d1[..., None] * d1

    blended_rel = rel + w_sig_3 * delta
    out = (sky_2d + blended_rel).astype(np.float32)

    if alpha_sat is not None:
        out = alpha_sat[..., None] * g_fill + (np.float32(1.0) - alpha_sat[..., None]) * out
    # Smooth C1 highlight shoulder compression for 16-bit ADU stacks so sharpened bright
    # unsaturated peaks never overflow uint16 (< 65535 ADU, G4).
    if max_v > 100.0:
        knee = np.float32(55000.0)
        span = np.float32(9500.0)  # asymptote = 55000 + 9500 = 64500 < 65535
        hi_mask = fin[..., None] & (out > knee)
        if np.any(hi_mask):
            out[hi_mask] = knee + span * np.tanh((out[hi_mask] - knee) / span)
    if not fin.all():
        out[~fin] = np.nan

    t_end = time.perf_counter()
    info = {
        "n_tiles": n_tiles,
        "mean_iters": float(np.mean(iters_list)) if iters_list else 0.0,
        "sky_bg_s": round(t_bg - t_start, 4),
        "ola_s": round(t_ola_end - t_ola_start, 4),
        "total_s": round(t_end - t_start, 4),
        "sig_sky": [round(float(s), 3) for s in sig_sky],
        "target_fwhm": round(float(shared_tgt_fwhm), 3),
    }
    return out, info
