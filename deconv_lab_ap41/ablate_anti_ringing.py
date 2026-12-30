"""AP-41.1 Step 2: Head-to-head comparison of Anti-Ringing Mechanisms:
  - Baseline (current single Moffat RL)
  - Mech 1: Empirical Composite PSF (Core Moffat + Fitted/Empirical Wing Skirt) + Wing-Matched Target
  - Mech 2: Flux-Adaptive / Damped RL (White-style residual damping + smooth TV/step over [0.15..0.80]*sat)
  - Mech 1+2 Combined + Per-Channel Iters Boost for |dFWHM_RG| <= 0.15 px
Tested on 3 culprit stars (M87 BL, M45 center, C34_LP mid) + M45/NGC7023 |dFWHM_RG|.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from scipy.fft import irfft2 as sp_irfft2, next_fast_len, rfft2 as sp_rfft2
from scipy.optimize import least_squares

from astrostack.deconvolution.rl_deconv import tv_weighting
from astrostack.quality.psf import fit_moffat_psf
from astrostack.quality.star_detection import extract_star_image

from deconv_lab_ap41.ola_deconv import _otf_fast, _taper_weights_2d, estimate_sky_and_noise, factor_relative_kernel
from deconv_lab_ap41.psf_field import SpatialPSFField, estimate_rgb_psf_fields, synthesize_anisotropic_moffat

warnings.filterwarnings("ignore")

PATHS = {
    "M 87": Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"),
    "M 45": Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits"),
    "C34_LP": Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"),
    "NGC 7023": Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits"),
}


def load_hwc(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def measure_empirical_halo_fraction(
    plane: np.ndarray,
    fld: SpatialPSFField,
    sky_2d_ch: np.ndarray,
) -> tuple[float, float]:
    """Fit 2-component (1-w)*Moffat_core + w*Halo_wing from isolated stars on plane.

    Returns (halo_weight, halo_fwhm_ratio) where typical optical skirt has
    w in [0.02, 0.20] and halo_fwhm ~= halo_ratio * core_fwhm.
    """
    stamps_norm = []
    core_fwhms = []
    yy, xx = np.mgrid[:21, :21]
    rr = np.hypot(xx - 10.0, yy - 10.0)
    h, w = plane.shape
    for s in sorted(fld.samples, key=lambda x: x.snr, reverse=True)[:40]:
        ix, iy = int(round(s.x)), int(round(s.y))
        if ix < 15 or ix >= w - 15 or iy < 15 or iy >= h - 15:
            continue
        sub = plane[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d_ch[iy - 10 : iy + 11, ix - 10 : ix + 11]
        if not np.all(np.isfinite(sub)):
            continue
        ann = sub[(rr >= 8.5) & (rr <= 10.5)]
        sub = sub - float(np.median(ann))
        flux = float(np.sum(sub[rr <= 7.5]))
        if flux <= 100.0:
            continue
        # Normalize radially into 10 radial bins
        stamps_norm.append(sub / flux)
        core_fwhms.append(s.fwhm_iso)

    if len(stamps_norm) < 6:
        return 0.0, 2.5

    med_stamp = np.median(np.stack(stamps_norm, axis=0), axis=0)
    f_med = float(np.median(core_fwhms))
    beta_c = float(fld.beta_med)
    # Build radial binned profile r=0..9.5
    radii = np.arange(0.5, 9.5, 1.0)
    emp_prof = np.array([float(np.mean(med_stamp[(rr >= r - 0.5) & (rr < r + 0.5)])) for r in radii])

    k_core = synthesize_anisotropic_moffat(f_med, 1.0, 0.0, beta_c, size=21).astype(np.float64)
    core_prof = np.array([float(np.mean(k_core[(rr >= r - 0.5) & (rr < r + 0.5)])) for r in radii])

    # Fit halo weight w_h in [0, 0.25] & halo_scale s_h in [1.8, 3.8] with soft Moffat beta=2.4
    def resid(p):
        wh, sh = p
        k_halo = synthesize_anisotropic_moffat(f_med * sh, 1.0, 0.0, 2.5, size=21).astype(np.float64)
        comp = (1.0 - wh) * k_core + wh * k_halo
        comp_prof = np.array([float(np.mean(comp[(rr >= r - 0.5) & (rr < r + 0.5)])) for r in radii])
        # Weight outer wing relative residuals equally with core
        wts = 1.0 / np.maximum(np.abs(emp_prof), 1e-4)
        return (comp_prof - emp_prof) * wts

    try:
        res = least_squares(resid, [0.06, 2.4], bounds=([0.0, 1.7], [0.25, 4.0]), max_nfev=60)
        return float(res.x[0]), float(res.x[1])
    except Exception:
        return 0.0, 2.5


def build_composite_kernel(
    fld: SpatialPSFField,
    cx: float,
    cy: float,
    tgt_fwhm: float,
    halo_w: float = 0.0,
    halo_ratio: float = 2.5,
    mode: str = "target_psf",
    apod_krel: bool = False,
) -> np.ndarray:
    f_loc, ab_loc, th_loc, beta_c = fld.eval_at_px(cx, cy)
    ks = int(np.clip(int(math.ceil(4.4 * max(f_loc, 3.0))) | 1, 17, 41))
    k_core = synthesize_anisotropic_moffat(f_loc, ab_loc, th_loc, beta_c, size=ks)
    if halo_w > 0.005:
        k_halo = synthesize_anisotropic_moffat(f_loc * halo_ratio, 1.0, 0.0, 2.5, size=ks)
        psf_meas = ((1.0 - halo_w) * k_core + halo_w * k_halo).astype(np.float32)
        psf_meas /= float(psf_meas.sum())
    else:
        psf_meas = k_core

    if mode == "classic":
        return psf_meas

    tgt_eff = min(tgt_fwhm, max(1.75, 0.96 * f_loc))
    if f_loc <= tgt_eff + 0.04 and ab_loc <= 1.04:
        ident = np.zeros((ks, ks), dtype=np.float32)
        ident[ks // 2, ks // 2] = 1.0
        return ident

    k_t_core = synthesize_anisotropic_moffat(tgt_eff, 1.0, 0.0, beta_c, size=ks)
    if halo_w > 0.005:
        # Preserve the optical scattering halo skirt in target PSF so RL sharpens core
        # & rounds elongation WITHOUT trying to invert broad optical scatter!
        k_t_halo = synthesize_anisotropic_moffat(f_loc * halo_ratio, 1.0, 0.0, 2.5, size=ks)
        psf_tgt = ((1.0 - halo_w) * k_t_core + halo_w * k_t_halo).astype(np.float32)
        psf_tgt /= float(psf_tgt.sum())
    else:
        psf_tgt = k_t_core

    k_rel = factor_relative_kernel(psf_meas, psf_tgt, iters=50)
    if apod_krel:
        # Soft radial apodization on outer tail of K_rel beyond 2.5*sqrt(max(f_loc^2 - tgt^2,1))
        half = ks // 2
        ax = np.arange(-half, half + 1, dtype=np.float32)
        xx, yy = np.meshgrid(ax, ax)
        rr = np.hypot(xx, yy)
        r_lim = max(3.5, 1.15 * math.sqrt(max(f_loc * f_loc - tgt_eff * tgt_eff, 2.0)))
        ap = np.exp(-0.5 * np.maximum(rr - r_lim, 0.0) ** 2 / 1.5 ** 2)
        k_rel = (k_rel * ap).astype(np.float32)
        k_rel /= max(float(k_rel.sum()), 1e-8)
    return k_rel


def run_crop_variant(
    crop_hwc: np.ndarray,
    sky_crop: np.ndarray,
    sig_sky: np.ndarray,
    kernels_3: list[np.ndarray],
    *,
    sat_ref: float,
    damped_rl: bool = False,
    iters_per_ch: tuple[int, int, int] = (14, 14, 14),
    reg_lambda: float = 1.0 / 900.0,
) -> np.ndarray:
    """Run single-tile RL variant directly on a padded crop around test star / ROI."""
    hp, wp, _ = crop_hwc.shape
    rel = crop_hwc - sky_crop
    y_zero = np.maximum(rel, 0.0).astype(np.float32)

    sat_2d = np.max(crop_hwc, axis=2) >= 0.85 * sat_ref
    sat_dil = cv2.dilate(sat_2d.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if np.any(sat_2d) else sat_2d
    w_pad_base = np.where(sat_dil, 0.0, 1.0).astype(np.float32)

    ks_max = max(k.shape[0] for k in kernels_3)
    half = ks_max // 2
    fft_h = next_fast_len(hp + 2 * half)
    fft_w = next_fast_len(wp + 2 * half)
    rb_h, rb_w = fft_h - hp - half, fft_w - wp - half

    norm_k = []
    for k in kernels_3:
        if k.shape[0] < ks_max:
            dp = (ks_max - k.shape[0]) // 2
            norm_k.append(np.pad(k, ((dp, dp), (dp, dp))))
        else:
            norm_k.append(k)

    out_hwc = np.empty_like(y_zero)
    max_iters = max(iters_per_ch)
    dmax = np.array([max(float(np.max(y_zero[..., c])), 1e-7) for c in range(3)], dtype=np.float32)
    f_pad = np.stack([np.pad(y_zero[..., c] / dmax[c], ((half, rb_h), (half, rb_w)), mode="edge") for c in range(3)], axis=0)
    w_pad = np.pad(w_pad_base, ((half, rb_h), (half, rb_w)), mode="edge")
    otf_3 = np.stack([_otf_fast(norm_k[c], (fft_h, fft_w)) for c in range(3)], axis=0)
    otf_conj = np.conj(otf_3)

    tw = _taper_weights_2d(fft_h, fft_w, ks_max, ks_max)
    for _ in range(2):
        blurred = sp_irfft2(sp_rfft2(f_pad, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
        f_pad = tw[None] * f_pad + (1.0 - tw[None]) * blurred
    f_pad = np.maximum(f_pad, np.float32(0.0))

    w_fft = sp_rfft2(w_pad, workers=1)[None]
    norm_den = np.maximum(sp_irfft2(w_fft * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2), np.float32(1e-4)).astype(np.float32)
    est = np.maximum(f_pad, np.float32(1e-7)).astype(np.float32)
    eps = np.float32(1e-7)

    # White (1994) damped RL noise floor T per channel: T = N_sigma * sig_sky / dmax
    t_damp = (2.8 * sig_sky / dmax).astype(np.float32)

    # Flux-adaptive regularization & update damping (smoothly attenuates update & boosts TV
    # on bright star shoulders [0.18..0.82 * sat_ref] to eliminate dark trench + bright ring!)
    if damped_rl:
        # Local smoothed brightness ratio wrt sat_ref
        luma_in = 0.2126 * crop_hwc[..., 0] + 0.7152 * crop_hwc[..., 1] + 0.0722 * crop_hwc[..., 2]
        sm_b = cv2.GaussianBlur(luma_in, (7, 7), sigmaX=1.6, borderType=cv2.BORDER_REPLICATE)
        # On 15k-50k stars, local peak > 0.18*sat_ref: damp step smoothly from 1.0 -> 0.35
        fb = np.clip((sm_b - 0.15 * sat_ref) / max(0.60 * sat_ref, 1.0), 0.0, 1.0)
        step_alpha_2d = (1.0 - 0.60 * (fb * fb * (3.0 - 2.0 * fb))).astype(np.float32)
        step_pad = np.pad(step_alpha_2d, ((half, rb_h), (half, rb_w)), mode="edge")
        # Stronger TV weight around bright stars
        lam_pad = np.float32(0.5 * reg_lambda) * (1.0 + 3.0 * np.pad(fb.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge"))
    else:
        step_pad = None
        lam_pad = np.float32(0.5 * reg_lambda)

    wf_pad = w_pad[None] * f_pad
    w_valid = (w_pad > 0.01)[None]

    for it in range(max_iters):
        conv = np.maximum(sp_irfft2(sp_rfft2(est, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2), eps)
        if damped_rl:
            # White (1994) damped ratio: suppress amplification where |f - conv| < T
            # Using Poisson KL damping factor U = min(1, 2/T^2 * (f*log(f/c) - f + c))
            ratio_raw = wf_pad / conv
            kl = np.maximum(wf_pad * np.log(np.maximum(ratio_raw, eps)) - wf_pad + w_pad[None] * conv, np.float32(0.0))
            t2 = (t_damp[:, None, None] ** 2) + eps
            u_damp = np.clip(kl / t2, np.float32(0.0), np.float32(1.0))
            # Exponentiate damping u^2*(3 - 2*u)
            u_d = u_damp * u_damp * (np.float32(3.0) - np.float32(2.0) * u_damp)
            ratio = np.where(w_valid, np.float32(1.0) + u_d * (ratio_raw - np.float32(1.0)), np.float32(0.0)).astype(np.float32)
        else:
            ratio = np.where(w_valid, wf_pad / conv, np.float32(0.0)).astype(np.float32)

        num = sp_irfft2(sp_rfft2(ratio, axes=(-2, -1), workers=2) * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
        corr = np.where(norm_den > np.float32(0.02), num / norm_den, np.float32(1.0)).astype(np.float32)

        for c in range(3):
            if it >= iters_per_ch[c]:
                continue
            tv = np.float32(1.0) - lam_pad * tv_weighting(est[c])
            tv = np.where(np.abs(tv) > eps, tv, np.float32(1.0))
            cand = np.maximum(est[c] * (corr[c] / tv), np.float32(0.0))
            if step_pad is not None:
                est[c] = est[c] + step_pad * (cand - est[c])
            else:
                est[c] = cand

    for c in range(3):
        out_hwc[..., c] = est[c, half : half + hp, half : half + wp] * dmax[c]

    # Soft SNR blend so background stays invariant
    sig_lum = float(0.2126 * sig_sky[0] + 0.7152 * sig_sky[1] + 0.0722 * sig_sky[2])
    rel_lum = 0.2126 * y_zero[..., 0] + 0.7152 * y_zero[..., 1] + 0.0722 * y_zero[..., 2]
    sm_env = cv2.dilate(cv2.GaussianBlur(rel_lum, (5, 5), sigmaX=1.0), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sm_lum = cv2.GaussianBlur(sm_env, (7, 7), sigmaX=1.4)
    tt = np.clip((sm_lum - 3.0 * sig_lum) / max(3.5 * sig_lum, 1e-6), 0.0, 1.0)
    w_sig = (tt * tt * (3.0 - 2.0 * tt)).astype(np.float32)
    return (sky_crop + rel + w_sig[..., None] * (out_hwc - rel)).astype(np.float32)


def ring_index_and_chroma(crop_in: np.ndarray, crop_out: np.ndarray, sky_crop: np.ndarray, sig_sky: np.ndarray, cx: int, cy: int) -> dict:
    sub_i = crop_in[cy - 12 : cy + 13, cx - 12 : cx + 13].astype(np.float64) - sky_crop[cy - 12 : cy + 13, cx - 12 : cx + 13]
    sub_o = crop_out[cy - 12 : cy + 13, cx - 12 : cx + 13].astype(np.float64) - sky_crop[cy - 12 : cy + 13, cx - 12 : cx + 13]
    yy, xx = np.mgrid[-12:13, -12:13]
    rr = np.hypot(xx, yy)
    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    ring_sigs = []
    for ch in range(3):
        prof = [float(np.mean(sub_o[..., ch][(rr >= e0) & (rr < e1)])) for e0, e1 in zip(edges[:-1], edges[1:])]
        # Check non-monotonic upward bump inside r in [1.5, 6.5] (indices 1..6)
        run_min = prof[1]
        max_bump = 0.0
        for val in prof[2:7]:
            if val < run_min:
                run_min = val
            else:
                max_bump = max(max_bump, val - run_min)
        ring_sigs.append(max_bump / max(float(sig_sky[ch]), 1e-6))

    # Core chroma shift inside r <= 1.5 px (mag)
    cm = rr <= 1.5
    fi = [max(float(np.sum(sub_i[..., c][cm])), 1e-3) for c in range(3)]
    fo = [max(float(np.sum(sub_o[..., c][cm])), 1e-3) for c in range(3)]
    d_rg = abs(-2.5 * math.log10((fo[0] / fo[1]) / (fi[0] / fi[1])))
    d_bg = abs(-2.5 * math.log10((fo[2] / fo[1]) / (fi[2] / fi[1])))

    # Measure FWHM(R,G,B) on this single star
    f_ch = []
    for ch in range(3):
        fit = fit_moffat_psf(crop_out[cy - 10 : cy + 11, cx - 10 : cx + 11, ch], (10.0, 10.0), robust=True)
        f_ch.append(float(fit.fwhm) if fit.success else float("nan"))
    return {
        "ring_sig_max": round(max(ring_sigs), 2),
        "ring_rgb": [round(x, 2) for x in ring_sigs],
        "core_chroma_mag": round(max(d_rg, d_bg), 3),
        "fwhm_rgb": [round(x, 2) for x in f_ch],
    }


def main() -> None:
    print("AP-41.1 — Anti-Ringing Mechanism Comparison on Exact 3 Culprit Stars")
    print("=" * 105)

    specs = [
        ("M 87 BL", PATHS["M 87"], (259, 3373)),
        ("M 45 Ctr", PATHS["M 45"], (577, 1761)),
        ("C34_LP Mid3", PATHS["C34_LP"], (1533, 3326)),
    ]

    for tag_star, path, (sx, sy) in specs:
        hwc = load_hwc(path)
        fld, rgb_flds = estimate_rgb_psf_fields(hwc, beta_max=10.0)
        sky_2d, sig_sky = estimate_sky_and_noise(hwc)
        # Measure empirical halo fraction per channel
        halos = [measure_empirical_halo_fraction(hwc[..., ch], rgb_flds[ch], sky_2d[..., ch]) for ch in range(3)]

        # 128x128 crop around star
        hs = 64
        crop = hwc[sy - hs : sy + hs, sx - hs : sx + hs].copy()
        sky_c = sky_2d[sy - hs : sy + hs, sx - hs : sx + hs].copy()
        tgt = max(2.02, 0.80 * rgb_flds[1].fwhm_center)
        max_v = float(np.max(hwc[np.isfinite(hwc)]))
        sat_ref = 0.95 * max_v if max_v >= 40000.0 else 65535.0

        print(f"\n[{tag_star}] @({sx},{sy}) | empirical_halos(w,ratio)={[(round(w,3),round(r,2)) for w,r in halos]} | tgt={tgt:.2f} px")
        k_plain = [build_composite_kernel(rgb_flds[c], sx, sy, tgt, halo_w=0.0, apod_krel=False) for c in range(3)]
        k_comp = [build_composite_kernel(rgb_flds[c], sx, sy, tgt, halo_w=halos[c][0], halo_ratio=halos[c][1], apod_krel=True) for c in range(3)]

        # Adaptive per-channel iters proportional to (fwhm_ch / tgt)
        it_adapt = tuple(
            int(np.clip(round(10.0 * (rgb_flds[c].fwhm_center / max(tgt, 1.5)) ** 1.4), 8, 20))
            for c in range(3)
        )

        for vname, kers, damp, its in [
            ("Baseline(Moffat, 14it)",   k_plain, False, (14, 14, 14)),
            ("Mech1(Composite+Apod)",    k_comp,  False, (14, 14, 14)),
            ("Mech2(Damped+FluxAdapt)",  k_plain, True,  (14, 14, 14)),
            ("Mech1+2(Comp+Damp+Adapt)", k_comp,  True,  it_adapt),
        ]:
            out_c = run_crop_variant(crop, sky_c, sig_sky, kers, sat_ref=sat_ref, damped_rl=damp, iters_per_ch=its)
            m = ring_index_and_chroma(crop, out_c, sky_c, sig_sky, hs, hs)
            print(f"  {vname:26s} (it={its}): RingIdx={m['ring_sig_max']:5.2f}σ {m['ring_rgb']} | core_chroma={m['core_chroma_mag']:.3f}m | FWHM_RGB={m['fwhm_rgb']}")


if __name__ == "__main__":
    main()
