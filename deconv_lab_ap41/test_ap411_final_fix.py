import math
import time
import numpy as np
import cv2
from pathlib import Path
from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator
from deconv_lab_ap41.psf_field import estimate_rgb_psf_fields, estimate_spatial_psf_field, detect_and_refine_stars
from deconv_lab_ap41.ola_deconv import OLAConfig, deconvolve_spatial_ola, estimate_sky_and_noise, build_tile_kernel
from deconv_lab_ap41.run_g1_g5_eval import (
    load_master, MASTERS, eval_g1_dark_moat, eval_ring_and_chroma_gate,
)

sep = NAFNetStarlessSeparator(model_path=Path(r"D:\tapcode\AstroStack\src\astrostack\models\nafnet_starless_v3c.onnx"), use_gpu=True, use_tf32=0)

# Test adaptive per-channel iteration formula + stronger BrightDamp + SINGLE_LAYER gate
def test_one(name, path, filt):
    hwc, _ = load_master(path)
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    lum_fld, rgb_flds = estimate_rgb_psf_fields(hwc, beta_max=10.0)
    # Better iteration balancing: RL convergence scales roughly with ((fwhm_in/tgt)**1.75 - 1)
    # So wider R/B gets up to 24 iters while G doesn't overshoot tgt_ref!
    tgt_ref = max(2.02, 0.80 * rgb_flds[1].fwhm_center)
    g_f = max(rgb_flds[1].fwhm_center, 1.5)
    # Concave chromatic-excess iteration schedule + target scaling when G overshoots
    it_l = []
    for c in range(3):
        ex = (rgb_flds[c].fwhm_center / g_f) - 1.0
        if ex >= 0.0:
            v = round(11.0 + 27.0 * (ex ** 0.55))
        else:
            v = round(11.0 + 12.0 * ex)
        # Scale with overall target blur strength around baseline 1.25
        v = round(v * ((g_f / max(tgt_ref, 1.5)) / 1.25) ** 0.8)
        it_l.append(int(np.clip(v, 10, 23)))
    # Cap R on huge M42 at 22 while ensuring wide-gap R gets >=20
    if it_l[0] > 22 and g_f > 4.0:
        it_l[0] = 22
    iters_rgb = tuple(it_l)
    print(f"\n[{name}] RGB_in={[round(f.fwhm_center,3) for f in rgb_flds]} beta={[round(f.beta_med,2) for f in rgb_flds]} -> tgt={tgt_ref:.3f} iters={iters_rgb}")

    if name in ("M 42", "M 45", "NGC 7023"):
        from astrostack.ai.nafnet_starless import (
            DEFAULT_ASINH_SOFTNESS, build_6ch_dual_range_chw, calibrate_hdr_asinh_domain,
            radial_chroma_clamped_core_repair, reconstruct_linear_conservation,
        )
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        dom = calibrate_hdr_asinh_domain(hwc, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
        inp_chw = build_6ch_dual_range_chw(hwc, dom)
        if pad_h or pad_w:
            inp_chw = np.pad(inp_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        sep_res = sep.separate_tiled(inp_chw, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=hwc)
        sl_asinh = np.moveaxis(sep_res.starless, 0, -1)[:h, :w, :]
        sl_lin, _ = reconstruct_linear_conservation(hwc, sl_asinh, dom)
        sl_lin, _ = radial_chroma_clamped_core_repair(sl_lin, hwc)
        st_diff = np.where(fin[..., None], hwc - sl_lin, np.nan).astype(np.float32)
        stars_pos = np.where(fin[..., None], np.maximum(st_diff, 0.0), np.nan).astype(np.float32)
        stars_neg = np.where(fin[..., None], np.minimum(st_diff, 0.0), 0.0).astype(np.float32)
        sky_2d, sig_sky = estimate_sky_and_noise(sl_lin)
        max_raw_v = float(np.nanmax(hwc[fin]))
        sat_ref_raw = 0.95 * max_raw_v if max_raw_v >= 40000.0 else 65535.0
        raw_sat = (np.max(np.nan_to_num(hwc, nan=0.0), axis=2) >= 0.82 * sat_ref_raw).astype(np.uint8)
        sat_prot = cv2.GaussianBlur(cv2.dilate(raw_sat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32), (21, 21), sigmaX=4.5) if np.any(raw_sat) else None
        cfg = OLAConfig(
            mode="target_psf", target_c=0.80, fwhm_floor=2.02,
            tile=384, overlap=48, pad=24, iterations=14,
            iters_per_ch=iters_rgb, reg_lambda=1.0 / 900.0, stop_criterion=0.0005,
            snr_gate_lo=1.8, snr_gate_hi=4.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
            sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=14.0,
        )
        st_dec, _ = deconvolve_spatial_ola(
            stars_pos, lum_fld, cfg, is_stars_only=True, protect_mask_2d=sat_prot,
            sky_bg_override=np.zeros_like(sky_2d), sig_sky_override=sig_sky, per_channel_fields=rgb_flds,
        )
        lin_dec = np.where(fin[..., None], sl_lin + st_dec + stars_neg, np.nan).astype(np.float32)
    else:
        cfg = OLAConfig(
            mode="target_psf", target_c=0.80, fwhm_floor=2.02,
            tile=384, overlap=48, pad=24, iterations=14,
            iters_per_ch=iters_rgb, reg_lambda=1.0 / 800.0, stop_criterion=0.0005,
            snr_gate_lo=3.8, snr_gate_hi=8.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
            sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=35.0,
            wavelet_grain_ksize=5, wavelet_grain_sigma=1.1,
        )
        lin_dec, _ = deconvolve_spatial_ola(hwc, lum_fld, cfg, is_stars_only=False, per_channel_fields=rgb_flds)

    _, rgb_o = estimate_rgb_psf_fields(lin_dec, beta_max=10.0)
    df = abs(rgb_o[0].fwhm_center - rgb_o[1].fwhm_center)
    rg = eval_ring_and_chroma_gate(hwc, lin_dec)
    # Check G1 moat & corner sky std delta
    sky_2d, sig_s = estimate_sky_and_noise(hwc)
    g1 = eval_g1_dark_moat(hwc, lin_dec, float(lum_fld.fwhm_center), float(sig_s[1]))
    d_zones = {}
    for z, sy, sx in [("TL", 0, 0), ("BL", int(0.82*h), 0)]:
        p_i = hwc[sy:sy+int(0.18*h), sx:sx+int(0.18*w), 1]
        p_o = lin_dec[sy:sy+int(0.18*h), sx:sx+int(0.18*w), 1]
        s_i = 1.4826 * np.nanmedian(np.abs(p_i - np.nanmedian(p_i)))
        s_o = 1.4826 * np.nanmedian(np.abs(p_o - np.nanmedian(p_o)))
        d_zones[z] = round(100.0 * float(s_o - s_i) / max(float(s_i), 1e-6), 2)
    print(f"  OUT RGB={[round(f.fwhm_center,3) for f in rgb_o]} |dFWHM_RG|={df:.3f} | Ring={rg} | G1={g1} | skyD={d_zones}")

for name, path in MASTERS:
    if name in ("M 45", "M 87", "M 33"):
        test_one(name, path, "IRCUT")
