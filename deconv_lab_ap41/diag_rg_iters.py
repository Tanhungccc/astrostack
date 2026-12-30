import time
import numpy as np
from pathlib import Path
from deconv_lab_ap41.psf_field import estimate_rgb_psf_fields, fit_moffat_psf, detect_and_refine_stars
from deconv_lab_ap41.ola_deconv import OLAConfig, deconvolve_spatial_ola, estimate_sky_and_noise, build_tile_kernel, _rl_patch_weighted_3ch
from deconv_lab_ap41.run_g1_g5_eval import load_master, MASTERS, luma_of

# Quick test on ROI crops:
# 1) M 45 bright star crop around @(1841, 933) [pk=46754]
# 2) NGC 7023 center 768x768
# 3) M 33 center 768x768

def ring_one(lin_in, lin_out, sky_2d, sig_sky, ix, iy):
    yy, xx = np.mgrid[-10:11, -10:11]
    rr = np.hypot(xx, yy)
    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    sub_o = lin_out[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
    sr = 0.0
    for ch in range(3):
        prof = [float(np.mean(sub_o[..., ch][(rr >= e0) & (rr < e1)])) for e0, e1 in zip(edges[:-1], edges[1:])]
        rmin = prof[1]
        mb = 0.0
        for v in prof[2:7]:
            if v < rmin:
                rmin = v
            else:
                mb = max(mb, v - rmin)
        sr = max(sr, mb / max(float(sig_sky[ch]), 1e-6))
    return sr

# Load M 45 crop (y: 500..1300, x: 1400..2200)
m45, _ = load_master(MASTERS[1][1])
sky45, sig45 = estimate_sky_and_noise(m45)
roi45 = m45[600:1200, 1500:2100].copy()
sky45_r = sky45[600:1200, 1500:2100].copy()
lum45, rgb45 = estimate_rgb_psf_fields(m45, beta_max=10.0)

cfg = OLAConfig(
    mode="target_psf", target_c=0.80, fwhm_floor=2.02,
    tile=384, overlap=48, pad=24, iterations=14, iters_per_ch=(18, 16, 18),
    reg_lambda=1.0 / 900.0, stop_criterion=0.0,
    snr_gate_lo=1.8, snr_gate_hi=4.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
    sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=14.0,
)
out45, info45 = deconvolve_spatial_ola(
    np.maximum(roi45 - sky45_r, 0.0), lum45, cfg,
    is_stars_only=True, sky_bg_override=np.zeros_like(sky45_r), sig_sky_override=sig45,
    per_channel_fields=rgb45,
)
out45_full = out45 + sky45_r
sr45 = ring_one(roi45, out45_full, sky45_r, sig45, 1841 - 1500, 933 - 600)
print(f"M45 @(1841,933) stop=0.0 Ring={sr45:.2f}s info={info45}")

# Load NGC 7023 center 768x768 & measure FWHM_RGB across iterations/targets
n7023, _ = load_master(MASTERS[6][1])
h, w, _ = n7023.shape
sky70, sig70 = estimate_sky_and_noise(n7023)
lum70, rgb70 = estimate_rgb_psf_fields(n7023, beta_max=10.0)
r0 = n7023[h//2-256:h//2+256, w//2-256:w//2+256].copy()
s0 = sky70[h//2-256:h//2+256, w//2-256:w//2+256].copy()
for iters_t in [(18, 16, 17), (26, 12, 16), (28, 10, 12)]:
    cfg70 = OLAConfig(
        mode="target_psf", target_c=0.80, fwhm_floor=2.02,
        tile=384, overlap=48, pad=24, iterations=14, iters_per_ch=iters_t,
        reg_lambda=1.0 / 900.0, stop_criterion=0.0,
        snr_gate_lo=1.8, snr_gate_hi=4.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
        sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=14.0,
    )
    o70, inf70 = deconvolve_spatial_ola(r0, lum70, cfg70, sky_bg_override=s0, sig_sky_override=sig70, per_channel_fields=rgb70)
    _, rgb70_o = estimate_rgb_psf_fields(o70, beta_max=10.0)
    print(f"NGC7023 iters={iters_t} -> RGB_out={[round(f.fwhm_center,3) for f in rgb70_o]} |dRG|={abs(rgb70_o[0].fwhm_center-rgb70_o[1].fwhm_center):.3f} info={inf70}")

# Load M 33 center 768x768 & measure FWHM_RGB
m33, _ = load_master(MASTERS[7][1])
h, w, _ = m33.shape
sky33, sig33 = estimate_sky_and_noise(m33)
lum33, rgb33 = estimate_rgb_psf_fields(m33, beta_max=10.0)
r33 = m33[h//2-256:h//2+256, w//2-256:w//2+256].copy()
s33 = sky33[h//2-256:h//2+256, w//2-256:w//2+256].copy()
for iters_t in [(21, 16, 22), (28, 11, 26), (32, 10, 28)]:
    cfg33 = OLAConfig(
        mode="target_psf", target_c=0.80, fwhm_floor=2.02,
        tile=384, overlap=48, pad=24, iterations=14, iters_per_ch=iters_t,
        reg_lambda=1.0 / 800.0, stop_criterion=0.0,
        snr_gate_lo=3.8, snr_gate_hi=8.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
        sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=35.0,
    )
    o33, inf33 = deconvolve_spatial_ola(r33, lum33, cfg33, sky_bg_override=s33, sig_sky_override=sig33, per_channel_fields=rgb33)
    _, rgb33_o = estimate_rgb_psf_fields(o33, beta_max=10.0)
    print(f"M33     iters={iters_t} -> RGB_out={[round(f.fwhm_center,3) for f in rgb33_o]} |dRG|={abs(rgb33_o[0].fwhm_center-rgb33_o[1].fwhm_center):.3f} info={inf33}")
