"""AP-41.1 Step 1 Diagnostic:
1. Exact per-channel R/G/B radial profiles (r = 0..10 px) + Moffat wing deviation
   on the 3 visual culprit stars:
   (a) M 87 BL bright star
   (b) M 45 moat_boost_check central bright star
   (c) C34_LP moat_boost_check middle star in the 3-star line
2. Exact (R, G, B) FWHM_in, beta_in, FWHM_out breakdown for M 45, NGC 7023, C34_LP.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator
from astrostack.quality.psf import fit_moffat_psf
from astrostack.quality.star_detection import detect_and_refine_stars, extract_star_image

from deconv_lab_ap41.ap41_pipeline import run_ap41_lab_pipeline
from deconv_lab_ap41.ola_deconv import estimate_sky_and_noise
from deconv_lab_ap41.psf_field import estimate_rgb_psf_fields, synthesize_anisotropic_moffat

warnings.filterwarnings("ignore")

MODEL_PATH = Path(r"D:\tapcode\AstroStack\src\astrostack\models\nafnet_starless_v3c.onnx")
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


def luma(hwc: np.ndarray) -> np.ndarray:
    return (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)


def radial_profile_rgb(
    hwc_in: np.ndarray,
    hwc_out: np.ndarray,
    cx: float,
    cy: float,
    sky_2d: np.ndarray,
    sig_sky: np.ndarray,
    psf_model_eval: tuple[float, float, float, float],
) -> None:
    """Print radial profile (r = 0..9.5 px) in sky-subtracted ADU and wing mismatch vs Moffat."""
    ix, iy = int(round(cx)), int(round(cy))
    hb = 12
    sub_in = hwc_in[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1].astype(np.float64) - sky_2d[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]
    sub_out = hwc_out[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1].astype(np.float64) - sky_2d[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]

    yy, xx = np.mgrid[-hb : hb + 1, -hb : hb + 1]
    # Sub-pixel centroid on G input
    g_core = np.maximum(sub_in[..., 1], 0.0)
    m_c = (xx * xx + yy * yy) <= 9.0
    dx_c = float(np.sum(xx[m_c] * g_core[m_c]) / max(np.sum(g_core[m_c]), 1e-9))
    dy_c = float(np.sum(yy[m_c] * g_core[m_c]) / max(np.sum(g_core[m_c]), 1e-9))
    rr = np.hypot(xx - dx_c, yy - dy_c)

    f_loc, ab_loc, th_loc, beta_loc = psf_model_eval
    ker = synthesize_anisotropic_moffat(f_loc, ab_loc, th_loc, beta_loc, size=25).astype(np.float64)
    # Scale Moffat kernel to match integrated flux inside r<=6 px of G channel
    flux_g = float(np.sum(sub_in[..., 1][rr <= 6.5]))
    ker_scaled = ker * flux_g

    print(f"  Star @(x={cx:.1f}, y={cy:.1f}) | raw_peak_RGB={[round(float(np.max(hwc_in[iy-3:iy+4, ix-3:ix+4, c])),1) for c in range(3)]} | PSF_eval=(FWHM={f_loc:.2f}, ab={ab_loc:.2f}, beta={beta_loc:.2f})")
    print(f"  {'r_px':>5s} | {'IN_R':>8s} {'IN_G':>8s} {'IN_B':>8s} | {'OUT_R':>8s} {'OUT_G':>8s} {'OUT_B':>8s} | {'Mof_G':>8s} {'Wing_Err%':>9s} | {'C_diff(B-R)_out':>14s}")
    edges = np.arange(0.0, 10.5, 1.0)
    for r0, r1 in zip(edges[:-1], edges[1:]):
        rm = (rr >= r0) & (rr < r1)
        if not np.any(rm):
            continue
        in_rgb = [float(np.mean(sub_in[..., c][rm])) for c in range(3)]
        out_rgb = [float(np.mean(sub_out[..., c][rm])) for c in range(3)]
        mof_g = float(np.mean(ker_scaled[rm]))
        w_err = 100.0 * (in_rgb[1] - mof_g) / max(abs(in_rgb[1]), 1.0)
        cb_diff = out_rgb[2] - out_rgb[0]
        print(
            f"  {0.5*(r0+r1):5.1f} | {in_rgb[0]:8.1f} {in_rgb[1]:8.1f} {in_rgb[2]:8.1f} | "
            f"{out_rgb[0]:8.1f} {out_rgb[1]:8.1f} {out_rgb[2]:8.1f} | {mof_g:8.1f} {w_err:+8.1f}% | {cb_diff:+14.1f}"
        )


def locate_3_culprits(sep: NAFNetStarlessSeparator) -> None:
    # 1. M 87 BL bright star (as shown in ap41_m87_5panel.png BL crop + moat_boost_check M87 center star)
    m87 = load_hwc(PATHS["M 87"])
    res_m87 = run_ap41_lab_pipeline(m87, filt="IRCUT", nafnet_sep=sep)
    sky_m87, sig_m87 = estimate_sky_and_noise(m87)
    h, w, _ = m87.shape
    # Locate brightest star in BL crop box used by save_5panel_png AND brightest star from moat_boost_check
    pad_y = 340 // 2 + max(48, int(0.06 * h))
    pad_x = 340 // 2 + max(48, int(0.06 * w))
    bl_cy, bl_cx = h - pad_y, pad_x
    bl_box = m87[bl_cy - 170 : bl_cy + 170, bl_cx - 170 : bl_cx + 170, 1]
    by_s, bx_s = np.unravel_index(int(np.argmax(bl_box)), bl_box.shape)
    m87_bl_xy = (bl_cx - 170 + bx_s, bl_cy - 170 + by_s)

    cand_m87 = sorted(res_m87.lum_field.samples, key=lambda s: s.snr, reverse=True)
    m87_moat_xy = next((int(round(s.x)), int(round(s.y))) for s in cand_m87 if 180 < s.x < w - 180 and 180 < s.y < h - 180)

    print("=" * 105)
    print("CULPRIT (a1): M 87 BL bright star (from ap41_m87_5panel BL crop)")
    radial_profile_rgb(m87, res_m87.lin_deconv, m87_bl_xy[0], m87_bl_xy[1], sky_m87, sig_m87, res_m87.lum_field.eval_at_px(*m87_bl_xy))
    print("\nCULPRIT (a2): M 87 moat_boost_check central star")
    radial_profile_rgb(m87, res_m87.lin_deconv, m87_moat_xy[0], m87_moat_xy[1], sky_m87, sig_m87, res_m87.lum_field.eval_at_px(*m87_moat_xy))

    # 2. M 45 moat_boost_check central star
    m45 = load_hwc(PATHS["M 45"])
    res_m45 = run_ap41_lab_pipeline(m45, filt="IRCUT", nafnet_sep=sep)
    sky_m45, sig_m45 = estimate_sky_and_noise(m45)
    h45, w45, _ = m45.shape
    cand_m45 = sorted(res_m45.lum_field.samples, key=lambda s: s.snr, reverse=True)
    m45_xy = next((int(round(s.x)), int(round(s.y))) for s in cand_m45 if 180 < s.x < w45 - 180 and 180 < s.y < h45 - 180)
    print("\n" + "=" * 105)
    print("CULPRIT (b): M 45 moat_boost_check central star")
    radial_profile_rgb(m45, res_m45.lin_deconv, m45_xy[0], m45_xy[1], sky_m45, sig_m45, res_m45.lum_field.eval_at_px(*m45_xy))

    # 3. C34_LP moat_boost_check central star (middle of 3-in-a-row stars)
    c34 = load_hwc(PATHS["C34_LP"])
    res_c34 = run_ap41_lab_pipeline(c34, filt="LP", nafnet_sep=sep)
    sky_c34, sig_c34 = estimate_sky_and_noise(c34)
    hc, wc, _ = c34.shape
    cand_c34 = sorted(res_c34.lum_field.samples, key=lambda s: s.snr, reverse=True)
    c34_xy = next((int(round(s.x)), int(round(s.y))) for s in cand_c34 if 180 < s.x < wc - 180 and 180 < s.y < hc - 180)
    print("\n" + "=" * 105)
    print("CULPRIT (c): C34_LP moat_boost_check central star (middle of 3-star cluster)")
    radial_profile_rgb(c34, res_c34.lin_deconv, c34_xy[0], c34_xy[1], sky_c34, sig_c34, res_c34.lum_field.eval_at_px(*c34_xy))

    # 4. RGB FWHM/beta breakdown on M 45, NGC 7023, C34_LP
    print("\n" + "=" * 105)
    print("RGB FWHM / BETA BREAKDOWN ON M 45, NGC 7023, C34_LP")
    ngc = load_hwc(PATHS["NGC 7023"])
    res_ngc = run_ap41_lab_pipeline(ngc, filt="IRCUT", nafnet_sep=sep)

    for nm, img_in, res_obj in [("M 45", m45, res_m45), ("NGC 7023", ngc, res_ngc), ("C34_LP", c34, res_c34)]:
        _, rgb_in = res_obj.lum_field, res_obj.rgb_fields
        _, rgb_out = estimate_rgb_psf_fields(res_obj.lin_deconv, beta_max=10.0)
        print(
            f"  {nm:8s} | IN : FWHM_C=[R={rgb_in[0].fwhm_center:.2f}, G={rgb_in[1].fwhm_center:.2f}, B={rgb_in[2].fwhm_center:.2f}] "
            f"beta=[R={rgb_in[0].beta_med:.2f}, G={rgb_in[1].beta_med:.2f}, B={rgb_in[2].beta_med:.2f}] | "
            f"OUT: FWHM_C=[R={rgb_out[0].fwhm_center:.2f}, G={rgb_out[1].fwhm_center:.2f}, B={rgb_out[2].fwhm_center:.2f}] "
            f"beta=[R={rgb_out[0].beta_med:.2f}, G={rgb_out[1].beta_med:.2f}, B={rgb_out[2].beta_med:.2f}] | "
            f"|R-G|_out={abs(rgb_out[0].fwhm_center - rgb_out[1].fwhm_center):.3f} px"
        )


def main() -> None:
    sep = NAFNetStarlessSeparator(model_path=MODEL_PATH, use_gpu=True, use_tf32=0)
    locate_3_culprits(sep)


if __name__ == "__main__":
    main()
