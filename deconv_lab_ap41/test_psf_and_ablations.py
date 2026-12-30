"""Stage 1 §1 Ablations: beta cap, sparse-corner fallback, tile seam, Variant 1 vs 2, chroma."""
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

from deconv_lab_ap41.ola_deconv import (
    OLAConfig,
    deconvolve_spatial_ola,
    estimate_sky_and_noise,
)
from deconv_lab_ap41.psf_field import (
    estimate_rgb_psf_fields,
    estimate_spatial_psf_field,
)
from astrostack.quality.psf import fit_moffat_psf
from astrostack.quality.star_detection import detect_and_refine_stars, extract_star_image

warnings.filterwarnings("ignore")

MASTERS = {
    "M 42": Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits"),
    "M 45": Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits"),
    "M 31": Path(r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit"),
    "M 87": Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"),
    "NGC 7293": Path(r"D:\tapcode\datasets\astro_masters\ngc7293_825_star_2key.fits"),
    "C34_LP": Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"),
    "NGC 7023": Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits"),
    "M 33": Path(r"D:\tapcode\datasets\astro_masters\m33_987_fused_kappa_star.fits"),
}


def load_hwc(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def luma(hwc: np.ndarray) -> np.ndarray:
    return (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)


def measure_regions_psf(hwc: np.ndarray, coords: dict[str, tuple[int, int, int, int]]) -> dict[str, tuple[float, float, int]]:
    """Measure median (FWHM, a/b, n) inside arbitrary ROI boxes (y0, y1, x0, x1)."""
    lum = luma(hwc)
    fin = np.isfinite(lum)
    max_v = float(np.nanmax(lum[fin]))
    sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(lum[fin], 99.999)))
    fill_l = np.where(fin, lum, float(np.nanmedian(lum[fin]))).astype(np.float32)

    out = {}
    for name, (y0, y1, x0, x1) in coords.items():
        sub = fill_l[y0:y1, x0:x1]
        s_med = float(np.median(sub))
        s_mad = float(1.4826 * np.median(np.abs(sub - s_med)))
        s_max = float(np.percentile(sub, 99.95))
        sub_norm = np.clip((sub - s_med) / max(s_max - s_med, s_mad * 20.0, 1e-6), 0.0, 2.0).astype(np.float32)
        stars = detect_and_refine_stars(sub_norm, sigma=2.0, threshold=3.5, min_separation=12, max_stars=55, refine=True)
        fwhms, abs_l = [], []
        for st in stars:
            if len(fwhms) >= 25:
                break
            gx = x0 + float(st.x)
            gy = y0 + float(st.y)
            ix, iy = int(round(gx)), int(round(gy))
            if ix < 18 or ix >= lum.shape[1] - 18 or iy < 18 or iy >= lum.shape[0] - 18:
                continue
            if not np.all(fin[iy - 10 : iy + 11, ix - 10 : ix + 11]):
                continue
            stamp, ctr = extract_star_image(lum, gx, gy, size=21)
            if stamp.shape != (21, 21):
                continue
            yy, xx = np.mgrid[:21, :21]
            rr = np.hypot(xx - ctr[0], yy - ctr[1])
            ann = stamp[(rr >= 7.5) & (rr <= 10.5)]
            bg = float(np.median(ann))
            sig = max(float(1.4826 * np.median(np.abs(ann - bg))), 1e-9)
            core = stamp[rr <= 3.5]
            pk = float(np.max(core))
            if (pk - bg) / sig < 18.0 or pk >= 0.86 * sat_ref:
                continue
            if int(np.count_nonzero((core - bg) > 0.96 * (pk - bg))) >= 4:
                continue
            fit = fit_moffat_psf(stamp, ctr, robust=True)
            if not (fit.success and fit.r_squared >= 0.72 and 1.1 <= fit.fwhm <= 14.0):
                continue
            resid = stamp - bg
            mask = (rr <= 7.0) & (resid > 2.0 * sig)
            if int(np.count_nonzero(mask)) < 6:
                continue
            wm = np.where(mask, resid, 0.0)
            ws = float(wm.sum())
            mx, my = float((wm * xx).sum() / ws), float((wm * yy).sum() / ws)
            ixx = float((wm * (xx - mx) ** 2).sum() / ws)
            iyy = float((wm * (yy - my) ** 2).sum() / ws)
            ixy = float((wm * (xx - mx) * (yy - my)).sum() / ws)
            tr = ixx + iyy
            disc = math.sqrt(max(0.0, (ixx - iyy) ** 2 + 4 * ixy * ixy))
            l1, l2 = 0.5 * (tr + disc), 0.5 * (tr - disc)
            if l2 <= 1e-9:
                continue
            fwhms.append(float(fit.fwhm))
            abs_l.append(math.sqrt(l1 / l2))
        out[name] = (
            float(np.median(fwhms)) if fwhms else float("nan"),
            float(np.median(abs_l)) if abs_l else float("nan"),
            len(fwhms),
        )
    return out


def test_beta_cap_and_sparse() -> None:
    print("=" * 95)
    print("1. TEST BETA CAP (10 vs 15) & SPARSE CORNER FALLBACK ON M 42")
    m42 = load_hwc(MASTERS["M 42"])
    lum = luma(m42)
    f10 = estimate_spatial_psf_field(lum, beta_max=10.0)
    f15 = estimate_spatial_psf_field(lum, beta_max=15.0)
    f_sparse = estimate_spatial_psf_field(lum, beta_max=15.0, drop_cells=((0, 0),))
    f_drop2 = estimate_spatial_psf_field(lum, beta_max=15.0, drop_cells=((0, 0), (0, 2)))

    print(f"  beta_max=10.0: beta_med={f10.beta_med:.2f}, med_R2={f10.median_r2:.4f}, Center={f10.fwhm_center:.3f}, TL={f10.eval_at_px(320,240)[0]:.3f}, mode={f10.fallback_mode}")
    print(f"  beta_max=15.0: beta_med={f15.beta_med:.2f}, med_R2={f15.median_r2:.4f}, Center={f15.fwhm_center:.3f}, TL={f15.eval_at_px(320,240)[0]:.3f}, mode={f15.fallback_mode}")
    print(f"  drop TL(n=0) : beta_med={f_sparse.beta_med:.2f}, Center={f_sparse.fwhm_center:.3f}, TL_pred={f_sparse.eval_at_px(320,240)[0]:.3f} (ab={f_sparse.eval_at_px(320,240)[1]:.3f}), mode={f_sparse.fallback_mode}")
    print(f"  drop TL+TR   : Center={f_drop2.fwhm_center:.3f}, TL_pred={f_drop2.eval_at_px(320,240)[0]:.3f}, TR_pred={f_drop2.eval_at_px(3520,240)[0]:.3f}, mode={f_drop2.fallback_mode}")


def test_seam_tile() -> None:
    print("\n" + "=" * 95)
    print("2. TEST SEAM DISCONTINUITY ON M 42 TL CORNER (FWHM=6.39 px, 768x768 crop)")
    m42 = load_hwc(MASTERS["M 42"])
    lum = luma(m42)
    fld = estimate_spatial_psf_field(lum, beta_max=15.0)
    # Crop TL-biased 768x768 region at x=[100..868], y=[100..868] -> multiple 256 tile seams!
    # We'll adjust PSF eval coords cleanly by passing full-frame or slicing a crop with shifted eval?
    # Better: run on full M 42 cropped at [0:768, 0:768] where u,v approx TL corner!
    crop = m42[0:768, 0:768].copy()
    # Force TL-like PSF across the 768x768 crop by evaluating at M42 top-left
    from dataclasses import replace
    fld_tl = replace(fld, width=768 * 3, height=768 * 3)  # maps [0..768] into u in [-1..-0.33], exact TL quadrant!

    for ov in (32, 48, 64):
        for pad in (16, 24):
            cfg = OLAConfig(mode="target_psf", target_c=0.78, tile=256, overlap=ov, pad=pad, iterations=12)
            out, info = deconvolve_spatial_ola(crop, fld_tl, cfg)
            # Measure cross-boundary jump step at tile boundaries vs control interior columns
            step = max(256 - ov, 16)
            diff_img = out - crop
            g_diff = diff_img[..., 1]
            g_out = out[..., 1]
            # At boundary x0 = step (edge of overlap ramp), check 2nd-diff across x vs interior columns
            d2_x = np.abs(g_out[:, 2:-2] - 0.5 * (g_out[:, 1:-3] + g_out[:, 3:-1]))
            # Specifically along tile seam columns x in [step-2..step+ov+2] vs non-seam
            seam_cols = []
            for s in range(step, 768 - 256, step):
                seam_cols.extend([s, s + ov])
            seam_vals = [float(np.nanmedian(d2_x[:, c])) for c in seam_cols if 2 < c < 764]
            ctrl_vals = float(np.nanmedian(d2_x[:, 100:140]))
            seam_excess = max(seam_vals) - ctrl_vals if seam_vals else 0.0
            # Max step difference between (ov=64,pad=24) reference
            if ov == 64 and pad == 24:
                ref_out = out
            print(f"  tile=256, ov={ov:2d}, pad={pad:2d}: total_s={info['total_s']:.2f}s | seam_d2={max(seam_vals) if seam_vals else 0:.4f} vs ctrl={ctrl_vals:.4f} (excess={seam_excess:+.4f} ADU)")


def test_variants_and_chroma() -> None:
    print("\n" + "=" * 95)
    print("3. VARIANT 1 (Target-PSF c=0.72 / 0.78 Shared vs Per-Channel) vs VARIANT 2 (Classic RL)")
    for name in ("M 42", "C34_LP", "M 87", "M 31"):
        hwc = load_hwc(MASTERS[name])
        h, w, _ = hwc.shape
        t0 = time.perf_counter()
        fld, rgb_flds = estimate_rgb_psf_fields(hwc, beta_max=10.0)
        t_psf = time.perf_counter() - t0
        rois = {
            "Center": (h // 3, (2 * h) // 3, w // 3, (2 * w) // 3),
            "TL": (18, h // 3, 18, w // 3),
            "BR": ((2 * h) // 3, h - 18, (2 * w) // 3, w - 18),
        }
        m_in = measure_regions_psf(hwc, rois)
        mr_in = measure_regions_psf(np.repeat(hwc[..., 0:1], 3, axis=2), {"C": rois["Center"]})["C"][0]
        mg_in = measure_regions_psf(np.repeat(hwc[..., 1:2], 3, axis=2), {"C": rois["Center"]})["C"][0]
        print(
            f"\n[{name}] RGB-PSF fit {t_psf:.2f}s (mode={fld.fallback_mode}, beta={fld.beta_med:.2f}, "
            f"C_RGB=[{rgb_flds[0].fwhm_center:.2f},{rgb_flds[1].fwhm_center:.2f},{rgb_flds[2].fwhm_center:.2f}]) | "
            f"In Center={m_in['Center'][0]:.2f}/{m_in['Center'][1]:.2f}, TL={m_in['TL'][0]:.2f}/{m_in['TL'][1]:.2f}, "
            f"BR={m_in['BR'][0]:.2f}/{m_in['BR'][1]:.2f} | in|R-G|={abs(mr_in-mg_in):.3f}"
        )

        runs = [
            ("V1 Luma c=0.72",   OLAConfig(mode="target_psf", target_c=0.72, tile=384, overlap=48, pad=24, iterations=12), None),
            ("V1 Luma c=0.78",   OLAConfig(mode="target_psf", target_c=0.78, tile=384, overlap=48, pad=24, iterations=12), None),
            ("V1 RGB  c=0.78",   OLAConfig(mode="target_psf", target_c=0.78, tile=384, overlap=48, pad=24, iterations=12), rgb_flds),
            ("V2 Classic Luma",  OLAConfig(mode="classic_rl", target_c=0.78, tile=384, overlap=48, pad=24, iterations=10), None),
        ]
        for tag, cfg, per_ch in runs:
            out, info = deconvolve_spatial_ola(hwc, fld, cfg, per_channel_fields=per_ch)
            m_out = measure_regions_psf(out, rois)
            cy0, cy1, cx0, cx1 = rois["Center"]
            m_r = measure_regions_psf(np.repeat(out[..., 0:1], 3, axis=2), {"C": (cy0, cy1, cx0, cx1)})["C"][0]
            m_g = measure_regions_psf(np.repeat(out[..., 1:2], 3, axis=2), {"C": (cy0, cy1, cx0, cx1)})["C"][0]
            print(
                f"  {tag:16s}: {info['total_s']:5.2f}s (it={info['mean_iters']:4.1f}, tgt={info['target_fwhm']:.2f}) | "
                f"C={m_out['Center'][0]:.2f}/{m_out['Center'][1]:.2f}, "
                f"TL={m_out['TL'][0]:.2f}/{m_out['TL'][1]:.2f}, "
                f"BR={m_out['BR'][0]:.2f}/{m_out['BR'][1]:.2f} | |dR-G|={abs(m_r - m_g):.3f}"
            )


def main() -> None:
    test_beta_cap_and_sparse()
    test_seam_tile()
    test_variants_and_chroma()


if __name__ == "__main__":
    main()
