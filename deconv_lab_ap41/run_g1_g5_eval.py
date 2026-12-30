"""AP-41 Stage 1 — Full G1-G5 Evaluation Suite & 5 Inspection PNG Generator."""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import median_filter
from scipy.signal import fftconvolve

from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator
from astrostack.celestial.calib.psf_photometry import (
    PSFPhotParams,
    forced_aperture_plane_photometry,
    forced_psf_photometry,
)
from astrostack.quality.psf import fit_moffat_psf
from astrostack.quality.star_detection import detect_and_refine_stars, extract_star_image

from deconv_lab_ap41.ap41_pipeline import AP41LabResult, run_ap41_lab_pipeline
from deconv_lab_ap41.ola_deconv import OLAConfig, build_tile_kernel, estimate_sky_and_noise
from deconv_lab_ap41.psf_field import _measure_2nd_moment_shape, estimate_rgb_psf_fields, synthesize_anisotropic_moffat

warnings.filterwarnings("ignore")

OUT_DIR = Path(r"D:\tapcode\deconv_lab_ap41\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path(r"D:\tapcode\AstroStack\src\astrostack\models\nafnet_starless_v3c.onnx")

MASTERS: list[tuple[str, Path]] = [
    ("M 42", Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits")),
    ("M 45", Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits")),
    ("M 31", Path(r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit")),
    ("M 87", Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits")),
    ("NGC 7293", Path(r"D:\tapcode\datasets\astro_masters\ngc7293_825_star_2key.fits")),
    ("C34_LP", Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits")),
    ("NGC 7023", Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits")),
    ("M 33", Path(r"D:\tapcode\datasets\astro_masters\m33_987_fused_kappa_star.fits")),
]


def load_master(path: Path) -> tuple[np.ndarray, dict]:
    with fits.open(path, memmap=False) as hdul:
        hdr = dict(hdul[0].header)
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(arr, dtype=np.float32), hdr


def luma_of(hwc: np.ndarray) -> np.ndarray:
    return (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)


def measure_3x3_grid(hwc: np.ndarray) -> dict:
    """Measure Center, 4 Corners (TL/TR/BL/BR), CornersMean, min_cell_FWHM on 3x3 grid."""
    lum = luma_of(hwc).astype(np.float64)
    h, w = lum.shape
    fin = np.isfinite(lum)
    max_v = float(np.nanmax(lum[fin]))
    sat_ref = (0.95 * max_v if max_v >= 40000.0 else 65535.0) if max_v > 100.0 else max(1.0, float(np.nanpercentile(lum[fin], 99.999)))
    fill_l = np.where(fin, lum, float(np.nanmedian(lum[fin]))).astype(np.float32)
    margin = 18

    cells = {}
    for r in range(3):
        y0, y1 = max(margin, (r * h) // 3), min(h - margin, ((r + 1) * h) // 3)
        for c in range(3):
            x0, x1 = max(margin, (c * w) // 3), min(w - margin, ((c + 1) * w) // 3)
            sub = fill_l[y0:y1, x0:x1]
            sm = float(np.median(sub))
            smad = float(1.4826 * np.median(np.abs(sub - sm)))
            smax = float(np.percentile(sub, 99.95))
            sn = np.clip((sub - sm) / max(smax - sm, smad * 20.0, 1e-6), 0.0, 2.0).astype(np.float32)
            stars = detect_and_refine_stars(sn, sigma=2.0, threshold=3.5, min_separation=12, max_stars=60, refine=True)
            fwhms, abs_l = [], []
            for st in stars:
                if len(fwhms) >= 25:
                    break
                gx, gy = x0 + float(st.x), y0 + float(st.y)
                ix, iy = int(round(gx)), int(round(gy))
                if ix < margin or ix >= w - margin or iy < margin or iy >= h - margin:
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
                if (pk - bg) / sig < 18.0 or pk >= 0.85 * sat_ref:
                    continue
                if int(np.count_nonzero((core - bg) > 0.96 * (pk - bg))) >= 4:
                    continue
                blend = stamp[(rr >= 5.5) & (rr <= 9.0)]
                if float(np.percentile(blend, 95) - bg) > 0.28 * (pk - bg):
                    continue
                fit = fit_moffat_psf(stamp, ctr, robust=True)
                if not (fit.success and fit.r_squared >= 0.72 and 1.1 <= fit.fwhm <= 14.0):
                    continue
                ok_s, ab, _, _, _ = _measure_2nd_moment_shape(stamp, ctr, bg, sig)
                if ok_s:
                    fwhms.append(float(fit.fwhm))
                    abs_l.append(float(ab))
            if fwhms:
                cells[(r, c)] = (float(np.median(fwhms)), float(np.median(abs_l)), len(fwhms))
            else:
                cells[(r, c)] = (float("nan"), float("nan"), 0)

    corners_k = [(0, 0), (0, 2), (2, 0), (2, 2)]
    valid_f = [cells[k][0] for k in cells if np.isfinite(cells[k][0])]
    cf = [cells[k][0] for k in corners_k if np.isfinite(cells[k][0])]
    cab = [cells[k][1] for k in corners_k if np.isfinite(cells[k][1])]
    return {
        "cells": cells,
        "center_fwhm": cells[(1, 1)][0],
        "center_ab": cells[(1, 1)][1],
        "corners_fwhm_mean": float(np.mean(cf)) if cf else float("nan"),
        "corners_ab_mean": float(np.mean(cab)) if cab else float("nan"),
        "min_cell_fwhm": float(np.min(valid_f)) if valid_f else float("nan"),
    }


def eval_g1_dark_moat(lin_in: np.ndarray, lin_out: np.ndarray, fwhm_ref: float, sky_sig_g: float) -> dict:
    """Measure ring min wrt local clean sky around Top-25 isolated bright stars."""
    g_in = lin_in[..., 1].astype(np.float64)
    g_out = lin_out[..., 1].astype(np.float64)
    fin = np.isfinite(g_in) & np.isfinite(g_out)
    sky_g = float(np.nanmedian(g_in[fin]))
    p999 = float(np.nanpercentile(g_in[fin], 99.95))
    gn = np.clip((np.nan_to_num(g_in, nan=sky_g) - sky_g) / max(p999 - sky_g, 1e-6), 0.0, 2.0).astype(np.float32)
    stars = detect_and_refine_stars(gn, sigma=2.0, threshold=4.0, min_separation=18, max_stars=120, refine=True)

    r0 = max(5.0, 2.0 * (fwhm_ref if np.isfinite(fwhm_ref) else 3.0))
    r1 = max(12.0, 4.8 * (fwhm_ref if np.isfinite(fwhm_ref) else 3.0))
    hb = int(math.ceil(r1)) + 5
    yy, xx = np.mgrid[-hb : hb + 1, -hb : hb + 1]
    rr = np.hypot(xx, yy)
    rmask = (rr >= r0) & (rr <= r1)
    fmask = (rr >= r1 + 1.0) & (rr <= hb)

    candidates = []
    h, w = g_in.shape
    for st in stars:
        ix, iy = int(round(st.x)), int(round(st.y))
        if ix < hb or ix >= w - hb or iy < hb or iy >= h - hb:
            continue
        p_i = g_in[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]
        if not np.all(np.isfinite(p_i)):
            continue
        far = p_i[fmask]
        bg = float(np.median(far))
        fsig = float(1.4826 * np.median(np.abs(far - bg)))
        pk = float(np.max(p_i[rr <= 4.0]))
        # Clean isolated ring check: ignore heavy nebula gradients or neighbor stars
        if fsig > 3.5 * sky_sig_g or float(np.max(far) - bg) > 12.0 * sky_sig_g:
            continue
        candidates.append((pk - bg, ix, iy))

    candidates.sort(reverse=True)
    # Fallback if nebula dense (e.g. M42): relax far gradient guard slightly
    if len(candidates) < 6:
        for st in stars:
            ix, iy = int(round(st.x)), int(round(st.y))
            if ix < hb or ix >= w - hb or iy < hb or iy >= h - hb:
                continue
            p_i = g_in[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]
            if not np.all(np.isfinite(p_i)):
                continue
            far = p_i[fmask]
            bg = float(np.median(far))
            pk = float(np.max(p_i[rr <= 4.0]))
            if (pk - bg) / max(sky_sig_g, 1e-9) >= 25.0:
                candidates.append((pk - bg, ix, iy))
        candidates.sort(reverse=True)

    in_sigs, out_sigs = [], []
    for _, ix, iy in candidates[:25]:
        p_i = g_in[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]
        p_o = g_out[iy - hb : iy + hb + 1, ix - hb : ix + hb + 1]
        bg_i = float(np.median(p_i[fmask]))
        bg_o = float(np.median(p_o[fmask]))
        in_sigs.append(float((np.min(p_i[rmask]) - bg_i) / max(sky_sig_g, 1e-9)))
        out_sigs.append(float((np.min(p_o[rmask]) - bg_o) / max(sky_sig_g, 1e-9)))

    if not out_sigs:
        return {"n": 0, "worst": 0.0, "p10": 0.0, "delta_worst": 0.0}
    return {
        "n": len(out_sigs),
        "in_worst": round(float(min(in_sigs)), 2),
        "worst": round(float(min(out_sigs)), 2),
        "p10": round(float(np.percentile(out_sigs, 10)), 2),
        "med": round(float(np.median(out_sigs)), 2),
        "delta_worst": round(float(min(out_sigs) - min(in_sigs)), 2),
    }


def eval_g2_fwd_sky_seam(res: AP41LabResult) -> dict:
    """Measure Forward-Consistency RMSE/sig_sky, 5-zone sky_std delta%, and tile seam ADU."""
    lin_in = res.lin_baseline
    lin_out = res.lin_deconv
    h, w, _ = lin_in.shape
    fin = np.isfinite(lin_in).all(axis=2) & np.isfinite(lin_out).all(axis=2)
    sky_2d, sig_in = estimate_sky_and_noise(lin_in)
    sig_lum = float(0.2126 * sig_in[0] + 0.7152 * sig_in[1] + 0.0722 * sig_in[2])

    # 1. Forward consistency on 3x3 cells using actual relative transfer kernel K_rel(Target->Meas):
    # Split transparently into fwd_RMSE_active (outside saturation/bright-shoulder protection)
    # and fwd_RMSE_all (all signal >= 3*sigma).
    g_in = np.where(fin, luma_of(lin_in), 0.0)
    g_out = np.where(fin, luma_of(lin_out), 0.0)
    max_v = float(np.nanmax(lin_in[fin]))
    sat_ref = (0.95 * max_v if max_v >= 40000.0 else 65535.0) if max_v > 100.0 else max(1.0, float(np.nanpercentile(lin_in[fin], 99.999)))
    raw_sat = np.max(np.nan_to_num(lin_in, nan=0.0), axis=2) >= 0.82 * sat_ref
    sat_prot = cv2.dilate(raw_sat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0 if np.any(raw_sat) else raw_sat
    sky_lum = 0.2126 * sky_2d[..., 0] + 0.7152 * sky_2d[..., 1] + 0.0722 * sky_2d[..., 2]
    sig_mask = (g_in - sky_lum) >= 3.0 * sig_lum

    fwd_cfg = OLAConfig(mode="target_psf", target_c=0.80, fwhm_floor=2.02)
    g_fld = res.rgb_fields[1]
    shared_tgt = max(float(fwd_cfg.fwhm_floor), float(fwd_cfg.target_c) * float(g_fld.fwhm_center))
    sq_act, sq_all = [], []
    for r in range(3):
        y0, y1 = (r * h) // 3, ((r + 1) * h) // 3
        for c in range(3):
            x0, x1 = (c * w) // 3, ((c + 1) * w) // 3
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            k_rel, _, _ = build_tile_kernel(res.lum_field, cx, cy, fwd_cfg, fwhm_target_override=shared_tgt)
            sub_o = g_out[y0:y1, x0:x1]
            sub_i = g_in[y0:y1, x0:x1]
            reconv = fftconvolve(sub_o, k_rel, mode="same")
            m_all = fin[y0:y1, x0:x1] & sig_mask[y0:y1, x0:x1]
            m_all[:16, :] = m_all[-16:, :] = m_all[:, :16] = m_all[:, -16:] = False
            m_act = m_all & (~sat_prot[y0:y1, x0:x1]) & (sub_i < 0.75 * sat_ref)
            if np.count_nonzero(m_all) >= 50:
                sq_all.append(np.mean((reconv[m_all] - sub_i[m_all]) ** 2))
            if np.count_nonzero(m_act) >= 50:
                sq_act.append(np.mean((reconv[m_act] - sub_i[m_act]) ** 2))
    fwd_rmse_all = math.sqrt(float(np.mean(sq_all))) / max(sig_lum, 1e-9) if sq_all else 0.0
    fwd_rmse_act = math.sqrt(float(np.mean(sq_act))) / max(sig_lum, 1e-9) if sq_act else 0.0

    # 2. 5-zone sky_std delta% (Center + 4 corners)
    zones = {
        "C": (h // 3, (2 * h) // 3, w // 3, (2 * w) // 3),
        "TL": (18, h // 3, 18, w // 3),
        "TR": (18, h // 3, (2 * w) // 3, w - 18),
        "BL": ((2 * h) // 3, h - 18, 18, w // 3),
        "BR": ((2 * h) // 3, h - 18, (2 * w) // 3, w - 18),
    }
    sky_deltas = {}
    for zname, (y0, y1, x0, x1) in zones.items():
        zi = g_in[y0:y1:2, x0:x1:2]
        zo = g_out[y0:y1:2, x0:x1:2]
        di = np.abs(zi[:, 1:] - zi[:, :-1])
        do = np.abs(zo[:, 1:] - zo[:, :-1])
        si = max(1.4826 * float(np.median(di)) / 1.4142135, 1e-9)
        so = max(1.4826 * float(np.median(do)) / 1.4142135, 1e-9)
        sky_deltas[zname] = round(100.0 * (so - si) / si, 2)

    # 3. Seam step excess at tile=384, overlap=48 (step=336), comparing seam column vs +-6 px neighbor
    g_d = lin_out[..., 1] - lin_in[..., 1]
    d2_x = np.abs(g_d[:, 2:-2] - 0.5 * (g_d[:, 1:-3] + g_d[:, 3:-1]))
    seam_cols = [c for s in range(336, w - 384, 336) for c in (s, s + 48) if 12 < c < w - 12]
    excess_list = []
    for c in seam_cols:
        s_v = float(np.nanmedian(d2_x[:, c]))
        n_v = 0.5 * (float(np.nanmedian(d2_x[:, c - 6])) + float(np.nanmedian(d2_x[:, c + 6])))
        excess_list.append(s_v - n_v)
    seam_excess = round(max(excess_list, default=0.0), 5)

    return {
        "fwd_rmse_active": round(fwd_rmse_act, 3),
        "fwd_rmse_all": round(fwd_rmse_all, 3),
        "sky_deltas_pct": sky_deltas,
        "max_abs_sky_delta_pct": round(max(abs(v) for v in sky_deltas.values()), 2),
        "seam_excess_adu": seam_excess,
    }


def eval_g4_core_and_pcc(name: str, res: AP41LabResult) -> dict:
    """Measure galaxy/nebula core flux retention, clip99, |dFWHM_RG|, and PCC star color drift."""
    lin_in = res.lin_baseline
    lin_out = res.lin_deconv
    h, w, _ = lin_in.shape
    fin = np.isfinite(lin_in).all(axis=2) & np.isfinite(lin_out).all(axis=2)
    sky_2d, _ = estimate_sky_and_noise(lin_in)
    sky_l = 0.2126 * sky_2d[..., 0] + 0.7152 * sky_2d[..., 1] + 0.0722 * sky_2d[..., 2]
    rel_in = np.maximum(np.nan_to_num(luma_of(lin_in), nan=0.0) - sky_l, 0.0)
    rel_out = np.maximum(np.nan_to_num(luma_of(lin_out), nan=0.0) - sky_l, 0.0)

    # Locate core peak inside interior 12%..88% (avoids Alt-Az border ramps on M87/M33)
    sm_full = median_filter(cv2.resize(rel_in, (w // 4, h // 4), interpolation=cv2.INTER_AREA), size=9)
    sh, sw = sm_full.shape
    my0, my1, mx0, mx1 = max(1, int(0.12 * sh)), min(sh - 1, int(0.88 * sh)), max(1, int(0.12 * sw)), min(sw - 1, int(0.88 * sw))
    sub_sm = sm_full[my0:my1, mx0:mx1]
    py_s, px_s = np.unravel_index(int(np.argmax(sub_sm)), sub_sm.shape)
    cy, cx = (my0 + py_s) * 4, (mx0 + px_s) * 4
    yy, xx = np.ogrid[:h, :w]
    rad = 55.0 if h > 1500 else 35.0
    cmask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
    cmask &= fin
    flux_in = float(np.sum(rel_in[cmask]))
    flux_out = float(np.sum(rel_out[cmask]))
    core_ret = flux_out / max(flux_in, 1e-9)

    # Center |FWHM_R - FWHM_G| measured on matched clean unsaturated stars (not nebula knots!)
    _, rgb_out = estimate_rgb_psf_fields(lin_out, beta_max=10.0)
    f_r_out, f_g_out, f_b_out = rgb_out[0].fwhm_center, rgb_out[1].fwhm_center, rgb_out[2].fwhm_center
    dfwhm_rg = abs(f_r_out - f_g_out) if (f_r_out > 0 and f_g_out > 0) else 0.0

    # PCC forced aperture-plane photometry color drift (flux-invariant aperture r_ap >= 2.5*FWHM_max_RGB)
    xs_p = np.array([s.x for s in res.lum_field.samples[:40]], dtype=np.float64)
    ys_p = np.array([s.y for s in res.lum_field.samples[:40]], dtype=np.float64)
    pcc_mag_rg, pcc_mag_bg = 0.0, 0.0
    if len(xs_p) >= 6:
        max_fwhm_c = max(float(f.fwhm_corners_mean) for f in res.rgb_fields)
        sig_px = max(1.5, max_fwhm_c * 0.65)  # ensures r_ap = 3*sig_px covers ~2*FWHM total flux
        pp = PSFPhotParams(psf_sigma_px=sig_px, half_box=max(25, int(math.ceil(3.0 * sig_px + 9))))
        max_v = float(np.nanmax(lin_in[fin]))
        sat_t = 0.85 * (0.95 * max_v if max_v >= 40000.0 else 65535.0) if max_v > 100.0 else 0.85 * float(np.nanpercentile(lin_in[fin], 99.999))
        ph_in = forced_aperture_plane_photometry(np.nan_to_num(lin_in - sky_2d, nan=0.0), xs_p, ys_p, params=pp, saturation_threshold=sat_t)
        ph_out = forced_aperture_plane_photometry(np.nan_to_num(lin_out - sky_2d, nan=0.0), xs_p, ys_p, params=pp, saturation_threshold=sat_t)
        fi, fo = ph_in.fluxes, ph_out.fluxes
        ok = np.all(np.isfinite(fi) & (fi > 0) & np.isfinite(fo) & (fo > 0), axis=1)
        if np.count_nonzero(ok) >= 4:
            rg_in = -2.5 * np.log10(fi[ok, 0] / fi[ok, 1])
            rg_out = -2.5 * np.log10(fo[ok, 0] / fo[ok, 1])
            bg_in = -2.5 * np.log10(fi[ok, 2] / fi[ok, 1])
            bg_out = -2.5 * np.log10(fo[ok, 2] / fo[ok, 1])
            pcc_mag_rg = float(np.median(np.abs(rg_out - rg_in)))
            pcc_mag_bg = float(np.median(np.abs(bg_out - bg_in)))

    clip99_base = 100.0 * float(np.mean(np.nan_to_num(res.disp_baseline, nan=0.0) >= 0.99))
    clip99_dec = 100.0 * float(np.mean(np.nan_to_num(res.disp_deconv, nan=0.0) >= 0.99))
    max_u16 = float(np.nanmax(lin_out[fin]))

    return {
        "core_ret": round(core_ret, 4),
        "fwhm_rgb_out": [round(float(f_r_out), 2), round(float(f_g_out), 2), round(float(f_b_out), 2)],
        "dfwhm_rg": round(dfwhm_rg, 3),
        "pcc_drift_mag": round(max(pcc_mag_rg, pcc_mag_bg), 4),
        "clip99_base_pct": round(clip99_base, 5),
        "clip99_dec_pct": round(clip99_dec, 5),
        "max_u16": round(max_u16, 1),
    }


def eval_ring_and_chroma_gate(lin_in: np.ndarray, lin_out: np.ndarray) -> dict:
    """Automated Ring Index & Core Chroma Shift check on unsaturated medium-bright stars [10k..52k ADU]."""
    h, w, _ = lin_in.shape
    sky_2d, sig_sky = estimate_sky_and_noise(lin_in)
    fin = np.isfinite(lin_in).all(axis=2) & np.isfinite(lin_out).all(axis=2)
    max_v = float(np.nanmax(lin_in[fin]))
    sat_ref = (0.95 * max_v if max_v >= 40000.0 else 65535.0) if max_v > 100.0 else 1.0
    if max_v <= 100.0:
        return {"n_med_bright": 0, "ring_idx_max": 0.0, "n_ringing": 0, "core_chroma_med_mag": 0.0}

    lum_in = luma_of(lin_in)
    sm_l = np.clip((np.nan_to_num(lum_in, nan=0.0) - np.median(sky_2d)) / max(max_v, 1.0), 0.0, 1.0).astype(np.float32)
    stars = detect_and_refine_stars(sm_l, sigma=2.0, threshold=5.0, min_separation=18, max_stars=150, refine=True)

    cands = []
    for st in stars:
        ix, iy = int(round(st.x)), int(round(st.y))
        if ix < 16 or ix >= w - 16 or iy < 16 or iy >= h - 16:
            continue
        p_raw = lin_in[iy - 4 : iy + 5, ix - 4 : ix + 5]
        if not np.all(np.isfinite(p_raw)):
            continue
        pk = float(np.max(p_raw))
        if 10000.0 <= pk <= min(52000.0, 0.84 * sat_ref):
            cands.append((pk, ix, iy))
    cands.sort(reverse=True)

    yy, xx = np.mgrid[-10:11, -10:11]
    rr = np.hypot(xx, yy)
    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    cm = rr <= 1.5

    ring_vals, chroma_vals = [], []
    for _, ix, iy in cands[:20]:
        sub_i = lin_in[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        sub_o = lin_out[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        # Skip blended neighbors (excess peak in annulus r in [6,9])
        if float(np.percentile(sub_i[(rr >= 6.0) & (rr <= 9.0), 1], 95)) > 0.25 * float(np.max(sub_i[..., 1])):
            continue
        star_ring = 0.0
        for ch in range(3):
            prof = [float(np.mean(sub_o[..., ch][(rr >= e0) & (rr < e1)])) for e0, e1 in zip(edges[:-1], edges[1:])]
            run_min = prof[1]
            mb = 0.0
            for v in prof[2:7]:
                if v < run_min:
                    run_min = v
                else:
                    mb = max(mb, v - run_min)
            star_ring = max(star_ring, mb / max(float(sig_sky[ch]), 1e-6))
        ring_vals.append(star_ring)

        fi = [max(float(np.sum(sub_i[..., c][cm])), 1e-3) for c in range(3)]
        fo = [max(float(np.sum(sub_o[..., c][cm])), 1e-3) for c in range(3)]
        d_rg = abs(-2.5 * math.log10((fo[0] / fo[1]) / (fi[0] / fi[1])))
        d_bg = abs(-2.5 * math.log10((fo[2] / fo[1]) / (fi[2] / fi[1])))
        chroma_vals.append(max(d_rg, d_bg))

    if not ring_vals:
        return {"n_med_bright": 0, "ring_idx_max": 0.0, "ring_idx_p90": 0.0, "n_ringing": 0, "core_chroma_med_mag": 0.0}
    return {
        "n_med_bright": len(ring_vals),
        "ring_idx_max": round(float(max(ring_vals)), 2),
        "ring_idx_p90": round(float(np.percentile(ring_vals, 90)), 2),
        "n_ringing": int(sum(1 for v in ring_vals if v > 1.0)),
        "core_chroma_med_mag": round(float(np.median(chroma_vals)), 3),
    }


def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return (np.clip(np.nan_to_num(arr01, nan=0.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _crop_center(img_u8: np.ndarray, cy: int, cx: int, sz: int = 360) -> np.ndarray:
    h, w, _ = img_u8.shape
    hs = sz // 2
    y0 = max(0, min(h - sz, cy - hs))
    x0 = max(0, min(w - sz, cx - hs))
    return img_u8[y0 : y0 + sz, x0 : x0 + sz]


def _annotate_tile(arr_u8: np.ndarray, title: str, color=(0, 255, 160)) -> Image.Image:
    im = Image.fromarray(arr_u8)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 8 * len(title) + 14, 24], fill=(10, 10, 14))
    d.text((8, 7), title, fill=color)
    return im


def save_5panel_png(
    name: str,
    res: AP41LabResult,
    m_in: dict,
    m_out: dict,
    out_path: Path,
    *,
    center_xy: tuple[int, int] | None = None,
) -> None:
    """5-region 100% crop comparison: Row1=Before (Center,TL,TR,BL,BR), Row2=After (same 5 + FWHM & a/b)."""
    b8 = _to_u8(res.disp_baseline)
    a8 = _to_u8(res.disp_deconv)
    h, w, _ = b8.shape
    sz = 340 if h > 1500 else 260
    if center_xy is None:
        center_xy = (w // 2, h // 2)
    # Inset corners 8% from frame border to stay cleanly inside Alt-Az overlap margins
    pad_y = sz // 2 + max(48, int(0.06 * h))
    pad_x = sz // 2 + max(48, int(0.06 * w))
    pts = {
        "Center": (center_xy[1], center_xy[0]),
        "TL": (pad_y, pad_x),
        "TR": (pad_y, w - pad_x),
        "BL": (h - pad_y, pad_x),
        "BR": (h - pad_y, w - pad_x),
    }
    cell_map = {"Center": (1, 1), "TL": (0, 0), "TR": (0, 2), "BL": (2, 0), "BR": (2, 2)}

    canvas = Image.new("RGB", (sz * 5 + 16, sz * 2 + 44), (16, 18, 22))
    drw = ImageDraw.Draw(canvas)
    drw.text((10, 8), f"{name} [{res.scene_class} | {res.ap41_mode}] — Top: Before | Bottom: After AP-41", fill=(235, 240, 255))

    for col, rname in enumerate(["Center", "TL", "TR", "BL", "BR"]):
        cy, cx = pts[rname]
        ck = cell_map[rname]
        fi, abi, _ = m_in["cells"][ck]
        fo, abo, _ = m_out["cells"][ck]
        t_in = _annotate_tile(_crop_center(b8, cy, cx, sz), f"IN {rname}: {fi:.2f}px / ab {abi:.2f}", (255, 210, 120))
        t_out = _annotate_tile(_crop_center(a8, cy, cx, sz), f"AP41 {rname}: {fo:.2f}px / ab {abo:.2f}", (100, 255, 170))
        canvas.paste(t_in, (col * (sz + 4), 32))
        canvas.paste(t_out, (col * (sz + 4), 32 + sz + 8))

    canvas.save(out_path, compress_level=3)


def save_moat_boost_png(results: dict[str, AP41LabResult], out_path: Path) -> None:
    """Top row: 100% isolated star normal stretch (M45, C34_LP, M87). Bottom: +3x sky background boost!"""
    targets = ["M 45", "C34_LP", "M 87"]
    sz = 260
    panels_top = []
    panels_bot = []

    for name in targets:
        res = results[name]
        # Find one clean bright unsaturated star in outer/mid region
        lum_in = luma_of(res.lin_baseline)
        h, w = lum_in.shape
        fin = np.isfinite(lum_in)
        sky_2d, sig = estimate_sky_and_noise(res.lin_baseline)
        sig_g = float(sig[1])
        sky_g = float(np.median(sky_2d[..., 1]))

        # Pick a bright isolated star from samples
        cand = sorted(res.lum_field.samples, key=lambda s: s.snr, reverse=True)
        sx, sy = w // 2, h // 2
        for s in cand:
            if 180 < s.x < w - 180 and 180 < s.y < h - 180:
                sx, sy = int(round(s.x)), int(round(s.y))
                break

        hs = sz // 2
        b_u8 = _to_u8(res.disp_baseline)[sy - hs : sy + hs, sx - hs : sx + hs]
        a_u8 = _to_u8(res.disp_deconv)[sy - hs : sy + hs, sx - hs : sx + hs]
        panels_top.append(_annotate_tile(b_u8, f"{name} IN 100%", (255, 210, 120)))
        panels_top.append(_annotate_tile(a_u8, f"{name} AP41 100%", (100, 255, 170)))

        # Bottom row: +3x extreme sky contrast stretch around local sky (sky - 4*sig .. sky + 12*sig -> [0, 1])!
        lin_b = res.lin_baseline[sy - hs : sy + hs, sx - hs : sx + hs] - sky_2d[sy - hs : sy + hs, sx - hs : sx + hs]
        lin_a = res.lin_deconv[sy - hs : sy + hs, sx - hs : sx + hs] - sky_2d[sy - hs : sy + hs, sx - hs : sx + hs]
        lo, hi = -4.0 * sig_g, 14.0 * sig_g
        bb = (np.clip((lin_b - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
        aa = (np.clip((lin_a - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
        panels_bot.append(_annotate_tile(bb, f"{name} IN +3x sky(-4..+14s)", (255, 190, 120)))
        panels_bot.append(_annotate_tile(aa, f"{name} AP41 +3x sky(0 moat)", (100, 255, 170)))

    canvas = Image.new("RGB", (sz * 6 + 24, sz * 2 + 44), (16, 18, 22))
    drw = ImageDraw.Draw(canvas)
    drw.text((10, 8), "G1 Dark-Moat & Seam Boost Check — Top: Normal 100% | Bottom: Sky Contrast +3x (-4..+14 sigma)", fill=(235, 240, 255))
    for i in range(6):
        canvas.paste(panels_top[i], (i * (sz + 4), 32))
        canvas.paste(panels_bot[i], (i * (sz + 4), 32 + sz + 8))
    canvas.save(out_path, compress_level=3)


def main() -> None:
    print("AP-41 Stage 1 — Full G1-G5 Evaluation across 8 Real Masters")
    print("=" * 105)
    sep = NAFNetStarlessSeparator(model_path=MODEL_PATH, use_gpu=True, use_tf32=0)
    print(f"Loaded NAFNet v3c.1 on device={sep.device}")

    all_reports = {}
    saved_results: dict[str, AP41LabResult] = {}
    saved_grids: dict[str, tuple[dict, dict]] = {}

    FALLBACK_FILTS = {"NGC 7293": "LP", "NGC 7023": "IRCUT", "M 33": "IRCUT"}
    for name, path in MASTERS:
        hwc, hdr = load_master(path)
        filt = str(hdr.get("FILTER") or FALLBACK_FILTS.get(name, ""))
        t0 = time.perf_counter()
        res = run_ap41_lab_pipeline(hwc, filt=filt, nafnet_sep=sep)
        wall_tot = time.perf_counter() - t0

        m_in = measure_3x3_grid(res.lin_baseline)
        m_out = measure_3x3_grid(res.lin_deconv) if "SKIP" not in res.ap41_mode else m_in

        if "SKIP" in res.ap41_mode:
            bit_id = bool(np.array_equal(np.nan_to_num(res.lin_baseline), np.nan_to_num(res.lin_deconv)))
            print(f"\n[{name}] ({hwc.shape[1]}x{hwc.shape[0]}, filt={filt or 'N/A'}) -> scene={res.scene_class} | MODE={res.ap41_mode} | bit_identical={bit_id}")
            print(f"  PSF: Center={m_in['center_fwhm']:.2f}/{m_in['center_ab']:.2f}, CornersMean={m_in['corners_fwhm_mean']:.2f}/{m_in['corners_ab_mean']:.2f} | G4 check:")
            g4 = eval_g4_core_and_pcc(name, res)
            print(f"  G4={g4} | timings={res.timings}")
            all_reports[name] = {"scene": res.scene_class, "mode": res.ap41_mode, "bit_identical": bit_id, "m_in": m_in, "g4": g4, "timings": res.timings}
            continue

        _, sig_in = estimate_sky_and_noise(res.lin_baseline)
        g1 = eval_g1_dark_moat(res.lin_baseline, res.lin_deconv, m_in["center_fwhm"], float(sig_in[1]))
        g2 = eval_g2_fwd_sky_seam(res)
        g4 = eval_g4_core_and_pcc(name, res)
        ring_gate = eval_ring_and_chroma_gate(res.lin_baseline, res.lin_deconv)

        ab_in_c = m_in["corners_ab_mean"]
        ab_out_c = m_out["corners_ab_mean"]
        ab_red_pct = 100.0 * (ab_in_c - ab_out_c) / max(ab_in_c - 1.0, 1e-6)
        spread_in = abs(m_in["corners_fwhm_mean"] - m_in["center_fwhm"])
        spread_out = abs(m_out["corners_fwhm_mean"] - m_out["center_fwhm"])
        spread_red_pct = 100.0 * (spread_in - spread_out) / max(spread_in, 1e-6)

        print(f"\n[{name}] ({hwc.shape[1]}x{hwc.shape[0]}, filt={filt or 'N/A'}) -> scene={res.scene_class} | MODE={res.ap41_mode} | beta={res.lum_field.beta_med:.2f} | psf_mode={res.lum_field.fallback_mode}")
        print(f"  G1 Moat (n={g1['n']}): worst={g1['worst']:+.2f}σ (in={g1.get('in_worst',0):+.2f}σ), p10={g1['p10']:+.2f}σ, dWorst={g1['delta_worst']:+.2f}σ")
        print(f"  G1b RingIndex(10k-52k, n={ring_gate['n_med_bright']}): max={ring_gate['ring_idx_max']:.2f}σ, p90={ring_gate['ring_idx_p90']:.2f}σ, n_ring(>1σ)={ring_gate['n_ringing']} | core_chroma_med={ring_gate['core_chroma_med_mag']:.3f}m")
        print(f"  G2 Fwd+Sky+Seam: fwd_active={g2['fwd_rmse_active']:.3f}σ, fwd_all={g2['fwd_rmse_all']:.3f}σ | max|dSkyStd|={g2['max_abs_sky_delta_pct']:.2f}% {g2['sky_deltas_pct']} | seam_excess={g2['seam_excess_adu']:+.5f} ADU")
        print(
            f"  G3 PSF 3x3: Center {m_in['center_fwhm']:.2f}/{m_in['center_ab']:.2f} -> {m_out['center_fwhm']:.2f}/{m_out['center_ab']:.2f} | "
            f"CornersMean {m_in['corners_fwhm_mean']:.2f}/{ab_in_c:.2f} -> {m_out['corners_fwhm_mean']:.2f}/{ab_out_c:.2f} "
            f"(ab_red={ab_red_pct:+.1f}%, spread_red={spread_red_pct:+.1f}%) | min_cell_FWHM={m_out['min_cell_fwhm']:.2f} px"
        )
        print(f"  G4 Core+PCC+RG: core_ret={g4['core_ret']:.4f} | pcc_drift={g4['pcc_drift_mag']:.4f} mag | FWHM_RGB={g4['fwhm_rgb_out']} | |dFWHM_RG|={g4['dfwhm_rg']:.3f} px | clip99: {g4['clip99_base_pct']:.4f}%->{g4['clip99_dec_pct']:.4f}% | max_u16={g4['max_u16']:.1f}")
        print(f"  G5 Timings: {res.timings} (eval_wall={wall_tot:.2f}s)")

        if name in ("M 42", "C34_LP", "M 87", "M 45"):
            saved_results[name] = res
            saved_grids[name] = (m_in, m_out)

        all_reports[name] = {
            "scene": res.scene_class, "mode": res.ap41_mode,
            "g1": g1, "ring_gate": ring_gate, "g2": g2,
            "g3": {
                "center_in": m_in["center_fwhm"], "center_out": m_out["center_fwhm"],
                "corners_fwhm_in": m_in["corners_fwhm_mean"], "corners_fwhm_out": m_out["corners_fwhm_mean"],
                "corners_ab_in": ab_in_c, "corners_ab_out": ab_out_c,
                "ab_red_pct": round(ab_red_pct, 1), "spread_red_pct": round(spread_red_pct, 1),
                "min_cell_fwhm": m_out["min_cell_fwhm"],
            },
            "g4": g4, "timings": res.timings,
        }

    # Explicit UNCERTAIN SKIP bit-identical check on M 45
    m45_hwc, m45_hdr = load_master(MASTERS[1][1])
    res_unc = run_ap41_lab_pipeline(m45_hwc, filt="LP", nafnet_sep=sep, force_scene_class="UNCERTAIN")
    unc_diff = float(np.nanmax(np.abs(np.nan_to_num(res_unc.lin_deconv) - np.nan_to_num(res_unc.lin_baseline))))
    print(f"\n[UNCERTAIN Guard Test on M 45] mode={res_unc.ap41_mode}, max|delta|={unc_diff:.6f} ADU")

    # Export 5 required lossless inspection PNGs
    print("\nExporting 5 inspection PNGs to D:\\tapcode\\deconv_lab_ap41\\outputs\\ ...")
    # Find core xy for M42 Trapezium & M87 galaxy center cleanly
    def find_core_xy(hwc_a):
        from scipy.ndimage import median_filter

        h, w, _ = hwc_a.shape
        lum_a = np.nan_to_num(luma_of(hwc_a), nan=0.0)
        sm = median_filter(cv2.resize(lum_a, (w // 4, h // 4), interpolation=cv2.INTER_AREA), size=11)
        sh, sw = sm.shape
        my0, my1, mx0, mx1 = max(1, int(0.15 * sh)), min(sh - 1, int(0.85 * sh)), max(1, int(0.15 * sw)), min(sw - 1, int(0.85 * sw))
        py, px = np.unravel_index(int(np.argmax(sm[my0:my1, mx0:mx1])), sm[my0:my1, mx0:mx1].shape)
        return (int((mx0 + px) * 4), int((my0 + py) * 4))

    save_5panel_png("M 42", saved_results["M 42"], *saved_grids["M 42"], OUT_DIR / "ap41_m42_5panel.png", center_xy=find_core_xy(saved_results["M 42"].lin_baseline))
    save_5panel_png("C34_LP", saved_results["C34_LP"], *saved_grids["C34_LP"], OUT_DIR / "ap41_c34_5panel.png")
    save_5panel_png("M 87", saved_results["M 87"], *saved_grids["M 87"], OUT_DIR / "ap41_m87_5panel.png", center_xy=find_core_xy(saved_results["M 87"].lin_baseline))
    save_5panel_png("M 45", saved_results["M 45"], *saved_grids["M 45"], OUT_DIR / "ap41_m45_5panel.png")
    save_moat_boost_png(saved_results, OUT_DIR / "ap41_moat_boost_check.png")

    def _json_safe(obj):
        if isinstance(obj, dict):
            return {str(k): _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        return obj

    (OUT_DIR / "g1_g5_report.json").write_text(
        json.dumps(_json_safe(all_reports), indent=2, default=str), encoding="utf-8"
    )
    print("DONE. Saved g1_g5_report.json and 5 PNGs.")


if __name__ == "__main__":
    main()
