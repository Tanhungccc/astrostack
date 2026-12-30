"""Stage 0 Diagnostic Audit for AP-42: Trace every finish/stretch stage across 6 real masters."""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from astropy.io import fits

import astrostack.ai.nafnet_starless as ns_mod
import astrostack.ai.spatial_deconv as sd_mod
from astrostack.celestial.catalogs.siril_pack import SirilXpPackCollection
from astrostack.integration.services import (
    ServiceOptions,
    _apply_preflat_2d_array,
    _resolve_siril_astro_path,
    apply_services,
)
from astrostack.postprocess import apply_tiled_background_in_memory
from astrostack.qc.beauty_metrics import measure_master
from astrostack.stretch import auto_ghs_params, auto_ghs_stretch

warnings.filterwarnings("ignore")

LAB_ROOT = Path(r"D:\tapcode\finish_lab_ap42")
WORK_TMP = Path(r"D:\tmp\finish_lab_stage0_work")

MASTERS = [
    ("m42", "M 42", Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits"), 3780.0, None),
    ("m45", "M 45", Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits"), 1600.0, None),
    ("ngc7293", "NGC 7293 (LP)", Path(r"D:\tapcode\datasets\astro_masters\ngc7293_825_star_2key.fits"), 8250.0, {"filters": ["LP"], "band": "narrowband"}),
    ("m87", "M 87", Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"), 3330.0, None),
    ("c34", "C34_LP", Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"), 2730.0, None),
    ("ngc7023", "NGC 7023", Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits"), 16420.0, {"filters": ["IRCUT"], "band": "broadband"}),
]


def to_hwc(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:
        a = np.moveaxis(a, 0, -1)
    return np.ascontiguousarray(a, dtype=np.float32)


def find_crop_box(full_hwc: np.ndarray, sub_hwc: np.ndarray) -> tuple[int, int, int, int]:
    hf, wf, _ = full_hwc.shape
    hs, ws, _ = sub_hwc.shape
    if (hs, ws) == (hf, wf):
        return 0, hf, 0, wf
    fg = np.nan_to_num(full_hwc[..., 1], nan=0.0).astype(np.float32)
    sg = np.nan_to_num(sub_hwc[..., 1], nan=0.0).astype(np.float32)
    s4 = cv2.resize(sg, (max(32, ws // 4), max(32, hs // 4)), interpolation=cv2.INTER_AREA)
    f4 = cv2.resize(fg, (max(32, wf // 4), max(32, hf // 4)), interpolation=cv2.INTER_AREA)
    th, tw = max(16, int(s4.shape[0] * 0.7)), max(16, int(s4.shape[1] * 0.7))
    ty0, tx0 = (s4.shape[0] - th) // 2, (s4.shape[1] - tw) // 2
    _, _, _, ml = cv2.minMaxLoc(cv2.matchTemplate(f4, s4[ty0 : ty0 + th, tx0 : tx0 + tw], cv2.TM_CCOEFF_NORMED))
    ey = max(0, min(hf - hs, (ml[1] - ty0) * 4))
    ex = max(0, min(wf - ws, (ml[0] - tx0) * 4))
    ph, pw = min(240, hs // 2), min(240, ws // 2)
    cy, cx = (hs - ph) // 2, (ws - pw) // 2
    tpl = sg[cy : cy + ph, cx : cx + pw]
    tz = tpl - np.mean(tpl)
    best_s, best_yx = 1e30, (ey, ex)
    for dy in range(max(0, ey - 8), min(hf - hs, ey + 8) + 1):
        for dx in range(max(0, ex - 8), min(wf - ws, ex + 8) + 1):
            c = fg[dy + cy : dy + cy + ph, dx + cx : dx + cx + pw]
            err = float(np.mean(np.abs((c - np.mean(c)) - tz)))
            if err < best_s:
                best_s, best_yx = err, (dy, dx)
    return best_yx[0], best_yx[0] + hs, best_yx[1], best_yx[1] + ws


def rgb_to_lab_chroma_ab(rgb_hwc: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant normalized RGB -> CIE L*, a*, b* on clipped >=0 input."""
    x = np.clip(rgb_hwc / max(scale, 1e-12), 0.0, 1.0).astype(np.float32)
    # Linear to sRGB-like Lab directly via OpenCV expects float32 [0,1] linear RGB if using XYZ or sRGB.
    # For consistent perceptual delta_E & chroma mottle, convert with XYZ matrix (linear RGB):
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = x @ M.T
    xn, yn, zn = 0.95047, 1.0, 1.08883
    def f(t):
        return np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(xyz[..., 0] / xn), f(xyz[..., 1] / yn), f(xyz[..., 2] / zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return L, a, b


def stage_stats(arr_hwc: np.ndarray, name: str, exp_s: float, *, is_01: bool = False) -> dict[str, Any]:
    hwc = np.asarray(arr_hwc, dtype=np.float32)
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    safe = np.where(fin[..., None], hwc, np.nan)
    lum = (0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]).astype(np.float32)

    # Interior dark sky selection (lowest P10..P45 of finite interior pixels)
    y0, y1, x0, x1 = h // 10, (9 * h) // 10, w // 10, (9 * w) // 10
    sub_l = lum[y0:y1, x0:x1]
    sub_fin = np.isfinite(sub_l)
    vals_l = sub_l[sub_fin]
    med_l = float(np.median(vals_l))
    p20_l, p45_l = float(np.percentile(vals_l, 20.0)), float(np.percentile(vals_l, 45.0))
    sky_mask_int = sub_fin & (sub_l <= p45_l)

    sky_med_rgb = [round(float(np.median(safe[y0:y1, x0:x1, c][sky_mask_int])), 6) for c in range(3)]
    # Dynamic span scale so linear vs 0..1 stages compare cleanly
    p999 = float(np.nanpercentile(lum[fin], 99.95))
    dyn = max(p999 - p20_l, 1e-6) if not is_01 else 1.0

    # High-freq 1-3 px pixel noise (1st diff MAD on Green interior)
    g_int = safe[y0:y1, x0:x1, 1]
    dx = np.abs(g_int[:, 1:] - g_int[:, :-1])
    dx_f = dx[np.isfinite(dx)]
    std_hi = 1.4826 * float(np.median(dx_f)) / math.sqrt(2.0)

    # 30-200 px mottle (64x64 superpixel sky blocks in interior P10..P45)
    blk_s = 64
    bh, bw = sub_l.shape[0] // blk_s, sub_l.shape[1] // blk_s
    mottle_lo_lum = 0.0
    mottle_lo_chroma = 0.0
    if bh >= 4 and bw >= 4:
        b_l = sub_l[: bh * blk_s, : bw * blk_s].reshape(bh, blk_s, bw, blk_s).transpose(0, 2, 1, 3).reshape(bh * bw, blk_s * blk_s)
        b_med_l = np.nanmedian(b_l, axis=1)
        q10, q45 = np.nanpercentile(b_med_l, [10.0, 45.0])
        m_bg = np.isfinite(b_med_l) & (b_med_l >= q10) & (b_med_l <= q45)
        if np.count_nonzero(m_bg) >= 6:
            mottle_lo_lum = float(np.std(b_med_l[m_bg]))

        # Chroma mottle: R-G and B-G std normalized by dyn (and Lab a/b std)
        r_blk = safe[y0 : y0 + bh * blk_s, x0 : x0 + bw * blk_s, 0].reshape(bh, blk_s, bw, blk_s).transpose(0, 2, 1, 3).reshape(bh * bw, blk_s * blk_s)
        g_blk = safe[y0 : y0 + bh * blk_s, x0 : x0 + bw * blk_s, 1].reshape(bh, blk_s, bw, blk_s).transpose(0, 2, 1, 3).reshape(bh * bw, blk_s * blk_s)
        b_blk = safe[y0 : y0 + bh * blk_s, x0 : x0 + bw * blk_s, 2].reshape(bh, blk_s, bw, blk_s).transpose(0, 2, 1, 3).reshape(bh * bw, blk_s * blk_s)
        rg_m = np.nanmedian(r_blk - g_blk, axis=1)
        bg_m = np.nanmedian(b_blk - g_blk, axis=1)
        if np.count_nonzero(m_bg) >= 6:
            mottle_lo_chroma = float(math.hypot(np.std(rg_m[m_bg]), np.std(bg_m[m_bg])))

    # Edge chroma strips (top 48 px, bottom 48 px, left 48 px, right 48 px) relative to interior sky_med_rgb
    strip = min(48, h // 10, w // 10)
    def strip_excess(slc_hwc):
        m_f = np.isfinite(slc_hwc).all(axis=2)
        if int(m_f.sum()) < 32:
            return None
        sl = 0.2126 * slc_hwc[..., 0] + 0.7152 * slc_hwc[..., 1] + 0.0722 * slc_hwc[..., 2]
        med_s = [float(np.median(slc_hwc[..., c][m_f & (sl <= np.nanpercentile(sl[m_f], 40.0))])) for c in range(3)]
        d_rgb = [round((med_s[c] - sky_med_rgb[c]) / dyn * 100.0, 4) for c in range(3)]
        chroma_ex = round(max(abs(d_rgb[0] - d_rgb[1]), abs(d_rgb[2] - d_rgb[1])), 4)
        return {"d_rgb_pct_dyn": d_rgb, "chroma_diff_pct": chroma_ex}

    edges = {
        "top48": strip_excess(hwc[:strip, :, :]),
        "bot48": strip_excess(hwc[h - strip :, :, :]),
        "left48": strip_excess(hwc[:, :strip, :]),
        "right48": strip_excess(hwc[:, w - strip :, :]),
    }

    # Beauty metrics gradient + delta_e_sky (skip expensive full FWHM on intermediate linear traces except key ones)
    ceil = 1.0 if is_01 or float(np.nanmax(safe[fin])) <= 5.0 else 65535.0
    bm = measure_master(np.nan_to_num(hwc, nan=np.nan), exposure_s=exp_s, ceiling=ceil, star_positions=[])

    # Nebula color check: pixels above sky + 4 * std_hi and below p99.5 (bright emission/reflection excluding star peaks)
    thr_neb = med_l + 4.0 * max(std_hi, 1e-6)
    neb_mask = fin & (lum > thr_neb) & (lum < p999 * 0.6)
    neb_rgb = [round(float(np.median(hwc[..., c][neb_mask])) - sky_med_rgb[c], 5) for c in range(3)] if int(neb_mask.sum()) >= 50 else None
    neb_rg_bg = (
        [round(neb_rgb[0] / max(neb_rgb[1], 1e-9), 3), round(neb_rgb[2] / max(neb_rgb[1], 1e-9), 3)]
        if (neb_rgb is not None and neb_rgb[1] > 1e-9)
        else None
    )

    out = {
        "stage": name,
        "shape": list(hwc.shape),
        "nan_pct": round(100.0 * float(np.mean(~fin)), 4),
        "sky_med_rgb": sky_med_rgb,
        "sky_std_hi_norm_pct": round(100.0 * std_hi / dyn, 5),
        "mottle_lo_lum_norm_pct": round(100.0 * mottle_lo_lum / dyn, 5),
        "mottle_lo_chroma_norm_pct": round(100.0 * mottle_lo_chroma / dyn, 5),
        "delta_e_sky": round(float(bm.delta_e_sky), 4) if np.isfinite(bm.delta_e_sky) else None,
        "bg_gradient_pct": round(float(bm.bg_gradient_pct), 4) if np.isfinite(bm.bg_gradient_pct) else None,
        "edges": edges,
        "neb_excess_rgb": neb_rgb,
        "neb_rg_bg": neb_rg_bg,
    }
    if is_01:
        black_lt_001 = round(100.0 * float(np.mean((lum[fin] < 0.01))), 4)
        black_zero = round(100.0 * float(np.mean((lum[fin] <= 1e-4))), 4)
        clip99 = round(100.0 * float(np.mean(np.max(hwc[fin], axis=1) >= 0.99)), 5)
        out.update({
            "bg_p20_01": round(p20_l, 5),
            "bg_med_01": round(med_l, 5),
            "black_lt_001_pct": black_lt_001,
            "black_zero_pct": black_zero,
            "clip99_pct": clip99,
        })
    return out


class StageRecorder:
    def __init__(self, exp_s: float) -> None:
        self.exp_s = exp_s
        self.records: list[dict[str, Any]] = []
        self.snapshots: dict[str, np.ndarray] = {}

    def stage(self, name: str, arr: np.ndarray, note: str = "") -> None:
        hwc = to_hwc(arr)
        rec = stage_stats(hwc, name, self.exp_s, is_01=False)
        rec["note"] = note
        self.records.append(rec)
        if name in ("background_extract", "denoise", "guided", "finish"):
            self.snapshots[name] = hwc


def check_l1x_catalog() -> dict[str, Any]:
    xp_dir = Path(r"D:\tapcode\AstroStack\data\catalogs\siril")
    col = SirilXpPackCollection(xp_dir)
    info = {
        "xp_dir": str(xp_dir),
        "chunks_present": sorted([int(p.stem.split("_")[-1]) for p in xp_dir.glob("siril_cat1_healpix8_xpsamp_*.dat")]),
        "astro_monolith_exists": (xp_dir / "siril_cat_healpix8_astro.dat").is_file(),
        "targets": {},
    }
    coords = {
        "m42": (83.755, -5.489, 2.05),
        "c34": (311.586, 30.693, 1.27),
        "m87": (187.634, 12.230, 1.96),
        "m45": (56.750, 24.117, 1.50),
        "ngc7293": (337.411, -20.837, 1.50),
    }
    for k, (ra, dec, rad) in coords.items():
        try:
            d = col.cone_search_decoded(ra, dec, rad, mag_limit=15.0)
            info["targets"][k] = {"ra": ra, "dec": dec, "n_rows": 0 if d is None else int(d["ra"].size)}
        except Exception as e:
            info["targets"][k] = {"ra": ra, "dec": dec, "error": str(e)}
    return info


def main() -> None:
    LAB_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(WORK_TMP, ignore_errors=True)
    WORK_TMP.mkdir(parents=True, exist_ok=True)

    diag = {"l1x_catalog": check_l1x_catalog(), "masters": []}
    print("L1x chunks present:", diag["l1x_catalog"]["chunks_present"], flush=True)
    print("L1x target probe:", diag["l1x_catalog"]["targets"], flush=True)

    for key, label, src_path, exp_s, reg_info in MASTERS:
        print(f"\n=== Stage 0 Audit: {label} ({src_path.name}) ===", flush=True)
        rdir = WORK_TMP / key
        rdir.mkdir(parents=True, exist_ok=True)
        work_fits = rdir / src_path.name
        shutil.copyfile(src_path, work_fits)

        with fits.open(src_path, memmap=False) as hdul:
            raw_full = to_hwc(hdul[0].data)
            raw_hdr = hdul[0].header.copy()

        rec = StageRecorder(exp_s)
        rec.records.append(stage_stats(raw_full, "raw_uncropped", exp_s))

        # Capture intermediate NAFNet/AP41/AutoGHS parameters cleanly
        extra_captures: dict[str, Any] = {}
        orig_deep = ns_mod.stretch_starless_deep
        orig_sep = ns_mod.NAFNetStarlessSeparator.separate_dual_range

        def obs_deep(sl_scnr, anchor_p, **kw):
            dr = orig_deep(sl_scnr, anchor_p, **kw)
            extra_captures["anchor_params"] = {
                "sky_med": round(float(anchor_p.sky_med), 5),
                "sky_sig": round(float(anchor_p.sky_sig), 5),
                "lo": round(float(anchor_p.lo), 5),
                "hi": round(float(anchor_p.hi), 5),
                "d1": round(float(anchor_p.d1), 4),
                "b1": round(float(anchor_p.b1), 4),
                "sp1": round(float(anchor_p.sp1), 6),
                "gamma": round(float(anchor_p.gamma), 4),
                "hp": round(float(anchor_p.hp), 4),
                "core_snr": round(float(anchor_p.core_snr), 2),
                "dr_hi": round(float(anchor_p.dr_hi), 2),
                "high_snr_damp": round(float(anchor_p.high_snr_damp), 4),
            }
            extra_captures["deep_params"] = {
                "b0": round(float(dr.b0), 5),
                "sig_sky": round(float(dr.sig_sky), 5),
                "sig_mottle": round(float(dr.sig_mottle), 5),
                "sig_eff": round(float(dr.sig_eff), 5),
                "snr_faint": round(float(dr.snr_faint), 2),
                "delta_d": round(float(dr.delta_d), 4),
                "delta_d_local": round(float(dr.delta_d_local), 4),
                "final_d1": round(float(dr.params.d1), 4),
                "sigma_out": round(float(dr.sigma_out), 5),
            }
            extra_captures["sl_deep_01"] = dr.image
            return dr

        def obs_sep(self, *a, **kw):
            res = orig_sep(self, *a, **kw)
            extra_captures["sl_lin"] = to_hwc(res.starless_lin)
            extra_captures["st_lin"] = to_hwc(res.stars_lin)
            extra_captures["recomposed_01"] = to_hwc(res.recomposed_01)
            extra_captures["starless_01"] = to_hwc(res.starless_01)
            return res

        ns_mod.stretch_starless_deep = obs_deep
        ns_mod.NAFNetStarlessSeparator.separate_dual_range = obs_sep
        try:
            svc_res = apply_services(
                work_fits,
                ServiceOptions(
                    auto_finish=True,
                    scene_regime_auto=True,
                    spatial_deconv=True,
                    spatial_deconv_use_gpu=True,
                    nafnet_use_gpu=True,
                    export_format="png",
                    scene_regime_info=reg_info,
                ),
                stage_trace=rec,
            )
        finally:
            ns_mod.stretch_starless_deep = orig_deep
            ns_mod.NAFNetStarlessSeparator.separate_dual_range = orig_sep

        # Also inspect exact raw_cropped BEFORE Flat2D/BE by matching finish_path bbox on raw_full
        with fits.open(svc_res.finish_path, memmap=False) as fhd:
            fin_hwc = to_hwc(fhd[0].data)
            fin_hdr = fhd[0].header.copy()
        y0c, y1c, x0c, x1c = find_crop_box(raw_full, fin_hwc)
        raw_cropped = raw_full[y0c:y1c, x0c:x1c]
        raw_cropped_stat = stage_stats(raw_cropped, "raw_cropped", exp_s)
        # Apply preflat only on raw_cropped to separate preflat vs BE(tiled)
        import logging as _logging
        preflat_chw, preflat_ok = _apply_preflat_2d_array(np.moveaxis(raw_cropped, -1, 0), _logging.getLogger("diag_stage0"))
        preflat_stat = stage_stats(to_hwc(preflat_chw), "after_preflat2d", exp_s) if preflat_ok else None

        # Anchor GHS on raw_cropped vs finish for M87 / NAFNet comparison
        p_raw_ghs = auto_ghs_params(raw_cropped, snr_adaptive=True)
        p_fin_ghs = auto_ghs_params(fin_hwc, snr_adaptive=True)

        # Final PNG loaded back in [0, 1]
        from PIL import Image
        png_arr = np.asarray(Image.open(svc_res.export_paths[0]))
        final_01 = (png_arr.astype(np.float32) / 65535.0) if png_arr.dtype == np.uint16 else (png_arr.astype(np.float32) / 255.0)
        final_stat = stage_stats(final_01, "final_exported_01", exp_s, is_01=True)

        # Measure bright star halo/purple check on M45 (brightest star core & skirt RGB ratios)
        m45_halo = None
        if key == "m45":
            # Measure around brightest non-border star inside final_01 and finish
            lum_r = 0.2126 * raw_cropped[..., 0] + 0.7152 * raw_cropped[..., 1] + 0.0722 * raw_cropped[..., 2]
            ch, cw = lum_r.shape
            mask_c = np.zeros_like(lum_r, dtype=bool)
            mask_c[ch // 8 : (7 * ch) // 8, cw // 8 : (7 * cw) // 8] = True
            py, px = np.unravel_index(int(np.argmax(np.where(mask_c, lum_r, 0.0))), lum_r.shape)
            yy, xx = np.ogrid[:ch, :cw]
            rr = np.hypot(xx - px, yy - py)
            skirt = (rr >= 8.0) & (rr <= 20.0)
            core = (rr <= 4.0)
            m45_halo = {}
            for st_name, arr_s in [("raw_cropped", raw_cropped), ("fin_hwc", fin_hwc), ("final_01", final_01)]:
                sky_m = [float(np.median(arr_s[..., c])) for c in range(3)]
                sk_rgb = [round(float(np.median(arr_s[..., c][skirt])) - sky_m[c], 5) for c in range(3)]
                cr_rgb = [round(float(np.median(arr_s[..., c][core])) - sky_m[c], 5) for c in range(3)]
                sk_rg_bg = [round(sk_rgb[0] / max(sk_rgb[1], 1e-9), 3), round(sk_rgb[2] / max(sk_rgb[1], 1e-9), 3)]
                m45_halo[st_name] = {"skirt_excess": sk_rgb, "skirt_rg_bg": sk_rg_bg, "core_excess": cr_rgb}

        hdr_audit = {
            "raw_shape": list(raw_full.shape),
            "crop_box": [y0c, y1c, x0c, x1c],
            "crop_margins_px": {"top": y0c, "bot": raw_full.shape[0] - y1c, "left": x0c, "right": raw_full.shape[1] - x1c},
            "FINCHAIN": str(fin_hdr.get("FINCHAIN", "")),
            "WBMETH": str(fin_hdr.get("WBMETH", "")),
            "PREFLAT": bool(fin_hdr.get("PREFLAT", False)),
            "FINPED": fin_hdr.get("FINPED"),
            "AUTOCROP": str(fin_hdr.get("AUTOCROP", "")),
            "FILTER_raw": str(raw_hdr.get("FILTER", "")),
            "WCS_raw": bool("CTYPE1" in raw_hdr),
            "AP40": svc_res.scene_classification.get("scene_class") if svc_res.scene_classification else None,
            "AP41": (svc_res.spatial_deconv or {}).get("ap41_mode"),
        }
        all_stages = [rec.records[0], raw_cropped_stat]
        if preflat_stat is not None:
            all_stages.append(preflat_stat)
        all_stages.extend(rec.records[1:])
        if "recomposed_01" in extra_captures:
            all_stages.append(stage_stats(extra_captures["starless_01"], "starless_deep_01", exp_s, is_01=True))
            all_stages.append(stage_stats(extra_captures["recomposed_01"], "recomposed_01", exp_s, is_01=True))
        all_stages.append(final_stat)

        row = {
            "key": key,
            "label": label,
            "headers": hdr_audit,
            "ghs_raw_vs_fin": {
                "raw_sky_sig": round(float(p_raw_ghs.sky_sig), 5),
                "raw_d1": round(float(p_raw_ghs.d1), 3),
                "fin_sky_sig": round(float(p_fin_ghs.sky_sig), 5),
                "fin_d1": round(float(p_fin_ghs.d1), 3),
                "fin_high_snr_damp": round(float(p_fin_ghs.high_snr_damp), 3),
                "fin_gamma": round(float(p_fin_ghs.gamma), 3),
            },
            "nafnet_deep": extra_captures.get("anchor_params"),
            "nafnet_deep_details": extra_captures.get("deep_params"),
            "m45_halo": m45_halo,
            "stages": all_stages,
        }
        diag["masters"].append(row)
        print(f"  Crop margins (T/B/L/R): {hdr_audit['crop_margins_px']} | FINCHAIN={hdr_audit['FINCHAIN']} | WBMETH={hdr_audit['WBMETH']}", flush=True)
        print(f"  GHS sky_sig raw={p_raw_ghs.sky_sig:.3f} (d1={p_raw_ghs.d1:.2f}) -> fin={p_fin_ghs.sky_sig:.3f} (d1={p_fin_ghs.d1:.2f}, damp={p_fin_ghs.high_snr_damp:.2f})", flush=True)
        print(f"  Final01: bg_med={final_stat['bg_med_01']}, black<0.01={final_stat['black_lt_001_pct']}%, clip99={final_stat['clip99_pct']}%, dE={final_stat['delta_e_sky']}, bot48_chroma={final_stat['edges']['bot48']}", flush=True)

        shutil.rmtree(rdir, ignore_errors=True)

    shutil.rmtree(WORK_TMP, ignore_errors=True)
    out_json = LAB_ROOT / "stage0_diagnostic.json"
    tmp_json = LAB_ROOT / "stage0_diagnostic.json.tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    os.replace(tmp_json, out_json)
    print(f"\nDONE Stage 0! Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
