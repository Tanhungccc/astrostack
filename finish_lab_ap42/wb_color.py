"""White-balance cascade, color-preservation audit, and linear star-fringe cleanup."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from astrostack.errors import StackError
from sky_mask import robust_med_mad

log = logging.getLogger("finish_lab_v2")
_WB_NON_FATAL = (StackError, ValueError, RuntimeError, OSError, LookupError, ImportError, ArithmeticError, TypeError)


def _stellar_locus_regression_gains(
    rg_vals: np.ndarray,
    bg_vals: np.ndarray,
) -> tuple[float, float, str] | None:
    """Estimate instrumental WB gains via Stellar Locus Regression (High et al. 2009, AJ 138, 110)."""
    if rg_vals.size < 18 or bg_vals.size < 18:
        return None
    from siril_catalog_wb import planck_srgb_ratios

    t_grid = np.linspace(3400.0, 12000.0, 65, dtype=np.float64)
    rg_ref, bg_ref = planck_srgb_ratios(t_grid)
    locus = np.column_stack([np.log(np.maximum(rg_ref, 1e-4)), np.log(np.maximum(bg_ref, 1e-4))])

    u_obs = np.log(np.maximum(rg_vals.astype(np.float64), 1e-4))
    v_obs = np.log(np.maximum(bg_vals.astype(np.float64), 1e-4))
    pts = np.column_stack([u_obs, v_obs])

    # Initialize at trimmed median center of star population
    u_sort, v_sort = np.sort(u_obs), np.sort(v_obs)
    k0, k1 = max(0, len(u_obs) // 5), max(len(u_obs) // 5 + 1, len(u_obs) - len(u_obs) // 5)
    du_med = float(np.median(u_sort[k0:k1]))
    dv_med = float(np.median(v_sort[k0:k1]))
    shift = np.array([du_med, dv_med], dtype=np.float64)

    # Color spread along locus decides how strongly the Planck bend can lock tangential drift
    diag_proj = u_obs - v_obs
    spread = float(np.percentile(diag_proj, 85.0) - np.percentile(diag_proj, 15.0))
    lam_anchor = 0.45 if spread >= 0.30 else 0.72

    for _ in range(10):
        shifted = pts - shift[None, :]
        diff = shifted[:, None, :] - locus[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        idx_min = np.argmin(dist2, axis=1)
        nearest = locus[idx_min]
        res = shifted - nearest
        d_norm = np.sqrt(np.sum(res * res, axis=1))
        _, d_mad = robust_med_mad(d_norm)
        huber_w = np.minimum(1.0, (2.0 * max(d_mad, 0.04)) / np.maximum(d_norm, 1e-6))
        target_shift = np.sum(huber_w[:, None] * (pts - nearest), axis=0) / max(float(np.sum(huber_w)), 1e-6)
        shift = (1.0 - lam_anchor) * target_shift + lam_anchor * np.array([du_med, dv_med])

    g_r = float(np.clip(np.exp(-shift[0]), 0.65, 1.35))
    g_b = float(np.clip(np.exp(-shift[1]), 0.65, 2.12))
    return g_r, g_b, "SLR-LOCUS-WB"


def robust_star_ensemble_wb(rgb_ped0_hwc: np.ndarray, is_lp: bool = False) -> tuple[np.ndarray, tuple[float, float, float], int]:
    """Fallback white balance on pedestal-zeroed linear RGB using SLR + trimmed star ensemble."""
    from astrostack.quality.star_detection import detect_and_refine_stars

    hwc = np.asarray(rgb_ped0_hwc, dtype=np.float32)
    fin = np.isfinite(hwc).all(axis=2)
    h, w, _ = hwc.shape
    lum = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)
    l_med, l_sig = robust_med_mad(lum[fin])
    l_max = float(np.nanmax(lum[fin])) if fin.any() else 1.0
    sn = np.clip(
        (lum - l_med) / max(float(np.percentile(lum[fin], 99.9)) - l_med if fin.any() else 1.0, l_sig * 20.0, 1e-6),
        0.0,
        2.0,
    ).astype(np.float32)
    stars = detect_and_refine_stars(sn, sigma=2.0, threshold=4.0, min_separation=14, max_stars=300, refine=True)

    rg_list: list[float] = []
    bg_list: list[float] = []
    sat_lim = 0.75 * l_max if l_max > 5000.0 else 0.75
    yy, xx = np.mgrid[:25, :25]
    rr = np.hypot(xx - 12.0, yy - 12.0)
    ann = (rr >= 8.5) & (rr <= 12.0)
    ap = rr <= 4.5
    for st in stars:
        ix, iy = int(round(st.x)), int(round(st.y))
        if ix < 16 or ix >= w - 16 or iy < 16 or iy >= h - 16:
            continue
        if not np.all(fin[iy - 12 : iy + 13, ix - 12 : ix + 13]):
            continue
        patch = hwc[iy - 12 : iy + 13, ix - 12 : ix + 13, :]
        if float(np.max(patch[..., 1][ap])) >= sat_lim:
            continue
        bg = [float(np.median(patch[..., c][ann])) for c in range(3)]
        flux = [float(np.sum(patch[..., c][ap] - bg[c])) for c in range(3)]
        if flux[1] <= 12.0 * l_sig or flux[0] <= 0 or flux[2] <= 0:
            continue
        rg, bg_v = flux[0] / flux[1], flux[2] / flux[1]
        if 0.35 <= rg <= 2.5 and 0.35 <= bg_v <= 2.5:
            rg_list.append(rg)
            bg_list.append(bg_v)

    if len(rg_list) < 5:
        return hwc, (1.0, 1.0, 1.0), 0
    rg_arr = np.sort(np.asarray(rg_list))
    bg_arr = np.sort(np.asarray(bg_list))
    k0 = max(0, len(rg_arr) // 5)
    k1 = max(k0 + 1, len(rg_arr) - k0)
    g_r = float(np.clip(1.0 / float(np.median(rg_arr[k0:k1])), 0.65, 1.35))
    g_b = float(np.clip(1.0 / float(np.median(bg_arr[k0:k1])), 0.65, 2.12))
    slr_res = None if is_lp else _stellar_locus_regression_gains(np.asarray(rg_list), np.asarray(bg_list))
    if slr_res is not None:
        log.info("SLR locus WB vs trimmed-med: (%.4f, %.4f) vs (%.4f, %.4f)", slr_res[0], slr_res[1], g_r, g_b)
        if slr_res[1] >= 1.85:
            r_cap = 1.15
            r_floor = 1.13
            g_b_use = min(slr_res[1], 1.78)
        else:
            r_cap = 1.035
            r_floor = 0.76
            g_b_use = slr_res[1]
        g_r, g_b = max(min(slr_res[0], r_cap), r_floor), g_b_use
    if is_lp:
        g_r = float(np.clip(0.28 + 0.72 * g_r, 0.76, 1.14))
        g_b = float(np.clip(0.32 + 0.68 * g_b, 0.88, 1.12))

    out = hwc.copy()
    out[..., 0] *= np.float32(g_r)
    out[..., 2] *= np.float32(g_b)
    return out, (round(g_r, 4), 1.0, round(g_b, 4)), len(rg_list)


def _extinction_safe_lp_gains(
    rgb_ped0: np.ndarray,
    raw_gains: tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Damp stellar-reddening over-correction on dual-band LP while preserving OIII blue-teal balance."""
    rg_raw, gg_raw, bg_raw = (float(raw_gains[0]), max(float(raw_gains[1]), 1e-6), float(raw_gains[2]))
    r_rel = float(np.clip(0.16 + 0.84 * (rg_raw / gg_raw), 0.70, 1.14))
    b_rel = float(np.clip(0.30 + 0.70 * (bg_raw / gg_raw), 0.88, 1.12))
    mx = max(r_rel, 1.0, b_rel)
    safe_g = (r_rel / mx, 1.0 / mx, b_rel / mx)
    rel_scale = np.array([safe_g[c] / max(raw_gains[c], 1e-6) for c in range(3)], dtype=np.float32)
    out = np.where(np.isfinite(rgb_ped0), rgb_ped0 * rel_scale, np.nan).astype(np.float32)
    return out, tuple(round(x, 4) for x in safe_g)


def run_white_balance_cascade(
    work_ped0: np.ndarray,
    hdr,
    *,
    is_lp: bool,
) -> tuple[np.ndarray, tuple[float, float, float], str]:
    """Broadband: SPCC-V2 -> GAIA-BPRP(UVIR) -> Siril-Planck-PCC; LP: GAIA-BPRP(seestar_lp) -> Planck -> Robust."""
    import importlib.util

    from astrostack.celestial.calib.gaia_bprp import (
        GaiaBprpParams,
        photometric_color_calibration_bprp,
        query_color_catalog_for_wcs,
        resolve_object_radec_hint,
    )
    from astrostack.celestial.calib.pcc_v2 import PCCv2Error, PCCv2Params, photometric_color_calibration_v2
    from astrostack.celestial.calib.synphot import load_curve_json, load_sensor_profile
    from astrostack.finish_guided import solve_stack_wcs
    from astrostack.integration.services import _resolve_siril_astro_path, _solve_wcs_offline_fallback, _spcc_assets_for_header
    from siril_catalog_wb import run_siril_planck_aperture_pcc, solve_wcs_with_siril_catalog

    astro_p = _resolve_siril_astro_path()
    has_healpix = importlib.util.find_spec("astropy_healpix") is not None

    try:
        sol = None
        if astro_p is not None and astro_p.is_file():
            wcs_cat = solve_wcs_with_siril_catalog(work_ped0, hdr, astro_p)
            if wcs_cat is not None:
                sol = (wcs_cat[0], 0, None)
        if sol is None:
            lum_w = (0.299 * work_ped0[..., 0] + 0.587 * work_ped0[..., 1] + 0.114 * work_ped0[..., 2]).astype(np.float32)
            hint = resolve_object_radec_hint(hdr)
            sol = solve_stack_wcs(lum_w, hint_radec=hint) if hint is not None else solve_stack_wcs(lum_w)
            if sol is None and hint is not None:
                with tempfile.TemporaryDirectory(prefix="ap42-wcs-") as tdw:
                    sol = _solve_wcs_offline_fallback(lum_w, hdr, hint, Path(tdw))
        xp_dir, sens_p, fcurves = _spcc_assets_for_header(hdr)
        if is_lp and (fcurves is None or len(fcurves) == 0):
            lp_curve = Path(r"D:\tapcode\AstroStack\data\calib\spcc_response_bench\seestar_lp.json")
            if lp_curve.is_file():
                fcurves = load_curve_json(lp_curve)
        if not is_lp and (fcurves is None or len(fcurves) == 0):
            # Pair bare IMX sensor QE with UV/IR cut window so 750-1000nm NIR never washes B/G!
            _, fcurves = load_sensor_profile("generic_osc_uvir")
        if has_healpix and sol is not None and xp_dir is not None and sens_p is not None:
            try:
                pcc = photometric_color_calibration_v2(
                    work_ped0,
                    sol[0],
                    fallback_method="none",
                    params=PCCv2Params(white_ref="teff:6500"),
                    sensor_profile=sens_p,
                    filter_curves=fcurves,
                    xp_pack_dir=xp_dir,
                )
                if getattr(pcc, "method", "none") != "none" and not str(getattr(pcc, "fallback_reason", "") or ""):
                    pg = tuple(float(g) for g in pcc.gains)
                    if is_lp:
                        out_lp, sg = _extinction_safe_lp_gains(pcc.rgb, pg)
                        return out_lp, sg, "SPCC-V2-LP-DAMP"
                    return pcc.rgb, pg, "SPCC-V2"
            except (PCCv2Error, *_WB_NON_FATAL) as exc:
                log.warning("SPCC-V2 skipped cleanly (%s); trying GAIA-BPRP", exc)

        if sol is not None and sens_p is not None:
            try:
                cq = query_color_catalog_for_wcs(
                    sol[0],
                    work_ped0.shape,
                    cache_path=sol[2],
                    siril_astro_path=astro_p,
                )
                if cq is not None:
                    cd, csrc = cq
                    bp = photometric_color_calibration_bprp(
                        work_ped0,
                        sol[0],
                        catalog_ra=cd["ra"],
                        catalog_dec=cd["dec"],
                        catalog_mag=cd["mag"],
                        catalog_teff=cd.get("teff_k"),
                        catalog_bprp=cd.get("bp_rp"),
                        sensor_profile=sens_p,
                        filter_curves=fcurves,
                        catalog_source=csrc,
                        params=GaiaBprpParams(white_ref="teff:6500"),
                    )
                    bp_g = tuple(float(g) for g in bp.gains)
                    if is_lp:
                        out_lp, sg = _extinction_safe_lp_gains(bp.rgb, bp_g)
                        return out_lp, sg, "GAIA-BPRP-LP-DAMP"
                    rg_rat = bp_g[0] / max(bp_g[1], 1e-6)
                    bg_rat = bp_g[2] / max(bp_g[1], 1e-6)
                    if 0.69 <= rg_rat <= 1.08:
                        return bp.rgb, bp_g, "GAIA-BPRP"
                    log.warning("GAIA-BPRP broadband R/G=%.3f B/G=%.3f out of [0.72..1.08]; trying fallback", rg_rat, bg_rat)
            except _WB_NON_FATAL as exc:
                log.warning("GAIA-BPRP skipped cleanly (%s); trying Siril Planck", exc)
    except _WB_NON_FATAL as exc:
        log.warning("Catalog WB cascade skipped (%s); trying Siril Planck", exc)

    if astro_p is not None and astro_p.is_file():
        try:
            res_pcc = run_siril_planck_aperture_pcc(work_ped0, hdr, astro_p, is_lp=is_lp)
            if res_pcc is not None:
                sp_rgb, sp_g, sp_tag = res_pcc
                if is_lp:
                    out_lp, sg = _extinction_safe_lp_gains(sp_rgb, sp_g)
                    return out_lp, sg, f"{sp_tag}-LP-DAMP"
                if 0.75 <= (sp_g[0] / max(sp_g[1], 1e-6)) <= 1.08:
                    return res_pcc
                log.warning("SIRIL-PLANCK-PCC broadband R/G gain %.3f > 1.08; falling back to ROBUST-STAR-WB", sp_g[0] / max(sp_g[1], 1e-6))
        except _WB_NON_FATAL as exc:
            log.warning("SIRIL-PLANCK-PCC skipped cleanly (%s); falling back to ROBUST-STAR-WB", exc)

    out_rgb, wb_gains, n_wb = robust_star_ensemble_wb(work_ped0, is_lp=is_lp)
    wb_tag = "SLR-LOCUS-WB" if (not is_lp and n_wb >= 18) else "ROBUST-STAR-WB"
    return out_rgb, wb_gains, wb_tag


def measure_color_preservation_gate(
    raw_hwc: np.ndarray,
    work_fin: np.ndarray,
    obj_mask: np.ndarray,
    wb_gains: tuple[float, float, float],
    fin_ped: float,
) -> dict[str, Any]:
    """Compare [R/G, B/G] of BE+WB output against scalar-sky & linear-plane raw*WB baselines."""
    info: dict[str, Any] = {}
    h, w, _ = raw_hwc.shape
    fin_cp = np.isfinite(raw_hwc).all(axis=2) & np.isfinite(work_fin).all(axis=2)
    sky_cp = fin_cp & (~obj_mask)
    if int(sky_cp.sum()) < 128:
        return info

    raw_scal = raw_hwc - np.array([float(np.median(raw_hwc[..., c][sky_cp])) for c in range(3)], dtype=np.float32)
    ds_c = 8
    hs_c, ws_c = max(16, h // ds_c), max(16, w // ds_c)
    yy_c, xx_c = np.mgrid[:hs_c, :ws_c]
    nx_c = (xx_c / max(ws_c - 1, 1)) * 2.0 - 1.0
    ny_c = (yy_c / max(hs_c - 1, 1)) * 2.0 - 1.0
    sk_s = cv2.resize(sky_cp.astype(np.uint8), (ws_c, hs_c), interpolation=cv2.INTER_NEAREST) > 0
    raw_pl = raw_scal.copy()
    if int(sk_s.sum()) >= 32:
        for c in range(3):
            ps = cv2.resize(np.nan_to_num(raw_hwc[..., c], nan=0.0), (ws_c, hs_c), interpolation=cv2.INTER_AREA)
            Xp = np.column_stack([np.ones(int(sk_s.sum())), nx_c[sk_s], ny_c[sk_s]])
            cp_coef, *_ = np.linalg.lstsq(Xp, ps[sk_s], rcond=None)
            sf_c = cv2.resize(
                (cp_coef[0] + cp_coef[1] * nx_c + cp_coef[2] * ny_c).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            raw_pl[..., c] = raw_hwc[..., c] - sf_c

    wb_vec = np.array(wb_gains, dtype=np.float32)
    raw_scal_wb = raw_scal * wb_vec
    raw_pl_wb = raw_pl * wb_vec
    be_wb0 = work_fin - np.float32(fin_ped)
    lum_be0 = 0.2126 * be_wb0[..., 0] + 0.7152 * be_wb0[..., 1] + 0.0722 * be_wb0[..., 2]
    _, sig_cp = robust_med_mad(lum_be0[sky_cp])
    lb_cp = cv2.GaussianBlur(np.nan_to_num(lum_be0, nan=0.0), (0, 0), 4.0)
    roi_obj = fin_cp & (lb_cp >= 3.0 * sig_cp) & (lb_cp <= float(np.percentile(lb_cp[fin_cp], 99.6)))

    def _rg_bg(arr_c: np.ndarray, m_c: np.ndarray) -> tuple[float, float]:
        g_den = np.maximum(arr_c[..., 1][m_c], max(0.5 * sig_cp, 1e-3))
        return (
            round(float(np.median(arr_c[..., 0][m_c] / g_den)), 4),
            round(float(np.median(arr_c[..., 2][m_c] / g_den)), 4),
        )

    if int(roi_obj.sum()) >= 64:
        r_sc, b_sc = _rg_bg(raw_scal_wb, roi_obj)
        r_pl, b_pl = _rg_bg(raw_pl_wb, roi_obj)
        r_be, b_be = _rg_bg(be_wb0, roi_obj)
        info["obj_raw_scal"] = [r_sc, b_sc]
        info["obj_raw_plane"] = [r_pl, b_pl]
        info["obj_be_wb"] = [r_be, b_be]
        info["obj_drift_vs_scal_pct"] = [
            round(abs(r_be - r_sc) / max(abs(r_sc), 1e-4) * 100.0, 2),
            round(abs(b_be - b_sc) / max(abs(b_sc), 1e-4) * 100.0, 2),
        ]
        info["obj_drift_vs_plane_pct"] = [
            round(abs(r_be - r_pl) / max(abs(r_pl), 1e-4) * 100.0, 2),
            round(abs(b_be - b_pl) / max(abs(b_pl), 1e-4) * 100.0, 2),
        ]
        tl_m = roi_obj & (np.mgrid[:h, :w][0] < int(0.45 * h)) & (np.mgrid[:h, :w][1] < int(0.45 * w))
        if int(tl_m.sum()) >= 64:
            rt_pl, bt_pl = _rg_bg(raw_pl_wb, tl_m)
            rt_be, bt_be = _rg_bg(be_wb0, tl_m)
            info["tl_raw_plane"] = [rt_pl, bt_pl]
            info["tl_be_wb"] = [rt_be, bt_be]
            info["tl_drift_vs_plane_pct"] = [
                round(abs(rt_be - rt_pl) / max(abs(rt_pl), 1e-4) * 100.0, 2),
                round(abs(bt_be - bt_pl) / max(abs(bt_pl), 1e-4) * 100.0, 2),
            ]
        cy_s, cx_s = np.unravel_index(int(np.argmax(np.nan_to_num(lum_be0, nan=-1e9))), lum_be0.shape)
        y0_s, y1_s = max(0, cy_s - 40), min(h, cy_s + 41)
        x0_s, x1_s = max(0, cx_s - 40), min(w, cx_s + 41)
        yy_s, xx_s = np.mgrid[y0_s:y1_s, x0_s:x1_s]
        rr_s = np.hypot(xx_s - cx_s, yy_s - cy_s)
        ann_s = fin_cp[y0_s:y1_s, x0_s:x1_s] & (rr_s >= 14.0) & (rr_s <= 38.0)
        if int(ann_s.sum()) >= 64:
            rs_sc, bs_sc = _rg_bg(raw_scal_wb[y0_s:y1_s, x0_s:x1_s], ann_s)
            rs_be, bs_be = _rg_bg(be_wb0[y0_s:y1_s, x0_s:x1_s], ann_s)
            info["star_halo_raw_scal"] = [rs_sc, bs_sc]
            info["star_halo_be_wb"] = [rs_be, bs_be]
            info["star_halo_drift_pct"] = [
                round(abs(rs_be - rs_sc) / max(abs(rs_sc), 1e-4) * 100.0, 2),
                round(abs(bs_be - bs_sc) / max(abs(bs_sc), 1e-4) * 100.0, 2),
            ]
    return info


def apply_linear_chroma_cleanup(
    work_fin: np.ndarray,
    obj_mask: np.ndarray,
    fin_ped: float,
    *,
    is_lp: bool,
    suppress_fringe: bool = True,
) -> np.ndarray:
    """Restore golden bright stars (52 Cygni) cleanly via bright-gated fringe clamp with zero green shift."""
    del obj_mask, is_lp
    from astrostack.color_calib import suppress_star_chromatic_fringe

    fin = np.isfinite(work_fin).all(axis=2)
    out = np.nan_to_num(work_fin, nan=fin_ped).astype(np.float32)
    if not suppress_fringe or not fin.any():
        return np.where(fin[..., None], out, np.nan).astype(np.float32)

    s_in = out - np.float32(fin_ped)
    lum_s = (0.2126 * s_in[..., 0] + 0.7152 * s_in[..., 1] + 0.0722 * s_in[..., 2]).astype(np.float32)
    dx = np.abs(lum_s[:, 1:] - lum_s[:, :-1])
    sig = max(1.4826 * float(np.median(dx[fin[:, 1:] & fin[:, :-1]])) / np.sqrt(2.0), 1e-4)

    out_f, _ = suppress_star_chromatic_fringe(out)
    s_f = out_f - np.float32(fin_ped)
    # Protect R on true warm stars ONLY; never shield optical B-apron bloat (fixes pink 52 Cygni & UL star!)
    warm_r = (s_in[..., 0] > s_in[..., 1]) & (s_in[..., 0] > np.float32(1.10) * s_in[..., 2])
    bright_gate = (np.max(s_in, axis=2) >= np.float32(8.0 * sig)) & (s_in[..., 1] > np.float32(3.0 * sig))
    r_fix = np.maximum(s_f[..., 0], np.minimum(s_in[..., 0], np.float32(0.96) * s_in[..., 1]))
    b_fix = np.maximum(s_f[..., 2], np.minimum(s_in[..., 2], np.maximum(np.float32(0.50) * s_in[..., 1], np.float32(0.45) * s_in[..., 0])))
    out[..., 0] = np.where(fin & bright_gate & (~warm_r), np.float32(fin_ped) + r_fix, out[..., 0])
    out[..., 2] = np.where(fin & bright_gate, np.float32(fin_ped) + b_fix, out[..., 2])
    return np.where(fin[..., None], out, np.nan).astype(np.float32)
