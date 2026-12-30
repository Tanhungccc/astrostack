"""Self-gated, resolution-scaled 2D border coverage & chroma ramp removal."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sky_mask import exclude_dither_rim_for_border_guard, robust_med_mad


def strip_border_coverage_ramp(
    rgb_hwc: np.ndarray,
    obj_mask: np.ndarray,
    *,
    star_cores_mask: np.ndarray | None = None,
    chroma_only_if_covered: bool = True,
) -> np.ndarray:
    """Remove low-coverage border/corner ramps along any edge showing significant sky/chroma anomaly."""
    del chroma_only_if_covered
    hwc = np.asarray(rgb_hwc, dtype=np.float32).copy()
    h, w, _ = hwc.shape
    m_dim = min(h, w)
    fin = np.isfinite(hwc).all(axis=2)
    max_band = int(np.clip(round(0.045 * m_dim), 28, 84))
    moat_w = int(np.clip(round(0.025 * m_dim), 18, 48))
    if max_band < 16 or moat_w < 16 or not fin.any():
        return hwc

    stars_m = np.zeros_like(fin) if star_cores_mask is None else np.asarray(star_cores_mask, dtype=bool)
    rim_px = int(np.clip(round(0.032 * m_dim), 24, 56))
    edge_obj_mask = exclude_dither_rim_for_border_guard(
        obj_mask,
        stars_m,
        fin,
        rim_px=rim_px,
        frame_margin_px=max_band,
    )

    sky_int_mask = np.zeros((h, w), dtype=bool)
    sky_int_mask[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8] = True
    sky_int = fin & (~obj_mask) & sky_int_mask
    if int(sky_int.sum()) < 256:
        sky_int = fin & (~edge_obj_mask) & sky_int_mask
    if int(sky_int.sum()) < 256:
        return hwc

    ref_med = [float(np.median(hwc[..., c][sky_int])) for c in range(3)]
    ref_lum_v = (
        0.2126 * hwc[..., 0][sky_int] + 0.7152 * hwc[..., 1][sky_int] + 0.0722 * hwc[..., 2][sky_int]
    )
    sky_l_med, sky_l_mad = robust_med_mad(ref_lum_v)
    sky_ok = fin & (~edge_obj_mask)
    # Feather only off bright star cores so border subtraction never creates a step at `edge_obj_mask`
    sky_edge_w = cv2.GaussianBlur((~stars_m).astype(np.float32), (0, 0), max(3.5, 0.003 * m_dim))

    def _fit_2d_ribbon(is_row: bool, rev: bool) -> None:
        other_len = w if is_row else h
        n_segs = 12
        step_d = max(2, max_band // 36)
        nb = max(4, max_band // step_d)
        grid_ex = np.zeros((nb, n_segs, 3), dtype=np.float32)
        valid_g = np.zeros((nb, n_segs), dtype=bool)

        seg_ref = np.tile(np.array(ref_med, dtype=np.float32), (n_segs, 1))
        for s in range(n_segs):
            a0 = (s * other_len) // n_segs
            a1 = ((s + 1) * other_len) // n_segs
            if is_row:
                m_slc = (
                    (slice(h - max_band - moat_w, h - max_band), slice(a0, a1))
                    if rev
                    else (slice(max_band, max_band + moat_w), slice(a0, a1))
                )
            else:
                m_slc = (
                    (slice(a0, a1), slice(w - max_band - moat_w, w - max_band))
                    if rev
                    else (slice(a0, a1), slice(max_band, max_band + moat_w))
                )
            moat_fin = fin[m_slc] & (~obj_mask[m_slc])
            if int(moat_fin.sum()) >= 32:
                mpx = hwc[m_slc][moat_fin]
                ml = 0.2126 * mpx[:, 0] + 0.7152 * mpx[:, 1] + 0.0722 * mpx[:, 2]
                non_dust = ml >= (sky_l_med - 2.0 * sky_l_mad)
                if int(non_dust.sum()) >= 24:
                    mpx_nd, ml_nd = mpx[non_dust], ml[non_dust]
                    mdark = mpx_nd[ml_nd <= float(np.percentile(ml_nd, 45.0))]
                    if mdark.shape[0] >= 8 and abs(float(np.median(mdark[:, 1])) - ref_med[1]) <= max(2.8 * sky_l_mad, 3.2):
                        for c in range(3):
                            seg_ref[s, c] = float(np.median(mdark[:, c]))

        for bi in range(nb):
            d0, d1 = bi * step_d, min(max_band, (bi + 1) * step_d)
            for s in range(n_segs):
                a0 = (s * other_len) // n_segs
                a1 = ((s + 1) * other_len) // n_segs
                if is_row:
                    r0, r1 = (h - max_band + d0, h - max_band + d1) if rev else (d0, d1)
                    slc = (slice(r0, r1), slice(a0, a1))
                else:
                    c0, c1 = (w - max_band + d0, w - max_band + d1) if rev else (d0, d1)
                    slc = (slice(a0, a1), slice(c0, c1))
                m_sky = sky_ok[slc]
                if int(m_sky.sum()) >= 14:
                    px = hwc[slc][m_sky]
                    pl = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
                    if float(np.median(pl)) >= sky_l_med - 2.2 * sky_l_mad:
                        for c in range(3):
                            grid_ex[bi, s, c] = float(np.median(px[:, c])) - seg_ref[s, c]
                        valid_g[bi, s] = True

        if int(valid_g.sum()) < max(4, nb):
            return

        gate_rows = min(4, nb)
        outer_rows = slice(nb - gate_rows, nb) if rev else slice(0, gate_rows)
        v_out = valid_g[outer_rows]
        if not v_out.any():
            return
        ex_out = grid_ex[outer_rows][v_out]
        lum_ex = np.abs(0.2126 * ex_out[:, 0] + 0.7152 * ex_out[:, 1] + 0.0722 * ex_out[:, 2])
        chr_ex = np.maximum(np.abs(ex_out[:, 0] - ex_out[:, 1]), np.abs(ex_out[:, 2] - ex_out[:, 1]))
        gate_lum_thr = max(1.6 * sky_l_mad, 2.0)
        gate_chr_thr = max(1.3 * sky_l_mad, 1.4)
        if float(np.percentile(lum_ex, 90.0)) < gate_lum_thr and float(np.percentile(chr_ex, 90.0)) < gate_chr_thr:
            return

        # Smooth full-depth Hann taper across 100% of `max_band` (zero step at `x/y == max_band`)
        t_in = np.linspace(0.0, 1.0, max_band, dtype=np.float32)
        t_cos = 0.5 * (1.0 - np.cos(math.pi * t_in))
        tap = t_cos if rev else t_cos[::-1]

        for c in range(3):
            g_c = grid_ex[..., c]
            w_c = valid_g.astype(np.float32)
            num = cv2.GaussianBlur(g_c * w_c, (0, 0), 0.55, sigmaY=1.8, borderType=cv2.BORDER_REPLICATE)
            den = cv2.GaussianBlur(w_c, (0, 0), 0.55, sigmaY=1.8, borderType=cv2.BORDER_REPLICATE)
            sm = np.where(den > 1e-4, num / np.maximum(den, 1e-5), 0.0).astype(np.float32)
            if is_row:
                full_r = cv2.resize(sm, (other_len, max_band), interpolation=cv2.INTER_LINEAR) * tap[:, None]
                if not rev:
                    hwc[:max_band, :, c] -= full_r * sky_edge_w[:max_band, :]
                else:
                    hwc[h - max_band :, :, c] -= full_r * sky_edge_w[h - max_band :, :]
            else:
                full_c = cv2.resize(sm.T, (max_band, other_len), interpolation=cv2.INTER_LINEAR) * tap[None, :]
                if not rev:
                    hwc[:, :max_band, c] -= full_c * sky_edge_w[:, :max_band]
                else:
                    hwc[:, w - max_band :, c] -= full_c * sky_edge_w[:, w - max_band :]

    _fit_2d_ribbon(True, False)
    _fit_2d_ribbon(True, True)
    _fit_2d_ribbon(False, False)
    _fit_2d_ribbon(False, True)

    # Secondary localized dual-scale thin-edge equalization + corner pocket cleanup anchored strictly on `obj_mask`
    # (`sky_mask` already released disconnected corner dither wedges while preserving connected wings like M42 bot-center)
    guard_obj = obj_mask
    in_c = min(110, m_dim // 7)
    n_seg_e = 6
    thr_c = max(0.38 * sky_l_mad, 0.48)
    ref_rg = ref_med[0] - ref_med[1]
    ref_bg = ref_med[2] - ref_med[1]
    ref_l = float(0.2126 * ref_med[0] + 0.7152 * ref_med[1] + 0.0722 * ref_med[2])

    def _equalize_thin_edge_segments(is_row: bool, rev_edge: bool, band_c: int) -> None:
        other_len = w if is_row else h
        drg_s = np.zeros(n_seg_e, dtype=np.float32)
        dbg_s = np.zeros(n_seg_e, dtype=np.float32)
        d_lum_s = np.zeros(n_seg_e, dtype=np.float32)
        hit = False
        for s in range(n_seg_e):
            a0 = (s * other_len) // n_seg_e
            a1 = ((s + 1) * other_len) // n_seg_e
            if is_row:
                sl_e = (slice(h - band_c, h) if rev_edge else slice(0, band_c), slice(a0, a1))
                sl_i = (slice(h - band_c - in_c, h - band_c) if rev_edge else slice(band_c, band_c + in_c), slice(a0, a1))
            else:
                sl_e = (slice(a0, a1), slice(w - band_c, w) if rev_edge else slice(0, band_c))
                sl_i = (slice(a0, a1), slice(w - band_c - in_c, w - band_c) if rev_edge else slice(band_c, band_c + in_c))
            me_sky = fin[sl_e] & (~stars_m[sl_e])
            has_clean_sky = int((me_sky & (~guard_obj[sl_e])).sum()) >= 48
            if has_clean_sky:
                me_sky = me_sky & (~guard_obj[sl_e])
            if int(me_sky.sum()) < 48:
                continue
            le = 0.2126 * hwc[sl_e][..., 0] + 0.7152 * hwc[sl_e][..., 1] + 0.0722 * hwc[sl_e][..., 2]
            pct_cap = 88.0 if has_clean_sky else 50.0
            me_d = me_sky & (le <= float(np.percentile(le[me_sky], pct_cap)))
            if int(me_d.sum()) < 24:
                continue
            rg_e = float(np.median(hwc[sl_e][me_d, 0] - hwc[sl_e][me_d, 1]))
            bg_e = float(np.median(hwc[sl_e][me_d, 2] - hwc[sl_e][me_d, 1]))
            le_med = float(np.median(le[me_d]))

            mi_clean = fin[sl_i] & (~guard_obj[sl_i]) & (~stars_m[sl_i])
            if int(mi_clean.sum()) >= 96:
                li = 0.2126 * hwc[sl_i][..., 0] + 0.7152 * hwc[sl_i][..., 1] + 0.0722 * hwc[sl_i][..., 2]
                mi_d = mi_clean & (li <= float(np.percentile(li[mi_clean], 55.0)))
                rg_i = float(np.median(hwc[sl_i][mi_d, 0] - hwc[sl_i][mi_d, 1])) if int(mi_d.sum()) >= 32 else ref_rg
                bg_i = float(np.median(hwc[sl_i][mi_d, 2] - hwc[sl_i][mi_d, 1])) if int(mi_d.sum()) >= 32 else ref_bg
                li_med = float(np.median(li[mi_d])) if int(mi_d.sum()) >= 32 else ref_l
            else:
                rg_i, bg_i, li_med = ref_rg, ref_bg, ref_l
            drg, dbg = rg_e - rg_i, bg_e - bg_i
            ex_l = (le_med - li_med) if (has_clean_sky and (le_med - li_med) >= 1.5 * sky_l_mad) else 0.0
            if max(abs(drg), abs(dbg)) >= thr_c or ex_l > 0.0:
                drg_s[s], dbg_s[s], d_lum_s[s] = drg, dbg, 0.80 * ex_l
                hit = True
        if not hit:
            return
        tc = np.linspace(0.0, 1.0, band_c, dtype=np.float32)
        w_c = (0.5 * (1.0 - np.cos(math.pi * tc))) if rev_edge else (0.5 * (1.0 - np.cos(math.pi * tc)))[::-1]
        drg_line = cv2.resize(drg_s[None, :] if is_row else drg_s[:, None], (other_len, 1) if is_row else (1, other_len), interpolation=cv2.INTER_LINEAR)
        dbg_line = cv2.resize(dbg_s[None, :] if is_row else dbg_s[:, None], (other_len, 1) if is_row else (1, other_len), interpolation=cv2.INTER_LINEAR)
        dl_ext = cv2.resize(d_lum_s[None, :] if is_row else d_lum_s[:, None], (other_len, 1) if is_row else (1, other_len), interpolation=cv2.INTER_LINEAR)
        if is_row:
            sl_r = (slice(h - band_c, h) if rev_edge else slice(0, band_c), slice(None))
            w_2d = w_c[:, None] * (~stars_m[sl_r]).astype(np.float32)
            dlum = 0.2126 * drg_line + 0.0722 * dbg_line
            hwc[sl_r][..., 0] -= w_2d * (drg_line - dlum + dl_ext)
            hwc[sl_r][..., 1] += w_2d * (dlum - dl_ext)
            hwc[sl_r][..., 2] -= w_2d * (dbg_line - dlum + dl_ext)
        else:
            sl_c = (slice(None), slice(w - band_c, w) if rev_edge else slice(0, band_c))
            w_2d = w_c[None, :] * (~stars_m[sl_c]).astype(np.float32)
            dlum = 0.2126 * drg_line + 0.0722 * dbg_line
            hwc[sl_c][..., 0] -= w_2d * (drg_line - dlum + dl_ext)
            hwc[sl_c][..., 1] += w_2d * (dlum - dl_ext)
            hwc[sl_c][..., 2] -= w_2d * (dbg_line - dlum + dl_ext)

    for b_px in (min(72, max(28, m_dim // 28)), min(22, max(12, m_dim // 80))):
        _equalize_thin_edge_segments(True, False, b_px)
        _equalize_thin_edge_segments(True, True, b_px)
        _equalize_thin_edge_segments(False, False, b_px)
        _equalize_thin_edge_segments(False, True, b_px)

    # 2D localized multi-scale corner pocket guard using `guard_obj` (3 nested corner scales clear residual 40..200 px wedges)
    for c_sz in (
        int(np.clip(round(0.105 * m_dim), 88, 220)),
        int(np.clip(round(0.050 * m_dim), 48, 104)),
        int(np.clip(round(0.024 * m_dim), 24, 48)),
    ):
        for cy_rev in (False, True):
            for cx_rev in (False, True):
                ys = slice(h - c_sz, h) if cy_rev else slice(0, c_sz)
                xs = slice(w - c_sz, w) if cx_rev else slice(0, c_sz)
                mc = fin[ys, xs] & (~guard_obj[ys, xs]) & (~stars_m[ys, xs])
                if int(mc.sum()) < max(64, (c_sz * c_sz) // 25):
                    continue
                drg = float(np.median(hwc[ys, xs][mc, 0] - hwc[ys, xs][mc, 1])) - ref_rg
                dbg = float(np.median(hwc[ys, xs][mc, 2] - hwc[ys, xs][mc, 1])) - ref_bg
                lc_m = float(np.median(0.2126 * hwc[ys, xs][mc, 0] + 0.7152 * hwc[ys, xs][mc, 1] + 0.0722 * hwc[ys, xs][mc, 2]))
                ex_lc = (lc_m - ref_l) if (lc_m - ref_l) >= 1.4 * sky_l_mad else 0.0
                if max(abs(drg), abs(dbg)) >= thr_c or ex_lc > 0.0:
                    ty_v = np.linspace(0.0, 1.0, c_sz, dtype=np.float32)
                    tx_v = np.linspace(0.0, 1.0, c_sz, dtype=np.float32)
                    wy = (0.5 * (1.0 - np.cos(math.pi * ty_v))) if cy_rev else (0.5 * (1.0 - np.cos(math.pi * ty_v)))[::-1]
                    wx = (0.5 * (1.0 - np.cos(math.pi * tx_v))) if cx_rev else (0.5 * (1.0 - np.cos(math.pi * tx_v)))[::-1]
                    w2 = (0.5 * (wy[:, None] * wx[None, :] + np.sqrt(np.maximum(wy[:, None] * wx[None, :], 0.0)))) * (~stars_m[ys, xs]).astype(np.float32)
                    dlum = np.float32(0.2126 * drg + 0.0722 * dbg)
                    ex_f = np.float32(0.75 * ex_lc)
                    hwc[ys, xs, 0] -= w2 * (np.float32(drg) - dlum + ex_f)
                    hwc[ys, xs, 1] += w2 * (dlum - ex_f)
                    hwc[ys, xs, 2] -= w2 * (np.float32(dbg) - dlum + ex_f)

    return np.where(fin[..., None], hwc, np.nan).astype(np.float32)
