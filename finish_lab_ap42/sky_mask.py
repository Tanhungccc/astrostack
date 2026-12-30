"""Shared multi-channel object masking and multiscale dark-sky noise estimation."""
from __future__ import annotations

import math

import cv2
import numpy as np


def robust_med_mad(x: np.ndarray) -> tuple[float, float]:
    """Return finite median and MAD-scaled sigma with positive floors."""
    arr = np.asarray(x, dtype=np.float32)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return 0.0, 1e-6
    m = float(np.median(fin))
    mad = 1.4826 * float(np.median(np.abs(fin - m)))
    return m, max(mad, 1e-7)


def detect_diffuse_or_dust_extent(rgb_hwc: np.ndarray) -> bool:
    """Data-driven check for broad diffuse nebulosity or dark dust covering >=22% of frame."""
    hwc = np.asarray(rgb_hwc, dtype=np.float32)
    fin = np.isfinite(hwc).all(axis=2)
    if not fin.any():
        return False
    lum = np.where(
        fin,
        0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2],
        0.0,
    ).astype(np.float32)
    h, w = lum.shape
    s8 = cv2.resize(lum, (max(16, w // 8), max(16, h // 8)), interpolation=cv2.INTER_AREA)
    s8_b = cv2.GaussianBlur(s8, (0, 0), 2.5)
    med0, mad0 = robust_med_mad(s8_b)
    sym = s8_b[(s8_b >= med0 - 2.0 * mad0) & (s8_b <= med0 + 1.5 * mad0)]
    sm, ssig = robust_med_mad(sym if sym.size >= 32 else s8_b)
    frac_ext = float(np.mean((s8_b > sm + 3.0 * ssig) | (s8_b < sm - 3.0 * ssig)))
    return frac_ext >= 0.22


def _build_wing_scaled_star_mask(
    z_lum: np.ndarray,
    stars_bin: np.ndarray,
    fin: np.ndarray,
    star_dil_k: int,
    m_dim: int,
    *,
    dome_dominant: bool = False,
) -> tuple[np.ndarray, int, float]:
    """Scale star mask radius by flux^(1/2.5) (Infante-Sainz 2020; Kelvin 2023) for bright aureoles only."""
    stars_dil = (
        cv2.dilate(stars_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (star_dil_k, star_dil_k))) > 0
    ) & fin
    n_lbl, lbl, stats, cents = cv2.connectedComponentsWithStats(stars_bin, connectivity=8)
    if n_lbl <= 1:
        return stars_dil, 0, 0.0

    h, w = z_lum.shape
    wing_mask = stars_dil.copy()
    max_r_cap = min(64, max(star_dil_k, int(round(0.030 * m_dim))))
    r_base = max(4, star_dil_k // 2 + 1)
    max_add_frac = 0.020 if dome_dominant else 0.045
    max_add_pixels = int(max_add_frac * int(fin.sum()))
    added_pixels = 0

    cand: list[tuple[float, float, float, int]] = []
    for idx in range(1, n_lbl):
        x0, y0, bw, bh, area = [int(v) for v in stats[idx]]
        if area < 4:
            continue
        sub_m = lbl[y0 : y0 + bh, x0 : x0 + bw] == idx
        pk_z = float(np.max(z_lum[y0 : y0 + bh, x0 : x0 + bw][sub_m]))
        if pk_z < 85.0:
            continue
        flux_proxy = pk_z * float(area)
        cand.append((flux_proxy, float(cents[idx, 0]), float(cents[idx, 1]), idx))

    cand.sort(key=lambda it: it[0], reverse=True)
    n_wings = 0
    for flux_proxy, cx, cy, _ in cand[:40]:
        # Extended PSF wings decay ~ r^-2.49 (Infante-Sainz 2020) -> gentle radius ~ flux^0.38
        r_wing = int(np.clip(round(float(r_base) + 0.55 * (flux_proxy ** 0.38)), r_base, max_r_cap))
        if r_wing <= r_base + 2:
            continue
        if added_pixels + int(math.pi * r_wing * r_wing) > max_add_pixels:
            break
        iy, ix = int(round(cy)), int(round(cx))
        y0, y1 = max(0, iy - r_wing), min(h, iy + r_wing + 1)
        x0, x1 = max(0, ix - r_wing), min(w, ix + r_wing + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= float(r_wing * r_wing)
        before = int(wing_mask[y0:y1, x0:x1].sum())
        wing_mask[y0:y1, x0:x1] |= disk & fin[y0:y1, x0:x1]
        after = int(wing_mask[y0:y1, x0:x1].sum())
        added_pixels += max(0, after - before)
        n_wings += 1

    extra_pct = round(100.0 * added_pixels / max(int(fin.sum()), 1), 3)
    return wing_mask, n_wings, extra_pct


def build_shared_object_mask_with_audit(rgb_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build unified `(obj_mask, star_cores_mask, audit)` across R, G, B with wing-scaled star masks."""
    hwc = np.asarray(rgb_hwc, dtype=np.float32)
    fin = np.isfinite(hwc).all(axis=2)
    h, w, _ = hwc.shape
    m_dim = min(h, w)
    if not fin.any():
        ones = np.ones((h, w), dtype=bool)
        return ones, np.zeros((h, w), dtype=bool), {"obj_pct": 100.0, "n_wing_stars": 0, "wing_extra_pct": 0.0}

    lum_raw = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)
    dx_raw = np.abs(lum_raw[:, 1:] - lum_raw[:, :-1])
    dx_fin_m = fin[:, 1:] & fin[:, :-1]
    sig_raw = max(1.4826 * float(np.median(dx_raw[dx_fin_m] if dx_fin_m.any() else dx_raw[np.isfinite(dx_raw)])) / math.sqrt(2.0), 1e-6)
    c_med = float(np.median(lum_raw[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4][fin[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]]))
    perim = np.concatenate([
        lum_raw[: h // 8, :][fin[: h // 8, :]],
        lum_raw[-h // 8 :, :][fin[-h // 8 :, :]],
        lum_raw[:, : w // 8][fin[:, : w // 8]],
        lum_raw[:, -w // 8 :][fin[:, -w // 8 :]],
    ])
    p_low = float(np.percentile(perim, 35.0)) if perim.size >= 64 else c_med
    dome_dominant = ((c_med - p_low) / sig_raw) >= 1.8

    ds = 8
    hs, ws = max(16, h // ds), max(16, w // ds)
    yy, xx = np.mgrid[:hs, :ws]
    nx = (xx / max(ws - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(hs - 1, 1)) * 2.0 - 1.0

    z_chs: list[np.ndarray] = []
    keep_all = np.ones((hs, ws), dtype=bool)
    for c in range(3):
        medc = float(np.median(hwc[..., c][fin]))
        pl = np.where(fin, hwc[..., c], medc).astype(np.float32)
        p_s = cv2.resize(pl, (ws, hs), interpolation=cv2.INTER_AREA)
        fin_s = np.isfinite(p_s)
        init_q = 32.0 if dome_dominant else 82.0
        keep = fin_s & (p_s <= float(np.nanpercentile(p_s, init_q)))
        bg_s = np.full_like(p_s, medc)
        for _ in range(3 if dome_dominant else 2):
            if int(keep.sum()) < 32:
                break
            kx, ky = nx[keep], ny[keep]
            if dome_dominant:
                X = np.column_stack([np.ones(int(keep.sum())), kx, ky])
                coef, *_ = np.linalg.lstsq(X, p_s[keep], rcond=None)
                bg_s = (coef[0] + coef[1] * nx + coef[2] * ny).astype(np.float32)
            else:
                X = np.column_stack([np.ones(int(keep.sum())), kx, ky, kx * kx, kx * ky, ky * ky])
                coef, *_ = np.linalg.lstsq(X, p_s[keep], rcond=None)
                bg_s = (
                    coef[0] + coef[1] * nx + coef[2] * ny
                    + coef[3] * nx * nx + coef[4] * nx * ny + coef[5] * ny * ny
                ).astype(np.float32)
            res_s = p_s - bg_s
            dark_r = res_s[fin_s & (res_s <= float(np.nanpercentile(res_s, 45.0)))] if dome_dominant else res_s[fin_s]
            m_r, mad_r = robust_med_mad(dark_r if dark_r.size >= 32 else res_s[fin_s])
            hi_k = 2.0 if dome_dominant else 2.4
            keep = fin_s & (res_s <= m_r + hi_k * mad_r) & (res_s >= m_r - 2.6 * mad_r)
        keep_all &= keep
        pl_f = pl - cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
        dx = np.abs(pl_f[:, 1:] - pl_f[:, :-1])
        dx_valid = dx[dx_fin_m] if dx_fin_m.any() else dx[np.isfinite(dx)]
        sig = max(1.4826 * (float(np.median(dx_valid)) if dx_valid.size else 1e-6) / math.sqrt(2.0), 1e-6)
        z_chs.append((pl_f / sig).astype(np.float32))

    z_max = np.maximum.reduce(z_chs)
    z_lum = (0.2126 * z_chs[0] + 0.7152 * z_chs[1] + 0.0722 * z_chs[2]).astype(np.float32)
    zl_s = cv2.GaussianBlur(z_lum, (0, 0), 10.0)
    zm_s = cv2.GaussianBlur(z_max, (0, 0), 7.0)
    if dome_dominant:
        keep_full = cv2.resize(keep_all.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        sky_ref = (keep_full & fin) if int((keep_full & fin).sum()) >= 256 else fin
        sl_m, sl_mad = robust_med_mad(zl_s[sky_ref])
        sm_m, sm_mad = robust_med_mad(zm_s[sky_ref])
        m_ext = (zl_s > sl_m + max(2.8 * sl_mad, 1.55)) | (zm_s > sm_m + max(3.2 * sm_mad, 1.85))
        m_dark = zl_s < sl_m - max(3.0 * sl_mad, 1.35)
    else:
        sl_m, sl_mad = robust_med_mad(zl_s[fin])
        sm_m, sm_mad = robust_med_mad(zm_s[fin])
        # Floor 1.35/1.60 pixel-sigma stops smooth 10px blurs from masking optical corner LP gradients as objects!
        m_ext = (zl_s > sl_m + max(2.4 * sl_mad, 1.35)) | (zm_s > sm_m + max(2.8 * sm_mad, 1.60))
        m_dark = zl_s < sl_m - max(2.6 * sl_mad, 1.05)
        # Drop disconnected border/corner dither ramps (M87 BR, M42 bot-rim) while keeping bright/interior objects
        iy0, iy1, ix0, ix1 = int(0.16 * h), int(0.84 * h), int(0.16 * w), int(0.84 * w)
        for mask_b, thr_z, neg in ((m_ext, 12.0, False), (m_dark, 8.0, True)):
            nl_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats((mask_b & fin).astype(np.uint8), connectivity=8)
            for cid in range(1, nl_e):
                x, y, cw, ch = int(st_e[cid, 0]), int(st_e[cid, 1]), int(st_e[cid, 2]), int(st_e[cid, 3])
                touches_border = (x <= 4) or (y <= 4) or (x + cw >= w - 4) or (y + ch >= h - 4)
                reaches_core = (x < ix1) and (x + cw > ix0) and (y < iy1) and (y + ch > iy0)
                if touches_border and (not reaches_core):
                    comp_m = lbl_e == cid
                    val_z = float(np.percentile(-zl_s[comp_m] if neg else zl_s[comp_m], 95.0))
                    if val_z < thr_z:
                        mask_b[comp_m] = False
    m_ext = cv2.dilate(m_ext.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    m_dark = cv2.dilate(m_dark.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0

    hp_sig_k = float(np.clip(0.0046 * m_dim, 4.0, 14.0))
    hp = z_lum - cv2.GaussianBlur(z_lum, (0, 0), hp_sig_k)
    _, hp_sig = robust_med_mad(hp[fin])
    stars_bin = ((hp > 5.0 * max(hp_sig, 0.5)) & fin).astype(np.uint8)
    star_dil_k = max(7, int(round(0.0055 * m_dim)) | 1)
    stars_dil = (cv2.dilate(stars_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (star_dil_k, star_dil_k))) > 0) & fin
    stars_wings, n_wing_stars, wing_extra_pct = _build_wing_scaled_star_mask(
        z_lum, stars_bin, fin, star_dil_k, m_dim, dome_dominant=dome_dominant
    )

    dil_ext_k = 17 if (not dome_dominant) else 15
    ext_dil = cv2.dilate((m_ext | m_dark).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_ext_k, dil_ext_k))) > 0
    obj_mask = ext_dil | stars_wings | (~fin)
    audit = {
        "dome_dominant": bool(dome_dominant),
        "obj_pct": round(100.0 * float(np.mean(obj_mask & fin)) / max(float(np.mean(fin)), 1e-6), 2),
        "n_wing_stars": int(n_wing_stars),
        "wing_extra_pct": float(wing_extra_pct),
    }
    return obj_mask, stars_dil, audit


def build_shared_object_mask(rgb_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build unified `(obj_mask, star_cores_mask)` across R, G, B with anti-gradient & anti-dome anchoring."""
    obj_mask, stars_dil, _ = build_shared_object_mask_with_audit(rgb_hwc)
    return obj_mask, stars_dil


def build_dither_rim_mask(
    fin: np.ndarray,
    rim_px: int = 48,
    frame_margin_px: int = 48,
) -> np.ndarray:
    """True on finite transition bands near NaN borders or within `frame_margin_px` of edges."""
    h, w = fin.shape
    fin_u8 = fin.astype(np.uint8)
    dist_to_nan = cv2.distanceTransform(fin_u8, distanceType=cv2.DIST_L2, maskSize=5)
    near_nan_rim = fin & (dist_to_nan <= float(max(rim_px, 0)))
    yy, xx = np.ogrid[:h, :w]
    near_edge = (
        (yy < frame_margin_px)
        | (yy >= h - frame_margin_px)
        | (xx < frame_margin_px)
        | (xx >= w - frame_margin_px)
    )
    return fin & (near_nan_rim | near_edge)


def exclude_dither_rim_for_border_guard(
    object_mask: np.ndarray,
    star_cores_mask: np.ndarray,
    fin: np.ndarray,
    rim_px: int = 64,
    frame_margin_px: int = 120,
) -> np.ndarray:
    """Release border/dither transition zones for `border_guard` while keeping star cores masked."""
    rim = build_dither_rim_mask(fin, rim_px=rim_px, frame_margin_px=frame_margin_px)
    return (object_mask & (~rim)) | (star_cores_mask & fin) | (~fin)


def measure_multiscale_sky_noise(
    rgb_hwc: np.ndarray,
    sig_hi_pre: float,
    obj_mask: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Measure post-denoise 1-px noise, dark-sky scatter, finite-safe 30-200px mottle, and `sigma_multi`."""
    hwc = np.asarray(rgb_hwc, dtype=np.float32)
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    lum = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float32)

    y0, y1, x0, x1 = h // 12, (11 * h) // 12, w // 12, (11 * w) // 12
    sub = lum[y0:y1, x0:x1]
    sub_fin = fin[y0:y1, x0:x1]
    sub_sky = sub_fin & (~obj_mask[y0:y1, x0:x1])
    sky_vals = sub[sub_sky] if int(sub_sky.sum()) >= 256 else sub[sub_fin]
    med0, mad0 = robust_med_mad(sky_vals)
    dark_vals = sky_vals[sky_vals <= med0 + 1.8 * mad0]
    sky_med, mad_post = robust_med_mad(dark_vals if dark_vals.size >= 64 else sky_vals)

    dx = np.abs(sub[:, 1:] - sub[:, :-1])
    dx_m = sub_sky[:, 1:] & sub_sky[:, :-1]
    dx_vals = dx[dx_m] if int(dx_m.sum()) >= 128 else dx[np.isfinite(dx)]
    sig_hi_post = max(1.4826 * (float(np.median(dx_vals)) if dx_vals.size else 1e-6) / math.sqrt(2.0), 1e-6)

    m_dim = min(h, w)
    bs_list = sorted({max(16, int(round(f * m_dim))) for f in (0.015, 0.030, 0.060)})
    mottle_scales: list[float] = []
    for bs in bs_list:
        bh, bw = sub.shape[0] // bs, sub.shape[1] // bs
        if bh < 3 or bw < 3:
            continue
        blk = sub[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
        f_blk = sub_fin[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
        m_blk = sub_sky[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
        fin_frac = np.mean(f_blk, axis=1)
        keep_b = (fin_frac >= 0.55) & (np.mean(m_blk, axis=1) >= 0.55)
        if int(keep_b.sum()) < 6:
            valid_blocks = fin_frac >= 0.55
            if int(valid_blocks.sum()) < 6:
                continue
            b_med = np.nanmedian(blk[valid_blocks], axis=1)
            b_med = b_med[np.isfinite(b_med)]
            if b_med.size < 6:
                continue
            q10, q45 = np.nanpercentile(b_med, [10.0, 45.0])
            vals_b = b_med[(b_med >= q10) & (b_med <= q45)]
        else:
            b_med = np.nanmedian(blk[keep_b], axis=1)
            b_med = b_med[np.isfinite(b_med)]
            if b_med.size < 6:
                continue
            q10, q65 = np.nanpercentile(b_med, [10.0, 65.0])
            vals_b = b_med[(b_med >= q10) & (b_med <= q65)]
        if len(vals_b) >= 6:
            _, b_mad = robust_med_mad(vals_b)
            mottle_scales.append(b_mad)

    sig_mottle = max(mottle_scales) if mottle_scales else mad_post
    sig_multi = math.sqrt(sig_hi_post ** 2 + (2.2 * sig_mottle) ** 2 + (0.28 * sig_hi_pre) ** 2)
    return sky_med, mad_post, sig_hi_post, sig_mottle, max(sig_multi, 1e-6)
