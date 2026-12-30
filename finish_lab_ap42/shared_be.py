"""Shared-mask multi-channel tiled background extraction and sky neutralization."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from border_guard import strip_border_coverage_ramp
from sky_mask import build_shared_object_mask_with_audit, robust_med_mad


def _noisechisel_tile_skewness_gate(
    rgb_hwc: np.ndarray,
    obj_mask: np.ndarray,
    fin: np.ndarray,
    tile_sz: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Reject background tiles whose within-tile mean-median skewness leaks signal (Akhlaghi 2019)."""
    h, w, _ = rgb_hwc.shape
    nty = max(1, -(-h // tile_sz))
    ntx = max(1, -(-w // tile_sz))
    min_px = max(32, (tile_sz * tile_sz) // 20)
    skews = np.full((nty, ntx), np.nan, dtype=np.float32)
    coords: list[tuple[int, int, int, int, int, int]] = []
    for iy in range(nty):
        y0, y1 = iy * tile_sz, min(h, (iy + 1) * tile_sz)
        for ix in range(ntx):
            x0, x1 = ix * tile_sz, min(w, (ix + 1) * tile_sz)
            m_t = fin[y0:y1, x0:x1] & (~obj_mask[y0:y1, x0:x1])
            cnt = int(m_t.sum())
            if cnt < min_px:
                continue
            max_sk = 0.0
            for c in range(3):
                vals = rgb_hwc[y0:y1, x0:x1, c][m_t]
                med_c, mad_c = robust_med_mad(vals)
                sk_c = (float(np.mean(vals)) - med_c) / max(mad_c, 1e-6)
                if abs(sk_c) > max_sk:
                    max_sk = abs(sk_c)
            skews[iy, ix] = max_sk
            coords.append((iy, ix, y0, y1, x0, x1))

    valid_sk = skews[np.isfinite(skews)]
    if valid_sk.size < 9:
        return obj_mask, {"n_tiles": int(valid_sk.size), "n_skew_rejected": 0}
    sk_m, sk_mad = robust_med_mad(valid_sk)
    thr = max(sk_m + 2.0 * sk_mad, 0.085)
    cand_bad = [(iy, ix, y0, y1, x0, x1) for (iy, ix, y0, y1, x0, x1) in coords if skews[iy, ix] > thr]
    max_reject = max(0, min(int(0.30 * valid_sk.size), int(valid_sk.size) - 16))
    if len(cand_bad) > max_reject:
        cand_bad.sort(key=lambda it: float(skews[it[0], it[1]]), reverse=True)
        cand_bad = cand_bad[:max_reject]

    be_mask = obj_mask.copy()
    for _, _, y0, y1, x0, x1 in cand_bad:
        be_mask[y0:y1, x0:x1] = True
    return be_mask, {"n_tiles": int(valid_sk.size), "n_skew_rejected": len(cand_bad)}


def extract_background_clean_with_audit(
    rgb_hwc: np.ndarray,
    hdr,
    *,
    is_diffuse: bool,
    log: logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Shared object/wing mask + NoiseChisel tile skewness gate + tiled BE + self-gated border cleanup."""
    del hdr, is_diffuse, log
    from astrostack.background import tiled_background

    hwc_pf = np.asarray(rgb_hwc, dtype=np.float32)
    fin = np.isfinite(hwc_pf).all(axis=2)
    h, w, _ = hwc_pf.shape
    m_dim = min(h, w)

    obj_mask, star_cores_mask, mask_audit = build_shared_object_mask_with_audit(hwc_pf)
    tile_frac = 0.14 if (mask_audit.get("dome_dominant") and m_dim >= 1200) else 0.125
    tile_hi = 320 if (mask_audit.get("dome_dominant") and m_dim >= 1200) else 256
    tile_sz = int(np.clip(round((tile_frac * m_dim) / 32.0) * 32, 192, tile_hi))
    be_mask, tile_audit = _noisechisel_tile_skewness_gate(hwc_pf, obj_mask, fin, tile_sz)

    out_hwc = np.empty_like(hwc_pf)
    if mask_audit.get("dome_dominant") and float(mask_audit.get("obj_pct", 0.0)) < 62.0:
        # Giant galaxy halos (M31): fit global deg=1 linear sky plane on darkest unmasked corners so +24 ADU arms survive!
        ds = 8
        hs, ws = max(16, h // ds), max(16, w // ds)
        yy, xx = np.mgrid[:hs, :ws]
        nx, ny = (xx / max(ws - 1, 1)) * 2.0 - 1.0, (yy / max(hs - 1, 1)) * 2.0 - 1.0
        import cv2 as _cv2
        sk_s = _cv2.resize((fin & (~be_mask)).astype(np.uint8), (ws, hs), interpolation=_cv2.INTER_NEAREST) > 0
        for c in range(3):
            pl = np.ascontiguousarray(hwc_pf[..., c], dtype=np.float32)
            fill_v = float(np.median(pl[fin])) if fin.any() else 0.0
            ps = _cv2.resize(np.where(fin, pl, fill_v).astype(np.float32), (ws, hs), interpolation=_cv2.INTER_AREA)
            keep = sk_s.copy() if int(sk_s.sum()) >= 32 else (_cv2.resize(fin.astype(np.uint8), (ws, hs), interpolation=_cv2.INTER_NEAREST) > 0)
            bg_s = np.full((hs, ws), fill_v, dtype=np.float32)
            for _ in range(3):
                if int(keep.sum()) < 16:
                    break
                kx, ky = nx[keep], ny[keep]
                coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(kx.size), kx, ky]), ps[keep], rcond=None)
                bg_s = (coef[0] + coef[1] * nx + coef[2] * ny).astype(np.float32)
                res = ps - bg_s
                m_r, mad_r = robust_med_mad(res[keep])
                k2 = sk_s & (res <= m_r + 1.5 * mad_r) & (res >= m_r - 2.4 * mad_r)
                if int(k2.sum()) >= 32:
                    keep = k2
            region_bg = _cv2.resize(bg_s, (w, h), interpolation=_cv2.INTER_LINEAR).astype(np.float32)
            bg_med = float(np.nanmedian(region_bg[fin])) if fin.any() else 0.0
            out_hwc[..., c] = np.where(fin, pl - (region_bg - np.float32(bg_med)), np.nan)
    else:
        for c in range(3):
            pl = np.ascontiguousarray(hwc_pf[..., c], dtype=np.float32)
            region_bg = tiled_background(pl, tile_size=tile_sz, sigma_clip=8.0, mask=be_mask)
            bg_med = float(np.nanmedian(region_bg)) if np.isfinite(region_bg).any() else 0.0
            out_hwc[..., c] = np.where(fin, pl - (region_bg - np.float32(bg_med)), np.nan)

    out_hwc = strip_border_coverage_ramp(
        out_hwc,
        obj_mask,
        star_cores_mask=star_cores_mask,
        chroma_only_if_covered=True,
    )
    be_audit: dict[str, Any] = {**mask_audit, **tile_audit, "tile_sz": tile_sz}
    return out_hwc, obj_mask, star_cores_mask, f"BE(shared{tile_sz}-NC)+EdgeSG", be_audit


def extract_background_clean(
    rgb_hwc: np.ndarray,
    hdr,
    *,
    is_diffuse: bool,
    log: logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Backwards-compatible wrapper returning `(out_hwc, obj_mask, star_cores_mask, be_tag)`."""
    out_hwc, obj_mask, star_cores_mask, be_tag, _ = extract_background_clean_with_audit(
        rgb_hwc, hdr, is_diffuse=is_diffuse, log=log
    )
    return out_hwc, obj_mask, star_cores_mask, be_tag


def neutralize_to_pedestal_exact(rgb_hwc: np.ndarray, target_ped: float, obj_mask: np.ndarray) -> np.ndarray:
    """Shift R, G, B sky medians onto exact `target_ped` using a symmetric clean-sky core."""
    arr = np.asarray(rgb_hwc, dtype=np.float32).copy()
    fin = np.isfinite(arr).all(axis=2)
    if not fin.any():
        return arr
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
    h, w = lum.shape
    int_m = np.zeros((h, w), dtype=bool)
    int_m[h // 10 : (9 * h) // 10, w // 10 : (9 * w) // 10] = True
    all_sky = fin & (~obj_mask)
    int_sky = fin & int_m & (~obj_mask)
    sky_cand = int_sky if int(int_sky.sum()) >= max(256, int(0.30 * int(all_sky.sum()))) else all_sky
    if int(sky_cand.sum()) < 256:
        sky_cand = fin & int_m
    lum_med, lum_mad = robust_med_mad(lum[sky_cand])
    clean_sky = sky_cand & (np.abs(lum - lum_med) <= 2.2 * lum_mad)
    if int(clean_sky.sum()) < 64:
        clean_sky = sky_cand
    for c in range(3):
        cm = float(np.median(arr[..., c][clean_sky]))
        arr[..., c] = np.where(fin, arr[..., c] + np.float32(target_ped - cm), np.nan)
    return arr
