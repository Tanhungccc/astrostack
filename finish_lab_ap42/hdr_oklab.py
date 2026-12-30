"""Edge-preserving Guided-Filter log-HDR compression and Oklab Adaptive-L0 gamut mapping."""
from __future__ import annotations

import math

import cv2
import numpy as np

# Exact Ottosson (2020 / 2021 precision) Oklab <-> Linear sRGB matrices
_SRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_OKLAB_TO_LMS = np.linalg.inv(_LMS_TO_OKLAB)
_LMS_TO_SRGB = np.linalg.inv(_SRGB_TO_LMS)


def _srgb_decode_unbounded(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return np.sign(v) * np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def _srgb_encode_01(v: np.ndarray, ceil_c: float) -> np.ndarray:
    c = np.clip(v, 0.0, 1.0)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(out, 0.0, float(ceil_c))


def guided_filter_2d(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """O(N) edge-preserving Guided Image Filter (He, Sun & Tang 2013, IEEE TPAMI)."""
    r = max(1, int(radius))
    k = (2 * r + 1, 2 * r + 1)
    g = np.asarray(guide, dtype=np.float32)
    p = np.asarray(src, dtype=np.float32)
    mean_I = cv2.boxFilter(g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    mean_Ip = cv2.boxFilter(g * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(g * g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
    a = cov_Ip / (var_I + np.float32(max(eps, 1e-8)))
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT101)
    return (mean_a * g + mean_b).astype(np.float32)


def guided_log_base_hdr_compress(
    rgb_hwc: np.ndarray,
    fin: np.ndarray,
    *,
    sky_med: float,
    sig_blk: float,
    is_split_starless: bool,
    star_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Durand & Dorsey (2002) + Guided Filter (He et al. 2013) base compression for extreme HDR cores."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    if not fin.any():
        return arr, {"hdr_guided_frac": 0.0}
    safe = np.where(fin[..., None], arr, np.float32(sky_med)).astype(np.float32)
    lum = (0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]).astype(np.float32)
    abv = np.maximum(lum - np.float32(sky_med), 0.0)
    abv_f = abv[fin]
    p9999 = float(np.percentile(abv_f, 99.99))
    p999 = float(np.percentile(abv_f, 99.9))
    p995 = float(np.percentile(abv_f, 99.5))
    snr_999 = p999 / max(sig_blk, 1e-6)
    snr_9999 = p9999 / max(sig_blk, 1e-6)
    dr_tail = p9999 / max(float(np.percentile(abv_f, 99.0)), sig_blk, 1e-6)
    if snr_999 < 25.0 or snr_9999 < 110.0 or dr_tail < 3.6:
        return arr, {"hdr_guided_frac": 0.0, "hdr_snr_top": round(snr_999, 1)}

    h, w = lum.shape
    m_dim = min(h, w)
    rad = int(np.clip(round((0.020 if is_split_starless else 0.012) * m_dim), 10, 44))
    s0 = max(14.0 * sig_blk, 0.08 * max(p995, float(np.percentile(abv_f, 98.0))), 1e-4)
    log_l = np.log1p(abv / np.float32(s0)).astype(np.float32)
    base = np.maximum(guided_filter_2d(log_l, log_l, radius=rad, eps=0.06 ** 2), 0.0)
    detail = log_l - base

    bright_b = base[fin & (abv > 14.0 * max(sig_blk, 1e-6))]
    if bright_b.size < 96:
        return arr, {"hdr_guided_frac": 0.0, "hdr_snr_top": round(snr_999, 1)}

    pct_b = 85.0
    snr_knee = 52.0
    b_knee = max(float(np.percentile(bright_b, pct_b)), math.log1p(snr_knee * max(sig_blk, 1e-6) / s0))
    over_b = fin & (base > b_knee)
    # Exclude compact isolated star cores (M45/Iris) while preserving extended diffuse cores (M42 Trapezium/M31 bulge)
    if star_mask is not None and np.any(star_mask):
        st_ex = cv2.dilate((np.asarray(star_mask) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        frac_over = float((over_b & (~st_ex)).sum()) / max(int(fin.sum()), 1)
    else:
        frac_over = float(over_b.sum()) / max(int(fin.sum()), 1)
    if frac_over < 0.00015:
        return arr, {"hdr_guided_frac": round(frac_over, 5), "hdr_snr_top": round(snr_999, 1)}

    span_b = np.float32(max(1.00 if is_split_starless else 1.45, (0.55 if is_split_starless else 0.68) * b_knee))
    d_b = np.maximum(base - np.float32(b_knee), 0.0)
    base_comp = np.where(over_b, np.float32(b_knee) + span_b * (1.0 - np.exp(-d_b / span_b)), base)
    # Attenuate both dark and bright fine detail proportionally when base compresses so cores don't amplify shot grain
    comp_ratio = np.clip(base_comp / np.maximum(base, 1e-5), 0.10, 1.0).astype(np.float32)
    safe_det = np.where(detail < 0.0, detail * comp_ratio, detail * np.sqrt(comp_ratio))
    log_new = np.maximum(base_comp + safe_det, 0.0)
    abv_new = np.float32(s0) * np.expm1(log_new)
    l_new = np.float32(sky_med) + abv_new

    w_mod = np.clip((base - np.float32(b_knee)) / np.float32(max(0.35, 0.25 * b_knee)), 0.0, 1.0)

    ratio_l = (l_new / np.maximum(lum, 1e-6)).astype(np.float32)
    scale_eff = (1.0 - w_mod) + w_mod * ratio_l
    out = safe * scale_eff[..., None]
    if not fin.all():
        out[~fin] = np.nan
    return out.astype(np.float32), {"hdr_guided_frac": round(frac_over, 5), "hdr_snr_top": round(snr_999, 1)}


def oklab_adaptive_l0_gamut_clip(
    rgb01: np.ndarray,
    fin: np.ndarray,
    *,
    ceil_c: float = 0.985,
    alpha: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Hue-constant Ottosson (2020) Oklab Adaptive-L0 gamut compression on over-range pixels only."""
    arr = np.asarray(rgb01, dtype=np.float32)
    c_hi = float(ceil_c)
    out = np.where(fin[..., None], np.clip(arr, 0.0, c_hi), np.nan).astype(np.float32)
    pk = np.max(np.where(fin[..., None], arr, 0.0), axis=2)
    mn = np.min(np.where(fin[..., None], arr, 0.0), axis=2)
    oog = fin & ((pk > c_hi) | (mn < 0.0))
    n_oog = int(oog.sum())
    if n_oog == 0:
        return out, 0

    ceil_lin = float(_srgb_decode_unbounded(np.array([c_hi], dtype=np.float64))[0])
    rgb_lin_norm = _srgb_decode_unbounded(arr[oog].astype(np.float64)) / max(ceil_lin, 1e-8)

    lms = rgb_lin_norm @ _SRGB_TO_LMS.T
    lab = np.cbrt(lms) @ _LMS_TO_OKLAB.T
    L1 = np.clip(lab[:, 0], 0.0, 1.0)
    a1, b1 = lab[:, 1], lab[:, 2]
    C1 = np.hypot(a1, b1)

    Ld = L1 - 0.5
    e1 = 0.5 + np.abs(Ld) + float(alpha) * C1
    disc = np.maximum(e1 * e1 - 2.0 * np.abs(Ld), 0.0)
    L0 = 0.5 * (1.0 + np.sign(Ld) * (e1 - np.sqrt(disc)))

    lo = np.zeros(n_oog, dtype=np.float64)
    hi = np.ones(n_oog, dtype=np.float64)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        Lt = L0 * (1.0 - mid) + L1 * mid
        lab_t = np.column_stack([Lt, mid * a1, mid * b1])
        lin_t = ((lab_t @ _OKLAB_TO_LMS.T) ** 3) @ _LMS_TO_SRGB.T
        inside = np.all((lin_t >= -1e-6) & (lin_t <= 1.0 + 1e-6), axis=1)
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)

    lab_fin = np.column_stack([L0 * (1.0 - lo) + L1 * lo, lo * a1, lo * b1])
    lin_fin = np.clip(((lab_fin @ _OKLAB_TO_LMS.T) ** 3) @ _LMS_TO_SRGB.T, 0.0, 1.0) * ceil_lin
    out[oog] = _srgb_encode_01(lin_fin, c_hi).astype(np.float32)
    return out, n_oog
