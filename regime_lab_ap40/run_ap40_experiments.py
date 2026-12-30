"""AP-40 Stage 1 Lab Harness: 26-feature extraction, real/substack CSV, strict LOOO
across 4 models, image-only vs image+meta ablation, OOD audit, and 4K CPU benchmark."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from astropy.io import fits
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = Path(r"D:\tapcode\regime_lab_ap40")

CLASSES = (
    "HDR_CORE",
    "REFLECTION_CLUSTER",
    "FAINT_EMISSION_LP",
    "COMPACT_GALAXY_STARFIELD",
)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

FEATURE_NAMES = [
    # A. Dynamic range & diffuse vs total bright tail (6)
    "log_snr_9999",
    "log_snr_999",
    "log_diff_9999",
    "log_diff_999",
    "log_diff_95",
    "tail_concentration",
    # B. Star-vs-diffuse morphology & connectivity (6)
    "hp_flux_frac",
    "core_diff_20sig_frac",
    "largest_cc_diff15_frac",
    "n_star_peaks_pct",
    "core_compactness",
    "diff_r20_r80",
    # C. Multi-scale DoG energy on half-res diffuse/star proxy (5)
    "log_dog_fine",
    "log_dog_mid",
    "log_dog_broad",
    "log_dog_mottle",
    "mid_to_broad_energy",
    # D. Diffuse & active chromaticity above background (5)
    "active_diff_4sig",
    "active_star_20sig",
    "rg_diff",
    "bg_diff",
    "rb_excess_contrast",
    # E. Session metadata (4)
    "is_lp_or_dual",
    "is_broadband",
    "log_star_density",
    "log_fwhm",
]
IMAGE_ONLY_IDX = list(range(22))

_LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_GW, _GH = 40, 24
_yy_bg, _xx_bg = np.mgrid[0:_GH, 0:_GW]
_xn_bg = ((_xx_bg - _GW * 0.5) / (_GW * 0.5)).ravel()
_yn_bg = ((_yy_bg - _GH * 0.5) / (_GH * 0.5)).ravel()
_POLY_A = np.stack([np.ones_like(_xn_bg), _xn_bg, _yn_bg, _xn_bg * _xn_bg, _yn_bg * _yn_bg, _xn_bg * _yn_bg], axis=-1).astype(np.float32)
_EYE6 = 1e-4 * np.eye(6, dtype=np.float32)


def _fast_poly_bg(lum: np.ndarray) -> np.ndarray:
    """Fit two-pass 2D quadratic sky plane on fixed 40x24 grid (~0.2 ms) to strip vignette corners."""
    th, tw = lum.shape
    sm = cv2.resize(lum, (_GW, _GH), interpolation=cv2.INTER_AREA)
    z = sm.ravel().astype(np.float32, copy=False)
    k1 = int(0.65 * z.size)
    q65 = float(np.partition(z, k1)[k1])
    keep = z <= q65
    if int(np.count_nonzero(keep)) < 12:
        return np.full((th, tw), float(np.median(z)), dtype=np.float32)
    Ak = _POLY_A[keep]
    coef = np.linalg.solve(Ak.T @ Ak + _EYE6, Ak.T @ z[keep])
    res = z - _POLY_A @ coef
    k2 = int(0.75 * res.size)
    keep2 = res <= float(np.partition(res, k2)[k2])
    if int(np.count_nonzero(keep2)) >= 12:
        A2 = _POLY_A[keep2]
        coef = np.linalg.solve(A2.T @ A2 + _EYE6, A2.T @ z[keep2])
    bg_sm = (_POLY_A @ coef).reshape(_GH, _GW).astype(np.float32)
    return cv2.resize(bg_sm, (tw, th), interpolation=cv2.INTER_LINEAR)


def _load_hwc_and_header(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header.copy()
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.moveaxis(arr, 0, -1)
    elif arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr, hdr


def _band_flags(filt_raw: str) -> tuple[float, float]:
    s = (filt_raw or "").strip().upper()
    if any(k in s for k in ("LP", "DUAL", "DUO", "L-EXTREME", "SV220", "CLS", "LPRO", "HA", "OIII")):
        return 1.0, 0.0
    if any(k in s for k in ("IRCUT", "IR-CUT", "UVIR", "UV/IR", "CLEAR", "LUM")):
        return 0.0, 1.0
    return 0.0, 0.0


def _part_qs(a: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    n = a.size
    ks = (n // 2, min(n - 1, int(0.95 * n)), min(n - 1, int(0.999 * n)), min(n - 1, int(0.9999 * n)))
    p = np.partition(a, ks)
    return float(p[ks[0]]), float(p[ks[1]]), float(p[ks[2]]), float(p[ks[3]]), p


def extract_features_and_ood(
    hwc: np.ndarray,
    *,
    filt: str = "",
    star_density: float | None = None,
    median_fwhm: float | None = None,
    downsample_mode: str = "nearest",
    long_side: int = 280,
) -> tuple[np.ndarray, bool, dict[str, float]]:
    """Single-pass scale-invariant 26 features + Chronos-D4 OOD integrity gate (<= 3.0 ms on 4K)."""
    h, w = hwc.shape[:2]
    y0 = int(round(0.06 * h)) if h >= 64 else 0
    x0 = int(round(0.06 * w)) if w >= 64 else 0
    crop = hwc[y0 : max(y0 + 1, h - y0), x0 : max(x0 + 1, w - x0)]
    ch, cw = crop.shape[:2]

    max_dim = max(ch, cw)
    s = float(long_side) / max_dim if max_dim > long_side else 1.0
    tw = max(16, int(round(cw * s)))
    th = max(16, int(round(ch * s)))

    if max_dim <= long_side:
        thumb = np.nan_to_num(crop, nan=0.0).astype(np.float32, copy=False)
    elif downsample_mode == "nearest":
        thumb = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST)
    elif downsample_mode == "stride4_area":
        step = max(1, int(math.floor(max_dim / 960.0)))
        thumb = cv2.resize(crop[::step, ::step], (tw, th), interpolation=cv2.INTER_AREA)
    elif downsample_mode == "blockmean8" and ch >= 128 and cw >= 128:
        bh = ch // 8
        bw = cw // 8
        blk = crop[: bh * 8, : bw * 8, :].reshape(bh, 8, bw, 8, 3)
        thumb = np.mean(blk, axis=(1, 3)).astype(np.float32, copy=False)
        if max(thumb.shape[:2]) > long_side:
            s2 = float(long_side) / max(thumb.shape[:2])
            thumb = cv2.resize(
                thumb,
                (max(16, int(round(thumb.shape[1] * s2))), max(16, int(round(thumb.shape[0] * s2)))),
                interpolation=cv2.INTER_AREA,
            )
    else:
        thumb = cv2.resize(np.nan_to_num(crop, nan=0.0).astype(np.float32, copy=False), (tw, th), interpolation=cv2.INTER_AREA)

    th, tw = thumb.shape[:2]
    lum_raw = (thumb @ _LUMA_W).astype(np.float32)
    nan_frac = 0.0
    if not np.isfinite(lum_raw.sum()):
        fin = np.isfinite(lum_raw)
        nan_frac = 1.0 - float(np.mean(fin))
        if nan_frac > 0.5 or not fin.any():
            return np.zeros(26, dtype=np.float32), False, {"nan_frac": nan_frac, "ch_diff": 0.0, "snr_9999": 0.0, "star_pk": 0.0}
        med_ok = float(np.median(lum_raw[fin]))
        thumb = np.where(fin[:, :, None], thumb, med_ok)
        lum_raw = np.where(fin, lum_raw, med_ok)

    # Mono check (R == G == B)
    sub_rgb = thumb[::4, ::4]
    ch_diff = float(np.max(np.abs(sub_rgb[..., 0] - sub_rgb[..., 1])) + np.max(np.abs(sub_rgb[..., 2] - sub_rgb[..., 1])))

    # Strip smooth corner vignette + compute single-pass diffuse vs star proxy
    bg = _fast_poly_bg(lum_raw)
    lum_flat = lum_raw - bg

    g15 = cv2.GaussianBlur(lum_flat, (0, 0), 1.5)
    hp = lum_flat - g15
    hp_sub = hp.ravel()[::4]
    hp_m = float(np.partition(hp_sub, hp_sub.size // 2)[hp_sub.size // 2])
    sig_hp = max(1.4826 * float(np.partition(np.abs(hp_sub - hp_m), hp_sub.size // 2)[hp_sub.size // 2]), 1e-9)

    med_h = cv2.medianBlur(lum_flat, 5)
    hp_star = lum_flat - med_h
    med_q = cv2.resize(med_h, (max(8, tw // 4), max(8, th // 4)), interpolation=cv2.INTER_AREA)
    bg20 = cv2.resize(cv2.GaussianBlur(med_q, (0, 0), 5.0), (tw, th), interpolation=cv2.INTER_LINEAR)
    diff_bgsub = med_h - bg20

    dh_m0, d_poly95, _, _, dh_p = _part_qs(med_h.ravel()[::4])
    dh_low = dh_p[: max(1, dh_p.size // 2)]
    sig_df = max(
        1.4826 * float(np.partition(np.abs(dh_low - float(np.mean(dh_low))), dh_low.size // 2)[dh_low.size // 2]) if dh_low.size >= 16 else sig_hp * 0.35,
        sig_hp * 0.25,
        1e-9,
    )

    b0_f, q95, q999, q9999, _ = _part_qs(lum_flat.ravel()[::2])
    snr_9999 = max((q9999 - b0_f) / sig_hp, 0.0)
    snr_999 = max((q999 - b0_f) / sig_hp, 0.0)
    tail_conc = max(q999 - q95, 0.0) / max(q999 - b0_f, sig_hp)

    star_pk = float(np.mean(hp_star > 6.0 * sig_hp))
    # Tier-1 fast OOD pass; Tier-2 stride-2 G-channel check only triggers on ~5% borderline/OOD cases
    is_valid = bool((ch_diff > 1e-5) and (snr_9999 >= 30.0) and (star_pk >= 0.0006))
    if (ch_diff > 1e-5) and (not is_valid) and min(ch, cw) >= 128:
        g2 = crop[::2, ::2, 1]
        g2m = float(np.median(g2[::4, ::4]))
        g2max = float(np.nanmax(g2))
        if np.isfinite(g2max) and np.isfinite(g2m):
            is_valid = bool((g2max / max(abs(g2m), 1e-6)) >= 2.2 or ((abs(g2m) < 50.0) and ((g2max - g2m) / sig_hp) >= 35.0))

    d0, dq95, dq999, dq9999, _ = _part_qs(diff_bgsub.ravel()[::2])
    diff_9999 = max((dq9999 - d0) / sig_df, 0.0)
    diff_999 = max((dq999 - d0) / sig_df, 0.0)
    poly_d95 = max(d_poly95 - dh_m0, 0.0) / sig_df
    diff_95 = max(max((dq95 - d0) / sig_df, 0.0), poly_d95)

    # Group B: Star-vs-diffuse morphology
    tot_pos = max(float(np.sum(np.maximum(lum_flat, 0.0))), 1e-6)
    hp_flux_frac = float(np.clip(np.sum(np.maximum(hp_star, 0.0)) / tot_pos, 0.0, 1.0))

    d_snr_map = np.maximum(diff_bgsub - d0, 0.0) / sig_df
    core_diff_20sig = float(np.mean(d_snr_map >= 20.0))
    cc_mask = (d_snr_map >= 15.0).astype(np.uint8)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cc_mask, connectivity=8)
    largest_cc_frac = 0.0
    compactness = 0.0
    if n_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx_max = int(np.argmax(areas))
        max_area = int(areas[idx_max])
        largest_cc_frac = float(max_area / max(cc_mask.size, 1))
        bw_c = max(int(stats[1 + idx_max, cv2.CC_STAT_WIDTH]), 1)
        bh_c = max(int(stats[1 + idx_max, cv2.CC_STAT_HEIGHT]), 1)
        compactness = float(max_area / float(bw_c * bh_c))

    n_star_peaks_pct = float(np.mean(hp_star > 8.0 * sig_hp) * 100.0)

    py, px = np.unravel_index(int(np.argmax(med_h)), med_h.shape)
    yy, xx = np.ogrid[:th, :tw]
    rr_int = np.hypot(yy - py, xx - px).astype(np.int32)
    rmax = max(int(0.40 * min(th, tw)), 4)
    in_w = rr_int <= rmax
    if in_w.any():
        rad_hist = np.bincount(rr_int[in_w], weights=np.maximum(diff_bgsub[in_w], 0.0), minlength=rmax + 1)
        tot_r = float(np.sum(rad_hist))
        if tot_r > 1e-9:
            cs = np.cumsum(rad_hist)
            r20 = float(np.searchsorted(cs, 0.20 * tot_r))
            r80 = max(float(np.searchsorted(cs, 0.80 * tot_r)), 1.0)
            radial_r20_r80 = float(r20 / r80)
        else:
            radial_r20_r80 = 0.25
    else:
        radial_r20_r80 = 0.25

    # Group C: Multi-scale DoG (heavy sigmas done at 1/2 scale)
    g35 = cv2.GaussianBlur(lum_flat, (0, 0), 3.5)
    g8 = cv2.resize(
        cv2.GaussianBlur(cv2.resize(lum_flat, (max(8, tw // 2), max(8, th // 2)), interpolation=cv2.INTER_AREA), (0, 0), 4.0),
        (tw, th),
        interpolation=cv2.INTER_LINEAR,
    )
    dog_fine = float(np.std(hp.ravel()[::4]) / sig_hp)
    dog_mid = float(np.std((g15 - g35).ravel()[::4]) / sig_hp)
    dog_broad = float(np.std((g35 - g8).ravel()[::4]) / sig_hp)
    dog_mottle = float(np.std((g8 - bg20).ravel()[::4]) / sig_hp)
    mid_to_broad = float(dog_mid / max(dog_broad + dog_mottle, 1e-6))

    # Group D: Diffuse & active chromaticity above sky
    active_diff_4 = float(np.mean(d_snr_map >= 4.0))
    active_star_20 = float(np.mean((lum_flat - b0_f) > 20.0 * sig_hp))

    hw_c, hh_c = max(8, tw // 2), max(8, th // 2)
    med_rgb = cv2.medianBlur(cv2.resize(thumb, (hw_c, hh_c), interpolation=cv2.INTER_AREA), 5)
    flat_r = med_rgb.reshape(-1, 3)[::2]
    sky_rgb = np.partition(flat_r, flat_r.shape[0] // 4, axis=0)[flat_r.shape[0] // 4].astype(np.float32)
    rel_rgb = med_rgb - sky_rgb[None, None, :]
    d_snr_c = d_snr_map[::2, ::2][:hh_c, :hw_c]

    m_sig = d_snr_c >= 3.0
    if np.count_nonzero(m_sig) >= 4:
        pts_m = rel_rgb[m_sig]
        r_m, g_m, b_m = np.median(pts_m, axis=0).tolist()
        rg_diff = float(np.clip(r_m / max(abs(g_m), sig_df), -2.0, 6.0))
        bg_diff = float(np.clip(b_m / max(abs(g_m), sig_df), -2.0, 6.0))
        rb_halo = (b_m - r_m) / max(abs(r_m) + abs(b_m) + abs(g_m), sig_df)
    else:
        rg_diff, bg_diff, rb_halo = 1.0, 1.0, 0.0

    m_all_act = d_snr_c >= 1.5
    if np.count_nonzero(m_all_act) >= 8 and np.count_nonzero(m_sig) >= 4:
        pts_a = rel_rgb[m_all_act]
        r_a, g_a, b_a = np.median(pts_a, axis=0).tolist()
        rb_base = (b_a - r_a) / max(abs(r_a) + abs(b_a) + abs(g_a), sig_df)
        rb_contrast = float(np.clip(rb_halo - rb_base, -2.0, 2.0))
    else:
        rb_contrast = float(np.clip(rb_halo, -2.0, 2.0))

    # Group E: Session metadata
    is_lp, is_bb = _band_flags(filt)
    if star_density is None:
        star_density = float(np.sum(hp_star > 6.0 * sig_hp) / max((h * w) / 1e6, 0.1))
    if median_fwhm is None:
        median_fwhm = 3.5

    vec = np.array([
        math.log1p(snr_9999),
        math.log1p(snr_999),
        math.log1p(diff_9999),
        math.log1p(diff_999),
        math.log1p(diff_95),
        tail_conc,
        hp_flux_frac,
        core_diff_20sig,
        largest_cc_frac,
        n_star_peaks_pct,
        compactness,
        radial_r20_r80,
        math.log1p(max(dog_fine, 0.0)),
        math.log1p(max(dog_mid, 0.0)),
        math.log1p(max(dog_broad, 0.0)),
        math.log1p(max(dog_mottle, 0.0)),
        float(np.clip(mid_to_broad, 0.0, 10.0)),
        active_diff_4,
        active_star_20,
        rg_diff,
        bg_diff,
        rb_contrast,
        is_lp,
        is_bb,
        math.log1p(max(float(star_density), 0.0)),
        math.log1p(max(float(median_fwhm), 0.0)),
    ], dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    return vec, is_valid, {"nan_frac": nan_frac, "ch_diff": ch_diff, "snr_9999": snr_9999, "star_pk": star_pk}


def extract_features_26(
    hwc: np.ndarray,
    *,
    filt: str = "",
    star_density: float | None = None,
    median_fwhm: float | None = None,
    downsample_mode: str = "nearest",
) -> np.ndarray:
    return extract_features_and_ood(
        hwc,
        filt=filt,
        star_density=star_density,
        median_fwhm=median_fwhm,
        downsample_mode=downsample_mode,
    )[0]


def build_dataset_catalog() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Curate deduplicated valid multi-depth masters per object_id + separate OOD pool."""
    # Explicit curated manifest verified against audit_dataset_pool + substacks
    valid_entries: list[tuple[str, str, Path, str | None]] = []

    def add(obj: str, label: str, p: Path, filt_override: str | None = None):
        if p.is_file():
            valid_entries.append((obj, label, p, filt_override))

    AM = Path(r"D:\tapcode\datasets\astro_masters")
    AC = Path(r"D:\tapcode\datasets\astro_masters_cloud")
    SS = LAB_DIR / "substacks"
    BC = Path(r"D:\tmp\alcyone_lab_v10\b_cache")
    TR = Path(r"D:\tmp\alcyone_lab_v10\pairs\train")

    # 1. HDR_CORE (M42, M8, M20)
    for fn in ("M42_master.fits", "M42_master_v3.fits"):
        add("M42", "HDR_CORE", AM / fn)
    add("M42", "HDR_CORE", Path(r"D:\tmp\alcyone_lab_v10\pairs\stress_eval\M42_stress20.fits"))
    add("M42", "HDR_CORE", SS / "M42_sub15.fits")
    add("M42", "HDR_CORE", SS / "M42_sub35.fits")

    add("M8", "HDR_CORE", AC / "M_8_442x10sec_T41degC_2026-05-22.fit")
    add("M8", "HDR_CORE", AC / "Stacked_52_M_8_10.0s_LP_20260724-201402.fit")
    add("M8", "HDR_CORE", AC / "Stacked_73_M_8_10.0s_LP_20260721-203511.fit")

    add("M20", "HDR_CORE", AC / "Stacked_209_M_20_10.0s_LP_20260721-213001.fit")

    # 2. REFLECTION_CLUSTER (M45, NGC7023, IC4592)
    add("M45", "REFLECTION_CLUSTER", AM / "M45_master_v2.fits")
    add("M45", "REFLECTION_CLUSTER", AM / "M45_master_v3.fits")
    add("M45", "REFLECTION_CLUSTER", BC / "M45_93060049cb2f7938_B_lin.fits")
    add("M45", "REFLECTION_CLUSTER", SS / "M45_sub15.fits")
    add("M45", "REFLECTION_CLUSTER", SS / "M45_sub35.fits")

    for fn in ("ngc7023_821_fused_kappa_star.fits", "ngc7023_821_fused_kappa_trans.fits", "ngc7023_821_tiled_winsor.fits", "ngc7023_825_fused_kappa.fits"):
        add("NGC7023", "REFLECTION_CLUSTER", AM / fn, "IRCUT")
    for p in sorted(BC.glob("NGC7023_*.fits")):
        add("NGC7023", "REFLECTION_CLUSTER", p)
    for p in sorted(TR.glob("NGC7023_*.fits")):
        add("NGC7023", "REFLECTION_CLUSTER", p)

    add("IC4592", "REFLECTION_CLUSTER", AC / "IC_4592_60f_IRCUT_astrostack.fit")

    # 3. FAINT_EMISSION_LP (NGC7293, C34, M16, M17, M27, NGC2237, NGC6888, M1)
    for fn in ("ngc7293_825_star_2key.fits", "ngc7293_f50_star_fixed_ab.fits", "ngc7293_f50_translation_ab.fits", "p04_fused_kappa_200.fits", "p04_tiled_winsor_200.fits"):
        add("NGC7293", "FAINT_EMISSION_LP", AM / fn, "LP")
    for p in sorted(BC.glob("NGC7293_*.fits")):
        add("NGC7293", "FAINT_EMISSION_LP", p)
    add("NGC7293", "FAINT_EMISSION_LP", SS / "NGC7293_sub15.fits")
    add("NGC7293", "FAINT_EMISSION_LP", SS / "NGC7293_sub35.fits")

    add("C34", "FAINT_EMISSION_LP", Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"))
    add("C34", "FAINT_EMISSION_LP", Path(r"D:\tmp\audit_bg_edge\C34_LP\C34_LP_raw.fits"))
    add("C34", "FAINT_EMISSION_LP", SS / "C34_sub15.fits")
    add("C34", "FAINT_EMISSION_LP", SS / "C34_sub35.fits")

    for fn in ("Eagle_master_v3.fits", "_diag_eagle_20.fits", "_diag_eagle_sharp25.fits", "_diag_eagle_window.fits"):
        add("M16", "FAINT_EMISSION_LP", AM / fn)
    for p in sorted(BC.glob("M16_*.fits")):
        add("M16", "FAINT_EMISSION_LP", p)
    for p in sorted(TR.glob("M16_*.fits")):
        if "N20_02" not in p.name:  # pk/sky=0 invalid split
            add("M16", "FAINT_EMISSION_LP", p)

    add("M17", "FAINT_EMISSION_LP", AC / "Stacked_30_M_17_10.0s_LP_20260724-203226.fit")
    add("M17", "FAINT_EMISSION_LP", AC / "Stacked_38_M_17_10.0s_LP_20260725-000010.fit")
    add("M27", "FAINT_EMISSION_LP", AC / "M_27_57f_LP_astrostack.fit")
    add("NGC2237", "FAINT_EMISSION_LP", AC / "NGC_2237_55f_LP_astrostack.fit")
    add("NGC6888", "FAINT_EMISSION_LP", AC / "NGC_6888_14f_LP_astrostack.fit")
    add("M1", "FAINT_EMISSION_LP", AC / "Stacked_9_M_1_10.0s_LP_20261107-233144.fit")

    # 4. COMPACT_GALAXY_STARFIELD (M87, M33, M31, M84, MilkyWay, C6)
    for fn in ("M87_master.fits", "M87_master_v2.fits", "M87_master_v3.fits"):
        add("M87", "COMPACT_GALAXY_STARFIELD", AM / fn)
    add("M87", "COMPACT_GALAXY_STARFIELD", SS / "M87_sub15.fits")
    add("M87", "COMPACT_GALAXY_STARFIELD", SS / "M87_sub35.fits")

    for fn in ("m33_987_fused_kappa_star.fits", "M33_fresh.fits", "_m33_279_rgb_addscale.fits", "_m33_279_scalar_addscale.fits"):
        add("M33", "COMPACT_GALAXY_STARFIELD", AM / fn, "IRCUT")
    for p in sorted(BC.glob("M33_*.fits")):
        add("M33", "COMPACT_GALAXY_STARFIELD", p)
    for p in sorted(TR.glob("M33_*.fits")):
        add("M33", "COMPACT_GALAXY_STARFIELD", p)

    add("M31", "COMPACT_GALAXY_STARFIELD", AC / "M_31_1548x10sec_T40degC_2026-07-23.fit")
    add("M84", "COMPACT_GALAXY_STARFIELD", AC / "M_84_60f_IRCUT_astrostack.fit")

    for fn in ("MilkyWay_master.fits", "MilkyWay_master_v2.fits"):
        add("MilkyWay", "COMPACT_GALAXY_STARFIELD", AM / fn, "IRCUT")
    add("MilkyWay", "COMPACT_GALAXY_STARFIELD", SS / "MilkyWay_sub15.fits")
    add("MilkyWay", "COMPACT_GALAXY_STARFIELD", SS / "MilkyWay_sub35.fits")

    add("C6", "COMPACT_GALAXY_STARFIELD", AC / "Stacked_25_C_6_10.0s_IRCUT_20260724-195413.fit")

    valid_rows = []
    seen_sigs = set()
    for obj, label, p, f_ov in valid_entries:
        arr, hdr = _load_hwc_and_header(p)
        filt = f_ov if f_ov is not None else str(hdr.get("FILTER", ""))
        vec, ok_ood, ood_info = extract_features_and_ood(arr, filt=filt)
        sig_key = (obj, tuple(np.round(vec[:12], 3).tolist()))
        if sig_key in seen_sigs:
            continue
        seen_sigs.add(sig_key)
        row = {
            "file": str(p),
            "name": p.name,
            "object_id": obj,
            "label": label,
            "filter": filt,
            "integrity_ok": ok_ood,
            "snr_9999_ood": round(ood_info["snr_9999"], 2),
        }
        for fname, val in zip(FEATURE_NAMES, vec):
            row[fname] = float(val)
        valid_rows.append(row)

    # OOD & broken-master suite
    ood_paths = [
        ("OOD_NOSTAR_NGC7293_v1", AM / "NGC7293_master.fits", "LP"),
        ("OOD_NOSTAR_NGC7293_v2", AM / "NGC7293_master_v2.fits", "LP"),
        ("OOD_NOSTAR_NGC7293_fixed", AM / "ngc7293_825_star_fixed.fits", "LP"),
        ("OOD_NOSTAR_Eagle_v1", AM / "Eagle_master.fits", "LP"),
        ("OOD_NOSTAR_M42_v2", AM / "M42_master_v2.fits", "LP"),
        ("OOD_MONO_M101_legacy_r", Path(r"D:\tapcode\datasets\data_sources\legacy_M101_r.fits"), ""),
        ("OOD_MONO_M101_ps1_g", Path(r"D:\tapcode\datasets\data_sources\ps1_M101_g.fits"), ""),
    ]
    ood_rows = []
    for ood_name, p, filt in ood_paths:
        if not p.is_file():
            continue
        arr, _ = _load_hwc_and_header(p)
        vec, ok_ood, _ = extract_features_and_ood(arr, filt=filt)
        row = {"file": str(p), "name": ood_name, "object_id": ood_name, "label": "OOD", "filter": filt, "integrity_ok": ok_ood}
        for fname, val in zip(FEATURE_NAMES, vec):
            row[fname] = float(val)
        ood_rows.append(row)
    # Synthetic pure flat and pure Gaussian noise
    rng = np.random.default_rng(42)
    for sname, sarr in [
        ("OOD_SYNTH_FLAT", np.full((512, 512, 3), 1200.0, dtype=np.float32)),
        ("OOD_SYNTH_NOISE", rng.normal(1200.0, 12.0, size=(512, 512, 3)).astype(np.float32)),
    ]:
        vec, ok_ood, _ = extract_features_and_ood(sarr, filt="IRCUT")
        row = {"file": sname, "name": sname, "object_id": sname, "label": "OOD", "filter": "IRCUT", "integrity_ok": ok_ood}
        for fname, val in zip(FEATURE_NAMES, vec):
            row[fname] = float(val)
        ood_rows.append(row)

    return valid_rows, ood_rows


def build_synthetic_physics_priors(seed: int = 123) -> list[dict[str, Any]]:
    """Generate 64 independent astrophysics scenes strictly for TRAIN folds (zero real-data leakage)."""
    rng = np.random.default_rng(seed)
    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rows: list[dict[str, Any]] = []

    def _add_stars(img: np.ndarray, n_stars: int, peak_lo: float, peak_hi: float, blue_bias: float = 0.0):
        # Vectorized Moffat-like star stamp placement
        sy = rng.integers(8, H - 8, size=n_stars)
        sx = rng.integers(8, W - 8, size=n_stars)
        amps = rng.lognormal(mean=np.log(peak_lo), sigma=0.85, size=n_stars).clip(peak_lo * 0.4, peak_hi)
        rads = rng.uniform(1.1, 2.2, size=n_stars)
        for y0, x0, amp, rad in zip(sy, sx, amps, rads):
            y1, y2 = max(0, int(y0) - 5), min(H, int(y0) + 6)
            x1, x2 = max(0, int(x0) - 5), min(W, int(x0) + 6)
            r2 = (yy[y1:y2, x1:x2] - y0) ** 2 + (xx[y1:y2, x1:x2] - x0) ** 2
            prof = amp / (1.0 + r2 / (rad * rad)) ** 2.3
            c_r = float(rng.uniform(0.85, 1.15))
            c_g = float(rng.uniform(0.95, 1.10))
            c_b = float(rng.uniform(0.85, 1.15) + blue_bias)
            img[y1:y2, x1:x2, 0] += prof * c_r
            img[y1:y2, x1:x2, 1] += prof * c_g
            img[y1:y2, x1:x2, 2] += prof * c_b

    for idx in range(16):
        # 1. HDR_CORE: genuine bright emission core (c20 >= 0.002) -> never overlaps faint M16/Eagle
        sig = float(rng.uniform(5.0, 20.0))
        img = rng.normal(1200.0, sig, size=(H, W, 3)).astype(np.float32)
        cy, cx = float(rng.uniform(0.32 * H, 0.68 * H)), float(rng.uniform(0.32 * W, 0.68 * W))
        r_core = float(rng.uniform(12.0, 28.0))
        core_amp = float(rng.uniform(110.0, 380.0) * sig)
        core = core_amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * r_core * r_core))
        halo = 0.25 * core_amp * np.exp(-(((yy - cy) * 0.7) ** 2 + ((xx - cx) * 0.5) ** 2) / (2.0 * (2.6 * r_core) ** 2))
        fil = np.sin(0.07 * xx + 0.04 * yy) * np.cos(0.05 * yy - 0.03 * xx)
        neb = core + np.maximum(halo * (0.7 + 0.5 * fil), 0.0)
        img[..., 0] += neb * float(rng.uniform(1.6, 3.2))
        img[..., 1] += neb * 1.0
        img[..., 2] += neb * float(rng.uniform(0.8, 1.3))
        _add_stars(img, int(rng.integers(25 if idx % 4 == 0 else 55, 70 if idx % 4 == 0 else 140)), 14.0 * sig if idx % 4 == 0 else 25.0 * sig, 220.0 * sig if idx % 4 == 0 else 450.0 * sig)
        vec, ok_ood, _ = extract_features_and_ood(img, filt="LP", long_side=280)
        r = {"name": f"SYNTH_HDR_{idx}", "object_id": f"SYNTH_HDR_{idx}", "label": "HDR_CORE", "filter": "LP", "integrity_ok": ok_ood}
        for fn, val in zip(FEATURE_NAMES, vec): r[fn] = float(val)
        rows.append(r)

        # 2. REFLECTION_CLUSTER: Pleiades/Iris bright blue cluster halos + wide faint reflection dust clouds
        sig = float(rng.uniform(6.0, 26.0))
        img = rng.normal(1350.0, sig, size=(H, W, 3)).astype(np.float32)
        g_bias = float(rng.uniform(0.95, 1.25))
        if idx % 3 == 0:
            # Wide broad reflection dust cloud (30-50% frame) + bright foreground cluster stars (IC 4592 style physics)
            dust = np.zeros((H, W), dtype=np.float32)
            for _ in range(3):
                dy, dx = float(rng.uniform(0.2 * H, 0.8 * H)), float(rng.uniform(0.2 * W, 0.8 * W))
                dr = float(rng.uniform(35.0, 75.0))
                dust += float(rng.uniform(5.0, 11.0) * sig) * np.exp(-((yy - dy) ** 2 + (xx - dx) ** 2) / (2.0 * dr * dr))
            img[..., 0] += dust * 0.95
            img[..., 1] += dust * g_bias
            img[..., 2] += dust * float(rng.uniform(0.95, 1.35))
            _add_stars(img, int(rng.integers(65, 130)), 25.0 * sig, 350.0 * sig, blue_bias=0.25)
        else:
            # Bright cluster reflection halos (M45/NGC7023 style)
            n_cl = int(rng.integers(1, 5))
            for _ in range(n_cl):
                cy2, cx2 = float(rng.uniform(0.2 * H, 0.8 * H)), float(rng.uniform(0.2 * W, 0.8 * W))
                rh = float(rng.uniform(8.0, 22.0))
                ha = float(rng.uniform(30.0, 140.0) * sig)
                hl = ha * np.exp(-((yy - cy2) ** 2 + (xx - cx2) ** 2) / (2.0 * rh * rh))
                img[..., 0] += hl * 0.82
                img[..., 1] += hl * g_bias
                img[..., 2] += hl * float(rng.uniform(1.15, 1.85))
                r2 = (yy - cy2) ** 2 + (xx - cx2) ** 2
                img[..., :] += (ha * 9.0 / (1.0 + r2 / 3.0) ** 2.2)[..., None] * np.array([0.85, 1.0, 1.45], np.float32)
            _add_stars(img, int(rng.integers(85, 180)), 80.0 * sig, 3500.0 * sig, blue_bias=0.25)
        vec, ok_ood, _ = extract_features_and_ood(img, filt="IRCUT", long_side=280)
        r = {"name": f"SYNTH_REFL_{idx}", "object_id": f"SYNTH_REFL_{idx}", "label": "REFLECTION_CLUSTER", "filter": "IRCUT", "integrity_ok": ok_ood}
        for fn, val in zip(FEATURE_NAMES, vec): r[fn] = float(val)
        rows.append(r)

        # 3. FAINT_EMISSION_LP: Helix ring / Cygnus wisps / Eagle filaments
        sig = float(rng.uniform(5.0, 30.0))
        img = rng.normal(1200.0, sig, size=(H, W, 3)).astype(np.float32)
        cy3, cx3 = float(rng.uniform(0.3 * H, 0.7 * H)), float(rng.uniform(0.3 * W, 0.7 * W))
        rad = np.hypot(yy - cy3, xx - cx3)
        r0 = float(rng.uniform(22.0, 52.0))
        ring = float(rng.uniform(4.0, 15.0) * sig) * np.exp(-((rad - r0) ** 2) / (2.0 * 9.0 ** 2))
        img[..., 0] += ring * float(rng.uniform(1.3, 2.8))
        img[..., 1] += ring * 1.0
        img[..., 2] += ring * float(rng.uniform(0.8, 1.5))
        _add_stars(img, int(rng.integers(40, 120)), 18.0 * sig, 350.0 * sig)
        vec, ok_ood, _ = extract_features_and_ood(img, filt="LP", long_side=280)
        r = {"name": f"SYNTH_FEM_{idx}", "object_id": f"SYNTH_FEM_{idx}", "label": "FAINT_EMISSION_LP", "filter": "LP", "integrity_ok": ok_ood}
        for fn, val in zip(FEATURE_NAMES, vec): r[fn] = float(val)
        rows.append(r)

        # 4. COMPACT_GALAXY_STARFIELD: compact M87 elliptical, M31/M33 spiral bulge, or bare MilkyWay/C6 starfield
        sig = float(rng.uniform(8.0, 45.0))
        img = rng.normal(1500.0, sig, size=(H, W, 3)).astype(np.float32)
        mode_g = idx % 3
        if mode_g == 0:
            # Compact faint elliptical (M87/M84 style)
            cy4, cx4 = float(rng.uniform(0.35 * H, 0.65 * H)), float(rng.uniform(0.35 * W, 0.65 * W))
            re = float(rng.uniform(5.0, 12.0))
            rg_rad = np.hypot(yy - cy4, (xx - cx4) / float(rng.uniform(0.7, 1.0)))
            gal = float(rng.uniform(8.0, 24.0) * sig) * np.exp(-(rg_rad / re) ** 0.75)
            img[..., 0] += gal * 1.15; img[..., 1] += gal * 1.0; img[..., 2] += gal * float(rng.uniform(0.85, 1.35))
        elif mode_g == 1:
            # Bright spiral bulge+disk (M31/M33 style)
            cy4, cx4 = float(rng.uniform(0.35 * H, 0.65 * H)), float(rng.uniform(0.35 * W, 0.65 * W))
            re = float(rng.uniform(12.0, 26.0))
            rg_rad = np.hypot(yy - cy4, (xx - cx4) / float(rng.uniform(0.45, 0.85)))
            gal = float(rng.uniform(45.0, 150.0) * sig) * np.exp(-(rg_rad / re) ** 0.75)
            img[..., 0] += gal * 1.25; img[..., 1] += gal * 1.0; img[..., 2] += gal * 0.70
        _add_stars(img, int(rng.integers(45, 130)), 15.0 * sig, 300.0 * sig)
        vec, ok_ood, _ = extract_features_and_ood(img, filt="IRCUT", long_side=280)
        r = {"name": f"SYNTH_GAL_{idx}", "object_id": f"SYNTH_GAL_{idx}", "label": "COMPACT_GALAXY_STARFIELD", "filter": "IRCUT", "integrity_ok": ok_ood}
        for fn, val in zip(FEATURE_NAMES, vec): r[fn] = float(val)
        rows.append(r)

    return rows


# ---------------- 4 Models (Pure Python / PyTorch, reproducible) ---------------- #

class LinearBaselineNet(nn.Module):
    def __init__(self, d_in: int, n_cls: int = 4):
        super().__init__()
        self.fc = nn.Linear(d_in, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class LogisticResidualNet(nn.Module):
    def __init__(self, d_in: int, h_dim: int, n_cls: int = 4):
        super().__init__()
        self.skip = nn.Linear(d_in, n_cls)
        self.fc1 = nn.Linear(d_in, h_dim)
        self.fc2 = nn.Linear(h_dim, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + 0.5 * self.fc2(F.gelu(self.fc1(x)))


def _fit_torch_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    kind: str,
    seed: int = 42,
) -> tuple[Any, float]:
    torch.manual_seed(seed)
    d_in = X_tr.shape[1]
    if kind == "linear":
        model = LinearBaselineNet(d_in)
        wd = 5e-2
        epochs = 350
    elif kind == "mlp16":
        model = LogisticResidualNet(d_in, 16)
        wd = 8e-2
        epochs = 380
    elif kind == "mlp32":
        model = LogisticResidualNet(d_in, 32)
        wd = 10e-2
        epochs = 380
    else:
        raise ValueError(kind)

    # Inverse-frequency class weighting bounded [0.7, 2.2] so minority 3-object class is balanced
    counts = np.bincount(y_tr, minlength=4).astype(np.float32)
    weights = np.clip(len(y_tr) / np.maximum(4.0 * counts, 1.0), 0.7, 2.2)
    cw = torch.tensor(weights, dtype=torch.float32)

    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=wd)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(xt)
        loss = F.cross_entropy(logits, yt, weight=cw)
        loss.backward()
        opt.step()

    model.eval()
    # Fit scalar temperature T >= 0.8 via NLL minimization on train logits (with smoothing 0.05)
    with torch.no_grad():
        tr_logits = model(xt)
    best_t, best_nll = 1.0, 1e9
    soft_targets = F.one_hot(yt, 4).float() * 0.92 + 0.02
    for t in np.linspace(0.8, 3.0, 45):
        lp = F.log_softmax(tr_logits / float(t), dim=-1)
        nll = float(-(soft_targets * lp).sum(dim=-1).mean())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return model, best_t


class ShallowNode:
    __slots__ = ("feat", "thr", "left", "right", "val")

    def __init__(self, feat=-1, thr=0.0, left=None, right=None, val=0.0):
        self.feat = feat
        self.thr = thr
        self.left = left
        self.right = right
        self.val = val


def _fit_cart(X: np.ndarray, r: np.ndarray, depth: int, max_depth: int, min_leaf: int = 3) -> ShallowNode:
    if depth >= max_depth or len(X) < 2 * min_leaf or float(np.var(r)) < 1e-10:
        return ShallowNode(val=float(np.mean(r)))
    best_gain = 0.0
    best_f = -1
    best_thr = 0.0
    tot_sum = float(np.sum(r))
    tot_n = len(r)
    parent_score = (tot_sum * tot_sum) / tot_n
    # Fast vectorized quantile candidate scan (16 bins -> 20x faster than full N scan)
    qs = np.linspace(0.08, 0.92, 16)
    for j in range(X.shape[1]):
        col = X[:, j]
        thrs = np.unique(np.quantile(col, qs))
        if thrs.size == 0:
            continue
        masks = col[:, None] <= thrs[None, :]  # (N, B)
        n_l = masks.sum(axis=0)
        n_r = tot_n - n_l
        ok = (n_l >= min_leaf) & (n_r >= min_leaf)
        if not ok.any():
            continue
        ls = (masks.T @ r)[ok]
        n_l_ok = n_l[ok]
        n_r_ok = n_r[ok]
        rs = tot_sum - ls
        gains = (ls * ls) / n_l_ok + (rs * rs) / n_r_ok - parent_score
        k_best = int(np.argmax(gains))
        if float(gains[k_best]) > best_gain:
            best_gain = float(gains[k_best])
            best_f = j
            best_thr = float(thrs[ok][k_best])
    if best_f < 0:
        return ShallowNode(val=float(np.mean(r)))
    mask = X[:, best_f] <= best_thr
    return ShallowNode(
        feat=best_f,
        thr=best_thr,
        left=_fit_cart(X[mask], r[mask], depth + 1, max_depth, min_leaf),
        right=_fit_cart(X[~mask], r[~mask], depth + 1, max_depth, min_leaf),
    )


def _eval_tree(node: ShallowNode, X: np.ndarray) -> np.ndarray:
    if node.feat < 0:
        return np.full(len(X), node.val, dtype=np.float32)
    mask = X[:, node.feat] <= node.thr
    out = np.empty(len(X), dtype=np.float32)
    if mask.any():
        out[mask] = _eval_tree(node.left, X[mask])
    if (~mask).any():
        out[~mask] = _eval_tree(node.right, X[~mask])
    return out


class ShallowGBDT:
    def __init__(self, n_trees: int = 30, max_depth: int = 2, lr: float = 0.15):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.trees: list[list[ShallowNode]] = []
        self.temp: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = len(X)
        F_mat = np.zeros((n, 4), dtype=np.float32)
        Y_oh = np.eye(4, dtype=np.float32)[y]
        self.trees = []
        for _ in range(self.n_trees):
            exps = np.exp(F_mat - np.max(F_mat, axis=1, keepdims=True))
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            round_trees = []
            for k in range(4):
                grad = Y_oh[:, k] - probs[:, k]
                tr = _fit_cart(X, grad, 0, self.max_depth, min_leaf=3)
                step = _eval_tree(tr, X)
                F_mat[:, k] += self.lr * step
                round_trees.append(tr)
            self.trees.append(round_trees)
        best_t, best_nll = 1.0, 1e9
        yt = torch.tensor(y, dtype=torch.long)
        soft_targets = F.one_hot(yt, 4).float() * 0.92 + 0.02
        lt = torch.tensor(F_mat, dtype=torch.float32)
        for t in np.linspace(0.8, 3.0, 45):
            nll = float(-(soft_targets * F.log_softmax(lt / float(t), dim=-1)).sum(dim=-1).mean())
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        self.temp = best_t

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        F_mat = np.zeros((len(X), 4), dtype=np.float32)
        for rt in self.trees:
            for k in range(4):
                F_mat[:, k] += self.lr * _eval_tree(rt[k], X)
        return F_mat


def _is_danger_error(true_lbl: str, pred_lbl: str) -> bool:
    if true_lbl == "COMPACT_GALAXY_STARFIELD" and pred_lbl in ("HDR_CORE", "FAINT_EMISSION_LP"):
        return True
    if true_lbl == "REFLECTION_CLUSTER" and pred_lbl in ("HDR_CORE", "COMPACT_GALAXY_STARFIELD"):
        return True
    return False


def _macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    f1s = []
    for k in range(4):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == k and p == k)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != k and p == k)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == k and p != k)
        if tp == 0 and (fp == 0 or fn == 0):
            if sum(1 for t in y_true if t == k) == 0:
                continue
            f1s.append(0.0)
        else:
            f1s.append(2.0 * tp / max(2.0 * tp + fp + fn, 1.0))
    return float(np.mean(f1s)) if f1s else 0.0


def run_looo(
    rows: list[dict[str, Any]],
    feat_idx: list[int],
    model_kind: str,
    taus: tuple[float, ...] = (0.0, 0.55, 0.62, 0.68, 0.72, 0.78),
    ood_rows: list[dict[str, Any]] | None = None,
    synth_train_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Strict leakage-free LOOO grouped by object_id; synth priors (if any) added ONLY to X_tr."""
    names_used = [FEATURE_NAMES[i] for i in feat_idx]
    X_all = np.array([[r[fn] for fn in names_used] for r in rows], dtype=np.float32)
    y_all = np.array([CLS_TO_IDX[r["label"]] for r in rows], dtype=np.int64)
    objs = np.array([r["object_id"] for r in rows])
    uniq_objs = sorted(set(objs.tolist()))

    X_syn = np.array([[r[fn] for fn in names_used] for r in synth_train_rows], dtype=np.float32) if synth_train_rows else None
    y_syn = np.array([CLS_TO_IDX[r["label"]] for r in synth_train_rows], dtype=np.int64) if synth_train_rows else None

    preds_raw = np.zeros(len(rows), dtype=np.int64)
    confs = np.zeros(len(rows), dtype=np.float32)
    d_oods = np.zeros(len(rows), dtype=np.float32)
    d_max_fold = np.zeros(len(rows), dtype=np.float32)

    for test_obj in uniq_objs:
        te_mask = objs == test_obj
        tr_mask = ~te_mask

        X_tr_raw = X_all[tr_mask]
        y_tr = y_all[tr_mask]
        if X_syn is not None and y_syn is not None:
            X_tr_raw = np.vstack([X_tr_raw, X_syn])
            y_tr = np.concatenate([y_tr, y_syn])

        # Fit robust scaler strictly on train fold
        med = np.median(X_tr_raw, axis=0)
        q25 = np.percentile(X_tr_raw, 25.0, axis=0)
        q75 = np.percentile(X_tr_raw, 75.0, axis=0)
        scale = np.maximum(q75 - q25, np.maximum(np.std(X_tr_raw, axis=0), 1e-3))

        X_tr = np.clip((X_tr_raw - med) / scale, -8.0, 8.0).astype(np.float32)
        X_te = np.clip((X_all[te_mask] - med) / scale, -8.0, 8.0).astype(np.float32)

        tr_d = np.sqrt(np.mean(X_tr ** 2, axis=1))
        d_lim = float(max(np.percentile(tr_d, 99.5) * 1.25, 3.2))
        te_d = np.sqrt(np.mean(X_te ** 2, axis=1))

        if model_kind == "gbdt_d2":
            clf = ShallowGBDT(n_trees=20, max_depth=2, lr=0.18)
            clf.fit(X_tr, y_tr)
            logits = clf.predict_logits(X_te) / clf.temp
        elif model_kind == "gbdt_d3":
            clf = ShallowGBDT(n_trees=30, max_depth=3, lr=0.15)
            clf.fit(X_tr, y_tr)
            logits = clf.predict_logits(X_te) / clf.temp
        else:
            mdl, temp = _fit_torch_model(X_tr, y_tr, model_kind)
            with torch.no_grad():
                logits = (mdl(torch.tensor(X_te)) / temp).numpy()

        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        preds_raw[te_mask] = np.argmax(probs, axis=1)
        confs[te_mask] = np.max(probs, axis=1)
        d_oods[te_mask] = te_d
        d_max_fold[te_mask] = d_lim

    # Fit full-data model (real + synth if enabled) for OOD checks & filter-swap check
    X_full_raw = np.vstack([X_all, X_syn]) if X_syn is not None else X_all
    y_full = np.concatenate([y_all, y_syn]) if y_syn is not None else y_all
    med_f = np.median(X_full_raw, axis=0)
    q25_f = np.percentile(X_full_raw, 25.0, axis=0)
    q75_f = np.percentile(X_full_raw, 75.0, axis=0)
    scale_f = np.maximum(q75_f - q25_f, np.maximum(np.std(X_full_raw, axis=0), 1e-3))
    X_full = np.clip((X_full_raw - med_f) / scale_f, -8.0, 8.0).astype(np.float32)
    full_d_lim = float(max(np.percentile(np.sqrt(np.mean(X_full ** 2, axis=1)), 99.5) * 1.25, 3.2))
    if model_kind == "gbdt_d2":
        full_clf = ShallowGBDT(n_trees=20, max_depth=2, lr=0.18)
        full_clf.fit(X_full, y_full)
        full_fn = lambda Xq: full_clf.predict_logits(Xq) / full_clf.temp
    elif model_kind == "gbdt_d3":
        full_clf = ShallowGBDT(n_trees=30, max_depth=3, lr=0.15)
        full_clf.fit(X_full, y_full)
        full_fn = lambda Xq: full_clf.predict_logits(Xq) / full_clf.temp
    else:
        full_mdl, full_temp = _fit_torch_model(X_full, y_full, model_kind)
        def full_fn(Xq):
            with torch.no_grad():
                return (full_mdl(torch.tensor(Xq, dtype=torch.float32)) / full_temp).numpy()

    sweep = {}
    for tau in taus:
        covered_idx = [
            i for i in range(len(rows))
            if rows[i].get("integrity_ok", True) and confs[i] >= tau and d_oods[i] <= d_max_fold[i]
        ]
        yt = [int(y_all[i]) for i in covered_idx]
        yp = [int(preds_raw[i]) for i in covered_idx]
        cov = float(len(covered_idx) / max(len(rows), 1))
        f1 = _macro_f1(yt, yp)
        acc = float(sum(1 for t, p in zip(yt, yp) if t == p) / max(len(yt), 1))
        dangers = [
            (rows[i]["name"], rows[i]["label"], CLASSES[preds_raw[i]], round(float(confs[i]), 3))
            for i in covered_idx
            if _is_danger_error(rows[i]["label"], CLASSES[preds_raw[i]])
        ]
        uncertain = [
            (rows[i]["name"], rows[i]["label"], CLASSES[preds_raw[i]], round(float(confs[i]), 3), round(float(d_oods[i]), 2))
            for i in range(len(rows)) if i not in covered_idx
        ]
        wrong = [
            (rows[i]["name"], rows[i]["label"], CLASSES[preds_raw[i]], round(float(confs[i]), 3))
            for i in covered_idx if preds_raw[i] != y_all[i]
        ]
        sweep[tau] = {
            "coverage": cov,
            "macro_f1": f1,
            "acc": acc,
            "n_covered": len(covered_idx),
            "n_uncertain": len(rows) - len(covered_idx),
            "danger_rate": float(len(dangers) / max(len(covered_idx), 1)),
            "dangers": dangers,
            "wrong": wrong,
            "uncertain": uncertain,
        }

    ood_eval = []
    if ood_rows:
        X_ood = np.array([[r[fn] for fn in names_used] for r in ood_rows], dtype=np.float32)
        X_ood_s = np.clip((X_ood - med_f) / scale_f, -8.0, 8.0).astype(np.float32)
        d_ood_v = np.sqrt(np.mean(X_ood_s ** 2, axis=1))
        lg = full_fn(X_ood_s)
        exps = np.exp(lg - np.max(lg, axis=1, keepdims=True))
        pr = exps / np.sum(exps, axis=1, keepdims=True)
        for i, r in enumerate(ood_rows):
            conf_i = round(float(np.max(pr[i])), 3)
            d_i = round(float(d_ood_v[i]), 2)
            ok_i = bool(r.get("integrity_ok", True))
            rejected = (not ok_i) or (d_i > full_d_lim) or (conf_i < 0.62)
            ood_eval.append({
                "name": r["name"],
                "top_cls": "UNCERTAIN" if not ok_i else CLASSES[int(np.argmax(pr[i]))],
                "conf": 0.0 if not ok_i else conf_i,
                "d_ood": d_i,
                "d_lim": round(full_d_lim, 2),
                "ok": ok_i,
                "rejected": rejected,
            })

    return {"sweep": sweep, "ood": ood_eval, "full_fn": full_fn, "med": med_f, "scale": scale_f, "d_lim": full_d_lim}


def benchmark_4k_cpu() -> None:
    print("\n=== BENCHMARK 4K CPU (3840x2160 float32 HWC -> 26 features + OOD + MLP32) ===")
    rng = np.random.default_rng(7)
    arr4k = rng.normal(1200.0, 8.0, size=(2160, 3840, 3)).astype(np.float32)
    for _ in range(400):
        sy = int(rng.integers(180, 1980))
        sx = int(rng.integers(180, 3660))
        arr4k[sy - 3 : sy + 4, sx - 3 : sx + 4, :] += 6000.0
    arr4k[900:1100, 1700:1950, :] += 18000.0

    # Dummy MLP32 weights
    w_s = rng.normal(0.0, 0.1, size=(4, 26)).astype(np.float32)
    w_1 = rng.normal(0.0, 0.1, size=(32, 26)).astype(np.float32)
    w_2 = rng.normal(0.0, 0.1, size=(4, 32)).astype(np.float32)

    def _infer_np(x26: np.ndarray) -> np.ndarray:
        h = w_1 @ x26
        h = 0.5 * h * (1.0 + np.tanh(0.79788456 * (h + 0.044715 * h * h * h)))
        return (w_s @ x26) + 0.5 * (w_2 @ h)

    for label, mode, ls in [
        ("nearest_280", "nearest", 280),
        ("nearest_320", "nearest", 320),
        ("stride4_area", "stride4_area", 280),
        ("blockmean8", "blockmean8", 280),
        ("inter_area", "inter_area", 280),
    ]:
        for _ in range(3):
            v, _, _ = extract_features_and_ood(arr4k, filt="LP", star_density=12.0, median_fwhm=3.4, downsample_mode=mode, long_side=ls)
            _infer_np(v)
        times_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            v, _, _ = extract_features_and_ood(arr4k, filt="LP", star_density=12.0, median_fwhm=3.4, downsample_mode=mode, long_side=ls)
            _ = _infer_np(v)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"  mode={label:14s} | median={np.median(times_ms):.3f} ms | "
            f"P95={np.percentile(times_ms, 95):.3f} ms | min={np.min(times_ms):.3f} ms"
        )


def _print_looo_block(title: str, rows: list[dict[str, Any]], ood_rows: list[dict[str, Any]], synth_rows: list[dict[str, Any]] | None) -> None:
    print(f"\n================ {title} ================")
    models = [
        ("linear", "Baseline-Linear(108p)"),
        ("mlp16", "ModelA-MLP16"),
        ("mlp32", "ModelA-MLP32"),
        ("gbdt_d2", "ModelB-GBDT(d=2)"),
    ]
    all_idx = list(range(26))
    for mk, mname in models:
        res = run_looo(rows, all_idx, mk, ood_rows=ood_rows, synth_train_rows=synth_rows)
        print(f"\n--- {mname} ---")
        for tau, s in res["sweep"].items():
            print(
                f"  tau={tau:.2f} | cov={s['coverage']*100:5.1f}% ({s['n_covered']:2d}/{len(rows)}) | "
                f"MacroF1={s['macro_f1']:.3f} | Acc={s['acc']:.3f} | "
                f"Danger={s['danger_rate']*100:4.1f}% ({len(s['dangers'])})"
            )
        s62 = res["sweep"][0.62]
        print(f"  [@0.62 wrong]: {s62['wrong']}")
        print(f"  [@0.62 dangers]: {s62['dangers']}")
        print(f"  [@0.62 uncertain ({len(s62['uncertain'])})]: {[(x[0], x[1], x[2], x[3]) for x in s62['uncertain']]}")
        if mk in ("mlp16", "mlp32", "gbdt_d2"):
            print(f"  [OOD rejected={sum(1 for o in res['ood'] if o['rejected'])}/{len(res['ood'])}]: {[(o['name'], o['top_cls'], o['conf'], o['d_ood']) for o in res['ood']]}")


def main() -> None:
    rows, ood_rows = build_dataset_catalog()
    synth_rows = build_synthetic_physics_priors(seed=123)
    csv_path = LAB_DIR / "features_real.csv"
    fieldnames = ["name", "object_id", "label", "filter", "integrity_ok", "snr_9999_ood", "file"] + FEATURE_NAMES
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    bad_valid = [r["name"] for r in rows if not r.get("integrity_ok", True)]
    print(f"Saved {len(rows)} deduplicated real master/substack rows to {csv_path} (integrity_fail_on_valid={bad_valid})")
    from collections import Counter, defaultdict
    obj_counts = defaultdict(set)
    cls_rows = Counter(r["label"] for r in rows)
    for r in rows:
        obj_counts[r["label"]].add(r["object_id"])
    print("\n=== DATASET INVENTORY BY CLASS ===")
    for c in CLASSES:
        print(f"  {c:26s}: {len(obj_counts[c]):2d} objects {sorted(obj_counts[c])} | {cls_rows[c]:2d} stacks")
    print(f"  OOD pool: {len(ood_rows)} cases | Train-fold-only synth priors: {len(synth_rows)} scenes")

    _print_looo_block("TRACK A: 100% PURE REAL-ONLY LOOO (ALL 69 ROWS, 20 OBJECTS)", rows, ood_rows, None)
    _print_looo_block("TRACK B: PURE REAL HOLDOUT LOOO WITH TRAIN-FOLD-ONLY SYNTH PRIORS (ALL 69 ROWS)", rows, ood_rows, synth_rows)
    std_rows = [r for r in rows if "_A_lin." not in r["name"] and "_B_lin." not in r["name"]]
    _print_looo_block("TRACK B-CLEAN: STANDARD MASTERS & SUBSTACKS >=14f (20 OBJECTS)", std_rows, ood_rows, synth_rows)

    print("\n=== ABLATION (TRACK B): IMAGE-ONLY (22) VS IMAGE+META (26) ===")
    all_idx = list(range(26))
    for mk, mname in [("linear", "Baseline-Linear"), ("mlp16", "ModelA-MLP16"), ("mlp32", "ModelA-MLP32"), ("gbdt_d2", "ModelB-GBDT(d=2)")]:
        r_img = run_looo(rows, IMAGE_ONLY_IDX, mk, synth_train_rows=synth_rows)
        r_full = run_looo(rows, all_idx, mk, synth_train_rows=synth_rows)
        for tau in (0.0, 0.62, 0.68):
            si, sf = r_img["sweep"][tau], r_full["sweep"][tau]
            print(
                f"  {mname:18s} tau={tau:.2f} | IMG-ONLY cov={si['coverage']*100:5.1f}% F1={si['macro_f1']:.3f} Dng={len(si['dangers'])} "
                f"|| +META cov={sf['coverage']*100:5.1f}% F1={sf['macro_f1']:.3f} Dng={len(sf['dangers'])}"
            )

    print("\n=== FILTER-SWAP STRESS TEST (TRACK B MLP16) ===")
    r_full_mlp = run_looo(rows, all_idx, "mlp16", synth_train_rows=synth_rows)
    r_img_mlp = run_looo(rows, IMAGE_ONLY_IDX, "mlp16", synth_train_rows=synth_rows)
    probe_names = {"M42_master_v3.fits", "C34_LP_work.fits", "ngc7293_825_star_2key.fits", "Stacked_73_M_8_10.0s_LP_20260721-203511.fit", "M45_master_v3.fits", "ngc7023_821_fused_kappa_star.fits", "M87_master_v3.fits", "M33_fresh.fits"}
    for r in rows:
        if r["name"] not in probe_names:
            continue
        x26 = np.array([[r[fn] for fn in FEATURE_NAMES]], dtype=np.float32)
        x26_sw = x26.copy()
        x26_sw[0, 22], x26_sw[0, 23] = x26[0, 23], x26[0, 22]
        def _p(fn, x, med, sc):
            xs = np.clip((x - med) / sc, -8.0, 8.0).astype(np.float32)
            lg = fn(xs)[0]
            ex = np.exp(lg - np.max(lg))
            pr = ex / np.sum(ex)
            return CLASSES[int(np.argmax(pr))], round(float(np.max(pr)), 3)
        c_orig, p_orig = _p(r_full_mlp["full_fn"], x26, r_full_mlp["med"], r_full_mlp["scale"])
        c_swap, p_swap = _p(r_full_mlp["full_fn"], x26_sw, r_full_mlp["med"], r_full_mlp["scale"])
        c_img, p_img = _p(r_img_mlp["full_fn"], x26[:, :22], r_img_mlp["med"], r_img_mlp["scale"])
        print(f"  {r['name']:42s} true={r['label']:24s} | orig={c_orig}({p_orig}) -> swap={c_swap}({p_swap}) | img_only={c_img}({p_img})")

    benchmark_4k_cpu()


if __name__ == "__main__":
    main()
