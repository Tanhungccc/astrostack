"""Probe boundary objects M31, M17, M20 (and M8, IC4592, M84, C6, M1, M27, NGC2237, NGC6888)
plus M31 core retention under nafnet_starless_v3c.onnx (read-only lab script)."""
from __future__ import annotations

import os
from pathlib import Path
from astropy.io import fits
import cv2
import numpy as np

from astrostack.hdr_wavelet import should_engage_wavelet_hdr
from astrostack.ai.nafnet_starless import (
    NAFNetStarlessSeparator,
    calibrate_hdr_asinh_domain,
    build_6ch_dual_range_chw,
)

def load_hwc(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header.copy()
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.moveaxis(arr, 0, -1)
    return arr, hdr

def measure_extended_retention(lin_in: np.ndarray, sl_lin: np.ndarray) -> dict[str, float]:
    fin = np.isfinite(lin_in).all(axis=2)
    sky = np.array([float(np.nanpercentile(lin_in[::4, ::4, c], 25.0)) for c in range(3)], dtype=np.float32)
    safe = np.where(fin[..., None], lin_in, sky[None, None, :]).astype(np.float32)
    rel_in = np.maximum(safe - sky[None, None, :], 0.0)
    rel_sl = np.maximum(np.nan_to_num(sl_lin, nan=0.0) - sky[None, None, :], 0.0)
    lum_in = 0.2126 * rel_in[..., 0] + 0.7152 * rel_in[..., 1] + 0.0722 * rel_in[..., 2]
    lum_sl = 0.2126 * rel_sl[..., 0] + 0.7152 * rel_sl[..., 1] + 0.0722 * rel_sl[..., 2]
    h, w = lum_in.shape
    med_bg = cv2.resize(
        cv2.medianBlur(cv2.resize(lum_in, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA), 5),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    hp = lum_in - med_bg
    sig = max(1.4826 * float(np.median(np.abs(hp[::4, ::4]))), 1e-6)
    star_spikes = cv2.dilate((hp > 6.5 * sig).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    ext_region = fin & (~star_spikes) & (med_bg > max(8.0 * sig, float(np.percentile(med_bg[fin], 92.0))))
    out = {}
    if ext_region.any():
        out["ext_retention"] = float(np.mean(lum_sl[ext_region]) / max(np.mean(lum_in[ext_region]), 1e-9))
    # Also check brightest core (p99.5+ excluding star spikes)
    core_region = fin & (~star_spikes) & (med_bg > float(np.percentile(med_bg[fin], 99.0)))
    if core_region.any():
        out["core99_retention"] = float(np.mean(lum_sl[core_region]) / max(np.mean(lum_in[core_region]), 1e-9))
        out["core99_max_ratio"] = float(np.max(lum_sl[core_region]) / max(np.max(lum_in[core_region]), 1e-9))
    # Also check overall non-star bulge (> 3*sig)
    bulge_region = fin & (~star_spikes) & (med_bg > 3.0 * sig)
    if bulge_region.any():
        out["bulge_retention"] = float(np.mean(lum_sl[bulge_region]) / max(np.mean(lum_in[bulge_region]), 1e-9))
    return out

def inspect_candidate(name: str, path: Path) -> None:
    arr, hdr = load_hwc(path)
    fin = np.isfinite(arr).all(axis=2)
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2])[fin]
    p50 = float(np.median(lum))
    sig = max(1.4826 * float(np.median(np.abs(lum - p50))), 1e-6)
    p95 = float(np.percentile(lum, 95.0))
    p999 = float(np.percentile(lum, 99.9))
    p9999 = float(np.percentile(lum, 99.99))
    mx = float(np.max(lum))
    # Normalize to [0,1] by max(65535, mx) or 1.0 if <=1.01 just to probe should_engage_wavelet_hdr behavior
    scale = 1.0 if mx <= 1.5 else 65535.0
    norm01 = np.clip((arr - np.percentile(arr[fin], 1.0, axis=0)) / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)
    hdr_engage, core_frac = should_engage_wavelet_hdr(norm01)
    # Also connected component of >50 sigma
    peak_full = np.max(arr, axis=-1)
    snr_mask = (peak_full > (p50 + 40.0 * sig)) & fin
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(snr_mask.astype(np.uint8), connectivity=8)
    cc_40sig = int(stats[1:, cv2.CC_STAT_AREA].max()) / max(1, int(fin.sum())) if n_lbl > 1 else 0.0
    sw = hdr.get("SWCREATE", hdr.get("PROGRAM", "?"))
    print(
        f"{name:22s} | scale={scale:7.1f} sw={str(sw)[:14]:14s} | "
        f"p50={p50:7.2f} sig={sig:6.3f} snr_999={(p999-p50)/sig:7.1f} snr_9999={(p9999-p50)/sig:8.1f} "
        f"snr_95={(p95-p50)/sig:5.2f} | hdr_eng={str(hdr_engage):5s} core_frac={core_frac:.5f} cc40s={cc_40sig:.5f}"
    )

def main() -> None:
    cases = [
        ("M42_master_v3", Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits")),
        ("M87_master_v3", Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits")),
        ("M33_fresh", Path(r"D:\tapcode\datasets\astro_masters\M33_fresh.fits")),
        ("M45_master_v3", Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits")),
        ("NGC7023_821_star", Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits")),
        ("NGC7293_825_2key", Path(r"D:\tapcode\datasets\astro_masters\ngc7293_825_star_2key.fits")),
        ("C34_LP_work", Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits")),
        ("M31_1548f", Path(r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit")),
        ("M8_442f", Path(r"D:\tapcode\datasets\astro_masters_cloud\M_8_442x10sec_T41degC_2026-05-22.fit")),
        ("M8_52f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_52_M_8_10.0s_LP_20260724-201402.fit")),
        ("M8_73f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_73_M_8_10.0s_LP_20260721-203511.fit")),
        ("M17_30f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_30_M_17_10.0s_LP_20260724-203226.fit")),
        ("M17_38f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_38_M_17_10.0s_LP_20260725-000010.fit")),
        ("M20_209f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_209_M_20_10.0s_LP_20260721-213001.fit")),
        ("IC4592_60f", Path(r"D:\tapcode\datasets\astro_masters_cloud\IC_4592_60f_IRCUT_astrostack.fit")),
        ("M84_60f", Path(r"D:\tapcode\datasets\astro_masters_cloud\M_84_60f_IRCUT_astrostack.fit")),
        ("M27_57f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\M_27_57f_LP_astrostack.fit")),
        ("NGC2237_55f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\NGC_2237_55f_LP_astrostack.fit")),
        ("NGC6888_14f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\NGC_6888_14f_LP_astrostack.fit")),
        ("M1_9f_LP", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_9_M_1_10.0s_LP_20261107-233144.fit")),
        ("C6_25f_IRCUT", Path(r"D:\tapcode\datasets\astro_masters_cloud\Stacked_25_C_6_10.0s_IRCUT_20260724-195413.fit")),
    ]
    print("=== DYNAMIC RANGE & HDR BOUNDARY CHECK ===")
    for name, p in cases:
        inspect_candidate(name, p)

    print("\n=== M31 CORE RETENTION TEST WITH nafnet_starless_v3c.onnx (CPU) ===")
    m31_arr, m31_hdr = load_hwc(Path(r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit"))
    print("M31 header keys sample:", {k: m31_hdr.get(k) for k in ("BITPIX", "SWCREATE", "DATE-OBS", "EXPTIME", "GAIN", "FILTER", "BSCALE", "BZERO", "DATAMAX", "DATAMIN")})
    # Scale [0,1] -> 65535 ADU linear-proxy for Dual-Range calibration compatibility check
    m31_scaled = (m31_arr * 65535.0).astype(np.float32)
    sep = NAFNetStarlessSeparator(use_gpu=False, use_tf32=0)
    res_m31 = sep.separate_dual_range(m31_scaled, tile=768, overlap=32, bright_repass=True, starless_deep=False)
    ret_m31 = measure_extended_retention(m31_scaled, res_m31.starless_lin)
    print(f"M31 (scaled*65535) retention={ret_m31}, repass={res_m31.repass_count}, repaired_stars={res_m31.repaired_stars}")

    # Reference compare with M87 & M42 under the exact same function
    m87_arr, _ = load_hwc(Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"))
    res_m87 = sep.separate_dual_range(m87_arr, tile=768, overlap=32, bright_repass=True, starless_deep=False)
    ret_m87 = measure_extended_retention(m87_arr, res_m87.starless_lin)
    print(f"M87 (master_v3)     retention={ret_m87}, repass={res_m87.repass_count}, repaired_stars={res_m87.repaired_stars}")

if __name__ == "__main__":
    main()
