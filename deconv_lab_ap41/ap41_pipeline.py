"""AP-41 Stage 1 Integrated Pipeline (AP-40 + AP-36c.1 + AP-41 OLA).

Strictly isolated inside D:\\tapcode\\deconv_lab_ap41\\ — no edits to AstroStack/src/.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from astrostack.ai.nafnet_starless import (
    DEFAULT_ASINH_SOFTNESS,
    NAFNetStarlessSeparator,
    build_6ch_dual_range_chw,
    calibrate_hdr_asinh_domain,
    exact_unscreen_recompose,
    radial_chroma_clamped_core_repair,
    reconstruct_linear_conservation,
    stretch_starless_deep,
)
from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr
from astrostack.pilot.scene_classifier import classify_scene
from astrostack.stretch import auto_ghs_params, auto_ghs_stretch, background_neutralization, scnr_green

from deconv_lab_ap41.ola_deconv import OLAConfig, deconvolve_spatial_ola, estimate_sky_and_noise
from deconv_lab_ap41.psf_field import SpatialPSFField, estimate_rgb_psf_fields


@dataclass
class AP41LabResult:
    scene_class: str
    ap41_mode: str              # "SPLIT_LAYER" | "SINGLE_LAYER" | "SKIP_UNCERTAIN" | "SKIP_NYQUIST" | "SKIP_NO_PSF"
    lin_baseline: np.ndarray    # (H,W,3)
    lin_deconv: np.ndarray      # (H,W,3)
    disp_baseline: np.ndarray   # (H,W,3) [0,1] stretched
    disp_deconv: np.ndarray     # (H,W,3) [0,1] stretched
    lum_field: SpatialPSFField
    rgb_fields: tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]
    timings: dict[str, float]


def _stretch_split_from_linear(
    hwc_lin: np.ndarray,
    sl_lin: np.ndarray,
    *,
    scnr_amount: float = 0.6,
    wavelet_hdr_mode: str = "auto",
    deep_delta_d_max: float | None = 2.5,
    anchor_params=None,
) -> tuple[np.ndarray, Any]:
    """Run exact v3c.1 Anchor/Deep GHS + Exact Unscreen on a given (lin_full, starless_lin) pair."""
    fin = np.isfinite(hwc_lin).all(axis=2)
    sky_rgb = np.array(
        [float(np.nanpercentile(hwc_lin[::4, ::4, c], 20.0)) if fin.any() else 0.0 for c in range(3)],
        dtype=np.float32,
    )
    pre_safe = np.where(fin[..., None], hwc_lin, sky_rgb[None, None, :]).astype(np.float32)
    if anchor_params is None:
        anchor_params = auto_ghs_params(pre_safe, snr_adaptive=True)

    sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=scnr_amount, mode="max")
    sl_anchor_01 = np.clip(auto_ghs_stretch(sl_scnr, params=anchor_params, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    deep_kw = {}
    if deep_delta_d_max is not None:
        deep_kw["delta_d_max"] = float(deep_delta_d_max)
    deep_res = stretch_starless_deep(sl_scnr, anchor_params, anchor_01_cache=sl_anchor_01, **deep_kw)
    sl_base_01 = deep_res.image

    stretched_ref = auto_ghs_stretch(pre_safe, params=anchor_params, snr_adaptive=True)
    if str(wavelet_hdr_mode or "auto").strip().lower() == "off":
        orig_st_ref = np.clip(stretched_ref, 0.0, 1.0).astype(np.float32)
    else:
        orig_hdr = gamut_ceiling_wavelet_hdr(stretched_ref, auto_only=True)
        orig_st_ref = np.clip(orig_hdr.image, 0.0, 1.0).astype(np.float32)

    recomp_01 = exact_unscreen_recompose(orig_st_ref, sl_anchor_01, sl_base_01, denom_floor=0.05)
    if not fin.all():
        recomp_01 = np.where(fin[..., None], recomp_01, np.nan).astype(np.float32)
    return np.clip(recomp_01, 0.0, 1.0).astype(np.float32), anchor_params


def _stretch_single_from_linear(hwc_lin: np.ndarray) -> np.ndarray:
    fin = np.isfinite(hwc_lin).all(axis=2)
    arr_n = np.where(fin[..., None], hwc_lin, np.nan).astype(np.float32)
    fin_in, _ = background_neutralization(arr_n, clip_negative=False)
    fin_in = np.nan_to_num(fin_in, nan=0.0).astype(np.float32)
    st = np.clip(auto_ghs_stretch(fin_in, snr_adaptive=True), 0.0, 1.0).astype(np.float32)
    hdr = gamut_ceiling_wavelet_hdr(st, auto_only=True)
    out = np.clip(hdr.image, 0.0, 1.0).astype(np.float32)
    if not fin.all():
        out = np.where(fin[..., None], out, np.nan).astype(np.float32)
    return out


def run_ap41_lab_pipeline(
    hwc_raw: np.ndarray,
    *,
    filt: str = "",
    nafnet_sep: Optional[NAFNetStarlessSeparator] = None,
    force_scene_class: Optional[str] = None,
) -> AP41LabResult:
    """Execute AP-40 -> PSF Field -> Layer-Aware AP-41 -> Stretched Baseline vs After."""
    t_total0 = time.perf_counter()
    hwc = np.asarray(hwc_raw, dtype=np.float32)
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)

    # 1. AP-40 Classification (0 extra disk reads)
    sc = classify_scene(hwc, filt=filt)
    scene_cls = force_scene_class or sc.scene_class
    ap40_ms = sc.elapsed_ms

    # Recompute routing policy for selected class
    if scene_cls == "HDR_CORE":
        use_nafnet, hdr_mode, d_max = True, "auto", 2.5
    elif scene_cls == "REFLECTION_CLUSTER":
        use_nafnet, hdr_mode, d_max = True, "off", 1.5
    elif scene_cls == "FAINT_EMISSION_LP":
        use_nafnet, hdr_mode, d_max = True, "off", 3.5
    else:
        use_nafnet, hdr_mode, d_max = False, "auto", 0.0

    # 2. Estimate PSF Field (Luma + per-channel RGB using shared star detections)
    t_psf0 = time.perf_counter()
    lum_fld, rgb_flds = estimate_rgb_psf_fields(hwc, beta_max=10.0)
    psf_s = float(time.perf_counter() - t_psf0)

    timings: dict[str, float] = {"ap40_ms": round(ap40_ms, 3), "psf_s": round(psf_s, 3)}

    # 3. Check Skip Gates (UNCERTAIN, NO_PSF, NYQUIST floor)
    g_center = rgb_flds[1].fwhm_center
    b_center = rgb_flds[2].fwhm_center
    is_nyquist = (
        lum_fld.fallback_mode != "skip_no_psf"
        and ((g_center <= 2.15 and lum_fld.fwhm_corners_mean <= 2.30) or min(g_center, b_center) <= 1.85)
    )

    if scene_cls == "UNCERTAIN" or lum_fld.fallback_mode == "skip_no_psf" or is_nyquist:
        if scene_cls == "UNCERTAIN":
            mode_tag = "SKIP_UNCERTAIN"
        elif lum_fld.fallback_mode == "skip_no_psf":
            mode_tag = "SKIP_NO_PSF"
        else:
            mode_tag = "SKIP_NYQUIST"

        if use_nafnet and nafnet_sep is not None:
            res_b = nafnet_sep.separate_dual_range(
                hwc, tile=768, overlap=32, bright_repass=True,
                starless_deep=True, wavelet_hdr_mode=hdr_mode, deep_stretch_delta_d_max=d_max,
            )
            disp_b = np.nan_to_num(res_b.recomposed_01, nan=0.0).astype(np.float32)
        else:
            disp_b = _stretch_single_from_linear(hwc)

        timings["total_ap41_s"] = round(psf_s, 3)
        return AP41LabResult(
            scene_class=scene_cls, ap41_mode=mode_tag,
            lin_baseline=hwc, lin_deconv=hwc.copy(),
            disp_baseline=disp_b, disp_deconv=disp_b.copy(),
            lum_field=lum_fld, rgb_fields=rgb_flds, timings=timings,
        )

    # Adaptive concave per-channel iteration schedule anchored to G-channel target
    # so wider R/B converge cleanly onto G (|FWHM_R - FWHM_G| <= 0.15 px)
    tgt_ref = max(2.02, 0.80 * rgb_flds[1].fwhm_center)
    g_f = max(rgb_flds[1].fwhm_center, 1.5)
    it_l = []
    for c in range(3):
        ex = (rgb_flds[c].fwhm_center / g_f) - 1.0
        v = round(11.0 + 27.0 * (ex ** 0.55)) if ex >= 0.0 else round(11.0 + 12.0 * ex)
        v = round(v * ((g_f / max(tgt_ref, 1.5)) / 1.25) ** 0.8)
        it_l.append(int(np.clip(v, 10, 23)))
    if it_l[0] > 22 and g_f > 4.0:
        it_l[0] = 22
    iters_rgb = tuple(it_l)

    # 4. Split-Layer Branch (AP-36c.1 + AP-41)
    if use_nafnet and nafnet_sep is not None:
        t_naf0 = time.perf_counter()
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        dom = calibrate_hdr_asinh_domain(hwc, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
        inp_chw = build_6ch_dual_range_chw(hwc, dom)
        if pad_h or pad_w:
            inp_chw = np.pad(inp_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        sep_res = nafnet_sep.separate_tiled(
            inp_chw, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=hwc
        )
        sl_asinh = np.moveaxis(sep_res.starless, 0, -1)[:h, :w, :]
        sl_lin, st_lin_raw = reconstruct_linear_conservation(hwc, sl_asinh, dom)
        sl_lin, _ = radial_chroma_clamped_core_repair(sl_lin, hwc)
        st_lin_diff = np.where(fin[..., None], hwc - sl_lin, np.nan).astype(np.float32)
        stars_pos = np.where(fin[..., None], np.maximum(st_lin_diff, 0.0), np.nan).astype(np.float32)
        stars_neg = np.where(fin[..., None], np.minimum(st_lin_diff, 0.0), 0.0).astype(np.float32)
        naf_s = float(time.perf_counter() - t_naf0)
        timings["nafnet_s"] = round(naf_s, 3)

        # Estimate sky & noise once from starless_lin (clean sky background!)
        sky_2d, sig_sky = estimate_sky_and_noise(sl_lin)
        sig_lum = float(0.2126 * sig_sky[0] + 0.7152 * sig_sky[1] + 0.0722 * sig_sky[2])

        # 4a. Deconvolve stars_pos (zero sky pedestal -> zero dark moat!)
        # Pass raw-image saturation mask footprint via protect_mask_2d so stars that
        # dropped slightly below sat_ref after subtracting starless_lin remain protected!
        max_raw_v = float(np.nanmax(hwc[fin]))
        sat_ref_raw = (0.95 * max_raw_v if max_raw_v >= 40000.0 else 65535.0) if max_raw_v > 100.0 else max(1.0, float(np.nanpercentile(hwc[fin], 99.999)))
        raw_sat = (np.max(np.nan_to_num(hwc, nan=0.0), axis=2) >= 0.82 * sat_ref_raw).astype(np.uint8)
        if np.any(raw_sat):
            raw_halo = cv2.dilate(raw_sat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            sat_prot_2d = cv2.GaussianBlur(raw_halo.astype(np.float32), (21, 21), sigmaX=4.5, borderType=cv2.BORDER_REPLICATE)
        else:
            sat_prot_2d = None

        cfg_stars = OLAConfig(
            mode="target_psf", target_c=0.80, fwhm_floor=2.02,
            tile=384, overlap=48, pad=24, iterations=14,
            iters_per_ch=iters_rgb,
            reg_lambda=1.0 / 900.0, stop_criterion=0.0005,
            snr_gate_lo=1.8, snr_gate_hi=4.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
            sat_frac_ref=0.85, bright_damp=True,
            wavelet_grain_snr_hi=14.0,
        )
        stars_dec, info_st = deconvolve_spatial_ola(
            stars_pos, lum_fld, cfg_stars,
            is_stars_only=True,
            protect_mask_2d=sat_prot_2d,
            sky_bg_override=np.zeros_like(sky_2d),
            sig_sky_override=sig_sky,
            per_channel_fields=rgb_flds,
        )

        # 4b. Gentle Wavelet-RL on starless_lin (gain=0 when < 3.5*sig, protect HDR cores & bright reflection halos)
        max_v = float(np.nanmax(hwc[fin]))
        sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(hwc[fin], 99.999)))
        sl_rel = np.maximum(np.nan_to_num(sl_lin, nan=0.0) - sky_2d, 0.0)
        sl_lum = 0.2126 * sl_rel[..., 0] + 0.7152 * sl_rel[..., 1] + 0.0722 * sl_rel[..., 2]
        protect_2d = None
        if scene_cls == "HDR_CORE":
            # Protect bright Trapezium-like core against highlight ringing
            core_thr = max(0.35 * sat_ref, float(np.percentile(sl_lum, 99.6)))
            pm = np.clip((sl_lum - 0.65 * core_thr) / max(0.35 * core_thr, 1e-6), 0.0, 1.0).astype(np.float32)
            protect_2d = cv2.GaussianBlur(pm, (15, 15), sigmaX=4.0, borderType=cv2.BORDER_REPLICATE)
        elif scene_cls == "REFLECTION_CLUSTER":
            # Protect steep bright reflection star halos (Alcyone/Merope/HD200775)
            halo_thr = max(0.06 * sat_ref, float(np.percentile(sl_lum, 99.0)))
            pm = np.clip((sl_lum - 0.5 * halo_thr) / max(0.5 * halo_thr, 1e-6), 0.0, 1.0).astype(np.float32)
            pm = cv2.dilate(pm, np.ones((15, 15), np.uint8))
            protect_2d = cv2.GaussianBlur(pm, (21, 21), sigmaX=6.0, borderType=cv2.BORDER_REPLICATE)

        cfg_sl = OLAConfig(
            mode="target_psf", target_c=0.84, fwhm_floor=2.15,
            tile=384, overlap=48, pad=24, iterations=5,
            reg_lambda=1.0 / 320.0, stop_criterion=0.002,
            snr_gate_lo=5.0, snr_gate_hi=10.0, snr_dilate_ksize=7, snr_blur_sigma=1.4,
            sat_frac_ref=0.85, bright_damp=False,
            wavelet_grain_snr_hi=45.0,
            wavelet_grain_ksize=5, wavelet_grain_sigma=1.25,
        )
        sl_dec, info_sl = deconvolve_spatial_ola(
            sl_lin, lum_fld, cfg_sl,
            is_stars_only=False,
            protect_mask_2d=protect_2d,
            sky_bg_override=sky_2d,
            sig_sky_override=sig_sky,
            per_channel_fields=rgb_flds,
        )

        # Recombine linear domain preserving residual sky negative noise + NaNs
        lin_dec = np.where(fin[..., None], sl_dec + stars_dec + stars_neg, np.nan).astype(np.float32)
        max_raw_v = float(np.nanmax(hwc[fin]))
        if max_raw_v > 100.0:
            knee = np.float32(55000.0)
            span = np.float32(9500.0)
            hi_m = fin[..., None] & (lin_dec > knee)
            if np.any(hi_m):
                lin_dec[hi_m] = knee + span * np.tanh((lin_dec[hi_m] - knee) / span)

        disp_base, anchor_p = _stretch_split_from_linear(
            hwc, sl_lin, wavelet_hdr_mode=hdr_mode, deep_delta_d_max=d_max
        )
        # Lock same GHS anchor params for faithful before/after comparison without global exposure jump
        disp_dec, _ = _stretch_split_from_linear(
            lin_dec, sl_dec, wavelet_hdr_mode=hdr_mode, deep_delta_d_max=d_max, anchor_params=anchor_p
        )

        timings["ola_stars_s"] = info_st["total_s"]
        timings["ola_starless_s"] = info_sl["total_s"]
        timings["total_ap41_s"] = round(psf_s + info_st["total_s"] + info_sl["total_s"], 3)
        return AP41LabResult(
            scene_class=scene_cls, ap41_mode="SPLIT_LAYER",
            lin_baseline=hwc, lin_deconv=lin_dec,
            disp_baseline=disp_base, disp_deconv=disp_dec,
            lum_field=lum_fld, rgb_fields=rgb_flds, timings=timings,
        )

    # 5. Single-Layer Sky-Isolated OLA (COMPACT_GALAXY_STARFIELD: M 87, M 33)
    cfg_single = OLAConfig(
        mode="target_psf", target_c=0.80, fwhm_floor=2.02,
        tile=384, overlap=48, pad=24, iterations=14,
        iters_per_ch=iters_rgb,
        reg_lambda=1.0 / 800.0, stop_criterion=0.0005,
        snr_gate_lo=3.8, snr_gate_hi=8.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
        sat_frac_ref=0.85, bright_damp=True,
        wavelet_grain_snr_hi=35.0,
        wavelet_grain_ksize=5, wavelet_grain_sigma=1.1,
    )
    lin_dec, info_s = deconvolve_spatial_ola(
        hwc, lum_fld, cfg_single,
        is_stars_only=False,
        per_channel_fields=rgb_flds,
    )
    disp_base = _stretch_single_from_linear(hwc)
    disp_dec = _stretch_single_from_linear(lin_dec)

    timings["ola_single_s"] = info_s["total_s"]
    timings["sky_bg_s"] = info_s["sky_bg_s"]
    timings["total_ap41_s"] = round(psf_s + info_s["total_s"], 3)
    return AP41LabResult(
        scene_class=scene_cls, ap41_mode="SINGLE_LAYER",
        lin_baseline=hwc, lin_deconv=lin_dec,
        disp_baseline=disp_base, disp_deconv=disp_dec,
        lum_field=lum_fld, rgb_fields=rgb_flds, timings=timings,
    )
