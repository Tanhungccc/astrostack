"""AP-42 Finish Lab v2 facade: orchestrates the pure finish modules (0 except Exception)."""
from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from border_guard import strip_border_coverage_ramp as _strip_border_coverage_ramp
from chroma_denoise import lab_multiscale_chroma_denoise_01
from deconv_guards import (
    alcyone_poisson_highpass_denoise,
    bridge_saturated_star_halo_shelves,
    polish_starless_luma_rl_grain,
    suppress_deconv_moats,
)
from hdr_oklab import oklab_adaptive_l0_gamut_clip
from shared_be import extract_background_clean_with_audit, neutralize_to_pedestal_exact as _neutralize_to_pedestal_exact
from sky_mask import (
    build_shared_object_mask,
    detect_diffuse_or_dust_extent as _detect_diffuse_or_dust_extent,
    measure_multiscale_sky_noise,
    robust_med_mad as _robust_med_mad,
)
from tone_map import stretch_stars_compact, tone_map_color_preserving
from wb_color import (
    apply_linear_chroma_cleanup,
    measure_color_preservation_gate,
    robust_star_ensemble_wb,
    run_white_balance_cascade,
)

log = logging.getLogger("finish_lab_v2")

__all__ = [
    "FinishV2Metrics",
    "build_shared_object_mask",
    "extract_background_clean_with_audit",
    "lab_multiscale_chroma_denoise_01",
    "measure_multiscale_sky_noise",
    "robust_star_ensemble_wb",
    "run_finish_lab_v2",
    "stretch_stars_compact",
    "tone_map_color_preserving",
]


@dataclass
class FinishV2Metrics:
    wb_method: str
    wb_gains: tuple[float, float, float]
    be_mode: str
    sig_hi_pre: float
    sig_hi_post: float
    sig_mottle_30_200: float
    sig_multi: float
    target_bg: float
    stretch_d1: float
    stretch_b: float
    stretch_gamma: float
    black_pt_sigma: float
    ap41_mode: str
    ap41_s: float
    color_pres: dict[str, Any] | None = None
    stage_audit: dict[str, Any] | None = None


def _release_cupy_pool_if_loaded() -> None:
    cp = sys.modules.get("cupy")
    if cp is None:
        return
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except (RuntimeError, OSError, AttributeError) as exc:
        log.warning("CuPy pool cleanup warning: %s", exc)


def run_finish_lab_v2(
    raw_cropped_hwc: np.ndarray,
    hdr,
    *,
    scene_class: str,
    use_nafnet: bool,
    use_ap41_gpu: bool = True,
    target_bg: float = 0.038,
    use_alcyone: bool = True,
) -> tuple[np.ndarray, np.ndarray, FinishV2Metrics]:
    """Run modular AP-42 finish_v2 pipeline -> `(lin_deconv_hwc, final_01, metrics)`."""
    from astrostack.ai.alcyone_v10 import try_create_alcyone_v10_denoiser
    from astrostack.ai.nafnet_starless import (
        NAFNetStarlessSeparator,
        build_6ch_dual_range_chw,
        calibrate_hdr_asinh_domain,
        radial_chroma_clamped_core_repair,
        reconstruct_linear_conservation,
    )
    from astrostack.ai.spatial_deconv import deconvolve_spatially_varying
    from astrostack.color_calib import align_rgb_channels_subpixel, despike_isolated_impulses
    from astrostack.errors import StackError

    hwc = np.asarray(raw_cropped_hwc, dtype=np.float32)
    fin_in = np.isfinite(hwc).all(axis=2)
    p999_in = float(np.percentile(hwc[fin_in], 99.9)) if fin_in.any() else 1000.0
    input_scale = 65535.0 if (0.0 < p999_in <= 2.5) else 1.0
    if input_scale != 1.0:
        hwc = np.where(fin_in[..., None], hwc * np.float32(input_scale), np.nan).astype(np.float32)
    h, w, _ = hwc.shape
    filt_str = str(hdr.get("FILTER", "") or "").lower()
    is_lp = any(k in filt_str for k in ("lp", "l-extreme", "lextreme", "l-enhance", "lenhance", "dual", "ha", "oiii", "narrowband"))
    is_diffuse = scene_class in ("REFLECTION_CLUSTER", "HDR_CORE")

    try:
        hwc, _ = despike_isolated_impulses(hwc, sigma_thr=12.0)
        hwc, _ = align_rgb_channels_subpixel(hwc)
    except (StackError, ValueError, RuntimeError, ArithmeticError) as exc:
        log.warning("Pre-BE despike/align skipped cleanly (%s)", exc)

    hwc_be, obj_mask, star_cores_mask, be_tag, be_audit = extract_background_clean_with_audit(
        hwc, hdr, is_diffuse=is_diffuse, log=log
    )
    fin_be = np.isfinite(hwc_be).all(axis=2)
    lum_be = (0.2126 * hwc_be[..., 0] + 0.7152 * hwc_be[..., 1] + 0.0722 * hwc_be[..., 2]).astype(np.float32)
    sky_be = fin_be & (~obj_mask)
    dx_pre = np.abs(lum_be[:, 1:] - lum_be[:, :-1])
    dx_m = sky_be[:, 1:] & sky_be[:, :-1]
    dx_valid = dx_pre[dx_m] if dx_m.any() else dx_pre[np.isfinite(dx_pre)]
    sig_hi_pre = max(1.4826 * (float(np.median(dx_valid)) if dx_valid.size else 1e-6) / math.sqrt(2.0), 1e-6)

    sky_be_med = np.array(
        [
            float(np.median(hwc_be[..., c][sky_be])) if sky_be.any() else float(np.median(hwc_be[..., c][fin_be]))
            for c in range(3)
        ],
        dtype=np.float32,
    )
    ped_orig = float(np.mean(sky_be_med))
    work_ped0 = np.where(fin_be[..., None], hwc_be - sky_be_med[None, None, :], np.nan).astype(np.float32)
    work_ped0, wb_gains, wb_method = run_white_balance_cascade(work_ped0, hdr, is_lp=is_lp)

    orig_ped_val = ped_orig
    fin_ped = float(min(max(orig_ped_val * 0.14, 48.0 * sig_hi_pre, 150.0), orig_ped_val if orig_ped_val > 10.0 else 150.0))
    work_fin = np.where(np.isfinite(work_ped0), work_ped0 + np.float32(fin_ped), np.nan).astype(np.float32)

    work_fin = _neutralize_to_pedestal_exact(work_fin, fin_ped, obj_mask)
    color_pres_info = measure_color_preservation_gate(hwc, work_fin, obj_mask, wb_gains, fin_ped)

    try:
        work_fin = apply_linear_chroma_cleanup(work_fin, obj_mask, fin_ped, is_lp=is_lp, suppress_fringe=True)
    except (StackError, ValueError, RuntimeError, ArithmeticError, ImportError) as exc:
        log.warning("Linear SCNR/fringe cleanup skipped (%s)", exc)

    _release_cupy_pool_if_loaded()
    poisson_alpha = 0.0
    alcyone_str = (0.84 if is_lp else 0.86) if use_nafnet else 0.52
    if use_alcyone:
        alcy = try_create_alcyone_v10_denoiser(use_gpu=True)
        if alcy is not None:
            try:
                work_fin, poisson_alpha = alcyone_poisson_highpass_denoise(
                    work_fin,
                    alcy,
                    fin_ped,
                    sig_hi_pre,
                    strength=alcyone_str,
                    hp_sigma=14.0,
                )
            finally:
                alcy.close()

    work_fin = _neutralize_to_pedestal_exact(work_fin, fin_ped, obj_mask)
    sky_med, mad_post, sig_hi_post, sig_mottle, sig_multi = measure_multiscale_sky_noise(work_fin, sig_hi_pre, obj_mask)
    fin_m = np.isfinite(work_fin).all(axis=2)

    ap41_mode = "SKIP"
    ap41_s = 0.0
    sat_lift = 1.15 if use_nafnet else 1.24
    n_halo_shelves = 0
    n_recomp_oog = 0

    if use_nafnet:
        sep = NAFNetStarlessSeparator(use_gpu=True, use_tf32=0)
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        dom = calibrate_hdr_asinh_domain(work_fin, softness=16.0, min_scale=200.0)
        inp_chw = build_6ch_dual_range_chw(work_fin, dom)
        if pad_h or pad_w:
            inp_chw = np.pad(inp_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        sep_res = sep.separate_tiled(inp_chw, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=work_fin)
        sl_lin, st_lin = reconstruct_linear_conservation(work_fin, np.moveaxis(sep_res.starless, 0, -1)[:h, :w, :], dom)
        sl_lin, n_rep = radial_chroma_clamped_core_repair(sl_lin, work_fin)
        if n_rep > 0:
            st_lin = np.where(fin_m[..., None], work_fin - sl_lin, np.nan).astype(np.float32)

        dres = deconvolve_spatially_varying(
            work_fin,
            scene_class=scene_class,
            starless_lin=sl_lin,
            stars_lin=st_lin,
            measure_after=True,
            use_gpu=use_ap41_gpu,
        )
        ap41_mode, ap41_s = dres.ap41_mode, float(dres.elapsed_s)
        if not dres.ap41_mode.startswith("SKIP") and dres.starless_image is not None:
            lin_out = suppress_deconv_moats(dres.image, work_fin, star_cores_mask, fin_ped, sig_hi_pre)
            sl_pre_polish = suppress_deconv_moats(
                dres.starless_image, sl_lin, star_cores_mask, fin_ped, sig_hi_pre, is_split_starless=True
            )
            # Extract stars BEFORE smoothing/bridging `sl_deconv` so smoothed nebula pebbles NEVER leak back into stars!
            lin_out = np.where(
                np.isfinite(lin_out) & star_cores_mask[..., None],
                np.maximum(lin_out, sl_pre_polish - np.float32(0.15 * max(sig_hi_pre, 1e-4))),
                lin_out,
            ).astype(np.float32)
            st_raw = np.where(np.isfinite(lin_out), np.maximum(lin_out - sl_pre_polish, 0.0), 0.0).astype(np.float32)
            # Sharp 0.85px envelope keeps compact 2-3px faint field stars in sky (~obj_mask) at 100% strength!
            st_lin_p = np.maximum(np.nan_to_num(st_lin, nan=0.0), 0.0)
            st_lin_pk = np.max(st_lin_p, axis=2).astype(np.float32)
            thr_env = np.float32(0.85 * max(sig_hi_post, 0.20))
            span_env = np.float32(max(1.8 * max(sig_hi_post, 0.20), 0.5))
            w_star_raw = np.clip((st_lin_pk - thr_env) / span_env, 0.0, 1.0)
            w_star_env = np.clip(cv2.GaussianBlur(w_star_raw, (0, 0), 0.65), 0.0, 1.0)
            w_core_env = np.clip(cv2.GaussianBlur(star_cores_mask.astype(np.float32), (0, 0), 2.5), 0.0, 1.0)
            w_st = np.maximum(w_star_env, w_core_env)
            st_deconv = np.where(np.isfinite(lin_out), st_raw * w_st[..., None], np.nan).astype(np.float32)
            # Protect outer bright-star skirts (below 0.40 * local_max) from AP41 R/G ring shift without blurring cores!
            st_dec_p = np.maximum(np.nan_to_num(st_deconv, nan=0.0), 0.0)
            l_dec_s = (0.2126 * st_dec_p[..., 0] + 0.7152 * st_dec_p[..., 1] + 0.0722 * st_dec_p[..., 2]).astype(np.float32)
            l_lin_s = (0.2126 * st_lin_p[..., 0] + 0.7152 * st_lin_p[..., 1] + 0.0722 * st_lin_p[..., 2]).astype(np.float32)
            l_dec_pk = cv2.dilate(l_dec_s, np.ones((7, 7), np.uint8))
            skirt_only = np.clip((0.42 * l_dec_pk - l_dec_s) / np.maximum(0.20 * l_dec_pk, 1.0), 0.0, 1.0)
            chroma_blend = np.clip((l_dec_s - np.float32(3.0 * sig_hi_post)) / np.float32(max(9.0 * sig_hi_post, 1.0)), 0.0, 1.0)
            chroma_blend *= np.clip((l_lin_s - np.float32(2.0 * sig_hi_post)) / np.float32(max(6.0 * sig_hi_post, 1.0)), 0.0, 1.0) * skirt_only
            st_recolored = st_lin_p * (l_dec_s / np.maximum(l_lin_s, 1e-4))[..., None]
            st_deconv = np.where(
                np.isfinite(lin_out),
                (1.0 - chroma_blend[..., None]) * st_dec_p + chroma_blend[..., None] * st_recolored,
                np.nan,
            ).astype(np.float32)
            # Return non-star nebula flux gated out of st_raw (e.g. faint OIII strands) back to starless inside obj_mask
            neb_return = np.where((fin_m & obj_mask & (~star_cores_mask))[..., None], st_raw * (1.0 - w_st)[..., None], 0.0).astype(np.float32)
            sl_pre_polish = np.where(fin_m[..., None], sl_pre_polish + neb_return, np.nan).astype(np.float32)

            if dres.ap41_mode == "SPLIT_LAYER":
                sl_deconv = polish_starless_luma_rl_grain(
                    sl_pre_polish, fin_m, fin_ped, max(sig_hi_post, 0.25), poisson_alpha
                )
            else:
                sl_deconv = sl_pre_polish
        else:
            lin_out, sl_deconv = work_fin, sl_lin
            st_deconv = np.where(fin_m[..., None], np.maximum(lin_out - sl_deconv, 0.0), np.nan).astype(np.float32)

        # Unified linear recompose (`sl_deconv + gently rolled bright star peaks`) eliminates Screen discs & preserves cores
        st_l = (0.2126 * st_deconv[..., 0] + 0.7152 * st_deconv[..., 1] + 0.0722 * st_deconv[..., 2]).astype(np.float32)
        sat_thr = np.float32(np.clip(95.0 * max(sig_multi, 1.0), 1900.0, 3200.0))
        roll_sc = np.float32(np.clip(260.0 * max(sig_multi, 1.0), 6500.0, 12000.0))
        k_st = np.where(
            fin_m & (st_l > sat_thr),
            (sat_thr + roll_sc * np.log1p(np.maximum(st_l - sat_thr, 0.0) / roll_sc))
            / np.maximum(st_l, np.float32(1e-6)),
            np.float32(1.0),
        ).astype(np.float32)
        lin_comb = np.where(fin_m[..., None], sl_deconv + np.nan_to_num(st_deconv, nan=0.0) * k_st[..., None], np.nan).astype(np.float32)
        lin_out = _neutralize_to_pedestal_exact(lin_comb, fin_ped, obj_mask)
        final_pre_lab, tm_info = tone_map_color_preserving(
            lin_out,
            mad_post,
            sig_multi,
            target_bg=target_bg,
            sat_boost=1.22 if is_lp else 1.18,
            mottle_slope_cap=0.042,
            sig_mottle=sig_mottle,
            is_split_starless=True,
            is_lp=is_lp,
            sky_med_ref=fin_ped,
            star_mask=star_cores_mask,
        )
    else:
        dres = deconvolve_spatially_varying(work_fin, scene_class=scene_class, measure_after=True, use_gpu=use_ap41_gpu)
        ap41_mode, ap41_s = dres.ap41_mode, float(dres.elapsed_s)
        lin_out = (
            suppress_deconv_moats(dres.image, work_fin, star_cores_mask, fin_ped, sig_hi_pre)
            if not dres.ap41_mode.startswith("SKIP")
            else work_fin
        )
        lin_out = _neutralize_to_pedestal_exact(lin_out, fin_ped, obj_mask)
        _sb_single = 1.24 if float(np.percentile(lin_out[np.isfinite(lin_out).all(axis=2)], 99.95)) > fin_ped + 250.0 else 1.14
        final_pre_lab, tm_info = tone_map_color_preserving(
            lin_out,
            mad_post,
            sig_multi,
            target_bg=target_bg,
            sat_boost=_sb_single,
            mottle_slope_cap=0.042,
            sig_mottle=sig_mottle,
            is_split_starless=False,
            is_lp=is_lp,
            sky_med_ref=fin_ped,
            star_mask=star_cores_mask,
        )

    if not is_lp:
        # Card 145 Maximum Neutral SCNR preserves blue reflection tails (M45/Iris) with zero magenta shift
        from astrostack.stretch import scnr_green
        _sc_m = np.where(fin_m, np.maximum(star_cores_mask.astype(np.float32), obj_mask.astype(np.float32)), 1.0).astype(np.float32)
        final_pre_lab = scnr_green(np.nan_to_num(final_pre_lab, nan=target_bg), amount=0.32, mode="max", protect=_sc_m)
        if not fin_m.all():
            final_pre_lab[~fin_m] = np.nan
    final_01 = lab_multiscale_chroma_denoise_01(
        final_pre_lab,
        snr_low=1.45,
        snr_high=2.75,
        sky_desat_floor=0.006,
        obj_mask=obj_mask,
        star_mask=star_cores_mask,
    )

    if input_scale != 1.0:
        inv_s = np.float32(1.0 / input_scale)
        lin_out = np.where(np.isfinite(lin_out), lin_out * inv_s, np.nan).astype(np.float32)
        sig_hi_pre *= float(inv_s)
        sig_hi_post *= float(inv_s)
        sig_mottle *= float(inv_s)
        sig_multi *= float(inv_s)

    stage_audit: dict[str, Any] = {
        "be_and_mask": be_audit,
        "wb": {"method": wb_method, "gains": [round(float(g), 4) for g in wb_gains], "is_lp": bool(is_lp)},
        "denoise": {"poisson_alpha": poisson_alpha, "sig_hi_pre": round(sig_hi_pre, 4), "sig_hi_post": round(sig_hi_post, 4), "sig_mottle": round(sig_mottle, 4)},
        "split_and_ap41": {"use_nafnet": bool(use_nafnet), "ap41_mode": ap41_mode, "ap41_s": round(ap41_s, 3), "n_halo_shelves_bridged": int(n_halo_shelves)},
        "tone_and_oklab": {
            "hdr_core": bool(tm_info.get("hdr_core")),
            "hdr_guided_frac": float(tm_info.get("hdr_guided_frac", 0.0)),
            "tone_oog_px": int(tm_info.get("oklab_oog_px", 0)),
            "recomp_oog_px": int(n_recomp_oog),
        },
    }

    return lin_out, final_01, FinishV2Metrics(
        wb_method=wb_method,
        wb_gains=wb_gains,
        be_mode=be_tag,
        sig_hi_pre=float(f"{sig_hi_pre:.4g}"),
        sig_hi_post=float(f"{sig_hi_post:.4g}"),
        sig_mottle_30_200=float(f"{sig_mottle:.4g}"),
        sig_multi=float(f"{sig_multi:.4g}"),
        target_bg=target_bg,
        stretch_d1=tm_info["d1"],
        stretch_b=tm_info["b1"],
        stretch_gamma=tm_info["gamma"],
        black_pt_sigma=tm_info["black_pt_sigma"],
        ap41_mode=ap41_mode,
        ap41_s=round(ap41_s, 3),
        color_pres=color_pres_info,
        stage_audit=stage_audit,
    )
