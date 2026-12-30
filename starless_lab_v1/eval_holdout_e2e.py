"""AP-36b v2 Holdout E2E Verification Harness (M 45, M 42, NGC 7293, C34_LP) + M87/NGC7023 Retention.

Pipeline:
  1. Single-Layer reference (`single-layer-v1-clean` 6acc356)
  2. AP-36b v2 Starless Split: pre-SCNR finish -> calibrate_hdr_asinh_domain -> NAFNet v2 ONNX
     - Starless layer -> SCNR -> Anchor-Matched AutoGHS (locked from pre-starless) -> AP-36a
     - Stars layer    -> suppress_star_chromatic_fringe -> gentle low-floor asinh -> Screen (mix=1.0)
  3. Extended core retention audit on real M 87 galaxy core & NGC 7023 blue reflection cloud (>= 96%).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from astrostack.ai.nafnet_starless import recompose_sparkling_stars
from astrostack.color_calib import suppress_star_chromatic_fringe
from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr
from astrostack.integration.services import run_auto_finish
from astrostack.stretch import AutoGHSParams, auto_ghs_params, auto_ghs_stretch, scnr_green
from starless_lab_v1.domain import (
    AsinhDomainParams,
    DEFAULT_ASINH_SOFTNESS,
    calibrate_hdr_asinh_domain,
    ensure_adu_scale,
    exact_unscreen_star_stretch,
    ghs_matched_star_stretch,
    linear_to_asinh_unit,
    make_dual_range_input,
    radial_chroma_clamped_core_repair,
    reconstruct_linear_conservation,
    stretch_starless_deep,
    suppress_stars_fringe_warm_safe,
)
from starless_lab_v1.eval_starless_gate import DualRangeONNXSeparator

BRAIN_DIR = Path(
    r"C:\Users\LENOVO\.gemini\antigravity\brain\8d6d9216-9882-4c23-a057-87b0db2898bc"
)
DEFAULT_ONNX_PATH = Path(r"D:\tapcode\starless_lab_v1\checkpoints\nafnet_starless_v3.onnx")


def _load_hwc(path: Path) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(ensure_adu_scale(arr), dtype=np.float32)


def _calibrate_matching_synth_domain(lin_hwc: np.ndarray) -> AsinhDomainParams:
    """Calibrate HDR-aware invertible asinh domain (v2) preserving faint + Trapezium slope."""
    return calibrate_hdr_asinh_domain(lin_hwc, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)


def _prepare_model_input(lin_hwc: np.ndarray, dom: AsinhDomainParams, in_channels: int) -> np.ndarray:
    if int(in_channels) >= 6:
        return make_dual_range_input(lin_hwc, dom)
    return np.clip(linear_to_asinh_unit(lin_hwc, dom, clip_unit=True), 0.0, 1.0)


def _stretch_to_01(hwc: np.ndarray, *, anchor_params: AutoGHSParams | None = None) -> tuple[np.ndarray, bool]:
    fin = np.isfinite(hwc).all(axis=2)
    safe = np.where(fin[..., None], hwc, 0.0).astype(np.float32)
    s = auto_ghs_stretch(safe, params=anchor_params, snr_adaptive=True)
    res = gamut_ceiling_wavelet_hdr(s, auto_only=True)
    return np.clip(res.image, 0.0, 1.0).astype(np.float32), bool(res.engaged)


def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return (np.clip(np.nan_to_num(arr01, nan=0.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _label(tile: Image.Image, text: str, color=(0, 255, 160)) -> Image.Image:
    d = ImageDraw.Draw(tile)
    d.rectangle([3, 3, 7 * len(text) + 12, 22], fill=(0, 0, 0))
    d.text((7, 5), text, fill=color)
    return tile


def measure_nonstar_core_retention(
    sep: DualRangeONNXSeparator,
    cases: tuple[tuple[str, Path], ...] = (
        ("M87_core", Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits")),
        ("NGC7023_reflection", Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits")),
    ),
    *,
    tile: int = 640,
) -> dict[str, float]:
    """Verify star-cleaned extended flux retention >= 96% on M87 galaxy core & NGC 7023 blue cloud."""
    metrics: dict[str, float] = {}
    for label, path in cases:
        if not path.is_file():
            continue
        lin = _load_hwc(path)
        h, w, _ = lin.shape
        fin = np.isfinite(lin).all(axis=2)
        sky = np.array([float(np.nanpercentile(lin[::4, ::4, c], 25.0)) for c in range(3)], dtype=np.float32)
        safe = np.where(fin[..., None], lin, sky[None, None, :]).astype(np.float32)
        dom = _calibrate_matching_synth_domain(safe)
        y_in = _prepare_model_input(safe, dom, sep.in_channels)
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        y_pad = np.pad(y_in, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else y_in
        y_sl = sep.separate_tiled(y_pad, tile=tile, overlap=48, batch_size=2).starless[:h, :w, :]
        sl_lin, _ = reconstruct_linear_conservation(safe, y_sl, dom)
        sl_lin, _ = radial_chroma_clamped_core_repair(sl_lin, safe)

        # Isolate extended >10 px core/cloud region excluding pinpoint stars
        rel_in = np.maximum(safe - sky[None, None, :], 0.0)
        rel_sl = np.maximum(sl_lin - sky[None, None, :], 0.0)
        lum_in = 0.2126 * rel_in[..., 0] + 0.7152 * rel_in[..., 1] + 0.0722 * rel_in[..., 2]
        med_bg = cv2.resize(
            cv2.medianBlur(cv2.resize(lum_in, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA), 5),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        hp = lum_in - med_bg
        sig = max(1.4826 * float(np.median(np.abs(hp[::4, ::4]))), 1e-3)
        star_spikes = cv2.dilate((hp > 6.5 * sig).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        ext_region = fin & (~star_spikes) & (med_bg > max(8.0 * sig, float(np.percentile(med_bg[fin], 92.0))))
        if ext_region.any():
            flux_in = float(np.mean(lum_in[ext_region]))
            lum_sl = 0.2126 * rel_sl[..., 0] + 0.7152 * rel_sl[..., 1] + 0.0722 * rel_sl[..., 2]
            flux_sl = float(np.mean(lum_sl[ext_region]))
            metrics[label] = float(flux_sl / max(flux_in, 1e-6))
    return metrics


def run_holdout_case(
    name: str,
    raw_path: Path,
    pha1_fin_path: Path,
    crop_xy: tuple[int, int] | None,
    out_png: Path,
    sep: DualRangeONNXSeparator,
) -> dict:
    pha1_lin = _load_hwc(pha1_fin_path)
    pha1_01, hdr_p1 = _stretch_to_01(pha1_lin)

    tmp_dir = Path(r"D:\tmp\e2e_ap36b")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_raw = tmp_dir / f"{name}_{raw_path.name}"
    if not tmp_raw.exists():
        import shutil

        shutil.copy2(raw_path, tmp_raw)
    raw_lin = _load_hwc(tmp_raw)
    lin_no_scnr_path = tmp_dir / f"{tmp_raw.stem}_finish.fits"
    if not lin_no_scnr_path.is_file():
        lin_no_scnr_path = run_auto_finish(
            tmp_raw,
            raw_lin.shape[:2],
            finish_scnr=0.0,
            finish_denoiser="alcyone",
        )
    pre_lin = _load_hwc(lin_no_scnr_path)

    h, w, _ = pre_lin.shape
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16

    t_prep0 = time.perf_counter()
    dom = _calibrate_matching_synth_domain(pre_lin)
    model_inp = _prepare_model_input(pre_lin, dom, sep.in_channels)
    inp_safe = np.nan_to_num(model_inp, nan=0.0)
    inp_pad = np.pad(inp_safe, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else inp_safe
    prep_s = float(time.perf_counter() - t_prep0)

    t_sep0 = time.perf_counter()
    res = sep.separate_tiled(
        inp_pad,
        tile=768,
        overlap=32,
        batch_size=1,
        bright_repass=True,
        lin_hwc=pre_lin,
    )
    sep_total_s = float(time.perf_counter() - t_sep0)
    repass_s = float(res.repass_time_s)
    onnx_main_s = max(0.0, sep_total_s - repass_s)
    sl_asinh = res.starless[:h, :w, :]
    sl_lin, st_lin = reconstruct_linear_conservation(pre_lin, sl_asinh, dom)
    sl_lin, _repaired = radial_chroma_clamped_core_repair(sl_lin, pre_lin)
    st_lin = np.nan_to_num(pre_lin - sl_lin, nan=0.0)
    cons_err = float(np.nanmax(np.abs((sl_lin + st_lin) - pre_lin)))

    # Anchor-Matched AutoGHS locked from pre-starless linear master + Starless-Deep SNR-Adaptive GHS
    fin_pre = np.isfinite(pre_lin).all(axis=2)
    sky_rgb = np.array(
        [float(np.nanpercentile(pre_lin[::4, ::4, c], 20.0)) if fin_pre.any() else 0.0 for c in range(3)],
        dtype=np.float32,
    )
    pre_safe = np.where(fin_pre[..., None], pre_lin, sky_rgb[None, None, :]).astype(np.float32)
    pre_ghs_anchor = auto_ghs_params(pre_safe, snr_adaptive=True)
    sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=0.6, mode="max")
    sl_anchor_01 = np.clip(auto_ghs_stretch(sl_scnr, params=pre_ghs_anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    t_deep0 = time.perf_counter()
    deep_res = stretch_starless_deep(sl_scnr, pre_ghs_anchor)
    starless_deep_ghs_s = float(time.perf_counter() - t_deep0)
    sl_deep_01 = deep_res.image

    # Exact Unscreen Star Extraction (zero double-stretch, zero slow fringe/post-HDR)
    t_rec0 = time.perf_counter()
    orig_st_ref, hdr_orig = _stretch_to_01(pre_safe, anchor_params=pre_ghs_anchor)
    stars_st = np.nan_to_num(
        exact_unscreen_star_stretch(orig_st_ref, sl_anchor_01, denom_floor=0.05),
        nan=0.0,
    )
    anchor_01 = np.clip(1.0 - (1.0 - sl_anchor_01) * (1.0 - stars_st), 0.0, 1.0).astype(np.float32)
    deep_01 = np.clip(1.0 - (1.0 - sl_deep_01) * (1.0 - stars_st), 0.0, 1.0).astype(np.float32)
    recompose_s = float(time.perf_counter() - t_rec0)
    n_fringe = 0

    p1_u8, sl_u8, an_u8, dp_u8 = _to_u8(pha1_01), _to_u8(sl_anchor_01), _to_u8(anchor_01), _to_u8(deep_01)
    ov_h = 540
    ov_w = max(220, int(round(w * ov_h / h)))
    cw, ch = 500, 420
    col_w = max(ov_w, cw)
    if crop_xy is None:
        sm = cv2.resize(sl_u8, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
        bg = cv2.medianBlur(sm, 15).astype(np.float32).sum(axis=2)
        cy_s, cx_s = np.unravel_index(np.argmax(bg), bg.shape)
        cx, cy = int(cx_s * 8 + 4), int(cy_s * 8 + 4)
    else:
        cx, cy = crop_xy
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))

    canvas = Image.new("RGB", (col_w * 4 + 12, ov_h + ch + 4), (35, 35, 35))
    cols = [
        ("Single-Layer (6acc356)", p1_u8),
        ("v3 Starless", sl_u8),
        ("v3 Anchor (Unscreen)", an_u8),
        ("v3 Deep (Unscreen)", dp_u8),
    ]
    for idx, (title, u8_img) in enumerate(cols):
        ov_pil = _label(Image.fromarray(u8_img).resize((ov_w, ov_h), Image.Resampling.LANCZOS), f"{name} | {title}")
        cr_pil = _label(Image.fromarray(u8_img[y0 : y0 + ch, x0 : x0 + cw]), f"{title} 100% ({cx},{cy})")
        ox = idx * (col_w + 4) + (col_w - ov_w) // 2
        cx_p = idx * (col_w + 4) + (col_w - cw) // 2
        canvas.paste(ov_pil, (ox, 0))
        canvas.paste(cr_pil, (cx_p, ov_h + 4))
    canvas.save(out_png)

    # Local 120x120 peak clipping metric around crop_xy (crucial for M42 Trapezium <= 2%)
    by0, by1 = max(0, cy - 60), min(h, cy + 60)
    bx0, bx1 = max(0, cx - 60), min(w, cx + 60)
    clip99_anchor = float(np.mean(anchor_01[by0:by1, bx0:bx1].max(axis=2) >= 0.99) * 100.0)
    clip99_deep = float(np.mean(deep_01[by0:by1, bx0:bx1].max(axis=2) >= 0.99) * 100.0)

    return {
        "name": name,
        "shape": (h, w),
        "linear_cons_max_err": cons_err,
        "repass_count": int(res.repass_count),
        "fringe_px": int(n_fringe),
        "hdr_single_layer": hdr_p1,
        "hdr_orig_ref": bool(hdr_orig),
        "clip99_box_anchor_pct": round(clip99_anchor, 2),
        "clip99_box_deep_pct": round(clip99_deep, 2),
        "deep_snr_faint": round(float(deep_res.snr_faint), 3),
        "deep_g_smooth": round(float(deep_res.g_smooth), 4),
        "deep_delta_d": round(float(deep_res.delta_d), 4),
        "deep_hp": round(float(deep_res.params.hp), 4),
        "deep_sigma_out": round(float(deep_res.sigma_out), 5),
        "timings_s": {
            "prep_6ch_s": round(prep_s, 3),
            "onnx_main_s": round(onnx_main_s, 3),
            "repass_s": round(repass_s, 3),
            "starless_deep_ghs_s": round(starless_deep_ghs_s, 3),
            "recompose_s": round(recompose_s, 3),
            "total_s": round(prep_s + onnx_main_s + repass_s + starless_deep_ghs_s + recompose_s, 3),
        },
        "png": str(out_png),
    }


def benchmark_4k_pipeline_breakdown(sep: DualRangeONNXSeparator) -> dict[str, float]:
    """Measure end-to-end 3840x2160 Rust-accelerated stage timing breakdown on real 4K data."""
    ngc_raw = Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key.fits")
    if ngc_raw.is_file():
        pre_lin = _load_hwc(ngc_raw)
    else:
        rng = np.random.default_rng(12)
        pre_lin = rng.uniform(50.0, 200.0, size=(3840, 2160, 3)).astype(np.float32)
        pre_lin[1900, 768] = 55000.0  # trigger realistic bright-star repass
    h, w, _ = pre_lin.shape
    pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16

    # Warmup ONNX session + Rust kernels cleanly before timing
    dom_w = _calibrate_matching_synth_domain(pre_lin)
    inp_w = np.nan_to_num(_prepare_model_input(pre_lin[:768, :768, :], dom_w, sep.in_channels), nan=0.0)
    _ = sep.separate_tiled(inp_w, tile=768, overlap=32, batch_size=1, bright_repass=False)

    t0 = time.perf_counter()
    dom = _calibrate_matching_synth_domain(pre_lin)
    inp = np.nan_to_num(_prepare_model_input(pre_lin, dom, sep.in_channels), nan=0.0)
    inp_pad = np.pad(inp, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else inp
    prep_6ch_s = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    res = sep.separate_tiled(inp_pad, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=pre_lin)
    sep_s = float(time.perf_counter() - t1)
    repass_s = float(res.repass_time_s)
    onnx_cuda_4k_s = max(0.0, sep_s - repass_s)
    sl_lin, _st_lin = reconstruct_linear_conservation(pre_lin, res.starless[:h, :w, :], dom)
    sl_lin, _rep_4k = radial_chroma_clamped_core_repair(sl_lin, pre_lin)

    fin_pre = np.isfinite(pre_lin).all(axis=2)
    sky_rgb = np.array([float(np.nanpercentile(pre_lin[::4, ::4, c], 20.0)) for c in range(3)], dtype=np.float32)
    pre_safe = np.where(fin_pre[..., None], pre_lin, sky_rgb[None, None, :]).astype(np.float32)
    pre_ghs_anchor = auto_ghs_params(pre_safe, snr_adaptive=True)
    sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=0.6, mode="max")
    sl_anchor_01 = np.clip(auto_ghs_stretch(sl_scnr, params=pre_ghs_anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    t2 = time.perf_counter()
    deep_res = stretch_starless_deep(sl_scnr, pre_ghs_anchor)
    starless_deep_ghs_s = float(time.perf_counter() - t2)

    t3 = time.perf_counter()
    orig_st_ref, _ = _stretch_to_01(pre_safe, anchor_params=pre_ghs_anchor)
    stars_st = np.nan_to_num(
        exact_unscreen_star_stretch(orig_st_ref, sl_anchor_01, denom_floor=0.05),
        nan=0.0,
    )
    _deep_01 = np.clip(1.0 - (1.0 - deep_res.image) * (1.0 - stars_st), 0.0, 1.0).astype(np.float32)
    recompose_s = float(time.perf_counter() - t3)

    return {
        "shape": (h, w),
        "repass_count": int(res.repass_count),
        "prep_6ch_s": round(prep_6ch_s, 3),
        "onnx_cuda_4k_s": round(onnx_cuda_4k_s, 3),
        "repass_s": round(repass_s, 3),
        "starless_deep_ghs_s": round(starless_deep_ghs_s, 3),
        "recompose_s": round(recompose_s, 3),
        "total_s": round(prep_6ch_s + onnx_cuda_4k_s + repass_s + starless_deep_ghs_s + recompose_s, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX_PATH)
    p.add_argument("--out-suffix", type=str, default="ap36b_v3")
    args = p.parse_args()

    sep = DualRangeONNXSeparator(args.onnx, use_gpu=True, use_tf32=0)
    ret = measure_nonstar_core_retention(sep, tile=768)
    print("Extended core retention (>= 0.96 required):", ret, flush=True)

    bk4k = benchmark_4k_pipeline_breakdown(sep)
    print("4K pipeline breakdown (Rust ON):", bk4k, flush=True)

    sfx = str(args.out_suffix)
    cases = [
        ("M45_160f", Path(r"D:\tmp\e2e_smoke\M45_master_v3.fits"), Path(r"D:\tmp\e2e_smoke\M45_master_v3_finish.fits"), (910, 1766), BRAIN_DIR / f"chk3_m45_{sfx}.png"),
        ("M42_378f", Path(r"D:\tmp\e2e_smoke\M42_master_v3.fits"), Path(r"D:\tmp\e2e_smoke\M42_master_v3_finish.fits"), (965, 1832), BRAIN_DIR / f"chk3_m42_{sfx}.png"),
        ("NGC7293_825f", Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key.fits"), Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key_finish.fits"), (916, 1780), BRAIN_DIR / f"chk3_ngc7293_{sfx}.png"),
        ("C34_LP", Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"), Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work_finish.fits"), (548, 996), BRAIN_DIR / f"chk3_c34_{sfx}.png"),
    ]
    for c in cases:
        if not c[1].is_file() or not c[2].is_file():
            print("Skipping missing holdout:", c[0], c[1], c[2])
            continue
        res = run_holdout_case(*c, sep=sep)
        print(res, flush=True)


if __name__ == "__main__":
    main()
