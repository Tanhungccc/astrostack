"""Upstream Root-Cause Audit: Edge Purple Tint, Mirror Reflection, and 30-120 px Background Mottling.

Strictly read-only diagnostic + local copy A/B inside starless_lab_v1/.
Does NOT modify AstroStack/src/, rust/, or AstroStack/tests/.
"""
from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("TEMP", "D:/tmp")
os.environ.setdefault("TMP", "D:/tmp")
os.environ.setdefault("TMPDIR", "D:/tmp")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("ASTROSTACK_DISABLE_RUST", "0")

import cv2
import numpy as np
from astropy.io import fits

import astrostack.integration.services as svc
from astrostack.ai.alcyone_v10 import (
    AlcyoneV10Denoiser,
    build_6ch_input,
    denormalize_rgb,
    adaptive_alcyone_strength,
    resolve_alcyone_v10_model_path,
    _hann1d,
)
from astrostack.color_calib import flatten_chromatic_sky
from astrostack.fits_meta import clamp_crop_border, inscribed_coverage_border_from_maps
from astrostack.postprocess import apply_tiled_background_in_memory

from astrostack.stretch import auto_ghs_params, auto_ghs_stretch, scnr_green
from starless_lab_v1.domain import (
    ensure_adu_scale,
    exact_unscreen_star_stretch,
    reconstruct_linear_conservation,
    stretch_starless_deep,
)
from starless_lab_v1.eval_holdout_e2e import _calibrate_matching_synth_domain, _prepare_model_input, _stretch_to_01
from starless_lab_v1.eval_starless_gate import DualRangeONNXSeparator

OUT_PNG = Path(r"D:\tapcode\starless_lab_v1\outputs\audit_bg_edge_mottling.png")
TMP_DIR = Path(r"D:\tmp\audit_bg_edge")
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
ONNX_PATH = Path(r"D:\tapcode\starless_lab_v1\checkpoints\nafnet_starless_v3.onnx")


def load_fits_hwc(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hd:
        arr = np.asarray(hd[0].data, dtype=np.float32)
        hdr = hd[0].header.copy()
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    elif arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    return np.ascontiguousarray(arr, dtype=np.float32), hdr


def write_fits_chw(path: Path, hwc: np.ndarray, hdr: fits.Header) -> None:
    chw = np.ascontiguousarray(np.moveaxis(hwc, -1, 0), dtype=np.float32)
    tmp = path.with_suffix(".tmp.fits")
    fits.PrimaryHDU(chw, header=hdr).writeto(tmp, overwrite=True)
    os.replace(tmp, path)


def compute_services_crop_margins(arr_hwc: np.ndarray, hdr: fits.Header) -> tuple[int, int, int, int]:
    """Exact replica of AstroStack/src/astrostack/integration/services.py:860-919."""
    H, W, _ = arr_hwc.shape
    has_explicit = all(k in hdr for k in ("CROPTOP", "CROPBOT", "CROPLEFT", "CROPRIGHT"))
    l = r = t = b = 0
    if has_explicit:
        l, r, t, b = clamp_crop_border(
            int(hdr["CROPLEFT"]), int(hdr["CROPRIGHT"]),
            int(hdr["CROPTOP"]), int(hdr["CROPBOT"]), H, W,
        )
    else:
        reg_maps = svc._parse_reg_maps_from_history(hdr)
        has_rot = any(abs(bx) > 0.02 or abs(cx) > 0.02 for (_a, bx, _tx), (cx, _d, _ty) in reg_maps)
        if reg_maps and has_rot:
            l, r, t, b = inscribed_coverage_border_from_maps(
                reg_maps, H, W, min_cov_frac=0.85, safety_clamp=True
            )
        else:
            border = svc.coverage_border_from_history(hdr, (H, W))
            if border and any(border):
                l, r, t, b = border
                extra = 28 if max(l, r, t, b) > 32 else 0
                l, r, t, b = clamp_crop_border(l + extra, r + extra, t + extra, b + extra, H, W)
            elif reg_maps:
                l, r, t, b = inscribed_coverage_border_from_maps(
                    reg_maps, H, W, min_cov_frac=0.85, safety_clamp=True
                )
    cur = arr_hwc[t : H - b, l : W - r]
    if not has_explicit:
        tl, tr, tt, tb = svc._detect_legacy_edge_trim(cur)
        l, r, t, b = clamp_crop_border(l + tl, r + tr, t + tt, b + tb, H, W)
    return l, r, t, b


def run_alcyone_local(
    rgb_hwc: np.ndarray,
    *,
    pad_mode: str = "reflect",
    strength: float = 0.85,
) -> tuple[np.ndarray, dict]:
    """Run Alcyone v10 in-memory with selectable padding mode ('reflect', 'edge', or 'constant_sky')."""
    alc_p = resolve_alcyone_v10_model_path()
    assert alc_p is not None, "Alcyone v10 ONNX model not found"
    den = AlcyoneV10Denoiser(alc_p, use_gpu=True)
    try:
        arr = np.asarray(rgb_hwc, dtype=np.float32)
        h, w, _ = arr.shape
        x6, stats, _ = build_6ch_input(arr)
        halo_r = 48
        if pad_mode == "constant_sky":
            # In build_6ch_input, channels 0..2 are normalized relative to sky median (~0)
            cvals = tuple(float(np.nanmedian(x6[c])) for c in range(6))
            x6_pad = np.pad(x6, ((0, 0), (halo_r, halo_r), (halo_r, halo_r)), mode="edge")
            # Override outer 48px border with per-channel median sky so noise/stars never mirror
            sky3 = np.array(cvals, dtype=np.float32)[:, None, None]
            x6_pad[:, :halo_r, :] = sky3
            x6_pad[:, -halo_r:, :] = sky3
            x6_pad[:, :, :halo_r] = sky3
            x6_pad[:, :, -halo_r:] = sky3
        else:
            x6_pad = np.pad(x6, ((0, 0), (halo_r, halo_r), (halo_r, halo_r)), mode=pad_mode)

        tile, overlap, batch_size = 1024, 48, 2
        out_acc = np.zeros((3, h, w), dtype=np.float32)
        w_acc = np.zeros((1, h, w), dtype=np.float32)
        wy = np.maximum(_hann1d(tile), 1e-2) if h > tile else np.ones(h, dtype=np.float32)
        wx = np.maximum(_hann1d(tile), 1e-2) if w > tile else np.ones(w, dtype=np.float32)
        win_full = np.outer(wy, wx).astype(np.float32)

        stride = max(1, tile - overlap)
        ys = list(range(0, max(1, h - tile + 1), stride))
        if ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), stride))
        if xs[-1] + tile < w:
            xs.append(max(0, w - tile))

        strength_f, spatial_relief = adaptive_alcyone_strength(stats.sigma_luma, strength)
        str_hw = None
        if spatial_relief > 1e-4:
            lum_norm = (0.2126 * x6[0] + 0.7152 * x6[1] + 0.0722 * x6[2]).astype(np.float32)
            lum_sm = cv2.GaussianBlur(lum_norm, (0, 0), sigmaX=1.5)
            t_sig = np.clip((lum_sm - 10.0) / 12.0, 0.0, 1.0)
            str_hw = (strength_f * (1.0 - spatial_relief * t_sig)).astype(np.float32)

        buckets: dict[tuple[int, int], list[tuple[int, int, int, int, np.ndarray]]] = {}
        for y0 in ys:
            y1 = min(h, y0 + tile)
            for x0 in xs:
                x1 = min(w, x0 + tile)
                patch = x6_pad[:, y0 : y1 + 2 * halo_r, x0 : x1 + 2 * halo_r]
                th, tw = patch.shape[1], patch.shape[2]
                pad_h = (8 - th % 8) % 8
                pad_w = (8 - tw % 8) % 8
                if pad_h or pad_w:
                    pm = "edge" if pad_mode == "constant_sky" else pad_mode
                    patch = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), mode=pm)
                buckets.setdefault((patch.shape[1], patch.shape[2]), []).append((y0, y1, x0, x1, patch))

        for items in buckets.values():
            for i in range(0, len(items), batch_size):
                chunk = items[i : i + batch_size]
                inp = np.stack([it[4] for it in chunk], axis=0).astype(np.float32, copy=False)
                pred_b = den.session.run([den.output_name], {den.input_name: inp})[0]
                for b_idx, (y0, y1, x0, x1, _) in enumerate(chunk):
                    ph, pw = y1 - y0, x1 - x0
                    pred_full = pred_b[b_idx, :, halo_r : halo_r + ph, halo_r : halo_r + pw]
                    x_in = x6[:3, y0:y1, x0:x1]
                    str_tile = str_hw[None, y0:y1, x0:x1] if str_hw is not None else strength_f
                    pred_blend = x_in + str_tile * (pred_full - x_in)
                    win = win_full[:ph, :pw][None, ...]
                    out_acc[:, y0:y1, x0:x1] += pred_blend * win
                    w_acc[:, y0:y1, x0:x1] += win

        out_norm = out_acc / np.maximum(w_acc, 1e-6)
        res_hwc = denormalize_rgb(out_norm, stats)
        return res_hwc, {
            "effective_strength": float(strength_f),
            "sigma_luma": float(stats.sigma_luma),
        }
    finally:
        den.close()


def run_nafnet_v3_on_hwc(
    sep: DualRangeONNXSeparator,
    pre_lin: np.ndarray,
    *,
    pad_mode: str = "reflect",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run NAFNet v3 with selectable edge padding ('reflect', 'edge', or 'constant_sky')."""
    h, w, _ = pre_lin.shape
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    dom = _calibrate_matching_synth_domain(pre_lin)
    model_inp = _prepare_model_input(pre_lin, dom, sep.in_channels)
    inp_safe = np.nan_to_num(model_inp, nan=0.0)
    if pad_h or pad_w:
        if pad_mode == "constant_sky":
            cmed = np.median(inp_safe[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4], axis=(0, 1))
            inp_pad = np.pad(inp_safe, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            if pad_h > 0:
                inp_pad[h:, :, :] = cmed
            if pad_w > 0:
                inp_pad[:, w:, :] = cmed
        else:
            inp_pad = np.pad(inp_safe, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
    else:
        inp_pad = inp_safe

    res = sep.separate_tiled(
        inp_pad, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=pre_lin
    )
    sl_asinh = res.starless[:h, :w, :]
    starless_lin, _ = reconstruct_linear_conservation(pre_lin, sl_asinh, dom)
    fin_pre = np.isfinite(pre_lin).all(axis=2)
    sky_rgb = np.array(
        [float(np.nanpercentile(pre_lin[::4, ::4, c], 20.0)) if fin_pre.any() else 0.0 for c in range(3)],
        dtype=np.float32,
    )
    pre_safe = np.where(fin_pre[..., None], pre_lin, sky_rgb[None, None, :]).astype(np.float32)
    pre_ghs_anchor = auto_ghs_params(pre_safe, snr_adaptive=True)
    sl_scnr = scnr_green(np.nan_to_num(starless_lin, nan=0.0), amount=0.6, mode="max")
    sl_anchor_01 = np.clip(auto_ghs_stretch(sl_scnr, params=pre_ghs_anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)
    deep_st = stretch_starless_deep(sl_scnr, pre_ghs_anchor).image
    orig_st_ref, _ = _stretch_to_01(pre_safe, anchor_params=pre_ghs_anchor)
    stars_st = np.nan_to_num(
        exact_unscreen_star_stretch(orig_st_ref, sl_anchor_01, denom_floor=0.05),
        nan=0.0,
    )
    unscreen_st = np.clip(1.0 - (1.0 - deep_st) * (1.0 - stars_st), 0.0, 1.0).astype(np.float32)
    return starless_lin, deep_st, unscreen_st


def measure_edge_metrics(
    img_hwc: np.ndarray,
    *,
    region: str = "bot",
    x_slice: slice | None = None,
    y_slice: slice | None = None,
    max_depth: int = 240,
    strip_step: int = 4,
) -> dict[str, float]:
    """Measure edge band thickness where |B-G| > 3*sig or |R-G| > 3*sig, peak chroma jump, and mirror correlation."""
    h, w, _ = img_hwc.shape
    core = img_hwc[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    cm = np.array([float(np.nanmedian(core[..., c])) for c in range(3)], dtype=np.float64)
    sig_g = 1.4826 * float(np.nanmedian(np.abs(core[..., 1] - cm[1])))
    sig_g = max(sig_g, 1e-6)
    base_rg = cm[0] - cm[1]
    base_bg = cm[2] - cm[1]

    xs = x_slice if x_slice is not None else slice(0, w)
    ys = y_slice if y_slice is not None else slice(0, h)

    # Walk inward from border in 4-px steps up to max_depth
    # Compute:
    # - contiguous depth from border exceeding 3*sig
    # - total anomalous depth (any strip within max_depth exceeding 3*sig)
    # - strip count exceeding 3*sig
    n_steps = min(max_depth, (h if region == "bot" else w) // 2) // strip_step
    drg_list, dbg_list = [], []
    for k in range(n_steps):
        d0, d1 = k * strip_step, (k + 1) * strip_step
        if region == "bot":
            patch = img_hwc[h - d1 : h - d0, xs]
        elif region == "right":
            patch = img_hwc[ys, w - d1 : w - d0]
        else:
            raise ValueError(region)
        pm = np.array([float(np.nanmedian(patch[..., c])) for c in range(3)], dtype=np.float64)
        drg_list.append((pm[0] - pm[1]) - base_rg)
        dbg_list.append((pm[2] - pm[1]) - base_bg)

    drg_arr = np.array(drg_list, dtype=np.float64)
    dbg_arr = np.array(dbg_list, dtype=np.float64)
    over_3sig = (np.abs(drg_arr) > 3.0 * sig_g) | (np.abs(dbg_arr) > 3.0 * sig_g)

    contig_k = 0
    for flag in over_3sig:
        if flag:
            contig_k += 1
        else:
            break
    furthest_k = (int(np.where(over_3sig)[0][-1]) + 1) if over_3sig.any() else 0

    # Mirror correlation on bottom / right k=16, 32, 48 px (high-passed lum so global tilt doesn't inflate corr)
    lum = (0.2126 * img_hwc[..., 0] + 0.7152 * img_hwc[..., 1] + 0.0722 * img_hwc[..., 2]).astype(np.float32)
    lum_hp = lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=12.0)
    mir_corrs = {}
    for k in (16, 32, 48):
        if region == "bot" and h > 2 * k:
            a = lum_hp[h - k : h, xs][::-1, :].ravel()
            b = lum_hp[h - 2 * k : h - k, xs].ravel()
        elif region == "right" and w > 2 * k:
            a = lum_hp[ys, w - k : w][:, ::-1].ravel()
            b = lum_hp[ys, w - 2 * k : w - k].ravel()
        else:
            mir_corrs[k] = 0.0
            continue
        ca = a - a.mean()
        cb = b - b.mean()
        mir_corrs[k] = float((ca * cb).sum() / (np.sqrt((ca * ca).sum() * (cb * cb).sum()) + 1e-12))

    # Also measure outer 64px mean delta vs core
    if region == "bot":
        outer = img_hwc[h - 64 : h, xs]
    else:
        outer = img_hwc[ys, w - 64 : w]
    om = np.array([float(np.nanmedian(outer[..., c])) for c in range(3)], dtype=np.float64)
    return {
        "sig_g": sig_g,
        "contig_px": float(contig_k * strip_step),
        "furthest_px": float(furthest_k * strip_step),
        "n_bad_strips": int(over_3sig.sum()),
        "max_abs_rg_sig": float(np.max(np.abs(drg_arr)) / sig_g) if drg_arr.size else 0.0,
        "max_abs_bg_sig": float(np.max(np.abs(dbg_arr)) / sig_g) if dbg_arr.size else 0.0,
        "outer64_drg": float((om[0] - om[1]) - base_rg),
        "outer64_dbg": float((om[2] - om[1]) - base_bg),
        "outer64_dg": float(om[1] - cm[1]),
        "mir_16": mir_corrs[16],
        "mir_32": mir_corrs[32],
        "mir_48": mir_corrs[48],
    }


def detect_clean_border_margins(img_hwc: np.ndarray, *, max_scan: int = 240, step: int = 8) -> tuple[int, int, int, int]:
    """Scan inward from all 4 borders on a cropped linear master to find where chromatic/coverage wedge ends."""
    h, w, _ = img_hwc.shape
    core = img_hwc[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    cm = np.array([float(np.nanmedian(core[..., c])) for c in range(3)], dtype=np.float64)
    sig_g = max(1.4826 * float(np.nanmedian(np.abs(core[..., 1] - cm[1]))), 1e-6)
    base_rg = cm[0] - cm[1]
    base_bg = cm[2] - cm[1]

    margins = {}
    for side in ("left", "right", "top", "bot"):
        n_st = min(max_scan, (h if side in ("top", "bot") else w) // 4) // step
        # Use 2*step..3*step inner anchor right past max_scan for smooth true sky gradient reference
        anc_d0, anc_d1 = max_scan, min(max_scan + 48, (h if side in ("top", "bot") else w) // 3)
        if side == "top":
            anc = img_hwc[anc_d0:anc_d1, :]
        elif side == "bot":
            anc = img_hwc[h - anc_d1 : h - anc_d0, :]
        elif side == "left":
            anc = img_hwc[:, anc_d0:anc_d1]
        else:
            anc = img_hwc[:, w - anc_d1 : w - anc_d0]
        am = np.array([float(np.nanmedian(anc[..., c])) for c in range(3)], dtype=np.float64)
        a_rg = am[0] - am[1]
        a_bg = am[2] - am[1]

        bad_idx = -1
        for k in range(n_st):
            d0, d1 = k * step, (k + 1) * step
            if side == "top":
                st = img_hwc[d0:d1, :]
            elif side == "bot":
                st = img_hwc[h - d1 : h - d0, :]
            elif side == "left":
                st = img_hwc[:, d0:d1]
            else:
                st = img_hwc[:, w - d1 : w - d0]
            sm = np.array([float(np.nanmedian(st[..., c])) for c in range(3)], dtype=np.float64)
            s_sig = 1.4826 * float(np.nanmedian(np.abs(st[..., 1] - sm[1])))
            # Flag strip if chromatic shift vs inner anchor > 0.35*sig_g OR high noise jump > 1.15*sig_g
            c_jump = max(abs((sm[0] - sm[1]) - a_rg), abs((sm[2] - sm[1]) - a_bg))
            # Note: on M45, reflection nebula changes G too, so check against BOTH core and inner anchor
            c_jump_core = max(abs((sm[0] - sm[1]) - base_rg), abs((sm[2] - sm[1]) - base_bg))
            if (c_jump > 0.35 * sig_g and c_jump_core > 0.45 * sig_g) or (s_sig > 1.12 * sig_g):
                bad_idx = k
        margins[side] = (bad_idx + 1) * step if bad_idx >= 0 else 0
    return margins["left"], margins["right"], margins["top"], margins["bot"]


def strong_uniform_stretch(patch_hwc: np.ndarray, ref_sigma: float, *, subtract_med: bool = True) -> np.ndarray:
    """Identical strong asinh+MTF display stretch anchored cleanly to ref_sigma so blotches across stages match amplitude."""
    arr = np.asarray(patch_hwc, dtype=np.float32)
    if subtract_med:
        med = np.nanmedian(arr, axis=(0, 1), keepdims=True)
        rel = arr - med
    else:
        rel = arr
    # Map [-2*ref_sigma, +14*ref_sigma] into [0, 1] then apply gentle gamma/asinh
    lo = -2.0 * float(ref_sigma)
    hi = 14.0 * float(ref_sigma)
    x = np.clip((rel - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Asinh boost matching astrophotography background inspection (pivoting around ~0.125 sky)
    k = 4.0
    out = np.arcsinh(k * x) / np.arcsinh(k)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def measure_mottling_metrics(patch_hwc: np.ndarray) -> dict[str, float]:
    """Measure pixel std, MAD sigma, 30-120 px DoG RMS, and 2D FFT spectral power in lambda=[30, 120] px."""
    arr = np.asarray(patch_hwc, dtype=np.float32)
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
    med = float(np.median(lum))
    sig_mad = 1.4826 * float(np.median(np.abs(lum - med)))
    std_all = float(np.std(lum))

    # DoG bandpass for 30..120 px structures: sigma = lambda / (2*pi) -> 4.77 .. 19.10 px
    g_lo = cv2.GaussianBlur(lum, (0, 0), sigmaX=4.77, borderType=cv2.BORDER_REFLECT101)
    g_hi = cv2.GaussianBlur(lum, (0, 0), sigmaX=19.10, borderType=cv2.BORDER_REFLECT101)
    dog = g_lo - g_hi
    dog_rms = float(np.sqrt(np.mean(dog ** 2)))

    # Color mottling in 30-120 px: chroma R-G and B-G DoG RMS
    rg = (arr[..., 0] - arr[..., 1]).astype(np.float32)
    bg = (arr[..., 2] - arr[..., 1]).astype(np.float32)
    rg_dog = cv2.GaussianBlur(rg, (0, 0), sigmaX=4.77) - cv2.GaussianBlur(rg, (0, 0), sigmaX=19.10)
    bg_dog = cv2.GaussianBlur(bg, (0, 0), sigmaX=4.77) - cv2.GaussianBlur(bg, (0, 0), sigmaX=19.10)
    chroma_dog_rms = float(np.sqrt(0.5 * (np.mean(rg_dog ** 2) + np.mean(bg_dog ** 2))))

    # 2D FFT band RMS (exact Parseval in Spatial Frequency [1/120, 1/30] cyc/px)
    h, w = lum.shape
    zc = lum - float(np.mean(lum))
    F = np.fft.rfft2(zc)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    fr = np.sqrt(fy * fy + fx * fx)
    band = (fr >= (1.0 / 120.0)) & (fr <= (1.0 / 30.0))
    # Full Hermitian energy via rfft2 doubling for 0 < kx < w/2
    pwr = np.abs(F) ** 2
    mult = np.full_like(pwr, 2.0)
    mult[:, 0] = 1.0
    if w % 2 == 0:
        mult[:, -1] = 1.0
    tot_var = float(np.sum(pwr * mult) / ((h * w) ** 2))
    band_var = float(np.sum(pwr[band] * mult[band]) / ((h * w) ** 2))
    band_rms = float(np.sqrt(band_var))
    band_frac_pct = float(100.0 * band_var / max(tot_var, 1e-12))

    # Also measure spatial >20 px large-scale wave RMS (sigma >= 4.77 px)
    low_rms = float(np.std(g_lo - float(np.mean(g_lo))))

    return {
        "std": std_all,
        "sig_mad": sig_mad,
        "dog_30_120": dog_rms,
        "chroma_dog_30_120": chroma_dog_rms,
        "fft_30_120_rms": band_rms,
        "fft_30_120_pct": band_frac_pct,
        "low20_rms": low_rms,
    }


def draw_panel(img01: np.ndarray, title: str, target_h: int, target_w: int, border_bgr=(70, 70, 70)) -> np.ndarray:
    """Convert float RGB [0,1] to uint8 BGR panel resized cleanly (preserving aspect + letterbox) with header label."""
    u8 = np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    ih, iw = bgr.shape[:2]
    scale = min(target_w / max(iw, 1), target_h / max(ih, 1))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    res = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.full((target_h, target_w, 3), 24, dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = res
    # Title bar
    cv2.rectangle(canvas, (0, 0), (target_w, 26), (18, 22, 26), -1)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 240, 170), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (target_w - 1, target_h - 1), border_bgr, 1)
    return canvas


def main() -> None:
    t0 = time.perf_counter()
    sep = DualRangeONNXSeparator(ONNX_PATH, use_gpu=True, use_tf32=0)

    cases = {
        "NGC7293": Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key.fits"),
        "M45": Path(r"D:\tmp\e2e_smoke\M45_master_v3.fits"),
        "C34_LP": Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"),
    }

    stage_data = {}
    for name, raw_path in cases.items():
        print(f"\n==================== {name} ====================", flush=True)
        raw_hwc, raw_hdr = load_fits_hwc(raw_path)
        H, W, _ = raw_hwc.shape
        l, r, t, b = compute_services_crop_margins(raw_hwc, raw_hdr)
        crop_hwc = np.ascontiguousarray(raw_hwc[t : H - b, l : W - r])
        hc, wc, _ = crop_hwc.shape
        print(f"Raw shape={(H,W)} -> crop_edges margins L={l},R={r},T={t},B={b} -> cropped={(hc,wc)}")

        # Stage (c): BE standalone vs Flat2D + BE(tiled=256)
        be_only_chw, _ = apply_tiled_background_in_memory(np.moveaxis(crop_hwc, -1, 0), background_tile=256)
        be_only_hwc = np.moveaxis(be_only_chw, 0, -1)

        flat_hwc, flat_info = flatten_chromatic_sky(crop_hwc)
        flat_be_chw, _ = apply_tiled_background_in_memory(np.moveaxis(flat_hwc, -1, 0), background_tile=256)
        flat_be_hwc = np.moveaxis(flat_be_chw, 0, -1)
        print(f"Flat2D status: {flat_info.get('status', 'ok')}")

        # Stage (d): Exact run_auto_finish output (no SCNR, alcyone) AND isolated Alcyone(reflect vs edge)
        alc_dir = TMP_DIR / name
        alc_dir.mkdir(parents=True, exist_ok=True)
        tmp_raw = alc_dir / f"{name}_raw.fits"
        if not tmp_raw.exists():
            write_fits_chw(tmp_raw, raw_hwc, raw_hdr)
        fin_path = svc.run_auto_finish(
            tmp_raw,
            raw_hwc.shape[:2],
            finish_scnr=0.0,
            finish_denoiser="alcyone",
        )
        fin_hwc, fin_hdr = load_fits_hwc(fin_path)
        print(f"run_auto_finish output={fin_hwc.shape}, FINCHAIN={fin_hdr.get('FINCHAIN')}")

        # Also isolate Alcyone directly on flat_be_hwc (both reflect & edge) so we see pure Alcyone effect without SPCC scaling!
        alc_pure_refl, _ = run_alcyone_local(flat_be_hwc, pad_mode="reflect")
        alc_pure_edge, _ = run_alcyone_local(flat_be_hwc, pad_mode="edge")

        # Stage (e): NAFNet v3 on actual run_auto_finish output (reflect pad - baseline)
        sl_lin_b, deep_b, uns_b = run_nafnet_v3_on_hwc(sep, fin_hwc, pad_mode="reflect")

        stage_data[name] = {
            "raw": raw_hwc,
            "hdr": raw_hdr,
            "margins": (l, r, t, b),
            "crop": crop_hwc,
            "be_only": be_only_hwc,
            "flat_be": flat_be_hwc,
            "fin_alc": fin_hwc,
            "alc_pure_refl": alc_pure_refl,
            "alc_pure_edge": alc_pure_edge,
            "sl_lin_b": sl_lin_b,
            "deep_b": deep_b,
            "uns_b": uns_b,
        }

    # --- PART 1: 5-STAGE EDGE AUDIT + LOCAL COPY A/B FOR NGC7293 & M45 ---
    print("\n\n=== PART 1: 5-STAGE EDGE AUDIT (NGC 7293 BR & M 45 BOT 200px) ===")
    ab_visuals = {}
    for name, region in [("NGC7293", "br"), ("M45", "bot")]:
        d = stage_data[name]
        crop_hwc = d["crop"]
        fin_hwc = d["fin_alc"]
        hc, wc, _ = fin_hwc.shape
        # Check region slice in cropped coordinates
        x_sl = slice(max(0, wc - 320), wc) if name == "NGC7293" else slice(0, wc)
        y_sl = slice(max(0, hc - 320), hc) if name == "NGC7293" else slice(0, hc)

        print(f"\n--- {name} ({region}) 5-stage measurements ---")
        # Stage (a) Raw: measure on full raw outer edge too AND on matching cropped bounds
        raw_full_m = measure_edge_metrics(
            d["raw"], region="bot" if name == "M45" else "bot",
            x_slice=slice(d["raw"].shape[1] - 400, d["raw"].shape[1]) if name == "NGC7293" else None,
        )
        print(f"  (a) Raw(full-rim)  : contig={raw_full_m['contig_px']:.0f}px furthest={raw_full_m['furthest_px']:.0f}px max|B-G|/sig={raw_full_m['max_abs_bg_sig']:.2f} max|R-G|/sig={raw_full_m['max_abs_rg_sig']:.2f} mir16={raw_full_m['mir_16']:+.3f} mir48={raw_full_m['mir_48']:+.3f}")

        stages_to_check = [
            ("(b) crop_edges", crop_hwc),
            ("(c0) BE_only(256)", d["be_only"]),
            ("(c) Flat2D+BE(256)", d["flat_be"]),
            ("(d0) PureAlc(refl)", d["alc_pure_refl"]),
            ("(d) Finish+Alc(refl)", fin_hwc),
            ("(e1) NAFNet_v3_SL_lin", d["sl_lin_b"]),
            ("(e2) NAFNet_v3_Deep", d["deep_b"]),
            ("(e3) NAFNet_v3_Final", d["uns_b"]),
        ]
        for sname, arr in stages_to_check:
            mb = measure_edge_metrics(arr, region="bot", x_slice=x_sl)
            msg = f"  {sname:22s} [BOT]: sig={mb['sig_g']:.4f} contig={mb['contig_px']:3.0f}px furth={mb['furthest_px']:3.0f}px nBad={mb['n_bad_strips']:2d} maxR-G={mb['max_abs_rg_sig']:.2f}s maxB-G={mb['max_abs_bg_sig']:.2f}s out64(R-G={mb['outer64_drg']:+.2f},B-G={mb['outer64_dbg']:+.2f}) mir(16={mb['mir_16']:+.3f},32={mb['mir_32']:+.3f},48={mb['mir_48']:+.3f})"
            print(msg)
            if name == "NGC7293":
                mr = measure_edge_metrics(arr, region="right", y_slice=y_sl)
                print(f"  {'':22s} [RGT]: sig={mr['sig_g']:.4f} contig={mr['contig_px']:3.0f}px furth={mr['furthest_px']:3.0f}px nBad={mr['n_bad_strips']:2d} maxR-G={mr['max_abs_rg_sig']:.2f}s maxB-G={mr['max_abs_bg_sig']:.2f}s mir(16={mr['mir_16']:+.3f},32={mr['mir_32']:+.3f},48={mr['mir_48']:+.3f})")

        # A/B test: Detect clean trim on crop_hwc + run clean Flat2D+BE + Alcyone(edge & constant_sky) + NAFNet v3(edge & constant_sky)
        cl_l, cl_r, cl_t, cl_b = detect_clean_border_margins(crop_hwc, max_scan=256, step=8)
        # Ensure we trim at least what edge diagnostic detected plus safety (for NGC7293 check bottom+right, M45 bottom)
        if name == "NGC7293":
            # Keep clean trim at least the detected bad band, clamp sensible
            cl_b = max(cl_b, 80)
            cl_r = max(cl_r, 64)
        else:
            cl_b = max(cl_b, 176)
        print(f"\n  [A/B Clean Trim on {name}]: extra_trim(L={cl_l}, R={cl_r}, T={cl_t}, B={cl_b}) on top of crop_edges={d['margins']}")

        l0, r0, t0_m, b0 = d["margins"]
        raw_clean_hdr = d["hdr"].copy()
        raw_clean_hdr["CROPLEFT"] = l0 + cl_l
        raw_clean_hdr["CROPRIGHT"] = r0 + cl_r
        raw_clean_hdr["CROPTOP"] = t0_m + cl_t
        raw_clean_hdr["CROPBOT"] = b0 + cl_b

        clean_in_path = TMP_DIR / name / f"{name}_cleancrop_in.fits"
        write_fits_chw(clean_in_path, d["raw"], raw_clean_hdr)
        # Run services up to RGBALN (finish_denoiser='none' or wait - let's run Flat2D+BE+RGBALN+SPCC+WB+Alcyone then compare!)
        # Actually we can test BOTH:
        #   (A) After CleanCrop -> run_auto_finish(finish_scnr=0, finish_denoiser='alcyone') -> Alcyone still uses reflect internally,
        #   (B) CleanCrop -> Flat2D+BE -> Pure Alcyone(edge) -> NAFNet(edge), AND CleanCrop -> run_auto_finish(finish_denoiser='nlmeans' / skip) -> Alcyone_local(edge) -> NAFNet(edge/constant_sky)
        # Even cleaner: run run_auto_finish with finish_denoiser='none' (no denoiser!), then run our run_alcyone_local with pad_mode='edge' AND 'constant_sky' so we keep exact Flat2D+BE+RGBALN+SPCC+WB chain intact!
        fin_clean_noalc_p = svc.run_auto_finish(
            clean_in_path,
            d["raw"].shape[:2],
            finish_scnr=0.0,
            finish_denoiser="none",
        )
        fin_clean_noalc, hdr_cn = load_fits_hwc(fin_clean_noalc_p)
        print(f"  [A/B] CleanCrop no-denoise shape={fin_clean_noalc.shape}, FINCHAIN={hdr_cn.get('FINCHAIN')}")

        for pad_variant in ("edge", "constant_sky"):
            alc_clean, _ = run_alcyone_local(fin_clean_noalc, pad_mode=pad_variant)
            sl_c, deep_c, uns_c = run_nafnet_v3_on_hwc(sep, alc_clean, pad_mode=pad_variant)
            hc2, wc2, _ = alc_clean.shape
            x_sl2 = slice(max(0, wc2 - 320), wc2) if name == "NGC7293" else slice(0, wc2)
            for tag, im in [(f"After_{pad_variant}_Alc", alc_clean), (f"After_{pad_variant}_Deep", deep_c), (f"After_{pad_variant}_Fin", uns_c)]:
                mb2 = measure_edge_metrics(im, region="bot", x_slice=x_sl2)
                print(f"  {tag:24s} [BOT]: sig={mb2['sig_g']:.4f} contig={mb2['contig_px']:3.0f}px furth={mb2['furthest_px']:3.0f}px nBad={mb2['n_bad_strips']:2d} maxR-G={mb2['max_abs_rg_sig']:.2f}s maxB-G={mb2['max_abs_bg_sig']:.2f}s mir(16={mb2['mir_16']:+.3f},32={mb2['mir_32']:+.3f},48={mb2['mir_48']:+.3f})")
            if pad_variant == "edge":
                ab_visuals[name] = {
                    "before_deep": d["deep_b"],
                    "before_fin": d["uns_b"],
                    "after_deep": deep_c,
                    "after_fin": uns_c,
                    "cl_margins": (cl_l, cl_r, cl_t, cl_b),
                }

    # --- PART 2: 30-120 px FAKE BACKGROUND MOTTLING ON NGC 7293 & C34_LP ---
    print("\n\n=== PART 2: 30-120 px FAKE BACKGROUND MOTTLING AUDIT (NGC 7293 & C34_LP) ===")
    # Select 384x384 dark sky ROI automatically on fin_alc away from main nebula and away from 250px edges!
    mottling_panels = {}
    for name in ("NGC7293", "C34_LP"):
        d = stage_data[name]
        crop_hwc = d["crop"]
        be_hwc = d["flat_be"]
        alc_hwc = d["fin_alc"]
        sl_hwc = d["sl_lin_b"]
        deep_st = d["deep_b"]
        h, w, _ = alc_hwc.shape

        # Slide 384x384 window at stride 64 excluding outer 256px rim, pick lowest (max-smoothed-lum + nebula excess)
        win_sz = 384
        lum_alc = 0.2126 * alc_hwc[..., 0] + 0.7152 * alc_hwc[..., 1] + 0.0722 * alc_hwc[..., 2]
        lum_sl = 0.2126 * sl_hwc[..., 0] + 0.7152 * sl_hwc[..., 1] + 0.0722 * sl_hwc[..., 2]
        best_score = 1e30
        best_box = (256, 256 + win_sz, 256, 256 + win_sz)
        sky_g_sl = float(np.median(lum_sl))
        for yy in range(256, max(257, h - win_sz - 256), 64):
            for xx in range(256, max(257, w - win_sz - 256), 64):
                patch_sl = lum_sl[yy : yy + win_sz, xx : xx + win_sz]
                # Penalize bright nebula regions above median
                p90 = float(np.percentile(patch_sl, 90))
                p50 = float(np.percentile(patch_sl, 50))
                score = abs(p50 - sky_g_sl) + 2.0 * (p90 - p50)
                if score < best_score:
                    best_score = score
                    best_box = (yy, yy + win_sz, xx, xx + win_sz)

        y0, y1, x0, x1 = best_box
        print(f"\n--- {name} Dark Sky ROI (y={y0}:{y1}, x={x0}:{x1}) inside cropped shape={(h, w)} ---")

        # Verify scalar ADU gain between Raw/BE and Alcyone (SPCC/WB may apply a small channel gain)
        # Measure ratio on bright finite nebula/star range (p99 - p50) across the common frame
        p_raw = crop_hwc[y0:y1, x0:x1]
        p_be = be_hwc[y0:y1, x0:x1]
        p_alc = alc_hwc[y0:y1, x0:x1]
        p_sl = sl_hwc[y0:y1, x0:x1]
        p_deep = deep_st[y0:y1, x0:x1]

        # Estimate global linear gain scale factor from BE -> Alc via (p99.5 - p50) of G so ADU units are honest
        g_be = float(np.percentile(be_hwc[..., 1], 99.5) - np.median(be_hwc[..., 1]))
        g_alc = float(np.percentile(alc_hwc[..., 1], 99.5) - np.median(alc_hwc[..., 1]))
        scale_alc_to_be = g_be / max(g_alc, 1e-6)
        print(f"  Global signal dynamic gain check: (P99.5-P50)_BE={g_be:.2f} vs _Alc={g_alc:.2f} (ratio BE/Alc={scale_alc_to_be:.4f})")

        # Reference noise sigma for EXACT identical strong stretch across Raw, BE, Alcyone, NAFNet Starless
        # Use BE's sky MAD sigma in ROI scaled to Alcyone space (or Raw/BE space cleanly)
        be_roi_g = p_be[..., 1]
        sig_be = 1.4826 * float(np.median(np.abs(be_roi_g - np.median(be_roi_g))))
        # Note: if scale_alc_to_be ~ 1.0, use sig_be directly; normalize Alc/SL by scale_alc_to_be ONLY if != 1.0 so ADU & stretch scale stay 100% matched!
        p_alc_norm = (p_alc - np.median(p_alc, axis=(0, 1), keepdims=True)) * scale_alc_to_be
        p_sl_norm = (p_sl - np.median(p_sl, axis=(0, 1), keepdims=True)) * scale_alc_to_be

        stages_roi = [
            ("Raw Master", p_raw, True),
            ("BE (Flat2D+Tiled)", p_be, True),
            ("Alcyone (gain-matched)", p_alc_norm, False),
            ("NAFNet v3 Starless (lin)", p_sl_norm, False),
        ]
        # Also evaluate un-scaled raw Alcyone and stretched Deep
        stretched_imgs = {}
        for sname, patch, sub_m in stages_roi:
            m_lin = measure_mottling_metrics(patch)
            st_img = strong_uniform_stretch(patch, ref_sigma=sig_be, subtract_med=sub_m)
            m_st = measure_mottling_metrics(st_img)
            stretched_imgs[sname] = st_img
            print(
                f"  {sname:25s}: "
                f"LIN[std={m_lin['std']:6.3f}, mad={m_lin['sig_mad']:6.3f}, DoG30-120={m_lin['dog_30_120']:6.4f}, FFT30-120={m_lin['fft_30_120_rms']:6.4f} ({m_lin['fft_30_120_pct']:5.2f}%), ChromaDoG={m_lin['chroma_dog_30_120']:6.4f}] | "
                f"STRETCH[std={m_st['std']:.4f}, DoG30-120={m_st['dog_30_120']:.4f}, FFT30-120={m_st['fft_30_120_rms']:.4f} ({m_st['fft_30_120_pct']:5.2f}%)]"
            )

        # Also check BE_only (no Flat2D) and Pure Alcyone (right after BE, NO SPCC/WB!) to isolate Flat2D vs BE vs Alcyone!
        m_be_only = measure_mottling_metrics(d["be_only"][y0:y1, x0:x1])
        m_alc_pure = measure_mottling_metrics(d["alc_pure_refl"][y0:y1, x0:x1])
        print(f"  [Isolation] BE_only(no Flat2D)  : std={m_be_only['std']:6.3f}, mad={m_be_only['sig_mad']:6.3f}, DoG30-120={m_be_only['dog_30_120']:6.4f}, FFT30-120={m_be_only['fft_30_120_rms']:6.4f} ({m_be_only['fft_30_120_pct']:5.2f}%)")
        print(f"  [Isolation] PureAlcyone(postBE) : std={m_alc_pure['std']:6.3f}, mad={m_alc_pure['sig_mad']:6.3f}, DoG30-120={m_alc_pure['dog_30_120']:6.4f}, FFT30-120={m_alc_pure['fft_30_120_rms']:6.4f} ({m_alc_pure['fft_30_120_pct']:5.2f}%)")

        # Measure v3 Starless-Deep directly (already [0,1] stretched)
        m_deep = measure_mottling_metrics(p_deep)
        print(
            f"  {'v3 Starless-Deep [0,1]':25s}: "
            f"std={m_deep['std']:.4f}, mad={m_deep['sig_mad']:.4f}, DoG30-120={m_deep['dog_30_120']:.4f}, FFT30-120={m_deep['fft_30_120_rms']:.4f} ({m_deep['fft_30_120_pct']:5.2f}%), ChromaDoG={m_deep['chroma_dog_30_120']:.4f}"
        )

        # Build extra contrast-amplified view of Starless-Deep relative to its sky median too so Row 2/3 match visual exposure
        # Wait: keep raw v3 Starless-Deep as Col 5 AND Starless (exact same stretch) as Col 4!
        # Let's normalize p_deep contrast slightly? NO — keep exact p_deep [0, 1] output so user sees actual Starless-Deep, or boost around its median if too dark? Let's check p_deep min/med/p99!
        print(f"  v3 Starless-Deep ROI [0,1] stats: p05={np.percentile(p_deep,5):.4f} med={np.median(p_deep):.4f} p95={np.percentile(p_deep,95):.4f}")
        mottling_panels[name] = {
            "Raw": stretched_imgs["Raw Master"],
            "BE": stretched_imgs["BE (Flat2D+Tiled)"],
            "Alcyone": stretched_imgs["Alcyone (gain-matched)"],
            "Starless_same": stretched_imgs["NAFNet v3 Starless (lin)"],
            "Starless_deep": p_deep,
        }

    # --- PART 3: EXPORT COMPOSITE PNG (3 rows x 5 cols) ---
    # Row 1: Edge Before / After (NGC 7293 BR Before | NGC 7293 BR After | M 45 Bot 200px Before | M 45 Bot 200px After | Diff / Annotated)
    # Use strong boost (same LUT) on NGC7293 BR and M45 Bot on v3 Starless-Deep so purple/mirror defects are unmistakably clear!
    pw, ph = 384, 384

    def _boost_deep_edge(crop_deep: np.ndarray) -> np.ndarray:
        # Boost dark sky [0.0, 0.35] -> [0, 1] identically across Before & After so any faint purple/mirror pops out clearly!
        return np.clip((crop_deep - 0.02) / 0.32, 0.0, 1.0).astype(np.float32)

    n_bef = ab_visuals["NGC7293"]["before_deep"]
    n_aft = ab_visuals["NGC7293"]["after_deep"]
    n_bef_br = _boost_deep_edge(n_bef[-420:, -420:])
    n_aft_br = _boost_deep_edge(n_aft[-420:, -420:])

    m_bef = ab_visuals["M45"]["before_deep"]
    m_aft = ab_visuals["M45"]["after_deep"]
    # M45 bottom 240 px (full width or centered 1200 px? Full width 1921x240 is crisp at ~1:5 aspect, or bottom 240 x center 960? Wait user said "dải đáy 200 px" -> full width bottom 240 px!).
    m_bef_bot = _boost_deep_edge(m_bef[-240:, :])
    m_aft_bot = _boost_deep_edge(m_aft[-240:, :])

    # 5th panel in Row 1: M45 bottom-center zoomed 300x300 (before top / after bottom) to inspect pixel mirror at y=H-1!
    mh_b, mw_b, _ = m_bef.shape
    mh_a, mw_a, _ = m_aft.shape
    cx_b, cx_a = mw_b // 2, mw_a // 2
    z_top = cv2.resize(
        _boost_deep_edge(m_bef[mh_b - 180 : mh_b, cx_b - 240 : cx_b + 240]),
        (384, 192), interpolation=cv2.INTER_NEAREST,
    )
    z_bot = cv2.resize(
        _boost_deep_edge(m_aft[mh_a - 180 : mh_a, cx_a - 240 : cx_a + 240]),
        (384, 192), interpolation=cv2.INTER_NEAREST,
    )
    m45_zoom_cmp = np.vstack([z_top, z_bot])

    row1 = np.hstack([
        draw_panel(n_bef_br, "NGC7293 BR Before (Deep boost)", ph, pw),
        draw_panel(n_aft_br, "NGC7293 BR After (CleanCrop+Edge)", ph, pw),
        draw_panel(m_bef_bot, "M45 Bot 240px Before (Deep boost)", ph, pw),
        draw_panel(m_aft_bot, "M45 Bot 240px After (CleanCrop+Edge)", ph, pw),
        draw_panel(m45_zoom_cmp, "M45 Zoom Bot180: Top=Bef | Bot=Aft", ph, pw),
    ])

    row2 = np.hstack([
        draw_panel(mottling_panels["NGC7293"]["Raw"], "NGC7293 Sky: Raw (same LUT)", ph, pw),
        draw_panel(mottling_panels["NGC7293"]["BE"], "NGC7293 Sky: BE (Flat2D+Tiled)", ph, pw),
        draw_panel(mottling_panels["NGC7293"]["Alcyone"], "NGC7293 Sky: Alcyone (same LUT)", ph, pw),
        draw_panel(mottling_panels["NGC7293"]["Starless_same"], "NGC7293: v3 Starless (same LUT)", ph, pw),
        draw_panel(_boost_deep_edge(mottling_panels["NGC7293"]["Starless_deep"]), "NGC7293: v3 Starless-Deep (boost)", ph, pw),
    ])

    row3 = np.hstack([
        draw_panel(mottling_panels["C34_LP"]["Raw"], "C34_LP Sky: Raw (same LUT)", ph, pw),
        draw_panel(mottling_panels["C34_LP"]["BE"], "C34_LP Sky: BE (Flat2D+Tiled)", ph, pw),
        draw_panel(mottling_panels["C34_LP"]["Alcyone"], "C34_LP Sky: Alcyone (same LUT)", ph, pw),
        draw_panel(mottling_panels["C34_LP"]["Starless_same"], "C34_LP: v3 Starless (same LUT)", ph, pw),
        draw_panel(_boost_deep_edge(mottling_panels["C34_LP"]["Starless_deep"]), "C34_LP: v3 Starless-Deep (boost)", ph, pw),
    ])

    grid = np.vstack([row1, row2, row3])
    tmp_png = OUT_PNG.with_suffix(".tmp.png")
    cv2.imwrite(str(tmp_png), grid)
    os.replace(tmp_png, OUT_PNG)
    print(f"\nSaved {OUT_PNG} ({grid.shape[1]}x{grid.shape[0]}) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
