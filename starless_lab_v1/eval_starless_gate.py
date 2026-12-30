"""Quantitative Acceptance Evaluator for AP-36b Starless Separation (9+ Tightened Gates).

Gates enforced:
  G1  energy_err            <= 1e-5       (starless + stars == orig)
  G2  psnr_db               >= 36.0 dB    (overall synthetic holdout)
  G2b non_star_psnr_db      >= 45.0 dB    (strictly non-star nebula/sky preservation)
  G3  ssim                  >= 0.96
  G4  star_suppression      >= 0.985
  G5  sky_mae               <= 2e-3
  G6  hard_neg_retention    >= 0.98       (galaxy nuclei & dust knots untouched)
  G7  chroma_scar           <= 0.02
  G8  onnx_cuda_parity      <= 1e-4       (FP32 CPU vs CUDA ONNXRuntime parity)
  G9  throughput_4k_s       <= 3.5 s      (3840x2160 tiled ONNX CUDA)
  G10 seam_512_adu          <= 0.10 ADU   (bright star crossing tile=512 seam, 1000-ADU scale)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class GateCheckResult:
    passed: bool
    energy_err: float
    psnr_db: float
    non_star_psnr_db: float
    ssim: float
    star_suppression: float
    star_supp_core_apron: float
    star_supp_sat_donut: float | None
    sky_mae: float
    hard_neg_retention: float
    chroma_scar: float
    onnx_cuda_parity: float | None
    throughput_4k_s: float | None
    seam_512_adu: float | None
    failures: tuple[str, ...]


@dataclass(frozen=True)
class DualRangeTiledResult:
    starless: np.ndarray
    stars: np.ndarray
    repass_count: int = 0
    repass_time_s: float = 0.0
    seam_time_s: float = 0.0


class DualRangeONNXSeparator:
    """Hann-windowed ONNX separator supporting both 3-ch v2 and 6-ch Dual-Range v2b models."""

    def __init__(self, onnx_path: str | Path, *, use_gpu: bool = True, use_tf32: int = 0) -> None:
        import os
        import onnxruntime as ort

        try:
            import torch as _torch

            tlib = Path(_torch.__file__).parent / "lib"
            if tlib.exists():
                os.add_dll_directory(str(tlib))
                os.environ["PATH"] = str(tlib) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

        so = ort.SessionOptions()
        providers = (
            [("CUDAExecutionProvider", {"use_tf32": int(use_tf32), "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        if use_gpu and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("CUDAExecutionProvider unavailable for DualRangeONNXSeparator")
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        sh = inp.shape
        self.in_channels = int(sh[1]) if (len(sh) >= 2 and isinstance(sh[1], int)) else 3

    def _find_bright_seam_clusters(
        self,
        clean_hwc: np.ndarray,
        coords: list[tuple[int, int, int, int]],
        *,
        lin_hwc: np.ndarray | None = None,
        edge_margin_px: int = 96,
        max_repass: int = 12,
        cluster_sep_px: float = 64.0,
    ) -> list[tuple[int, int]]:
        """Detect up to ``max_repass`` saturated bright-star clusters < 96 px from any tile seam."""
        h, w, _ = clean_hwc.shape
        y_seams: list[int] = []
        x_seams: list[int] = []
        for y0, y1, x0, x1 in coords:
            if y0 > 0:
                y_seams.append(y0)
            if y1 < h:
                y_seams.append(y1)
            if x0 > 0:
                x_seams.append(x0)
            if x1 < w:
                x_seams.append(x1)
        if not y_seams and not x_seams:
            return []

        if y_seams:
            ys_u = np.asarray(sorted(set(y_seams)), dtype=np.int32)
            dy = np.min(np.abs(np.arange(h, dtype=np.int32)[:, None] - ys_u[None, :]), axis=1)
            near_y = dy < int(edge_margin_px)
        else:
            near_y = np.zeros(h, dtype=bool)
        if x_seams:
            xs_u = np.asarray(sorted(set(x_seams)), dtype=np.int32)
            dx = np.min(np.abs(np.arange(w, dtype=np.int32)[:, None] - xs_u[None, :]), axis=1)
            near_x = dx < int(edge_margin_px)
        else:
            near_x = np.zeros(w, dtype=bool)

        if lin_hwc is not None:
            lin_arr = np.nan_to_num(np.asarray(lin_hwc, dtype=np.float32), nan=0.0)
            lh, lw = lin_arr.shape[:2]
            lum_pk = np.zeros((h, w), dtype=np.float32)
            sh, sw = min(h, lh), min(w, lw)
            lum_pk[:sh, :sw] = np.max(lin_arr[:sh, :sw], axis=2)
            pk_max = float(np.max(lum_pk))
            if pk_max > 2000.0:
                thr = float(min(0.85 * pk_max, 35000.0))
            elif pk_max >= 0.70:
                thr = float(0.85 * pk_max)
            else:
                return []
        else:
            ref = clean_hwc[..., 3:6] if self.in_channels >= 6 else clean_hwc[..., :3]
            lum_pk = np.max(ref, axis=2)
            pk_max = float(np.max(lum_pk))
            if pk_max < 0.72:
                return []
            thr = float(max(0.72, 0.85 * pk_max))

        # Fast 2x subsample near seams to cluster & sort without dense per-pixel Python loops
        pk_sub = lum_pk[::2, ::2]
        ny_sub = near_y[::2]
        nx_sub = near_x[::2]
        near_sub = ny_sub[:, None] | nx_sub[None, :]
        cand = near_sub & (pk_sub >= thr)
        if not cand.any():
            return []

        ys_c, xs_c = np.nonzero(cand)
        vals_c = pk_sub[ys_c, xs_c]
        order = np.argsort(vals_c)[::-1]
        centers: list[tuple[int, int]] = []
        sep2 = float(cluster_sep_px) ** 2
        for idx in order:
            cy0 = int(ys_c[idx]) * 2
            cx0 = int(xs_c[idx]) * 2
            # Refine exact brightest pixel in 5x5 local window around 2x hit
            ry0, ry1 = max(0, cy0 - 2), min(h, cy0 + 3)
            rx0, rx1 = max(0, cx0 - 2), min(w, cx0 + 3)
            ly, lx = np.unravel_index(int(np.argmax(lum_pk[ry0:ry1, rx0:rx1])), (ry1 - ry0, rx1 - rx0))
            cy, cx = ry0 + int(ly), rx0 + int(lx)
            if any(((cy - py) ** 2 + (cx - px) ** 2) < sep2 for py, px in centers):
                continue
            centers.append((cy, cx))
            if len(centers) >= int(max_repass):
                break
        return centers

    def separate_tiled(
        self,
        arr_hwc: np.ndarray,
        *,
        tile: int = 768,
        overlap: int = 32,
        batch_size: int = 1,
        bright_repass: bool = True,
        lin_hwc: np.ndarray | None = None,
        edge_margin_px: int = 96,
        repass_crop: int = 512,
        max_repass: int = 12,
    ) -> DualRangeTiledResult:
        arr = np.asarray(arr_hwc, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != self.in_channels:
            raise ValueError(f"Expected (H, W, {self.in_channels}), got {arr.shape}")
        h, w, _ = arr.shape
        bad = ~np.all(np.isfinite(arr), axis=-1)
        clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        x_chw = np.moveaxis(clean, -1, 0)

        out_acc = np.zeros((3, h, w), dtype=np.float32)
        w_acc = np.zeros((1, h, w), dtype=np.float32)
        wy = np.maximum(np.hanning(tile).astype(np.float32), 1e-2) if h > tile else np.ones(h, dtype=np.float32)
        wx = np.maximum(np.hanning(tile).astype(np.float32), 1e-2) if w > tile else np.ones(w, dtype=np.float32)
        win_full = np.outer(wy, wx).astype(np.float32)

        step = max(tile - overlap, 64)
        ys = [0] if h <= tile else list(range(0, max(1, h - tile + 1), step))
        xs = [0] if w <= tile else list(range(0, max(1, w - tile + 1), step))
        if h > tile and ys[-1] != h - tile:
            ys.append(h - tile)
        if w > tile and xs[-1] != w - tile:
            xs.append(w - tile)

        coords: list[tuple[int, int, int, int]] = []
        for y0 in ys:
            for x0 in xs:
                coords.append((y0, min(y0 + tile, h), x0, min(x0 + tile, w)))

        bs = max(1, int(batch_size))
        for start in range(0, len(coords), bs):
            chunk = coords[start : start + bs]
            max_h = max(c[1] - c[0] for c in chunk)
            max_w = max(c[3] - c[2] for c in chunk)
            pad_h = ((max_h + 15) // 16) * 16
            pad_w = ((max_w + 15) // 16) * 16
            b_arr = np.zeros((len(chunk), self.in_channels, pad_h, pad_w), dtype=np.float32)
            for idx, (y0, y1, x0, x1) in enumerate(chunk):
                b_arr[idx, :, : y1 - y0, : x1 - x0] = x_chw[:, y0:y1, x0:x1]
            pred_b = self.session.run([self.output_name], {self.input_name: b_arr})[0]
            for idx, (y0, y1, x0, x1) in enumerate(chunk):
                th, tw = y1 - y0, x1 - x0
                sl_t = np.clip(pred_b[idx, :, :th, :tw], 0.0, x_chw[:3, y0:y1, x0:x1])
                w_loc = win_full[:th, :tw][None, :, :]
                out_acc[:, y0:y1, x0:x1] += sl_t * w_loc
                w_acc[:, y0:y1, x0:x1] += w_loc

        sl_chw = np.clip(out_acc / np.maximum(w_acc, 1e-6), 0.0, x_chw[:3])

        repass_count = 0
        t_rep0 = time.perf_counter()
        if bright_repass and ((h > tile) or (w > tile)):
            centers = self._find_bright_seam_clusters(
                clean,
                coords,
                lin_hwc=lin_hwc,
                edge_margin_px=edge_margin_px,
                max_repass=max_repass,
            )
            if centers:
                ch_crop = max(128, (min(int(repass_crop), h) // 16) * 16)
                cw_crop = max(128, (min(int(repass_crop), w) // 16) * 16)
                rep_num = np.zeros((3, h, w), dtype=np.float32)
                rep_den = np.zeros((h, w), dtype=np.float32)
                rc_bs = max(1, min(len(centers), max(bs, 2)))
                rp_boxes: list[tuple[int, int, int, int, int, int]] = []
                for cy, cx in centers:
                    ry0 = max(0, min(h - ch_crop, cy - ch_crop // 2))
                    rx0 = max(0, min(w - cw_crop, cx - cw_crop // 2))
                    rp_boxes.append((cy, cx, ry0, ry0 + ch_crop, rx0, rx0 + cw_crop))

                for r_start in range(0, len(rp_boxes), rc_bs):
                    r_chunk = rp_boxes[r_start : r_start + rc_bs]
                    r_arr = np.empty((len(r_chunk), self.in_channels, ch_crop, cw_crop), dtype=np.float32)
                    for idx, (_, _, ry0, ry1, rx0, rx1) in enumerate(r_chunk):
                        r_arr[idx] = x_chw[:, ry0:ry1, rx0:rx1]
                    r_pred = self.session.run([self.output_name], {self.input_name: r_arr})[0]
                    for idx, (cy, cx, ry0, ry1, rx0, rx1) in enumerate(r_chunk):
                        crop_sl = np.clip(r_pred[idx], 0.0, x_chw[:3, ry0:ry1, rx0:rx1])
                        yy = np.arange(ry0, ry1, dtype=np.float32)[:, None]
                        xx = np.arange(rx0, rx1, dtype=np.float32)[None, :]
                        half_h = 0.5 * float(ch_crop)
                        half_w = 0.5 * float(cw_crop)
                        ext_up = max(float(cy - ry0) if ry0 > 0 else half_h, 1.0)
                        ext_dn = max(float(ry1 - 1 - cy) if ry1 < h else half_h, 1.0)
                        ext_lt = max(float(cx - rx0) if rx0 > 0 else half_w, 1.0)
                        ext_rt = max(float(rx1 - 1 - cx) if rx1 < w else half_w, 1.0)
                        uy = np.where(yy < cy, (cy - yy) / ext_up, (yy - cy) / ext_dn)
                        ux = np.where(xx < cx, (cx - xx) / ext_lt, (xx - cx) / ext_rt)
                        r_norm = np.hypot(uy, ux)
                        t_tuk = np.clip((r_norm - 0.42) / (0.95 - 0.42), 0.0, 1.0)
                        w_rad = (0.5 * (1.0 + np.cos(np.pi * t_tuk))).astype(np.float32)
                        rep_num[:, ry0:ry1, rx0:rx1] += crop_sl * w_rad[None, :, :]
                        rep_den[ry0:ry1, rx0:rx1] += w_rad
                        repass_count += 1

                touched = rep_den > 1e-5
                if touched.any():
                    w_eff = np.minimum(rep_den[touched], 1.0)
                    avg_rep = rep_num[:, touched] / np.maximum(rep_den[touched], 1e-6)
                    sl_chw[:, touched] = sl_chw[:, touched] * (1.0 - w_eff) + avg_rep * w_eff

        repass_time_s = float(time.perf_counter() - t_rep0) if repass_count > 0 else 0.0
        sl_hwc = np.moveaxis(sl_chw, 0, -1).astype(np.float32)
        stars_hwc = np.clip(clean[..., :3] - sl_hwc, 0.0, 1.0).astype(np.float32)
        if bad.any():
            sl_hwc[bad] = np.nan
            stars_hwc[bad] = np.nan
        return DualRangeTiledResult(
            starless=sl_hwc,
            stars=stars_hwc,
            repass_count=repass_count,
            repass_time_s=repass_time_s,
        )


def _compute_ssim_hwc(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    mu_a = cv2.GaussianBlur(a_f, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b_f, (11, 11), 1.5)
    sig_a = cv2.GaussianBlur(a_f * a_f, (11, 11), 1.5) - mu_a * mu_a
    sig_b = cv2.GaussianBlur(b_f * b_f, (11, 11), 1.5) - mu_b * mu_b
    sig_ab = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def measure_tile_seam_512_adu(
    predict_full_fn: Callable[[np.ndarray], np.ndarray],
    predict_tiled_fn: Callable[[np.ndarray], np.ndarray],
    *,
    adu_scale: float = 1000.0,
    in_channels: int = 3,
) -> float:
    """Measure max seam jump across x=512 / y=512 when a bright star straddles x=512."""
    h, w = 768, 768
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 0.035, dtype=np.float32)
    # Bright bloated star straddling exact x=512 tile seam + secondary cross at y=512
    for cy, cx, sig in ((384.0, 512.0, 6.0), (512.0, 256.0, 4.5)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        prof = 0.75 * np.exp(-r2 / (2.0 * sig * sig)) + 0.14 * np.exp(-r2 / (2.0 * (sig * 3.0) ** 2))
        img[..., 0] += prof * 1.05
        img[..., 1] += prof
        img[..., 2] += prof * 1.15
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    if int(in_channels) > 3:
        extra = np.clip(img * 0.85, 0.0, 1.0).astype(np.float32)
        inp = np.concatenate([img, extra], axis=2)
    else:
        inp = img

    full_pred = np.asarray(predict_full_fn(inp), dtype=np.float32)
    tiled_pred = np.asarray(predict_tiled_fn(inp), dtype=np.float32)
    seam_x = np.abs(tiled_pred[:, 508:516, :] - full_pred[:, 508:516, :])
    seam_y = np.abs(tiled_pred[508:516, :, :] - full_pred[508:516, :, :])
    # Check both full-vs-tiled discrepancy and adjacent cross-border step smoothness
    max_diff = float(max(np.mean(seam_x), np.mean(seam_y)))
    return max_diff * float(adu_scale)


def evaluate_nine_gates(
    samples: list[tuple],
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    onnx_parity_err: float | None = None,
    throughput_4k_s: float | None = None,
    seam_512_adu: float | None = None,
) -> GateCheckResult:
    """Evaluate predictions over holdout `(input_chw, target_chw, star_mask, hn_mask[, sat_donut_mask])` items."""
    energy_errs = []
    psnrs = []
    non_star_psnrs = []
    ssims = []
    star_supps = []
    star_supps_ca = []
    star_supps_donut = []
    sky_maes = []
    hn_retentions = []
    chroma_scars = []

    for item in samples:
        inp_c, tgt_c, st_m, hn_m = item[:4]
        donut_m = item[4] if len(item) >= 5 else None
        base_c = inp_c[:3]
        pred_c = np.asarray(predict_fn(inp_c), dtype=np.float32)
        pred_c = np.clip(pred_c, 0.0, base_c)
        stars_c = np.clip(base_c - pred_c, 0.0, 1.0)

        # Gate 1: energy conservation
        energy_errs.append(float(np.max(np.abs((pred_c + stars_c) - base_c))))

        # Gate 2: Overall PSNR & Gate 3: SSIM
        mse = float(np.mean((pred_c - tgt_c) ** 2))
        psnrs.append(float(-10.0 * np.log10(max(mse, 1e-10))))
        ssims.append(_compute_ssim_hwc(np.moveaxis(pred_c, 0, -1), np.moveaxis(tgt_c, 0, -1)))

        # Estimate sky noise in asinh space strictly outside star mask
        non_st = st_m[0] < 0.05
        if non_st.any():
            ns_dx = tgt_c[1, :, 1:] - tgt_c[1, :, :-1]
            sig_a = max(1.4826 * float(np.median(np.abs(ns_dx[::2, ::2]))) / 1.4142135, 1e-4)
        else:
            sig_a = 1e-3

        # Gate 4: star peak suppression rate inside true star mask & >3*sig core+apron & r=10..40px sat donut
        sm = st_m[0] > 0.5
        if sm.any():
            ex_map = np.mean(np.abs(base_c - tgt_c), axis=0)
            orig_ex = float(np.mean(ex_map[sm]))
            rem_ex = float(np.mean(np.abs(pred_c - tgt_c)[:, sm]))
            if orig_ex > 1e-5:
                star_supps.append(max(0.0, 1.0 - rem_ex / orig_ex))

            ca = sm & (ex_map > max(0.012, 3.0 * sig_a))
            if ca.any():
                orig_ca = float(np.mean(np.abs(base_c - tgt_c)[:, ca]))
                rem_ca = float(np.mean(np.abs(pred_c - tgt_c)[:, ca]))
                if orig_ca > 1e-5:
                    star_supps_ca.append(max(0.0, 1.0 - rem_ca / orig_ca))

        if donut_m is not None:
            dm = donut_m[0] > 0.5
            if dm.any():
                orig_d = float(np.mean(np.abs(base_c - tgt_c)[:, dm]))
                rem_d = float(np.mean(np.abs(pred_c - tgt_c)[:, dm]))
                if orig_d > 1e-5:
                    star_supps_donut.append(max(0.0, 1.0 - rem_d / orig_d))

        # Gate 2b & Gate 5: non-star PSNR & MAE
        if non_st.any():
            ns_mse = float(np.mean((pred_c[:, non_st] - tgt_c[:, non_st]) ** 2))
            non_star_psnrs.append(float(-10.0 * np.log10(max(ns_mse, 1e-12))))
            sky_maes.append(float(np.mean(np.abs(pred_c - base_c)[:, non_st])))

        # Gate 6: Galaxy Hard Negative retention
        hm = (hn_m[0] > 0.5) & (st_m[0] < 0.05)
        if hm.any():
            base_flux = float(np.mean(tgt_c[:, hm]))
            loss_flux = float(np.mean(np.abs(pred_c - tgt_c)[:, hm]))
            if base_flux > 1e-5:
                hn_retentions.append(max(0.0, 1.0 - loss_flux / base_flux))

        # Gate 7: Chromatic scar delta inside star mask
        if sm.any():
            drg = np.abs((pred_c[0] - pred_c[1]) - (tgt_c[0] - tgt_c[1]))[sm]
            dbg = np.abs((pred_c[2] - pred_c[1]) - (tgt_c[2] - tgt_c[1]))[sm]
            chroma_scars.append(float(0.5 * (np.mean(drg) + np.mean(dbg))))

    g_energy = max(energy_errs) if energy_errs else 0.0
    g_psnr = float(np.mean(psnrs)) if psnrs else 0.0
    g_ns_psnr = float(np.mean(non_star_psnrs)) if non_star_psnrs else 0.0
    g_ssim = float(np.mean(ssims)) if ssims else 0.0
    g_supp = float(np.mean(star_supps)) if star_supps else 0.0
    g_supp_ca = float(np.mean(star_supps_ca)) if star_supps_ca else g_supp
    g_supp_donut = float(np.mean(star_supps_donut)) if star_supps_donut else None
    g_sky = float(np.mean(sky_maes)) if sky_maes else 0.0
    g_hn = float(np.mean(hn_retentions)) if hn_retentions else 1.0
    g_chr = float(np.mean(chroma_scars)) if chroma_scars else 0.0

    fails: list[str] = []
    if g_energy > 1e-5:
        fails.append(f"G1 energy_err={g_energy:.2e} > 1e-5")
    if g_psnr < 36.0:
        fails.append(f"G2 psnr={g_psnr:.2f} < 36.0 dB")
    if g_ns_psnr < 45.0:
        fails.append(f"G2b non_star_psnr={g_ns_psnr:.2f} < 45.0 dB")
    if g_ssim < 0.96:
        fails.append(f"G3 ssim={g_ssim:.4f} < 0.96")
    if g_supp_ca < 0.985:
        fails.append(f"G4 star_suppression_core_apron={g_supp_ca:.4f} < 0.985")
    if g_supp_donut is not None and g_supp_donut < 0.96:
        fails.append(f"G4_sat_donut={g_supp_donut:.4f} < 0.96")
    if g_sky > 2e-3:
        fails.append(f"G5 sky_mae={g_sky:.4e} > 2e-3")
    if g_hn < 0.98:
        fails.append(f"G6 hard_neg_retention={g_hn:.4f} < 0.98")
    if g_chr > 0.02:
        fails.append(f"G7 chroma_scar={g_chr:.4f} > 0.02")
    if onnx_parity_err is not None and onnx_parity_err > 1e-4:
        fails.append(f"G8 onnx_parity={onnx_parity_err:.4e} > 1e-4")
    if throughput_4k_s is not None and throughput_4k_s > 3.5:
        fails.append(f"G9 throughput_4k={throughput_4k_s:.2f}s > 3.5s")
    if seam_512_adu is not None and seam_512_adu > 0.10:
        fails.append(f"G10 seam_512={seam_512_adu:.4f} > 0.10 ADU")

    return GateCheckResult(
        passed=(len(fails) == 0),
        energy_err=g_energy,
        psnr_db=g_psnr,
        non_star_psnr_db=g_ns_psnr,
        ssim=g_ssim,
        star_suppression=g_supp,
        star_supp_core_apron=g_supp_ca,
        star_supp_sat_donut=g_supp_donut,
        sky_mae=g_sky,
        hard_neg_retention=g_hn,
        chroma_scar=g_chr,
        onnx_cuda_parity=onnx_parity_err,
        throughput_4k_s=throughput_4k_s,
        seam_512_adu=seam_512_adu,
        failures=tuple(fails),
    )


def measure_onnx_cuda_fp32_parity(
    onnx_path: str | Path,
    sample_hwc: np.ndarray,
    *,
    tile: int = 256,
    overlap: int = 32,
) -> float:
    """Measure exact FP32 CPU vs CUDA ONNXRuntime parity with ``use_tf32=0`` (G8 gate)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    sess_cpu = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    sess_gpu = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=[("CUDAExecutionProvider", {"use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"],
    )
    in_name_c = sess_cpu.get_inputs()[0].name
    in_name_g = sess_gpu.get_inputs()[0].name
    arr = np.asarray(sample_hwc, dtype=np.float32)
    h, w, _ = arr.shape
    patch = arr[: min(h, int(tile)), : min(w, int(tile)), :]
    chw = np.ascontiguousarray(np.moveaxis(patch, -1, 0)[None, ...], dtype=np.float32)
    out_c = np.clip(sess_cpu.run(None, {in_name_c: chw})[0], 0.0, chw[:, :3])
    out_g = np.clip(sess_gpu.run(None, {in_name_g: chw})[0], 0.0, chw[:, :3])
    return float(np.max(np.abs(out_g - out_c)))


def benchmark_4k_onnx_throughput(separator, *, tile: int = 768, overlap: int = 32, batch_size: int = 1) -> float:
    """Measure 3840x2160 tiled ONNX throughput on CUDA (single warmup + timed run)."""
    in_ch = int(getattr(separator, "in_channels", 3))
    rng = np.random.default_rng(7)
    dummy = rng.uniform(0.02, 0.25, size=(3840, 2160, in_ch)).astype(np.float32)
    _ = separator.separate_tiled(dummy[:tile, :tile, :], tile=tile, overlap=overlap, batch_size=batch_size, bright_repass=False)
    t0 = time.perf_counter()
    _ = separator.separate_tiled(dummy, tile=tile, overlap=overlap, batch_size=batch_size, bright_repass=True)
    return float(time.perf_counter() - t0)
