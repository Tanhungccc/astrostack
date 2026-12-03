"""Alcyone v10.3c inference runtime: 6-channel noise-conditioned ONNX denoiser (AP-22).

Replaces NL-means / N2V in the auto-finish chain using the 30/30 gate-verified
``alcyone_v10.onnx`` bundle (``v10.3c ep09``):

  1. Global per-channel sky medians & high-pass sky MADs (`2x` subsampled for >=1024 px).
  2. 6-channel input tensor ``(6, H, W)``:
       - ch 0..2: ``(rgb - med_rgb) / max(sigma_rgb, 1e-3)``
       - ch 3   : ``log1p(sigma_luma) / 5.0``
       - ch 4   : spatial local/global noise ratio ``clip(ratio, 0.25, 3.0) / 3.0``
       - ch 5   : C1-smooth Gaussian-feathered star mask ``alpha in [0, 1]`` (zero cliff)
  3. Tiled Hann-window inference with 48 px receptive-field halo & 48 px overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import glob
import importlib.util
import os
from pathlib import Path
import site
import sys
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage

from astrostack.errors import StackError

try:
    import onnxruntime as ort  # type: ignore

    _ORT_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    ort = None
    _ORT_AVAILABLE = False

DEFAULT_ALCYONE_V10_FILENAME = "alcyone_v10.onnx"


@dataclass(frozen=True)
class PreprocessStats:
    """Global sky baseline & high-pass MAD contract for Alcyone v10 normalization."""

    med_rgb: tuple[float, float, float]
    sigma_rgb: tuple[float, float, float]
    sigma_luma: float


def _robust_mad(arr: np.ndarray) -> float:
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
        if _rs is not None:
            _m, sig = _rs.median_mad_f32_rs(np.ascontiguousarray(arr, dtype=np.float32))
            if np.isfinite(_m) and np.isfinite(sig):
                return max(float(sig), 1e-3)
            return 1.0
    except Exception:
        pass
    x = np.asarray(arr, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    med = float(np.median(x))
    return max(float(1.4826 * np.median(np.abs(x - med))), 1e-3)


def _fast_median_5(arr: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(np.ascontiguousarray(arr, dtype=np.float32), 5)


def _fast_median_bg15(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    small = cv2.resize(
        np.ascontiguousarray(arr, dtype=np.float32),
        (max(8, w // 4), max(8, h // 4)),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(cv2.medianBlur(small, 3), (w, h), interpolation=cv2.INTER_LINEAR)


def compute_soft_star_protect_mask(
    lum_hw: np.ndarray,
    *,
    core_sigma_thr: float = 6.5,
    local_snr_thr: float = 6.0,
    feather_sigma: float = 2.1,
    dilate_px: int = 1,
    min_area_px: int = 4,
) -> np.ndarray:
    """Build C1-smooth Gaussian-tailed ``alpha in [0, 1]`` star-core protection mask.

    Formula: ``hp_psf = G(1.2) * (lum - median15(lum))``; connected detections with
    ``hp_psf > core_sigma_thr * sigma_psf`` AND ``hp_psf > local_snr_thr * local_sigma_psf``
    and area >= 4 px are feathered continuously without hard binary max-overrides so
    neither dark moats nor boundary rings form, while shot-noise peaks riding on
    bright nebula gas do not leak into the star mask.
    """
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    fin = np.isfinite(lum_hw)
    if _rs is not None:
        _mf, _ = _rs.median_mad_f32_rs(np.ascontiguousarray(lum_hw, dtype=np.float32))
        med = float(_mf) if np.isfinite(_mf) else 0.0
    else:
        med = float(np.median(lum_hw[fin])) if fin.any() else 0.0
    safe = np.where(fin, lum_hw, med).astype(np.float32)

    hp_psf = cv2.GaussianBlur(safe - _fast_median_bg15(safe), (0, 0), sigmaX=1.2)
    step = 2 if max(safe.shape) >= 1024 else 1
    hp_sub = np.ascontiguousarray(hp_psf[::step, ::step], dtype=np.float32)
    if _rs is not None:
        p70 = float(_rs.percentile_f32_rs(hp_sub, 70.0))
        sig_psf = _robust_mad(np.where(hp_sub <= p70, hp_sub, np.nan))
    else:
        p70 = float(np.percentile(hp_sub, 70.0))
        sig_psf = _robust_mad(hp_sub[hp_sub <= p70])

    if local_snr_thr > 0.0:
        # Box-31 local MAD estimate blocks bright-nebula shot noise spikes from
        # leaking into `alpha > 0` while keeping real sharp PSFs intact (~1.25x
        # matches Gaussian MAD of hp_psf on flat sky).
        local_sig = np.maximum(
            cv2.boxFilter(np.abs(hp_psf), -1, (31, 31), borderType=cv2.BORDER_REFLECT)
            * 1.4826
            * 1.25,
            sig_psf,
        )
        raw_det = (
            (hp_psf > core_sigma_thr * sig_psf) & (hp_psf > local_snr_thr * local_sig)
        ).astype(np.uint8)
    else:
        raw_det = (hp_psf > core_sigma_thr * sig_psf).astype(np.uint8)
    if not raw_det.any():
        return np.zeros_like(safe, dtype=np.float32)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_det, connectivity=8)
    min_a = max(1, int(min_area_px))
    keep = np.zeros(n_lbl, dtype=np.uint8)
    if n_lbl > 1:
        keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_a).astype(np.uint8)

    kept_ids = np.flatnonzero(keep)
    if kept_ids.size == 0:
        return np.zeros_like(safe, dtype=np.float32)

    core = keep[labels].astype(np.float32)
    peaks_all = np.full(n_lbl, -np.inf, dtype=np.float32)
    _nz = raw_det > 0
    np.maximum.at(peaks_all, labels[_nz], hp_psf[_nz])
    peaks = (peaks_all[kept_ids] / max(sig_psf, 1e-3)).astype(np.float32)
    if peaks.ndim == 0:
        peaks = peaks.reshape(1)

    core_d = core
    if dilate_px > 0:
        k1 = 2 * dilate_px + 1
        core_d = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1)))

    alpha_base = np.clip(
        cv2.GaussianBlur(core_d, (0, 0), sigmaX=float(feather_sigma)) * 1.32, 0.0, 1.0
    )

    w_brt_lut = np.zeros(n_lbl, dtype=np.float32)
    w_brt_lut[kept_ids] = np.clip((peaks - 20.0) / 50.0, 0.0, 0.60)
    seed_brt = w_brt_lut[labels]
    if float(seed_brt.max()) > 0.0:
        g_wide = cv2.GaussianBlur(seed_brt, (0, 0), sigmaX=3.4) * 1.35
        alpha_blend = 1.0 - (1.0 - alpha_base) * (1.0 - np.clip(g_wide, 0.0, 1.0))
    else:
        alpha_blend = alpha_base

    return np.clip(
        cv2.GaussianBlur(alpha_blend.astype(np.float32), (0, 0), sigmaX=1.35),
        0.0,
        1.0,
    ).astype(np.float32)


def estimate_local_noise_ratio(lum_hw: np.ndarray, global_sig: float) -> np.ndarray:
    """Spatial map of ``sigma_local / sigma_global`` clipped to ``[0.25, 3.0]``."""
    fin = np.isfinite(lum_hw)
    med = float(np.median(lum_hw[fin])) if fin.any() else 0.0
    safe = np.where(fin, lum_hw, med).astype(np.float32)
    hp = np.abs(safe - _fast_median_5(safe))
    local_abs = cv2.boxFilter(hp, -1, (31, 31), borderType=cv2.BORDER_REFLECT) * 1.4826 * 1.4
    return np.clip(local_abs / max(float(global_sig), 1e-3), 0.25, 3.0).astype(np.float32)


def build_6ch_input(
    rgb_hwc: np.ndarray,
    *,
    stats: PreprocessStats | None = None,
    alpha_override: np.ndarray | None = None,
) -> tuple[np.ndarray, PreprocessStats, np.ndarray]:
    """Convert linear calibrated ``(H, W, 3)`` float32 to ``(6, H, W)`` v10 tensor."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    h, w, _ = arr.shape
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)

    if stats is None:
        _rs = None
        try:
            from astrostack_core_rs import get_finish_rust
            _rs = get_finish_rust()
        except Exception:
            _rs = None
        step = 2 if max(h, w) >= 1024 else 1
        meds: list[float] = []
        sigs: list[float] = []
        for c in range(3):
            ch_sub = np.ascontiguousarray(arr[::step, ::step, c], dtype=np.float32)
            fin = np.isfinite(ch_sub)
            if _rs is not None:
                _mc, _ = _rs.median_mad_f32_rs(ch_sub)
                ch_fill = float(_mc) if np.isfinite(_mc) else 0.0
                ch_safe = np.where(fin, ch_sub, ch_fill).astype(np.float32)
                p60 = float(_rs.percentile_f32_rs(ch_sub, 60.0)) if fin.any() else 0.0
                _ms, _ = _rs.median_mad_f32_rs(
                    np.ascontiguousarray(np.where(fin & (ch_safe <= p60), ch_safe, np.nan), dtype=np.float32)
                )
                med_c = float(_ms) if np.isfinite(_ms) else ch_fill
                hp_c = ch_safe - _fast_median_5(ch_safe)
                hp_sky = np.where(fin & (ch_safe <= p60), hp_c, np.nan)
                meds.append(med_c)
                sigs.append(_robust_mad(hp_sky if np.isfinite(hp_sky).any() else hp_c))
            else:
                ch_safe = np.where(fin, ch_sub, float(np.median(ch_sub[fin])) if fin.any() else 0.0)
                vals = ch_safe[fin] if fin.any() else ch_safe.ravel()
                p60 = float(np.percentile(vals, 60.0)) if vals.size else 0.0
                sky_vals = vals[vals <= p60]
                med_c = float(np.median(sky_vals)) if sky_vals.size else float(np.median(vals))
                hp_c = ch_safe - _fast_median_5(ch_safe)
                hp_sky = hp_c[fin & (ch_safe <= p60)]
                meds.append(med_c)
                sigs.append(_robust_mad(hp_sky if hp_sky.size > 0 else hp_c))

        lum_sub = np.ascontiguousarray(lum[::step, ::step], dtype=np.float32)
        fin_l = np.isfinite(lum_sub)
        if _rs is not None:
            _ml, _ = _rs.median_mad_f32_rs(lum_sub)
            lum_fill = float(_ml) if np.isfinite(_ml) else 0.0
            lum_safe = np.where(fin_l, lum_sub, lum_fill).astype(np.float32)
            hp_l = lum_safe - _fast_median_5(lum_safe)
            p60_l = float(_rs.percentile_f32_rs(lum_sub, 60.0)) if fin_l.any() else 0.0
            hp_l_sky = np.where(fin_l & (lum_safe <= p60_l), hp_l, np.nan)
            sig_l = _robust_mad(hp_l_sky if np.isfinite(hp_l_sky).any() else hp_l)
        else:
            lum_safe = np.where(fin_l, lum_sub, float(np.median(lum_sub[fin_l])) if fin_l.any() else 0.0)
            hp_l = lum_safe - _fast_median_5(lum_safe)
            p60_l = float(np.percentile(lum_safe[fin_l], 60.0)) if fin_l.any() else 0.0
            hp_l_sky = hp_l[fin_l & (lum_safe <= p60_l)]
            sig_l = _robust_mad(hp_l_sky if hp_l_sky.size > 0 else hp_l)
        stats = PreprocessStats(
            med_rgb=(meds[0], meds[1], meds[2]),
            sigma_rgb=(sigs[0], sigs[1], sigs[2]),
            sigma_luma=sig_l,
        )

    out = np.empty((6, h, w), dtype=np.float32)
    for c in range(3):
        ch = np.where(np.isfinite(arr[..., c]), arr[..., c], stats.med_rgb[c])
        out[c] = (ch - stats.med_rgb[c]) / max(stats.sigma_rgb[c], 1e-3)

    out[3].fill(float(np.log1p(stats.sigma_luma) / 5.0))
    if max(h, w) >= 1024:
        small_l = cv2.resize(lum, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
        lr_small = estimate_local_noise_ratio(small_l, stats.sigma_luma) / 3.0
        out[4] = cv2.resize(lr_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out[4] = estimate_local_noise_ratio(lum, stats.sigma_luma) / 3.0
    alpha = (
        np.asarray(alpha_override, dtype=np.float32)
        if alpha_override is not None
        else compute_soft_star_protect_mask(lum)
    )
    out[5] = np.clip(alpha, 0.0, 1.0)
    return out, stats, alpha


def denormalize_rgb(norm_chw: np.ndarray, stats: PreprocessStats) -> np.ndarray:
    """Convert normalized ``(3, H, W)`` float32 back to linear ``(H, W, 3)`` ADU."""
    h, w = norm_chw.shape[1], norm_chw.shape[2]
    out = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = norm_chw[c] * max(stats.sigma_rgb[c], 1e-3) + stats.med_rgb[c]
    return out


def _hann1d(length: int) -> np.ndarray:
    """Match ``torch.hann_window(length, periodic=True)`` for exact parity."""
    if length <= 1:
        return np.ones(max(1, length), dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(length, dtype=np.float64) / length)).astype(
        np.float32
    )


def adaptive_alcyone_strength(
    sigma_luma: float,
    base_strength: float = 0.85,
) -> tuple[float, float]:
    """Scale Alcyone blend strength smoothly down on high-SNR deep stacks.

    Measured pre-Alcyone noise ``sigma_luma`` sits at ~3.66 ADU on 50-frame
    Seestar stacks (keeps full ``base_strength`` and zero spatial relief) and
    drops to ~1.30 ADU on 825-frame stacks where heavy blending softens real
    filament structure. Returns ``(global_strength, spatial_relief)``.
    """
    base = float(np.clip(base_strength, 0.0, 1.0))
    snr_scale = float(np.clip((float(sigma_luma) - 1.0) / 1.6, 0.0, 1.0))
    global_strength = base * (0.62 + 0.38 * snr_scale)
    spatial_relief = 0.35 * (1.0 - snr_scale)
    return global_strength, spatial_relief


def resolve_alcyone_v10_model_path(model_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return the Alcyone v10.3c ONNX path (env override or packaged bundle)."""
    if model_path is not None:
        p = Path(model_path)
        return p if p.is_file() else None
    env_p = os.environ.get("ASTROSTACK_ALCYONE_V10_MODEL")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    bundled = Path(__file__).resolve().parent.parent / "models" / DEFAULT_ALCYONE_V10_FILENAME
    return bundled if bundled.is_file() else None


def _register_ort_cuda_dlls() -> None:
    """Register CUDA DLL directories by path without importing ``torch``."""
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        roots.extend([exe_dir, exe_dir / "_internal"])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
    try:
        roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            roots.append(Path(user_site))
    except Exception:
        pass

    candidate_dirs: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidate_dirs.append(Path(cuda_path) / "bin")
    try:
        torch_spec = importlib.util.find_spec("torch")
        if torch_spec and torch_spec.origin:
            candidate_dirs.append(Path(torch_spec.origin).resolve().parent / "lib")
    except Exception:
        pass

    for root in roots:
        for pattern in ("nvidia/*/bin", "nvidia/*/lib/x64", "nvidia/*/lib", "torch/lib"):
            for match in glob.glob(str(root / pattern)):
                candidate_dirs.append(Path(match))

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    seen = set(path_parts)
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        ds = str(d)
        try:
            os.add_dll_directory(ds)
        except (AttributeError, OSError):
            pass
        if ds not in seen:
            path_parts.insert(0, ds)
            seen.add(ds)
    os.environ["PATH"] = os.pathsep.join(path_parts)


class AlcyoneV10Denoiser:
    """ONNX Runtime tiled inference wrapper for Alcyone v10.3c (CUDA/CPU)."""

    def __init__(self, model_path: str | Path, *, use_gpu: bool = True) -> None:
        if not _ORT_AVAILABLE:
            raise StackError("onnxruntime is not installed")
        self.model_path = str(model_path)
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(self.model_path)

        if use_gpu:
            _register_ort_cuda_dlls()
            try:
                import cupy as _cp

                _cp.get_default_memory_pool().free_all_blocks()
                _cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
            cuda_opts = {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            }
            providers: list = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.model_path, providers=providers)
        active = self.session.get_providers()
        if use_gpu and "CUDAExecutionProvider" not in active:
            raise StackError(
                "Alcyone v10 CUDAExecutionProvider unavailable (no silent CPU fallback)"
            )
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def close(self) -> None:
        """Release the ONNX Runtime session and CUDA arena immediately."""
        if getattr(self, "session", None) is not None:
            self.session = None
            gc.collect()
        if "cupy" in sys.modules:
            try:
                import cupy as _cp

                _cp.get_default_memory_pool().free_all_blocks()
                _cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass

    def denoise_tiled(
        self,
        rgb_hwc: np.ndarray,
        *,
        tile: int = 1024,
        overlap: int = 48,
        halo: int = 48,
        batch_size: int = 2,
        strength: float = 0.85,
        adaptive_snr: bool = True,
    ) -> np.ndarray:
        """Run Hann-window tiled Alcyone v10 denoising preserving NaN state and contract."""
        arr = np.asarray(rgb_hwc, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise StackError(f"Alcyone v10 requires (H, W, 3) RGB input, got {arr.shape}")
        h, w, _ = arr.shape
        x6, stats, _ = build_6ch_input(arr)

        halo_r = int(max(0, halo))
        x6_pad = (
            np.pad(x6, ((0, 0), (halo_r, halo_r), (halo_r, halo_r)), mode="reflect")
            if halo_r > 0
            else x6
        )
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

        base_str = float(np.clip(strength, 0.0, 1.0))
        if adaptive_snr:
            strength_f, spatial_relief = adaptive_alcyone_strength(stats.sigma_luma, base_str)
        else:
            strength_f, spatial_relief = base_str, 0.0

        str_hw: np.ndarray | None = None
        if spatial_relief > 1e-4:
            lum_norm = (0.2126 * x6[0] + 0.7152 * x6[1] + 0.0722 * x6[2]).astype(np.float32)
            lum_sm = cv2.GaussianBlur(lum_norm, (0, 0), sigmaX=1.5)
            # Attenuate blend inside high-SNR filaments (>10..22 sigma) on deep stacks.
            t_sig = np.clip((lum_sm - 10.0) / 12.0, 0.0, 1.0)
            str_hw = (strength_f * (1.0 - spatial_relief * t_sig)).astype(np.float32)

        self.last_meta = {
            "base_strength": base_str,
            "effective_strength": strength_f,
            "spatial_relief": spatial_relief,
            "sigma_luma": float(stats.sigma_luma),
            "adaptive_snr": bool(adaptive_snr),
        }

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
                    patch = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
                buckets.setdefault((patch.shape[1], patch.shape[2]), []).append((y0, y1, x0, x1, patch))

        for items in buckets.values():
            step_b = max(1, int(batch_size))
            for i in range(0, len(items), step_b):
                chunk = items[i : i + step_b]
                inp = np.stack([it[4] for it in chunk], axis=0).astype(np.float32, copy=False)
                pred_b = self.session.run([self.output_name], {self.input_name: inp})[0]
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
        bad = ~np.isfinite(arr)
        if bad.any():
            res_hwc = np.where(bad, np.nan, res_hwc)
        return res_hwc


def try_create_alcyone_v10_denoiser(
    model_path: Optional[str | Path] = None,
    *,
    use_gpu: bool = True,
) -> Optional[AlcyoneV10Denoiser]:
    """Create ``AlcyoneV10Denoiser`` when bundle exists; fail loud on broken ORT/sidecar."""
    from astrostack.ai.onnx_denoise import normalisation_from_sidecar

    resolved = resolve_alcyone_v10_model_path(model_path)
    if resolved is None:
        return None
    if not _ORT_AVAILABLE:
        raise StackError(
            f"Alcyone v10 bundle exists ({resolved}) but onnxruntime is not installed"
        )
    norm, _ = normalisation_from_sidecar(resolved)
    if norm != "noise_conditioned_v10":
        raise StackError(
            f"Alcyone v10 bundle {resolved} has invalid sidecar normalisation={norm!r}"
        )
    return AlcyoneV10Denoiser(resolved, use_gpu=use_gpu)
