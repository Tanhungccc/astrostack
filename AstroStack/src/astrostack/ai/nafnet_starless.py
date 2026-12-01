"""AP-36b: NAFNet Starless ONNX Runtime Infrastructure (shares onnxruntime-gpu with Alcyone v10).

Provides the production-ready ONNX runtime, Hann-windowed tiled inference, energy-conserving
``starless + stars == original`` decomposition, and safe enable/disable toggle.
When no ONNX checkpoint is bundled yet, callers either supply an explicit ``session`` /
``model_path`` or keep ``enabled=False`` (zero-overhead pass-through).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from astrostack.errors import StackError

try:
    import onnxruntime as ort

    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    ort = None  # type: ignore
    _ORT_AVAILABLE = False


@dataclass(frozen=True)
class StarlessResult:
    """Output from NAFNet starless separation."""

    starless: np.ndarray
    stars: np.ndarray
    used: bool
    device: str
    reason: str


def resolve_nafnet_starless_model_path(model_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate ``nafnet_starless.onnx`` from explicit arg, env var, or bundled models dir."""
    if model_path is not None:
        p = Path(model_path)
        return p if p.is_file() else None
    env_p = os.environ.get("ASTROSTACK_NAFNET_MODEL", "").strip()
    if env_p:
        p = Path(env_p)
        return p if p.is_file() else None
    bundled = Path(__file__).resolve().parents[1] / "models" / "nafnet_starless.onnx"
    return bundled if bundled.is_file() else None


def _hann1d(length: int) -> np.ndarray:
    if length <= 1:
        return np.ones(1, dtype=np.float32)
    return np.hanning(length).astype(np.float32)


class NAFNetStarlessSeparator:
    """Shared ``onnxruntime-gpu`` starless separator with Hann-windowed tiling."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        use_gpu: bool = True,
        session: Any | None = None,
    ) -> None:
        if session is not None:
            self.session = session
            active = list(session.get_providers()) if hasattr(session, "get_providers") else ["CPUExecutionProvider"]
            self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
            self.input_name = session.get_inputs()[0].name
            self.output_name = session.get_outputs()[0].name
            self.model_path = str(model_path or "<injected>")
            return

        if not _ORT_AVAILABLE:
            raise StackError("onnxruntime is not installed for NAFNet starless separation")
        resolved = resolve_nafnet_starless_model_path(model_path)
        if resolved is None:
            raise FileNotFoundError(
                f"NAFNet starless ONNX model not found ({model_path or 'models/nafnet_starless.onnx'})"
            )
        self.model_path = str(resolved)

        try:
            import torch as _torch

            tlib = Path(_torch.__file__).parent / "lib"
            if tlib.exists():
                os.add_dll_directory(str(tlib))
                os.environ["PATH"] = str(tlib) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        active = self.session.get_providers()
        if use_gpu and "CUDAExecutionProvider" not in active:
            raise StackError(
                "NAFNet starless CUDAExecutionProvider unavailable (no silent CPU fallback)"
            )
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def separate_tiled(
        self,
        rgb_hwc: np.ndarray,
        *,
        tile: int = 512,
        overlap: int = 48,
        batch_size: int = 2,
    ) -> StarlessResult:
        """Run Hann-tiled starless inference preserving layout, NaNs, and ``starless + stars == orig``."""
        arr = np.asarray(rgb_hwc, dtype=np.float32)
        channels_first = False
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            channels_first = True
            hwc = np.moveaxis(arr, 0, -1)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            hwc = arr
        else:
            raise StackError(f"NAFNetStarlessSeparator requires (H,W,3) or (3,H,W) RGB, got {arr.shape}")

        h, w, _ = hwc.shape
        bad = ~np.all(np.isfinite(hwc), axis=-1)
        clean_hwc = np.nan_to_num(hwc, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        x_chw = np.moveaxis(clean_hwc, -1, 0)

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

        buckets: dict[tuple[int, int], list[tuple[int, int, int, int, np.ndarray]]] = {}
        for y0 in ys:
            y1 = min(h, y0 + tile)
            for x0 in xs:
                x1 = min(w, x0 + tile)
                patch = x_chw[:, y0:y1, x0:x1]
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
                    pred = pred_b[b_idx, :, :ph, :pw]
                    win = win_full[:ph, :pw][None, ...]
                    out_acc[:, y0:y1, x0:x1] += pred * win
                    w_acc[:, y0:y1, x0:x1] += win

        starless_chw = np.clip(out_acc / np.maximum(w_acc, 1e-6), 0.0, x_chw).astype(np.float32)
        stars_chw = np.clip(x_chw - starless_chw, 0.0, 1.0).astype(np.float32)
        starless_hwc = np.moveaxis(starless_chw, 0, -1)
        stars_hwc = np.moveaxis(stars_chw, 0, -1)
        if np.any(bad):
            starless_hwc[bad] = np.nan
            stars_hwc[bad] = np.nan

        starless_out = np.moveaxis(starless_hwc, -1, 0) if channels_first else starless_hwc
        stars_out = np.moveaxis(stars_hwc, -1, 0) if channels_first else stars_hwc
        return StarlessResult(
            starless=starless_out,
            stars=stars_out,
            used=True,
            device=self.device,
            reason=f"nafnet_onnx_{self.device}",
        )


def separate_stars_nafnet(
    rgb: np.ndarray,
    *,
    enabled: bool = False,
    model_path: Optional[str | Path] = None,
    use_gpu: bool = True,
    session: Any | None = None,
    fallback_fn: Optional[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]] = None,
) -> StarlessResult:
    """Safe toggle entry point for AP-36b NAFNet starless separation."""
    arr = np.asarray(rgb, dtype=np.float32)
    if not enabled:
        return StarlessResult(
            starless=arr.copy(),
            stars=np.zeros_like(arr, dtype=np.float32),
            used=False,
            device="none",
            reason="disabled",
        )

    if session is not None or resolve_nafnet_starless_model_path(model_path) is not None:
        sep = NAFNetStarlessSeparator(model_path=model_path, use_gpu=use_gpu, session=session)
        return sep.separate_tiled(arr)

    if fallback_fn is not None:
        sl, st = fallback_fn(arr)
        return StarlessResult(
            starless=np.asarray(sl, dtype=np.float32),
            stars=np.asarray(st, dtype=np.float32),
            used=True,
            device="cpu-fallback",
            reason="NAFNET-FALLBACK-CLASSICAL",
        )

    raise StackError(
        "NAFNet starless enabled but no ONNX checkpoint found (set ASTROSTACK_NAFNET_MODEL)"
    )
