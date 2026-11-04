"""Artifact detection (ghosts/scattered light) for AstroStack."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

try:
    import onnxruntime as ort
    _ORT = True
except Exception:
    ort = None
    _ORT = False


class DeepGhostDetector:
    """ONNX-based mask R-CNN wrapper (graceful fallback)."""

    def __init__(self, model_path: Optional[str] = None, use_gpu: bool = True):
        self.session = None
        if model_path and _ORT and os.path.exists(model_path):
            providers = ["CPUExecutionProvider"]
            if use_gpu:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session = ort.InferenceSession(model_path, providers=providers)

    @staticmethod
    def available() -> bool:
        return _ORT

    def detect(self, image: np.ndarray):
        """Return list of ``(mask, class_id, score)`` from common ONNX outputs."""
        if self.session is None:
            return []
        value = np.asarray(image, dtype=np.float32)
        if value.ndim == 2:
            value = value[..., None]
        if value.ndim != 3:
            raise ValueError("DeepGhostDetector expects a 2D or HWC image")
        height, width, channels = value.shape
        finite = np.isfinite(value)
        if not finite.any():
            return []
        lo, hi = np.nanpercentile(value, (1.0, 99.9))
        value = np.nan_to_num((value - lo) / max(float(hi - lo), 1e-6))
        value = np.moveaxis(value, -1, 0)[None, ...]
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: value.astype(np.float32)})
        if len(outputs) < 3:
            return []
        masks, classes, scores = outputs[:3]
        result = []
        for mask, class_id, score in zip(masks, classes, scores):
            score = float(np.asarray(score).squeeze())
            if score < 0.5:
                continue
            mask = np.asarray(mask).squeeze()
            if mask.shape != (height, width):
                mask = np.asarray(
                    __import__("cv2").resize(
                        mask.astype(np.float32), (width, height),
                        interpolation=__import__("cv2").INTER_LINEAR,
                    )
                )
            result.append((mask >= 0.5, int(np.asarray(class_id).squeeze()), score))
        return result


def ray_tracing_mask(image: np.ndarray, star_catalog=None) -> np.ndarray:
    """Fallback physical forward model: simple bright-star radial mask."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    # mask pixels above 99th percentile (bright ghosts proxy)
    thr = np.percentile(img, 99.5)
    return (img > thr).astype(np.uint8)


__all__ = ["DeepGhostDetector", "ray_tracing_mask"]
