"""Conservative transient artifact masks for calibrated astronomy frames."""
from __future__ import annotations

import numpy as np


def _luminance(image: np.ndarray) -> np.ndarray:
    value = np.asarray(image, dtype=np.float32)
    if value.ndim == 3:
        return (
            0.2126 * value[..., 0]
            + 0.7152 * value[..., 1]
            + 0.0722 * value[..., 2]
        ).astype(np.float32)
    return value


def detect_cosmic_ray_mask(
    image: np.ndarray, *, sigma: float = 10.0, protected_mask: np.ndarray | None = None
) -> np.ndarray:
    """Find isolated positive single-pixel events without removing stars."""
    value = _luminance(image)
    if value.ndim != 2 or min(value.shape) < 5:
        return np.zeros(value.shape, dtype=bool)
    padded = np.pad(value, 1, mode="edge")
    neighbours = np.stack(
        [
            padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
            padded[1:-1, 0:-2], padded[1:-1, 2:],
            padded[2:, 0:-2], padded[2:, 1:-1], padded[2:, 2:],
        ],
        axis=0,
    )
    median = np.median(neighbours, axis=0)
    mad = np.median(np.abs(neighbours - median), axis=0)
    finite_values = value[np.isfinite(value)]
    global_scale = (
        float(1.4826 * np.median(np.abs(finite_values - np.median(finite_values))))
        if finite_values.size else 0.0
    )
    scale_floor = max(global_scale, np.finfo(np.float32).eps)
    scale = np.maximum(1.4826 * mad, scale_floor)
    mask = (
        np.isfinite(value)
        & (value > median + np.maximum(sigma * scale, 8.0 * global_scale))
        & (value > np.max(neighbours, axis=0))
        & (value > 3.0 * np.maximum(np.max(neighbours, axis=0), 1e-6))
    )
    if protected_mask is not None:
        mask &= ~np.asarray(protected_mask, dtype=bool)
    return mask


def detect_trail_mask(
    image: np.ndarray, *, protected_mask: np.ndarray | None = None
) -> np.ndarray:
    """Detect only long, high-contrast line segments; return an empty mask if
    OpenCV is unavailable or no sufficiently long segment exists."""
    value = _luminance(image)
    if value.ndim != 2 or min(value.shape) < 32:
        return np.zeros(value.shape, dtype=bool)
    try:
        import cv2
    except Exception:
        return np.zeros(value.shape, dtype=bool)
    finite = np.isfinite(value)
    if not finite.any():
        return np.zeros(value.shape, dtype=bool)
    background = float(np.median(value[finite]))
    scale = float(1.4826 * np.median(np.abs(value[finite] - background)))
    threshold = max(background + 8.0 * max(scale, 1e-6), float(np.percentile(value[finite], 99.7)))
    binary = np.uint8(finite & (value > threshold)) * 255
    lines = cv2.HoughLinesP(
        binary, 1.0, np.pi / 180.0, threshold=max(20, min(value.shape) // 8),
        minLineLength=max(24, min(value.shape) // 5), maxLineGap=3,
    )
    mask = np.zeros(value.shape, dtype=bool)
    if lines is not None:
        # OpenCV >= 5 returns (N, 4); older returns (N, 1, 4).
        lines = np.asarray(lines).reshape(-1, 4)
        for x1, y1, x2, y2 in lines:
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), True, 2)
    if protected_mask is not None:
        mask &= ~np.asarray(protected_mask, dtype=bool)
    return mask


def detect_transient_artifacts(
    image: np.ndarray, *, protected_mask: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """Return a union mask and bounded counts for provenance."""
    cosmic = detect_cosmic_ray_mask(image, protected_mask=protected_mask)
    trail = detect_trail_mask(image, protected_mask=protected_mask)
    return cosmic | trail, {
        "cosmic_ray_candidates": int(cosmic.sum()),
        "trail_candidates": int(trail.sum()),
    }


__all__ = [
    "detect_cosmic_ray_mask",
    "detect_trail_mask",
    "detect_transient_artifacts",
]
