"""Image export utilities (JPG, PNG previews)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from astrostack.errors import StackError


def _mtf(x: np.ndarray, mid: float) -> np.ndarray:
    """PixInsight/Siril midtones transfer function.

    MTF(x) = ((mid-1)*x) / ((2*mid-1)*x - mid)
    For mid < 0.5 the curve lifts the midtones (typical 0.1–0.25 for DSO).
    """
    x = np.clip(x, 0.0, 1.0)
    mid = float(np.clip(mid, 1e-6, 1.0 - 1e-6))
    num = (mid - 1.0) * x
    den = (2.0 * mid - 1.0) * x - mid
    out = num / np.where(np.abs(den) < 1e-9, 1e-9, den)
    return np.clip(out, 0.0, 1.0)


def stretch_to_8bit(
    image: np.ndarray,
    method: str = "mtf",
    midtones: float = 0.18,
    shadows_percentile: float = 0.1,
) -> np.ndarray:
    """Stretch astro image to 8-bit range.

    Args:
        image: Input (H, W) or (H, W, 3)
        method: 'mtf' (Siril/PixInsight midtones), 'arcsinh', 'sqrt', 'log', 'linear'
        midtones: MTF midtone point (<0.5 = brighter mids; typical 0.15–0.25)
        shadows_percentile: black point percentile per channel
    """
    img = np.asarray(image, dtype=np.float32)

    if method == "mtf":
        # Per-channel stretch for RGB, global for gray
        if img.ndim == 3 and img.shape[2] == 3:
            out = np.empty_like(img)
            for c in range(3):
                ch = img[..., c]
                finite = ch[np.isfinite(ch)]
                if finite.size == 0:
                    out[..., c] = 0
                    continue
                lo = np.percentile(finite, shadows_percentile)
                hi = np.percentile(finite, 99.9)
                if hi <= lo:
                    hi = lo + 1.0
                m = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
                out[..., c] = _mtf(m, midtones)
            return np.uint8(out * 255)
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo = np.percentile(finite, shadows_percentile)
        hi = np.percentile(finite, 99.9)
        if hi <= lo:
            hi = lo + 1.0
        m = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
        return np.uint8(_mtf(m, midtones) * 255)

    # Legacy methods: normalize then apply curve
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return np.zeros_like(img, dtype=np.uint8)
    lo = np.percentile(finite, shadows_percentile)
    hi = np.percentile(finite, 99.9)
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    normalized = np.nan_to_num(normalized)

    if method == "arcsinh":
        stretched = np.arcsinh(normalized * 10) / np.arcsinh(10)
    elif method == "sqrt":
        stretched = np.sqrt(normalized)
    elif method == "log":
        stretched = np.log1p(normalized * 9) / np.log1p(9)
    else:
        stretched = normalized

    return np.uint8(np.clip(stretched * 255, 0, 255))


def save_jpg_preview(
    image: np.ndarray,
    output_path: Path,
    stretch_method: str = "mtf",
    quality: int = 95,
    midtones: float = 0.12,
    shadows_percentile: float = 3.0,
    saturation_boost: float = 1.15,
) -> Path:
    """Save astro image as JPG with histogram stretch.

    Args:
        image: Stacked image (H, W, 3) RGB or (H, W) grayscale
        output_path: Output .jpg path
        stretch_method: 'mtf', 'arcsinh', 'sqrt', 'log', 'linear'
        quality: JPEG quality (1-100)
        midtones: MTF midtone point (0.1-0.2 typical for DSO)
        shadows_percentile: black point percentile (higher = darker bg)
        saturation_boost: 1.0 = none, 1.1-1.3 = mild astrophoto look
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if image.ndim == 3 and image.shape[2] == 3:
        img_8bit = stretch_to_8bit(
            image, method=stretch_method,
            midtones=midtones, shadows_percentile=shadows_percentile,
        ).astype(np.uint8)

        if saturation_boost != 1.0:
            # Boost saturation in HSV space (cheap, like Siril's color sat)
            bgr8 = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(bgr8, cv2.COLOR_BGR2HSV)
            hsv = hsv.astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * saturation_boost, 0, 255)
            bgr8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            bgr8 = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
    elif image.ndim == 2:
        bgr8 = stretch_to_8bit(
            image, method=stretch_method,
            midtones=midtones, shadows_percentile=shadows_percentile,
        )
    else:
        raise StackError(f"Unsupported image shape: {image.shape}")

    if bgr8.dtype != np.uint8:
        bgr8 = np.uint8(np.clip(bgr8, 0, 255) if bgr8.max() > 1.0 else np.clip(bgr8 * 255, 0, 255))

    success = cv2.imwrite(
        str(output_path),
        bgr8,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )

    if not success:
        raise StackError(f"Failed to write JPG: {output_path}")

    return output_path


def save_png_preview(
    image: np.ndarray,
    output_path: Path,
    stretch_method: str = "mtf",
    midtones: float = 0.12,
    shadows_percentile: float = 3.0,
    saturation_boost: float = 1.15,
) -> Path:
    """Save a stretched lossless PNG preview using the same RGB path as JPG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3 and image.shape[2] == 3:
        img_8bit = stretch_to_8bit(
            image,
            method=stretch_method,
            midtones=midtones,
            shadows_percentile=shadows_percentile,
        ).astype(np.uint8)
        if saturation_boost != 1.0:
            hsv = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * saturation_boost, 0, 255)
            img_8bit = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif image.ndim == 2:
        img_8bit = stretch_to_8bit(
            image,
            method=stretch_method,
            midtones=midtones,
            shadows_percentile=shadows_percentile,
        )
    else:
        raise StackError(f"Unsupported image shape: {image.shape}")
    if not cv2.imwrite(str(output_path), img_8bit):
        raise StackError(f"Failed to write PNG: {output_path}")
    return output_path


__all__ = ['stretch_to_8bit', 'save_jpg_preview', 'save_png_preview']
