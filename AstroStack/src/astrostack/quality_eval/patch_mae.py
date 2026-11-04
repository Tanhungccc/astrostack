"""Patch-based image quality evaluation (autoencoder-style) for AstroStack."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def patch_mae_score(image: np.ndarray, reconstructed: np.ndarray,
                    patch_size: int = 16) -> np.ndarray:
    """Return a 2D map of MAE per patch (downsampled)."""
    img = np.asarray(image, dtype=np.float32)
    rec = np.asarray(reconstructed, dtype=np.float32)
    if img.shape != rec.shape:
        raise ValueError("image and reconstructed must have same shape")
    h, w = img.shape[:2]
    ph, pw = h // patch_size, w // patch_size
    out = np.zeros((ph, pw), dtype=np.float32)
    for i in range(ph):
        for j in range(pw):
            sl = (slice(i * patch_size, (i + 1) * patch_size),
                  slice(j * patch_size, (j + 1) * patch_size))
            out[i, j] = np.mean(np.abs(img[sl] - rec[sl]))
    return out


def make_quality_mask(image: np.ndarray, reconstructed: np.ndarray,
                      patch_size: int = 16, threshold: float = 1.25) -> np.ndarray:
    """Binary mask (1 = bad patch) from patch MAE."""
    score = patch_mae_score(image, reconstructed, patch_size)
    bad = score > threshold
    # upsample to image size
    h, w = np.asarray(image).shape[:2]
    mask = np.repeat(np.repeat(bad, patch_size, axis=0), patch_size, axis=1)
    mask = mask[:h, :w]
    # dilation
    mask = ndimage.binary_dilation(mask, iterations=1)
    return mask.astype(np.uint8)


def simple_reconstruct(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Fallback reconstruction (Gaussian blur) when no autoencoder model."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        return ndimage.gaussian_filter(img, sigma=sigma).astype(np.float32)
    out = np.stack([ndimage.gaussian_filter(img[..., c], sigma=sigma) for c in range(img.shape[2])], axis=-1)
    return out.astype(np.float32)


__all__ = ["patch_mae_score", "make_quality_mask", "simple_reconstruct"]
