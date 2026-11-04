"""Lucky imaging (DIPLI-style) for AstroStack."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def sharpness(image: np.ndarray) -> float:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    # Laplacian variance as sharpness
    lap = ndimage.laplace(img)
    return float(lap.var())


def lucky_stack(images: list, top_fraction: float = 0.5) -> np.ndarray:
    """Select sharpest frames and mean-stack them."""
    if not images:
        raise ValueError("No images")
    scored = sorted(images, key=sharpness, reverse=True)
    n = max(1, int(len(scored) * top_fraction))
    selected = scored[:n]
    stack = np.mean(np.stack(selected, axis=0), axis=0)
    return stack.astype(np.float32)


__all__ = ["sharpness", "lucky_stack"]
