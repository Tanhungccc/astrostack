"""Star-protection mask for denoise (research B3, card 55 P1).

Denoise (NLM/EPF/wavelet/BM3D) must neither smooth star cores/halos into
the nebula nor dim integrated star flux.  The mask is built from the star
detector on the master luminance, disk-filled per star, dilated and
feathered into a [0, 1] float map (1 = keep original pixel).  Denoisers
then blend ``orig*mask + cleaned*(1-mask)``.
"""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError
from astrostack.quality.star_detection import detect_and_refine_stars


def _luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.asarray(image, dtype=np.float64)
    return (
        0.2126 * image[..., 0]
        + 0.7152 * image[..., 1]
        + 0.0722 * image[..., 2]
    ).astype(np.float64)


def make_star_mask(
    image: np.ndarray,
    *,
    star_radius: float = 6.0,
    dilate: int = 3,
    feather: float = 2.0,
    max_stars: int = 500,
    threshold: float = 5.0,
    min_separation: int = 8,
) -> np.ndarray:
    """Return a float32 mask in [0, 1] with 1 = star-protected pixels.

    Detection runs on the luminance (Rec.709 for RGB) with the shared
    detector at a conservative ``threshold`` (5σ by default — measured:
    3σ finds ~39 noise blobs on a 256² σ15 frame vs 1 true star at 5σ)
    and disks of ``star_radius`` px are placed at each centroid, dilated by
    ``dilate`` px and blurred by ``feather`` px.  A frame with no
    detectable stars yields an all-zero mask (no protection needed) — but
    the detection failure itself is never silent: a StackError is raised
    only when the input has no finite pixels at all.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (1, 3)):
        raise StackError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")
    lum = _luminance(img)
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        raise StackError("Cannot build star mask: no finite pixels.")

    stars = detect_and_refine_stars(
        lum.astype(np.float32), threshold=threshold,
        min_separation=min_separation, refine=False, max_stars=max_stars,
    )
    mask = np.zeros(lum.shape, dtype=np.float32)
    if not stars:
        return mask
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    for s in stars:
        r2 = (yy - s.y) ** 2 + (xx - s.x) ** 2
        mask += (r2 <= star_radius ** 2).astype(np.float32)
    mask = np.clip(mask, 0.0, 1.0)
    if dilate > 0:
        try:
            from scipy.ndimage import binary_dilation, gaussian_filter
        except ImportError as exc:  # pragma: no cover
            raise StackError("star mask needs scipy.ndimage") from exc
        struct = np.ones((3, 3), dtype=bool)
        mask = binary_dilation(mask > 0, structure=struct, iterations=dilate)
        mask = mask.astype(np.float32)
        if feather > 0:
            mask = gaussian_filter(mask, sigma=feather)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)
