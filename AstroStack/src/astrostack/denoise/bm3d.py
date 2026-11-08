"""BM3D master denoise (``bm3d`` PyPI package — Dabov et al. 2007).

Collaborative filtering, the proven non-learning reference for photon-limited
image denoising.  OpenCV contrib's BM3D cannot be used: the prebuilt wheels
exclude the patented algorithm (OPENCV_ENABLE_NONFREE off) and raise
"function/feature is not implemented".  The ``bm3d`` package (v4, PyPI) is
a Cython implementation with wheels for CPython 3.13.

License note: the ``bm3d`` package is GPL-3.0 — use it as an optional,
source-distribution dependency only (documented, no silent bundling into the
exe unless the licensing question is resolved first).

Noise model: AstroStack calibrates gain 19.42 ADU/e-, bias 1018.3, read
noise 0 — the master noise is not a single scalar Gaussian across the frame.
This wrapper normalises each channel by its robust scale, runs BM3D with a
Gaussian-equivalent ``sigma_psd`` derived from a provided sigma (ADU), and
restores the original scale.  Per-region sigma-map support is the next step
(card 55 §2.2).
"""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError


def estimate_sky_sigma(image: np.ndarray) -> float:
    """Robust background sigma (global MAD).

    sigma = 1.4826·MAD over finite pixels — MAD is insensitive to the small
    fraction of bright star/nebula pixels, so a global MAD reads the noise
    floor correctly without a percentile cut (which biases the estimate low,
    as measured on the harness fixture: 8.99 vs true 20).
    """
    finite = np.asarray(image, dtype=np.float64)[np.isfinite(image)]
    if finite.size < 64:
        raise StackError("Too few finite pixels to estimate sky sigma.")
    med = float(np.median(finite))
    return float(1.4826 * np.median(np.abs(finite - med)))


def bm3d_denoise(
    image: np.ndarray,
    sigma: float | None = None,
    *,
    profile: str = "np",
    protect_stars: bool = True,
) -> np.ndarray:
    """Denoise a mono/RGB master with BM3D.

    ``image`` is (H, W) or (H, W, 3) float.  Each channel is normalised by
    its robust scale (p99.9 of |data|), denoised with the ``bm3d`` package,
    and restored.  ``sigma`` is in ORIGINAL data units (ADU); when None it
    is estimated from the sky via :func:`estimate_sky_sigma`.  ``profile``
    is a BM3DProfile name ('np' default, 'refilter', 'vn', 'lc', 'hi').
    ``protect_stars=True`` keeps star cores/halos from the original via the
    feathered detection mask (research B3 P1).

    Complexity ~ O(N·group·search²); 4K mono ~ seconds on CPU.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (1, 3)):
        raise StackError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")
    try:
        import bm3d as _bm3d
    except ImportError as exc:
        raise StackError(
            "BM3D needs the 'bm3d' package (GPL-3.0, optional dep): "
            "pip install bm3d"
        ) from exc

    mask = None
    if protect_stars:
        from astrostack.denoise.star_mask import make_star_mask

        mask = make_star_mask(img)
    mono = img.ndim == 2
    channels = [img] if mono else [img[..., c] for c in range(img.shape[2])]
    out_channels = []
    for ch in channels:
        finite = ch[np.isfinite(ch)]
        if finite.size == 0:
            out_channels.append(ch)
            continue
        scale = max(float(np.percentile(np.abs(finite), 99.9)), 1e-6)
        sig = float(sigma) if sigma is not None else estimate_sky_sigma(ch)
        sigma_psd = float(np.clip(sig / scale, 1e-6, 1.0))
        z = np.clip(ch / scale, 0.0, 1.0).astype(np.float64)
        try:
            cleaned = _bm3d.bm3d(z, sigma_psd, profile=profile)
        except Exception as exc:
            raise StackError(f"BM3D failed on a channel: {exc}") from exc
        restored = np.asarray(cleaned, dtype=np.float32) * scale
        if mask is not None:
            restored = restored * (1.0 - mask) + ch * mask
        out_channels.append(restored)

    if mono:
        return out_channels[0]
    return np.stack(out_channels, axis=-1)
