"""Multiscale processing: a-trous wavelet layers + masks + RL deconvolution.

Replaces single-plane CLAHE for structure work (CLAHE halos around stars,
gritty noise).  Layers separate by *size*: small = noise, mid = filaments /
dust lanes, large = broad nebulosity.  Each layer is touched on purpose,
never all at once.

- ``atrous_decompose``: starlet transform via separable B3-spline, N scales.
- ``wavelet_denoise``: kill small-scale noise, keep mid/large structure.
- ``wavelet_detail_boost``: mid-scale contrast for filaments, masked.
- ``richardson_lucy``: linear-stage deblur with the measured PSF kernel.
- ``luminance_mask`` / ``snr_mask``: protect bright cores (Orion trap).
"""

from __future__ import annotations

import numpy as np


def _b3_kernel() -> np.ndarray:
    return np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0


def _separable_convolve(image: np.ndarray, kernel_1d: np.ndarray, stride: int) -> np.ndarray:
    """Separable convolution with holes (a-trous), reflect borders.

    Slice-based (no np.roll full-array copies): each kernel tap writes a
    strided view into the accumulated output, so the cost is one padded
    buffer plus 2K strided additions per scale instead of 2K full-array
    rolls (the old implementation spent ~50 full-frame copies per
    decomposition — the reason wavelet denoise took minutes on a 4K
    master).
    """
    k = np.asarray(kernel_1d, dtype=np.float64)
    pad = (len(k) // 2) * stride
    padded = np.pad(image.astype(np.float64, copy=False), pad, mode="reflect")
    h, w = image.shape
    # Horizontal pass: row_conv[y', pad+x] = sum_i k[i]*padded[y', x+i*stride]
    # (index without the pad offset — the pad is accounted for by writing
    # into the [pad, pad+w) window).
    row_conv = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
    for i, kv in enumerate(k):
        row_conv[:, pad:pad + w] += kv * padded[:, i * stride: i * stride + w]
    # Vertical pass: row_pad[z] = row_conv[z - pad]; out[y, pad+x] =
    # sum_j k[j]*row_conv[y + j*stride, pad+x] -> row_pad[y + j*stride + pad].
    row_pad = np.pad(row_conv, ((pad, pad), (0, 0)), mode="reflect")
    out = np.zeros((h, w + 2 * pad), dtype=np.float64)
    for j, kv in enumerate(k):
        out += kv * row_pad[j * stride + pad: j * stride + pad + h, :]
    return out[:, pad:pad + w].astype(np.float64)


def atrous_decompose(image: np.ndarray, n_scales: int = 5) -> tuple[list[np.ndarray], np.ndarray]:
    """Starlet decomposition: returns (detail_layers[w_1..w_N], residual c_N).

    image = sum(details) + residual, exactly (up to float rounding).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"atrous_decompose needs 2D, got {img.shape}.")
    if n_scales < 1:
        raise ValueError("n_scales must be >= 1.")
    k = _b3_kernel()
    smooth = img.copy()
    layers: list[np.ndarray] = []
    for scale in range(n_scales):
        stride = 2 ** scale
        nxt = _separable_convolve(smooth, k, stride)
        layers.append((smooth - nxt).astype(np.float32))
        smooth = nxt
    return layers, smooth.astype(np.float32)


def atrous_reconstruct(layers: list[np.ndarray], residual: np.ndarray) -> np.ndarray:
    """Exact inverse of atrous_decompose."""
    out = np.asarray(residual, dtype=np.float64).copy()
    for layer in layers:
        out += np.asarray(layer, dtype=np.float64)
    return out.astype(np.float32)


def wavelet_denoise(
    image: np.ndarray,
    *,
    n_scales: int = 5,
    noise_sigma: float | None = None,
    kill_scales: int = 2,
    keep_gain: float = 0.0,
    threshold_kappa: float = 3.0,
) -> np.ndarray:
    """Suppress small-scale noise, keep mid/large structure.

    Layers [0, kill_scales) are soft-thresholded at ``threshold_kappa *
    sigma`` (the robust per-scale noise sigma of the layer when
    ``noise_sigma`` is None, else the caller's global sigma); coarser
    layers pass through untouched, so a faint extended source is preserved
    in the large scales while fine-scale grain is removed.

    Defaults follow the faint-signal research digest (section 3): a
    5-scale a-trous decomposition, threshold the two finest scales, keep
    the three largest detail scales plus the residual (large scales k=2-3
    counting from the coarse end). The denoise runs on the STACK only —
    never per frame before stacking (stacking must average first, or the
    threshold eats the faint signal instead of the noise).

    When ``noise_sigma`` is None the threshold uses the robust MAD-based
    noise sigma of each layer (the wavelet noise variance shrinks with
    scale); otherwise the caller's global sigma is applied to every killed
    scale.
    """
    img = np.asarray(image, dtype=np.float32)
    if not np.isfinite(img).any():
        return img.copy()
    layers, residual = atrous_decompose(img, n_scales)
    for i in range(min(kill_scales, len(layers))):
        layer = layers[i]
        if noise_sigma is None:
            finite = layer[np.isfinite(layer)]
            if finite.size < 2:
                thr = 0.0
            else:
                # Robust noise per scale: MAD of the layer's coefficients.
                # The wavelet noise variance shrinks with scale, so a
                # global sigma over-thresholds the fine scales.
                mad = float(np.median(np.abs(finite - np.median(finite))))
                thr = threshold_kappa * (mad / 0.6745)
        else:
            thr = threshold_kappa * float(noise_sigma)
        thr = max(float(thr), 0.0)
        layers[i] = (np.sign(layer) * np.maximum(np.abs(layer) - thr, 0.0) * (1.0 - keep_gain)
                     + layer * keep_gain).astype(np.float32)
    return atrous_reconstruct(layers, residual)


def wavelet_detail_boost(
    image: np.ndarray,
    *,
    n_scales: int = 5,
    mid_scales: tuple[int, int] = (2, 4),
    amount: float = 0.6,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Add mid-scale detail back (filaments/dust lanes), optionally masked.

    amount=0 returns the input; amount=1 doubles the mid band energy.
    """
    img = np.asarray(image, dtype=np.float32)
    layers, residual = atrous_decompose(img, n_scales)
    lo, hi = mid_scales
    for i in range(lo, min(hi, len(layers))):
        layers[i] = (layers[i] * (1.0 + amount)).astype(np.float32)
    boosted = atrous_reconstruct(layers, residual)
    if mask is None:
        return boosted
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    return (img * (1.0 - m) + boosted * m).astype(np.float32)


def luminance_mask(image: np.ndarray, *, smooth_px: int = 32, curve: float = 1.0) -> np.ndarray:
    """Protection mask from luminance: 1.0 in bright cores, 0.0 in faint bg.

    Use as ``out = img*(1-m) + processed*m`` inverted: process faint areas
    fully, hold back bright cores (Orion-trap fix).
    """
    lum = np.asarray(image, dtype=np.float32)
    if lum.ndim == 3:
        lum = (0.2126 * lum[..., 0] + 0.7152 * lum[..., 1] + 0.0722 * lum[..., 2])
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return np.zeros_like(lum, dtype=np.float32)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.9))
    if hi <= lo:
        return np.zeros_like(lum, dtype=np.float32)
    import cv2

    norm = np.clip((np.nan_to_num(lum, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    k = max(3, int(smooth_px) | 1)
    smooth = cv2.GaussianBlur(norm.astype(np.float32), (k, k), 0)
    if curve != 1.0:
        smooth = np.power(np.clip(smooth, 0.0, 1.0), curve).astype(np.float32)
    return smooth.astype(np.float32, copy=False)


def snr_mask(
    image: np.ndarray,
    noise_sigma: float,
    *,
    low_snr: float = 2.0,
    high_snr: float = 8.0,
    smooth_px: int = 16,
) -> np.ndarray:
    """Weight map: 0 where SNR < low, 1 where SNR > high (smooth ramp).

    Apply strong processing where signal is solid, gentle where it is not —
    the faint-nebula-safe alternative to a hard star mask.
    """
    lum = np.asarray(image, dtype=np.float32)
    if lum.ndim == 3:
        lum = (0.2126 * lum[..., 0] + 0.7152 * lum[..., 1] + 0.0722 * lum[..., 2])
    _med = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
        if _rs is not None:
            _m, _ = _rs.median_mad_f32_rs(np.ascontiguousarray(lum, dtype=np.float32))
            if np.isfinite(_m):
                _med = float(_m)
    except Exception:
        _med = None
    if _med is None:
        _med = float(np.nanmedian(lum[np.isfinite(lum)])) if np.isfinite(lum).any() else 0.0
    med = _med
    snr = (np.nan_to_num(lum, nan=med) - med) / max(float(noise_sigma), 1e-9)
    m = np.clip((snr - low_snr) / max(high_snr - low_snr, 1e-9), 0.0, 1.0)
    import cv2

    k = max(3, int(smooth_px) | 1)
    return cv2.GaussianBlur(m.astype(np.float32), (k, k), 0)


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    *,
    iterations: int = 12,
    clip: bool = True,
) -> np.ndarray:
    """RL deconvolution on linear data (run BEFORE any stretch).

    Classic iterative RL with a measured PSF kernel (see quality/psf.py).
    Flux-conserving; NaN-safe (NaN pixels neither contribute nor update).
    """
    from scipy.signal import convolve2d

    img = np.asarray(image, dtype=np.float64)
    mono = img.ndim == 2
    stack = img[None, ...] if mono else np.moveaxis(img, -1, 0)
    kernel = np.asarray(psf, dtype=np.float64)
    kernel = np.where(np.isfinite(kernel), kernel, 0.0)
    kernel = np.clip(kernel, 0.0, None)
    s = kernel.sum()
    if s <= 0:
        raise ValueError("PSF kernel sums to zero.")
    kernel /= s
    kernel_mirror = kernel[::-1, ::-1]

    out = []
    for plane in stack:
        valid = np.isfinite(plane)
        filled = np.where(valid, plane, 0.0)
        floor = float(np.median(filled[valid])) if valid.any() else 0.0
        est = np.clip(filled - floor, 1e-9, None)
        for _ in range(max(int(iterations), 1)):
            blurred = convolve2d(est, kernel, mode="same", boundary="symm")
            ratio = (filled - floor) / np.maximum(blurred, 1e-9)
            ratio[~valid] = 1.0
            correction = convolve2d(ratio, kernel_mirror, mode="same", boundary="symm")
            est *= correction
            if not np.all(np.isfinite(est)):
                est = np.where(np.isfinite(est), est, 1e-9)
        restored = est + floor
        out.append(np.where(valid, restored, np.nan).astype(np.float32))
    arr = np.stack(out, axis=0)
    if clip:
        arr = np.clip(arr, 0.0, None)
    return arr[0] if mono else np.moveaxis(arr, 0, -1).astype(np.float32)


__all__ = [
    "atrous_decompose",
    "atrous_reconstruct",
    "wavelet_denoise",
    "wavelet_detail_boost",
    "luminance_mask",
    "snr_mask",
    "richardson_lucy",
]
