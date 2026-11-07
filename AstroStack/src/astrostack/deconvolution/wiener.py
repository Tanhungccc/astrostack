"""One-pass Wiener deconvolution — card 36 §2.2 (slice 1).

    H(u,v) = OTF(K), K normalized sum=1; G(u,v) = FFT(f), f max-normalized
    s_hat = IFFT( conj(H) * G / (|H|^2 + sigma) )

Ported from Siril ``wiener_deconvolve``
(``siril-master/src/filters/deconvolution/deconvolve.hpp:36-74``) with the
same wrapper prep as every other Siril deconvolution
(``deconvolve.cpp:29-54``): max-normalize, replicate pad ``k//2``, 3
edgetaper passes, and rescale by the original max afterwards.  ``sigma``
is the Gaussian-white noise-power parameter in normalized units — Siril
calls ``wienerdec`` with ``args->alpha`` (``deconvolution.c:816-822``),
hence the ``1/3000`` default.

Artifacts are inherent to the method (Starck & Pantin 2002): negative
values around sharp features (clipped when ``clip_negative``) and noise
amplification where |H| -> 0 when sigma is too small.  One pass, O(N log N).
"""
from __future__ import annotations

import numpy as np

from astrostack.errors import StackError

from .rl_deconv import (
    DECONV_FLAT_FIELD,
    DECONV_PSF_SUMS_ZERO,
    crop_pad,
    edgetaper_psf,
    otf_from_psf,
    replicate_pad,
    resolve_fft_backend,
    split_planes,
)


def deconvolve_wiener(
    img: np.ndarray,
    psf: np.ndarray,
    *,
    sigma: float = 1.0 / 3000.0,
    fft_backend=None,
) -> np.ndarray:
    """Wiener deconvolution of a linear image (1 pass).

    ``img`` is (H, W), (H, W, 3) or (3, H, W); ``psf`` an odd (k, k) kernel
    with positive sum (even kernels are corrected to odd by cropping).
    NaN/Inf input pixels are masked (finite-median fill for the FFT) and
    restored as NaN on output.  Output is clipped at 0 (card 36 §7.5).
    """
    fft = resolve_fft_backend(fft_backend)
    kernel = np.asarray(psf, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError(f"PSF kernel must be square 2D, got {kernel.shape}.")
    if kernel.sum() <= 0 or not np.isfinite(kernel).all():
        raise StackError(
            f"{DECONV_PSF_SUMS_ZERO}: PSF kernel must be finite with positive sum."
        )
    if kernel.shape[0] % 2 == 0:
        kernel = kernel[:-1, :-1]  # correct even to odd (card 36 §7.6)
    kernel = kernel / kernel.sum()
    if not np.isfinite(sigma) or sigma < 0:
        raise StackError(
            f"{DECONV_FLAT_FIELD}: Wiener sigma must be finite and >= 0."
        )

    planes, layout = split_planes(img)
    out_planes = []
    for plane in planes:
        out_planes.append(_wiener_plane(plane, kernel, float(sigma), fft))
    out = np.stack(out_planes, axis=0 if layout == "channels-first" else -1)
    if layout == "mono":
        out = out_planes[0]
    return np.asarray(out, dtype=np.float32)


def _wiener_plane(plane: np.ndarray, kernel: np.ndarray, sigma: float, fft) -> np.ndarray:
    arr = np.asarray(plane, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        raise StackError(
            f"{DECONV_FLAT_FIELD}: input plane contains no finite pixels."
        )
    fill = float(np.median(arr[finite]))
    restore = arr.copy()
    work = np.where(finite, arr, np.float32(fill)).astype(np.float32)

    # Siril wrapper: normalize max -> 1 (deconvolve.cpp:38-40).
    data_max = float(np.max(work))
    if data_max <= 0.0:
        raise StackError(
            f"{DECONV_FLAT_FIELD}: plane maximum is {data_max}; nothing to "
            "deconvolve (all-non-positive data)."
        )
    f = work / np.float32(data_max)

    padded = replicate_pad(f, kernel.shape[0])
    padded = edgetaper_psf(padded, kernel, taper_passes=3, fft_backend=fft)
    otf = otf_from_psf(kernel, padded.shape, fft)

    # denom = |H|^2 + sigma (deconvolve.hpp:57).  Siril sanitizes (0 ->
    # non-finite replaced by 0, then divides); we floor at eps so a zero
    # denominator stays a bounded (heavily attenuated) transfer instead of
    # inf/NaN — only differs where Siril would produce non-finite output.
    denom = (otf.real**2 + otf.imag**2) + np.float32(sigma)
    np.maximum(denom, np.float32(np.finfo(np.float32).eps), out=denom)

    g = fft.rfft2(padded)
    filtered = np.conj(otf) * g / denom
    restored = fft.irfft2(filtered, s=padded.shape).real
    restored = crop_pad(restored, kernel.shape[0]) * np.float32(data_max)
    restored = np.where(finite, restored, np.float32(np.nan))
    # Wiener is linear: negatives around sharp features are expected
    # (card 36 §2.2); clip at 0 for the linear-display domain (§7.5).
    restored = np.where(finite, np.maximum(restored, np.float32(0.0)), restored)
    return restored.astype(np.float32)


__all__ = ["deconvolve_wiener"]
