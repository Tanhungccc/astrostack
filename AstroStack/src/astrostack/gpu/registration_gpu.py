"""GPU (CuPy/cuFFT) translation registration and fast interpolation."""

from __future__ import annotations

import logging
from typing import Sequence, Tuple

import numpy as np

from . import get_cupy, gpu_available

logger = logging.getLogger(__name__)


def _to_float_image(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    return img.astype(np.float32, copy=False)


def _remove_background_plane(cp, img):
    """Exact least-squares plane removal via 3x3 normal equations."""
    z = cp.asarray(img, dtype=cp.float32)
    h, w = z.shape
    xs = cp.arange(w, dtype=cp.float64)
    ys = cp.arange(h, dtype=cp.float64)
    sx = float(xs.sum())
    sy = float(ys.sum())
    sxx = float((xs * xs).sum()) * h
    syy = float((ys * ys).sum()) * w
    sxy = sx * sy
    n = float(h * w)

    z64 = z.astype(cp.float64)
    col_sums = z64.sum(axis=0)
    row_sums = z64.sum(axis=1)
    szx = float(xs @ col_sums)
    szy = float(ys @ row_sums)
    sz = float(col_sums.sum())

    a = cp.asarray(
        [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], dtype=cp.float64
    )
    b = cp.asarray([szx, szy, sz], dtype=cp.float64)
    cx, cy, c0 = (float(v) for v in cp.asnumpy(cp.linalg.solve(a, b)))
    plane = cx * xs[None, :] + cy * ys[:, None] + c0
    return z - plane.astype(cp.float32)


def _window(cp, img):
    h, w = img.shape
    wy = cp.hanning(h).astype(cp.float32)[:, None]
    wx = cp.hanning(w).astype(cp.float32)[None, :]
    return img * wy * wx


def compute_dft_shift_gpu(
    ref: np.ndarray,
    mov: np.ndarray,
    upsample: bool = True,
    subpixel: bool = True,
    apply_background_removal: bool = True,
):
    """FFT phase-correlation shift on the GPU.

    Returns a :class:`astrostack.registration.dft_correlation.DFTShiftResult`.
    """
    from astrostack.registration.dft_correlation import DFTShiftResult

    if not gpu_available():
        raise RuntimeError("GPU not available")

    cp = get_cupy()
    ref_f = _to_float_image(ref)
    mov_f = _to_float_image(mov)
    if ref_f.shape != mov_f.shape:
        raise ValueError(
            f"Image shapes must match for DFT correlation: {ref_f.shape} vs {mov_f.shape}"
        )

    r = cp.asarray(ref_f)
    m = cp.asarray(mov_f)
    if apply_background_removal:
        r = _remove_background_plane(cp, r)
        m = _remove_background_plane(cp, m)
    r = _window(cp, r)
    m = _window(cp, m)

    h, w = r.shape
    f_ref = cp.fft.rfft2(r)
    f_mov = cp.fft.rfft2(m)
    corr = cp.fft.irfft2(cp.conj(f_ref) * f_mov, s=(h, w))

    flat_idx = int(cp.asnumpy(cp.argmax(corr)))
    py, px = divmod(flat_idx, w)
    correlation_peak = float(corr[py, px])

    dx = px if px <= w // 2 else px - w
    dy = py if py <= h // 2 else py - h

    subpixel_dx = float(dx)
    subpixel_dy = float(dy)
    if subpixel:
        dy_off = None
        dx_off = None
        if 0 < py < h - 1:
            y0 = float(corr[py - 1, px])
            y1 = float(corr[py, px])
            y2 = float(corr[py + 1, px])
            denom = y0 - 2 * y1 + y2
            if denom != 0:
                dy_off = 0.5 * (y0 - y2) / denom
        if 0 < px < w - 1:
            x0 = float(corr[py, px - 1])
            x1 = float(corr[py, px])
            x2 = float(corr[py, px + 1])
            denom = x0 - 2 * x1 + x2
            if denom != 0:
                dx_off = 0.5 * (x0 - x2) / denom
        if dy_off is not None:
            subpixel_dy += float(np.clip(dy_off, -0.5, 0.5))
        if dx_off is not None:
            subpixel_dx += float(np.clip(dx_off, -0.5, 0.5))

    return DFTShiftResult(
        dx=float(dx),
        dy=float(dy),
        correlation_peak=correlation_peak,
        subpixel_dx=subpixel_dx,
        subpixel_dy=subpixel_dy,
        peak_grid=None,
    )


def translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate an image with bicubic interpolation (OpenCV, ~40x faster)."""
    import cv2

    img = np.asarray(img)
    h, w = img.shape[:2]
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    if img.ndim == 2:
        return cv2.warpAffine(
            img.astype(np.float32, copy=False),
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpAffine(
        img.astype(np.float32, copy=False),
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


__all__ = ["compute_dft_shift_gpu", "translate_image"]
