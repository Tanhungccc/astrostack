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




def translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate an image by (dx, dy) pixels, applying the stacking correction.

Convention (Siril ``shift_methods.c`` backward resampling): the correction
``(dx, dy)`` moves content by ``+(dx, dy)`` — it is already the negated
measured shift (``_register_dft`` negates ``compute_dft_shift`` exactly
once).  OpenCV's ``warpAffine`` takes this matrix directly, so this helper
must not negate again (A1: the double negation moved every integrated
frame by 2x the offset).
"""
    import cv2

    img = np.asarray(img)
    h, w = img.shape[:2]
    # The correction moves content by +(dx, dy); warpAffine takes it directly.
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


def phase_translation_batch(
    reference: np.ndarray,
    moving: Sequence[np.ndarray],
) -> list[tuple[float, float, float]]:
    """Estimate translations for a bounded batch using cuFFT."""
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()
    from cupyx.scipy import ndimage as cp_ndimage

    def prepare(values):
        image = cp.asarray(values, dtype=cp.float32)
        finite = cp.isfinite(image)
        med = cp.nanmedian(cp.where(finite, image, cp.nan), axis=(-2, -1))
        image = cp.where(finite, image, med[..., None, None])
        smooth = cp_ndimage.gaussian_filter(image, sigma=(0, 3.0, 3.0))
        highpass = image - smooth
        lower = cp.percentile(highpass, 0.5, axis=(-2, -1), keepdims=True)
        upper = cp.percentile(highpass, 99.5, axis=(-2, -1), keepdims=True)
        highpass = cp.clip(highpass, lower, upper)
        highpass -= cp.mean(highpass, axis=(-2, -1), keepdims=True)
        return highpass

    reference_gpu = prepare(np.asarray(reference)[None, ...])[0]
    moving_gpu = prepare(np.stack(moving, axis=0))
    reference_fft = cp.fft.rfft2(reference_gpu)
    moving_fft = cp.fft.rfft2(moving_gpu, axes=(-2, -1))
    spectra = cp.conj(reference_fft)[None, ...] * moving_fft
    magnitude = cp.abs(spectra)
    spectra = cp.where(magnitude > 0, spectra / cp.maximum(magnitude, 1e-12), 0)
    surfaces = cp.fft.irfft2(spectra, s=reference_gpu.shape, axes=(-2, -1))
    batch, height, width = surfaces.shape
    flat = surfaces.reshape(batch, -1)
    indices = cp.argmax(flat, axis=1)
    peaks = cp.take_along_axis(flat, indices[:, None], axis=1)[:, 0]
    means = cp.mean(flat, axis=1)
    spreads = cp.std(flat, axis=1)
    rows = indices // width
    columns = indices % width
    values = cp.asnumpy(
        cp.stack((rows, columns, peaks, means, spreads), axis=1)
    )
    result = []
    for index, (row, column, peak, mean, spread) in enumerate(values):
        x = int(column) % width
        y = int(row) % height
        left = float(surfaces[index, y, (x - 1) % width].item())
        centre = float(surfaces[index, y, x].item())
        right = float(surfaces[index, y, (x + 1) % width].item())
        up = float(surfaces[index, (y - 1) % height, x].item())
        down = float(surfaces[index, (y + 1) % height, x].item())
        # Guard the parabolic refinement against non-finite neighbours (the
        # CPU _phase_shift path raises in this case).  Fall back to the integer
        # peak when the refinement denominator is zero or non-finite.
        denom_x = left - 2.0 * centre + right
        denom_y = up - 2.0 * centre + down
        if not np.isfinite((left, centre, right, up, down, denom_x, denom_y)).all():
            dx = float(x)
            dy = float(y)
        else:
            dx = (x + 0.5 * (left - right) / denom_x) if denom_x != 0 else float(x)
            dy = (y + 0.5 * (up - down) / denom_y) if denom_y != 0 else float(y)
        dx = (dx + width / 2) % width - width / 2
        dy = (dy + height / 2) % height - height / 2
        if not np.isfinite((dx, dy)).all():
            dx = 0.0
            dy = 0.0
        # Response mirrors the CPU gate: a non-finite or non-positive peak
        # gives zero confidence instead of NaN.
        try:
            response = float((peak - mean) / max(float(spread), 1e-12))
        except (TypeError, ValueError, ZeroDivisionError):
            response = 0.0
        if not np.isfinite(response) or response <= 0:
            response = 0.0
        result.append((float(dx), float(dy), response))
    return result


__all__ = ["translate_image", "phase_translation_batch"]
