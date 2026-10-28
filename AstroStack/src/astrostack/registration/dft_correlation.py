"""DFT-based cross-correlation registration.

Translation-only registration using FFT phase correlation with
parabolic sub-pixel refinement, following the approach used in
Siril's registration.c for small-shift alignment.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class DFTShiftResult:
    """Result of a DFT cross-correlation alignment."""

    dx: float
    dy: float
    correlation_peak: float
    subpixel_dx: float
    subpixel_dy: float
    peak_grid: np.ndarray | None = None  # retained optionally for debugging

    @property
    def peak(self) -> float:
        return self.correlation_peak


def _to_float_image(img: np.ndarray) -> np.ndarray:
    """Convert image to float32 2D array in a normalized range."""
    img = np.asarray(img)
    if img.ndim == 3:
        # Luminance collapse for RGB input
        img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    img = img.astype(np.float64, copy=False)
    return img


def _remove_background_plane(img: np.ndarray) -> np.ndarray:
    """Subtract a fitted background plane to reduce low-frequency dominance."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(h * w)])
    coeffs, *_ = np.linalg.lstsq(A.astype(np.float32), img.ravel().astype(np.float32), rcond=None)
    plane = (A @ coeffs).reshape(h, w)
    return img - plane


def _window(img: np.ndarray) -> np.ndarray:
    """Apply a Hann window to suppress edge discontinuities."""
    h, w = img.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    return img * wy * wx


def compute_dft_shift(
    ref: np.ndarray,
    mov: np.ndarray,
    upsample: bool = True,
    subpixel: bool = True,
    apply_background_removal: bool = True,
    use_gpu: bool = False,
) -> DFTShiftResult:
    """Compute translation between two images using FFT cross-correlation.

    Parameters
    ----------
    ref : np.ndarray
        Reference image.
    mov : np.ndarray
        Moving image to align onto ``ref``.
    upsample : bool
        Reserved for future Fourier upsampling; currently ignored.
    subpixel : bool
        If True, refine the integer peak with a parabolic fit.
    apply_background_removal : bool
        Subtract a fitted background plane before correlation.
    use_gpu : bool
        Use GPU acceleration (cuFFT) if available.

    Returns
    -------
    DFTShiftResult
        Integer and sub-pixel displacements (dx, dy) that should be applied
        to ``mov`` to align it with ``ref``, plus the correlation peak value.

    Notes
    -----
    The images must have identical shapes. FFTs are computed with
    ``numpy.fft.rfft2`` on the mean-subtracted, windowed luminance.
    GPU path uses cuFFT with Hann windowing and parallel peak search.
    """
    ref = _to_float_image(ref)
    mov = _to_float_image(mov)

    if ref.shape != mov.shape:
        raise ValueError(
            f"Image shapes must match for DFT correlation: {ref.shape} vs {mov.shape}"
        )

    # Try GPU path if requested
    if use_gpu:
        try:
            import astrostack_native
            if astrostack_native.has_cuda():
                # Prepare images for GPU (apply background removal + window)
                ref_prep = ref.copy()
                mov_prep = mov.copy()
                
                if apply_background_removal:
                    ref_prep = _remove_background_plane(ref_prep)
                    mov_prep = _remove_background_plane(mov_prep)
                
                ref_prep = _window(ref_prep)
                mov_prep = _window(mov_prep)
                
                # Call GPU FFT registration kernel
                result_dict = astrostack_native.cuda_compute_dft_shift(
                    ref_prep.astype(np.float32),
                    mov_prep.astype(np.float32)
                )
                
                return DFTShiftResult(
                    dx=result_dict['dx'],
                    dy=result_dict['dy'],
                    correlation_peak=result_dict['correlation_peak'],
                    subpixel_dx=result_dict['subpixel_dx'],
                    subpixel_dy=result_dict['subpixel_dy'],
                    peak_grid=None
                )
        except Exception as e:
            # No native CUDA build: try the CuPy (cuFFT) implementation
            try:
                from astrostack.gpu.registration_gpu import compute_dft_shift_gpu

                return compute_dft_shift_gpu(
                    ref,
                    mov,
                    upsample=upsample,
                    subpixel=subpixel,
                    apply_background_removal=apply_background_removal,
                )
            except Exception as gpu_exc:
                import warnings
                warnings.warn(
                    f"GPU DFT registration failed, falling back to CPU: {gpu_exc}"
                )
    
    # CPU path
    if apply_background_removal:
        ref = _remove_background_plane(ref)
        mov = _remove_background_plane(mov)

    ref = _window(ref)
    mov = _window(mov)

    # FFT cross-correlation: IFFT( conj(F_ref) * F_mov )
    F_ref = np.fft.rfft2(ref)
    F_mov = np.fft.rfft2(mov)
    corr = np.fft.irfft2(np.conj(F_ref) * F_mov, s=ref.shape)

    # Peak gives integer translation. Because irfft2 output wraps, the peak
    # at index (py, px) corresponds to displacement (dx, dy) such that
    # dx = px if px <= w/2 else px - w, similarly for dy.
    h, w = ref.shape
    peak_idx = np.unravel_index(np.argmax(corr), corr.shape)
    py, px = peak_idx
    correlation_peak = float(corr[py, px])

    dx = px if px <= w // 2 else px - w
    dy = py if py <= h // 2 else py - h

    subpixel_dx = float(dx)
    subpixel_dy = float(dy)

    if subpixel:
        sx, sy = _parabolic_refine(corr, py, px)
        if sx is not None:
            subpixel_dx += sx
        if sy is not None:
            subpixel_dy += sy

    return DFTShiftResult(
        dx=float(dx),
        dy=float(dy),
        correlation_peak=correlation_peak,
        subpixel_dx=subpixel_dx,
        subpixel_dy=subpixel_dy,
        peak_grid=None,
    )


def _parabolic_refine(corr: np.ndarray, py: int, px: int):
    """Refine peak location with a 1D parabola fit along each axis.

    Returns (dx_off, dy_off), each a float offset in [-0.5, 0.5], or None
    when the peak lies on the array boundary so no neighbours exist.
    """
    h, w = corr.shape
    dy_off = None
    dx_off = None

    # Vertical refinement
    if 0 < py < h - 1:
        y0, y1, y2 = corr[py - 1, px], corr[py, px], corr[py + 1, px]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            dy_off = 0.5 * (y0 - y2) / denom

    # Horizontal refinement
    if 0 < px < w - 1:
        x0, x1, x2 = corr[py, px - 1], corr[py, px], corr[py, px + 1]
        denom = (x0 - 2 * x1 + x2)
        if denom != 0:
            dx_off = 0.5 * (x0 - x2) / denom

    # Clamp to a sane sub-pixel range
    if dy_off is not None:
        dy_off = float(np.clip(dy_off, -0.5, 0.5))
    if dx_off is not None:
        dx_off = float(np.clip(dx_off, -0.5, 0.5))

    return dx_off, dy_off


def cross_correlate_freq_domain(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """Return the raw frequency-domain cross-correlation surface.

    Exposed for testing and for pipelines that want to inspect the
    correlation surface directly (e.g. peak quality metrics).
    """
    ref = _to_float_image(ref)
    mov = _to_float_image(mov)
    F_ref = np.fft.rfft2(_window(_remove_background_plane(ref)))
    F_mov = np.fft.rfft2(_window(_remove_background_plane(mov)))
    return np.fft.irfft2(np.conj(F_ref) * F_mov, s=ref.shape)
