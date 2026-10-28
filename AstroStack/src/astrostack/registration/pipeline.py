"""Main registration pipeline combining DFT and star-based methods.

Auto-selects algorithm based on image characteristics and combines
estimates for robustness. Applies transformation to full-resolution
imagery with proper handling of coordinate spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from .dft_correlation import compute_dft_shift, DFTShiftResult
from .star_alignment import (
    detect_stars,
    build_triangle_patterns,
    match_triangles,
    compute_affine_transform,
)
from .distortion import DistortionModel, apply_distortion_correction


class RegistrationMethod(str, Enum):
    """Available registration algorithms."""

    DFT = "dft"
    STAR_BASED = "star"
    HYBRID = "hybrid"
    AUTO = "auto"


@dataclass
class RegistrationResult:
    """Result of image registration."""

    registered_image: np.ndarray
    translation: Tuple[float, float]
    transform_matrix: Optional[np.ndarray] = None
    correlation_peak: float = 1.0
    confidence: float = 1.0
    method: RegistrationMethod = RegistrationMethod.DFT
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def register_images(
    ref: np.ndarray,
    mov: np.ndarray,
    method: RegistrationMethod | str = RegistrationMethod.AUTO,
    apply_distortion: bool = False,
    distortion_model: Optional[DistortionModel] = None,
    downscale_for_estimation: int = 1,
    return_matrix: bool = False,
    use_gpu: bool = False,
) -> RegistrationResult:
    """Register a moving image onto a reference image.

    Parameters
    ----------
    ref : np.ndarray
        Reference image (2D or 3D).
    mov : np.ndarray
        Moving image to align (same shape as ref).
    method : RegistrationMethod or str
        "dft" for FFT cross-correlation, "star" for triangle matching,
        or "hybrid" to use star-based if sufficient stars detected, else DFT.
        "auto" (default) auto-selects based on image complexity.
    apply_distortion : bool
        If True and distortion_model is provided, correct distortion.
    distortion_model : DistortionModel, optional
        Distortion model to apply (requires apply_distortion=True).
    downscale_for_estimation : int
        Downscale factor for initial alignment estimation (speeds up star detection).
    return_matrix : bool
        If True, include the full 3x3 transformation matrix in result.
    use_gpu : bool
        Use GPU acceleration if available (DFT via cuFFT).

    Returns
    -------
    RegistrationResult
        Registered image plus alignment metadata.
    """
    if isinstance(method, str):
        method = RegistrationMethod(method)

    ref = np.asarray(ref)
    mov = np.asarray(mov)

    if ref.shape != mov.shape:
        raise ValueError(f"Images must have identical shapes: {ref.shape} vs {mov.shape}")

    # Apply distortion correction if requested
    if apply_distortion and distortion_model is not None:
        mov = apply_distortion_correction(mov, distortion_model)

    # Auto-select method if requested
    if method == RegistrationMethod.AUTO:
        method = _select_registration_method(ref)

    # Perform registration
    if method == RegistrationMethod.DFT:
        result = _register_dft(ref, mov, return_matrix, use_gpu)
    elif method == RegistrationMethod.STAR_BASED:
        result = _register_stars(ref, mov, downscale_for_estimation, return_matrix, use_gpu)
    elif method == RegistrationMethod.HYBRID:
        # Try star-based first; fall back to DFT if it fails
        try:
            result = _register_stars(ref, mov, downscale_for_estimation, return_matrix, use_gpu)
            if result.confidence < 0.7:
                result = _register_dft(ref, mov, return_matrix, use_gpu)
        except Exception:
            result = _register_dft(ref, mov, return_matrix, use_gpu)
    else:
        raise ValueError(f"Unknown registration method: {method}")

    result.method = method
    return result


def register_image_list(
    images: list,
    ref_index: int = 0,
    method: str = "auto",
    progress_callback=None,
    use_gpu: bool = False,
):
    """Register a list of images to a reference image.
    
    Parameters
    ----------
    images : list
        List of numpy arrays
    ref_index : int
        Index of reference image
    method : str
        Registration method ("dft", "star", "auto", "hybrid")
    progress_callback : callable, optional
        Progress callback function
    use_gpu : bool
        Use GPU acceleration if available
        
    Returns
    -------
    tuple
        (registered_images, translations)
    """
    if len(images) < 1:
        raise ValueError("Need at least 1 image")
    
    ref = images[ref_index]
    registered = [ref.copy()]  # Reference stays as-is
    translations = [(0.0, 0.0)]
    
    for i, mov in enumerate(images):
        if i == ref_index:
            continue
        
        if progress_callback:
            progress_callback(f"Registration {i+1}/{len(images)}", i / len(images))
        
        try:
            result = register_images(
                ref, mov, 
                method=method,
                return_matrix=False,
                use_gpu=use_gpu
            )
            registered.append(result.registered_image)
            translations.append(result.translation)
        except Exception as e:
            import logging
            logging.warning(f"Registration failed for frame {i}: {e}")
            # Keep original image and record zero translation on failure
            registered.append(mov)
            translations.append((0.0, 0.0))
    
    return registered, translations


def _select_registration_method(img: np.ndarray) -> RegistrationMethod:
    """Auto-select registration method based on image characteristics."""
    # For large shifts or complex scenes: star-based
    # For small shifts or uniform scenes: DFT
    img_f = np.asarray(img, dtype=np.float64)
    if img_f.ndim == 3:
        img_f = img_f.mean(axis=2)

    # Measure image complexity (std of Laplacian)
    laplacian = ndimage.laplace(img_f)
    complexity = np.std(laplacian)

    # If high complexity, use star-based for better handling of rotation/scale
    if complexity > 1000:
        return RegistrationMethod.STAR_BASED
    return RegistrationMethod.DFT


def _register_dft(
    ref: np.ndarray,
    mov: np.ndarray,
    return_matrix: bool = False,
    use_gpu: bool = False,
) -> RegistrationResult:
    """Register using DFT cross-correlation."""
    dft_result = compute_dft_shift(ref, mov, use_gpu=use_gpu)

    # compute_dft_shift returns the shift OF the moving frame; the correction
    # to apply is its negation.
    dx = -float(dft_result.subpixel_dx)
    dy = -float(dft_result.subpixel_dy)

    # Apply translation to moving image
    registered = _translate_image(mov, dx, dy)

    matrix = None
    if return_matrix:
        # Build 3x3 translation matrix
        matrix = np.array(
            [
                [1, 0, dx],
                [0, 1, dy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

    return RegistrationResult(
        registered_image=registered,
        translation=(dx, dy),
        transform_matrix=matrix,
        correlation_peak=dft_result.correlation_peak,
        confidence=float(np.clip(dft_result.correlation_peak, 0.0, 1.0)),
        method=RegistrationMethod.DFT,
    )


def _register_stars(
    ref: np.ndarray,
    mov: np.ndarray,
    downscale: int = 1,
    return_matrix: bool = False,
    use_gpu: bool = False,
) -> RegistrationResult:
    """Register using star detection and triangle matching."""
    # Downscale for faster star detection
    if downscale > 1:
        ref_ds = ref[::downscale, ::downscale]
        mov_ds = mov[::downscale, ::downscale]
    else:
        ref_ds = ref
        mov_ds = mov

    # Detect stars
    ref_stars = detect_stars(ref_ds)
    mov_stars = detect_stars(mov_ds)

    if len(ref_stars) < 3 or len(mov_stars) < 3:
        # Fallback to DFT if insufficient stars
        return _register_dft(ref, mov, return_matrix)

    # Build and match triangle patterns
    ref_triangles = build_triangle_patterns(ref_stars)
    mov_triangles = build_triangle_patterns(mov_stars)

    if not ref_triangles or not mov_triangles:
        return _register_dft(ref, mov, return_matrix)

    matches = match_triangles(ref_triangles, mov_triangles)

    if not matches:
        return _register_dft(ref, mov, return_matrix)

    # Compute affine transform
    matrix, confidence = compute_affine_transform(ref_stars, mov_stars, matches)

    if matrix is None:
        return _register_dft(ref, mov, return_matrix)

    # Scale matrix back to full resolution if we downscaled
    if downscale > 1:
        # Adjust translation components
        matrix[0, 2] *= downscale
        matrix[1, 2] *= downscale

    # Apply transformation to full-resolution image
    registered = _apply_affine(mov, matrix)

    # Extract translation from matrix
    translation = (float(matrix[0, 2]), float(matrix[1, 2]))

    if not return_matrix:
        matrix = None

    return RegistrationResult(
        registered_image=registered,
        translation=translation,
        transform_matrix=matrix,
        correlation_peak=1.0,
        confidence=confidence,
        method=RegistrationMethod.STAR_BASED,
    )


def _translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate image by (dx, dy) pixels using interpolation."""
    try:
        from astrostack.gpu.registration_gpu import translate_image as _fast_translate

        return _fast_translate(img, dx, dy)
    except Exception:
        pass
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]

    # Map output coordinates back to input space
    x_in = xx.astype(np.float64) - dx
    y_in = yy.astype(np.float64) - dy

    if img.ndim == 2:
        return ndimage.map_coordinates(img, [y_in, x_in], order=3, mode='constant', cval=0.0)
    else:
        result = np.zeros_like(img)
        for c in range(img.shape[2]):
            result[..., c] = ndimage.map_coordinates(img[..., c], [y_in, x_in], order=3, mode='constant', cval=0.0)
        return result


def _apply_affine(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply 3x3 affine transformation to an image.

    The matrix maps output coordinates back to input coordinates.
    """
    from scipy.ndimage import affine_transform

    img = np.asarray(img)
    h, w = img.shape[:2]

    # Extract the 2x2 linear part and translation
    linear = matrix[:2, :2]
    translation = matrix[:2, 2]

    # Compute inverse for the backward mapping
    try:
        linear_inv = np.linalg.inv(linear)
    except np.linalg.LinAlgError:
        # Singular matrix, fall back to simple translation
        return _translate_image(img, translation[0], translation[1])

    # Apply affine_transform with the inverse matrix
    # affine_transform expects the output-to-input mapping
    matrix_inv = np.vstack([np.hstack([linear_inv, -linear_inv @ translation[:, None]]), [[0, 0, 1]]])

    if img.ndim == 2:
        return affine_transform(img, linear_inv, offset=-linear_inv @ translation, order=3, mode='constant', cval=0.0)
    else:
        result = np.zeros_like(img)
        for c in range(img.shape[2]):
            result[..., c] = affine_transform(
                img[..., c], linear_inv, offset=-linear_inv @ translation, order=3, mode='constant', cval=0.0
            )
        return result
