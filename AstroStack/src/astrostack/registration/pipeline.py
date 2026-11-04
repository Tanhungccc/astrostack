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

# Phase correlation (DFT) removed; star-based RANSAC is the only path.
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
    catalog_pixels: np.ndarray | None = None,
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

    # Auto-select method if requested.  Star/RANSAC is the safe default for
    # astro frames; DFT remains available only when explicitly selected or
    # when star detection/matching cannot produce a solution.
    if method == RegistrationMethod.AUTO:
        method = RegistrationMethod.STAR_BASED

    # Perform registration (star-based only; phase correlation removed)
    if method == RegistrationMethod.DFT:
        raise ValueError("DFT/phase registration removed; use star-based.")
    elif method == RegistrationMethod.STAR_BASED:
        result = _register_stars(
            ref, mov, downscale_for_estimation, return_matrix, use_gpu,
            catalog_pixels=catalog_pixels,
        )
    elif method == RegistrationMethod.HYBRID:
        # Star-based only; no DFT fallback.
        result = _register_stars(
            ref, mov, downscale_for_estimation, return_matrix, use_gpu,
            catalog_pixels=catalog_pixels,
        )
    else:
        raise ValueError(f"Unknown registration method: {method}")

    # (phase correlation removed)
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
    """Return the robust default registration method for astro frames."""
    return RegistrationMethod.STAR_BASED


def _register_stars(
    ref: np.ndarray,
    mov: np.ndarray,
    downscale: int = 1,
    return_matrix: bool = False,
    use_gpu: bool = False,
    catalog_pixels: np.ndarray | None = None,
) -> RegistrationResult:
    """Register using star detection and triangle matching.

    Two stages when ``downscale > 1``:
    1. Coarse estimate on downscaled frames (fast, tolerance a few px).
    2. Full-resolution refinement with a tight RANSAC threshold — the
       coarse matrix maps star coordinates back to full-res coordinates
       with up to ±downscale/2 px quantisation error, which would otherwise
       smear every star in the stack by a visible fraction of its diameter.
    """
    def _try(ds: int, ransac_threshold: float = 2.0):
        if ds > 1:
            r = ref[::ds, ::ds]
            m = mov[::ds, ::ds]
        else:
            r = ref
            m = mov
        r_stars = detect_stars(r)
        m_stars = detect_stars(m)
        if len(r_stars) < 3 or len(m_stars) < 3:
            return None
        r_tris = build_triangle_patterns(r_stars)
        m_tris = build_triangle_patterns(m_stars)
        if not r_tris or not m_tris:
            return None
        matches = match_triangles(r_tris, m_tris)
        if not matches:
            return None
        # RANSAC inlier floor. Kept at the original values: a 4-star field
        # has at most 4 unique pairs, and lowering the floor for sparse
        # fields let a wrong 5-pair fit through (rotation-gate regression).
        n_common = min(len(r_stars), len(m_stars))
        min_inliers = 4 if 8 <= n_common < 12 else 6
        matrix, confidence = compute_affine_transform(
            r_stars, m_stars, matches, min_inliers=min_inliers,
            ransac_threshold=ransac_threshold,
        )
        if matrix is None:
            return None
        # Scale back to full resolution
        if ds > 1:
            matrix = np.array(matrix, dtype=np.float64, copy=True)
            matrix[0, 2] *= ds
            matrix[1, 2] *= ds
        return matrix, confidence, ds, r_stars, m_stars, matches

    attempt = _try(downscale)
    if attempt is None and downscale > 1:
        attempt = _try(1)
    if attempt is None:
        # No phase-correlation fallback: star geometry is the only supported
        # deep-sky registration path.
        raise ValueError("Insufficient stars for triangle matching; registration failed.")

    matrix, confidence, used_ds, r_stars, m_stars, matches = attempt

    def _affine_support(mat, ref_s, mov_s, match_list, tol: float = 1.0) -> int:
        """Count matched star pairs consistent with ``mat`` at full res.

        Triangle matching on sparse fields is ambiguous — a repeating or
        aliased pattern can produce a self-consistent WRONG solution that
        beats the right one in a coarse stage (loose px tolerance).  The
        correct tiebreak is inlier SUPPORT, not agreement with the coarse
        guess (the old consistency gate vetoed the true solution).
        """
        stats = _affine_inlier_stats(mat, ref_s, mov_s, match_list, tol)
        return stats[0]

    def _affine_inlier_stats(mat, ref_s, mov_s, match_list, tol: float = 1.0):
        """Return (n_consistent_star_pairs, median_residual_px) for a matrix.

        ``n`` counts UNIQUE matched star pairs (deduplicated — triangle
        matches repeat the same pair across many triangles) whose
        transformed position lands within ``tol`` px of the reference star.
        A real transform (even with strong field rotation) is confirmed by
        MANY distinct stars at sub-pixel residual; a wrong correspondence
        is confirmed by few stars no matter how many triangles repeat them.
        """
        if mat is None:
            return -1, float("inf")
        m = np.asarray(mat, dtype=float)
        residuals: dict[tuple[int, int], float] = {}
        for match in match_list:
            ref_ids = match.ref_triangle.star_indices
            mov_ids = match.mov_triangle.star_indices
            for ri, mi in zip(ref_ids, mov_ids):
                mx = m[0, 0] * mov_s[mi].x + m[0, 1] * mov_s[mi].y + m[0, 2]
                my = m[1, 0] * mov_s[mi].x + m[1, 1] * mov_s[mi].y + m[1, 2]
                r = float(np.hypot(ref_s[ri].x - mx, ref_s[ri].y - my))
                key = (ri, mi)
                if key not in residuals or r < residuals[key]:
                    residuals[key] = r
        if not residuals:
            return 0, float("inf")
        inliers = sorted(r for r in residuals.values() if r <= tol)
        median = float(np.median(inliers)) if inliers else float("inf")
        return len(inliers), median

    # Full-resolution refinement: re-match at ds=1 with a tight inlier gate.
    # Each candidate is scored by its inlier support on both match sets;
    # the stronger solution wins, so a wrong coarse match cannot veto the
    # correct refined one.
    final_stars = (r_stars, m_stars, matches)
    if used_ds > 1:
        refine = _try(1, ransac_threshold=1.0)
        if refine is not None:
            r_matrix, r_conf, _, rr_stars, rm_stars, r_matches = refine
            sup_coarse = max(
                _affine_support(matrix, r_stars, m_stars, matches),
                _affine_support(matrix, rr_stars, rm_stars, r_matches),
            )
            sup_refine = max(
                _affine_support(r_matrix, r_stars, m_stars, matches),
                _affine_support(r_matrix, rr_stars, rm_stars, r_matches),
            )
            if sup_refine >= sup_coarse and sup_refine > 0:
                matrix, confidence, used_ds = r_matrix, r_conf, 1
                final_stars = (rr_stars, rm_stars, r_matches)
    # Sanity-check the transform; if implausible, fall back to DFT (which
    # the caller will reject rather than corrupting the stack).
    m = np.asarray(matrix, dtype=float)
    if m.shape == (3, 3):
        linear = m[:2, :2]
        rot = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
        scale = float(np.sqrt(max(np.linalg.det(linear), 0.0)))
        dx, dy = float(m[0, 2]), float(m[1, 2])
        h, w = ref.shape[:2]
        if (abs(rot) > 45.0 or scale < 0.7 or scale > 1.3
                or abs(dx) > 0.8 * w or abs(dy) > 0.8 * h
                or confidence < 0.05):
            raise ValueError("Implausible star transform; registration failed.")

    catalog_info = {}
    if catalog_pixels is not None:
        from .star_alignment import refine_with_catalog

        catalog_refine = refine_with_catalog(
            matrix, final_stars[0], final_stars[1], catalog_pixels
        )
        if catalog_refine is not None:
            candidate, info = catalog_refine
            if info["catalog_median_residual_px"] <= 1.5:
                matrix = candidate
                catalog_info = info

    # Apply transformation to full-resolution image
    registered = _apply_affine(mov, matrix)

    # Consensus stats for downstream plausibility gates: a REAL transform
    # (even with strong field rotation) is confirmed by many matched star
    # pairs at sub-pixel residual; a wrong correspondence is confirmed by
    # few pairs with scattered residuals.
    n_inliers, median_residual = _affine_inlier_stats(
        matrix, *final_stars, tol=1.0
    )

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
        metadata={
            "n_inliers": int(n_inliers),
            "median_residual_px": (
                float(median_residual) if np.isfinite(median_residual) else None
            ),
            **catalog_info,
        },
    )

def _translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate image by (dx, dy) pixels using Lanczos-4 interpolation.

    ``dx, dy`` is the *correction* (negated measured shift): content moves by
    ``+(dx, dy)``, matching :func:`_apply_affine` and Siril's resampling.
    """
    try:
        from astrostack.gpu.registration_gpu import translate_image as _fast_translate

        # Same convention: pass the correction straight through (no second
        # negation here — the only negation is in _register_dft, A1).
        return _fast_translate(img, dx, dy)
    except Exception:
        pass
    img = np.asarray(img)
    h, w = img.shape[:2]
    # Lanczos-4 via OpenCV for sharper sub-pixel translation
    try:
        import cv2

        # Same convention as the GPU helper: the correction moves content by
        # +(dx, dy), so warpAffine gets the matrix unchanged.
        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)
        if img.ndim == 2:
            return cv2.warpAffine(
                img.astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            out[..., c] = cv2.warpAffine(
                img[..., c].astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        return out.astype(img.dtype if img.dtype != np.float32 else np.float32)
    except Exception:
        pass
    yy, xx = np.mgrid[0:h, 0:w]
    # Backward resampling consistent with the cv2 branch: the correction
    # moves content by +(dx, dy).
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

    ``matrix`` is the measured registration mapping ``x_mov = L·x_ref + t``.
    cv2/scipy warps map OUTPUT→INPUT coordinates, so the warp matrix is the
    inverse of the content transform: ``M = [L | t]`` gives content motion
    ``−t`` (matching :func:`_translate_image`) and rotation ``−θ`` for
    ``L = R(θ)``.

    Real-data bug fixed here (NGC 7293 chain): the old code used
    ``[L⁻¹ | L⁻¹·t]`` — with near-unity scale the translation looked
    correct, but the rotation was applied in the WRONG direction, leaving
    a 2×θ residual that smeared stars far from the field centre into
    diagonal trails (residual/true ratio measured at 2.03).
    """
    from scipy.ndimage import affine_transform

    img = np.asarray(img)
    h, w = img.shape[:2]

    linear = matrix[:2, :2]
    translation = matrix[:2, 2]

    # Guard against degenerate linear parts.
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) < 0.1:
        return _translate_image(img, translation[0], translation[1])

    # Try Lanczos-4 via OpenCV for sharper results (Siril-grade interpolation)
    try:
        import cv2

        M = np.hstack([linear, translation[:, None]]).astype(np.float64)
        if img.ndim == 2:
            return cv2.warpAffine(
                np.asarray(img, dtype=np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ).astype(np.asarray(img).dtype if np.asarray(img).dtype != np.float32 else np.float32)
        out = np.zeros_like(img, dtype=np.float32)
        arr = np.asarray(img)
        for c in range(arr.shape[2]):
            out[..., c] = cv2.warpAffine(
                arr[..., c].astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        return out.astype(arr.dtype if arr.dtype != np.float32 else np.float32)
    except Exception:
        pass

    if img.ndim == 2:
        return affine_transform(img, linear, offset=translation, order=3, mode='constant', cval=0.0)
    else:
        result = np.zeros_like(img)
        for c in range(img.shape[2]):
            result[..., c] = affine_transform(
                img[..., c], linear, offset=translation, order=3, mode='constant', cval=0.0
            )
        return result
