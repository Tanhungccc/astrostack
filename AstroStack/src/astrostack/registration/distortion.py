"""Distortion correction for optical field curvature.

Fits polynomial distortion models (barrel/pincushion) and applies
them to images using high-quality interpolation. Siril's approach
for correcting field distortions in wide-field telescopes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import ndimage


@dataclass
class DistortionModel:
    """2D polynomial distortion coefficients."""

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0  # tangential
    p2: float = 0.0  # tangential
    center_x: float = 0.0
    center_y: float = 0.0


def fit_distortion_model(
    ref_points: np.ndarray,
    distorted_points: np.ndarray,
    model_order: int = 2,
) -> DistortionModel:
    """Fit a polynomial distortion model from point correspondences.

    Parameters
    ----------
    ref_points : np.ndarray
        Reference (undistorted) points, shape (N, 2).
    distorted_points : np.ndarray
        Corresponding distorted points, shape (N, 2).
    model_order : int
        Polynomial order (1=linear, 2=quadratic radial distortion).

    Returns
    -------
    DistortionModel
        Fitted distortion coefficients.

    Notes
    -----
    Uses the Brown-Conrady model with radial (k1, k2) and tangential (p1, p2)
    components. The center is estimated as the mean of the reference points.
    """
    if len(ref_points) < 6:
        raise ValueError("Need at least 6 point correspondences to fit distortion.")

    ref_points = np.asarray(ref_points, dtype=np.float64)
    distorted_points = np.asarray(distorted_points, dtype=np.float64)

    # Center of distortion (use mean of reference points)
    center_x = np.mean(ref_points[:, 0])
    center_y = np.mean(ref_points[:, 1])

    # Normalize coordinates relative to center
    ref_norm = ref_points - [center_x, center_y]
    dist_norm = distorted_points - [center_x, center_y]

    # Compute radial distances
    r_ref = np.linalg.norm(ref_norm, axis=1)
    r_dist = np.linalg.norm(dist_norm, axis=1)

    # Displacement: distorted - reference
    dx = dist_norm[:, 0] - ref_norm[:, 0]
    dy = dist_norm[:, 1] - ref_norm[:, 1]

    # Build design matrix for radial distortion
    # dx = k1 * x * r^2 + k2 * x * r^4
    # dy = k1 * y * r^2 + k2 * y * r^4
    # plus tangential terms for higher fidelity

    x_ref = ref_norm[:, 0]
    y_ref = ref_norm[:, 1]
    r2 = r_ref ** 2
    r4 = r_ref ** 4

    if model_order >= 2:
        # Radial + tangential model
        A_x = np.column_stack([x_ref * r2, x_ref * r4, r2 + 2 * x_ref ** 2, 2 * x_ref * y_ref])
        A_y = np.column_stack([y_ref * r2, y_ref * r4, 2 * x_ref * y_ref, r2 + 2 * y_ref ** 2])
    else:
        # Simple radial model
        A_x = np.column_stack([x_ref * r2, x_ref * r4])
        A_y = np.column_stack([y_ref * r2, y_ref * r4])

    # Solve least-squares
    params_x, *_ = np.linalg.lstsq(A_x, dx, rcond=None)
    params_y, *_ = np.linalg.lstsq(A_y, dy, rcond=None)

    k1 = (params_x[0] + params_y[0]) / 2.0
    k2 = (params_x[1] + params_y[1]) / 2.0 if len(params_x) > 1 else 0.0
    p1 = params_y[2] if len(params_y) > 2 else 0.0
    p2 = params_x[3] if len(params_x) > 3 else 0.0

    return DistortionModel(
        k1=float(k1),
        k2=float(k2),
        p1=float(p1),
        p2=float(p2),
        center_x=float(center_x),
        center_y=float(center_y),
    )


def apply_distortion_correction(
    img: np.ndarray,
    model: DistortionModel,
    order: int = 3,
) -> np.ndarray:
    """Apply distortion correction to an image using a fitted model.

    Parameters
    ----------
    img : np.ndarray
        Input image (2D or 3D).
    model : DistortionModel
        Distortion coefficients.
    order : int
        Interpolation order (0=nearest, 1=linear, 3=cubic).

    Returns
    -------
    np.ndarray
        Corrected image (same shape and dtype as input).

    Notes
    -----
    Uses ``scipy.ndimage.map_coordinates`` for high-quality resampling.
    The distortion model is inverted to compute the backward mapping
    (from output to input coordinates).
    """
    img = np.asarray(img)
    h, w = img.shape[:2]

    # Create grid of output coordinates
    yy, xx = np.mgrid[0:h, 0:w]
    x_out = xx.astype(np.float64)
    y_out = yy.astype(np.float64)

    # Normalize relative to distortion center
    x_norm = x_out - model.center_x
    y_norm = y_out - model.center_y
    r2 = x_norm ** 2 + y_norm ** 2
    r4 = r2 ** 2

    # Apply inverse distortion to get input coordinates
    # For simplicity, we apply the forward model here and treat it as
    # the backward mapping (since correcting distortion means applying
    # the inverse). In practice, iterative refinement is better, but
    # this is a reasonable first-order approximation.

    radial_factor = 1.0 + model.k1 * r2 + model.k2 * r4
    x_distorted = x_norm * radial_factor + 2 * model.p1 * x_norm * y_norm + model.p2 * (r2 + 2 * x_norm ** 2)
    y_distorted = y_norm * radial_factor + model.p1 * (r2 + 2 * y_norm ** 2) + 2 * model.p2 * x_norm * y_norm

    x_in = x_distorted + model.center_x
    y_in = y_distorted + model.center_y

    # Resample using map_coordinates
    if img.ndim == 2:
        corrected = ndimage.map_coordinates(img, [y_in, x_in], order=order, mode='constant', cval=0.0)
    else:
        # Handle multi-channel images
        corrected = np.zeros_like(img)
        for c in range(img.shape[2]):
            corrected[..., c] = ndimage.map_coordinates(
                img[..., c], [y_in, x_in], order=order, mode='constant', cval=0.0
            )

    return corrected


def estimate_distortion_from_grid(
    grid_ref: np.ndarray,
    grid_detected: np.ndarray,
    grid_shape: Tuple[int, int],
) -> DistortionModel:
    """Estimate distortion from a calibration grid (e.g., checkerboard).

    Parameters
    ----------
    grid_ref : np.ndarray
        Ideal grid positions, shape (N, 2).
    grid_detected : np.ndarray
        Detected grid positions in the distorted image, shape (N, 2).
    grid_shape : Tuple[int, int]
        Grid dimensions (rows, cols) for validation.

    Returns
    -------
    DistortionModel
        Fitted distortion model.

    Notes
    -----
    This is useful when a known calibration target is available. For
    star-field images, use ``fit_distortion_model`` with matched stars.
    """
    expected_points = grid_shape[0] * grid_shape[1]
    if len(grid_ref) != expected_points or len(grid_detected) != expected_points:
        raise ValueError(
            f"Expected {expected_points} grid points for shape {grid_shape}, "
            f"got {len(grid_ref)} reference and {len(grid_detected)} detected."
        )

    return fit_distortion_model(grid_ref, grid_detected, model_order=2)


def apply_inverse_distortion(
    img: np.ndarray,
    model: DistortionModel,
    order: int = 3,
) -> np.ndarray:
    """Apply forward distortion (the inverse of correction).

    Useful for testing or for creating synthetic distorted images.

    Parameters
    ----------
    img : np.ndarray
        Undistorted input image.
    model : DistortionModel
        Distortion model to apply.
    order : int
        Interpolation order.

    Returns
    -------
    np.ndarray
        Distorted image.
    """
    img = np.asarray(img)
    h, w = img.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w]
    x_in = xx.astype(np.float64)
    y_in = yy.astype(np.float64)

    x_norm = x_in - model.center_x
    y_norm = y_in - model.center_y
    r2 = x_norm ** 2 + y_norm ** 2
    r4 = r2 ** 2

    # Forward distortion
    radial_factor = 1.0 + model.k1 * r2 + model.k2 * r4
    x_dist = x_norm * radial_factor + 2 * model.p1 * x_norm * y_norm + model.p2 * (r2 + 2 * x_norm ** 2)
    y_dist = y_norm * radial_factor + model.p1 * (r2 + 2 * y_norm ** 2) + 2 * model.p2 * x_norm * y_norm

    x_out = x_dist + model.center_x
    y_out = y_dist + model.center_y

    if img.ndim == 2:
        distorted = ndimage.map_coordinates(img, [y_out, x_out], order=order, mode='constant', cval=0.0)
    else:
        distorted = np.zeros_like(img)
        for c in range(img.shape[2]):
            distorted[..., c] = ndimage.map_coordinates(
                img[..., c], [y_out, x_out], order=order, mode='constant', cval=0.0
            )

    return distorted
