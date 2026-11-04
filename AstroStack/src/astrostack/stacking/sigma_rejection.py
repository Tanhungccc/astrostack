"""Per-pixel sigma-clipping rejection for image stacking."""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
import warnings

from astrostack.algorithms.statistics import Statistics


@dataclass
class RejectionResult:
    """Result of sigma rejection operation."""
    stacked_image: np.ndarray
    rejection_map: np.ndarray  # Count of rejected frames per pixel
    rejected_mask: np.ndarray  # Boolean mask of rejected pixels
    statistics: dict  # Rejection statistics


class SigmaRejection:
    """
    Per-pixel sigma-clipping rejection.
    
    For each pixel, compute median and MAD, then reject frames
    that deviate more than N sigma from the median.
    Accumulate and return only accepted frames.
    """
    
    def __init__(self, sigma_threshold: float = 4.0, use_native: bool = True):
        """
        Initialize sigma rejection.
        
        Args:
            sigma_threshold: Number of sigma to reject (3.0-6.0 typical)
            use_native: Try to use native C implementation
        """
        if not 2.0 <= sigma_threshold <= 8.0:
            raise ValueError(f"sigma_threshold must be 2.0-8.0, got {sigma_threshold}")
        
        self.sigma_threshold = sigma_threshold
        self.stats = Statistics(use_native=use_native)
    
    def reject_frames(
        self,
        frames: np.ndarray,
        axis: int = 0
    ) -> RejectionResult:
        """
        Perform per-pixel sigma rejection on a stack of frames.
        
        Args:
            frames: Shape (N, H, W) or (H, W, N) - stack of images
            axis: Axis along which frames are stacked
            
        Returns:
            RejectionResult with stacked image, rejection map, and statistics
        """
        frames = np.asarray(frames, dtype=np.float32)
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        # Normalize axis
        if axis < 0:
            axis = frames.ndim + axis
        if not 0 <= axis < frames.ndim:
            raise ValueError(f"Axis {axis} out of range for {frames.ndim}D array")
        
        # Move frame axis to front if needed
        if axis != 0:
            frames = np.moveaxis(frames, axis, 0)
        
        n_frames, height, width = frames.shape
        
        if n_frames < 3:
            raise ValueError(f"Need at least 3 frames, got {n_frames}")
        
        # Initialize output arrays
        stacked = np.zeros((height, width), dtype=np.float32)
        rejection_map = np.zeros((height, width), dtype=np.int32)
        accepted_count = np.zeros((height, width), dtype=np.int32)
        
        # Process each pixel
        for y in range(height):
            for x in range(width):
                pixel_values = frames[:, y, x]
                
                # Skip if any are NaN
                if not np.isfinite(pixel_values).all():
                    valid = np.isfinite(pixel_values)
                    if valid.sum() == 0:
                        stacked[y, x] = np.nan
                        rejection_map[y, x] = n_frames
                        continue
                    pixel_values = pixel_values[valid]
                else:
                    valid = np.ones(n_frames, dtype=bool)
                
                # Compute median and MAD
                median = np.median(pixel_values)
                mad = self.stats.compute_mad(pixel_values, median)
                
                if mad < np.finfo(np.float32).eps:
                    # No variation - all values same or nearly same
                    stacked[y, x] = median
                    accepted_count[y, x] = len(pixel_values)
                    continue
                
                # Sigma in units of MAD (MAD ≈ 0.6745 * sigma for normal distribution)
                sigma = mad
                threshold = self.sigma_threshold * sigma
                
                # Identify outliers
                deviations = np.abs(pixel_values - median)
                mask = deviations <= threshold
                
                # Track rejections
                rejection_map[y, x] = (~mask).sum()
                
                if mask.sum() == 0:
                    # All values rejected - use median anyway
                    stacked[y, x] = median
                    accepted_count[y, x] = 1
                else:
                    # Average accepted values
                    stacked[y, x] = np.mean(pixel_values[mask])
                    accepted_count[y, x] = mask.sum()
        
        # Compute statistics
        rejected_total = rejection_map.sum()
        total_pixels = height * width
        
        stats = {
            'n_frames': n_frames,
            'n_pixels': total_pixels,
            'rejected_frames_total': int(rejected_total),
            'rejected_frames_per_pixel_mean': float(rejection_map.mean()),
            'rejected_frames_per_pixel_max': int(rejection_map.max()),
            'avg_accepted_per_pixel': float(accepted_count.mean()),
            'sigma_threshold': self.sigma_threshold,
        }
        
        # Rejection map shows outliers (True where rejected)
        rejected_mask = rejection_map > 0
        
        return RejectionResult(
            stacked_image=stacked,
            rejection_map=rejection_map,
            rejected_mask=rejected_mask,
            statistics=stats
        )
    
    def reject_frames_vectorized(
        self,
        frames: np.ndarray,
        axis: int = 0
    ) -> RejectionResult:
        """
        Vectorized per-pixel sigma rejection (faster on modern hardware).
        
        Args:
            frames: Shape (N, H, W) - stack of images
            axis: Axis along which frames are stacked
            
        Returns:
            RejectionResult with stacked image, rejection map, and statistics
        """
        frames = np.asarray(frames, dtype=np.float32)
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        # Move frame axis to front
        if axis != 0:
            frames = np.moveaxis(frames, axis, 0)
        
        n_frames, height, width = frames.shape
        
        if n_frames < 3:
            raise ValueError(f"Need at least 3 frames, got {n_frames}")
        
        # NaN-aware median/MAD: a single NaN frame must not taint the whole
        # pixel (parity with the per-pixel loop path).
        finite = np.isfinite(frames)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(invalid="ignore", all="ignore"):
                median = np.nanmedian(frames, axis=0)  # Shape: (H, W)
                deviations = np.abs(frames - median[np.newaxis, :, :])
                deviations = np.where(finite, deviations, np.nan)
                raw_mad = np.nanmedian(deviations, axis=0)  # Shape: (H, W)
        # MAD normalised to the sigma scale (MAD * 1.4826 == MAD / 0.6745).
        sigma_map = raw_mad / 0.6745
        threshold_map = self.sigma_threshold * sigma_map

        # No-variation pixels (MAD ~ 0): accept every finite frame, matching
        # the loop path which short-circuits when mad < eps.
        no_variation = raw_mad < np.finfo(np.float32).eps

        with np.errstate(invalid="ignore", all="ignore"):
            outlier_mask = finite & (
                deviations > threshold_map[np.newaxis, :, :]
            )
        # Collapse outliers on no-variation pixels.
        outlier_mask = outlier_mask & ~no_variation[np.newaxis, :, :]
        rejection_map = outlier_mask.sum(axis=0).astype(np.int32)
        # All-NaN pixels: mirror the loop path (rejection_map = n_frames).
        all_nan_pixel = ~finite.any(axis=0)
        rejection_map = np.where(all_nan_pixel, n_frames, rejection_map).astype(np.int32)

        accepted_mask = finite & ~outlier_mask

        masked_frames = np.where(accepted_mask, frames, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stacked = np.nanmean(masked_frames, axis=0)

        all_rejected = accepted_mask.sum(axis=0) == 0
        stacked[all_rejected] = median[all_rejected]
        
        # Compute statistics
        rejected_total = rejection_map.sum()
        total_pixels = height * width
        accepted_count = accepted_mask.sum(axis=0).astype(np.float32)
        
        stats = {
            'n_frames': n_frames,
            'n_pixels': total_pixels,
            'rejected_frames_total': int(rejected_total),
            'rejected_frames_per_pixel_mean': float(rejection_map.mean()),
            'rejected_frames_per_pixel_max': int(rejection_map.max()),
            'avg_accepted_per_pixel': float(np.nanmean(accepted_count)),
            'sigma_threshold': self.sigma_threshold,
        }
        
        rejected_mask = rejection_map > 0
        
        return RejectionResult(
            stacked_image=stacked,
            rejection_map=rejection_map,
            rejected_mask=rejected_mask,
            statistics=stats
        )


def sigma_reject(
    frames: np.ndarray,
    sigma_threshold: float = 4.0,
    axis: int = 0,
    use_vectorized: bool = True,
    use_gpu: bool = False
) -> RejectionResult:
    """
    Convenience function for sigma rejection.
    
    Args:
        frames: Stack of images to reject
        sigma_threshold: Number of sigma for rejection threshold
        axis: Axis along which frames are stacked
        use_vectorized: Use vectorized implementation (faster)
        use_gpu: Use GPU acceleration if available
        
    Returns:
        RejectionResult with stacked image and rejection statistics
    """
    frames = np.asarray(frames, dtype=np.float32)
    
    # Try GPU path if requested
    if use_gpu:
        try:
            import astrostack_native
            if astrostack_native.has_cuda():
                # Normalize axis
                if axis < 0:
                    axis = frames.ndim + axis
                if axis != 0:
                    frames = np.moveaxis(frames, axis, 0)
                
                n_frames, h, w = frames.shape
                
                # Call GPU sigma rejection kernel
                result_dict = astrostack_native.cuda_sigma_reject(
                    frames, sigma_threshold
                )
                
                return RejectionResult(
                    stacked_image=result_dict['stacked'],
                    rejection_map=result_dict['rejection_map'],
                    rejected_mask=result_dict['rejection_map'] > 0,
                    statistics={
                        'total_pixels': h * w,
                        'rejected_pixels': np.sum(result_dict['rejection_map'] > 0),
                        'mean_rejection_per_pixel': float(np.mean(result_dict['rejection_map']))
                    }
                )
        except Exception as e:
            # Fall back to CPU on GPU error
            import warnings
            warnings.warn(f"GPU sigma rejection failed, falling back to CPU: {e}")
    
    # CPU path
    rejector = SigmaRejection(sigma_threshold=sigma_threshold)
    
    if use_vectorized and frames.ndim == 3:
        return rejector.reject_frames_vectorized(frames, axis=axis)
    else:
        return rejector.reject_frames(frames, axis=axis)
