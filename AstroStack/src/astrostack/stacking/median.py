"""Median stacking for robust outlier rejection."""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


_MIN_VALID_SAMPLES = 2


def _nan_median(frames: np.ndarray) -> np.ndarray:
    """Median over the frame axis that ignores non-finite samples."""
    finite = np.isfinite(frames)
    if finite.all():
        return np.median(frames, axis=0)
    count = finite.sum(axis=0)
    sorted_values = np.sort(
        np.where(finite, frames, np.inf), axis=0
    )
    lower = np.clip((count - 1) // 2, 0, max(frames.shape[0] - 1, 0))
    upper = np.clip(count // 2, 0, max(frames.shape[0] - 1, 0))
    low = np.take_along_axis(sorted_values, lower[None, ...], axis=0)[0]
    high = np.take_along_axis(sorted_values, upper[None, ...], axis=0)[0]
    result = 0.5 * (low + high)
    return np.where(count > 0, result, np.nan)


@dataclass
class MedianResult:
    """Result of median stacking operation."""
    stacked_image: np.ndarray
    statistics: dict


class MedianStacker:
    """
    Per-pixel median stacking.
    
    Robust to outliers without needing explicit rejection.
    Median is less affected by extreme values than mean.
    """
    
    def __init__(self):
        """Initialize median stacker."""
        pass
    
    def stack(
        self,
        frames: np.ndarray,
        axis: int = 0
    ) -> MedianResult:
        """
        Compute per-pixel median across frames.
        
        Args:
            frames: Shape (N, H, W) or (H, W, N) - stack of images
            axis: Axis along which frames are stacked
            
        Returns:
            MedianResult with stacked image and statistics
        """
        frames = np.asarray(frames, dtype=np.float32)
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        # Normalize axis
        if axis < 0:
            axis = frames.ndim + axis
        if not 0 <= axis < frames.ndim:
            raise ValueError(f"Axis {axis} out of range for {frames.ndim}D array")
        
        # Move frame axis to correct position
        if axis != 0:
            frames = np.moveaxis(frames, axis, 0)
        
        n_frames, height, width = frames.shape
        
        if n_frames < 1:
            raise ValueError(f"Need at least 1 frame, got {n_frames}")
        
        # Ignore invalid samples per pixel instead of letting one NaN wipe out
        # the pixel (audit finding A8).  A pixel needs at least
        # ``_MIN_VALID_SAMPLES`` finite frames to be meaningful.
        finite_count = np.isfinite(frames).sum(axis=0)
        stacked = _nan_median(frames)
        # The floor can never exceed the frame count: a single-frame median
        # IS that frame (all-NaN output otherwise).
        min_valid = min(_MIN_VALID_SAMPLES, n_frames)
        stacked = np.where(
            finite_count >= min_valid, stacked, np.nan
        ).astype(np.float32)
        
        # Compute statistics
        stats = {
            'n_frames': n_frames,
            'height': height,
            'width': width,
            'median_value': float(np.nanmedian(stacked)),
            'min_value': float(np.nanmin(stacked)),
            'max_value': float(np.nanmax(stacked)),
            'finite_fraction': float(np.isfinite(stacked).sum() / stacked.size),
        }
        
        return MedianResult(
            stacked_image=stacked,
            statistics=stats
        )
    
    def stack_with_mask(
        self,
        frames: np.ndarray,
        mask: Optional[np.ndarray] = None,
        axis: int = 0
    ) -> MedianResult:
        """
        Compute per-pixel median with optional mask.
        
        Args:
            frames: Shape (N, H, W) - stack of images
            mask: Shape (N, H, W) - True where valid
            axis: Axis along which frames are stacked
            
        Returns:
            MedianResult with stacked image and statistics
        """
        frames = np.asarray(frames, dtype=np.float32)
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        # Move frame axis to front
        if axis != 0:
            frames = np.moveaxis(frames, axis, 0)
        
        n_frames, height, width = frames.shape
        
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != frames.shape:
                raise ValueError(f"Mask shape {mask.shape} doesn't match frames {frames.shape}")
            
            # Move mask axis
            if axis != 0:
                mask = np.moveaxis(mask, axis, 0)
            
            # Apply mask: set masked pixels to NaN
            masked_frames = np.where(mask, frames, np.nan)
        else:
            masked_frames = frames
        
        # Compute median along frame axis, ignoring NaN
        finite_count = np.isfinite(masked_frames).sum(axis=0)
        stacked = _nan_median(masked_frames)
        min_valid = min(_MIN_VALID_SAMPLES, n_frames)
        stacked = np.where(
            finite_count >= min_valid, stacked, np.nan
        ).astype(np.float32)
        
        # Compute statistics
        valid_count = np.isfinite(stacked).sum()
        total_pixels = height * width
        
        stats = {
            'n_frames': n_frames,
            'height': height,
            'width': width,
            'median_value': float(np.nanmedian(stacked)),
            'min_value': float(np.nanmin(stacked)),
            'max_value': float(np.nanmax(stacked)),
            'finite_fraction': float(valid_count / total_pixels),
            'valid_pixels': int(valid_count),
            'total_pixels': total_pixels,
        }
        
        return MedianResult(
            stacked_image=stacked,
            statistics=stats
        )


def median_stack(
    frames: np.ndarray,
    axis: int = 0,
    mask: Optional[np.ndarray] = None
) -> MedianResult:
    """
    Convenience function for median stacking.
    
    Args:
        frames: Stack of images
        axis: Axis along which frames are stacked
        mask: Optional validity mask
        
    Returns:
        MedianResult with stacked image and statistics
    """
    stacker = MedianStacker()
    
    if mask is not None:
        return stacker.stack_with_mask(frames, mask=mask, axis=axis)
    else:
        return stacker.stack(frames, axis=axis)
