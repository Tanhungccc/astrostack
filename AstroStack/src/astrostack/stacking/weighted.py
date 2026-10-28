"""Weighted stacking using quality scores as weights."""

from __future__ import annotations

import numpy as np
from typing import Optional, Sequence
from dataclasses import dataclass


@dataclass
class WeightedResult:
    """Result of weighted stacking operation."""
    stacked_image: np.ndarray
    weights_used: np.ndarray  # Per-frame normalized weights
    statistics: dict


class WeightedStacker:
    """
    Weighted average stacking.
    
    Uses quality scores as weights:
    result = sum(weight[i] * frame[i]) / sum(weight[i])
    
    Higher quality frames contribute more to the result.
    """
    
    def __init__(self, weight_power: float = 1.0):
        """
        Initialize weighted stacker.
        
        Args:
            weight_power: Exponent for weight computation (>1 emphasizes high-quality)
        """
        if weight_power <= 0:
            raise ValueError(f"weight_power must be positive, got {weight_power}")
        self.weight_power = weight_power
    
    def stack(
        self,
        frames: np.ndarray,
        weights: Sequence[float],
        axis: int = 0,
        normalize: bool = True
    ) -> WeightedResult:
        """
        Compute weighted average of frames.
        
        Args:
            frames: Shape (N, H, W) - stack of images
            weights: Length N - per-frame quality scores (typically 0-100)
            axis: Axis along which frames are stacked
            normalize: Normalize weights to sum to N
            
        Returns:
            WeightedResult with weighted average image and weights used
        """
        frames = np.asarray(frames, dtype=np.float32)
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        # Move frame axis to front
        if axis < 0:
            axis = frames.ndim + axis
        if axis != 0:
            frames = np.moveaxis(frames, axis, 0)
        
        n_frames, height, width = frames.shape
        
        # Parse weights
        weights = np.asarray(weights, dtype=np.float32)
        if weights.size != n_frames:
            raise ValueError(
                f"Expected {n_frames} weights, got {weights.size}"
            )
        
        # Validate weights
        if not np.isfinite(weights).all():
            raise ValueError("Weights contain non-finite values")
        
        # Clip weights to valid range [0, max_value]
        if weights.min() < 0:
            raise ValueError(f"Weights must be non-negative, got min={weights.min()}")
        
        # Apply power law transformation for emphasis
        w = np.maximum(weights, 1e-10) ** self.weight_power
        
        # Normalize weights
        if normalize:
            w_sum = w.sum()
            if w_sum <= 0:
                raise ValueError("Sum of weights is zero")
            w_normalized = w / w_sum * n_frames
        else:
            w_normalized = w
        
        # Compute weighted average
        stacked = np.zeros((height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        
        for i in range(n_frames):
            frame = frames[i]
            w_i = w_normalized[i]
            
            # Handle NaN/invalid pixels
            valid = np.isfinite(frame)
            stacked[valid] += w_i * frame[valid]
            weight_sum[valid] += w_i
        
        # Divide by sum of weights
        # Use seterr to handle division by zero gracefully
        with np.errstate(divide='ignore', invalid='ignore'):
            stacked = np.where(
                weight_sum > 0,
                stacked / weight_sum,
                np.nan
            ).astype(np.float32)
        
        # Compute statistics
        stats = {
            'n_frames': n_frames,
            'height': height,
            'width': width,
            'weight_power': self.weight_power,
            'weights_input': weights.tolist(),
            'weights_normalized': w_normalized.tolist(),
            'weight_min': float(w_normalized.min()),
            'weight_max': float(w_normalized.max()),
            'weight_mean': float(w_normalized.mean()),
            'output_value_mean': float(np.nanmean(stacked)),
            'output_value_min': float(np.nanmin(stacked)),
            'output_value_max': float(np.nanmax(stacked)),
        }
        
        return WeightedResult(
            stacked_image=stacked,
            weights_used=w_normalized,
            statistics=stats
        )
    
    def stack_from_scores(
        self,
        frames: np.ndarray,
        quality_scores: Sequence[float],
        score_min: float = 0.0,
        score_max: float = 100.0,
        axis: int = 0
    ) -> WeightedResult:
        """
        Stack using quality scores (normalized to [0, 1]).
        
        Args:
            frames: Shape (N, H, W) - stack of images
            quality_scores: Length N - quality in range [score_min, score_max]
            score_min: Minimum possible score
            score_max: Maximum possible score
            axis: Axis along which frames are stacked
            
        Returns:
            WeightedResult with weighted stacked image
        """
        scores = np.asarray(quality_scores, dtype=np.float32)
        
        # Normalize scores to [0, 1]
        score_range = score_max - score_min
        if score_range <= 0:
            raise ValueError(f"Invalid score range: [{score_min}, {score_max}]")
        
        normalized_scores = (scores - score_min) / score_range
        normalized_scores = np.clip(normalized_scores, 0.0, 1.0)
        
        # Convert to weights: lower score = lower weight
        # Use sqrt to create gentler weighting curve
        weights = np.sqrt(normalized_scores) * 100.0
        
        return self.stack(frames, weights, axis=axis, normalize=True)


def weighted_stack(
    frames: np.ndarray,
    weights: Optional[Sequence[float]] = None,
    quality_scores: Optional[Sequence[float]] = None,
    axis: int = 0,
    weight_power: float = 1.0
) -> WeightedResult:
    """
    Convenience function for weighted stacking.
    
    Args:
        frames: Stack of images
        weights: Per-frame weights (use one of weights or quality_scores)
        quality_scores: Quality scores (0-100)
        axis: Axis along which frames are stacked
        weight_power: Exponent for weight transformation
        
    Returns:
        WeightedResult with weighted stacked image and weights used
    """
    if weights is None and quality_scores is None:
        raise ValueError("Must provide either 'weights' or 'quality_scores'")
    
    if weights is not None and quality_scores is not None:
        raise ValueError("Cannot provide both 'weights' and 'quality_scores'")
    
    stacker = WeightedStacker(weight_power=weight_power)
    
    if quality_scores is not None:
        return stacker.stack_from_scores(
            frames,
            quality_scores,
            score_min=0.0,
            score_max=100.0,
            axis=axis
        )
    else:
        return stacker.stack(frames, weights, axis=axis)
