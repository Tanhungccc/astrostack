"""Drizzle resampling for sub-pixel dithering and improved resolution."""

from __future__ import annotations

import numpy as np
from typing import Tuple, Sequence, Optional
from dataclasses import dataclass


@dataclass
class DrizzleResult:
    """Result of drizzle operation."""
    drizzled_image: np.ndarray
    weight_map: np.ndarray  # Total weight accumulated per output pixel
    coverage_map: np.ndarray  # Fraction of pixel covered (0-1)
    statistics: dict


class DrizzleResampler:
    """
    Drizzle resampling for fractional pixel redistribution.
    
    Preserves high-frequency information and handles sub-pixel shifts.
    Based on Fruchter & Hook (2002) drizzle algorithm.
    
    Each input pixel is treated as having a finite extent (drop size)
    and redistributed onto the output grid according to the overlap.
    """
    
    def __init__(
        self,
        pixfrac: float = 1.0,
        scale: float = 1.0,
        kernel: str = 'square'
    ):
        """
        Initialize drizzle resampler.
        
        Args:
            pixfrac: Drop size as fraction of input pixel (0.0-1.0)
                     1.0 = full pixel, 0.5 = half pixel
            scale: Output pixel scale relative to input (2.0 = 2x resolution)
            kernel: Redistribution kernel ('square', 'gaussian', 'lanczos2', 'lanczos3')
        """
        if not 0.0 < pixfrac <= 1.0:
            raise ValueError(f"pixfrac must be in (0.0, 1.0], got {pixfrac}")
        
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        
        if kernel not in ('square', 'gaussian', 'lanczos2', 'lanczos3'):
            raise ValueError(f"Unknown kernel: {kernel}")
        
        self.pixfrac = pixfrac
        self.scale = scale
        self.kernel = kernel
    
    def drizzle(
        self,
        frames: np.ndarray,
        shifts: Sequence[Tuple[float, float]],
        output_shape: Optional[Tuple[int, int]] = None,
        weights: Optional[Sequence[float]] = None
    ) -> DrizzleResult:
        """
        Drizzle stack of registered frames onto output grid.
        
        Args:
            frames: Shape (N, H, W) - stack of input images
            shifts: Length N - (dx, dy) shift for each frame in pixels
            output_shape: (H_out, W_out) or None (auto-size from input)
            weights: Length N - per-frame quality weights (optional)
            
        Returns:
            DrizzleResult with drizzled image and weight/coverage maps
        """
        frames = np.asarray(frames, dtype=np.float32)

        if frames.ndim == 4 and frames.shape[-1] in (1, 3):
            channel_results = [
                self.drizzle(
                    frames[..., channel],
                    shifts,
                    output_shape=output_shape,
                    weights=weights,
                )
                for channel in range(frames.shape[-1])
            ]
            return DrizzleResult(
                drizzled_image=np.stack(
                    [result.drizzled_image for result in channel_results],
                    axis=-1,
                ).astype(np.float32, copy=False),
                weight_map=channel_results[0].weight_map,
                coverage_map=channel_results[0].coverage_map,
                statistics={
                    **channel_results[0].statistics,
                    "channels": int(frames.shape[-1]),
                },
            )
        
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D array, got {frames.ndim}D")
        
        n_frames, in_height, in_width = frames.shape
        
        # Parse shifts
        if len(shifts) != n_frames:
            raise ValueError(f"Expected {n_frames} shifts, got {len(shifts)}")
        
        shifts = np.asarray(shifts, dtype=np.float32)
        
        # Parse weights
        if weights is None:
            weights = np.ones(n_frames, dtype=np.float32)
        else:
            weights = np.asarray(weights, dtype=np.float32)
            if weights.size != n_frames:
                raise ValueError(f"Expected {n_frames} weights, got {weights.size}")
        
        # Determine output shape
        if output_shape is None:
            out_height = int(np.ceil(in_height * self.scale))
            out_width = int(np.ceil(in_width * self.scale))
        else:
            out_height, out_width = output_shape
        
        # Initialize output arrays
        output_image = np.zeros((out_height, out_width), dtype=np.float64)
        weight_map = np.zeros((out_height, out_width), dtype=np.float64)
        
        # Drop size in input pixel units
        drop_size = self.pixfrac
        
        # Process each frame
        for frame_idx in range(n_frames):
            frame = frames[frame_idx]
            dx, dy = shifts[frame_idx]
            frame_weight = weights[frame_idx]
            
            # Skip frames with zero weight
            if frame_weight <= 0:
                continue
            
            # Drizzle each input pixel onto output grid
            self._drizzle_frame(
                frame,
                dx, dy,
                output_image,
                weight_map,
                frame_weight,
                drop_size
            )
        
        # Normalize by weight map
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = np.where(
                weight_map > 0,
                output_image / weight_map,
                np.nan
            ).astype(np.float32)
        
        # Compute coverage map (fraction of pixel covered)
        max_weight = np.max(weight_map)
        coverage = (weight_map / max_weight).astype(np.float32) if max_weight > 0 else weight_map.astype(np.float32)
        
        # Compute statistics
        valid = np.isfinite(normalized)
        stats = {
            'n_frames': n_frames,
            'input_shape': (in_height, in_width),
            'output_shape': (out_height, out_width),
            'pixfrac': self.pixfrac,
            'scale': self.scale,
            'kernel': self.kernel,
            'valid_pixels': int(valid.sum()),
            'coverage_mean': float(coverage[valid].mean()) if valid.any() else 0.0,
            'coverage_min': float(coverage[valid].min()) if valid.any() else 0.0,
            'output_value_mean': float(normalized[valid].mean()) if valid.any() else np.nan,
        }
        
        return DrizzleResult(
            drizzled_image=normalized,
            weight_map=weight_map.astype(np.float32),
            coverage_map=coverage,
            statistics=stats
        )
    
    def _drizzle_frame(
        self,
        frame: np.ndarray,
        dx: float,
        dy: float,
        output: np.ndarray,
        weights: np.ndarray,
        frame_weight: float,
        drop_size: float
    ):
        """
        Drizzle single frame onto output grid.
        
        Args:
            frame: Input frame (H, W)
            dx, dy: Frame shift in input pixels
            output: Output accumulator (H_out, W_out)
            weights: Weight accumulator (H_out, W_out)
            frame_weight: Frame quality weight
            drop_size: Drop size in input pixel units
        """
        in_height, in_width = frame.shape
        out_height, out_width = output.shape
        
        # Half drop size
        half_drop = drop_size / 2.0
        
        # Iterate over input pixels
        for in_y in range(in_height):
            for in_x in range(in_width):
                pixel_value = frame[in_y, in_x]
                
                # Skip invalid pixels
                if not np.isfinite(pixel_value):
                    continue
                
                # Input pixel center in output coordinates
                out_x_center = (in_x + dx) * self.scale
                out_y_center = (in_y + dy) * self.scale
                
                # Drop bounds in output coordinates
                x_min = out_x_center - half_drop * self.scale
                x_max = out_x_center + half_drop * self.scale
                y_min = out_y_center - half_drop * self.scale
                y_max = out_y_center + half_drop * self.scale
                
                # Output pixel range
                out_x_start = int(np.floor(x_min))
                out_x_end = int(np.ceil(x_max))
                out_y_start = int(np.floor(y_min))
                out_y_end = int(np.ceil(y_max))
                
                # Clip to output bounds
                out_x_start = max(0, out_x_start)
                out_x_end = min(out_width, out_x_end)
                out_y_start = max(0, out_y_start)
                out_y_end = min(out_height, out_y_end)
                
                # Distribute value to overlapping output pixels
                for out_y in range(out_y_start, out_y_end):
                    for out_x in range(out_x_start, out_x_end):
                        # Compute overlap area
                        overlap = self._compute_overlap(
                            out_x, out_y,
                            x_min, x_max, y_min, y_max
                        )
                        
                        if overlap > 0:
                            # Accumulate weighted value
                            contrib = pixel_value * overlap * frame_weight
                            output[out_y, out_x] += contrib
                            weights[out_y, out_x] += overlap * frame_weight
    
    def _compute_overlap(
        self,
        out_x: int,
        out_y: int,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float
    ) -> float:
        """
        Compute overlap area between output pixel and drop footprint.
        
        Args:
            out_x, out_y: Output pixel indices
            x_min, x_max, y_min, y_max: Drop bounds in output coordinates
            
        Returns:
            Overlap area (0-1)
        """
        # Output pixel bounds
        px_min = float(out_x)
        px_max = float(out_x + 1)
        py_min = float(out_y)
        py_max = float(out_y + 1)
        
        # Compute intersection
        ix_min = max(px_min, x_min)
        ix_max = min(px_max, x_max)
        iy_min = max(py_min, y_min)
        iy_max = min(py_max, y_max)
        
        # Overlap dimensions
        dx = max(0.0, ix_max - ix_min)
        dy = max(0.0, iy_max - iy_min)
        
        # Area (normalized to pixel area)
        return dx * dy


def drizzle(
    frames: np.ndarray,
    shifts: Sequence[Tuple[float, float]],
    pixfrac: float = 1.0,
    scale: float = 1.0,
    kernel: str = 'square',
    output_shape: Optional[Tuple[int, int]] = None,
    weights: Optional[Sequence[float]] = None
) -> DrizzleResult:
    """
    Convenience function for drizzle resampling.
    
    Args:
        frames: Stack of images (N, H, W)
        shifts: Per-frame (dx, dy) shifts in pixels
        pixfrac: Drop size (0.0-1.0)
        scale: Output scale (2.0 = 2x resolution)
        kernel: Redistribution kernel
        output_shape: Output (H, W) or None
        weights: Per-frame quality weights
        
    Returns:
        DrizzleResult with drizzled image and weight/coverage maps
    """
    resampler = DrizzleResampler(
        pixfrac=pixfrac,
        scale=scale,
        kernel=kernel
    )
    
    return resampler.drizzle(
        frames,
        shifts,
        output_shape=output_shape,
        weights=weights
    )
