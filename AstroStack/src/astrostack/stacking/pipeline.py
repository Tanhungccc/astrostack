"""Complete stacking pipeline orchestrating all stacking methods."""

from __future__ import annotations

from astrostack.fits_io import open_fits

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Sequence
from dataclasses import dataclass
from enum import Enum
import logging
import time

from astropy.io import fits

from astrostack.errors import StackError
from astrostack.stacking.sigma_rejection import sigma_reject, RejectionResult
from astrostack.stacking.median import median_stack, MedianResult
from astrostack.stacking.weighted import weighted_stack, WeightedResult
from astrostack.stacking.winsorized import winsorized_sigma_stack
from astrostack.stacking.linear_fit_rejection import linear_fit_rejection_stack
from astrostack.stacking.drizzle import drizzle, DrizzleResult
from astrostack.representation import ImageLayout, to_channels_first, to_channels_last

logger = logging.getLogger(__name__)


class StackMethod(Enum):
    """Available stacking methods."""
    MEAN = "mean"
    MEDIAN = "median"
    SIGMA_CLIP = "sigma_clip"
    WEIGHTED = "weighted"
    WEIGHTED_SIGMA_CLIP = "weighted_sigma_clip"
    WINSORIZED = "winsorized"
    LINEAR_FIT = "linear_fit"


@dataclass
class StackingConfig:
    """Configuration for stacking pipeline."""
    method: StackMethod = StackMethod.SIGMA_CLIP
    sigma_threshold: float = 4.0
    quality_threshold: float = 30.0  # Reject frames below this quality
    use_drizzle: bool = False
    drizzle_pixfrac: float = 0.9
    drizzle_scale: float = 1.0
    weight_power: float = 1.0
    normalize_background: bool = True


@dataclass
class SimpleQualityReport:
    """Simplified quality report when full quality module is not available."""
    path: str
    quality_score: float


@dataclass
class StackingResult:
    """Complete result of stacking pipeline."""
    stacked_image: np.ndarray
    method: StackMethod
    n_frames_input: int
    n_frames_used: int
    n_frames_rejected: int
    quality_scores: List[float]
    frame_paths: List[Path]
    rejection_map: Optional[np.ndarray] = None
    weight_map: Optional[np.ndarray] = None
    drizzle_coverage: Optional[np.ndarray] = None
    statistics: Dict = None
    processing_time: float = 0.0
    warnings: List[str] = None


class StackingPipeline:
    """
    Complete stacking pipeline.
    
    Workflow:
    1. Load frames from FITS files
    2. Compute quality scores
    3. Reject low-quality frames
    4. Optional: normalize backgrounds
    5. Stack with chosen method
    6. Optional: apply drizzle resampling
    7. Return stacked result with metadata
    """
    
    def __init__(self, config: Optional[StackingConfig] = None):
        """
        Initialize stacking pipeline.
        
        Args:
            config: Stacking configuration
        """
        self.config = config or StackingConfig()
        self.logger = logging.getLogger(f"{__name__}.StackingPipeline")
    
    def stack_files(
        self,
        file_paths: Sequence[Path],
        shifts: Optional[Sequence[Tuple[float, float]]] = None,
        quality_reports: Optional[Sequence] = None,
        progress_callback: Optional[callable] = None,
        quality_scores: Optional[Sequence[float]] = None
    ) -> StackingResult:
        """
        Stack FITS files.
        
        Args:
            file_paths: Paths to FITS images
            shifts: Optional (dx, dy) registration shifts per frame
            quality_reports: Optional pre-computed quality reports (deprecated)
            progress_callback: Optional callback(step, total, message)
            quality_scores: Optional pre-computed quality scores
            
        Returns:
            StackingResult with stacked image and metadata
        """
        start_time = time.time()
        warnings = []
        
        n_files = len(file_paths)
        if n_files == 0:
            raise StackError("No input files provided")
        
        self._report_progress(progress_callback, 0, 5, "Loading frames...")
        
        # Load frames
        frames = []
        valid_paths = []
        for path in file_paths:
            try:
                frame = self._load_frame(path)
                frames.append(frame)
                valid_paths.append(path)
            except Exception as e:
                self.logger.warning(f"Failed to load {path}: {e}")
                warnings.append(f"Failed to load {path}: {e}")
        
        if len(frames) == 0:
            raise StackError("No valid frames loaded")
        
        frames = np.array(frames, dtype=np.float32)
        
        # Use provided quality scores or use default
        if quality_scores is None:
            self._report_progress(progress_callback, 1, 5, "Computing quality scores...")
            # Use neutral quality scores for all frames
            quality_scores = [50.0] * len(valid_paths)
            self.logger.info("Using default neutral quality scores (measure_quality module not imported)")
        else:
            self._report_progress(progress_callback, 1, 5, "Using provided quality scores...")
        
        self._report_progress(progress_callback, 2, 5, "Filtering frames...")

        # Filter by quality threshold
        quality_mask = np.array(quality_scores) >= self.config.quality_threshold
        n_rejected_quality = (~quality_mask).sum()

        if quality_mask.sum() == 0:
            raise StackError(
                f"All frames rejected by quality threshold {self.config.quality_threshold}"
            )

        filtered_frames = frames[quality_mask]
        # Local normalisation against the first kept frame (reference): fixes
        # per-tile background drift (cloud wisps, vignetting changes) so
        # sigma-clip compares like with like and faint nebulosity survives.
        if len(filtered_frames) > 1 and self.config.normalize_background:
            ref = filtered_frames[0]
            filtered_frames = np.stack(
                [ref] + [self._local_normalize(ref, f) for f in filtered_frames[1:]],
                axis=0,
            ).astype(np.float32, copy=False)
        filtered_paths = [p for p, m in zip(valid_paths, quality_mask) if m]
        filtered_scores = [s for s, m in zip(quality_scores, quality_mask) if m]
        
        if shifts is not None:
            filtered_shifts = [s for s, m in zip(shifts, quality_mask) if m]
        else:
            filtered_shifts = None
        
        self.logger.info(
            f"Using {len(filtered_frames)} frames after quality filtering "
            f"(rejected {n_rejected_quality})"
        )
        
        self._report_progress(progress_callback, 3, 5, f"Stacking ({self.config.method.value})...")
        
        # Apply stacking method
        stacked_image = None
        rejection_map = None
        weight_map = None
        drizzle_coverage = None
        stack_stats = {}
        
        if self.config.method == StackMethod.MEAN:
            if self.config.normalize_background:
                baselines = np.nanmedian(filtered_frames, axis=(1, 2), keepdims=True)
                centred = filtered_frames - baselines
                stacked_image = (
                    np.nanmean(centred, axis=0) + np.nanmedian(baselines)
                ).astype(np.float32)
            else:
                stacked_image = np.mean(filtered_frames, axis=0).astype(np.float32)
            stack_stats = {
                'method': 'mean',
                'n_frames': len(filtered_frames)
            }
        
        elif self.config.method == StackMethod.MEDIAN:
            result = median_stack(filtered_frames, axis=0)
            stacked_image = result.stacked_image
            stack_stats = result.statistics
        
        elif self.config.method == StackMethod.SIGMA_CLIP:
            result = sigma_reject(
                filtered_frames,
                sigma_threshold=self.config.sigma_threshold,
                axis=0,
                use_vectorized=True
            )
            stacked_image = result.stacked_image
            rejection_map = result.rejection_map
            stack_stats = result.statistics
        
        elif self.config.method == StackMethod.WEIGHTED:
            result = weighted_stack(
                filtered_frames,
                quality_scores=filtered_scores,
                axis=0,
                weight_power=self.config.weight_power
            )
            stacked_image = result.stacked_image
            weight_map = result.weights_used
            stack_stats = result.statistics
        
        elif self.config.method == StackMethod.WEIGHTED_SIGMA_CLIP:
            # Weighted sigma clip: reject outliers on the background-
            # normalised frames, then combine survivors with quality
            # weights.  The old code path returned the plain sigma-clipped
            # mean and silently dropped the weighting (A14).
            baselines = np.nanmedian(filtered_frames, axis=(1, 2), keepdims=True)
            centred = filtered_frames - baselines
            # Real per-frame acceptance mask (nan-aware MAD across frames).
            # The previous version broadcast the stacked image's finiteness
            # across frames — identical for every frame, so the rejection
            # had NO effect and outliers were summed with full weight.
            with np.errstate(invalid="ignore"):
                med = np.nanmedian(centred, axis=0)
                mad = 1.4826 * np.nanmedian(np.abs(centred - med), axis=0)
                accepted = np.isfinite(centred) & (
                    np.abs(centred - med)
                    <= self.config.sigma_threshold * np.maximum(mad, 1e-6)
                )
            w = np.asarray(filtered_scores, dtype=np.float64) ** self.config.weight_power
            wsum = np.where(accepted, w[:, None, None], 0.0).sum(axis=0)
            vsum = np.where(accepted, centred, 0.0)
            vsum = (vsum * w[:, None, None]).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                stacked_image = np.where(
                    wsum > 0, vsum / np.maximum(wsum, 1e-12), np.nan
                ).astype(np.float32)
            stacked_image = stacked_image + np.nanmedian(baselines).astype(np.float32)
            rejection_map = (~accepted).sum(axis=0).astype(np.int32)
            stack_stats = {
                "method": "weighted_sigma_clip",
                "rejected_samples": int((~accepted).sum()),
                "n_frames": len(filtered_frames),
            }

        elif self.config.method == StackMethod.WINSORIZED:
            stacked_image = winsorized_sigma_stack(
                filtered_frames, sigma=self.config.sigma_threshold
            ).astype(np.float32)
            stack_stats = {
                "method": "winsorized",
                "n_frames": len(filtered_frames),
            }

        elif self.config.method == StackMethod.LINEAR_FIT:
            stacked_image = linear_fit_rejection_stack(
                filtered_frames, sigma=self.config.sigma_threshold
            ).astype(np.float32)
            stack_stats = {
                "method": "linear_fit",
                "n_frames": len(filtered_frames),
            }
        
        else:
            raise StackError(f"Unknown stacking method: {self.config.method}")
        
        # Apply drizzle if requested
        if self.config.use_drizzle and filtered_shifts is not None:
            self._report_progress(progress_callback, 4, 5, "Applying drizzle...")
            
            drizzle_result = drizzle(
                filtered_frames,
                filtered_shifts,
                pixfrac=self.config.drizzle_pixfrac,
                scale=self.config.drizzle_scale,
                weights=filtered_scores if self.config.method == StackMethod.WEIGHTED else None
            )
            
            stacked_image = drizzle_result.drizzled_image
            drizzle_coverage = drizzle_result.coverage_map
            stack_stats['drizzle'] = drizzle_result.statistics

        processing_time = time.time() - start_time
        
        self._report_progress(progress_callback, 5, 5, "Complete!")
        
        return StackingResult(
            stacked_image=stacked_image,
            method=self.config.method,
            n_frames_input=n_files,
            n_frames_used=len(filtered_frames),
            n_frames_rejected=n_files - len(filtered_frames),
            quality_scores=quality_scores,
            frame_paths=list(file_paths),
            rejection_map=rejection_map,
            weight_map=weight_map,
            drizzle_coverage=drizzle_coverage,
            statistics=stack_stats,
            processing_time=processing_time,
            warnings=warnings if warnings else None
        )
    
    def stack_arrays(
        self,
        frames: np.ndarray,
        quality_scores: Optional[Sequence[float]] = None,
        shifts: Optional[Sequence[Tuple[float, float]]] = None,
        layout: ImageLayout | str = "auto",
    ) -> StackingResult:
        """
        Stack pre-loaded arrays.
        
        Args:
            frames: Shape (N, H, W) - stack of frames
            quality_scores: Optional per-frame quality (0-100)
            shifts: Optional (dx, dy) registration shifts
            
        Returns:
            StackingResult with stacked image
        """
        start_time = time.time()
        
        input_array = np.asarray(frames)
        input_layout = (
            ImageLayout.MONO
            if input_array.ndim == 3 and input_array.shape[1] != 3 and input_array.shape[-1] != 3
            else layout
        )
        if input_layout == "auto" and input_array.ndim == 4:
            # Resolve the layout from the frame shape so the output is
            # returned in the same layout the caller supplied (the in-memory
            # pipeline is channels-last end to end).
            input_layout = (
                ImageLayout.CHANNELS_FIRST
                if input_array.shape[1] == 3 and input_array.shape[-1] != 3
                else ImageLayout.CHANNELS_LAST
            )
        if input_array.ndim == 3 and input_layout == "auto":
            input_layout = (
                ImageLayout.CHANNELS_FIRST
                if input_array.shape[1] == 3 and input_array.shape[-1] != 3
                else ImageLayout.CHANNELS_LAST
            )
        if input_array.ndim == 4:
            frames = np.stack(
                [to_channels_first(frame, layout=input_layout) for frame in input_array],
                axis=0,
            )
            output_layout = input_layout
        else:
            frames = np.asarray(frames, dtype=np.float32)
            output_layout = ImageLayout.MONO
        n_frames = frames.shape[0]
        
        if quality_scores is None:
            quality_scores = [50.0] * n_frames
        
        # Apply stacking method (simplified version without file I/O)
        stacked_image = None
        rejection_map = None
        weight_map = None
        stack_stats = {}
        
        if self.config.method == StackMethod.MEAN:
            # nanmean — masked samples (transient NaNs) must be excluded,
            # not propagated (parity with stack_files MEAN).
            stacked_image = np.nanmean(frames, axis=0).astype(np.float32)
            stack_stats = {'method': 'mean', 'n_frames': n_frames}

        elif self.config.method == StackMethod.MEDIAN:
            if frames.ndim == 4:
                # RGB (N, 3, H, W): median_stack is mono-only — stack each
                # channel across frames, then recombine.
                per_channel = [
                    median_stack(frames[:, c], axis=0).stacked_image
                    for c in range(frames.shape[1])
                ]
                stacked_image = np.stack(per_channel, axis=0).astype(np.float32)
                stack_stats = {'method': 'median', 'n_frames': n_frames}
            else:
                result = median_stack(frames, axis=0)
                stacked_image = result.stacked_image
                stack_stats = result.statistics

        elif self.config.method == StackMethod.SIGMA_CLIP:
            if frames.ndim == 4:
                # RGB (N, 3, H, W): sigma_reject/WeightedStacker are
                # mono-only — stack each channel across frames (parity
                # with the MEDIAN branch).  This used to raise
                # "Expected 3D array, got 4D" for the GUI default method.
                results = [
                    sigma_reject(
                        frames[:, c],
                        sigma_threshold=self.config.sigma_threshold,
                        axis=0,
                        use_vectorized=True,
                    )
                    for c in range(frames.shape[1])
                ]
                stacked_image = np.stack(
                    [r.stacked_image for r in results], axis=0
                ).astype(np.float32)
                rejection_map = np.stack(
                    [r.rejection_map for r in results], axis=0
                )
                stack_stats = {'method': 'sigma_clip', 'n_frames': n_frames}
            else:
                result = sigma_reject(
                    frames,
                    sigma_threshold=self.config.sigma_threshold,
                    axis=0,
                    use_vectorized=True
                )
                stacked_image = result.stacked_image
                rejection_map = result.rejection_map
                stack_stats = result.statistics

        elif self.config.method in (StackMethod.WEIGHTED, StackMethod.WEIGHTED_SIGMA_CLIP):
            if self.config.method == StackMethod.WEIGHTED:
                if frames.ndim == 4:
                    per_channel = [
                        weighted_stack(
                            frames[:, c],
                            quality_scores=quality_scores,
                            axis=0,
                            weight_power=self.config.weight_power,
                        )
                        for c in range(frames.shape[1])
                    ]
                    stacked_image = np.stack(
                        [r.stacked_image for r in per_channel], axis=0
                    ).astype(np.float32)
                    weight_map = per_channel[0].weights_used
                else:
                    result = weighted_stack(
                        frames,
                        quality_scores=quality_scores,
                        axis=0,
                        weight_power=self.config.weight_power
                    )
                    stacked_image = result.stacked_image
                    weight_map = result.weights_used
                stack_stats = {'method': 'weighted', 'n_frames': n_frames}
            else:
                # WEIGHTED_SIGMA_CLIP — nan-aware rejection + quality
                # weights, works for both (N,H,W) and (N,3,H,W).
                base_axes = (2, 3) if frames.ndim == 4 else (1, 2)
                w = np.asarray(quality_scores, dtype=np.float64) ** self.config.weight_power
                wsel = w.reshape(-1, *([1] * (frames.ndim - 1)))
                baselines = np.nanmedian(frames, axis=base_axes, keepdims=True)
                centred = frames - baselines
                with np.errstate(invalid="ignore"):
                    med = np.nanmedian(centred, axis=0)
                    mad = 1.4826 * np.nanmedian(np.abs(centred - med), axis=0)
                    accepted = np.isfinite(centred) & (
                        np.abs(centred - med)
                        <= self.config.sigma_threshold * np.maximum(mad, 1e-6)
                    )
                wsum = np.where(accepted, wsel, 0.0).sum(axis=0)
                vsum = (np.where(accepted, centred, 0.0) * wsel).sum(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    stacked_image = np.where(
                        wsum > 0, vsum / np.maximum(wsum, 1e-12), np.nan
                    ).astype(np.float32)
                stacked_image = stacked_image + np.nanmedian(baselines).astype(
                    np.float32
                )
                rejection_map = (~accepted).sum(axis=0).astype(np.int32)
                stack_stats = {
                    'method': 'weighted_sigma_clip',
                    'rejected_samples': int((~accepted).sum()),
                    'n_frames': n_frames,
                }

        elif self.config.method == StackMethod.WINSORIZED:
            if frames.ndim == 4:
                stacked_image = np.stack(
                    [
                        winsorized_sigma_stack(
                            frames[:, c], sigma=self.config.sigma_threshold
                        )
                        for c in range(frames.shape[1])
                    ],
                    axis=0,
                ).astype(np.float32)
            else:
                stacked_image = winsorized_sigma_stack(
                    frames, sigma=self.config.sigma_threshold
                ).astype(np.float32)
            stack_stats = {'method': 'winsorized', 'n_frames': n_frames}

        elif self.config.method == StackMethod.LINEAR_FIT:
            if frames.ndim == 4:
                stacked_image = np.stack(
                    [
                        linear_fit_rejection_stack(
                            frames[:, c], sigma=self.config.sigma_threshold
                        )
                        for c in range(frames.shape[1])
                    ],
                    axis=0,
                ).astype(np.float32)
            else:
                stacked_image = linear_fit_rejection_stack(
                    frames, sigma=self.config.sigma_threshold
                ).astype(np.float32)
            stack_stats = {'method': 'linear_fit', 'n_frames': n_frames}
        
        processing_time = time.time() - start_time
        
        if output_layout in (ImageLayout.CHANNELS_LAST, "channels-last"):
            stacked_image = to_channels_last(
                stacked_image,
                layout=ImageLayout.CHANNELS_FIRST,
            )
            if rejection_map is not None and np.ndim(rejection_map) == 3:
                rejection_map = to_channels_last(
                    rejection_map,
                    layout=ImageLayout.CHANNELS_FIRST,
                )
            if weight_map is not None and np.ndim(weight_map) == 3:
                weight_map = to_channels_last(
                    weight_map,
                    layout=ImageLayout.CHANNELS_FIRST,
                )
        return StackingResult(
            stacked_image=stacked_image,
            method=self.config.method,
            n_frames_input=n_frames,
            n_frames_used=n_frames,
            n_frames_rejected=0,
            quality_scores=list(quality_scores),
            frame_paths=[],
            rejection_map=rejection_map,
            weight_map=weight_map,
            statistics=stack_stats,
            processing_time=processing_time
        )
    
    def _load_frame(self, path: Path) -> np.ndarray:
        """Load a single FITS frame."""
        try:
            with open_fits(path, memmap=True) as hdul:
                data = hdul[0].data
                if data is None:
                    raise StackError(f"No data in primary HDU of {path}")
                # Local normalisation will compare tiles against the
                # reference frame, so keep raw ADU here (no rescaling).
                frame = np.asarray(data, dtype=np.float32)
                return frame
        except Exception as e:
            raise StackError(f"Failed to load {path}: {e}") from e

    def _local_normalize(
        self, ref: np.ndarray, frame: np.ndarray, *, grid: int = 4
    ) -> np.ndarray:
        """Match a frame to the reference tile-by-tile (local normalisation).

        Cloud wisps / vignetting shifts change illumination *locally*; a
        global scale+offset then lets sigma-clip eat faint nebulosity as an
        "outlier".  Matching per-tile medians keeps the faint stuff aligned
        so clipping only removes true transients.
        """
        if not self.config.normalize_background:
            return frame
        if ref.shape != frame.shape:
            return frame
        h, w = ref.shape[-2:]
        gh = max(1, min(grid, h))
        gw = max(1, min(grid, w))
        out = frame.astype(np.float32, copy=True)
        for iy in range(gh):
            y0, y1 = (iy * h) // gh, ((iy + 1) * h) // gh
            for ix in range(gw):
                x0, x1 = (ix * w) // gw, ((ix + 1) * w) // gw
                r = np.asarray(ref[..., y0:y1, x0:x1] if ref.ndim == 3 else ref[y0:y1, x0:x1])
                f = np.asarray(frame[..., y0:y1, x0:x1] if frame.ndim == 3 else frame[y0:y1, x0:x1])
                r = r[np.isfinite(r)]
                f = f[np.isfinite(f)]
                if r.size < 16 or f.size < 16:
                    continue
                rm, fm = float(np.median(r)), float(np.median(f))
                if not np.isfinite(rm) or not np.isfinite(fm):
                    continue
                delta = rm - fm
                if ref.ndim == 3:
                    out[..., y0:y1, x0:x1] += np.float32(delta)
                else:
                    out[y0:y1, x0:x1] += np.float32(delta)
        return out
    
    def _report_progress(
        self,
        callback: Optional[callable],
        step: int,
        total: int,
        message: str
    ):
        """Report progress if callback is provided."""
        if callback is not None:
            try:
                callback(step, total, message)
            except Exception as e:
                self.logger.warning(f"Progress callback failed: {e}")


def stack_images(
    file_paths: Sequence[Path],
    method: StackMethod = StackMethod.SIGMA_CLIP,
    sigma_threshold: float = 4.0,
    quality_threshold: float = 30.0,
    use_drizzle: bool = False,
    shifts: Optional[Sequence[Tuple[float, float]]] = None,
    progress_callback: Optional[callable] = None
) -> StackingResult:
    """
    Convenience function to stack images.
    
    Args:
        file_paths: FITS image paths
        method: Stacking method
        sigma_threshold: Sigma rejection threshold
        quality_threshold: Minimum quality score
        use_drizzle: Apply drizzle resampling
        shifts: Optional registration shifts
        progress_callback: Optional progress function
        
    Returns:
        StackingResult with stacked image
    """
    config = StackingConfig(
        method=method,
        sigma_threshold=sigma_threshold,
        quality_threshold=quality_threshold,
        use_drizzle=use_drizzle
    )
    
    pipeline = StackingPipeline(config)
    
    return pipeline.stack_files(
        file_paths,
        shifts=shifts,
        progress_callback=progress_callback
    )
