"""Tests for advanced stacking methods and pipeline."""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from typing import Tuple

from astrostack.stacking.sigma_rejection import SigmaRejection, sigma_reject
from astrostack.stacking.median import MedianStacker, median_stack
from astrostack.stacking.weighted import WeightedStacker, weighted_stack
from astrostack.stacking.drizzle import DrizzleResampler, drizzle
from astrostack.stacking.pipeline import StackingPipeline, StackingConfig, StackMethod


# Test fixtures

@pytest.fixture
def synthetic_frames() -> np.ndarray:
    """Create synthetic test frames with known properties."""
    n_frames = 5
    height, width = 64, 64
    
    # Base image
    y, x = np.mgrid[0:height, 0:width]
    base = 100 + 10 * np.sin(2 * np.pi * x / width) + 10 * np.cos(2 * np.pi * y / height)
    
    # Create frame stack with varying noise
    frames = []
    for i in range(n_frames):
        noise = np.random.normal(0, 5 + i * 2, (height, width))
        frame = base + noise
        frames.append(frame)
    
    return np.array(frames, dtype=np.float32)


@pytest.fixture
def frames_with_outliers() -> np.ndarray:
    """Create frames with outliers for rejection testing."""
    n_frames = 7
    height, width = 32, 32
    
    # Base frame
    frames = []
    for i in range(n_frames):
        frame = 50 + np.random.normal(0, 5, (height, width))
        
        # Add outliers to some frames
        if i >= 4:  # Last 3 frames have outliers
            outlier_mask = np.random.random((height, width)) < 0.05
            frame[outlier_mask] = 200  # Bright outliers
        
        frames.append(frame)
    
    return np.array(frames, dtype=np.float32)


@pytest.fixture
def quality_scores() -> list:
    """Create synthetic quality scores."""
    return [95.0, 85.0, 75.0, 65.0, 55.0]


# Tests: Sigma Rejection

class TestSigmaRejection:
    """Tests for sigma rejection stacking."""
    
    def test_initialization(self):
        """Test SigmaRejection initialization."""
        rejector = SigmaRejection(sigma_threshold=4.0)
        assert rejector.sigma_threshold == 4.0
        
        with pytest.raises(ValueError):
            SigmaRejection(sigma_threshold=1.0)  # Too low
        
        with pytest.raises(ValueError):
            SigmaRejection(sigma_threshold=10.0)  # Too high
    
    def test_reject_frames_basic(self, synthetic_frames):
        """Test basic rejection with synthetic frames."""
        rejector = SigmaRejection(sigma_threshold=3.0)
        result = rejector.reject_frames(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.rejection_map.shape == (64, 64)
        assert result.statistics['n_frames'] == 5
        assert result.statistics['avg_accepted_per_pixel'] >= 3  # At least 3 frames per pixel
    
    def test_reject_frames_vectorized(self, synthetic_frames):
        """Test vectorized rejection."""
        rejector = SigmaRejection(sigma_threshold=3.0)
        result_vec = rejector.reject_frames_vectorized(synthetic_frames)
        
        assert result_vec.stacked_image.shape == (64, 64)
        assert result_vec.rejection_map.max() <= 5  # Can't reject more than 5 frames
    
    def test_reject_with_outliers(self, frames_with_outliers):
        """Test rejection effectiveness on outliers."""
        rejector = SigmaRejection(sigma_threshold=3.0)
        result = rejector.reject_frames_vectorized(frames_with_outliers)
        
        # Should reject some frames in outlier regions
        assert result.statistics['rejected_frames_total'] > 0
        
        # Outlier regions should have more rejections
        top_rejection = result.rejection_map.max()
        assert top_rejection > 0
    
    def test_convenience_function(self, synthetic_frames):
        """Test sigma_reject convenience function."""
        result = sigma_reject(synthetic_frames, sigma_threshold=4.0)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.statistics['sigma_threshold'] == 4.0
    
    def test_axis_handling(self, synthetic_frames):
        """Test different axis configurations."""
        # Original: axis 0
        result_axis0 = sigma_reject(synthetic_frames, axis=0)
        
        # Transpose and use axis 2
        transposed = np.transpose(synthetic_frames, (1, 2, 0))
        result_axis2 = sigma_reject(transposed, axis=2)
        
        # Results should be similar (same output image shape)
        assert result_axis0.stacked_image.shape == result_axis2.stacked_image.shape
    
    def test_nan_handling(self):
        """Test handling of NaN values."""
        # Create frames with some NaN
        frames = np.full((3, 16, 16), 50.0, dtype=np.float32)
        frames[0, 5:7, 5:7] = np.nan
        
        rejector = SigmaRejection()
        result = rejector.reject_frames_vectorized(frames)
        
        # Should handle NaN gracefully
        assert result.stacked_image.shape == (16, 16)


# Tests: Median Stacking

class TestMedianStacking:
    """Tests for median stacking."""
    
    def test_median_stack_basic(self, synthetic_frames):
        """Test basic median stacking."""
        stacker = MedianStacker()
        result = stacker.stack(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.statistics['n_frames'] == 5
        assert np.isfinite(result.statistics['median_value'])
    
    def test_median_vs_mean(self):
        """Test that median is more robust to outliers than mean."""
        # Create frames: 4 at value 50, 1 at value 200 (outlier)
        frames = np.array([
            np.full((32, 32), 50.0),
            np.full((32, 32), 50.0),
            np.full((32, 32), 50.0),
            np.full((32, 32), 50.0),
            np.full((32, 32), 200.0),
        ], dtype=np.float32)
        
        # Median should be closer to 50
        stacker = MedianStacker()
        median_result = stacker.stack(frames)
        median_val = float(np.median(median_result.stacked_image))
        
        # Mean would be (4*50 + 200) / 5 = 72
        mean_val = float(np.mean(frames))
        
        # Median should be closer to true value (50)
        assert abs(median_val - 50.0) < abs(mean_val - 50.0)
    
    def test_median_with_mask(self, synthetic_frames):
        """Test median stacking with validity mask."""
        stacker = MedianStacker()
        
        # Create mask: exclude first frame's corners
        mask = np.ones_like(synthetic_frames, dtype=bool)
        mask[0, :10, :10] = False
        
        result = stacker.stack_with_mask(synthetic_frames, mask=mask)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.statistics['valid_pixels'] > 0
    
    def test_convenience_function(self, synthetic_frames):
        """Test median_stack convenience function."""
        result = median_stack(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.statistics['n_frames'] == 5


# Tests: Weighted Stacking

class TestWeightedStacking:
    """Tests for weighted stacking."""
    
    def test_weighted_stack_basic(self, synthetic_frames, quality_scores):
        """Test basic weighted stacking."""
        stacker = WeightedStacker()
        result = stacker.stack(
            synthetic_frames,
            weights=quality_scores
        )
        
        assert result.stacked_image.shape == (64, 64)
        assert len(result.weights_used) == 5
    
    def test_weight_normalization(self, synthetic_frames):
        """Test that weights are properly normalized."""
        # Create simple frames
        frames = np.array([
            np.full((16, 16), 10.0),
            np.full((16, 16), 20.0),
        ], dtype=np.float32)
        
        stacker = WeightedStacker()
        
        # Equal weights
        result_equal = stacker.stack(frames, weights=[50.0, 50.0], normalize=True)
        # Result should be ~15 (average of 10 and 20)
        assert 14.0 < float(np.mean(result_equal.stacked_image)) < 16.0
        
        # Unequal weights: emphasize second frame (20)
        result_unequal = stacker.stack(frames, weights=[10.0, 90.0], normalize=True)
        # Result should be closer to 20
        val_unequal = float(np.mean(result_unequal.stacked_image))
        val_equal = float(np.mean(result_equal.stacked_image))
        assert abs(val_unequal - 20.0) < abs(val_equal - 20.0)
    
    def test_quality_scores_interface(self, synthetic_frames):
        """Test the quality_scores convenience interface."""
        stacker = WeightedStacker()
        
        quality_scores = [80.0, 70.0, 60.0, 50.0, 40.0]
        result = stacker.stack_from_scores(
            synthetic_frames,
            quality_scores,
            score_min=0.0,
            score_max=100.0
        )
        
        assert result.stacked_image.shape == (64, 64)
        assert len(result.weights_used) == 5
    
    def test_weight_power(self, synthetic_frames):
        """Test weight power transformation."""
        frames = np.array([
            np.full((16, 16), 10.0),
            np.full((16, 16), 20.0),
        ], dtype=np.float32)
        
        # Higher power emphasizes differences
        stacker_power1 = WeightedStacker(weight_power=1.0)
        result_power1 = stacker_power1.stack(frames, weights=[10.0, 90.0], normalize=True)
        
        stacker_power2 = WeightedStacker(weight_power=2.0)
        result_power2 = stacker_power2.stack(frames, weights=[10.0, 90.0], normalize=True)
        
        # Power 2 should emphasize frame 2 even more
        val_power1 = float(np.mean(result_power1.stacked_image))
        val_power2 = float(np.mean(result_power2.stacked_image))
        
        # Both should be > 15, but power2 should be >= power1
        assert val_power2 >= val_power1


# Tests: Drizzle Resampling

class TestDrizzleResampling:
    """Tests for drizzle resampling."""
    
    def test_drizzle_initialization(self):
        """Test DrizzleResampler initialization."""
        resampler = DrizzleResampler(pixfrac=0.9, scale=2.0)
        assert resampler.pixfrac == 0.9
        assert resampler.scale == 2.0
        
        with pytest.raises(ValueError):
            DrizzleResampler(pixfrac=1.5)  # Too high
        
        with pytest.raises(ValueError):
            DrizzleResampler(scale=-1.0)  # Negative
    
    def test_drizzle_basic(self, synthetic_frames):
        """Test basic drizzle operation."""
        shifts = [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (-0.25, 0.0)]
        
        resampler = DrizzleResampler(pixfrac=0.9, scale=1.0)
        result = resampler.drizzle(
            synthetic_frames,
            shifts,
            output_shape=(64, 64)
        )
        
        assert result.drizzled_image.shape == (64, 64)
        assert result.weight_map.shape == (64, 64)
        assert result.coverage_map.shape == (64, 64)
    
    def test_drizzle_upsampling(self, synthetic_frames):
        """Test drizzle upsampling."""
        shifts = [(0.0, 0.0)] * 5
        
        resampler = DrizzleResampler(pixfrac=0.9, scale=2.0)
        result = resampler.drizzle(
            synthetic_frames,
            shifts,
            output_shape=(128, 128)
        )
        
        assert result.drizzled_image.shape == (128, 128)
    
    def test_drizzle_with_weights(self, synthetic_frames):
        """Test drizzle with per-frame weights."""
        shifts = [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (-0.25, 0.0)]
        weights = [1.0, 0.9, 0.8, 0.7, 0.6]
        
        resampler = DrizzleResampler(pixfrac=1.0, scale=1.0)
        result = resampler.drizzle(
            synthetic_frames,
            shifts,
            output_shape=(64, 64),
            weights=weights
        )
        
        assert result.drizzled_image.shape == (64, 64)
        assert result.weight_map.max() > 0


# Tests: Stacking Pipeline

class TestStackingPipeline:
    """Tests for complete stacking pipeline."""
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization."""
        config = StackingConfig(method=StackMethod.MEDIAN)
        pipeline = StackingPipeline(config)
        
        assert pipeline.config.method == StackMethod.MEDIAN
    
    def test_stack_arrays_mean(self, synthetic_frames):
        """Test array stacking with mean method."""
        config = StackingConfig(method=StackMethod.MEAN)
        pipeline = StackingPipeline(config)
        
        result = pipeline.stack_arrays(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.method == StackMethod.MEAN
        assert result.n_frames_input == 5
        assert result.n_frames_used == 5
    
    def test_stack_arrays_median(self, synthetic_frames):
        """Test array stacking with median method."""
        config = StackingConfig(method=StackMethod.MEDIAN)
        pipeline = StackingPipeline(config)
        
        result = pipeline.stack_arrays(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.method == StackMethod.MEDIAN
    
    def test_stack_arrays_sigma_clip(self, synthetic_frames):
        """Test array stacking with sigma clipping."""
        config = StackingConfig(
            method=StackMethod.SIGMA_CLIP,
            sigma_threshold=3.0
        )
        pipeline = StackingPipeline(config)
        
        result = pipeline.stack_arrays(synthetic_frames)
        
        assert result.stacked_image.shape == (64, 64)
        assert result.method == StackMethod.SIGMA_CLIP
        assert result.rejection_map is not None
    
    def test_stack_arrays_weighted(self, synthetic_frames):
        """Test array stacking with weighting."""
        quality_scores = [95.0, 85.0, 75.0, 65.0, 55.0]
        
        config = StackingConfig(method=StackMethod.WEIGHTED)
        pipeline = StackingPipeline(config)
        
        result = pipeline.stack_arrays(
            synthetic_frames,
            quality_scores=quality_scores
        )
        
        assert result.stacked_image.shape == (64, 64)
        assert result.method == StackMethod.WEIGHTED
    
    def test_pipeline_processing_time(self, synthetic_frames):
        """Test that pipeline tracks processing time."""
        config = StackingConfig(method=StackMethod.MEDIAN)
        pipeline = StackingPipeline(config)
        
        result = pipeline.stack_arrays(synthetic_frames)
        
        # Processing time should be >= 0 (may be 0 on fast machines)
        assert result.processing_time >= 0


# Integration Tests

class TestIntegration:
    """Integration tests combining multiple methods."""
    
    def test_rejection_then_weighted_stack(self, frames_with_outliers):
        """Test combining rejection and weighted stacking."""
        # First reject outliers
        rejector = SigmaRejection(sigma_threshold=3.0)
        reject_result = rejector.reject_frames_vectorized(frames_with_outliers)
        
        # Then apply weighted stack
        # (In practice, would weight frames by quality)
        assert reject_result.stacked_image.shape == (32, 32)
        assert reject_result.rejection_map is not None
    
    def test_compare_methods(self, frames_with_outliers):
        """Compare different stacking methods on same data."""
        # Mean stack
        mean_stack = np.mean(frames_with_outliers, axis=0)
        
        # Median stack
        median_result = median_stack(frames_with_outliers)
        
        # Sigma rejected stack
        sigma_result = sigma_reject(
            frames_with_outliers,
            sigma_threshold=3.0
        )
        
        # Median and sigma should be more similar (robust)
        # than both are to mean
        median_stats = np.nanstd(median_result.stacked_image)
        sigma_stats = np.nanstd(sigma_result.stacked_image)
        mean_stats = np.nanstd(mean_stack)
        
        # All should be reasonable
        assert median_stats > 0
        assert sigma_stats > 0
        assert mean_stats > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


class TestStackArraysRGB:
    """Regression: stack_arrays with channels-last RGB frames (N, H, W, 3)
    used to crash on MEDIAN because median_stack is mono-only."""

    def test_median_rgb_channels_last(self):
        rng = np.random.default_rng(0)
        frames = rng.poisson(100, size=(5, 32, 32, 3)).astype(np.float32)
        config = StackingConfig(method=StackMethod.MEDIAN)
        result = StackingPipeline(config).stack_arrays(frames)
        assert result.stacked_image.shape == (32, 32, 3)
        assert np.isfinite(result.stacked_image).all()

    def test_median_rgb_channels_first(self):
        rng = np.random.default_rng(1)
        frames = rng.poisson(100, size=(5, 3, 32, 32)).astype(np.float32)
        config = StackingConfig(method=StackMethod.MEDIAN)
        result = StackingPipeline(config).stack_arrays(frames)
        assert result.stacked_image.shape[-3:] == (3, 32, 32)

    def test_median_mono_unchanged(self):
        rng = np.random.default_rng(2)
        frames = rng.poisson(100, size=(5, 32, 32)).astype(np.float32)
        config = StackingConfig(method=StackMethod.MEDIAN)
        result = StackingPipeline(config).stack_arrays(frames)
        assert result.stacked_image.shape == (32, 32)


class TestBackgroundNeutralizationBorders:
    """Regression (NGC 7293 chain C): black no-data borders from large
    registration shifts must not collapse the sky pedestal to 0."""

    def test_black_border_does_not_kill_pedestal(self):
        from astrostack.stretch import background_neutralization

        rng = np.random.default_rng(0)
        h, w = 200, 200
        sky = 340.0  # light-pollution pedestal, B channel higher
        rgb = np.stack([
            sky * 1.0 + rng.normal(0, 5, (h, w)),
            sky * 0.97 + rng.normal(0, 5, (h, w)),
            sky * 1.43 + rng.normal(0, 5, (h, w)),
        ], axis=-1).astype(np.float32)
        # 25% black border (large-shift stack, like the real 825-frame run)
        rgb[:50, :] = 0.0
        rgb[:, :50] = 0.0

        out, bg = background_neutralization(rgb)
        assert all(300 < p < 500 for p in bg), f"pedestals collapsed: {bg}"
        # post-neutralization the border-free sky sits near zero in all channels
        interior = out[60:200, 60:200]
        meds = [float(np.median(interior[..., c])) for c in range(3)]
        assert max(meds) < 20.0, f"sky not neutralized: {meds}"

    def test_clean_stack_unchanged_behaviour(self):
        from astrostack.stretch import background_neutralization

        rng = np.random.default_rng(1)
        rgb = np.stack([
            300.0 + rng.normal(0, 5, (64, 64)),
            300.0 + rng.normal(0, 5, (64, 64)),
            300.0 + rng.normal(0, 5, (64, 64)),
        ], axis=-1).astype(np.float32)
        out, bg = background_neutralization(rgb)
        assert all(280 < p < 320 for p in bg)
        assert float(np.median(out)) < 20.0
