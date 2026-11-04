"""
Example: Complete Stacking Workflow with AstroStack Phase 2c

This script demonstrates using the advanced stacking methods to process
a set of astronomical images with intelligent rejection and weighting.
"""

import numpy as np
from pathlib import Path
from astrostack.stacking import (
    StackingPipeline,
    StackingConfig,
    StackMethod,
    sigma_reject,
    median_stack,
    weighted_stack,
    drizzle
)


def progress_callback(step, total, message):
    """Simple progress reporting."""
    print(f"[{step}/{total}] {message}")


def example_basic_stacking():
    """Example 1: Basic sigma-clipping stack."""
    print("\n=== Example 1: Basic Sigma Clipping ===")
    
    # Simulate 5 frames with noise
    frames = []
    for i in range(5):
        base = np.ones((512, 512), dtype=np.float32) * 100
        noise = np.random.normal(0, 10, (512, 512))
        frames.append(base + noise)
    
    frames = np.array(frames)
    
    # Stack with sigma rejection
    result = sigma_reject(frames, sigma_threshold=4.0)
    
    print(f"Stacked {result.statistics['n_frames']} frames")
    print(f"Rejected {result.statistics['rejected_frames_total']} outliers")
    print(f"Average accepted per pixel: {result.statistics['avg_accepted_per_pixel']:.1f}")
    
    return result.stacked_image


def example_weighted_stacking():
    """Example 2: Quality-weighted stacking."""
    print("\n=== Example 2: Quality-Weighted Stacking ===")
    
    # Simulate frames with varying quality
    frames = []
    quality_scores = [95.0, 85.0, 75.0, 65.0, 55.0]
    
    for i, quality in enumerate(quality_scores):
        base = np.ones((512, 512), dtype=np.float32) * 100
        # Higher quality = less noise
        noise_level = 20 * (1.0 - quality / 100.0)
        noise = np.random.normal(0, noise_level, (512, 512))
        frames.append(base + noise)
    
    frames = np.array(frames)
    
    # Stack with quality weighting
    result = weighted_stack(
        frames,
        quality_scores=quality_scores,
        weight_power=1.5  # Emphasize high-quality frames
    )
    
    print(f"Quality scores: {quality_scores}")
    print(f"Normalized weights: {[f'{w:.3f}' for w in result.weights_used]}")
    print(f"Best frame contributes {result.weights_used[0] / sum(result.weights_used) * 100:.1f}%")
    
    return result.stacked_image


def example_drizzle_resampling():
    """Example 3: Drizzle for sub-pixel dithering."""
    print("\n=== Example 3: Drizzle Resampling ===")
    
    # Simulate dithered observations
    frames = []
    shifts = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.0, 0.25),
        (0.25, 0.25),
        (-0.25, 0.25)
    ]
    
    for dx, dy in shifts:
        base = np.ones((256, 256), dtype=np.float32) * 100
        # Add a sharp feature
        y, x = np.meshgrid(range(256), range(256), indexing='ij')
        feature = 50 * np.exp(-((x - 128 - dx)**2 + (y - 128 - dy)**2) / 100)
        frames.append(base + feature + np.random.normal(0, 5, (256, 256)))
    
    frames = np.array(frames)
    
    # Apply drizzle with 2x resolution
    result = drizzle(
        frames,
        shifts,
        pixfrac=0.9,
        scale=2.0,  # Double resolution
        kernel='square'
    )
    
    print(f"Input shape: {frames[0].shape}")
    print(f"Output shape: {result.drizzled_image.shape}")
    print(f"Coverage mean: {result.statistics['coverage_mean']:.3f}")
    print(f"Resolution improved by {result.statistics['scale']}x")
    
    return result.drizzled_image


def example_complete_pipeline():
    """Example 4: Complete pipeline from files."""
    print("\n=== Example 4: Complete Pipeline ===")
    
    # Configure pipeline
    config = StackingConfig(
        method=StackMethod.SIGMA_CLIP,
        sigma_threshold=4.0,
        quality_threshold=30.0,  # Reject frames below quality 30
        use_drizzle=False,
        weight_power=1.0
    )
    
    pipeline = StackingPipeline(config)
    
    # Simulate array stacking (in practice, use stack_files with Path objects)
    frames = np.random.normal(100, 15, (5, 256, 256)).astype(np.float32)
    quality_scores = [95.0, 85.0, 75.0, 65.0, 55.0]
    
    result = pipeline.stack_arrays(
        frames,
        quality_scores=quality_scores
    )
    
    print(f"Method: {result.method.value}")
    print(f"Input frames: {result.n_frames_input}")
    print(f"Frames used: {result.n_frames_used}")
    print(f"Frames rejected: {result.n_frames_rejected}")
    print(f"Processing time: {result.processing_time:.3f}s")
    
    if result.rejection_map is not None:
        print(f"Max rejections per pixel: {result.rejection_map.max()}")
    
    return result


def example_method_comparison():
    """Example 5: Compare different stacking methods."""
    print("\n=== Example 5: Method Comparison ===")
    
    # Create frames with some outliers
    frames = []
    for i in range(7):
        base = np.ones((128, 128), dtype=np.float32) * 100
        noise = np.random.normal(0, 10, (128, 128))
        frame = base + noise
        
        # Add outliers to last 2 frames
        if i >= 5:
            outlier_mask = np.random.random((128, 128)) < 0.05
            frame[outlier_mask] = 200
        
        frames.append(frame)
    
    frames = np.array(frames)
    
    # Compare methods
    mean_result = np.mean(frames, axis=0)
    median_result = median_stack(frames).stacked_image
    sigma_result = sigma_reject(frames, sigma_threshold=3.0).stacked_image
    
    # Compute std dev as quality metric
    true_value = 100.0
    mean_error = np.abs(mean_result - true_value).mean()
    median_error = np.abs(median_result - true_value).mean()
    sigma_error = np.abs(sigma_result - true_value).mean()
    
    print(f"Mean absolute error:")
    print(f"  Mean stack:   {mean_error:.3f}")
    print(f"  Median stack: {median_error:.3f}")
    print(f"  Sigma reject: {sigma_error:.3f}")
    print(f"\nBest method: ", end="")
    
    errors = {'Mean': mean_error, 'Median': median_error, 'Sigma': sigma_error}
    best = min(errors, key=errors.get)
    print(f"{best} (most robust to outliers)")


def example_real_workflow():
    """Example 6: Real-world workflow with file paths."""
    print("\n=== Example 6: Real-World Workflow ===")
    
    # In practice, you would have:
    # file_paths = [Path("light_001.fits"), Path("light_002.fits"), ...]
    
    print("Typical workflow:")
    print("1. Measure quality scores for all frames")
    print("2. Configure pipeline with desired method")
    print("3. Stack with automatic quality filtering")
    print("4. Optional: Apply drizzle if sub-pixel shifts available")
    
    print("\nCode example:")
    print("""
    from astrostack.stacking import StackingPipeline, StackingConfig, StackMethod
    from astrostack.quality import measure_image_fwhm
    from pathlib import Path
    
    # Get file paths
    light_frames = list(Path("./lights").glob("*.fits"))
    
    # Measure quality (Phase 2a integration)
    quality_scores = [measure_image_fwhm(f) for f in light_frames]
    
    # Configure stacking
    config = StackingConfig(
        method=StackMethod.SIGMA_CLIP,
        sigma_threshold=4.0,
        quality_threshold=30.0
    )
    
    # Stack
    pipeline = StackingPipeline(config)
    result = pipeline.stack_files(
        light_frames,
        quality_scores=quality_scores,
        progress_callback=my_callback
    )
    
    # Save result
    result.stacked_image  # Use with astropy.io.fits to save
    """)


if __name__ == '__main__':
    print("="*60)
    print("AstroStack Phase 2c: Advanced Stacking Examples")
    print("="*60)
    
    # Run examples
    example_basic_stacking()
    example_weighted_stacking()
    example_drizzle_resampling()
    example_complete_pipeline()
    example_method_comparison()
    example_real_workflow()
    
    print("\n" + "="*60)
    print("All examples completed successfully!")
    print("="*60)
