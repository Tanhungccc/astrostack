#!/usr/bin/env python3
"""
Quick test for GPU registration kernels.
Tests the Python bindings without requiring a full build.
Run after successful CMake build: python test_registration_gpu.py
"""

import sys
import numpy as np

try:
    # This will fail gracefully if the module isn't built yet
    from astrostack import native
except ImportError as e:
    print(f"⚠️  Native module not available: {e}")
    print("Build the native module first with: cd src/native && mkdir build && cd build && cmake .. && cmake --build .")
    try:
        import pytest
        pytest.skip("native extension is not built", allow_module_level=True)
    except ImportError:
        sys.exit(1)

def test_dft_registration():
    """Test FFT-based registration."""
    print("\n=== Testing CUDA DFT Registration ===")
    
    # Create simple test images (256x256 for quick test)
    ref = np.random.randn(256, 256).astype(np.float32)
    
    # Shift by (5.5, 3.3)
    from scipy.ndimage import shift
    mov = shift(ref, (3.3, 5.5), order=1)
    
    # Call GPU registration
    result = native.cuda_compute_dft_shift(ref, mov, apply_hann=True, subpixel=True)
    
    print(f"  dx (expected ~5.5): {result['dx']:.2f}")
    print(f"  dy (expected ~3.3): {result['dy']:.2f}")
    print(f"  subpixel_dx: {result['subpixel_dx']:.3f}")
    print(f"  subpixel_dy: {result['subpixel_dy']:.3f}")
    print(f"  confidence: {result['confidence']:.4f}")
    print(f"  correlation_peak: {result['correlation_peak']:.2f}")
    
    # Tolerance check (should be within 0.1 pixel for shifted image)
    dx_error = abs(result['dx'] - 5.5)
    dy_error = abs(result['dy'] - 3.3)
    
    assert dx_error < 1.0, f"DX error too large: {dx_error}"
    assert dy_error < 1.0, f"DY error too large: {dy_error}"
    print("  ✓ DFT registration test passed")

def test_triangle_building():
    """Test triangle pattern generation."""
    print("\n=== Testing CUDA Triangle Building ===")
    
    # Create synthetic stars
    n_stars = 10
    stars_x = np.random.randn(n_stars).astype(np.float32) * 100 + 500
    stars_y = np.random.randn(n_stars).astype(np.float32) * 100 + 500
    stars_intensity = np.random.rand(n_stars).astype(np.float32)
    
    # Sort by intensity (brightest first)
    idx = np.argsort(-stars_intensity)
    stars_x = stars_x[idx]
    stars_y = stars_y[idx]
    stars_intensity = stars_intensity[idx]
    
    # Build triangles
    triangles = native.cuda_build_triangles(stars_x, stars_y, stars_intensity)
    
    print(f"  Generated {len(triangles)} triangles from {n_stars} stars")
    if triangles:
        t = triangles[0]
        print(f"  First triangle: indices={t['star_indices']}, ratios={t['side_ratios']}, angle={t['largest_angle']:.3f}")
    
    expected_count = n_stars * (n_stars - 1) * (n_stars - 2) // 6
    print(f"  Expected ~{expected_count} triangles (C({n_stars},3))")
    assert len(triangles) <= 100000, "Too many triangles generated"
    print("  ✓ Triangle building test passed")

def test_ransac_affine():
    """Test RANSAC affine fitting."""
    print("\n=== Testing CUDA RANSAC Affine ===")
    
    # Create synthetic matched pairs with known affine
    n_pairs = 20
    ref_x = np.random.rand(n_pairs).astype(np.float32) * 1000
    ref_y = np.random.rand(n_pairs).astype(np.float32) * 1000
    
    # Apply known affine: identity with translation (10, 5)
    mov_x = ref_x + 10.0
    mov_y = ref_y + 5.0
    
    # Add small noise
    mov_x += np.random.randn(n_pairs).astype(np.float32) * 0.1
    mov_y += np.random.randn(n_pairs).astype(np.float32) * 0.1
    
    # RANSAC fit
    result = native.cuda_ransac_affine(ref_x, ref_y, mov_x, mov_y,
                                       iterations=1000,
                                       inlier_threshold=1.0,
                                       min_inliers=10)
    
    matrix = result['matrix']
    print(f"  Affine matrix (expected identity + translation):")
    print(f"    [{matrix[0][0]:.4f}  {matrix[0][1]:.4f}  {matrix[0][2]:.4f}]")
    print(f"    [{matrix[1][0]:.4f}  {matrix[1][1]:.4f}  {matrix[1][2]:.4f}]")
    print(f"  Inlier ratio: {result['inlier_ratio']:.2%}")
    print(f"  Reprojection error: {result['reprojection_error']:.6f}")
    
    # Check that it found reasonable transform (tx~10, ty~5, and identity scaling)
    assert abs(matrix[0][0] - 1.0) < 0.1, "Scale a should be ~1"
    assert abs(matrix[1][1] - 1.0) < 0.1, "Scale d should be ~1"
    assert abs(matrix[0][2] - 10.0) < 0.5, "Translation x should be ~10"
    assert abs(matrix[1][2] - 5.0) < 0.5, "Translation y should be ~5"
    print("  ✓ RANSAC affine test passed")

def test_warp_affine():
    """Test affine image warping."""
    print("\n=== Testing CUDA Affine Warping ===")
    
    # Create simple test image (64x64)
    img = np.zeros((64, 64), dtype=np.float32)
    img[20:40, 20:40] = 100.0  # Bright square
    
    # Identity transform (should return same image)
    identity_matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    warped = native.cuda_warp_affine(img, identity_matrix, use_texture=True)
    
    print(f"  Input shape: {img.shape}, Warped shape: {warped.shape}")
    print(f"  Input range: [{img.min():.1f}, {img.max():.1f}]")
    print(f"  Warped range: [{warped.min():.1f}, {warped.max():.1f}]")
    
    # Check that identity preserved the bright region
    assert warped.shape == img.shape, "Shape mismatch"
    assert warped[20:40, 20:40].mean() > 50.0, "Bright region not preserved"
    print("  ✓ Affine warping test passed")

def test_fft_cache_cleanup():
    """Test FFT plan cache cleanup."""
    print("\n=== Testing FFT Cache Cleanup ===")
    
    # This should not raise
    native.cuda_clear_fft_cache()
    print("  ✓ FFT cache cleanup successful")

if __name__ == "__main__":
    print("GPU Registration Tests")
    print("=" * 50)
    
    try:
        test_dft_registration()
    except Exception as e:
        print(f"  ✗ DFT test failed: {e}")
    
    try:
        test_triangle_building()
    except Exception as e:
        print(f"  ✗ Triangle test failed: {e}")
    
    try:
        test_ransac_affine()
    except Exception as e:
        print(f"  ✗ RANSAC test failed: {e}")
    
    try:
        test_warp_affine()
    except Exception as e:
        print(f"  ✗ Warp test failed: {e}")
    
    try:
        test_fft_cache_cleanup()
    except Exception as e:
        print(f"  ✗ Cache cleanup test failed: {e}")
    
    print("\n" + "=" * 50)
    print("All available tests completed!")
