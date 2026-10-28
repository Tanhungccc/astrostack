"""
Test GPU quality estimation functions

This is a basic test to verify the CUDA kernels compile and run.
Full tests are in tests/test_quality_estimation.py
"""

import numpy as np
import sys
from pathlib import Path

# Add build directory to path
sys.path.insert(0, str(Path(__file__).parent / "build" / "astrostack"))

try:
    import native as astrostack_native
    print("✓ Native module imported successfully")
except ImportError as e:
    print(f"✗ Failed to import native module: {e}")
    try:
        import pytest
        pytest.skip("native extension is not built", allow_module_level=True)
    except ImportError:
        sys.exit(1)

if not hasattr(astrostack_native, "has_cuda"):
    import pytest
    pytest.skip("imported native module does not expose CUDA bindings", allow_module_level=True)

# Test 1: Check CUDA availability
has_cuda = astrostack_native.has_cuda()
print(f"✓ CUDA available: {has_cuda}")

if not has_cuda:
    print("CUDA not available, skipping GPU tests")
    import pytest
    pytest.skip("native CUDA runtime is unavailable", allow_module_level=True)

# Test 2: Query GPU memory
try:
    mem_info = astrostack_native.cuda_query_gpu_memory()
    print(f"✓ GPU Memory - Total: {mem_info['total_mb']:.0f} MB, Free: {mem_info['free_mb']:.0f} MB")
except Exception as e:
    print(f"✗ GPU memory query failed: {e}")
    sys.exit(1)

# Test 3: Star detection on synthetic image
print("\nGenerating synthetic star field...")
width, height = 512, 512
image = np.random.normal(100, 10, (height, width)).astype(np.float32)

# Add 10 synthetic stars
for i in range(10):
    x = np.random.randint(50, width - 50)
    y = np.random.randint(50, height - 50)
    amplitude = np.random.uniform(500, 2000)
    
    # Gaussian star
    yy, xx = np.ogrid[:height, :width]
    r = np.sqrt((xx - x)**2 + (yy - y)**2)
    sigma = 2.0
    star = amplitude * np.exp(-(r / sigma)**2)
    image += star

try:
    stars = astrostack_native.cuda_detect_stars(image, threshold=5.0, min_separation=10)
    print(f"✓ Detected {len(stars)} stars")
    if len(stars) > 0:
        print(f"  First star: x={stars[0]['x']:.1f}, y={stars[0]['y']:.1f}, intensity={stars[0]['intensity']:.1f}")
except Exception as e:
    print(f"✗ Star detection failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: FWHM measurement on cutouts
print("\nTesting FWHM measurement...")
try:
    # Create synthetic star cutouts
    cutout_size = 31
    num_stars = 5
    cutouts = np.zeros((num_stars, cutout_size, cutout_size), dtype=np.float32)
    
    for i in range(num_stars):
        center = cutout_size // 2
        yy, xx = np.ogrid[:cutout_size, :cutout_size]
        r = np.sqrt((xx - center)**2 + (yy - center)**2)
        
        # Gaussian profile with FWHM = 3 pixels
        sigma = 3.0 / 2.355
        cutouts[i] = 1000.0 * np.exp(-(r / sigma)**2) + 100.0
    
    fwhm_values = astrostack_native.cuda_measure_fwhm(cutouts, cutout_size)
    print(f"✓ FWHM measurement completed")
    print(f"  Mean FWHM: {np.mean(fwhm_values):.2f} pixels (expected ~3.0)")
except Exception as e:
    print(f"✗ FWHM measurement failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: PSF fitting (Moffat)
print("\nTesting Moffat PSF fitting...")
try:
    psf_params = astrostack_native.cuda_fit_moffat_psf(cutouts, cutout_size, initial_fwhm=3.0)
    print(f"✓ Moffat PSF fitting completed")
    if len(psf_params) > 0:
        print(f"  First star: FWHM={psf_params[0]['fwhm']:.2f}, beta={psf_params[0]['beta']:.2f}")
except Exception as e:
    print(f"✗ Moffat PSF fitting failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: PSF fitting (Gaussian)
print("\nTesting Gaussian PSF fitting...")
try:
    psf_params = astrostack_native.cuda_fit_gaussian_psf(cutouts, cutout_size, initial_fwhm=3.0)
    print(f"✓ Gaussian PSF fitting completed")
    if len(psf_params) > 0:
        print(f"  First star: FWHM={psf_params[0]['fwhm']:.2f}")
except Exception as e:
    print(f"✗ Gaussian PSF fitting failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Quality score computation
print("\nTesting quality score computation...")
try:
    quality = astrostack_native.cuda_compute_quality_score(image, num_stars_limit=20)
    print(f"✓ Quality score computed")
    print(f"  FWHM mean: {quality['fwhm_mean']:.2f} pixels")
    print(f"  FWHM stddev: {quality['fwhm_stddev']:.2f} pixels")
    print(f"  SNR mean: {quality['snr_mean']:.1f}")
    print(f"  Saturation ratio: {quality['saturation_ratio']:.4f}")
    print(f"  Overall score: {quality['overall_score']:.3f}")
except Exception as e:
    print(f"✗ Quality score computation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("All GPU quality estimation tests passed! ✓")
print("="*60)
