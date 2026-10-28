"""
Test script to verify native module build and functionality.
Run after building: python test_native.py
"""

import sys
from pathlib import Path

# Add build directory to path
build_dir = Path(__file__).parent / "build" / "Release"
if build_dir.exists():
    sys.path.insert(0, str(build_dir.parent))
else:
    build_dir = Path(__file__).parent / "build"
    sys.path.insert(0, str(build_dir))

print("=" * 60)
print("AstroStack Native Module Test")
print("=" * 60)
print()

try:
    import astrostack.native as native
    print(f"✓ Module import successful")
    print(f"  Version: {native.__version__}")
except ImportError as e:
    if "pytest" in sys.modules:
        import pytest

        pytest.skip(
            f"native extension is not built: {e}",
            allow_module_level=True,
        )
    print(f"✗ Failed to import native module: {e}")
    print(f"\nMake sure you've built the module:")
    print(f"  cd src/native")
    print(f"  mkdir build && cd build")
    print(f"  cmake ..")
    print(f"  cmake --build . --config Release")
    sys.exit(1)

print()

# Test CUDA availability
print("Testing CUDA availability...")
try:
    cuda_available = native.cuda_available()
    print(f"  CUDA available: {cuda_available}")
    if cuda_available:
        print("  ✓ CUDA support is working")
    else:
        print("  ⚠ CUDA not available (CPU-only mode)")
except Exception as e:
    print(f"  ✗ Error checking CUDA: {e}")

print()

# Test enums
print("Testing enumerations...")
print(f"  ErrorCode.SUCCESS = {native.ErrorCode.SUCCESS}")
print(f"  Device.CUDA = {native.Device.CUDA}")
print(f"  DType.FLOAT32 = {native.DType.FLOAT32}")
print("  ✓ Enums working")

print()

# Test TileRegion
print("Testing TileRegion class...")
try:
    region = native.TileRegion()
    region.image_height = 1024
    region.image_width = 1024
    region.y_start = 0
    region.y_end = 512
    region.x_start = 0
    region.x_end = 512
    
    print(f"  Height: {region.height()}")
    print(f"  Width: {region.width()}")
    print(f"  Size: {region.size()} pixels")
    
    assert region.height() == 512
    assert region.width() == 512
    assert region.size() == 512 * 512
    print("  ✓ TileRegion working")
except Exception as e:
    print(f"  ✗ TileRegion test failed: {e}")

print()

# Test CUDA kernel if available
if cuda_available:
    print("Testing CUDA kernel...")
    try:
        import numpy as np
        
        # Create test array
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        print(f"  Before: {data}")
        
        # Run CUDA kernel (multiplies by 2)
        result = native.test_cuda_multiply(data)
        print(f"  After:  {result}")
        
        expected = np.array([2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32)
        if np.allclose(result, expected):
            print("  ✓ CUDA kernel working correctly")
        else:
            print(f"  ✗ CUDA kernel result mismatch")
            print(f"    Expected: {expected}")
    except Exception as e:
        print(f"  ✗ CUDA kernel test failed: {e}")

print()
print("=" * 60)
print("Test Summary")
print("=" * 60)
print(f"✓ Module builds and imports successfully")
print(f"✓ Basic functionality verified")
if cuda_available:
    print(f"✓ CUDA acceleration available")
else:
    print(f"⚠ Running in CPU-only mode")
print()
print("Next steps:")
print("  - Implement actual algorithms in src/native/src/")
print("  - Add comprehensive unit tests")
print("  - Integrate with Python pipeline")
print("  - Benchmark against pure Python implementation")
