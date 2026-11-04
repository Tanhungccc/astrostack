# AstroStack GPU Build Guide

## Quick Start (When VS 2022 + CUDA are Ready)

### 1. One-Line Build
```powershell
# Open "x64 Native Tools Command Prompt for VS 2022"
cd "D:\tập code\AstroStack\src\native"
.\build_and_test.ps1
```

### 2. Manual Build
```powershell
# Open "x64 Native Tools Command Prompt for VS 2022"
cd "D:\tập code\AstroStack\src\native"

# Configure
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=89

# Build
cmake --build build --config Release --verbose

# Test
cd build/Release
.\test_native_build.exe

# Install Python module
cd ../..
python -m pip install -e "D:\tập code\AstroStack" --no-build-isolation
```

### 3. Verify Installation
```bash
# Check GPU availability
python -m astrostack.cli_advanced info

# Expected output:
# GPU CUDA Support: Yes
#   Device:      NVIDIA GeForce RTX 5060 Laptop GPU  
#   Total VRAM:  8151 MB
#   Compute Cap: 8.9

# Quick test
python -c "import astrostack_native; print('CUDA available:', astrostack_native.has_cuda())"
```

### 4. Run Benchmark
```bash
cd "D:\tập code\AstroStack"

# Test on 10 frames
python examples/gpu_benchmark.py "Eagle nebula/" --frames 10 --output test_10.json

# Full benchmark (10, 50, 100, 500, 950 frames)
python examples/gpu_benchmark.py "Eagle nebula/" --frames 10 50 100 500 950 --output full_benchmark.json
```

### 5. Process Data with GPU
```bash
# Stack with GPU (default)
python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o stacked_gpu.fits

# Compare: Force CPU mode
python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o stacked_cpu.fits --no-gpu

# Custom batch size (if default causes OOM)
python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o stacked.fits --batch-size 50
```

## Prerequisites

### Required Software:
1. **Visual Studio 2022** (Community/Professional/Enterprise)
   - Workload: "Desktop development with C++"
   - Include: MSVC v143, Windows 10/11 SDK

2. **CUDA Toolkit 12.4+**
   - Download: https://developer.nvidia.com/cuda-downloads
   - Must match driver version (current: 617.42)
   - Select: cuFFT, cuRAND, thrust libraries

3. **CMake 3.24+** (included with VS 2022)

4. **Python 3.10+**
   ```bash
   python -m pip install pybind11 numpy scipy astropy opencv-python
   ```

### Verification:
```bash
# Check tools are on PATH
cmake --version      # Should show 3.24+
nvcc --version       # Should show CUDA 12.4+
cl                   # Should show MSVC v143
python --version     # Should show 3.10+
```

## Troubleshooting

### Problem: "cmake: command not found"
**Solution**: Use "x64 Native Tools Command Prompt for VS 2022" instead of regular PowerShell

### Problem: "nvcc: command not found"
**Solution**: Add CUDA to PATH:
```powershell
$env:Path += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
```

### Problem: "CUDA_TOOLKIT_ROOT_DIR not found"
**Solution**: Add to cmake command:
```powershell
cmake -B build -DCUDA_TOOLKIT_ROOT_DIR="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" ...
```

### Problem: "GPU CUDA Support: No"
**Causes**:
1. Native module didn't build (check for `astrostack_native.pyd`)
2. CUDA runtime not on PATH (add `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin`)
3. Driver version mismatch (update NVIDIA drivers)

**Solution**:
```bash
# Check if module exists
python -c "import astrostack_native; print('Module found')"

# If error, rebuild:
cd src/native
cmake --build build --config Release --clean-first
```

### Problem: Out of Memory (OOM) during GPU processing
**Solution 1**: Reduce batch size
```bash
python -m astrostack.cli_advanced stack input/*.fits -o output.fits --batch-size 25
```

**Solution 2**: Check VRAM usage
```bash
nvidia-smi
# Should show < 6GB used during processing
```

**Solution 3**: Force CPU mode
```bash
python -m astrostack.cli_advanced stack input/*.fits -o output.fits --no-gpu
```

## Performance Expectations

### Quality Estimation (per frame):
- **CPU**: ~2-4 seconds
- **GPU**: ~100-200 ms
- **Speedup**: 10-20×

### Registration (per pair):
- **CPU**: ~3-5 seconds
- **GPU**: ~150-250 ms  
- **Speedup**: 15-30×

### Stacking (950 frames):
- **CPU**: ~20-30 minutes
- **GPU**: ~1-2 minutes
- **Speedup**: 20-40×

### Full Pipeline (950 frames):
- **CPU**: ~2+ hours
- **GPU**: <15 minutes
- **Speedup**: ~10-15×

## Build Outputs

After successful build:
```
src/native/build/Release/
├── astrostack_native.pyd      # Python module (GPU kernels)
├── astrostack_core.lib        # C/C++ library
├── test_native_build.exe      # C++ unit tests
└── *.dll                      # Runtime dependencies
```

## Testing Checklist

- [ ] `cmake --version` works (3.24+)
- [ ] `nvcc --version` works (CUDA 12.4+)
- [ ] `cl` works (MSVC v143)
- [ ] Build completes without errors
- [ ] `test_native_build.exe` passes
- [ ] `python -c "import astrostack_native"` works
- [ ] `python -m astrostack.cli_advanced info` shows "GPU CUDA Support: Yes"
- [ ] Benchmark on 10 frames completes (<1 minute)
- [ ] GPU speedup is 10+ × CPU
- [ ] No CUDA errors in logs
- [ ] VRAM usage stays <6GB

## Next Actions After Build

1. **Run Full Benchmark**:
   ```bash
   python examples/gpu_benchmark.py "Eagle nebula/" --frames 10 50 100 500 950 --output results.json
   ```

2. **Process Eagle Nebula Dataset**:
   ```bash
   python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o eagle_stacked.fits --best
   ```

3. **Compare CPU vs GPU**:
   ```bash
   # GPU version
   time python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o gpu_result.fits
   
   # CPU version
   time python -m astrostack.cli_advanced stack "Eagle nebula/*.fits" -o cpu_result.fits --no-gpu
   
   # Results should be identical, GPU should be 10-15× faster
   ```

4. **Validate Output Quality**:
   ```bash
   # Compare FITS headers and pixel differences
   python -c "
   from astropy.io import fits
   import numpy as np
   
   gpu = fits.open('gpu_result.fits')[0].data
   cpu = fits.open('cpu_result.fits')[0].data
   
   diff = np.abs(gpu - cpu)
   print(f'Mean diff: {diff.mean():.6f}')
   print(f'Max diff: {diff.max():.6f}')
   # Should be <0.001 (numerical precision only)
   "
   ```

## Additional Resources

- Phase 3 completion document: `PHASE3_GPU_COMPLETE.md`
- Quality kernel docs: `src/native/GPU_QUALITY_ESTIMATION.md`
- Registration kernel docs: `src/native/GPU_REGISTRATION.md`
- Example benchmark script: `examples/gpu_benchmark.py`
- Build verification script: `src/native/build_and_test.ps1`

## Contact

If build fails, check:
1. All prerequisites installed correctly
2. Using "x64 Native Tools Command Prompt for VS 2022"
3. CUDA version matches driver (current: 617.42 → CUDA 12.4+)
4. CMakeLists.txt has correct CUDA architecture (SM 89)
