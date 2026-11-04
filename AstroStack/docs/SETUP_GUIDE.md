# Development Environment Setup Guide

## Prerequisites Installation

Phase 1 build system is complete, but requires development tools installation.

### Required Software

#### 1. CUDA Toolkit 12.x ⚙️

**Purpose**: GPU-accelerated statistics kernels (MAD, BWMV, IKSS)

**Download**: https://developer.nvidia.com/cuda-downloads

**Version**: 12.0 through 12.6 (any in this range)

**Installation**:
1. Download CUDA Toolkit installer for Windows x64
2. Run installer with "Custom" installation
3. Select these components:
   - CUDA Toolkit
   - CUDA Documentation (optional)
   - CUDA Samples (optional)
4. Verify installation:
   ```powershell
   nvcc --version
   ```

**Expected PATH additions**:
- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`
- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\libnvvp`

**GPU Requirements**:
- RTX 5060 → Compute Capability 8.9 (Ada Lovelace)
- Alternative: Any NVIDIA GPU with CC 5.0+ works

---

#### 2. Visual Studio 2022 🔧

**Purpose**: C/C++ compiler (MSVC) for Windows native code

**Download**: https://visualstudio.microsoft.com/downloads/

**Edition**: Community (free), Professional, or Enterprise

**Installation**:
1. Run Visual Studio Installer
2. Select workload: **"Desktop development with C++"**
3. Ensure these components are checked:
   - MSVC v143 - VS 2022 C++ x64/x86 build tools
   - Windows 10/11 SDK (latest)
   - C++ CMake tools for Windows
   - C++ ATL for latest build tools (optional)

**Verify installation**:
```powershell
# Open "x64 Native Tools Command Prompt for VS 2022"
cl
# Should show: Microsoft (R) C/C++ Optimizing Compiler
```

**Size**: ~8-10 GB disk space

---

#### 3. CMake 3.18+ 📦

**Purpose**: Build system generator

**Download**: https://cmake.org/download/

**Version**: 3.18 or newer (recommend latest: 3.28+)

**Installation**:
1. Download Windows x64 Installer
2. Run installer
3. **Important**: Select "Add CMake to system PATH for all users"

**Verify installation**:
```powershell
cmake --version
# Should show: cmake version 3.x.x
```

**Alternative**: Comes with VS 2022 C++ CMake tools (already available)

---

#### 4. Python pybind11 🐍

**Purpose**: C++ ↔ Python bindings

**Installation**:
```powershell
pip install pybind11
```

**Verify**:
```powershell
python -c "import pybind11; print(pybind11.get_cmake_dir())"
# Should print path like: C:\Users\...\site-packages\pybind11\share\cmake\pybind11
```

---

## Build Steps (After Prerequisites)

### 1. Configure CMake

Open **"x64 Native Tools Command Prompt for VS 2022"**:

```powershell
cd "D:\tập code\AstroStack\src\native"
mkdir build
cd build

# Configure with CUDA support
cmake .. -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=89

# Expected output:
# -- The CXX compiler identification is MSVC 19.x
# -- The CUDA compiler identification is NVIDIA 12.x
# -- Detecting CUDA compile features - done
# -- Found Python3: ... (found version "3.10.x")
# -- pybind11 v2.x.x
# -- Configuring done
# -- Generating done
```

### 2. Build Release

```powershell
cmake --build . --config Release

# Expected output:
# [nn%] Building C object ...
# [nn%] Building CUDA object ...
# [nn%] Building CXX object ...
# [100%] Built target astrostack_core
# [100%] Built target astrostack_native
# [100%] Built target test_native_build
```

**Build artifacts**:
- `build\Release\astrostack_core.dll` (~200-500 KB)
- `build\Release\test_native_build.exe` (~50-100 KB)
- `build\astrostack\native.pyd` (~500 KB - Python module)

### 3. Test Native Build

```powershell
cd build
.\Release\test_native_build.exe
```

**Expected output**:
```
AstroStack Native Module Test
Version: 0.1.0
CUDA Available: YES (or NO if no GPU)

Error codes:
  SUCCESS = 0
  NULL_POINTER = 1
  INVALID_SIZE = 2
  ...

TileRegion test:
  512x512 image = 262144 pixels

CUDA kernel test:
  Input: [1, 2, 3, 4, 5]
  Output: [2, 4, 6, 8, 10]
  
All tests passed! ✓
```

### 4. Test Python Module

```powershell
cd ..
python test_native.py
```

**Expected output**:
```python
Testing astrostack_native module...
✓ Module imported successfully
✓ Version: 0.1.0
✓ CUDA available: True/False
✓ Error codes accessible
✓ Device types accessible
✓ Data types accessible
✓ TileRegion class works
✓ All tests passed!
```

---

## Common Issues & Solutions

### Issue 1: CUDA not found

**Error**: `CMake Error: Could not find CUDA`

**Solution**:
1. Verify CUDA Toolkit is installed: `nvcc --version`
2. Check PATH contains: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`
3. Restart terminal after installation

---

### Issue 2: Visual Studio not detected

**Error**: `CMake Error: Could not find Visual Studio`

**Solution**:
1. Must use **"x64 Native Tools Command Prompt for VS 2022"** (not regular PowerShell)
2. Or manually set environment:
   ```powershell
   "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
   ```

---

### Issue 3: pybind11 not found

**Error**: `CMake Error: Could NOT find pybind11`

**Solution**:
```powershell
pip install pybind11
# Verify:
python -c "import pybind11; print(pybind11.__version__)"
```

---

### Issue 4: Wrong CUDA architecture

**Error**: `CUDA error: no kernel image is available for execution`

**Solution**:
Your GPU requires different SM architecture:
- RTX 5060: SM 8.9 (already configured)
- RTX 4090: SM 8.9
- RTX 3090: SM 8.6
- RTX 2080: SM 7.5

Update `CMakeLists.txt` line:
```cmake
set(CMAKE_CUDA_ARCHITECTURES 86)  # Change to your GPU's SM
```

---

## Installation Checklist

Before running build:

- [ ] CUDA Toolkit 12.x installed
- [ ] `nvcc --version` works
- [ ] Visual Studio 2022 installed with C++ workload
- [ ] Can open "x64 Native Tools Command Prompt for VS 2022"
- [ ] CMake 3.18+ installed
- [ ] `cmake --version` works
- [ ] Python 3.10+ installed
- [ ] pybind11 installed: `pip install pybind11`
- [ ] In correct directory: `src\native\build`

---

## Estimated Installation Time

| Component | Download Size | Install Time |
|-----------|--------------|--------------|
| CUDA Toolkit 12.x | ~3.5 GB | 15-20 min |
| Visual Studio 2022 | ~8 GB | 20-30 min |
| CMake | ~50 MB | 2-3 min |
| pybind11 | ~1 MB | < 1 min |
| **Total** | **~11.5 GB** | **40-60 min** |

---

## Skip Native Build (Optional)

If you want to test **Python-only features** without native build:

1. AstroStack algorithms have **NumPy fallbacks**
2. GUI works without CUDA
3. AI agent runs without native module

**Enable fallback mode**:
```python
from astrostack.algorithms.statistics import Statistics

# Will use NumPy instead of native C/CUDA
stats = Statistics(image_data, use_native=False)
```

**Trade-off**: ~10x slower for large images (2048×2048+)

---

## Next Steps

1. **Install prerequisites** (40-60 minutes)
2. **Run build** (5-10 minutes)
3. **Test artifacts** (1 minute)
4. **Continue Phase 2** (quality, registration, stacking)

**Questions?** See:
- CMakeLists.txt for build configuration
- src/native/README.md for detailed native code docs
- PHASE2_KICKOFF.md for next development steps
