# AstroStack Native Extensions

C++/CUDA native extensions for AstroStack astronomical image processing.

## Overview

This module provides high-performance native implementations of core algorithms using C++17 and CUDA for GPU acceleration.

### Features

- **CUDA Support**: Optimized for NVIDIA RTX GPUs (architecture 8.9 - Ada Lovelace)
- **Python Bindings**: pybind11 integration for seamless Python interop
- **Tiled Processing**: Memory-efficient processing of large FITS images
- **Modular Design**: Shared core library + Python module

## Requirements

### Build Tools
- **CMake** 3.18 or newer
- **C++ Compiler**: 
  - Windows: Visual Studio 2019/2022 (MSVC v142/v143)
  - Linux: GCC 9+ or Clang 10+
- **CUDA Toolkit** 11.8 or newer (for GPU support)
- **Python** 3.9+

### Python Dependencies
```bash
pip install pybind11 numpy
```

## Build Instructions

### Windows (Visual Studio)

1. **Open Developer Command Prompt**:
   ```cmd
   # Visual Studio 2022
   "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
   ```

2. **Configure with CMake**:
   ```cmd
   cd D:\tập code\AstroStack\src\native
   mkdir build
   cd build
   cmake .. -G "Visual Studio 17 2022" -A x64 ^
       -DCMAKE_CUDA_ARCHITECTURES=89 ^
       -Dpybind11_DIR=%PYTHONPATH%\Lib\site-packages\pybind11\share\cmake\pybind11
   ```

3. **Build**:
   ```cmd
   cmake --build . --config Release
   ```

4. **Install** (optional):
   ```cmd
   cmake --install . --prefix ..\..\..
   ```

### Linux

1. **Configure**:
   ```bash
   cd src/native
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_CUDA_ARCHITECTURES=89
   ```

2. **Build**:
   ```bash
   make -j$(nproc)
   ```

3. **Install**:
   ```bash
   make install
   ```

### macOS (CPU only)

```bash
cd src/native
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_ENABLED=OFF
make -j$(sysctl -n hw.ncpu)
```

### Windows/Linux CPU-only native backend

CUDA is optional. On machines without an NVIDIA GPU or CUDA toolkit, build
the CPU statistics extension with:

```powershell
cmake -S src/native -B src/native/build-cpu -DASTROSTACK_ENABLE_CUDA=OFF `
    -Dpybind11_DIR="<pybind11 CMake directory>"
cmake --build src/native/build-cpu --config Release --target astrostack_native
```

Place the generated `astrostack_native*.pyd`/`*.so` and
`astrostack_core.dll`/`*.so` on the Python module path. AstroStack will
import it automatically; `has_cuda()` returns `False`, while CPU MAD, BWMV,
IKSS, and statistics implementations remain available. If the extension is
not installed, AstroStack continues using its Python fallback.

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `CMAKE_CUDA_ARCHITECTURES` | `89` | CUDA architecture (89=RTX 5060) |
| `CMAKE_BUILD_TYPE` | `Release` | Build type (Debug/Release) |
| `CUDA_ENABLED` | `ON` | Enable CUDA support |
| `BUILD_TESTS` | `OFF` | Build test executables |

## Output Structure

After building:
```
build/
├── astrostack/
│   └── native.pyd          # Python extension (Windows)
│   └── native.so           # Python extension (Linux)
├── astrostack_core.dll     # Core library (Windows)
├── astrostack_core.so      # Core library (Linux)
└── test_native_build.exe   # Test executable
```

## Testing the Build

### Quick Test
```bash
cd build
.\test_native_build.exe      # Windows
./test_native_build           # Linux
```

### Python Import Test
```python
import sys
sys.path.insert(0, 'D:/tập code/AstroStack/src/native/build')
import astrostack.native as native

print(native.__version__)
print(native.cuda_available())
```

## Troubleshooting

### CUDA Architecture Mismatch
If you have a different GPU, update `CMAKE_CUDA_ARCHITECTURES`:
- RTX 4090/4080: `89`
- RTX 3090/3080: `86`
- RTX 2080 Ti: `75`
- GTX 1080 Ti: `61`

Check your GPU architecture:
```python
import torch
print(torch.cuda.get_device_capability())  # e.g., (8, 9) -> use 89
```

### pybind11 Not Found
```bash
pip install pybind11
python -c "import pybind11; print(pybind11.get_cmake_dir())"
```

Set explicitly:
```bash
cmake .. -Dpybind11_DIR="<path from above>"
```

### CUDA Toolkit Not Found
Ensure `nvcc` is in PATH:
```bash
where nvcc              # Windows
which nvcc              # Linux
```

Set CUDA path explicitly:
```bash
cmake .. -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin/nvcc.exe"
```

### Link Errors on Windows
Ensure you're using the correct Visual Studio architecture:
- Use `x64 Native Tools Command Prompt`
- Or run `vcvars64.bat` before cmake

## Development

### Adding New Source Files

1. Edit `CMakeLists.txt`:
```cmake
set(CORE_SOURCES
    src/core/memory.cu
    src/core/utils.cpp
    src/core/your_new_file.cpp  # Add here
)
```

2. Rebuild:
```bash
cmake --build build --config Release
```

### Debug Build

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
cmake --build . --config Debug
```

### Verbose Build Output

```bash
cmake --build . --verbose
# or on Windows:
cmake --build . --config Release -- /verbosity:detailed
```

## Integration with AstroStack

The built module will be importable from Python:

```python
from astrostack import native

# Use native backend
result = native.process_tile(data, operation='calibrate')
```

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later)

## Credits

- **pybind11**: Python bindings
- **CUDA Toolkit**: GPU acceleration
- **CMake**: Build system
