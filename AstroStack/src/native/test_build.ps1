# Test Build Script for AstroStack Native Extensions
# This script verifies the CMake build system setup

Write-Host "AstroStack Native Build Test" -ForegroundColor Cyan
Write-Host "============================" -ForegroundColor Cyan
Write-Host ""

# Check toolchain
Write-Host "Checking toolchain..." -ForegroundColor Yellow
$tools = @{
    "cmake" = "cmake --version 2>&1 | Select-Object -First 1"
    "nvcc" = "nvcc --version 2>&1 | Select-String 'release' | Select-Object -First 1"
    "python" = "python --version"
    "cl" = "cl 2>&1 | Select-String 'Microsoft' | Select-Object -First 1"
}

foreach ($tool in $tools.Keys) {
    try {
        $result = Invoke-Expression $tools[$tool]
        Write-Host "  ✓ $tool : $result" -ForegroundColor Green
    } catch {
        Write-Host "  ✗ $tool : NOT FOUND" -ForegroundColor Red
    }
}

# Check pybind11
Write-Host ""
Write-Host "Checking pybind11..." -ForegroundColor Yellow
try {
    $pybind11_dir = python -c "import pybind11; print(pybind11.get_cmake_dir())" 2>&1
    Write-Host "  ✓ pybind11 CMake dir: $pybind11_dir" -ForegroundColor Green
} catch {
    Write-Host "  ✗ pybind11 not found - run: pip install pybind11" -ForegroundColor Red
    exit 1
}

# Check CUDA
Write-Host ""
Write-Host "Checking CUDA..." -ForegroundColor Yellow
try {
    $cuda_version = nvcc --version 2>&1 | Select-String "release" | ForEach-Object { $_.ToString() }
    Write-Host "  ✓ CUDA: $cuda_version" -ForegroundColor Green
    
    # Check GPU architecture
    $gpu_check = python -c @"
try:
    import torch
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        print(f'GPU architecture: {cap[0]}{cap[1]}')
    else:
        print('No CUDA GPU detected')
except:
    print('torch not installed - assuming RTX 5060 (89)')
"@
    Write-Host "  $gpu_check" -ForegroundColor Cyan
} catch {
    Write-Host "  ⚠ CUDA not found - CPU-only build" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Build structure created:" -ForegroundColor Yellow
$files = @(
    "src/native/CMakeLists.txt",
    "src/native/README.md",
    "src/native/include/astrostack/common.h",
    "src/native/src/core/utils.cpp",
    "src/native/src/core/memory.cu",
    "src/native/src/bindings/module.cpp",
    "src/native/test/test_build.cpp"
)

foreach ($file in $files) {
    if (Test-Path $file) {
        Write-Host "  ✓ $file" -ForegroundColor Green
    } else {
        Write-Host "  ✗ $file MISSING" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Open x64 Native Tools Command Prompt for VS 2022"
Write-Host "  2. cd src\native"
Write-Host "  3. mkdir build && cd build"
Write-Host "  4. cmake .. -G ""Visual Studio 17 2022"" -A x64"
Write-Host "  5. cmake --build . --config Release"
Write-Host "  6. .\Release\test_native_build.exe"
Write-Host ""
Write-Host "Or use the automated build command:"
Write-Host "  cd src\native && mkdir -Force build && cd build && cmake .. && cmake --build . --config Release"
