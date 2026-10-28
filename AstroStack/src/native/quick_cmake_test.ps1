# Quick CMake Configuration Test
# Tests CMake configuration without full build

Write-Host "=== Quick CMake Configuration Test ===" -ForegroundColor Cyan
Write-Host ""

$originalLocation = Get-Location
Set-Location "D:\tập code\AstroStack\src\native"

# Clean previous test
if (Test-Path "build_test") {
    Remove-Item -Recurse -Force "build_test"
}
New-Item -ItemType Directory -Path "build_test" | Out-Null

Write-Host "Testing CMake configuration..." -ForegroundColor Yellow
Set-Location "build_test"

try {
    # Try configuration
    $output = cmake .. -G "Visual Studio 17 2022" -A x64 2>&1
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ CMake configuration SUCCESS" -ForegroundColor Green
        Write-Host ""
        Write-Host "Configuration summary:" -ForegroundColor Cyan
        
        # Check what was found
        $output | Select-String "Found" | ForEach-Object {
            Write-Host "  $_" -ForegroundColor White
        }
        
        Write-Host ""
        Write-Host "Generated files:" -ForegroundColor Cyan
        if (Test-Path "astrostack_native.sln") {
            Write-Host "  ✓ Visual Studio solution created" -ForegroundColor Green
        }
        if (Test-Path "CMakeCache.txt") {
            Write-Host "  ✓ CMake cache created" -ForegroundColor Green
            
            # Extract key settings
            $cache = Get-Content "CMakeCache.txt"
            $cuda_arch = $cache | Select-String "CMAKE_CUDA_ARCHITECTURES"
            if ($cuda_arch) {
                Write-Host "  CUDA Architecture: $($cuda_arch[0])" -ForegroundColor Cyan
            }
        }
        
        Write-Host ""
        Write-Host "Ready to build with:" -ForegroundColor Yellow
        Write-Host "  cmake --build . --config Release" -ForegroundColor White
    } else {
        Write-Host "✗ CMake configuration FAILED" -ForegroundColor Red
        Write-Host ""
        Write-Host "Error output:" -ForegroundColor Red
        $output | Write-Host
    }
} catch {
    Write-Host "✗ Exception during configuration: $($_.Exception.Message)" -ForegroundColor Red
} finally {
    Set-Location $originalLocation
}

Write-Host ""
