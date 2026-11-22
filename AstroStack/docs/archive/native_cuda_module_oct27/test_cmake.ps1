# CMake Configuration Test

Write-Host "=== CMake Configuration Test ===" -ForegroundColor Cyan

$loc = Get-Location
Set-Location "D:\tập code\AstroStack\src\native"

if (Test-Path "build_test") {
    Remove-Item -Recurse -Force "build_test"
}

New-Item -ItemType Directory -Path "build_test" | Out-Null
Set-Location "build_test"

Write-Host "Running cmake..." -ForegroundColor Yellow

cmake .. -G "Visual Studio 17 2022" -A x64

if ($LASTEXITCODE -eq 0) {
    Write-Host "" 
    Write-Host "[OK] Configuration SUCCESSFUL" -ForegroundColor Green
    
    if (Test-Path "astrostack_native.sln") {
        Write-Host "[OK] Solution file created" -ForegroundColor Green
    }
    
    if (Test-Path "CMakeCache.txt") {
        Write-Host "[OK] CMake cache created" -ForegroundColor Green
    }
    
    Write-Host ""
    Write-Host "Ready to build!" -ForegroundColor Cyan
} else {
    Write-Host ""
    Write-Host "[FAIL] Configuration FAILED" -ForegroundColor Red
}

Set-Location $loc
