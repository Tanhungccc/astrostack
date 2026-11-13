---
tags: [van-hanh]
aliases: [Commands, Lệnh, Cheat sheet]
cap-nhat: 2026-11-12
nguon: [AGENTS.md, pyproject.toml, docs/02_OPERATIONS/OPERATIONS.md]
---

# Lệnh chạy thường dùng

> [!tip] PowerShell
> AGENTS.md viết theo kiểu POSIX (`PYTHONPATH=src cmd`). Trên PowerShell 5.1 dùng `$env:PYTHONPATH="src"` **trước** lệnh, hoặc chạy từ repo root vì `pyproject.toml` đã khai `pythonpath = ["src"]` cho pytest.

## Test

```powershell
cd AstroStack
# Đặt CUDA_PATH trước, nếu không test GPU sẽ skip (5 vs 23 skipped)
$env:CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'
py -3.13 -m pytest -q
py -3.13 -m pytest tests/test_preview.py -q
py -3.13 -m pytest "tests/test_preview.py::test_rgb_preview_is_bounded_and_does_not_modify_fits_pixels" -q
py -3.13 -m pytest -q --collect-only     # đếm test, không chạy
```

## CLI

```powershell
$env:PYTHONPATH="src"
py -3.13 -m astrostack.cli stack test5 test5_out.fits `
  --register-grbg --registration-model translation --overwrite --tile-mb 64
```

Các lệnh: `stack`, `master`, `postprocess`, `preview`, `color-calibrate`, `quality`, `optimize`, `info`.
Entry point sau khi install: `astrostack`, `astrostack-adv`, `astrostack-gui`.

## GUI

```powershell
$env:PYTHONPATH="src"
py -3.13 -m astrostack.gui.main_window
```

## Build exe

```powershell
$env:PYTHONUTF8="1"
py -3.13 build_exe.py
```

Nếu báo "not empty": xoá `dist/AstroStack` rồi build lại.

## Test với dữ liệu thật (5 frame M45)

```powershell
mkdir test5
# copy 5 file .fit đầu tiên từ:
# D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub
py -3.13 -m astrostack.cli stack test5 test5_out.fits `
  --register-grbg --registration-model translation --overwrite --tile-mb 64
```

Kiểm tra: mean 3 kênh cân bằng (không cast), preview thấy cấu trúc.

## Job dài (train / stack 800+ frame)

Phải launch **console-detached**:

```text
astro_models/_launch_detached.py  +  _supervise.sh
```

Không launch từ shell bạn sẽ đóng — MKL abort `forrtl: error (200)`.

## Liên kết

- [[Runtime và môi trường]] · [[Kiểm thử và golden tests]] · [[Dữ liệu thật và quy trình kiểm chứng]]
- [[Gotchas#Vận hành]]

> [!question]- Tự kiểm tra
> 1. Vì sao pytest không cần `PYTHONPATH` thủ công?
> 2. Lệnh nào đếm test mà không chạy?
> 3. Job train phải launch thế nào?
