---
tags: [van-hanh, moi-truong]
aliases: [Runtime, Python 3.13, Môi trường]
cap-nhat: 2026-11-12
nguon: [AGENTS.md, pyproject.toml]
---

# Runtime và môi trường

> [!danger] Luật số 1: không bao giờ gõ `python`
> `python` trỏ vào một bản 3.13 **không có dependency**. Luôn dùng `py -3.13`.

## Ba runtime

| Lệnh | Trạng thái | Dùng cho |
|---|---|---|
| **`py -3.13`** | **primary** — full stack | mọi việc thật: test, CLI, GUI, GPU |
| `py -3.15` | CPU-only bench | xem trước drift phiên bản tương lai |
| `py -3.10` | legacy GPU | giữ chạy được, không còn primary |

Đường dẫn thực tế của 3.13 trên máy này:
`C:\Users\LENOVO\AppData\Local\Programs\Python\Python313\python.exe` (Python 3.13.17).

## Stack của 3.13

| Thành phần | Phiên bản / ghi chú |
|---|---|
| numpy, scipy, astropy, opencv, scikit-image | core |
| `cupy-cuda12x` | 14.2 → RTX 5060 |
| PySide6 | GUI |
| `onnxruntime-gpu` | denoise |
| torch | 2.11+cu128 (Alcyone) |
| numba | fast kernels |

3.15 **chưa có** wheel cupy/PySide6/onnxruntime → chỉ CPU bench (441 passed, 2 GUI error ở lần đo cũ).

## Biến môi trường

| Biến | Tác dụng |
|---|---|
| `ASTROSTACK_MAX_OPEN` | budget file descriptor (mặc định 96) |
| `ASTROSTACK_GAIA_OFFLINE` | `1`: PCC dùng cache Gaia như-không-ước lượng (sparse cache trả nguyên, KHÔNG fallback TAP — chế độ offline/air-gapped/test) |
| `ASTROSTACK_GPU` | tắt GPU (`0`) |
| `PYTHONUTF8=1` | bắt buộc khi chạy `torch.onnx.export` (in "✅") |
| `PYTHONPATH=src` | để `python -m astrostack...` không cần install |
| `CUDA_PATH` | **thiếu → test GPU skip thay vì chạy**: cùng repo ra `5 skipped` hoặc `23 skipped`; chênh lệch đó là GPU test, không phải test mới. Giá trị: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4` |

> [!warning] `python -I` bỏ qua biến môi trường
> `-I` (isolated) không đọc `PYTHONUTF8` → `UnicodeEncodeError: cp1252` khi export ONNX. Đừng dùng `-I` cho job đó.

## Trạng thái test

- 2026-11-06: **863 passed / 0 failed** (theo AGENTS).
- 2026-11-12: **1415 passed / 1 failed / 5 skipped** (784 s). Fail duy nhất `test_gaia_cache_selection.py` — Gaia TAP trả 500 rồi 429 (**mạng**, không phải code). Log `reports/beauty_20261111/full_suite_p9.log`.
- 2026-11-12: `pytest --collect-only` → **1421 collected**.
- Cây làm việc đang **dirty** (HEAD `1a145b1`, 2026-11-10) — đừng giả định clean.

## Liên kết

- [[Lệnh chạy thường dùng]] · [[Kiểm thử và golden tests]] · [[Gotchas]]

> [!question]- Tự kiểm tra
> 1. Vì sao `python` bị cấm?
> 2. Biến nào giới hạn số file FITS mở đồng thời?
> 3. Vì sao `python -I` phá export ONNX?
