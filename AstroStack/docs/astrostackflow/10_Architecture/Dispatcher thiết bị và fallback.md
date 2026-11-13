---
tags: [kien-truc, gpu]
aliases: [Dispatcher, Fallback, device.py]
cap-nhat: 2026-11-11
nguon: [src/astrostack/device.py, src/astrostack/backends.py, src/astrostack/gpu/__init__.py, docs/11_PIPELINE_STAGES.md]
---

# Dispatcher thiết bị và fallback

> [!summary] Ý chính
> `detect_device → adaptive_config → create_backend`. Fallback được phép, nhưng **phải ồn ào**: telemetry + notice, không bao giờ im lặng đổi kết quả.

## Chuỗi quyết định

```
detect_device()        # RAM (psutil) + VRAM (CuPy probe) + số core
   ↓
adaptive_config(info)  # tile_mb ~ 1/4 VRAM free, clamp [32,1024] CUDA / [64,512] CPU
   ↓                   # workers = cores - 1
create_backend("auto" | "cpu" | "cuda")
```

| Tình huống | Hành vi đúng |
|---|---|
| `--device auto`, CUDA init fail | notice + chạy CPU |
| `--device cuda` tường minh, init fail | **raise** `BackendError` |
| CUDA OOM giữa chừng | giảm đôi `chunk_rows`, tối đa **4 lần** (`_OOM_MAX_HALVINGS`) |
| Hết 4 lần | chuyển **toàn bộ phần còn lại** sang CPU, dựng lại combiner, `STACKDEV` hạ |
| Lỗi lập trình (`StackError`, `OSError`, `ValueError`) | raise ngay, **không retry mù** |

Phân loại bằng `_is_out_of_memory` và `_is_programming_error`. `OSError` (đĩa đầy, file bị khoá) **không** phải backend failure — từ 2026-11-11 nó raise thay vì retry CPU; `opt_wmean` GPU→CPU in stderr + `opt_wmean_cpu_fallback`; pool `free_all_blocks()` fail → `vram_pool_free_failed`.

## Ba tầng chống OOM

1. **Chọn tile theo bộ nhớ trống** (`calculate_optimal_tile_size`, nhắm 90%).
2. **Giảm chunk khi OOM** — telemetry `oom_fallback` ghi `tile_mb 64→32→16`.
3. **Pool guard** — `gpu.pool_guard(label, threshold=0.9)` đo `used_bytes` trước/sau mỗi tile; nếu vượt 90% cap **và** đang tăng → `free_all_blocks()`, `stats["freed"]=True`, phát telemetry `gpu_pool`.

## Bài học pool cap 512 MiB

`CudaBackend.__init__` từng để cap mặc định 512 MiB → CuPy ném OOM dù VRAM còn 7 GB → rơi vào CPU mà không ai biết. Fix: cap = `min(90% VRAM, tile + headroom)`. Đây là ví dụ mẫu của **silent fallback**: kết quả vẫn ra, nhưng chậm gấp nhiều lần và không có cảnh báo.

> [!warning] Đo lại sau khi sửa
> Probe F50 từng báo "parity 0.0000px" **giả** vì chạy không qua `CudaBackend.__init__` → pool cap nhỏ → OOM → CPU. Mọi benchmark GPU phải mirror production init.

## Hợp đồng backend

Xem [[backends]]: mọi biến thể `*_batch` / `*_device` chỉ được là **wrapper hiệu năng** — cùng thống kê, khác cách nhóm phép cộng float64. Nếu khác kết quả, đó là bug.

## Liên kết

- [[gpu]] · [[backends]] · [[Mô hình tile out-of-core]] · [[Telemetry và chẩn đoán]]
- [[Coding doctrine]] §5 — no silent fallback

> [!question]- Tự kiểm tra
> 1. Khác biệt giữa `auto` và `cuda` khi CUDA init fail?
> 2. Pool guard dựa vào hai điều kiện nào để xả?
> 3. Vì sao "stack vẫn ra ảnh" chưa chứng minh GPU đã chạy?
