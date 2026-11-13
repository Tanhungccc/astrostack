---
tags: [module, gpu]
aliases: [gpu, CuPy, CUDA]
cap-nhat: 2026-11-11
nguon: [src/astrostack/gpu/, AGENTS.md, docs/03_PARITY/SIRIL_PARITY.md]
---

# gpu

> [!summary] Vai trò
> Toàn bộ đường CUDA dùng **CuPy** (RawKernel/RawModule + NVRTC tại chỗ). Không còn native C/C++ — đã gỡ 2026-11-05 vì chậm hơn NumPy và không ai dùng.

## Thành phần

| File | Việc |
|---|---|
| `gpu/__init__.py` | probe, pool cap, `pool_guard`, `adaptive_backend`, patch NVRTC C++17 |
| `gpu/registration_gpu.py` | phase batch, cosmetic + superpixel trên device, warp |
| `gpu/stacking_gpu.py` | `StreamingStack` (non-parity, thử nghiệm) |
| `gpu/debayer_gpu.py` | debayer batch |
| `gpu/quality_gpu.py` | star detection/quality batch |
| `gpu/warp_kernels.py` | kernel warp Keys-cubic |

## Chính sách (ADR 2026-11-07)

- Đường mặc định: **CuPy RawKernel/RawModule + NVRTC trong source** (không cần CUDA SDK).
- Một kernel chỉ được bật khi: **≥2× canary**, **parity ≤1e-6**, **fallback ồn ào**.
- `nvcc 13.4` + MSVC 2022 có sẵn nhưng T3 (biên dịch offline) **hoãn**.
- "Naive C chậm hơn NumPy" (2026-11-05) là do **thuật toán** (qsort vs introselect), không phải do ngôn ngữ. Đừng dùng nó để biện minh bỏ GPU.

## Pool & bộ nhớ

```python
estimate_memory_cap_bytes(tile_mb, total_mb, headroom_mb=...)  # min(90% VRAM, tile+headroom)
pool_used_mb()      # bytes đang dùng
pool_guard(label)   # đo trước/sau, xả khi >90% cap và đang tăng
```

`pool_guard` là lưới an toàn chống fragment/leak; telemetry `gpu_pool` ghi `used_mb`, `freed`.

## Bẫy

> [!danger] Probe không khởi tạo CudaBackend = đo sai
> Pool cap import-time ~512 MiB → OOM → **fallback CPU im lặng** → "parity 0.0000 px" giả. Mọi benchmark phải mirror production (`CudaBackend.__init__`).

- `_patch_nvrtc_cxx17` idempotent nhưng phải chạy **trước** compile kernel đầu tiên.
- Kernel compile lần đầu tốn ~1 s; cache theo process. Đừng tạo kernel trong vòng lặp tile.
- `cp.asarray` mỗi frame vẫn là chi phí thật (R1) — batch là cách giảm, không phải "vứt thêm GPU".

## Test bảo vệ

`test_gpu_defaults.py`, `test_bench_canary.py`, `test_fused_warp_parity.py`, `test_gpu_drizzle_wsc.py`, `test_registration_gpu_batch.py`.

## Liên kết

- [[backends]] · [[Dispatcher thiết bị và fallback]] · [[registration]] · [[Nợ kỹ thuật và rủi ro]]

> [!question]- Tự kiểm tra
> 1. Ba điều kiện để một kernel GPU được bật là gì?
> 2. Vì sao probe thiếu init lại cho kết quả sai?
> 3. Pool guard xả khi nào?
