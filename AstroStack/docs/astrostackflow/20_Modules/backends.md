---
tags: [module, gpu]
aliases: [backends.py, CpuBackend, CudaBackend]
cap-nhat: 2026-11-11
nguon: [src/astrostack/backends.py, src/astrostack/pipeline.py]
---

# backends

> [!summary] Vai trò
> Cài đặt **cùng một giao thức accumulator** cho numpy và CuPy. Đây là nơi duy nhất được biết "đang chạy trên thiết bị nào".

## Giao thức (Protocol `TileAccumulationBackend`)

```python
create_accumulator(shape) -> acc
add_frame(acc, frame)                 # streaming mean
create_moment_accumulator(shape)      # sigma-clip
add_moment_frame(acc, frame, *, center, spread, sigma_low, sigma_high)
finish_moments(acc) -> (mean, spread)
winsorized_sigma_stack(frames, *, sigma_low, sigma_high)
release(acc)
```

Biến thể tuỳ chọn (getattr-optional, **chỉ là wrapper hiệu năng**):

| Method | Ý nghĩa |
|---|---|
| `recommended_batch_size(shape)` | số frame gom mỗi lần upload |
| `add_frame_batch` / `add_moment_batch` | 1 H2D cho cả lô |
| `add_frame_batch_device` / `add_moment_batch_device` | lô đã ở device, không round-trip |
| `calibrate_batch` / `calibrate_batch_device` | calibrate cả lô trên GPU |
| `fused_grbg_prep_batch` | calibrate + cosmetic + debayer 1 lần |
| `warp_device_batch` | warp Keys-cubic giữ kết quả trên device |
| `opt_wmean_combine` | optimal weighted mean trên device |

## Hợp đồng bất biến

> [!important] Batch chỉ đổi *cách cộng*, không đổi *cái gì bị loại*
> `add_moment_batch` phải cho cùng mean/spread như `add_moment_frame`. Khác biệt duy nhất được phép: thứ tự nhóm phép cộng float64. Có test parametrized batch 1/3/7/24.

## CudaBackend

- `__init__` probe NVRTC (patch C++17), đặt pool cap = `min(90% VRAM, tile + headroom)`.
- `recommended_batch_size` giữ headroom VRAM.
- `opt_wmean_combine` port từ CPU, **bit-identical** (max|diff| = 0.0000 trong đo 2026-11-06), nhanh 3.7× E2E.
- OOM phân loại ở `_is_cuda_out_of_memory`; drain pool ở `_drain_cuda_pool`.

## Bẫy

- `cp.asarray(...)` **mỗi frame/tile** vẫn còn trong vài nhánh — chưa reuse buffer (R1, xem [[Nợ kỹ thuật và rủi ro]]).
- Đừng bao giờ trả numpy từ một hàm `*_device` — làm mất tác dụng của cả chuỗi.
- `float32` là dtype làm việc; accumulator moment dùng float64 cho tổng.

## Test bảo vệ

`test_gpu_defaults.py`, `test_optwmean_gpu_parity.py`, `test_fused_warp_parity.py`, `test_sigma_clip_global_parity.py`, `test_backend_policy.py`.

## Liên kết

- [[gpu]] · [[Dispatcher thiết bị và fallback]] · [[TileStacker]] · [[fits_stack]]

> [!question]- Tự kiểm tra
> 1. Vì sao biến thể batch không được đổi kết quả rejection?
> 2. Pool cap được tính từ đâu?
> 3. Hàm `*_device` trả về gì và vì sao?
