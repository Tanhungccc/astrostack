---
tags: [thuat-toan, drizzle]
aliases: [Drizzle, pixfrac, scale]
cap-nhat: 2026-11-11
nguon: [src/astrostack/stacking/drizzle.py, src/astrostack/fits_stack.py]
---

# Drizzle

> [!summary] Ý chính
> Thay vì resample từng frame về lưới chung rồi cộng, drizzle **scatter** từng pixel nguồn (đã biến đổi) lên lưới output mịn hơn, với trọng số diện tích. Kết quả giữ được chi tiết sub-pixel khi có dither.

## Tham số

| Tham số | Nghĩa | Ghi chú |
|---|---|---|
| `pixfrac` | kích thước "giọt" so với pixel nguồn | 0.8–1.0 typical; nhỏ hơn → sắc hơn nhưng nhiễu hơn |
| `scale` | hệ số lưới output | 2 = gấp đôi mỗi chiều |
| `kernel` | `square` (mặc định) hoặc `point` | square = flux-conserving |

## Công thức scatter

Với pixel nguồn tại `(u, v)` sau biến đổi:

```
u' = u · scale
v' = v · scale
ô output = floor(u' + 0.5), floor(v' + 0.5)      # làm tròn nhất quán toàn cục
đóng góp = giá_trị · pixfrac² · weight
```

Output là `sum(đóng góp) / sum(weight)`; pixel không nhận đóng góp nào → `NaN` (đúng semantics "không được phủ").

## Vì sao dùng float64

Cộng dồn hàng trăm nghìn đóng góp nhỏ vào một pixel; float32 tích luỹ sai số đáng kể. Accumulator drizzle là float64, chỉ hạ về float32 khi ghi.

## Trong pipeline CLI

- `_drizzle_tile` chạy theo tile, margin nguồn `⌈pixfrac/2⌉ + 1`.
- Budget riêng: `drizzle_budget = tile_mb · 2 // 5` vì block output tốn `scale²`.
- Đọc rejection mask (sidecar hoặc FITS) để **zero** mẫu bẩn thành NaN trước khi scatter.
- Header: `DRIZZLE`, `DRIZSC`, `DRZPFR`.

## v2 (2026-11-11)

- Core `drizzle_core.py`: counts/cps, exact polygon, CFA routing, band accumulator; driver N frame in-memory `drizzle_stack` + Numba gather (`drizzle_core_numba.py`).
- CLI: `--drizzle --drizzle-engine v2 --register-grbg` → `stack_drizzle_v2` (in-memory cap 100 frame/2,5 GB; >cap chuyển band `drizzle_io` + Numba).
- **Registration**: `--registration-model translation` (mặc định) hoặc **`similarity`** — ECC ±5°/scale 0,90–1,10, affine đầy đủ (rotation) được đưa vào scatter qua `forward_affine_from_source_map`. Guard: mean ECC < `--registration-min-quality` (0,25) → fallback translation **in stderr**, header `REGFALL`.
- **GPU**: `--device cuda` → `drizzle_core_gpu.drizzle_stack_gpu` (CUDA scatter, float64 atomic, exact polygon, CFA theo pixel input); `auto` dùng GPU khi có, fallback Numba **loud**; `DRZBACK=cuda-scatter|numba-gather`. Parity core 1e-6 + `ncont` exact; đo 26,9× vs Numba (20×1024²), 2,9× end-to-end 5 frame, output uint16 bit-identical.
- **GPU band**: `drizzle_fits_reference(backend="cuda")` + `GpuBand` (device accumulator theo band); `--device cuda` trên run >100 frame dùng band CUDA, `auto` giữ Numba vì đo 120×512²: 4,69 s vs 4,90 s (IO-bound). Header `DRZBACK=cuda-band`.
- **Homography (O3, core)**: `DrizzleParams.model="homography"` + ma trận 3×3; core/Numba/GPU chia `w`, affine vẫn bit-exact; parity 3 backend `rtol 1e-6`. Estimator star-DLT (`registration/homography.py`) + `--registration-model homography` (v2 only) + **band out-of-core** đã nối; còn OPEN distortion radial + validate field rộng. Band crop phải **chẵn** khi có CFA (nếu lẻ, parity đổi → R/G/B flip).
- Header: `DRZUNIT/DRZSC/DRZPFR/DRZKRN/NSTACK/REGMODEL/REGQUAL/REGFALL`.
- Đo thật 5 frame M45: ECC 0,140 → fallback đúng (frame shift nhỏ, không đủ texture); synthetic 3° rotation qua e2e, centroid lệch <2 px.

## Ràng buộc

> [!warning] Không dùng drizzle với cfa-split
> Drizzle yêu cầu `--register-grbg` và **không** đi cùng `--cfa-split` (validate chặn). Lý do: drizzle cần pixel đã debayer/remap theo toạ độ RGB; plane super-pixel có hình học khác.

- Nếu không có dither thật, drizzle không tạo thêm thông tin — chỉ làm ảnh mềm hơn.
- `virtual_dither` tạo offset tất định để phá fixed-pattern; đây là mẹo, không thay thế dither quang học.

## Kiểm chứng

- Flux conservation: tổng flux output ≈ tổng flux input (sai số ≤2%).
- PSF không được nở quá 1.05× so với stack trực tiếp.
- `test_drizzle.py`, `test_gpu_drizzle_wsc.py`, `test_wave3_wsc_drizzle.py`, `test_drizzle_core_v2.py`, `test_drizzle_v2_cli.py`, `test_drizzle_gpu_parity.py`.

## Liên kết

- [[registration]] · [[Mô hình tile out-of-core]] · [[Sigma clipping và rejection]] · [[fits_stack]]

> [!question]- Tự kiểm tra
> 1. Vì sao accumulator phải float64?
> 2. Pixel không được phủ nhận giá trị gì?
> 3. Vì sao drizzle không đi cùng cfa-split?
