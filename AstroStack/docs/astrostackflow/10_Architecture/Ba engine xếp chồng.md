---
tags: [kien-truc, canh-bao]
aliases: [3 stacking engines, Ba engine]
cap-nhat: 2026-11-12
nguon: [src/astrostack/fits_stack.py, src/astrostack/stacking/pipeline.py, src/astrostack/gpu/stacking_gpu.py, src/astrostack/integration/pipeline.py]
---

# Ba engine xếp chồng

> [!warning] Sự thật khó chịu
> Repo có **ba** đường combine khác nhau. Chúng *không* parity với nhau. Sửa một engine **không** làm engine kia đúng.

| # | Engine | File | Dùng bởi | Đặc điểm |
|---|---|---|---|---|
| 1 | **Tile engine** | `fits_stack.py` + `backends.py` + `TileStacker` | CLI `astrostack stack` (production) | out-of-core, streaming/buffered, checkpoint, rejection map, drizzle |
| 2 | **In-memory pipeline** | `stacking/pipeline.py` (`StackingPipeline`) | `astrostack-adv`, GUI, tests nhỏ | nạp cả cube vào RAM, API sạch, dễ đọc |
| 3 | **StreamingStack** | `gpu/stacking_gpu.py` | thử nghiệm GPU | **tự ghi non-parity** trong docstring; đừng dùng làm chuẩn |
| 4 | **Fused frame-major** | `stacking/fused_gpu.py` | bench only (chưa có flag CLI) | nhanh nhất, O(1) memory, kappa-sigma 2 pass, **thiếu normalize** |

> [!note] Đã có đường thứ tư (2026-11-12)
> [[Fused engine (frame-major)]] (`stacking/fused_gpu.py`) là engine frame-major:
> nhanh nhất repo (1,80–1,90 s / 50 frame 4K) nhưng **chưa wire vào CLI** và còn
> thiếu normalize frame. Nó *chưa* phải engine production.

## Vì sao không hợp nhất ngay

- Engine 1 có hợp đồng riêng: thứ tự đọc tuần tự, tile ownership, checkpoint hash, saturation counting theo band.
- Engine 2 có API `StackMethod` enum và kết quả `StackingResult` — khác kiểu dữ liệu.
- Hợp nhất chỉ được phép khi có **parity test chứng minh** (doctrine §7). Chưa có.

## Quy tắc thực hành

1. **Sửa hành vi production → sửa engine 1.** Engine 2 chỉ để test/CLI phụ.
2. **Thêm method mới** → implement trong `fits_stack._make_tile_combiner`, thêm vào `_STACK_COMBINE_METHODS`, rồi test ở `tests/test_combine_methods.py`.
3. **Đừng "dọn dẹp" bằng cách gọi engine 2 từ engine 1.** Nó phá streaming và làm hỏng resume.
4. Nếu buộc phải chạm `gpu/stacking_gpu.py`: đọc docstring non-parity trước, và không quảng cáo nó là đường chính.

## Bằng chứng phân biệt

- Engine 1 dùng `TileStacker` (streaming moment) hoặc combiner buffer (`_MedianTileCombiner`, `_WeightedSigmaClipTileCombiner`…).
- Engine 2 dùng `SigmaRejection`, `MedianStacker`, `WeightedStacker`, `DrizzleResampler` trong `stacking/`.
- Engine 3 dùng `StreamingStack.add` / `add_pass2` (2 lượt).

## Liên kết

- [[fits_stack]] · [[TileStacker]] · [[gpu]] · [[Kiến trúc tổng thể]] · [[Fused engine (frame-major)]]
- [[Coding doctrine]] §7 — one-algorithm-one-implementation *chỉ sau parity*

> [!question]- Tự kiểm tra
> 1. Engine nào là "sự thật" cho CLI production?
> 2. Vì sao không thể hợp nhất engine 1 và 2 ngay hôm nay?
> 3. StreamingStack khác gì về số lượt đọc frame?
