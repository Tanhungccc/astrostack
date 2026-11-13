---
tags: [kien-truc]
aliases: [Tile model, Out-of-core, TileRegion]
cap-nhat: 2026-11-11
nguon: [src/astrostack/pipeline.py, src/astrostack/fits_stack.py, src/astrostack/atomic_memmap.py]
---

# Mô hình tile out-of-core

> [!summary] Ý chính
> Không bao giờ có "cả ảnh" trong RAM. Có **một dải hàng** (tile) đi qua toàn bộ pipeline, và **một memmap** giữ kết quả trên đĩa. Mọi thứ khác là hệ quả.

## Hợp đồng tile

`pipeline.py` định nghĩa 3 thứ không thể thương lượng:

| Thành phần | Hợp đồng |
|---|---|
| `TileRegion` | `y_start < y_end`, `x_end` mặc định = width; sai → `StackError` |
| `_validate_tile` | ndim 2 hoặc 3, **dtype float**, shape không gian khớp region |
| `TilePipeline.run` | mỗi operation validate input *và* output; shape cuối phải khớp `expected_shape` |

Hệ quả: một operation không được "âm thầm" đổi kích thước tile. Nếu cần đổi, khai báo `output_region`.

## Ba kiểu ghi nhớ frame

| Kiểu | Ai dùng | Bộ nhớ | Ghi chú |
|---|---|---|---|
| Streaming (sum, count) | `mean` | O(tile) | `add_frame_batch` gộp H2D |
| Moment (mean, M2) | `sigma-clip` | O(tile) | `sigma_iterations + 1` lượt đọc |
| Buffer cả cube | `median`, `winsorized`, `weighted_sigma_clip`, `linear-fit`, Siril methods | O(N × tile) | tile bị **co lại** theo số frame |

## Tile to hay nhỏ: công thức chọn

- `_tile_height(width, requested_rows, tile_mb, backend)` cho method streaming.
- `_stack_tile_shape(..., frame_count, robust)` cho method buffered: dành `frame_count × 8 B` (CUDA) hoặc `6 B` (CPU) **mỗi sample**.
- `--tile-mb auto` → `calculate_optimal_tile_size` nhắm ~90% bộ nhớ trống.

> [!danger] Bẫy lịch sử: 96 vs 8
> Từng khai báo `bytes_per_sample = 96/64` (quá cao) → 412 frame rơi xuống **tile 1 hàng** → 11.520 tile → ước tính 74 giờ. Sửa về `8/6` (float32 cube + bool mask) là hết. Nếu thấy tile cao bất thường, kiểm tra hệ số này trước.

## Vòng đời một tile (engine CLI)

```
read tile (threads, LRU _cached_read_tile)
  → calibrate (bias/dark/flat)
  → cosmetic (hot/warm pixel)
  → debayer hoặc cfa-split
  → remap (translation/similarity)
  → combine
  → result_map[y0:y1, x0:x1] = tile      # memmap (3,H,W) float32
  → checkpoint atomic sau mỗi tile
```

## Checkpoint & resume

- 3 file cạnh output, tên hash SHA-256 20 ký tự: `.work.dat`, `.checkpoint.json`, `.staged.fits`.
- `_checkpoint_config` fingerprint toàn bộ input + master (**path, size, mtime_ns**) + mọi tham số → đổi 1 byte là resume bị chặn.
- `_write_checkpoint` = tmp + `fsync` + `os.replace` → atomic.
- `AtomicMemmap(cleanup_on_error=False)` cho work memmap: **phải sống sót** khi run bị kill.

## Vì sao kết quả là channels-first

`np.moveaxis(stacked_tile, -1, 0)` khi ghi. Lý do: FITS/Astropy và toàn bộ postprocess giả định `(3,H,W)`. Nhưng trong tile, dữ liệu là `(rows, cols, 3)` để combine theo trục frame. Đây là nguồn của [[Hai layout ảnh]].

## Bẫy

- **Tile ownership**: mỗi worker chỉ được ghi `[row_start,row_end)`; `_assert_tile_ownership` kiểm tra. Đừng bỏ assert để "nhanh".
- **NaN ngoài biên** là hợp lệ (pixel không được sample), không phải lỗi.
- **Resume + status.jsonl**: step có thể đi ngược sau resume; analyzer phải cắt tại resume boundary cuối.

## Liên kết

- [[Luồng 14 giai đoạn]] · [[Sigma clipping và rejection]] · [[fits_stack]] · [[TileStacker]]
- [[Hai layout ảnh]] · [[Telemetry và chẩn đoán]]

> [!question]- Tự kiểm tra
> 1. Vì sao `median` cần tile nhỏ hơn `mean` với cùng `--tile-mb`?
> 2. Điều gì xảy ra nếu bỏ `cleanup_on_error=False` trên work memmap?
> 3. Tại sao output cuối là `(3,H,W)` dù tile là `(H,W,3)`?
