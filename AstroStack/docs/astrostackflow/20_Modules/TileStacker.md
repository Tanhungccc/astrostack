---
tags: [module, thuat-toan]
aliases: [TileStacker, pipeline.py tile]
cap-nhat: 2026-11-11
nguon: [src/astrostack/pipeline.py]
---

# TileStacker

> [!summary] Vai trò
> Bộ máy combine **streaming** cho `mean`, `sigma-clip`, `winsorized-sigma`. Không giữ cube; chỉ giữ moment. Là "trái tim" của [[fits_stack]] ở đường phổ biến nhất.

## Ba thứ trong file

| Thành phần | Nhiệm vụ |
|---|---|
| `TileRegion` | mô tả dải hàng, validate biên |
| `TilePipeline` | chạy chuỗi `TileOperation`, validate shape/dtype từng bước |
| `TileStacker` | combine theo method, gọi backend |

## Cơ chế sigma-clip (quan trọng nhất)

```
pass 0:  cộng dồn mọi frame            → center0 = mean, spread0
pass 1:  loại |x - center0| > k·spread0 → mean1, spread1
...
pass n:  (n = sigma_iterations)
trả về center cuối
```

Tổng số lượt đọc `frame_tiles()` = `sigma_iterations + 1`. Đây là lý do tile streaming rẻ hơn buffer: bộ nhớ O(tile), đổi lại đọc N lần.

> [!danger] Không có "batch-local clipping"
> Có ý kiến đề xuất tính median/MAD theo từng lô để nhanh. **Cấm.** Clip trên tập con frame là một estimator khác, frame partition sẽ đổi thứ bị loại. Comment trong code ghi rõ điều này; đừng "tối ưu" phá nó.

## Hợp đồng thứ tự

`frame_tiles()` được consume **tuần tự**; mỗi pass drain xong mới tạo generator mới. `fits_stack` dựa vào đó để đếm saturation theo band. Nếu bạn đọc song song hoặc cache, phải giữ đúng thứ tự.

## Winsorized

- Cần `frame_count >= 3`, buffer `(N, H, W)` float32.
- Không xoá outlier, **kẹp** về biên `k·σ`. Giữ được flux của cạnh sáng (rìa tinh vân) — khác sigma-clip.

## Bẫy

- `mean` dùng `add_frame_batch` nếu có; nếu backend không có batch, code gọi `add_frame(acc, frames.pop())` **mỗi frame** — chậm hơn nhưng đúng.
- `MemoryError` khi cấp buffer winsorized được đổi thành `StackError` với gợi ý giảm `--tile-mb`.
- Mọi frame phải float; uint16 lọt vào sẽ raise ngay.

## Test bảo vệ

`tests/test_streaming_stack.py`, `test_p111_normalize.py`, `test_sigma_clip_global_parity.py`, `test_parallel_prepass.py`.

## Liên kết

- [[Sigma clipping và rejection]] · [[backends]] · [[Mô hình tile out-of-core]] · [[fits_stack]]

> [!question]- Tự kiểm tra
> 1. Sigma-clip đọc dữ liệu bao nhiêu lần với `--sigma-iterations 3`?
> 2. Vì sao clip theo lô bị cấm?
> 3. Winsorized khác sigma-clip ở điểm nào về flux?
