---
tags: [kien-truc, bay]
aliases: [Layout ảnh, (3,H,W), channels-first]
cap-nhat: 2026-11-11
nguon: [src/astrostack/representation.py, src/astrostack/integration/pipeline.py, AGENTS.md]
---

# Hai layout ảnh

> [!danger] Đây là nguồn bug số 1 khi viết postprocess
> CLI xuất **channels-first `(3,H,W)`**. GUI pipeline xuất **channels-last `(H,W,3)`**. Cùng một stack, khác bộ nhớ. Hàm nào không khai báo layout thì không được đoán.

## Bảng sự thật

| Đường | Output | Ai tạo | Ai đọc |
|---|---|---|---|
| `astrostack stack` (CLI) | `(3,H,W)` float32 | `fits_stack` ghi memmap | `postprocess`, `stretch`, `export`, `star_recovery` |
| `astrostack-adv`, GUI | `(H,W,3)` float32 | `integration/pipeline.py` | `gui`, preview |
| Tile nội bộ | `(rows, cols, 3)` | combiner | `moveaxis(-1,0)` trước khi ghi |
| FITS mono | `(H,W)` | mọi đường | mọi đường |

## Helper chuẩn

`representation.py`:

```python
normalize_image_layout(image, layout=...) -> (array, ImageLayout)
to_channels_first(image)   # -> (3,H,W) hoặc (H,W)
to_channels_last(image)    # -> (H,W,3) hoặc (H,W)
convert_layout(image, source=..., target=...)
```

`ImageLayout` là enum: dùng nó thay vì đoán bằng `image.shape[0] == 3` (một ảnh mono 3 hàng sẽ phá heuristic).

## Quy tắc vàng

1. **Chuyển đổi ở biên**, ngay khi dữ liệu vào/ra một subsystem. Đừng chuyển giữa vòng lặp.
2. **Ghi layout vào docstring** của mọi hàm public. Docstring là parity contract (doctrine §6).
3. **Postprocess chỉ nhận channels-first.** Nếu nhận `(H,W,3)` → `StackError` kèm gợi ý "did you stack with --cfa-split?".
4. `_apply_palette_to_fits_file` và `star_recovery` đều yêu cầu `(3,H,W)`.

## Cách nhận biết nhanh (và vì sao đừng dùng)

```python
if image.ndim == 3 and image.shape[0] == 3:   # channels-first?
```

Heuristic này sai với ảnh mono 3 hàng hoặc ảnh RGB có width = 3. Chỉ dùng khi đã có `ImageLayout` đi kèm.

## Guard đã có (2026-11-11)

- `sentinel.build_protected_mask` từ chối `(H,W,3)` bằng `StackError` — trước đó `nanmean(axis=0)` âm thầm lấy trung bình theo hàng (S16).
- `fits_stack._apply_frame_normalization` nhận cả `(h,w,3)` và `(3,h,w)`, layout khác → `StackError` (S17).
- Test: `tests/test_silent_fallbacks.py` — xem [[Silent bugs và fallback]].

## Bẫy cụ thể

- `preview.create_preview` đọc FITS bằng `prepare_display_image` — nó tự xử lý cả hai layout, nhưng **không** sửa pixel gốc.
- `export.save_jpg_preview` cần dữ liệu đã ở dạng hiển thị; saturation boost phải chạy trên **uint8**, không phải float 0–1 (xem [[stretch và export]]).
- Ghi FITS từ GUI: nhớ `np.moveaxis` trước `PrimaryHDU`.

## Liên kết

- [[Kiến trúc tổng thể]] · [[Mô hình tile out-of-core]] · [[postprocess và background]]
- [[stretch và export]] · [[gui]] · [[Silent bugs và fallback]]

> [!question]- Tự kiểm tra
> 1. Kể tên 3 hàm sẽ hỏng nếu đưa `(H,W,3)` vào.
> 2. Vì sao `shape[0] == 3` không đủ để kết luận channels-first?
> 3. Tile nội bộ dùng layout nào, và đổi ở đâu?
