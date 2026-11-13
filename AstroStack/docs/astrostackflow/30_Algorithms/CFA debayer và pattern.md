---
tags: [thuat-toan, cfa]
aliases: [Bayer, Debayer, GRBG]
cap-nhat: 2026-11-11
nguon: [src/astrostack/cfa.py, src/astrostack/fits_io.py]
---

# CFA debayer và pattern

> [!summary] Ý chính
> Cảm biến một-shot ghi mỗi pixel **một** màu theo ô 2×2. Mọi thuật toán phải biết pattern **trước khi** đọc pixel. Repo chọn **GRBG làm canonical**, đổi mọi pattern khác về đó.

## Ô Bayer 2×2

```
RGGB        BGGR        GBRG        GRBG
R G         B G         G B         G R
G B         G R         R G         B G
```

Với GRBG (chuẩn nội bộ):
```
(0,0)=G  (0,1)=R
(1,0)=B  (1,1)=G
```

## Phép đổi pattern

```python
tiles = mosaic.reshape(h//2, 2, w//2, 2).transpose(0, 2, 1, 3)
flat  = tiles.reshape(h//2, w//2, 4)
```

Mỗi ô 2×2 thành vector 4 phần tử; reorder theo bảng:

| Pattern | index |
|---|---|
| RGGB | `[2, 0, 3, 1]` |
| BGGR | `[1, 3, 0, 2]` |
| GBRG | `[0, 2, 1, 3]` |
| GRBG | identity |

> [!danger] Bảng này bất khả xâm phạm
> Đảo một index → đổi màu toàn bộ master. Không có test nào bắt được ngoài ảnh thật. Nếu thấy màu sai, kiểm tra **pattern detect** trước, đừng sửa bảng.

## Ba cách lấy RGB

| Cách | Độ phân giải | Trộn kênh | Dùng khi |
|---|---|---|---|
| Super-pixel (`split_cfa_planes`) | 1/2 mỗi chiều | Không | narrowband, cần màu sạch |
| Bilinear | Full | Có (nội suy) | nhanh, ảnh thường |
| VNG | Full | Có, tốt hơn | cần chất lượng, chậm hơn |

Super-pixel: R lấy pixel R, B lấy pixel B, G = trung bình **hai** pixel G trong ô.

## Pattern offset

`XBAYROFF`/`YBAYROFF` lẻ nghĩa là ô 2×2 bắt đầu lệch. `_adjust_bayer_pattern_offset` đổi pattern theo offset; `_flip_bayer_rows` xử lý ảnh lưu bottom-up. Bỏ qua hai bước này là sai màu ở **nửa ảnh**.

## Nhận diện

`detect_cfa_pattern` chỉ trả pattern khi có `BAYERPAT`; không có → `None` (mono). Không đoán.

## Kiểm chứng

- `test_cfa_split_stack.py`: stack bằng plane, kiểm tra cân bằng kênh.
- `test_cfa_translation.py`: shift trên superpixel phải ×2.
- `test_equalize_cfa.py`: gain từ median lớp màu.

## Liên kết

- [[cfa]] · [[fits_io]] · [[registration]] · [[Gotchas]]

> [!question]- Tự kiểm tra
> 1. Vì sao chọn GRBG làm canonical thay vì giữ nguyên pattern gốc?
> 2. Super-pixel khác bilinear ở điểm nào?
> 3. `YBAYROFF=1` ảnh hưởng gì?
