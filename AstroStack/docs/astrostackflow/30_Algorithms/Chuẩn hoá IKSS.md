---
tags: [thuat-toan, chuan-hoa]
aliases: [IKSS, Normalize, addscale]
cap-nhat: 2026-11-11
nguon: [src/astrostack/fits_stack.py]
---

# Chuẩn hoá IKSS

> [!summary] Ý chính
> Các frame có nền trời và gain khác nhau. Trước khi combine phải đưa chúng về cùng thang, nếu không pixel sẽ bị "vá" theo từng frame và nền có seam.

## Ước lượng

Với mỗi frame (đọc **toàn khung**, sample `::4` mỗi chiều → giảm 16× compute):

```
location = median(frame)
scale    = 1.4826 · MAD(frame)
```

Đây là IKSS-style robust stats: median/MAD thay vì mean/std để không bị sao sáng kéo lệch.

## Áp dụng

| Mode | Công thức |
|---|---|
| `add` | `x − loc_i` |
| `mul` | `x · (scl_0 / scl_i)` |
| `addscale` | `(x − loc_i) · (scl_0 / scl_i) + loc_0` |
| `mulscale` | `x · (scl_0 / scl_i)` |

`addscale` là mode mặc định trong thực tế: vừa khớp nền, vừa khớp độ tản.

## Vì sao global, không per-tile

Nếu ước lượng trên từng tile, mỗi tile có median/MAD khác → biên tile bị lệch → **seam** nhìn thấy được trên nền trời. Code cố ý đọc toàn khung (dù tốn I/O) để có một cặp hệ số cho cả frame. Fallback per-tile chỉ dùng khi global suy biến, và **phải có notice**.

## Vì sao chạy song song với auto-weight

Hai pre-pass đều đọc full frame. Chạy đồng thời (một `ThreadPoolExecutor(1)` cho normalize) che được I/O. Đây là lý do telemetry cho hai số 297.7 s bằng nhau — **không** phải cộng dồn.

## Số đo

| Run | Thời gian normalize |
|---|---|
| 412 frame | 297.7 s (cửa sổ trùng weight) |
| 825 frame | 24.2 s (~0.03 s/frame) |

## Bẫy

- Frame tham chiếu suy biến (`NaN` loc/scl) → `norm_coeffs=None` → fallback per-tile + notice. Đừng nuốt notice này.
- `equalize_cfa` là bước **khác**: cân bằng gain 4 lớp màu, chạy trước debayer.
- Chuẩn hoá trước hay sau registration? Repo áp **sau** khi đã có tile aligned (trong `_apply_frame_normalization`), vì hệ số tính trên frame gốc.

## Liên kết

- [[fits_stack]] · [[Luồng 14 giai đoạn]] · [[Sigma clipping và rejection]] · [[CFA debayer và pattern]]

> [!question]- Tự kiểm tra
> 1. Vì sao dùng MAD thay vì std?
> 2. Vì sao không ước lượng theo tile?
> 3. `addscale` khác `add` ở điểm nào?
