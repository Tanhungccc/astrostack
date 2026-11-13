---
tags: [module, hien-thi]
aliases: [preview, ASIFitsView, Display chain]
cap-nhat: 2026-11-11
nguon: [src/astrostack/preview.py, docs/09_HANDOFF.md]
---

# preview

> [!summary] Vai trò
> Render **chỉ để hiển thị**: đọc FITS có giới hạn (downsample), áp stretch, trả uint8. Không bao giờ sửa pixel gốc.

## Chuỗi ASIFitsView (đã verify bằng REA + runtime log)

```
debayer
 → gray-world AWB (R,B scale về mean G)
 → histogram 4096 bin, BỎ bin 0
 → median + 1.4826·MAD
 → black = median − 2.8σ
 → midtones giải MTF sao cho median → screen 0.15
 → white = full scale
 → LUT 65536 → >>8 (linear, không gamma)
```

Điểm tinh tế: ASIF giải midtones trên giá trị **đã trừ black** (`t = median − black`), không phải trên giá trị chuẩn hoá. `asif_auto_params` làm đúng vậy; đổi sang chuẩn hoá sẽ ra ảnh tối hơn.

## Mode hiển thị

| Mode | Việc |
|---|---|
| `auto` (default) | AWB + autoStretch + scale 12-bit ×16 |
| `native` | linear `>>8`, không stretch |
| `manual` | slider %lo/%hi |
| `linear` | identity |
| `ghs` | generalized hyperbolic |

Cờ `mono` (bỏ qua debayer) và `awb` (bật/tắt cân bằng trắng).

## Vì sao 12-bit ×16

Dữ liệu Seestar là 12-bit nhưng được ghi vào thang 16-bit. Runtime log ASIF cho `black = 18659` với median raw 1301 → 1301×16 ≈ 20816, khớp sau khi trừ σ. Nếu không scale, ảnh tối đen.

## Hàm chính

| Hàm | Việc |
|---|---|
| `prepare_display_image` | FITS → mono/RGB float32, tự debayer |
| `asif_auto_params` | `(black, midtones, white)` |
| `asif_lut` | LUT 65536 |
| `render_display_asif` | chuỗi đầy đủ |
| `channel_stats` | min/max/mean/std mỗi kênh (cache per file ở GUI) |
| `create_preview` | ghi PNG |

## Bẫy

> [!danger] Đừng nhầm preview với export
> Preview dùng white point **p99.99**; export giữ **p99.9** (có test ghim). Đổi một bên sẽ làm lệch bên kia.

- Stretch RGB phải dùng **một** cặp limit từ luminance. Stretch từng kênh → color cast. Xem [[Công thức stretch]].
- Downsample đọc bằng stride, không `fits.open` cả ảnh.
- `_load_fits_preview` từng đọc lại FITS mỗi lần render vì `ndarray` không có `__dict__` (setattr im lặng fail). Đã cache per-file; đừng bỏ cache.

## Liên kết

- [[Công thức stretch]] · [[stretch và export]] · [[gui]] · [[Hai layout ảnh]]

> [!question]- Tự kiểm tra
> 1. Vì sao phải bỏ bin 0 của histogram?
> 2. Midtones được giải trên giá trị nào?
> 3. Khác biệt white point giữa preview và export?
