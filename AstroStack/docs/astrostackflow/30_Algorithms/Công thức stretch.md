---
tags: [thuat-toan, hien-thi]
aliases: [MTF, GHS, Asinh, Stretch formulas]
cap-nhat: 2026-11-11
nguon: [src/astrostack/stretch.py, src/astrostack/preview.py]
---

# Công thức stretch

> [!summary] Ý chính
> Stretch là ánh xạ phi tuyến `[0,1] → [0,1]` để kéo midtone lên mà không cắt đỉnh. Ba hàm được dùng: **MTF**, **asinh**, **GHS**. Mọi hàm đều áp **sau** khi chuẩn hoá bằng **một** cặp limit chung cho RGB.

## MTF (midtones transfer function)

```
y = ((m − 1)·x) / ((2m − 1)·x − m)
```

Tính chất: `MTF(m) = 0.5`; `m < 0.5` kéo sáng. Đây là hàm của PixInsight/Siril. Với `m = 0.25`, nền trời 0.05 sẽ lên khoảng 0.16.

Trong display ASIF, `m` không đặt tay: giải phương trình để median (sau khi trừ black) rơi đúng 0.15 màn hình.

## Asinh

```
y = asinh(D·x) / asinh(D)
```

`D` càng lớn càng kéo vùng tối. Asinh nén ít hơn log, giữ sao sáng tốt hơn. Lupton dùng asinh với `Q` và `stretch`; repo gộp thành một `D`.

## GHS (generalized hyperbolic stretch)

`ghs_payne_curve(x, D, SP, b, LP, HP, BP)` — dạng Payne/Siril:

- `D`: độ mạnh.
- `SP` (symmetry point): điểm uốn, thường đặt tại nền trời.
- `b`: độ cong cục bộ.
- `LP/HP`: bảo vệ vùng tối/sáng.
- `BP`: black point.

`ghs_curve(x, stretch_factor, symmetry_point)` là bản đơn giản 2 tham số.

## Quy tắc màu — quan trọng nhất

> [!danger] Một cặp limit, ba kênh
> `_shared_normalise` tính `lo/hi` từ **luminance**, rồi áp cùng cặp đó cho R, G, B. Nếu mỗi kênh tự tính percentile, kênh nền tối hơn sẽ được kéo mạnh hơn → **color cast**. Đây là lỗi kinh điển của stretch per-channel.

Thứ tự đúng: `neutralize sky → shared normalise → curve → (SCNR) → clip`.

## Black point

| Ngữ cảnh | Công thức | Nguồn |
|---|---|---|
| ASIF display | `median − 2.8σ`, σ = 1.4826·MAD | REA FUN_18001fbc0 |
| Siril/export | `median − 2.8σ` | Siril MTF |
| Render khoa học | `median − 1·MAD` | script render |
| Preview export | white = p99.9 | test ghim |
| Display | white = p99.99 | test ghim |

Đừng trộn bảng này. Mỗi ngưỡng có test riêng.

## Bẫy

- `mtf_curve` không xác định tại `x = m/(2m−1)`; luôn clip input.
- GHS với `SP` sai (đặt trên nền đã stretch) sẽ tạo vòng sáng quanh sao.
- Asinh trên dữ liệu chưa trừ pedestal → nền xám đục.
- Stretch hai lần = hỏng; không idempotent.

## Liên kết

- [[stretch và export]] · [[preview]] · [[quality]] · [[Hai layout ảnh]]

> [!question]- Tự kiểm tra
> 1. Viết MTF và kiểm tra `MTF(m)=0.5`.
> 2. Vì sao limit phải lấy từ luminance?
> 3. Black point của ASIF display là gì?
