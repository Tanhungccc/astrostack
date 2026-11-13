---
tags: [module, cfa]
aliases: [cfa.py, Debayer, Bayer]
cap-nhat: 2026-11-11
nguon: [src/astrostack/cfa.py, AGENTS.md]
---

# cfa

> [!summary] Vai trò
> Mọi thứ liên quan Bayer: đổi pattern về GRBG, debayer, tách plane, superpixel xanh, và ước lượng dịch chuyển/đồng dạng trên ảnh CFA thô.

## Hàm chính

| Hàm | Việc |
|---|---|
| `convert_pattern_to_grbg(mosaic, pattern)` | chuẩn hoá mọi pattern về GRBG |
| `debayer_any_pattern(mosaic, pattern, method=...)` | bilinear / VNG → RGB |
| `debayer_grbg_bilinear(mosaic)` | đường nhanh cho GRBG |
| `split_cfa_planes(mosaic, pattern)` | tách R/G/B **không nội suy** (super-pixel) |
| `grbg_green_superpixels(mosaic)` | ảnh G `(H/2, W/2)` để registration |
| `estimate_translation(ref_green, mov_green)` | phase correlation |
| `estimate_similarity(...)` | ECC, rotation/scale/translation có biên |
| `RegistrationEstimate` | map output→source, ma trận 2×3 |

## Bảng mapping — KHÔNG ĐƯỢC ĐẢO

```python
RGGB: [2, 0, 3, 1]
BGGR: [1, 3, 0, 2]
GBRG: [0, 2, 1, 3]
GRBG: identity
```

Cách làm: `reshape(h//2, 2, w//2, 2).transpose(0,2,1,3)` → 4 phần tử mỗi ô 2×2 → reorder theo index. Ảnh phải có `H, W` chẵn, nếu không `StackError`.

> [!warning] Đừng "sửa cho gọn"
> Bảng này là hợp đồng với dữ liệu thật (Seestar GRBG). Đảo một index sẽ đổi màu toàn bộ master mà không có test nào bắt được ngoài ảnh.

## Hai đường CFA

| Đường | Khi nào | Đặc điểm |
|---|---|---|
| Debayer | `--register-grbg` | nội suy, full resolution, dễ bị color artifact |
| Super-pixel (`--cfa-split`) | narrowband, cần sạch màu | nửa resolution, không trộn kênh, an toàn cho SHO/HOO |

`split_cfa_planes` lấy trung bình **hai** pixel G trong ô 2×2; R và B lấy đúng vị trí.

## Registration trên CFA

- `grbg_green_superpixels`: trung bình cặp G (0,0)/(1,1) → ảnh `(H/2,W/2)`.
- Dịch chuyển tìm trên ảnh nửa kích thước phải **nhân 2** khi ghi vào `source_map` (siêu pixel → sensor). Quên nhân 2 là lỗi kinh điển.
- `px` shift > 25% khung → `StackError`, không chấp nhận estimate vô lý.

## Bẫy

- Pattern offset (`XBAYROFF`/`YBAYROFF` lẻ) làm pattern thực khác header. `fits_io.detect_cfa_pattern` xử lý; đừng tự đoán.
- `equalize_cfa` (Siril) tính gain từ median từng lớp màu — xem `_cfa_gains_from_medians` trong [[fits_stack]].
- Ảnh mono đi qua đây sẽ nhận `pattern=None` và **không** được debayer.

## Test bảo vệ

`test_cfa_split_stack.py`, `test_cfa_translation.py`, `test_equalize_cfa.py`, `test_registration_geometry.py`.

## Liên kết

- [[CFA debayer và pattern]] · [[fits_io]] · [[registration]]

> [!question]- Tự kiểm tra
> 1. Vì sao phải nhân 2 shift khi map từ green superpixel?
> 2. Khi nào chọn cfa-split thay vì debayer?
> 3. Điều gì xảy ra nếu H lẻ?
