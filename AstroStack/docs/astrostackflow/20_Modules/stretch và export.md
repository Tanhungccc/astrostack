---
tags: [module, hien-thi]
aliases: [stretch, export, MTF, GHS]
cap-nhat: 2026-11-11
nguon: [src/astrostack/stretch.py, src/astrostack/export.py, AGENTS.md]
---

# stretch và export

> [!summary] Vai trò
> `stretch.py` biến dữ liệu linear thành ảnh xem được **giữ tỷ lệ màu**; `export.py` ghi JPG/PNG. Hai file nhưng một quy tắc: **một cặp limit cho cả ba kênh**.

## Công thức (xem chi tiết ở [[Công thức stretch]])

| Stretch | Công thức |
|---|---|
| MTF | `y = ((m−1)x) / ((2m−1)x − m)` |
| Asinh | `y = asinh(D·x) / asinh(D)` |
| GHS | `ghs_payne_curve(x, D, SP, b, LP, HP, BP)` |

## Vì sao phải shared luminance

Nếu tính percentile riêng chong R, G, B rồi stretch từng kênh, kênh nào có nền tối hơn sẽ được kéo mạnh hơn → **color cast**. `_shared_normalise` lấy limit từ luminance rồi áp cho cả ba. Đây là lý do GUI preview trông đúng màu.

## `color_preserving_stretch`

Các bước: neutralize sky (per-channel median → gray) → shared normalise → curve → optional SCNR → clip [0,1]. `neutralize=False` chỉ dùng khi đã cân bằng màu ở bước trước.

## Export

| Hàm | Việc |
|---|---|
| `stretch_to_8bit` | stretch + quantise uint8 |
| `save_jpg_preview` | JPG, quality, saturation |
| `save_png_preview` | PNG lossless, cùng đường RGB |
| `photo_export` | "ảnh đẹp" — khác đường khoa học |
| `noise_report` | trả lời "có nhiễu không?" bằng số |

> [!danger] Saturation boost phải chạy trên uint8
> Code chuyển RGB8 → BGR8 → HSV8 rồi mới boost. Nếu boost trên float 0–1, HSV sẽ hiểu sai thang và làm bết màu. `saturation_boost=1.0` là default; >1.0 chỉ để "legacy look", với GHS ratio-preserving thì boost làm đỏ dễ clip.

## Bẫy

- Thiếu **sRGB encoding** → màn hình decode gamma 2.2 làm midtone tối. Đây từng là "fix lớn nhất" của hiển thị (2026-11-05).
- `export` giữ white point p99.9; `preview` dùng p99.99. Có test ghim cả hai.
- Đừng gọi `stretch_to_8bit` hai lần trên cùng ảnh — đây không phải hàm idempotent.
- `mtf_curve` yêu cầu `m ∈ (0,1)`, `x ∈ [0,1]`.

## Test bảo vệ

`test_export_stretch.py`, `test_render_stretch.py`, `test_postprocess_levels.py`, `test_apply_post_colour.py`.

## Liên kết

- [[Công thức stretch]] · [[preview]] · [[postprocess và background]] · [[Hai layout ảnh]]

> [!question]- Tự kiểm tra
> 1. Vì sao stretch từng kênh gây color cast?
> 2. Saturation boost chạy trên dtype nào?
> 3. White point của export và preview khác nhau ra sao?
