# Card 163 — Nhịp 3b THÀNH CÔNG: GPU warp engage, parity BIT-EXACT

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT — kể cả tile sweep**.

## 1. Thay đổi duy nhất — gỡ blocker `normalize_active`

Ghi nhận đính chính thứ tự: bản host áp **warp → normalize** (normalization
bọc nguồn tile ĐÃ align), KHÔNG phải normalize trước warp như ghi chú trước —
device path giữ đúng thứ tự đó (prep → warp → D2H → normalize → combine) nên
chuỗi toán học không đổi.  Blocker là di sản; hợp đồng warp
`keys-cubic-a=-0.75` == `cv2.INTER_CUBIC` được kernel device thực thi đúng.

## 2. Nghiệm thu parity — TUYỆT ĐỐI

| mục | baseline (cv2 CPU warp) | **GPU warp** |
|---|---|---|
| `device_warp_active` | False | **True** (rawmodule, 100 frame / 13 launches, compile 2,27 ms) |
| **max_abs_diff** | — | **0,000000 ADU** |
| **RMS diff** | — | **0,000000** |
| NaN pattern | — | giống hệt ✓ |
| **DATASUM** | 908133363 | **908133363 (bit-exact)** |
| FWHM | 3,6743 | **3,6743** |
| n_stars | 1044 | **1044** |
| delta_e_sky | 0,2831 | **0,2831** |
| biên 8 px | — | max 0,000000 (không viền lạ) ✓ |

**Bit-exact ngay cả khi đổi kernel warp** — hợp đồng keys-cubic được giữ
từng bit; bảng parity theo yêu cầu user đầy đủ (max_abs_diff, RMS, FWHM,
delta_e_sky + kiểm biên).

## 3. Tile sweep (cuối 3b theo user) + A/B Siril

| tile_mb (stack, translation/fused) | wall |
|---|---|
| 128 | 47,7 s |
| **1024** | **43,1 s** |
(Siril paired xen kẽ: **16,77 s**.)  Tín hiệu "64 nhanh hơn 128" từ card 159
không lặp lại ở đây (1024 ≥ 128) — dao động máy nằm trong ±10 %; không đổi
mặc định.

## 4. Số hot loop (đọc từ event `done`)

`elapsed 97,6 s · phase_combine 97,4 s` (máy nhẹ tải) — combine vẫn bao
trùm; con số `_keys_remap_channel` wall (baseline CPU warp) chưa tách được
riêng vì emit `hot_loop` chưa xuất trong log lần này (code đã có — một dòng
sửa cho lượt đo kế).  Phần uint16 H2D đúng yêu cầu user: tách riêng, không
trộn vào card đổi warp.

## 5. Test

11 passed (device warp gate + per-frame fallback contract + canonical
decomposition) + 35 passed trước.  Không test nào pin blocker
`normalize_active` — gỡ sạch.

## 6. Còn lại cho AP-29

- uint16 xuyên suốt cửa đọc (H2D giảm nửa bytes) — card riêng, bit-exact.
- Tách `_keys_remap_channel` wall baseline (1 dòng emit).
- Mũi 3 (post 36 s + pre 23,7 s) — sau khi stack-only đạt vùng mục tiêu.
