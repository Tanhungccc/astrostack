# Card 158 — Chẩn đoán wall 100-frame: KHÔNG regression, lệch scope + star +69 s + 4 lần đọc/frame

Date: 2026-11-24 · Status: **landed** · User đúng ở cả 3 phản biện.

## 1. Đối chiếu phạm vi card 142 (user yêu cầu) — TOÀN BỘ "cảnh báo" tan biến

Công thức card 142 nằm trong JSON: `stack --register --registration-model
translation --combine sigma-clip --sigma-low 3 --sigma-high 3 --normalize
addscale --engine auto --tile-mb 128` — tức **`stack` (engine-only,
translation, tile 128, fused)**, trong khi probe card 157 chạy **`process`
(toàn pilot: quality gate + star registration + tile 1024 + services đầy đủ)**.

**Chạy lại đúng công thức card 142 hôm nay: 44,5 s vs 43,3 s (chênh 2,8 % =
nhiễu máy) ⇒ KHÔNG CÓ regression.**  Và đúng như user suy luận từ mốc Siril:
Siril card 142 ≈ 43,3/2,8 = 15,5 s, Siril vòng 0 hôm nay = 16,1 s — máy gần
như không drift.  Rút lại hoàn toàn "cảnh báo regression" của card 157 và
kết luận vội "I/O không phải nút thắt".

## 2. Tách yếu tố (A/B xen kẽ, cùng 100 frame)

| cấu hình | wall |
|---|---|
| translation, tile 128 (công thức card 142) | **44,5 s** |
| **star**, tile 128 | **113,3 s** ← star registration = **+69 s** |
| translation, tile 64 | 35,1 s (tile 64 lại NHANH hơn 128) |

Phía `process` thêm: pre-analysis 15–18 s + post-stack (services + self-check
+ ghi) 38–39 s + tile_mb=1024 (theo plan, khác A/B trên).

## 3. `phase_ramp_gate_s` = lượt sàng lọc pre-stack (đúng như user nghi: đọc lại file)

Khối `_t_ramp` trong fits_stack = **screening read**: ExclusionPolicy (E25) +
4 Bayer-class medians + cosmetic MADs + warm-site flags — một lượt đọc toàn
bộ frame trên **tiled route**.  48–49 s cho 100 frame.  (Card 142 đi fused
route có gate riêng chỉ 1,63 s — ghi trong note của JSON.)

## 4. Bộ đếm lượt đọc FITS (yêu cầu #2 của user) — 4,0 lần đọc / frame

`fits_io.read_tile` bọc timer + counter (1 cặp perf_counter/call), surfaced
ra `actuals.io_read_calls/io_read_s`.  Đo trên 20 frame M45:

**80 calls / 20 frame = 4,0 lần đọc mỗi frame; io_read_s = 24,8 s của wall
68,8 s = 36 % wall là FITS I/O.**

⇒ nghi vấn repeated-reads của user **ĐÚNG và nay có số**: mỗi frame đi qua
read_tile ~4 lượt (screening + chuẩn bị + warp-window + thống kê).  Chưa tách
tiếp 4 lượt đó thuộc khâu nào — đó là việc còn lại của hợp đồng phân rã.

## 5. Còn lại (hợp đồng AP-29 pha 1, card 159)

- Gắn nhãn vòng lặp hot còn thiếu (equalize_cfa+debayer · registration ·
  h2d/d2h · cuda_warp_combine) — hiện I/O đã có số (36 %), phần compute cần nhãn.
- Tách post_stack 38–39 s (local_bayes · BE · WCS/Gaia · WB/SCNR ·
  self_check 3 frame · ghi).
- Mổ tiếp 48 s ramp_gate: đọc đĩa vs CPU/Python (counter ở mục 4 sẽ trả lời
  nếu reset trước khối đó).

## 6. Test

21 passed pilot_run (actuals mới: io_read_*).  Probe A/B 3 cấu hình + 1 lần
chạy lại công thức 142 — tất cả re-run fresh, xen kẽ.
