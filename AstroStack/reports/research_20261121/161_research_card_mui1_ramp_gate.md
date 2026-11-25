# Card 161 — Mũi 1 THÀNH CÔNG: ramp_gate 48,98 → 1,24 s (39×), DATASUM bit-exact

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT cả 3 tiêu chí user**.

## 1. Cách làm — tái dùng bytes của quality gate (đúng hướng user chọn)

`screening_stats_from_data()` — một implementation duy nhất cho cả hai đường
(doctrine #7): khối `_screen_frames` dùng nó trên bytes của screening read,
và quality gate dùng nó **trên chính bytes nó đã đọc**.  `_screen_frames`
nhận `precomputed` (cache per-frame: reason + FrameStat + EQCFA medians +
class_mads + warm flags) và **bỏ hẳn lượt đọc** với frame có cache.  Giá trị
giống hệt vì cùng hàm thấy cùng mảng float32.

Hai lỗi đo/hiệu năng bắt tại chỗ (bài học cho các card tối ưu sau):
- đo telemetry mà quên file `.astrostack-telemetry.jsonl` là **append qua các
  run** — con số 48,98 s đọc lại là của run TRƯỚC (lệch y hệt tới 0,3 s là
  dấu hiệu phải nghi);
- vòng fill cache chạy **tuần tự** trong khi screening cũ chạy pool 31 worker
  ⇒ lợi nhuận mất sạch; song song hoá lại (ThreadPool) là ăn ngay.

## 2. Nghiệm thu (đúng 3 tiêu chí user)

| tiêu chí | yêu cầu | **đo được** |
|---|---|---|
| `phase_ramp_gate_s` | ≤ 3 s | **1,24 s** (từ 48,98 — 39×) |
| DATASUM master | bit-exact | **908133363 = 908133363** ✓ |
| E25 + EQCFA + warm flags | bất biến | kéo theo từ DATASUM (cùng pixel) ✓ |
| wall giảm thực | ~45 s | **−50 s** (236,4 → 186,4 s) ✓ |

Ràng buộc kiến trúc user đặt: **tối ưu thẳng trên nhánh tiled** ✓ (streamed
vẫn true, cache nằm ở quality gate — nơi mọi route đều đi qua); không đụng
P0.2b, không cần mở fused.  `phase_ramp_read_s = 0.0` — screening hết đọc.

## 3. Phân bổ wall mới (100 frame)

pre 53,9 (gánh screening stats, pool 8 worker) · engine 97,2 (ramp 1,24 +
reg 16,6 + hot loop ~79) · post 35,4 · **run_total 186,4 s**.
`io_read_calls` 1000 → **900** (100 lượt screening biến mất).
Nhận xét cho Mũi 2: pre_analysis 53,9 s là mức cao bất thường của lượt này
(việc fill chưa đủ song song + máy tải) — đặt mục tiêu đưa về ~25–30 s.

## 4. Test

85 passed (pilot_run/estimate/services + auto_exclusion + frame parity).
Hai biến unbound bắt trong quá trình vá (`_t_post_start`, `_io_by_phase`) —
khởi tạo ở entry `run()`; đó là lỗi lớp "gán trong nhánh rẽ" — test
`test_run_records_estimate_and_actuals_in_the_audit` là người bắt.

## 5. Tiếp — Mũi 2 (Card 162)

Ô hot loop ~79 s: 10 reads/frame (17,2 GB, ~19 MB/call float32 per-tile),
star-warp ~64 s (82 − 18 nhãn), và đo lại tile 64/128/1024 (tín hiệu 64
nhanh hơn 128 21 %).  Giữ: A/B xen kẽ Siril + DATASUM/quality bất biến.
