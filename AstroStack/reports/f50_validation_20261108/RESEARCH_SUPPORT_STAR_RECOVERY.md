# RESEARCH SUPPORT — Star Recovery v2-MINIMAL (item 26)

Ngày: 2026-11-08 · Nguồn: 2 subagent (external platform research + internal audit) — read-only, không sửa code.
Dành cho session chính đang chạy item 26. Tóm tắt để hành động; chi tiết có file:line.

---

## 1. Trạng thái quan sát được (cần kiểm chứng trước khi commit)

| Nguồn | Kết quả gate |
|---|---|
| `docs/08_PROGRESS.md` dòng 105 | GATE PASS: 20/20 hits, placement max 0.000px, flux median 1.010, clones 0 |
| `falsif_v2_work/falsif_metrics.json` (trên đĩa) | 3/20 hits, missed 17, placement FAIL 7.8px, flux OK, clones 0 |

- `truth.json` / `inputs/` (chỉ còn 7 frame) / `stack_starrrec.json` (120 vị trí) trên đĩa KHÔNG khớp thế hệ đã sinh `falsif_metrics.json`.
- Kết luận: **harness không tái lập được từ thư mục hiện tại**. Phải version hóa truth+sidecar+log (hash-couple) trước khi tin bất kỳ verdict nào.

## 2. Nền tảng ngoài (Siril/DSS/ASTAP/PI/SWarp/Legacy Surveys)

- KHÔNG nền tảng nào auto re-inject sao. Mọi cơ chế: thủ công, post-stack, **bắt buộc trước stretch** (sao đã stretch không còn Gaussian → detection/fit kém).
- Siril `synthstar`: fit Moffat/Gaussian → ảnh sao tổng hợp → recombine với starless; bảo toàn H/S từ sao gốc (RGB); core bão hòa dùng Gaussian; size guard (PSF box >1024 → skip); không synth được diffraction spikes.
- ASTAP `fix_saturated_stars`: dựng lại core bão hòa bằng màu annulus, chạy SAU stacking, checkbox off mặc định.
- PixInsight "Star Removal & Re-Addition": **trừ trước, cộng lại** (`stars = starry − starless`) để tránh double-count; làm ở linear.
- Legacy Surveys: mask outlier từng exposure (zero inverse-variance) trước coadd — bảo vệ sao thật khỏi bị clip. SWarp cảnh báo background model có thể hút flux sao.
- Placement chuẩn: `stack → bg extraction/subtraction → star detection + re-injection → color calibration → stretch`. Trigger: default OFF, gate khi đủ sao detect + PSF fit tốt + có tín hiệu mất sao.

## 3. Verdict vị trí trong AstroStack

- Vị trí hiện tại (S6, sau combine, trước palette/stretch) là ĐÚNG: post-stack + pre-stretch, opt-in (default OFF giữ nguyên).
- ⚠️ `"registered-calibrated"` chỉ là chuỗi thông tin: không verify calibration thực sự có masters (lần chạy không `--bias/--dark/--flat` → calibration no-op). Normalization bị tái ước lượng, không khớp stack.

## 4. Root cause 2 thất bại falsif (đã tái lập số liệu chính xác)

### a) 17/20 missed = khoảng trống thuật toán THẬT
- Injection đặt 20 sao cùng tọa độ mosaic trong 5 frame; registration warp (dither ±101px full-res) → 5 bản sao rơi về 5 master position khác nhau.
- Recovery dùng `max2` pixelwise + gate consistency **same-cell ~2px** (`star_recovery.py:1609-1628`, `992-1021`, CLI `--star-recovery-min-frames 2`).
- → 6 sao có cặp frame trùng cell (≤0.15px) ĐỀU được tìm thấy, chính xác ≤0.15px; 14 sao còn lại (cặp ≥21px) bị gate lọc im lặng.
- Phụ: detection floor 96.6 ADU (8×robustMAD) vs peak bản sao đơn lẻ 20–55 ADU.
- ⚠️ `tests/test_star_recovery.py:280-366` anchor sao tại đúng master cell → không thể thấy failure mode này.

### b) 7.8px = artifact của METRIC (không phải lỗi recovery)
- `falsif_v2_metrics.py:61-75` parse 49 dòng log "Registration (PHASE)" (frame tham chiếu không log) rồi zip với 50 estimate cached → mỗi frame nhận map của frame trước. Tái lập đúng cả 3 distance (0.0152/0.1344/7.7952).
- Kể cả fix alignment: expected = median các bản sao ≠ nơi bản sao thực sự nằm (id5: 15.75px, id13: 3.90px, id14: 7.73px) → recovery đúng vẫn bị đánh FAIL.

## 5. Silent-bug checklist

| # | Lớp bug | Vị trí |
|---|---|---|
| 1 | Scattered-copy bị lọc im lặng (nguyên nhân 14 miss) | `star_recovery.py:992-1021` |
| 2 | Off-by-one map alignment trong harness | `falsif_v2_metrics.py:61-75` |
| 3 | Zero detections = success (exit 0, sidecar rỗng, không gate) | `star_recovery.py` |
| 4 | `scale_mismatch_detected` chỉ tính ở non-evidence mode (registered mode không bao giờ fail) | `star_recovery.py:1735` |
| 5 | `dark_scale` không có CLI flag | grep `--dark-scale` rỗng |
| 6 | Coordinate-space inversion ở consumer `source_map` | cùng lớp bug với #2 |
| 7 | Double-count flux: chỉ residual gate giữ (quan sát ratio ~0.84 OK) | blend `max2 − master` |
| 8 | Border truncation (clamp + zero-pad) | `_patch_window:483-490`, `929-939` |
| 9 | Per-plane 2σ amp gate loại sao color-split (`min_color_planes=2` mặc định) | `star_recovery.py:1107` |
| 10 | Normalization tái ước lượng lệch với stack, không check | `_estimate_frame_normalization` |
| 11 | Background hút flux → amplitude thấp | SWarp §6.7 / SEP |
| 12 | Reproducibility vỡ (artifacts ghi đè qua thế hệ) | harness |

## 6. Hướng đi đề xuất

**P0 (blocking, trước khi commit item 26):**
1. Fix metric: dùng `truth["frame_index"]` thay vì parse log; **expected-position = bản sao gần nhất** (min qua 5 copies) thay vì median; báo cáo kèm cột scatter.
2. Version hóa harness: hash(truth, sidecar, log) vào tên output, cấm ghi đè.
3. Giải quyết mâu thuẫn PROGRESS (20/20) vs disk (3/20) — chỉ giữ một kết quả tái lập được.

**P1 (research card nhỏ trước khi code):**
4. Chuyển consistency gate từ same-cell sang **vote-aggregation theo bán kính = registration scatter địa phương** — vẫn chống phantom (phantom không hội tụ vote) nhưng cho phép dither.
5. Threshold theo SNR chuẩn hóa thay vì absolute 96.6 ADU.

**P2 (hardening silent bugs):** n_stars=0 → cảnh báo; `scale_mismatch_detected` áp dụng cả registered mode; verify calibration (không có masters → evidence="registered" thay vì "registered-calibrated"); thêm `--dark-scale`.

**P3:** giữ default OFF; khi có bg-subtract tích hợp → đặt recovery sau bg-subtract, trước color-cal; auto-enable chỉ khi canary survival < ngưỡng.
