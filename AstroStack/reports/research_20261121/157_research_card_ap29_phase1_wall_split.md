# Card 157 — AP-29 pha 1: phân rã wall 100-frame (CHỈ ĐO) + một cảnh báo

Date: 2026-11-24 · Status: **landed, đo xong pha 1 — cảnh báo regression**.

## 1. Cơ chế phân rã (yêu cầu user: không chồng lấn, cộng ≈ 100 %)

`pilot.run` nay ghi `actuals.phase_wall_s` (pre_analysis · engine ·
post_stack · run_total) — ba checkpoint `perf_counter` bao trọn `run()`.
Trong engine, telemetry `event=phases` có sẵn 9 pha nội tại (inspect /
ramp_gate / normalize / filter / weights / registration / setup / combine /
dark_optim) — probe đọc từ `.astrostack-telemetry.jsonl`.  **3 frame self-check
đã tất định**: `frames[:3]` của tập **sau quality gate** (resolve_frames sort
theo path) — đúng yêu cầu user, chi phí nằm trong post_stack.

## 2. Số đo — 2 vòng xen kẽ ours/Siril (100 frame M45, S29 re-run fresh)

| vòng | total | pre | engine | post | **Siril** | peak RAM | streamed |
|---|---|---|---|---|---|---|---|
| 0 | 175,7 s | 15,1 | 121,5 | 39,1 | **16,1 s** | 4351 MB | true |
| 1 | 202,3 s | 18,1 | 146,1 | 38,1 | **19,7 s** | 3921 MB | true |

Pha trong engine (ổn định cả 2 vòng): **`phase_ramp_gate_s` = 48,2 / 49,4 s**
= 34 % wall engine — tên pha duy nhất có trọng số; inspect 0,05–0,08,
normalize 0,3–0,5, setup 0,4–0,6, registration 0,002–0,009, filter/weights/
combine = 0.0 (không được đo — vòng lặp hot (read/debayer/warp/combine) hiện
NẰM NGOÀI bảng pha: 121−50 ≈ 71 s và 146−50 ≈ 96 s chưa có nhãn).

## 3. CẢNH BÁO (trung thực, chưa kết luận)

Wall đo được **176–202 s** so với **43,3 s của card 142** — và tỷ lệ với
Siril là **9–11×** thay vì 2,8×.  Hai vòng nhất quán với nhau (±20 %) nên
không phải một đốm nhiễu đơn; hoặc **máy đang tải khác** (S41: so số qua
trạng thái máy khác nhau là vô nghĩa — cần re-run trên máy ghim), hoặc có
**regression trong engine giữa card 142 và nay** (các card 143–156 đụng
nhiều vào services/post — nhưng post chỉ 38 s; nghi ngờ chính là
`phase_ramp_gate_s` 48 s: ở card 142 con số này không có tên trong báo cáo).

Kết luận pha 1: **cơ chế đo đã đúng và chạy**; con số tuyệt đối cần một
lượt máy ghim + một bước bisect `phase_ramp_gate` trước khi nói tối ưu.

## 4. So sánh sòng phẳng (theo yêu cầu user)

- **stack-only** (đúng phạm vi Siril): Siril = link→register -2pass→
  seqapplyreg→stack rej 3 3 -norm=addscale = 16–20 s.  Phía ta tương đương
  = pre + engine = **137–164 s** (7–8×).
- **end-to-end** (gồm local_bayes + auto_finish + WCS/Gaia + self-check):
  **176–202 s**.  post_stack = 38–39 s (services + self-check + ghi).
- streamed=true cả 2 vòng, peak 3,9–4,4 GB — nút thắt là **compute/phase
  chưa nhãn**, không phải I/O lặp (I/O đã được streaming gánh).

## 5. Probe & test

Probe: `.zzscratch/probe_ap29_phases_20261124.py` (2 vòng xen kẽ, Siril
re-run fresh mỗi vòng, hardlink 5 chữ số `m45_XXXXX.fit` — symlink cần quyền
Windows, `link m45` cần đúng basename).  21 passed pilot_run.
