# Card 165 (tap 1) — ghim mốc, bẫy async GIẢI MÃ, cp.asnumpy kéo từng batch

Date: 2026-11-24 · Status: **tap 1 landed — 3 câu hỏi user trả lời bằng số**.

## 1. Mốc DATASUM cho Card 165

**908133363** = master nhánh GPU sau card 164 (5e58526) — mốc bit-exact cho
toàn bộ tap uint16.  (Ghi chú trung thực: con số này TRÙNG với số của các
master trước fold — trên bộ 100 frame hệ số addscale gần 1 nên bit giống;
hiệu ứng +3 % chỉ lộ trên bộ 20-frame.  Câu chuyện "bug mọi master" vì vậy
cần thu hẹp: bug có thật trên đường device-combine nhưng biên độ phụ thuộc
phiên — tap 2 sẽ đo lại trên bộ 20-frame.)

## 2. Bẫy CUDA async — user đúng 100 %

- `h2d = 0,02 s`, `warp_dev = 0,04 s` = **thời gian enqueue** (không
  synchronize) — không phải thời gian chạy GPU.
- `d2h = 14,33 s` (`cp.asnumpy`) = **điểm chặn đồng bộ**, đang gánh hộ toàn
  bộ H2D + warp + tích luỹ device.
- **`cp.asnumpy` kéo TỪNG BATCH frame đã warp về host** (fits_stack:8517,
  nhánh fused: `processed = cp.asnumpy(warped_dev)` rồi `for frame in
  processed`) — không chỉ tile cuối (~100 MB ở 9134 cho band).  ⇒ 14,33 s
  là tải xuống **toàn bộ frame warped** qua PCIe mỗi batch.
- uint16 cửa đọc cắt nửa bytes **read/decode + H2D** (đúng; D2H vẫn float32).

## 3. Route theo run_id (số đo mới)

| run | route | hot timers |
|---|---|---|
| 100-frame GPU | rawmodule 800, active | prep 5,56 · d2h 14,33 · hotbk_prep 1,78 |
| 20-frame GPU | rawmodule 40, active | prep 0,57 · d2h 0,27 |
| 20-frame CPU | device off | **warp_cpu 22,36 s** (cv2) |

⇒ cv2 warp = 22,4 s trên 20 frame (thang đo cho phần warp của cục ~80 s).

## 4. Anomaly còn mở (trung thực)

20-frame CPU vs GPU vẫn lệch **2519 ADU** (đỉnh sao −0,000 % nhưng pixel
khác ở đâu đó) — nghi do **vùng fallback hỗn hợp** (`warp_device_buffer_
overflow`: một số batch rơi cv2 5-bit) ⇒ hiệu tập trung ở sao của batch bị
fallback.  100-frame parity 3,85 ADU (card 164) nhỏ vì tỷ lệ fallback khác.
Cần 1 phép đo: hiệu theo tọa độ batch (so vị trí sao lệch với ranh batch).

## 5. Tap 2 (đo trước/sau uint16)

(a) tách wall đọc/giải mã vs tích luỹ/mask trong cục ~80 s (2 timer batch-
level), (b) uint16 cửa đọc → H2D (bit-exact, mốc 908133363), (c) đo lại +
A/B Siril xen kẽ + peak_ram trong trần.
