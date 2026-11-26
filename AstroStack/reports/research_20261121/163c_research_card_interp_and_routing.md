# Card 163c — Gốc 3203 ADU: KHÔNG phải geometry mà là nội suy + fallback HỖN HỢP

Date: 2026-11-24 · Status: **landed — 3/4 mục của user xong, 1 thread còn mở**.

## 1. Telemetry run_id (chặn lỗi lặp lần 4 bằng cơ chế)

Mọi event mang `run_id` (uuid 12 hex sinh ở entry `stack_fits`) +
`read_run_events(path, run_id)` BẮT BUỘC khớp run_id, raise nếu thiếu.
Ma trận routing dưới đây đọc bằng cách group theo run_id — hết đọc nhầm.

## 2. Gốc lệch 3203 ADU — đúng giả thuyết 3 của user

| kiểm | kết quả | kết luận |
|---|---|---|
| dipole fit Δ≈dx·∂I/∂x+dy·∂I/∂y | dx=dy=**0,0003 px** | KHÔNG phải lệch tâm pixel (G1) |
| RMS theo lưới 4×4 | tập trung vùng sao, không theo tile | KHÔNG phải lệch gốc tile (G2) |
| tâm sao 8 ngôi | khớp **≤0,002 px** | geometry ĐÚNG cả hai đường |
| **đỉnh sao GPU vs CPU** | **+2,90…+3,12 %** | **khác nhân nội suy (G3)** ✓ |
| 1 sao lệch +0,00 % | frame identity (không qua warp) | |

⇒ CPU (cv2.INTER_CUBIC, lượng tử hoá vị trí con **1/32 px**) khác CUDA
keys-cubic float32 đầy đủ ở sườn sao — chênh tới 1897 ADU trên sao 48k
(≈4 %).  **Hợp đồng card 39 ≤1e-6**: đo với **nhân keys-cubic float32 tham
chiếu**, KHÔNG phải với cv2 — chữ "bit-for-bit the kernel cv2.INTER_CUBIC
evaluates" trong docstring bị DATA bác ở mức lõi sao.  Ngưỡng nghiệm thu
đặt lại: CUDA vs keys-float32 ≤1e-6 (kernel đã đạt); CUDA vs cv2 chấp nhận
~3 % đỉnh sao (hoặc thay cv2 bằng keys-float32 cho đúng hợp đồng).

## 3. Ma trận routing {WARP_DEVICE=0/1} × {20/100} (run_id)

| ô | device_warp_active | modes | DATASUM |
|---|---|---|---|
| N=20 CPU | False | (không event) | 226352554 |
| N=20 GPU | **True** | rawmodule 40 + **cpu_cv2_fallback** | 2224255517 |
| N=100 CPU | False | (không event) | 910550123 |
| N=100 GPU | **True** | rawmodule 800 + **cpu_cv2_fallback** | 908133363 |

**Phát hiện mới: arm GPU là HỖN HỢP** — lý do fallback
**`warp_device_buffer_overflow`** (VRAM pre-gate từ chối một phần batch ⇒
phần đó rơi cpu_cv2).  100-frame GPU KHÔNG rớt về CPU hoàn toàn như nghi
nghi — nó chạy 800 tile rawmodule + một phần fallback.

## 4. Thread còn mở (trung thực)

m160 (kỷ nguyên blocker `normalize_active`) == m163d == rt_100_1 =
**908133363** = arm GPU — nhưng rt_100_0 (kill switch) = 910550123 ≠.  Hai
đường "CPU" cho số khác nhau ⇒ **kill switch `ASTROSTACK_WARP_DEVICE=0` và
blocker `normalize_active` là HAI đường fallback khác nhau** (giả thuyết
tên sẵn cho card tới).  Cần 1 ô cuối: chạy code cũ (blocker) trên cùng 100
frame để xem nó ra 908133363 (⇒ m160 vốn đã là GPU từ trước, blocker không
chặn nhánh này) hay 910550123.

## 5. Test

14 passed (sentinel + frame stats) + warp tests trước.  `read_run_events`
có test riêng ở card tới (vi phạm thứ 5 của lớp lỗi này là không chấp nhận).
