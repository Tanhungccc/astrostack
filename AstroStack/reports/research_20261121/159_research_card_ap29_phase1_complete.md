# Card 159 — AP-29 Pha 1 CHỐT: bảng tổng 100 frame + 3 câu trả lời khóa

Date: 2026-11-24 · Status: **landed — Pha 1 hoàn tất, chuyển Pha 2 được**.

## 1. Bảng tổng — MỘT run 100 frame M45 `process` (tổng khớp 100 %)

| pha | giây | % |
|---|---|---|
| pre_analysis (resolve + analyze + plan + quality gate) | 18,9 | 9,6 |
| engine — **ramp_gate (screening read)** | 49,0 | 24,8 |
| engine — **registration (star)** | 18,5 | 9,4 |
| engine — setup + normalize + inspect | 3,0 | 1,5 |
| engine — **vòng lặp hot (debayer/warp/combine — CHƯA NHÃN)** | **72,7** | **36,8** |
| post_stack (local_bayes + BE + WCS/Gaia + WB/SCNR + self_check 3f + ghi) | 35,5 | 18,0 |
| **run_total** | **197,5** | **100** |

IO: **1000 read_tile calls = 10 lần đọc/frame**, **20,5 GB** tổng, thread-time
136,1 s.  Phân bổ theo pha: **pre = 0 calls** (analysis dùng đường đọc khác),
**engine = 1000** — mọi lượt đọc nằm trong engine.

## 2. Câu hỏi 1: +69 s của star KHÔNG phải do đổi route

Đo trực tiếp (tile 128, `--engine auto`, fused có "fused: clip" chứng minh):

| cấu hình | route | wall |
|---|---|---|
| translation, auto-exclude | fused | 44,5 s |
| translation, `--no-auto-exclude` | **fused** | **34,7 s** (gate 1,69 s) |
| star, auto-exclude | **tiled** (fused từ chối) | 113,3 s |
| star, `--no-auto-exclude` | **fused** ("fused: clip") | **116,9 s** |

**Star trên fused vẫn 116,9 s vs translation trên fused 34,7 s ⇒ bản thân
thuật toán star ≈ +82 s**, không phải cái giá của việc rơi khỏi fused.  Cấu
trúc đúng: `--registration-model similarity/star on fused requires
--no-auto-exclude` (P0.2b splice contract, cli.py:1715) — star + auto-exclude
bị loại khỏi fused ⇒ rơi tiled, KÉO THEO screening 48 s thay vì 1,7 s.  Hai
hiệu ứng ĐỘC LẬP: (a) star ≈ +82 s, (b) route quyết định gate 48 vs 1,7 s.
Khoảng hở trung thực: nhãn `phase_registration_s` trong engine chỉ 18,5 s —
phần còn lại của ~82 s nằm trong công việc star chưa có nhãn (detect/mask),
nằm gọn trong ô 72,7 s chưa nhãn ở trên.

## 3. Câu hỏi 2: io_read là THREAD-TIME, và 53 MB/s là ảo giác

- **`io_read_s` = tổng thread-time** (cộng dồn qua worker pool), KHÔNG phải
  wall — hợp đồng này nay ghi ngay trong code (`fits_io._IO_STATS`) + trong
  audit (`io_read_contract`).
- Có số bytes: **20,5 GB / 1000 calls = 20,5 MB/call**; hiệu dụng ~151 MB/s
  (thread-time) — đúng hướng user nghi: phần lớn là **mở/parse header/endian
  CPU**, không phải chờ đĩa.  (Số 53 MB/s của user tính trên 80 calls/20
  frame; ở 100 frame mật độ đọc là 10 calls/frame — bản thân con số 4→10
  calls/frame theo N là một dấu hiệu cần soi ở Pha 2.)
- Lệch 68,8 s (card 158) vs 26,9 s (card 155) cùng 20 frame: khác phiên chạy
  /tải máy (S41 — so wall qua trạng thái máy khác là vô nghĩa); bảng tổng
  trên dùng MỘT run nên không dính vấn đề này.

## 4. Câu hỏi 3: bảng trên chính là bảng tổng 1 run 100 frame ✓

Tổng các ô = 197,6 ≈ run_total 197,5 s.  Thứ hạng nút thắt cho **Pha 2**:
1. vòng lặp hot chưa nhãn 72,7 s (36,8 %) — cần nhãn debayer/warp/combine;
2. ramp_gate screening 49,0 s (24,8 %) — so với 1,7 s của fused route;
3. post_stack 35,5 s (18,0 %) — đã biết các thành phần;
4. star registration 82 s ở cửa `stack` (nhãn 18,5 s trong engine + phần
   chưa nhãn nằm trong ô 1);
5. **tín hiệu Pha 2 (user giữ chỗ): tile 64 nhanh hơn tile 128 21 %**.

## 5. Test + probe

31 passed (pilot_run + sentinel).  Bộ đếm: `fits_io.io_read_stats` (+bytes,
thread-time contract), delta theo pha trong `actuals.io_read_by_phase`,
delta riêng trong `phase_ramp_read_{calls,s,mb}` của telemetry.
