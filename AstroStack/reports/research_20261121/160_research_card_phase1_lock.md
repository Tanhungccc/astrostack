# Card 160 — KHÓA SỔ ĐO AP-29 Pha 1: mổ ramp_gate, post_split, gán I/O

Date: 2026-11-24 · Status: **landed — Pha 1 đóng; Card 161 trở đi là tối ưu**.

## 1. Bảng phân rã hoàn chỉnh (1 run 100 frame, mọi pha cộng khớp tổng)

| pha | giây | chi tiết |
|---|---|---|
| pre_analysis | 23,8 | resolve+analyze+plan+quality gate (0 lượt read_tile — analysis đi đường đọc khác) |
| engine — **ramp_gate 48,7** | | **đọc 30,3 s (100 calls, 3,3 GB) + CPU/Python 18,4 s** |
| engine — registration (star) | 18,0 | nhãn; phần star còn lại nằm trong ô dưới |
| engine — normalize/setup/inspect | 0,9 | |
| engine — **vòng lặp hot** | **108,8** | **900 calls đọc / 17,2 GB** (thread-time lớn) + debayer + star-warp + H2D/D2H + CUDA combine (CHƯA tách tiếp — xem §3) |
| post_stack 36,3 | | **local_bayes 4,7 + auto_finish 30,0 + exports 0,0** |
| **run_total** | **236,4** | (máy chậm hơn lượt trước; XẾP HẠNG giữ nguyên) |

## 2. Mổ ramp_gate (đối chiếu fused 1,7 s) — user hỏi đúng trọng tâm

**48,7 s = 30,3 s ĐỌC ĐĨA (100 calls, 3,3 GB) + 18,4 s CPU/Python.**
Tức riêng phần đọc của screening đã gấp ~18× TOÀN BỘ gate fused (1,7 s), và
phần compute (18,4 s — class-MAD + warm flags + E25) gấp ~11× fused.  Đây là
mục tiêu Mũi 1 của user: hạ 48,7 → ~2 s.

## 3. Post split — user yêu cầu, đã có số

**local_bayes 4,7 s · auto_finish 30,0 s (BE+WCS/Gaia+WB/SCNR+chroma+self_check 3f+ghi) · exports 0,0 s.**
(self_check 3 frame nằm trong auto_finish; tách riêng nếu Mũi 3 cần.)

## 4. I/O: gán 1.000 lượt gọi + giải thích 20,5 MB/call

- **pre = 0 calls** (analysis dùng `fits.getdata` — không qua read_tile);
  **engine = 1.000 calls / 20,5 GB** — trong đó **ramp_gate 100 calls / 3,3 GB**,
  **vòng lặp hot 900 calls / 17,2 GB**.
- **20,5 MB/call > 16,6 MB raw frame**: mỗi lượt đọc một **cửa sổ per-output-tile**
  ở dạng float32 (4 byte/px) — một cửa sổ 3840×~1300 px ≈ 20 MB.  Số lượt
  đọc/frame tăng 4→10 khi N 20→100 là do **số output-tile mỗi frame phải đi
  qua tăng** (LRU bounded, line 105 fits_stack) — mỗi output-tile mở lại cửa
  sổ frame.  Hợp đồng đo: `io_read_s` = **thread-time** (ghi trong code).

## 5. Khoảng hở duy nhất (trung thực)

Phần compute của vòng lặp hot (debayer vs star-warp vs H2D/D2H vs CUDA
combine) chưa có nhãn — cần kill-switch A/B (CUDA_BATCH, WARP_DEVICE,
CFA_GAINS_RIDE) để tách; **gom vào Mũi 2 (Card 162)** vì chính ở đó việc tối
ưu bắt đầu và baseline đã có sẵn.  Nghi vấn user (~64 s star ẩn trong warp)
đúng hướng: 82 s (star−translation) − 18 s (nhãn registration) ≈ 64 s nằm
trong vòng lặp hot, nơi warp theo mô hình star diễn ra.

## 6. Xếp hạng nút thắt → Pha 2 (theo đúng thứ tự user chốt)

1. **Mũi 1 (Card 161): ramp_gate 48,7 → ~2 s** (~47 s ăn ngay, rủi ro thấp:
   mở fused cho star+auto-exclude HOẶC port screening 1,7 s + tái dùng dữ
   liệu pre_analysis thay vì đọc lại).
2. **Mũi 2 (Card 162): ô 108,8 s** — 10 reads/frame (17,2 GB), star-warp ~64 s,
   và đo lại tile 64/128/1024 (tín hiệu: 64 nhanh hơn 128 tới 21 %).
3. **Mũi 3 (Card 163+): post 36,3 (auto_finish 30) + pre 23,8** — chỉ sau khi
   stack-only về vùng 2–3× Siril.

Mọi card tối ưu giữ: A/B xen kẽ với Siril + bất biến DATASUM/chất lượng.

## 7. Test

27 passed (pilot_services + finish provenance).  Hook mới: `ServiceResult.
phase_wall_s`, `actuals.post_phase_s`, `phase_ramp_read_{calls,s,mb}`.
