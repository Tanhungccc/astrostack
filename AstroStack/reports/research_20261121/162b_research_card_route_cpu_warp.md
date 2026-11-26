# Card 162 (nhịp 2) — ROUTE LỘ: star-warp chạy CPU (cv2 fallback, normalize_active)

Date: 2026-11-24 · Status: **nhịp 2 landed — đính chính 2 điểm user nêu**.

## 1. Đính chính thread-time vs wall (user đúng)

`io_read_s = 110,4 s` là **thread-time cộng dồn** (31 worker đọc chồng lấp) —
KHÔNG so thẳng với engine wall 95,7 s được.  Ghi nhận đúng; mọi con số đọc
kèm nhãn thread-time (hợp đồng đã có trong `io_read_contract`).

## 2. Timer hot_* = 0,0 — lý do thật: engine đi nhánh KHÁC

Bọc đủ 3 đời call site (fused-warp 8382 · band-device 8932 · CPU-warp 8483)
+ decorator ở ĐỊNH NGHĨA backend kernels (`fused_grbg_prep_batch`,
`warp_device_batch`, `add_frame_batch_device`) — tất cả vẫn 0,0.  Telemetry
route mới là sự thật:

| event | payload |
|---|---|
| `gpu_warp_kernel` | **mode: cpu_cv2_fallback, reason: normalize_active** |
| `warp_contract_unified` | **device_warp_active: False** |
| `gpu_prep_cosmetic` | mode: sortnet_device, 104 batch, 100 frame ✓ GPU |
| `sigma_clip_route` | streaming, cube 6,7 GB > budget 2,1 GB ✓ |

⇒ **star-warp đang chạy CPU (OpenCV fallback)** — đúng nghi vấn user — và
lý do khóa nó lại là **`normalize_active`**: device warp bị tắt khi normalize
bật.  Đây là đòn bẩy lớn nhất của Mũi 2 (cùng với I/O).

## 3. Số đo sạch (fresh, xóa reg cache)

pre 21,6 · engine 95,7 (reg 16,8 + ramp 0,34 + hot loop ~78) · post 36,2 ·
total 153,5 s · io 900 calls / 17,2 GB / 110,4 s thread-time ·
**DATASUM bit-exact 908133363** (không đổi qua mọi instrumentation).

## 4. Chia nhịp theo đúng hợp đồng bit-exact của user

**Nhịp 3a (bit-exact):** I/O — uint16 ở cửa đọc + LRU header (đã có
`_raw_window_meta` cache per path/size/mtime — thêm đếm header-opens để
chứng minh) + đo fresh tile 64/128/1024 (peak_ram trong trần streaming,
cặp A/B Siril).  DATASUM bắt buộc giữ.

**Nhịp 3b (có parity):** đẩy warp khỏi `normalize_active` fallback sang GPU
— thay đổi làm tròn float ⇒ báo **max_abs_diff / RMS / FWHM / delta_e_sky**
trước/sau, KHÔNG đụng DATASUM trong cùng card với 3a.

## 5. Test

Syntax + 69 passed trước; instrumentation không đổi contract.
