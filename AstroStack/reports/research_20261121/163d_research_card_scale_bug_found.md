# Card 163d — +3 % GIẢI MÃ XONG: nội suy VÔ TÔI, device-combine BỎ QUA addscale

Date: 2026-11-24 · Status: **landed — BUG SẢN PHẨM phát hiện, có cơ chế + bằng chứng**.

## 1. Phép thử phân định của user — trả lời dứt khoát

Đo thông lượng aperture (r ≤ 8 px) 8 ngôi sao trên 2 arm 20-frame:

| sao | đỉnh % | **aperture flux %** | core % | ring % |
|---|---|---|---|---|
| 7 sao warped | +2,90…+3,12 | **+3,09…+3,25** | +3,0…+3,1 | +3,1…+3,5 |
| 1 sao identity | **+0,00** | **+0,00** | +0,00 | +0,00 |

**Δflux ≈ Δpeak ≈ +3 %, hiệu DƯƠNG TOÀN PHẦN (cả core lẫn ring)** — đúng
chữ ký thứ hai của user: **nhân nội suy vô TÔI**, lỗi ở chuỗi scale/addscale
giữa hai đường.  (Kết luận này cũng cứu hợp đồng card 39: Keys a=−0.75 và
cv2 cùng đa thức, ±1/32 px không thể cho +3 % đồng nhất — user nói đúng.)

## 2. Cơ chế TÌM THẤY trong code

Device-combine path (`_stack_band_device_warp`):
```
prep_cosmetic → warp_device_batch → backend.add_frame_batch_device(acc, warped)
```
**KHÔNG có bước chuẩn hoá nào.**  `_apply_frame_normalization` (addscale:
scale+offset per frame, quy về frame tham chiếu) chỉ bọc `frame_source` của
**host combiner** (fits_stack:9130).  ⇒ **nhánh device-combine tích luỹ frame
CHƯA chuẩn hoá** — trong khi frame identity (tham chiếu, scale đúng 1.0) cho
+0,00 % hoàn toàn khớp.

Hệ quả: **các master chạy đường device-combine (kể từ khi semi-fused band
ra đời) thiếu bước addscale** — mức ~3 % trên frame không phải tham chiếu.
Đây là BUG SẢN PHẨM, không phải lỗi đo.

## 3. Ba đường dây trước đó GIẢI QUYẾT bởi cơ chế này

- m160 == m163d == 908133363: cùng đường device-combine (cùng thiếu
  normalize) ⇒ trùng bit — hết bí ẩn.
- rt_100_0 (kill switch `WARP_DEVICE=0`) = 910550123: rơi host combiner ⇒
  **có** normalize — hai đường "CPU" khác nhau vì kill-switch và blocker là
  hai lối vào khác nhau (đúng giả thuyết card 163c).
- Ô cuối (code blocker) KHÔNG cần chạy nữa — cơ chế giải thích đầy đủ.

## 4. Tỷ lệ `warp_device_buffer_overflow` = 0 frame

Sự kiện fallback có reason nhưng `frames: 0` — 40/40 (N=20) và 800/800
(N=100) tile-frames đều qua rawmodule.  Overflow là **latch notice**, không
rớt frame nào ⇒ **không phải đòn bẩy**; hai đòn bẩy thật còn lại của Mũi 2:
(1) **fold addscale vào device chain** (vừa sửa bug vừa là bước parity),
(2) **uint16 H2D**.

## 5. Hợp đồng card 39 — GIỮ NGUYÊN

Nội suy vô tội ⇒ không sửa chữ hợp đồng.  Keys-float32 là tham chiếu đúng;
CUDA rawmodule đánh giá đúng đa thức (causal test card 163b).  Test 1 sao
Gaussian 3 bản (cv2 · CUDA · keys-float32) vẫn nên thêm làm pin (10 dòng) —
đặt vào card sửa bug.

## 6. Bước tới (card 164) — sửa bug với parity đầy đủ

Fold `scale+offset` (per frame) vào device chain ngay **sau warp, trước
combine** (đúng thứ tự host: warp → normalize).  Tham chiếu đúng = host
combiner (910550123 trên bộ 100).  Nghiệm thu: DATASUM khớp host-combiner
trong tolerance đã nêu (max_abs_diff/RMS/FWHM/delta_e_sky) + test Gaussian
3 bản + A/B Siril xen kẽ.

## 7. Test

14 passed trước; các phép đo dùng run_id reader (không còn đọc nhầm).
