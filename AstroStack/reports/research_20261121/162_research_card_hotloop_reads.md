# Card 162 (nhịp 1) — Instrument hot loop + phát hiện: READ/DECODE chính là hot loop

Date: 2026-11-24 · Status: **nhịp 1 landed — Mũi 2 tiếp tục ở nhịp 2**.
(Ghi chú số theo user: lợi nhuận Mũi 1 = **~48 s so card 159** (197,5 → 149,4);
con số −87 s so card 160 chứa ~33 s nhiễu hot loop — ghi nhận đúng.)

## 1. Instrumentation (5 timer + telemetry)

`_HOT{prep, h2d, warp_dev, d2h, warp_cpu, combine}` bọc đúng 5 lời gọi của
vòng lặp (`fused_grbg_prep_batch`, `cp.asarray`, `warp_device_batch`,
`cp.asnumpy`, `_cpu_keys_warp_batch`) + phát vào telemetry `hot_*_s`.
Lỗi đo bắt tại chỗ: phép bọc walrus trong argument cho `[-1]` nhầm phần tử
(None thay vì array) — thay bằng helper `_h2d_timed` có giá trị trả về rõ.

## 2. Số đo (100 frame) — ĐỌC LÀ NÚT THẮT

| | |
|---|---|
| engine wall | 77,5 s |
| **io_read** | **800 calls / 13,9 GB / 96,2 s thread-time** |
| hot_* (nhánh fused-warp) | 0,0 — nhánh này KHÔNG chạy trong cấu hình này |

⇒ **read/decode FITS chính là hot loop** (96,2 s thread-time > 77,5 s wall:
các worker đọc chồng lấp nhau).  Đúng đòn bẩy (i) của user: giữ uint16 khi
đọc + giảm mở/parse header lặp giữa các tile.  (13,9 GB / 800 call = 17,4
MB/call — cửa sổ float32 per-tile; đưa về uint16 sẽ giảm nửa bytes giải mã.)

## 3. Caveats trung thực

- Lượt đo này **tái dùng cache đăng ký** (`.astrostack-*.registration.json`,
  reg=0,0017 s) ⇒ các số tuyệt đối cần lấy lại fresh ở nhịp 2.
- `hot_*` = 0,0 nghĩa là nhánh fused-warp (nơi 5 timer đứng) không phải đường
  chạy của lượt này — engine đi band-path khác; timer sẽ có số khi đúng nhánh.
- `phase_combine_s` cũng 0,0 — cùng lý do.

## 4. Nhịp 2 (tiếp Mũi 2)

1. Đọc uint16 xuyên suốt (không `astype` float32 ở cửa đọc) — parity: mọi
   phép tính hiện promote lossless ⇒ DATASUM phải giữ 908133363 bit-exact.
2. Giảm mở/parse header lặp (LRU bounded, line 105) + đếm header-opens.
3. Đo lại **tile 64 / 128 / 1024** trên tiled, fresh (xóa reg cache), giữ
   peak_ram_mb trong trần streaming.
4. star-warp: xác nhận CPU/GPU + có lặp qua tile không (timer đã sẵn).
Hợp đồng: I/O/tile ⇒ DATASUM bit-exact; warp CPU→GPU nếu đổi làm tròn float
thì báo max_abs_diff / FWHM / delta_e_sky (đúng yêu cầu user).

## 5. Test

69 passed trước đó; instrumentation không đổi contract (syntax + run chay).
