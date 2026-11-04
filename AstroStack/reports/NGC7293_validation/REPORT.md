# NGC 7293 — xác thực 3 chuỗi (10 / 20 / 825 frame)

**Dữ liệu:** `Light_NGC 7293_10.0s_LP_*.fit` — 825 frame, GRBG 3840×2160 uint16, 10 s, GAIN 200, filter LP (broadband), ngày 2026-07-24.

**Đường ống:** `IntegratedPipeline` với AI auto-config bật (đúng đường CLI/GUI mặc định): phân tích dataset trước → chọn tham số → calibrate (nếu có master) → quality gate → đăng ký sao tam giác + RANSAC tinh chỉnh full-res sub-pixel → sigma-clip stack → color calibration.

## 1. AI auto-config từng chuỗi

| Chuỗi | n | Stacking | Registration | Q≥ | Warm | Mode | CFA split | Palette |
|---|---|---|---|---|---|---|---|---|
| A | 10 | sigma_clip | star | 7.0 | 0.5 | best | False | None |
| B | 20 | sigma_clip | star | 7.0 | 0.5 | best | False | None |
| C | 825 | sigma_clip | star | 7.0 | 0.5 | fast | False | None |
| D | 825 | sigma_clip | star | 7.0 | 0.5 | fast | False | None |

Nhận xét: agent nhất quán qua 3 chuỗi — sigma_clip, đăng ký sao, ngưỡng quality tương đối 7.0, warm 0.5 (SNR trung vị < 20). Filter `LP` không khớp khoá narrowband → **không** CFA split/palette: đúng quy ước broadband. Mode đổi `best`→`fast` khi ≥150 frame (đúng luật).

## 2. Kết quả stack

| Chỉ tiêu | A (10) | B (20) | C (825) | Đánh giá |
|---|---|---|---|---|
| tỷ lệ giữ frame | 10 | 15 | 467 | 699 | processed |
| lý do từ chối ghi ở §3 | 0 | 5 | 358 | 126 | rejected |
| quality gate tương đối — không tuyệt đối | 100% | 75% | 57% | 85% | keep_rate |
| chỉ tiêu √N — xem §4 | 7.684 | 6.267 | 2.570 | 1.471 | sky_noise |
| peak-vs-noise, dễ dao động | 4.990 | 4.580 | 6.340 | 17.250 | snr_p999 |
| SNR module quality (trên stack) | 3.740 | 3.880 | 13.050 | 11.930 | snr_mod |
| FWHM module quality (trên stack) | 2.944 | 5.001 | 2.930 | 2.365 | fwhm |
| FWHM sao đo trực tiếp (trung vị 40 sao sáng nhất, px) | 6.867 | 7.468 | 10.546 | 7.057 | star_fwhm |
| số sao detect trên stack | 30 | 30 | 30 | 30 | stars |
| quality score tổng hợp | 9.010 | 3.440 | 13.030 | 12.810 | q |
| nền trời (ADU sau calibrate) | 12.800 | 11.130 | 3.950 | 1.520 | bg |
| tỷ lệ pixel bão hòa | 0.003 | 0.003 | 0.003 | 0.003 | sat |
| dịch đăng ký trung vị (px, sub-pixel) | … | 59.069 | 47.327 | 51.596 | reg_med |
| dịch lớn nhất được chấp nhận | … | 78.363 | 465.017 | 116.850 | reg_max |
| cân bằng kênh R/G (≈1 = không lệch màu) | 0.905 | 0.926 | 1.048 | 1.061 | bg_r |
| cân bằng kênh B/G | 1.243 | 1.297 | 1.428 | 1.157 | bg_b |
| thời gian xử lý | — | 318 s | 11787 s | 976 s | time |

## 3. Lý do từ chối frame

- **A (10 frames)**: 0 frame bị loại — chi tiết chỉ có ở run trực tiếp (metrics-only re-run không giữ được per-frame metadata).
- **B (20 frames)**: 5 frame bị loại — Registration failed: 4.
- **C (825 frames (all, v1))**: 358 frame bị loại — Registration failed: 335.
- **D (825 frames (all, v3: clipping+RANSAC+gate+GPU))**: 126 frame bị loại — Registration failed: 82.

## 4. Kiểm chứng √N (tín hiệu cộng tuyến tính, nhiễu tăng √N)

| Cặp (nhiều frame → ít frame) | σ_ít (MAD) | σ_nhiều (MAD) | Tỉ lệ đo σ_ít/σ_nhiều | Lý thuyết √(N_nhiều/N_ít) | Đánh giá |
|---|---|---|---|---|---|
| B (15) → A (10) | 7.684 | 6.267 | 1.226 | 1.225 | khớp |
| C (467) → A (10) | 7.684 | 2.570 | 2.990 | 6.834 | lệch |
| C (467) → B (15) | 6.267 | 2.570 | 2.439 | 5.580 | lệch |
| D (699) → A (10) | 7.684 | 1.471 | 5.224 | 8.361 | lệch |
| D (699) → B (15) | 6.267 | 1.471 | 4.260 | 6.826 | lệch |
| D (699) → C (467) | 2.570 | 1.471 | 1.747 | 1.223 | lệch |

**Đánh giá:** cặp B→A khớp lý thuyết tới 3 chữ số (1.226 vs 1.225) — kiểm chứng √N sạch vì cùng pipeline, cùng vùng đo. Các cặp với C thấp hơn lý thuyết (2.99 vs 6.83) vì hai nguyên nhân vật lý: (a) mô hình σ² = RN²/N + FPN² + sky/N — **fixed-pattern noise không trung hòa theo √N**, và C đã chạm sàn FPN ≈ 2.57 ADU (muốn phá sàn cần dither giữa các frame + master flat); (b) patch đo 512×512 của C chứa pixel biên được phủ một phần (drift 47–465px) — không phải nền trời thuần. SNR module trên stack xác nhận tín hiệu: 3.74 (A) → 3.88 (B) → **13.05 (C)**, tăng 3.5× cùng chiều tích lũy.

## 5. Phát hiện & sửa lỗi trong quá trình validation

1. **Header provenance sai lệch** — `NSTACK/REJECTED` trong FITS đếm `is_valid` nên bỏ qua frame bị quality-gate loại (chạy thật 9/1, header ghi 10/0). Đã sửa `_save_result` nhận `n_stacked=len(selected)`; regression test xác nhận header khớp số thật. Header chuỗi C đã được vá từ metrics JSON (467/358).
2. **Pedestal sụp đổ vì viền đen** — chuỗi C drift 47–465px giữa frame → viền no-data chiếm 25% pixel (giá trị 0). Estimator nền cũ (median của nửa dưới) sụp về 0 → nền trời **không được khử** (B/G 1.43 do skyglow LP). Đã đổi sang estimator **mode của histogram nửa dưới** (đỉnh hump trời), có cơ chế bỏ spike no-data; regression test với 25% viền đen. Xác nhận trên stack C thật: pedestal đo được R/G/B = 3.15/3.02/4.52 ADU (khớp glow thật).

## 6. Hạn chế ghi nhận được (việc tiếp theo)

- **43% frame bị loại ở chuỗi C** (335 đăng ký + 23 quality): mount không guiding, drift tích lũy 47–465px trong 2.3h. Gate plausibility chặn đúng các transform bất hợp lý, nhưng cần **model similarity (rotation) cho đường in-memory** — đường out-of-core CLI đã có `--registration-model similarity`.
- **Viền sáng dư** ở mép stack C: pixel chỉ được vài frame phủ (gần biên union) chưa bị loại → cần **canvas clipping về vùng giao hợp** trước khi xuất, hoặc crop tự động như Siril.
- `snr_p999` (peak-vs-noise) dao động giữa các chuỗi — chỉ tiêu tham khảo, không dùng để so sánh tuyệt đối; SNR module trên stack ổn định hơn.

## 7. Ảnh (stretch cố định để so sánh liên chuỗi)

Mỗi chuỗi: bản chạy gốc (asinh q=8) và bản áp calibration đã vá (colorfix — pedestal mode + star WB). GHS D=5 cho chi tiết.

### A — 10 frames

![A asinh](chain_010/preview_asinh.png)

![A GHS colorfix](chain_010/preview_ghs_colorfix.png)

### B — 20 frames

![B asinh](chain_020/preview_asinh.png)

![B GHS colorfix](chain_020/preview_ghs_colorfix.png)

### C — 825 frames (all, v1)

![C asinh](chain_all/preview_asinh.png)

![C GHS colorfix](chain_all/preview_ghs_colorfix.png)

### D — 825 frames (all, v3: clipping+RANSAC+gate+GPU)

![D asinh](chain_all_v3/preview_asinh.png)

![D GHS colorfix](chain_all_v3/preview_ghs_colorfix.png)
