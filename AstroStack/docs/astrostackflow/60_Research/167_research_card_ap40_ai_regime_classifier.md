---
tags: [nghien-cuu, ap40, regime, ai, chronos]
aliases: [Card 167, AP-40 Research Card, AI Regime Classifier]
cap-nhat: 2026-12-06
nguon:
  - src/astrostack/pilot/regime.py
  - src/astrostack/pilot/plan.py
  - src/astrostack/pilot/run.py
  - src/astrostack/pilot/scene_classifier.py
  - src/astrostack/integration/services.py
  - src/astrostack/hdr_wavelet.py
  - src/astrostack/ai/nafnet_starless.py
  - src/astrostack/ai/agent.py
  - src/astrostack/models/ap40_regime_mlp16.json
  - rust/astrostack_core_rs/src/finish.rs
  - reports/research_20261121/141_research_card_ap20_m1_regime_layer.md
  - docs/astrostackflow/_Templates/Algorithm card.md
---

# Research Card 167 — AP-40: AI Scene/Regime Classifier (< 5 ms, Tuân thủ Chronos Đ4)

- **Ngày:** 2026-12-06 · **Trạng thái:** **Giai đoạn 1 Đã Chốt (`ap40_regime_mlp16.json`, `tau=0.62`, `T=2.70`, `d_lim=3.20`) → Triển khai Giai đoạn 2 (`G1–G5`)**
- **Roadmap:** **AP-40** *(đổi mã từ `AP-38` cũ ở §6.1)* · **Phụ thuộc đã có:** `AP-20` (`pilot/regime.py`), `AP-36a` (`hdr_wavelet.py`), `AP-36c.1` (`nafnet_starless.py`), `AP-31` (`decided_by` / `left_out_by` provenance) · **Mở đường cho:** `AP-41` *(AI PSF Deconvolution)*
- **Nguyên tắc bất biến (Canon + Coding Doctrine):** Không AI nào sinh nội dung; AP-40 **không bao giờ sửa pixel trực tiếp**, chỉ xuất `(regime_class, probs, confidence, decision)` + telemetry có tên, kèm **fallback bảo thủ (`UNCERTAIN`)** khi `confidence < tau` hoặc Out-Of-Distribution (OOD). Target `COMPACT_GALAXY_STARFIELD` giữ `nafnet_starless=False` theo mặc định và tách cổng `Wavelet HDR (AP-36a)` độc lập qua `should_engage_wavelet_hdr`.

---

## 1. Domain Contract (Hợp đồng dữ liệu vào)

- **Vị trí gắn trong pipeline:** Chạy **một lần trong RAM** trên master tuyến tính sau bước stacking/hậu kỳ nền (`BE(tiled)` + hiệu chuẩn màu / `PREFLAT`) tại `apply_services` (`src/astrostack/integration/services.py:2335-2355`), ngay **trước** cổng quyết định `Wavelet HDR (AP-36a)`, `NAFNet Starless v3c.1`, `HDR Core Roll-Off` và `Signal-Gated Deep Stretch`.
- **Input được phép đọc (Chronos Đ4 — 0 lượt đọc đĩa thêm):**
  1. Ảnh master tuyến tính `(H, W, 3)` float32 (hoặc `(3, H, W)`) **đang nằm sẵn trong RAM** (`work` / `final` ở `services.py:2339`), kèm mask pixel hữu hạn (`np.isfinite`).
  2. Siêu dữ liệu phiên đã có sẵn từ `pilot/run.py:1135-1137` (`infer_regime` + `ImageAnalyzer.analyze_files`): `band` (`FILTER_CLASSES`), `sensor` (`osc_cfa`/`mono`), `star_density_per_mpx`, `median_fwhm`, `median_snr`, `exposure_s_min/max`, `eqmode_raw`.
- **Không phụ thuộc thiết bị / độ phân giải / độ phơi sáng:** Mọi phép trích xuất đặc trưng ảnh chạy trên bản **giảm mẫu box/area (~480 px cạnh dài)** và chuẩn hóa tương đối theo `(sky_med, sig_sky)` tại vùng nội vi (bỏ viền `6%` tránh mép Alt-Az).

---

## 2. Kiểm kê tập dữ liệu thật hiện có (`D:\tapcode\`)

Kiểm kê trực tiếp ngày `2026-12-05` trên `D:\tapcode\datasets\`, `D:\tapcode\datasets\astro_masters_cloud\`, `D:\Users\LENOVO\Downloads\` và `D:\tmp\`:

| Lớp ngữ cảnh (`SceneClass`) | Đối tượng thật riêng biệt (`object_id`) | Nguồn master & sub-stack / raw FITS hiện có | Ghi chú gán nhãn & rủi ro rò rỉ |
|---|---|---|---|
| **1. `HDR_CORE`** *(Lõi siêu sáng + bụi ngoại vi; cần `AP-36a` / `HDR Roll-Off`, tránh clip99)* | **3–4 đối tượng**: `M 42`, `M 31`, `M 8` *(thêm lõi `M 17`/`M 20` cần kiểm định HDR)* | • `M 42`: `astro_masters/M42_master{,_v2,_v3}.fits`, `D:/tmp/e2e_smoke/M42_master_v3.fits`, `D:/tmp/alcyone_lab_v10/pairs/stress_eval/M42_stress20.fits`, `data_pairs*/M42_*` (26 FITS); raw `Downloads/M 42_sub` (1004f) & `M 42_sub-*` (378f)<br>• `M 31`: `astro_masters_cloud/M_31_1548x10sec_T40degC_2026-07-23.fit`<br>• `M 8`: `astro_masters_cloud/M_8_442x10sec_T41degC_2026-05-22.fit`, `Stacked_52_M_8_*LP*.fit`, `Stacked_73_M_8_*LP*.fit` | M 42 rất nhiều bản stack nhưng đều chung 1 đối tượng; M 31 cần verify xem dải động lõi có kích `largest_cc_frac` hay thiên về galaxy HDR |
| **2. `REFLECTION_CLUSTER`** *(Sao sáng bão hòa + tinh vân phản xạ xanh / bụi tối; cực nhạy donut & mất mây mờ)* | **3 đối tượng**: `M 45`, `NGC 7023`, `IC 4592` *(mỏng nhất)* | • `M 45`: `astro_masters/M45_master{,_v2,_v3}.fits`, `D:/tmp/alcyone_lab_v10/b_cache/M45_*.fits`, `data_pairs/M45_*` (6 FITS); raw `Downloads/M 45_sub-*` (221f)<br>• `NGC 7023`: `astro_masters/ngc7023_821_fused_kappa_star.fits`, `_trans`, `_tiled_winsor`, `ngc7023_825_*`, `b_cache/NGC7023_*`; raw `datasets/frames_ngc7023_20s` (821f) & `Downloads/NGC 7023_sub1` (823f)<br>• `IC 4592`: `astro_masters_cloud/IC_4592_60f_IRCUT_astrostack.fit` | **Chỉ có 3 `object_id`!** Tuyệt đối giữ toàn bộ crop/sub-stack cùng `object_id` trong cùng fold khi LOOO |
| **3. `FAINT_EMISSION_LP`** *(Tinh vân phát xạ/hành tinh nền yếu hoặc lọc LP/dual-band; cần `Signal-Gated Deep` + `Wide-Halo Repair`)* | **8–9 đối tượng**: `NGC 7293`, `C34_LP`, `M 16 (Eagle)`, `M 27`, `NGC 2237`, `NGC 6888`, `M 1`, `M 17`, `M 20` | • `NGC 7293`: `ngc7293_825_star_2key.fits`, `ngc7293_825_star_fixed.fits`, `ngc7293_f50_*`, `data_pairs/NGC7293_*`; raw `NGC7293_benchmark20` (20f), `Downloads/NGC 7293_sub-*` (825f)<br>• `C34_LP`: `D:/tmp/audit_5objects/after_fix/C34_LP_work.fits`, `D:/tmp/audit_bg_edge/C34_LP/C34_LP_raw.fits`; raw `Downloads/C34_sub` (645f)<br>• `Eagle/M 16`: `Eagle_master{,_v2,_v3}.fits`, `data_pairs*/Eagle_*` (26 FITS), `b_cache/M16_*`; raw `Downloads/Eagle nebula-*` (475f)<br>• `astro_masters_cloud`: `M_27_57f_LP`, `NGC_2237_55f_LP` (+ `Downloads/Rosette` 5f), `NGC_6888_14f_LP`, `Stacked_9_M_1_LP`, `Stacked_30/38_M_17_LP`, `Stacked_209_M_20_LP` | **Lưu ý loại trừ:** `NGC7293_master{,_v2,_v3}.fits` là stale no-star (`peak/sky 1.14–1.75`) — chỉ dùng làm ca **OOD / broken-master**, KHÔNG đưa vào tập train `FAINT_EMISSION_LP` |
| **4. `COMPACT_GALAXY_STARFIELD`** *(Thiên hà gọn / trường sao trần ít tinh vân; tối kỵ kéo giả nền hay ăn nhân sao/thiên hà)* | **4–5 đối tượng**: `M 87`, `M 33`, `M 84`, `Milky Way`, `C 6` *(thêm `M 101` survey mono ngoài Seestar)* | • `M 87`: `astro_masters/M87_master{,_v2,_v3}.fits`, `data_pairs*/M87_*` (20 FITS); raw `Downloads/M87-*` (428f)<br>• `M 33`: `m33_987_fused_kappa_star.fits`, `M33_fresh.fits`, `_m33_279_*`, `b_cache/M33_*`; raw `M33_279_30s` (279f) & `Downloads/M33-*` (987f)<br>• `M 84`: `astro_masters_cloud/M_84_60f_IRCUT_astrostack.fit`<br>• `Milky Way`: `MilkyWay_master{,_v2,_v3}.fits`; raw `Downloads/Milky Way-*` (314f)<br>• `C 6`: `Stacked_25_C_6_10.0s_IRCUT_20260724-195413.fit` | `M 87` (elip gọn) + `M 84` rất quý; cần thêm sub-stack SNR thấp (`N=10, 20, 40f`) từ `Downloads/M87-*`, `M33-*`, `Milky Way-*` |
| **5. `UNCERTAIN` *(Nhánh an toàn)*** | Không gán nhãn cứng riêng; kích hoạt khi `max(probs) < tau` hoặc phát hiện OOD / `band in {"mixed", "unknown"}` | Kịch bản kiểm thử OOD: `NGC7293_master*.fits` (no-star), `data_sources/*M101*.fits` (mono survey), ảnh phẳng/thiếu sao (`n_stars == 0`), hoặc cảnh hỗn hợp | Bắt buộc trả cấu hình **bảo thủ hiện hành** (`nafnet_starless` giữ theo cờ user / tắt tự động kích hoạt nâng sâu) |

### Đánh giá khoảng trống dữ liệu (Data Gap Verdict)
1. **Thiếu độ đa dạng `object_id` thực sự ở `REFLECTION_CLUSTER` (3 đối tượng) và `HDR_CORE` (3–4 đối tượng):** Dù tổng số file `.fit/.fits` lên tới hàng nghìn, số đối tượng độc lập chỉ khoảng **16–18 targets**. Nếu huấn luyện model dung lượng lớn hoặc đọc pixel thô, model sẽ **học thuộc lòng (memorize) từng đối tượng** và sập khi Leave-One-Object-Out (LOOO).
2. **Cách bù đúng luật (không rò rỉ dữ liệu):**
   - **Tạo multi-depth sub-stacks theo `object_id`:** Từ raw frames sẵn có (`M 42` 1004f, `M 45` 221f, `NGC 7023` 821f, `M 87` 428f, `M 33` 987f, `C34_sub` 645f, `Eagle` 475f, `Milky Way` 314f), sinh thêm các bản stack độ sâu `N ∈ {10, 20, 40, 80}` với crop dither/vignette khác nhau → giữ nguyên **một `object_id` = một fold duy nhất**, giúp model học bất biến theo `SNR` mà không làm giả điểm LOOO.
   - **Tăng cường tổng hợp vật lý có kiểm soát (Synthetic Physical Scenes):** Kết hợp thư viện PSF sao thực từ `starless_lab_v1/psf_library.py` để bơm biến thể tổng hợp cho lớp mỏng (`REFLECTION_CLUSTER` với dải bụi xanh/xám + sao halo lệch `RGB`, `HDR_CORE` nhiều cỡ lõi 20–120 px, `COMPACT_GALAXY` hồ sơ Sérsic ở nhiều tỷ lệ trục) dùng cho tập **train**, nhưng **bắt buộc tách riêng Holdout LOOO thuần dữ liệu thật**.

---

## 3. Thuật toán & Thiết kế đặc trưng tuân thủ Chronos Đ4 (`< 5.0 ms`)

### 3.1 Thống kê đã có sẵn trong RAM & bước thu thập chung

| Nguồn hiện có trong `src/astrostack/` | Đại lượng đã tính / có sẵn | Trạng thái Chronos Đ4 |
|---|---|---|
| `pilot/regime.py::infer_regime` (`pilot/run.py:1137`) | `band`, `sensor`, `star_density_per_mpx`, `high_noise`, `exposure_s_min/max`, `has_flat` | **Có sẵn 0 ms** trước khi chạy engine |
| `services.py::_apply_preflat_2d_array` (`L680-686`) | `ch_meds` (`R/G/B` median trên bản sạch trước BE) | **Có sẵn trong RAM** tại `_run_auto_finish_inner` |
| `hdr_wavelet.py::should_engage_wavelet_hdr` (`L148-186`) | `p50`, `sigma_mad`, `p999`, `core_frac`, `largest_cc_frac` (khi gọi HDR) | **Cần gộp vào 1 lần downscale** thay vì quét full-res lặp |
| `ai/nafnet_starless.py::stretch_starless_deep` (`L696-724`) | `b0`, `sig_sky`, `sig_mottle`, `snr_faint`, `frac_active` | **Sau** NAFNet; không dùng được để quyết định *có bật* NAFNet hay không → AP-40 cần ước lượng `sig_sky` / `sig_mottle` rẻ hơn **trước** NAFNet |

### 3.2 Đường ống trích xuất 26 đặc trưng trên thumbnail `INTER_AREA` (~480 px)

1. Lấy mảng `hwc` `(H, W, 3)` sẵn có trong RAM (ưu tiên sau bước BE / `PREFLAT` khi `sky_med` đã ổn định; trường hợp gọi thẳng không qua `auto_finish` vẫn tính được bằng cách trừ `sky_med` nội vi).
2. Cắt `4%` biên mỗi chiều rồi downsample một lần xuống cạnh dài `<= 480 px` (ví dụ `480×270 = 129,600 px` cho 4K `16:9`) bằng `cv2.INTER_AREA` (~`0.7 ms`).
3. Tính **26 đặc trưng bất biến kích thước ảnh & bất biến thang ADU**:

| Nhóm | Số đặc trưng | Định nghĩa cụ thể (tính trên ảnh giảm mẫu `480×270`, `0` I/O đĩa) |
|---|---|---|
| **A. Dải động lõi & đuôi sáng** | **6** | 1) `log1p((P99.99 - sky_med) / sig_sky)` · 2) `log1p((P99.9 - sky_med) / sig_sky)` · 3) `(P99.9 - P95) / max(P99.9 - sky_med, eps)` (chỉ dấu HDR core tách đỉnh vs thân) · 4) `(P95 - P50) / sig_sky` (tín hiệu trung bình tinh vân/thiên hà) · 5) `skewness_clipped` · 6) `excess_kurtosis_log` |
| **B. Hình thái vùng lõi & kết nối không gian** | **6** | Trên mặt nạ đỉnh sáng tương đối & tuyệt đối: 7) `sat_frac` (`peak_ch >= 0.85 * range_ref`) · 8) `hdr_core_frac` (`peak_ch >= 0.80`) · 9) `largest_cc_frac` (8-connected lớn nhất — phân biệt nhân M 42 vs cụm sao rời M 45!) · 10) `n_cc_core_per_mpx` (số vùng lõi tách rời — nhiều ở cụm sao, 1–2 ở thiên hà/M 42) · 11) `core_compactness` (`area / (bbox_area)` & tỷ lệ bán kính `R80/R20` quanh tâm sáng nhất) · 12) `radial_concentration_r20_r80` |
| **C. Năng lượng đa tỷ lệ (Wavelet / DoG) cho cấu trúc trung–lớn** | **5** | Làm mượt Gaussian nhanh với `σ = {2, 6, 16, 40}` px trên `480×270` (~`0.4 ms`): 13) `dog_fine_ratio` (`std(L - G2) / sig_sky` — mật độ sao mịn/nhiễu) · 14) `dog_mid_ratio` (`std(G2 - G6) / sig_sky` — sợi khí / nhánh xoắn ốc) · 15) `dog_broad_ratio` (`std(G6 - G16) / sig_sky` — quầng phản xạ / halo) · 16) `dog_mottle_ratio` (`std(G16 - G40) / sig_sky` — tương đồng `sig_mottle`) · 17) `mid_to_broad_energy` (`E(2..6) / max(E(6..40), eps)`) |
| **D. Sắc độ tín hiệu vượt nền (`> 4σ`)** | **5** | Trên pixel `lum > sky_med + 4 * sig_sky`: 18) `active_4sig_frac` (tỷ lệ diện tích tín hiệu) · 19) `active_15sig_frac` · 20) `rg_above_4sig` (`median((R - sky_R) / max(G - sky_G, eps))`) · 21) `bg_above_4sig` (`median((B - sky_B) / max(G - sky_G, eps))` — phát hiện quầng phản xạ xanh NGC 7023/M 45 vs phát xạ đỏ Hα) · 22) `halo_color_contrast` (`(B/G) trên [4σ..15σ]` trừ `(B/G) trên >30σ`) |
| **E. Bối cảnh phiên sẵn có (`infer_regime`)** | **4** | 23) `is_lp_or_dual` (`band in {"broadband_lp", "dual_band"}`) · 24) `is_broadband` (`band == "broadband"`) · 25) `log1p(star_density_per_mpx)` · 26) `log1p(max(median_fwhm, 0.0))` |

---

## 4. Công thức quyết định & So sánh 2 Phương án Thực thi (`< 5 ms` CPU)

### 4.1 Hợp đồng toán học đầu ra & Ngưỡng an toàn (`UNCERTAIN`)

Gọi $x \in \mathbb{R}^{26}$ là vector đặc trưng (chuẩn hóa robust theo median/IQR của tập train, kèm kẹp ngoại lai $\tilde{x}_j = \text{clip}((x_j - \mu_j)/s_j, -8, 8)$), $z \in \mathbb{R}^4$ là logits cho 4 lớp `{HDR_CORE, REFLECTION_CLUSTER, FAINT_EMISSION_LP, COMPACT_GALAXY_STARFIELD}`. Áp dụng **Temperature Scaling** ($T > 0$ học trên tập calibration):

$$p_c = \frac{\exp(z_c / T)}{\sum_{k=1}^{4} \exp(z_k / T)}, \qquad \hat{c} = \arg\max_k p_k, \qquad \text{conf} = \max_k p_k$$

Quy tắc fallback an toàn (khớp OOD + `UNCERTAIN`):
- Tính khoảng cách Mahalanobis đường chéo $d_{\text{ood}}(x) = \sqrt{\frac{1}{26}\sum_{j=1}^{26} \tilde{x}_j^2}$.
- Nếu $\text{conf} < \tau$ *(dự kiến $\tau \in [0.65, 0.72]$ tối ưu trên LOOO sao cho 0 ca sai nguy hiểm)* **HOẶC** $d_{\text{ood}}(x) > d_{\max}$ **HOẶC** `band in {"mixed", "unknown"}` **HOẶC** `n_stars == 0` / thiếu dữ liệu hữu hạn (`nan_fraction > 0.5`):
  $$\text{RegimeVerdict} \longrightarrow \texttt{UNCERTAIN}$$

### 4.2 So sánh Phương án A vs Phương án B

| Tiêu chí | **Phương án A: Tiny MLP / Logistic-Residual 2 lớp (nhúng trọng số Rust/NumPy)** | **Phương án B: GBDT nông (LightGBM/XGBoost) + Cây thuần Python/Rust + Platt/Temp Scaling** |
|---|---|---|
| **Kiến trúc & kích thước** | `26 → 32 (GELU/ReLU) + Skip(26→4) → 4`, ~`1,100` params (~`4.5 KB` JSON/hằng số Rust) | `20–40` cây `max_depth=3`, ~`300` nút lá (~`15–25 KB` JSON) |
| **Độ trễ suy luận thuần (26 dims)** | **~0.005 ms** (một phép GEMV `32×26` + `4×32`, **0 chi phí `ort.InferenceSession`** nếu nhúng trực tiếp trọng số vào `finish.rs` / `numpy`) | **~0.02–0.08 ms** (duyệt 40 cây độ sâu 3 trong Rust/Python) |
| **Tổng thời gian gồm trích đặc trưng 4K** | **~1.5–2.8 ms** (nếu downscale + stats qua Rust `finish.rs` / OpenCV) | **~1.5–2.9 ms** (nút cổ chai là trích đặc trưng ảnh, không phải suy luận) |
| **Chống overfit trên ~16 `object_id`** | Rất tốt nhờ skip tuyến tính + L2 weight decay (`1e-2`) + chuẩn hóa trơn $\to$ xác suất hiệu chỉnh tự nhiên (`ECE` thấp), **biên quyết định liên tục** cho `UNCERTAIN` | Dễ tạo bậc thang xác suất gắt ở biên khi tập train chỉ có 3 `object_id` (`REFLECTION_CLUSTER`); nếu độ sâu >2 rất dễ chia cắt ranh giới riêng cho từng đối tượng thật |
| **Khả năng đọc/kiểm toán (Interpretability)** | Thấp hơn cây ở cấp từng luật đơn lẻ, nhưng có skip tuyến tính (`W_linear`) + SHAP/attribution tĩnh trên 26 chiều | Rất cao (đọc thẳng ngưỡng cây); dễ ép điều kiện cứng (vd `band == LP`) |
| **Triển khai không phụ thuộc runtime ngoài** | Không cần `onnxruntime` cho bước classifier (weights chỉ 4 KB mảng float trong JSON / `finish.rs`), parity `|Rust - Python| <= 1e-6` tầm thường | Không cần `lightgbm` lúc inference nếu export cây ra JSON/Rust, nhưng codegen cây nhiều nhánh hơn |

> [!tip] Đề xuất lựa chọn: **Phương án A (Logistic-Residual 2 lớp nhúng trọng số tĩnh JSON + Rust/NumPy)**
> Trên tập dữ liệu thật chỉ có ~`16–18 object_id`, mô hình **tuyến tính có phần dư 1 lớp ẩn `26→32→4` + L2 mạnh** tránh băm nhỏ không gian đặc trưng thành ô vuông overfitting (điểm yếu của GBDT trên <20 targets), cho **xác suất hậu nghiệm trơn** dễ đặt ngưỡng `tau` cho `UNCERTAIN`, kích thước chỉ **~4.5 KB**, và **không cần mở `InferenceSession` ONNX thứ 3** (tránh tranh chấp VRAM/init với Alcyone v10 & NAFNet v3c).

---

## 5. Bảng ánh xạ điều phối sang `plan.py` / `services.py` & Provenance

Ánh xạ áp dụng **CHỈ khi user không pin tay** (`"scene_regime"` / tham số đích chưa nằm trong `pinned`, tuân thủ F48 + AP-31):

| `SceneClass` | `nafnet_starless` | `Wavelet HDR (AP-36a)` & `HDR Roll-Off` | `Signal-Gated Deep Stretch` (`delta_d_max`, `noise_budget`) | Chuẩn bị cho `AP-41 (AI Deconv)` |
|---|---|---|---|---|
| **`HDR_CORE`** *(M 42, M 31, M 8)* | **`True`** *(khi chưa bị user tắt)* | Bật kiểm `should_engage_wavelet_hdr` + `HDR Core Roll-Off` mạnh (`alpha_hdr` theo `delta_d`) | Mở rộng vừa (`delta_d_max = 2.5`, giữ `hp_floor = 0.66`, khóa `clip99 = 0.00%`) | Chỉ deconvolve vùng ngoài lõi bão hòa (`peak < 0.80`) |
| **`REFLECTION_CLUSTER`** *(M 45, NGC 7023, IC 4592)* | **`True`** *(đặc biệt cần Wide-Halo / Core Repair sạch donut sao cụm)* | **TẮT cưỡng bức** `AP-36a` (sao sáng nhiều không có lõi tinh vân liên thông lớn) | Bảo thủ trung tính (`delta_d_max = 1.5`, ưu tiên giữ bụi tối/xanh không thổi mottle) | Bảo vệ halo sao bão hòa nghiêm ngặt (`star_halo_prot` rộng) |
| **`FAINT_EMISSION_LP`** *(NGC 7293, C34_LP, Eagle, M 27)* | **`True`** | **TẮT** (nền yếu không bão hòa lõi) | Mở khóa kéo sâu tối đa khi nền sạch (`delta_d_max = 3.5`, vẫn chịu khóa `sig_eff` mottle-cap) | Chờ bản đồ PSF không gian, ưu tiên sợi khí yếu `[O III]/Hα` |
| **`COMPACT_GALAXY_STARFIELD`** *(M 87, M 33, M 84, Milky Way)* | **`False`** *(mặc định bảo thủ giữ nguyên đơn lớp + Alcyone v10, tránh tách nhầm nhân thiên hà gọn thành sao)* | Theo `should_engage_wavelet_hdr` chuẩn (hầu như TẮT trừ lõi M 31 cực sáng) | Tắt Deep Starless stretch (`delta_d = 0`), giữ nguyên cấu trúc nhân & đĩa thiên hà | Đối tượng ưu tiên cao cho `AP-41` (gọt nhân thiên hà & sao 4 góc) |
| **`UNCERTAIN`** *(conf < `tau` hoặc OOD)* | **Giữ đúng mặc định hiện hành (`False`)** / theo cờ user | Giữ gate gốc `should_engage_wavelet_hdr` (`AP-36a`) | Nếu NAFNet bật tay thì dùng default `v3c.1` tiêu chuẩn | Không can thiệp |

### Hợp đồng Provenance & Audit (kế thừa AP-31)
- Mọi quyết định chịu chi phối bởi AP-40 ghi vào `RunResult` / `<master>.plan.json` (và thẻ header FITS `AP40CLS`, `AP40CONF`, `AP40MOD`):
  - `decided_by`: `"ap40:<SceneClass>@conf=0.xx"` nếu user không pin; `"user pin"` nếu user tự ghim `nafnet_starless` hoặc preset; `"ap40:uncertain-fallback"` nếu rơi về `UNCERTAIN`.
  - Trường hợp bất kỳ mục con nào không khớp nhánh thực thi (vd chạy trên CPU-only hoặc chế độ preview RAM không gọi `NAFNetStarlessSeparator`), bắt buộc ghi trung thực vào `not_applied` / `left_out_by` theo hợp đồng `EXECUTED_LABELS` — không bao giờ ghi khống đã chạy.

---

## 6. Bộ Cổng Kiểm Định Bắt Buộc (Acceptance Gates trước khi được merge code)

| Gate | Thước đo | Ngưỡng PASS bắt buộc | Cách kiểm chứng |
|---|---|---|---|
| **G1 — Độ trễ & Chronos Đ4** | Thời gian trích 26 đặc trưng + suy luận trên master 4K (`3840×2160`) + số lượt đọc đĩa thêm | **`median <= 3.5 ms`**, **`P95 <= 5.0 ms`** CPU; **`extra_disk_reads == 0`** | Benchmark xen kẽ `N=20` lần trên `ngc7293_825_star_2key.fits` & `M42_master_v3.fits` với `ASTROSTACK_DISABLE_RUST=0/1` |
| **G2 — Chính xác LOOO & Ma trận phạt lỗi nguy hiểm** | Leave-One-Object-Out trên tập **object_id thật** (tuyệt đối không rò sub-stack cùng đối tượng) | Macro-F1 `>= 0.85` trên các ca rõ (`conf >= tau`); **0 ca lỗi nguy hiểm** nhận nhầm `M 87` / `NGC 7023` thành nhánh kéo mạnh hoặc kích NAFNet phá nhân gọn (`danger_error_rate == 0%`) | `scripts/eval_ap40_looo.py` xuất confusion matrix + log từng object bị giữ làm holdout |
| **G3 — Fallback bảo thủ `UNCERTAIN` & OOD** | Hành vi trên `NGC7293_master*.fits` (no-star), ảnh đơn sắc/toàn 0, `band="unknown"`, và hỗn hợp nhân tạo | **100% ca OOD / `conf < tau`** rơi về `UNCERTAIN` và đầu ra pixel **bit-identical (`max \|Δ\| == 0.0`)** với đường mặc định hiện tại | Unit test riêng `tests/test_ap40_scene_classifier.py` |
| **G4 — Bất biến chất lượng 4K & Không hồi quy Holdout** | Chạy E2E trên 6 target (`M 42`, `M 45`, `NGC 7293`, `C34_LP`, `M 87`, `NGC 7023`) dưới chế độ 0-knob auto | `M 87` & `NGC 7023` retention `>= 96%` (mục tiêu `>= 99%`, không sụt so với mốc `v3c.1`), `M 42 clip99 == 0.00%`, `52 Cygni` & `M 45` giữ sạch halo/donut như `v3c.1` | Harness đối chiếu nối từ `eval_holdout_e2e.py` + `apply_services` |
| **G5 — Toàn vẹn Test Suite & Rust Parity** | Parity `|Rust - Python|`, provenance `plan.json`, full targeted tests | Parity `<= 1e-6`; 0 failed trên `test_pilot_regime.py`, `test_pilot_plan.py`, `test_pilot_services.py`, `test_ap36_hdr_nafnet.py`, `test_ap39_finish_rust_parity.py` | `py -3.13 -m pytest ... -v` & `cargo test` (`0` clippy warning) |

---

## 7. Kết quả Đo đạc Giai đoạn 1 & Cấu hình Đã Chốt (`2026-12-06`)

### 7.1 Thẩm định các ca ranh giới (`M 31`, `M 20`, `M 17`, `C 6`)
1. **`M 31` (`M_31_1548x10sec_T40degC_2026-07-23.fit`, IRCUT):** Đo trực tiếp qua `nafnet_starless_v3c.onnx` cho `ext_retention = 0.995346`, `core99_retention = 0.996284`, `core99_max_ratio = 0.992033`, `bulge_retention = 0.994580` (`repass=6, repaired_stars=0`, tương đương `M87_master_v3.fits` ở `0.993663`); `largest_cc_diff15_frac = 0.00068` $\rightarrow$ gán nhãn **`COMPACT_GALAXY_STARFIELD`**, giữ `nafnet_starless=False` mặc định và **tách độc lập** `Wavelet HDR (AP-36a)` chạy theo `should_engage_wavelet_hdr` để thiên hà lõi sáng vẫn nén HDR khi chạm ngưỡng clip mà không kéo Starless Deep.
2. **`M 20` (`Stacked_209_M_20_10.0s_LP`):** `df999 = 84.1`, `df9999 = 136.6`, `lcc_80 = 0.00555`, `st_p999 = 0.960` $\rightarrow$ **`HDR_CORE`**.
3. **`M 17` (`Stacked_30/38_M_17_10.0s_LP`):** `df999 = 26.6/43.4`, `df9999 = 49.9/81.7`, `lcc_80 = 0.00043/0.00065` $\rightarrow$ **`FAINT_EMISSION_LP`**.
4. **`C 6` (`Stacked_25_C_6_10.0s_IRCUT`):** Sau khử vignette 2D bậc hai (`_fast_poly_bg`), `df999 = 9.5`, `lcc_80 = 0.00001`, `pk/sky = 9.98` $\rightarrow$ **`COMPACT_GALAXY_STARFIELD`**.

### 7.2 Bất biến dịch pixel (Shift-Invariance) & Chọn bộ lấy mẫu (`nearest_280`)
Kiểm tra dịch lưới `(dx, dy) ∈ {(0,0), (3,0), (0,7), (7,7), (11,3), (11,11)}` trên `{M 87, M 42, NGC 7023, C34_LP}`:
- **`nearest_280` (đã chốt):** `0/24` ca lật nhãn (`0/6` trên cả 4 đối tượng): `M 87` (`COMPACT_GALAXY 0.780`, `max|Δp| = 0.0950`), `M 42` (`0.989`, `0.0058`), `NGC 7023` (`0.931`, `0.0335`), `C34_LP` (`0.784`, `0.1082`). Độ trễ CPU 4K benchmark phòng lab: `median = 2.958 ms`, `P95 = 3.127 ms`, `min = 2.882 ms`.
- **`box2_280` & `box3_280` (ĐÃ BÁC):** Bị lật nhãn trên `M 87` (`2/6` shifts lật `M 87` $\rightarrow$ `REFLECTION_CLUSTER` với `p = 0.922 / 0.965`, `max|Δp| = 0.6110`) do phép trung bình ô 2×2/3×3 làm giảm một nửa nhiễu nền `sig_hp` khiến SNR biểu kiến tăng giả gấp đôi.

### 7.3 Bảng LOOO song song & Chọn mô hình (`ModelA-MLP16`, `tau = 0.62`)
Tập đo cuối gồm **69 hàng thực** thuộc **20 `object_id`** (`integrity_fail_on_valid = []`) + **9 ca OOD** (`9/9` bị chặn về `UNCERTAIN` trên mọi model) + **64 mẫu tổng hợp vật lý chỉ bơm vào tập train từng fold**.

| Theo dõi / Nhóm LOOO | `Linear` / `MLP16` (`tau = 0.62`, Track B +Synth-Train-Only) | Độ phủ (`cov`) | Macro-F1 | Acc | Danger Error | Ghi chú ranh giới |
|---|---|---|---|---|---|---|
| **A. Nhãn `object_id` gốc (69 hàng)** | `ModelA-MLP16` (`~492` params) | `82.6%` (`57/69`) | `0.777` | `0.842` | `5.3%` (`3`) | 3 ca sai nguy hiểm đều là sub-stack 5–20f `NGC7023_*_A_lin` bóc pedestal |
| **A'. Nhãn `object_id` gốc — Master chuẩn `≥14f` (50 hàng)** | `ModelA-MLP16` | `74.0%` (`37/50`) | `0.804` | `0.838` | **`0.0%` (`0`)** | 0 ca sai nguy hiểm trên toàn bộ master chuẩn `≥14f` |
| **B. Trạng thái vật lý `HDR_CORE` (69 hàng)** *(M42_sub15, M42_stress20, M8_52f chuyển `FAINT_EMISSION_LP`)* | `ModelA-MLP16` | `85.5%` (`59/69`) | **`0.919`** | **`0.932`** | `5.1%` (`3`) | `F1` tăng `+0.142` nhờ chuẩn hoá định nghĩa lõi HDR vật lý (`core_diff_20sig >= 0.0020` & `lcc >= 0.0025`) |
| **B'. Trạng thái vật lý `HDR_CORE` — Master chuẩn `≥14f` (50 hàng)** | `ModelA-MLP16` | `74.0%` (`37/50`) | **`0.959`** | **`0.973`** | **`0.0%` (`0`)** | Chỉ 1 ca lệch (`_m33_279_rgb_addscale.fits`), `Danger = 0.0%` |

*(Track A Pure Real không synth priors: `Linear@0.62` `F1=0.721, Danger=14.3%`; `MLP16@0.68` `F1=0.720, Danger=15.4%`; `GBDT(d=2)@0.62` `F1=0.436, Danger=22.0%` — chứng minh Track B + `MLP16` vượt trội rõ về cả độ phủ lẫn an toàn.)*

### 7.4 Hợp đồng kiến trúc triển khai (Giai đoạn 2 — đã chốt)
- **Trọng số đóng băng:** `D:\tapcode\regime_lab_ap40\ap40_regime_mlp16.json` (`version = "ap40_mlp16_v1"`, `T = 2.7000`, `tau = 0.62`, `d_lim = 3.2000`, `20,960 B`) nhúng thành `src/astrostack/models/ap40_regime_mlp16.json`.
- **Hạt nhân tính toán song trùng (`|Rust - Python| <= 1e-6`):** Triển khai đúng một thuật toán xác định (lấy mẫu `nearest_280` chỉ số nguyên `(r*ch)//th, (c*cw)//tw`, `box_area_2d` 40×24, `gauss_sep` 1D `BORDER_REPLICATE`, `median5x5_2d`, `connectedComponentsWithStats` 8-CC, chuẩn hóa `clip((v-med)/scale, -8, 8)`) trong cả Rust (`rust/astrostack_core_rs/src/finish.rs::ap40_extract_and_infer_rs`, `#![deny(unsafe_code)]`, `rayon`) và Python fallback (`src/astrostack/pilot/scene_classifier.py`, chạy khi `ASTROSTACK_DISABLE_RUST=1`). Thử nghiệm đối chiếu trên toàn bộ 58 master chuẩn không-`A_lin` đạt `58/58` (`wrong=[]`, `danger=[]`).
- **Tách cổng Wavelet HDR & Tôn trọng Pin:** `services.py` đọc `master` sẵn có trong RAM (Chronos Đ4 = 0 lượt đọc đĩa thêm), tôn trọng pin thủ công của user cho `nafnet_starless`; khi chưa pin, chỉ kích `NAFNetStarlessSeparator` ở 3 lớp `{HDR_CORE, REFLECTION_CLUSTER, FAINT_EMISSION_LP}`, giữ `COMPACT_GALAXY_STARFIELD` và `UNCERTAIN` ở chế độ bảo thủ mặc định (`nafnet_starless=False`), đồng thời kích `gamut_ceiling_wavelet_hdr(..., auto_only=True)` độc lập theo `should_engage_wavelet_hdr` (cưỡi HDR ngay cả trên lõi thiên hà sáng kiểu M 31 mà không kéo Starless). Stamp header `AP40CLS`, `AP40CONF`, `AP40MOD` + provenance `decided_by` / `left_out_by`.

---

## Liên kết

- [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (`AP-20`, `AP-36c.1`, `AP-40`, `AP-41`)
- [[pilot]] (`plan.py`, `run.py`, `regime.py`) · [[qc]] (`self_check.py`, `beauty_metrics.py`) · [[ai]]
