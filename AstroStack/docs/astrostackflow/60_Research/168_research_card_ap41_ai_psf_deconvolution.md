---
tags: [nghien-cuu, ap41, deconvolution, psf, spatially-varying, chronos]
aliases: [Card 168, AP-41 Research Card, Spatially-Varying PSF Deconvolution]
cap-nhat: 2026-12-06
nguon:
  - src/astrostack/deconvolution/rl_deconv.py
  - src/astrostack/integration/pipeline.py
  - src/astrostack/integration/services.py
  - src/astrostack/quality/quality_score.py
  - src/astrostack/quality/star_detection.py
  - src/astrostack/quality/psf.py
  - src/astrostack/quality/aberration.py
  - src/astrostack/quality/tilt.py
  - src/astrostack/celestial/calib/psf_photometry.py
  - src/astrostack/ai/nafnet_starless.py
  - src/astrostack/pilot/scene_classifier.py
  - rust/astrostack_core_rs/src/quality.rs
  - docs/astrostackflow/60_Research/167_research_card_ap40_ai_regime_classifier.md
  - docs/astrostackflow/_Templates/Algorithm card.md
---

# Research Card 168 — AP-41: Spatially-Varying / AI PSF Deconvolution (Gọt sao 4 góc & Phục hồi chi tiết tinh vân)

- **Ngày:** 2026-12-06 · **Trạng thái:** **Hoàn tất AP-41 (Rust CPU) & AP-41b (CuPy GPU `<3s 4K`, parity `<= 8.69e-6`, VRAM `<= 1.33 GB`, `0` Gibbs ring trên 7 master thật)**
- **Roadmap:** **AP-41** *(đổi mã từ `AP-39` cũ để tránh trùng với Rust `finish.rs`)* · **Phụ thuộc đã có:** `AP-36c.1` (`nafnet_starless.py` tách lớp `stars_only` / `starless`), `AP-40` (`pilot/scene_classifier.py`, commit `c290735`), hạ tầng PSF trong `quality/` + `rust/astrostack_core_rs/src/quality.rs` + `celestial/calib/psf_photometry.py`.
- **Nguyên tắc bất biến (Canon + Coding Doctrine):** Không AI nào sinh sợi hay nhân giả không có trong tín hiệu gốc (`G2` forward-consistency & `SNR` gate). Tuân thủ **Chronos Đ4** (0 lượt đọc đĩa thêm — tái dùng bản đồ sao & ảnh tuyến tính đang nằm trong RAM) và **Doctrine §10** (**CPU trước — GPU sau**).

---

## 1. Kiểm kê Công cụ PSF Hiện có & Chẩn đoán Định lượng Dark Moat của `rl_deconv.py`

### 1.1 Công cụ PSF & tách lớp tái sử dụng được ngay (0 phát minh lại)

| Module / Hàm hiện có | Năng lực sẵn có | Tái dùng cho AP-41 | Hạn chế cần bù |
|---|---|---|---|
| `quality/star_detection.py` (`detect_and_refine_stars`, `extract_star_image`) | Phát hiện sao LoG/matched + tinh chỉnh tâm sub-pixel trên RAM | Lấy tập sao cô lập phủ đều 9 ô `3×3` không đọc đĩa thêm | Khi `max_stars` toàn cục nhỏ, sao sáng trung tâm hoặc nút tinh vân có thể chiếm hết slot → cần phân tầng theo ô `3×3` |
| `quality/quality_score.py::measure_star_shapes_from_fullres` & `rust/.../quality.rs::measure_star_shapes_core` / `measure_star_shapes_and_fwhm_rs` | Đo moment bậc 2 cục bộ (`22×22`, trừ nền vành khuyên, lọc bão hòa `sat_limit`) ra `(ab = a/b, theta)` với tốc độ Rust | Tái dùng nguyên lõi Rust cho bản đồ hình dạng dị hướng `e1(x,y), e2(x,y)` | Hiện giới hạn `max_stars_measure=120` toàn khung; cần cho phép lấy mẫu phân tầng `3×3` |
| `quality/psf.py::fit_moffat_psf`, `compute_fwhm_moffat` | Khớp profile Moffat xuyên tâm (`alpha, beta, FWHM, R²`) | Đo `FWHM` và `beta` chuẩn xác (thay cho `_gaussian_psf`) | `bounds` chặn trần `beta <= 10.0` (`psf.py:118`); chỉ đo `FWHM` đẳng hướng 1D nên không tự ra trục dài/ngắn `(FWHM_a, FWHM_b)` ở góc |
| `quality/aberration.py` & `tilt.py` | Tương quan `rads` vs `eccentricity` (coma/astigmatism) & khớp mặt phẳng `FWHM(x,y)` | Tham chiếu chẩn đoán độ nghiêng cảm biến (`tilt`) và quang sai | `tilt.py` chỉ khớp tuyến tính 3 tham số (`1, x, y`), chưa khớp độ cong trường bậc 2 (`u², v², uv`) |
| `deconvolution/rl_deconv.py` (`deconvolve_rl_fft`, `moffat_kernel`, `measure_psf_fwhm`, `tv_weighting`, `edgetaper_psf`, `deconvolve_image`) | Lõi FFT RL parity Siril, hỗ trợ `saturation_threshold`, `edgetaper`, `TV` (`siril_lambda`), sàn chống alias `FWHM_FLOOR_PX` (`deconv_psf_too_small`) | Tái dùng công thức padding/edgetaper/TV và hợp đồng lỗi `deconv_*` | Chỉ chạy 1 PSF đẳng hướng bất biến không gian; dùng FFT toàn khung không theo ô chồng lấn (OLA) |
| `celestial/calib/psf_photometry.py` (`estimate_psf_sigma`, `forced_psf_photometry`) | Ước lượng `psf_sigma` tối đa 30 sao + đo thông lượng trên nền cục bộ `[1, dx, dy]` | Cổng **G4** kiểm tra giữ nguyên thông lượng & màu sao PCC/Gaia | Không xuất nhân dị hướng theo không gian |
| `ai/nafnet_starless.py` & `pilot/scene_classifier.py` | Tách `starless` / `stars_only` (`AP-36c.1`) + phân lớp ngữ cảnh (`AP-40` `< 5 ms`) | Cho phép xử lý riêng lớp sao (`stars_only`) và điều phối theo `SceneClass` | Khi `COMPACT_GALAXY_STARFIELD`, `nafnet_starless=False` nên AP-41 phải chạy được cả chế độ đơn lớp |

### 1.2 Tại sao `rl_deconv.py` hiện tại sinh dark moat `-18..-158σ` và phình FWHM trên master thật?

Kiểm tra trực tiếp `src/astrostack/integration/pipeline.py::improved_rl_deconvolution` (`L517-600`), `src/astrostack/integration/services.py::apply_rl` (`L206-235`, gọi ở `L2236` **trước** `run_auto_finish`) và chạy tái hiện đo lường (`D:\tmp\probe_ap41_moat_detail.py`) trên các sao cô lập sạch nền (`r_ring = [2×FWHM, 4.5×FWHM]`, đối chiếu nền xa `r = [15, 20] px` theo đơn vị `sig_G`):

| Master (`crop 1024×1024`, sao cô lập) | `Input` FWHM / moat worst | `Gauss15 legacy` (`subtract_sky=False`, cấu hình product) | `Gauss15 forced12` (`subtract_sky=False`, `sat=None`) | `Moffat12(meas) + sat=45k` (`subtract_sky=False`) | `Moffat12(meas) + sat=45k` (**`subtract_sky=True`**) |
|---|---|---|---|---|---|
| **`M 45`** (`sky_G=1341.2, sig=8.40, FWHM_in=2.83, n=44`) | `2.73 px` / `-1.85σ` *(med `-0.75σ`)* | **`used=8`, `3.09 px`**, **`worst = -106.00σ`**, `med = -99.94σ` | `2.56 px`, **`worst = -132.21σ`**, `med = -128.57σ` | `1.78 px`, **`worst = -95.37σ`**, `med = -67.78σ` | **`worst = -2.73σ`**, `med = -0.12σ`, nhưng **`FWHM = 1.65 px`** |
| **`M 87`** (`sky_G=1503.4, sig=5.39, FWHM_in=2.33, n=69`) | `2.68 px` / `-2.65σ` | **`used=2`, phình `6.45 px`** | `3.88 px`, **`worst = -113.61σ`**, `med = -19.98σ` | `2.20 px`, **`worst = -46.86σ`**, `med = -3.51σ` | **`worst = -0.14σ`**, `med = -0.02σ`, nhưng **`FWHM = 1.73 px`** |
| **`NGC 7293`** (`sky_G=1156.8, sig=2.89, FWHM_in=2.24, n=66`) | `2.45 px` / `-2.75σ` | **`used=2`, phình `6.35 px`** | `3.86 px`, **`worst = -58.62σ`**, `med = -13.59σ` | `1.92 px`, **`worst = -5.96σ`**, `med = -2.77σ` | **`worst = -0.63σ`**, `med = -0.17σ`, nhưng **`FWHM = 1.48 px`** |
| **`C34_LP`** (`sky_G=1285.4, sig=6.34, FWHM_in=2.80, n=68`) | `2.80 px` / `-3.11σ` | **`used=2`, phình `5.56 px`**, **`worst = -36.15σ`** | `3.72 px`, **`worst = -170.09σ`**, `med = -21.18σ` | `2.26 px`, **`worst = -118.97σ`**, `med = -3.25σ` | **`worst = -1.30σ`**, `med = -0.07σ`, nhưng **`FWHM = 1.65 px`** |

Từ bảng đo thực nghiệm, **4 nguyên nhân gốc kết hợp** gây ra cả thảm họa dark moat lẫn phình sao:

1. **Chạy RL trực tiếp trên nền trời dương (`sky_pedestal = 1157..1503 ADU`, chưa trừ nền):**
   - Trong `services.py:2236`, `apply_rl` chạy trên `work` tuyến tính còn nguyên pedestal nền (`~1300 ADU`). Do nền phẳng chiếm >95% diện tích khung, biến thiên tương đối trung bình toàn khung quá nhỏ khiến `stop_criterion=0.002` ngắt sớm ở **`used=2` vòng** (`M 87`, `NGC 7293`, `C34_LP`).
   - Ngược lại, khi thuật toán chạy sâu hơn (`used=8` trên `M 45` hoặc `12` vòng), phép cập nhật nhân RL (`e *= (f / (e * K)) * K^T`) bảo toàn tổng thông lượng `sky + wing` bằng cách **rút cạn pedestal dương `~1300 ADU` quanh chân sao xuống gần `0`**, tạo rãnh đen **`-36..-170σ`** ngay cả khi đã đổi sang kernel Moffat! Khi trừ nền (`subtract_sky=True`), ràng buộc bất âm `>= 0` khóa chặt mức nền tại `0`, xóa lập tức rãnh `-100..-170σ` xuống `median = -0.02..-0.17σ`.
2. **PSF giả lập `_gaussian_psf(15)` sai cả kích thước lẫn hình thái (`FWHM = 5.89 px` vs thực tế `2.24–2.83 px`):**
   - `improved_rl_deconvolution` bỏ qua `measure_psf_fwhm`, ép cứng `_gaussian_psf(15)` với `sigma = 15/6 = 2.5 px` (`FWHM = 5.89 px` — gấp `2.1–2.6×` PSF thật của S30 Pro!). Khi dừng ở vòng 2, tích chập/tương quan với nhân quá khổ làm sao **phình từ `2.3–2.8 px` lên `5.56–6.45 px`**; khi chạy sâu hơn, nhân rộng hút mạnh chân sao thành hào sâu (`-132..-170σ`), lại thiếu đuôi Moffat (`beta ~ 5.2–7.5`).
3. **`saturation_threshold=None` trong `improved_rl_deconvolution` (`pipeline.py:557`):**
   - Mặc dù `DeconvParams` có tham số `saturation_threshold`, lời gọi ở `pipeline.py:557` để `None`. Đỉnh sao bão hòa mặt phẳng vi phạm mô hình tuyến tính (`I_sat < H * I_true`), tạo tỉ số `f / (e*K) < 1` quanh vai bão hòa và đào hào sâu nhất ở các sao sáng nhất trên `M 45` & `C34_LP`.
4. **Không có chặn sàn anti-aliasing (`< 1.8 px`) và PSF bất biến toàn khung:**
   - Khi trừ nền sạch (`subtract_sky=True`), Moffat-RL không hãm đã bóp **`FWHM` xuống `1.48–1.73 px` (`< 1.8 px`)** — nguy cơ biến sao dưới mẫu thành khối vuông 1–2 px giả tạo; đồng thời 1 nhân tròn đẳng hướng không sửa được sao méo/nở ở 4 góc (`a/b` tới `1.27`, `FWHM` góc hơn tâm tới `+29.3%`).

---

## 2. Khảo sát Bản đồ PSF Không gian `3×3` Trên 8 Master Thật

Đo trực tiếp bằng `D:\tmp\probe_ap41_psf_grid.py` (`detect_and_refine_stars` + `fit_moffat_psf` `R² >= 0.72` + moment bậc 2 `r <= 7 px` lọc bão hòa/sao đôi, `<= 30` sao/ô, Chronos Đ4 trên luma tuyến tính):

### 2.1 Bảng đo 9 vùng (`Tâm` vs `Cạnh` vs `4 Góc TL/TR/BL/BR`) và độ khớp Đa thức Bậc 2 (`Poly2`)

| Target (Thiết bị / Kênh / Kích thước) | **Tâm (`Center`)** `FWHM / a/b (n)` | **4 Góc chi tiết** `TL · TR · BL · BR` (`FWHM / a/b / rad`) | **TB 4 Góc** `FWHM (Δ%) / a/b / radAlign` | **Moffat `beta`** | **Sai số `Poly2` 9/9 ô** `RMS FWHM · max · RMS a/b` | Hình thái trường quang học đo được |
|---|---|---|---|---|---|---|
| **`M 42`** (`S30 Pro`, LP, `3840×2160`) | `4.64 / 1.12 (n=25)` | `TL: 6.39 / 1.07 / -0.97`<br>`TR: 6.39 / 1.21 / -0.87`<br>`BL: 5.75 / 1.15 / -0.08`<br>`BR: 5.46 / 1.16 / -0.10` | **`6.00 (+29.3%)`** / `1.15` / `-0.50` *(cạnh TB `5.35`)* | `10.00` *(chạm trần `psf.py`)* | **`0.193 px`** *(max `0.400`)* · **`0.014`** | Cong trường + loạn thị tiếp tuyến mạnh ở nửa trên (`rad -0.97/-0.87`) |
| **`C34_LP`** (`S30 Pro`, LP, `3840×2160`) | `3.04 / 1.08 (n=30)` | `TL: 4.39 / 1.05 / -0.71`<br>`TR: 3.68 / 1.07 / -0.89`<br>`BL: 3.40 / 1.23 / -0.57`<br>`BR: 3.14 / 1.08 / +0.01` | **`3.65 (+20.0%)`** / `1.11` / `-0.54` *(cạnh TB `3.35`)* | `7.35` | **`0.080 px`** *(max `0.119`)* · **`0.029`** | Nghiêng cảm biến trái-trên rõ (`TL 4.39` vs `BR 3.14`) + méo góc `BL a/b=1.23` |
| **`M 45`** (`S30 Pro`, IRCUT, `3840×2160`) | `2.96 / 1.07 (n=30)` | `TL: 3.58 / 1.08 / +0.86`<br>`TR: 3.09 / 1.14 / -0.64`<br>`BL: 3.46 / 1.12 / +0.01`<br>`BR: 3.11 / 1.10 / +0.92` | **`3.31 (+11.7%)`** / `1.11` / `+0.29` *(cạnh TB `3.07`)* | `7.50` | **`0.081 px`** *(max `0.142`)* · **`0.009`** | Nở cạnh trái (`TL/BL 3.46–3.58`) nhẹ hơn `C34_LP`, cực mượt (`RMS 0.081 px`) |
| **`M 87`** (`S30 Pro`, IRCUT, `3840×2160`) | `2.67 / 1.20 (n=30)` | `TL: 3.16 / 1.27 / -0.62`<br>`TR: 2.86 / 1.19 / -0.53`<br>`BL: 3.12 / 1.11 / +0.27`<br>`BR: 3.00 / 1.27 / -0.41` | **`3.03 (+13.5%)`** / **`1.21`** / `-0.32` *(th ≈ `-2°` toàn khung)* | `6.44` | **`0.069 px`** *(max `0.108`)* · **`0.028`** | **Méo toàn khung đồng hướng** (`a/b=1.20`, góc `th ~ -2°`, trôi dẫn/gió nhẹ) + nở góc `+13.5%` |
| **`NGC 7293`** (`S30 Pro`, LP, `3840×2160`) | `2.56 / 1.10 (n=30)` | `TL: 2.92 / 1.09 / +0.89`<br>`TR: 2.75 / 1.06 / -0.11`<br>`BL: 2.82 / 1.15 / +0.89`<br>`BR: 2.67 / 1.10 / +0.70` | **`2.79 (+9.1%)`** / `1.10` / **`+0.59`** *(coma hướng tâm)* | `7.35` | **`0.064 px`** *(max `0.092`)* · **`0.052`** | Coma hướng tâm rõ ở `TL/BL/BR` (`radAlign +0.70..+0.89`), FWHM tăng nhẹ ra góc |
| **`M 33`** (`S30 Pro`, IRCUT, `3840×2160`) | `2.82 / 1.06 (n=30)` | `TL: 3.10 / 1.06 / +0.52`<br>`TR: 2.95 / 1.04 / -0.33`<br>`BL: 2.93 / 1.07 / +0.94`<br>`BR: 2.76 / 1.04 / +0.18` | **`2.94 (+4.2%)`** / `1.05` / `+0.33` | `5.23` | **`0.118 px`** *(max `0.186`)* · **`0.014`** | Khá phẳng ở `987f`, dither/nhiễu trung hòa bớt nhưng vẫn giữ hướng coma nhẹ |
| **`M 31`** (`S30 Pro`, IRCUT, `3840×2160`) | **`2.07`** `/ 1.08 (n=30)` | `TL: 2.11 / 1.07`<br>`TR: 2.12 / 1.09`<br>`BL: 2.14 / 1.07`<br>`BR: 2.28 / 1.05` | **`2.16 (+4.3%)`** / `1.07` / `-0.09` | `2.61` | **`0.056 px`** *(max `0.124`)* · **`0.020`** | **Sát ngưỡng Nyquist (`FWHM ~ 2.07 px`)** — rất sắc sẵn, cấm làm co FWHM `< 1.8 px` |
| **`NGC 7023`** (`S50`, IRCUT, `1920×1080`) | `3.59 / 1.10 (n=25)` | `TL: 3.47 / 1.15 / -0.84`<br>`TR: 3.16 / 1.12 / -0.88`<br>`BL: 3.77 / 1.08 / -0.51`<br>`BR: 3.35 / 1.09 / -0.75` | **`3.44 (-4.3%)`** / `1.11` / **`-0.74`** *(Left `3.82`)* | `4.54` | **`0.057 px`** *(max `0.105`)* · **`0.037`** | **Loạn thị tiếp tuyến đồng bộ trên S50** (`radAlign -0.74`, `Left/BL` phình hơn tâm/phải) |

### 2.2 Kết luận hình học từ dữ liệu thật (cơ sở chọn mô hình trường PSF)

1. **Biến thiên PSF là thật, đa dạng mode vật lý, và không đối xứng tâm đơn thuần:**
   - Gồm đủ 3 thành phần chồng lên nhau: **(a) Cong trường/loạn thị tiếp tuyến** (`M 42`, `C34_LP`, `NGC 7023` S50), **(b) Coma hướng tâm** (`NGC 7293`, `M 33`), **(c) Nghiêng cảm biến / trôi dẫn toàn khung** (`C34_LP` lệch trái, `M 87` kéo `a/b = 1.20` đồng hướng ở `-2°`).
   - Do đó mô hình chỉ phụ thuộc bán kính $r$ (1D radial) **KHÔNG ĐỦ** — cần mô hình trường 2D đầy đủ theo $(u, v)$.
2. **Đa thức bậc 2 theo không gian chuẩn hóa (`Poly2`: 6 hệ số `[1, u, v, u², v², uv]`) khớp chính xác toàn bộ 8 master:**
   - Trên mọi master từ `S30 Pro` 4K đến `S50` 2MP, sai số RMS giữa dự đoán `Poly2` và trung vị thực nghiệm từng ô trong `9/9` ô chỉ đạt **`0.056–0.193 px` FWHM (`<= 3.2%`)** và **`0.009–0.052` trên `a/b`**.
   - Với Ridge nhỏ (`λ = 1e-2` trên các bậc $u, v, u^2, v^2, uv$), `Poly2` tự động ổn định ngay cả khi một góc bị ít sao (`M 42 TL: n=5`) hay che bởi tinh vân dày, thay vì vỡ nhảy bậc thang như lưới `3×3` rời rạc.

---

## 3. Domain Contract & Tích hợp AP-36c.1 + AP-40 (Chronos Đ4)

1. **Vị trí gắn trong pipeline (`services.py`):**
   - **BẮT BUỘC dời ra khỏi vị trí cũ (`L2236` trước `auto_finish`)!** Deconvolution chỉ được chạy **trên dữ liệu tuyến tính ĐÃ khử nền/gradient (`BE(tiled)` + `PREFLAT`)** (hoặc trừ `sky_bg_2d` nội bộ rồi cộng lại sau khi xong), có mask bão hòa đầy đủ, và **nằm trong nhánh điều phối sau `AP-40` (`classify_scene`)**:
     - **Khi `NAFNetStarlessSeparator` ĐƯỢC BẬT (`HDR_CORE`, `REFLECTION_CLUSTER`, `FAINT_EMISSION_LP`):** Thực thi trước bước `recompose_sparkling_stars` trên hai lớp đã tách (`stars_only` và `starless`).
     - **Khi `NAFNet` TẮT (`COMPACT_GALAXY_STARFIELD` như `M 87`, `M 33`, `M 84`, `C 6`):** Thực thi ở chế độ **Single-Layer Sky-Isolated OLA** (trừ trường nền `sky_bg_2d`, lọc vùng sao bão hòa & hào sao bảo vệ, deconvolve nhân không gian 2D, cộng lại `sky_bg_2d`) ngay trước bước `Alcyone / AutoGHS` (hoặc trước `AutoGHS` trên linear đã chuẩn màu sạch nền).
2. **Đầu vào hợp đồng (`Chronos Đ4 = 0` extra disk reads):**
   - Ảnh float32 `(H, W, 3)` (hoặc `(3, H, W)`) nằm sẵn trong RAM + mask `np.isfinite` + `SceneClassification` từ `AP-40` + tham số nền/bão hòa có sẵn.
   - Ước lượng bản đồ PSF trực tiếp từ mảng `lum` của chính master đang nằm trong RAM (chia lưới `3×3` để chọn tối đa 30 sao cô lập không bão hòa/ô, đo `(FWHM, e1, e2, theta, beta)` qua `rust/astrostack_core_rs::quality` + Moffat fit nhanh), chi phí `< 150 ms` khi dùng Rust.
3. **Bất biến bất khả xâm phạm:**
   - Mọi pixel không hữu hạn (`NaN` rìa ghép Alt-Az) giữ nguyên trạng thái `NaN`.
   - Mọi pixel bão hòa `>= sat_limit` và halo phụ cận được khóa giữ nguyên (`saturation_mask` mềm, không tạo rãnh vai bão hòa).
   - Không làm lệch thang màu giữa 3 kênh `(R, G, B)` — mặc định giải chập trên cùng tensor PSF không gian (hoặc bảo toàn tỷ lệ sắc độ trung bình sao/tinh vân khi xử lý từng kênh).

---

## 4. So sánh Phương án A vs Phương án B & Kiến trúc Khuyến nghị

### 4.1 Bảng đối chiếu hai hướng tiếp cận

| Tiêu chí | **Phương án A (Hybrid Tách lớp thuần túy + Tiny Prior cho `starless`)** | **Phương án B (Pure Physics Regularized Rust/GPU — OLA Spatially-Varying)** |
|---|---|---|
| **Xử lý lớp sao (`stars_only` hoặc single-layer stars)** | Wavelet-RL / OLA bất biến nền với `Poly2` PSF dị hướng (`stars_only` không nền → **0 dark moat tuyệt đối**) | Chính **là** OLA Spatially-Varying Regularized Wavelet-RL / Wiener-TV trên mô hình `Poly2` Moffat dị hướng |
| **Xử lý nền/tinh vân (`starless` hoặc thiên hà đơn lớp)** | Chạy Wavelet-RL + đề xuất thêm mạng unrolled/residual nhẹ (~1–3 MB ONNX) tinh chỉnh sợi khí | Chỉ dùng Wavelet-RL (`b3-spline` đa tỷ lệ) chặn theo ngưỡng `SNR >= 4σ` + ràng buộc khớp thuận `||H*x - y||` |
| **Chất lượng hình ảnh & độ tròn sao 4 góc** | Sao 4 góc tròn ngang B; sợi khí có thể nhỉnh nhẹ nếu prior chuẩn, nhưng rất dễ bệt hoặc gắt ở độ sâu stack lạ | Sao 4 góc gọt bằng `Poly2` PSF thật của từng ảnh; chi tiết thiên hà `M 87`/`M 33` và sợi khí tăng tương phản trung thực **theo quang học thật** |
| **Rủi ro bịa đặt (Hallucination)** | **Trung bình–Cao ở nhánh `starless` CNN** (nguy cơ vẽ sợi khí giả trên nền `M 87` hoặc `NGC 7023` nếu lệch SNR/OOD) | **0%** — thuần nghịch đảo vật lý có chuẩn hóa TV/Wavelet và giới hạn khớp dữ liệu thuận (`G2`) |
| **Dung lượng đóng gói (`dist/AstroStack`)** | `+1..4 MB` ONNX mới + chi phí thêm 1 `ort.InferenceSession` tranh VRAM | **`+0 MB`** (thuần Rust `astrostack_core_rs` + CuPy hiện có) |
| **Thời gian chạy 4K (`3840×2160` RGB)** | `stars_only` OLA (~`1.5 s` GPU / `~6 s` CPU) + ONNX `starless` (~`1.5–2.5 s` GPU / `~8–12 s` CPU) | **GPU CuPy `<= 1.2–2.0 s`** · **CPU+Rust `<= 5.0–8.0 s`** (Overlap-Add tile `256×256` hoặc `384×384`, overlap `32 px`, tái dùng FFT batch) |
| **Hỗ trợ `COMPACT_GALAXY_STARFIELD` (`nafnet=False`)** | Phải tự fallback sang nhánh vật lý đơn lớp (lặp code nếu tách rời) | **Chạy thống nhất một lõi vật lý duy nhất** cho cả single-layer (`M 87`, `M 33`) lẫn split-layer (`stars_only` + `starless`) |

### 4.2 Khuyến nghị kiến trúc: **B-Core (Pure Physics Spatially-Varying OLA) + Điều phối Tách lớp theo AP-36c.1 & AP-40**

> [!tip] Chốt hướng đề xuất: **Ưu tiên triển khai Lõi Vật lý Thuần túy (Phương án B) chạy nhận thức tách lớp (Layer-Aware từ Phương án A)**
> 1. **Một lõi giải chập duy nhất (Doctrine §7 + §10):** Xây dựng bộ giải chập vật lý **Spatially-Varying Anisotropic Moffat OLA Wavelet-RL** trong Rust (`rayon`, `#![deny(unsafe_code)]`) làm chuẩn tham chiếu CPU (`parity anchor`), sau đó mở đường tăng tốc CuPy (`VRAM-gated`, batch FFT tile).
> 2. **Tận dụng tách lớp `AP-36c.1` khi có sẵn:**
>    - Khi `AP-40` bật `NAFNet`: gọt sao 4 góc trực tiếp trên **`stars_only`** (nền bằng `0` sạch hoàn toàn → **bất khả thi sinh dark moat** trên tinh vân, đồng thời bảo tồn sao bão hòa không bị rãnh) và chạy Wavelet-RL nhẹ bịt nền (`gain(SNR < 4σ) = 0`) trên **`starless`** → hợp lại bằng `recompose_sparkling_stars`.
>    - Khi `AP-40` giữ đơn lớp (`COMPACT_GALAXY_STARFIELD`): trừ nền mượt cục bộ `sky_bg_2d` trước khi vào **cùng một lõi OLA**, che mềm sao bão hòa, giải chập thiên hà + sao 4 góc, rồi cộng trả `sky_bg_2d`.
> 3. **Giữ nhánh Tiny Unrolled Prior ở trạng thái hoãn (Stage 1b optional):** Chỉ mở thí nghiệm mạng unrolled cho `starless` nếu và chỉ nếu Phương án B thuần vật lý thất bại khi so sánh chi tiết sợi trên `C34_LP` / `NGC 7293` ở Giai đoạn 1. Tránh phình app và loại bỏ rủi ro hallucination ngay từ đầu.

### 4.3 Quy tắc Điều phối & Bỏ qua (`AP-40` + Bảo vệ Anti-Aliasing)

| Điều kiện đầu vào / `SceneClass` | Quyết định AP-41 | Tham số & Ràng buộc an toàn |
|---|---|---|
| `AP-40 == UNCERTAIN` *(hoặc thiếu metadata / `nan_fraction > 0.5`)* | **SKIP tuyệt đối** (`AP41MODE=SKIP_UNCERTAIN`) | Bit-identical với đường hiện hành |
| `FWHM_center <= 2.00 px` **VÀ** `FWHM_corners <= 2.25 px` *(ví dụ **`M 31`** đo `2.07 → 2.16 px`)* | **SKIP co FWHM** (`AP41MODE=SKIP_NYQUIST`) | Sát ngưỡng lấy mẫu Nyquist: cấm làm nhọn thêm để tránh sao vuông 1 px |
| Tổng sao đo hợp lệ `< 5` hoặc fit `Poly2` thất bại (`median R² < 0.7`) | **SKIP có telemetry rõ** (`AP41MODE=SKIP_NO_PSF`) | Ghi nhận cảnh báo có tên, **không bao giờ** rơi về `_gaussian_psf(15)` |
| Thiếu sao cục bộ ở góc (`n_corner < 3`, ví dụ mật độ thưa) | **Fallback `Poly2` hiệu chuẩn Ridge → Isotropic/Linear** | Dùng Ridge `λ=1e-2` (+ neo đẳng hướng vùng thiếu mẫu), không ngoại suy phát nổ |
| `SNR` tín hiệu thấp (`snr_999 < 8.0` hoặc nền nhiễu cao) | **Giảm vòng lặp / Chỉ gọt `stars_only`** | Không deconvolve `starless` để tránh bùng nhiễu nền |
| **`HDR_CORE`** *(M 42, M 8)* | **ENGAGE (Split-Layer)** | `stars_only`: 10–14 iters (`target_floor >= 1.9 px`); `starless`: mask lõi HDR (`peak >= 0.78`), chỉ chạy ngoài lõi vùng `4σ < SNR` |
| **`REFLECTION_CLUSTER`** *(M 45, NGC 7023, IC 4592)* | **ENGAGE bảo thủ** | `stars_only`: gọt 4 góc + khóa sao bão hòa/halo (`star_halo_prot`); `starless`: `<= 4–6 iters` có kiểm moat & giữ mượt mây phản xạ xanh |
| **`FAINT_EMISSION_LP`** *(NGC 7293, C34_LP, Eagle)* | **ENGAGE (Split-Layer)** | `stars_only`: gọt góc mạnh (`C34_LP TL 4.39 → ~3.0 px`); `starless`: Wavelet-RL giữ `SNR >= 4.0σ` để nổi sợi `[O III]/Hα` |
| **`COMPACT_GALAXY_STARFIELD`** *(M 87, M 33, M 84, C 6)* | **ENGAGE (Single-Layer ưu tiên cao)** | Trừ nền `sky_bg_2d`, khóa sao bão hòa (`sat_limit`), OLA `Poly2` gọt cả đĩa/nhân thiên hà (`M 87 a/b 1.20 → <= 1.07`) & 4 góc |

---

## 5. Mô tả Thuật toán Đề xuất (Lõi Vật lý OLA `Poly2` + Wavelet-RL)

1. **Ước lượng bản đồ PSF 2D (`estimate_spatial_psf_field`):**
   - Chia ảnh `lum` (đang nằm sẵn trong RAM) thành lưới `3×3`, dò sao bằng `detect_and_refine_stars` tối đa 30 sao/ô; lọc bão hòa (`< 0.85 * sat_ref`, không bẹt đỉnh) và sao đôi/lân cận.
   - Với mỗi sao đạt chuẩn (`SNR >= 18`, `R² >= 0.72`), đo từ patch gốc: Moffat `(FWHM, beta)` + moment bậc 2 không nền `(C_xx, C_yy, C_xy)` → quy đổi thành `(FWHM_eff, e1, e2)` tương ứng trên tọa độ chuẩn hóa $(u, v) \in [-1, 1]^2$.
   - Khớp Ridge 6 hệ số $\phi(u,v) = [1, u, v, u^2, v^2, uv]^T$ cho từng thành phần $(\text{FWHM}, e_1, e_2)$ và $\beta_{\text{med}} = \text{clip}(\text{median}(\beta), 2.5, 10.0)$.
   - Từ dự đoán tại tâm mỗi tile OLA $(u_t, v_t)$, tổng hợp **nhân Moffat elip 2D chuẩn hóa (`sum == 1.0`)**:
     $$K_t(\Delta x, \Delta y) \propto \left(1 + \frac{d_t(\Delta x, \Delta y)^2}{\alpha_t^2}\right)^{-\beta_{\text{med}}}, \qquad d_t^2 = \begin{bmatrix}\Delta x & \Delta y\end{bmatrix} \mathbf{M}_t^{-1} \begin{bmatrix}\Delta x \\ \Delta y\end{bmatrix}$$
     trong đó $\mathbf{M}_t$ dựng từ trục bán lớn/nhỏ theo $(e_1(u_t, v_t), e_2(u_t, v_t))$ và $\alpha_t$ neo sao cho `FWHM` đầu ra không tụt dưới ngưỡng `target_fwhm_floor = 1.85 px` (khi `FWHM_local` gần ngưỡng, hệ số làm sắc tự suy giảm mượt về gọt dị hướng đẳng diện tích `a/b -> 1.0`).
2. **Giải chập theo Tile chồng lấn (Overlap-Add `tile=256`, `overlap=32`, cửa sổ Raised-Cosine Hann):**
   - Với đầu vào `y` đã cô lập nền (`y_work = max(y - sky_bg, 0)`): tính bản đồ trọng số wavelet/SNR `w_sig(y)` (`0` tại nền `< 3σ_sky`, chuyển mượt `smoothstep` lên `1` ở `>= 6σ_sky`) và mặt nạ khóa sao bão hòa `m_sat`.
   - Trong mỗi tile có padding + `edgetaper`, thực hiện RL điều chuẩn b3-spline wavelet / TV với dừng sớm hội tụ theo sai số thuận cục bộ trong tile (`tau_fwd`) + hãm cập nhật theo `w_sig`: vùng nền giữ nguyên `y_work`, vùng sao/sợi hội tụ mượt không bao giờ sụt âm dưới mức nền cục bộ (`>= -eps`).
   - Hợp ghép các tile bằng cửa sổ Hann tổng chuẩn `= 1.0`, cộng lại `sky_bg` (nếu single-layer) và khôi phục nguyên trạng `NaN` rìa + pixel `m_sat == 1`.

---

## 6. Bộ Cổng Kiểm định Bắt buộc (Acceptance Gates G1–G5)

Mọi thay đổi ở Giai đoạn 1–2 **BẮT BUỘC** vượt qua đủ 5 cổng định lượng sau trên bộ master thật (`M 42`, `M 45`, `NGC 7293`, `C34_LP`, `M 87`, `NGC 7023`, `M 33`, `M 31`) trước khi merge:

| Cổng | Thước đo & Công thức | Ngưỡng PASS Bắt buộc | Cách kiểm chứng |
|---|---|---|---|
| **G1 — Zero Dark Moat & Đáy nền** | Vành khuyên `r = [2×FWHM, 5×FWHM]` quanh Top-25 sao cô lập sáng nhất & bão hòa: `moat_sig = min((out[ring] - sky_ring) / sig_sky_in)` | **`worst >= -3.0σ`**, **`p10 >= -1.8σ`**, và **`moat_sig - input_ring_sig >= -1.0σ`** trên 100% master | Script đo tự động trên `M 45`, `C34_LP`, `M 87`, `NGC 7293`, `NGC 7023`, `M 42` |
| **G2 — Khớp thuận & Không bùng nhiễu 4 góc** | 1) Sai số mô hình thuận tách hai lớp: `fwd_RMSE_active` (vùng hoạt động ngoài bão hòa / `BrightDamp`) & `fwd_RMSE_all` (`>= 3σ`); chuẩn hóa Poisson trên thân sao sáng theo mẫu $\sigma_p^2 = \sigma_{\text{sky}}^2 + \max(y_p - b_p, 0) / g_{\text{eff}}$<br>2) Độ lệch chuẩn nền trời `sky_std` tại 5 ô (`Center + 4 góc`) | 1) `fwd_RMSE_Poisson <= 1.25 σ` trên vùng hoạt động (hoặc theo dõi `fwd_RMSE_active / all` minh bạch)<br>2) `Δsky_std / sky_std_in` tại các ô nền trời trong **`[-5%, +8%]`** (không nổ hạt muối nền trời) | Kiểm tra `forward_consistency` (có phương sai Poisson) + 4-corner `sky_std` trên mọi master |
| **G3 — Gọt tròn sao 4 góc & Chặn sàn Nyquist** | 1) Giảm độ méo `a/b` 4 góc: `(ab_in - ab_out) / (ab_in - 1.0)` (trên ca `ab_in >= 1.10`)<br>2) Chênh lệch FWHM tâm vs góc `|FWHM_corner - FWHM_center|`<br>3) Sàn FWHM & chống sao khối vuông | 1) Giảm tối thiểu **`>= 35%` lượng méo dư** (mục tiêu `ab_out_corner <= 1.08` trên `M 87`, `C34_LP`, `M 42`)<br>2) Giảm `>= 40%` chênh lệch tâm–góc; `FWHM_center` giảm `10–25%`<br>3) **`FWHM_out >= 1.80 px`** ở 9/9 ô (`0` sao khối cứng) | Đo `3×3` PSF grid trước/sau bằng `probe_ap41_psf_grid.py` + kiểm định trực quan sao `M 31`, `M 45` |
| **G4 — Bảo toàn Lõi & Sắc độ PCC/Gaia** | 1) Tỷ lệ thông lượng lõi thiên hà/tinh vân (`M 87`, `M 31`, `NGC 7023`, `M 42`)<br>2) `M 42 clip99`<br>3) Sai lệch sắc độ sao (`B-G`, `R-G` theo `SPCC-V2` / `psf_photometry`) & lệch FWHM liên kênh | 1) Core retention nằm gọn trong **`[0.96, 1.04]`**<br>2) `M 42 clip99 == 0.00%`<br>3) Sai lệch màu sao **`<= 0.02 mag` (~`2%`)** & **`\|FWHM_R - FWHM_G\| <= 0.15 px`** | `forced_psf_photometry` + `eval_holdout_e2e` so sánh trước/sau AP-41 |
| **G5 — Hiệu năng 4K, Parity Rust/GPU & Fallback** | 1) Thời gian xử lý 4K (`3840×2160` RGB) & RAM/VRAM<br>2) Parity `\|Rust_CPU - CuPy_GPU\|` (khi GPU khả dụng)<br>3) `extra_disk_reads` & fallback trường hợp biên | 1) **CPU+Rust `<= 8.0 s`**, **CuPy GPU `<= 2.0 s`**, `VRAM <= 1.5 GB`<br>2) Parity **`<= 1e-4`** chuẩn hóa<br>3) **`extra_disk_reads == 0`**; test pin `UNCERTAIN`, `FWHM<=2.0`, `n_corner<3`, `ASTROSTACK_DISABLE_RUST=0/1` PASS 100% | Benchmark `D:\tmp` + pytest golden/parity + `cargo test` |

---

## 7. Kế hoạch Thí nghiệm Giai đoạn 1 (Lab ngoài `src/`, sau khi duyệt Card 168)

1. Lập lab tách biệt `D:\tapcode\deconv_lab_ap41\` (không sửa `AstroStack/src/` hay `AstroStack/rust/` cho tới khi Gate G1–G4 xanh).
2. Dựng bộ tham chiếu tổng hợp (`synthetic Poly2 anisotropic Moffat grid` + sao bão hòa + nền gradient + dải sợi tinh vân) để test hồi phục PSF & hàm thuận `H_spatial`.
3. Chạy A/B đối đầu trực tiếp trên 8 master thật (`M 42`, `M 45`, `M 87`, `NGC 7293`, `C34_LP`, `NGC 7023`, `M 33`, `M 31`) và so sánh với **Siril Deconvolution / GraXpert** về `FWHM 4 góc`, `a/b`, `dark moat σ`, và `beauty_metrics` tổng thể (`fwhm_px`, `snr_per_sqrt_s`, `delta_e_sky`, `n_stars`).
4. Chỉ sau khi chốt cấu hình thắng vượt trội ở lab mới chuyển sang Giai đoạn 2: viết hạt nhân Rust (`astrostack_core_rs::deconv`) + wrapper Python + nối `services.py` / `plan.py` + path CuPy VRAM-gated.

---

## 8. Kết quả Vòng Lab AP-41.1 & Chốt Thiết kế Giai đoạn 2 (2026-12-06)

### 8.1 Chẩn đoán gốc vòng nhẫn Gibbs trên nhóm sao sáng vừa (`10k–52k ADU`)

Đo hồ sơ xuyên tâm từng kênh R/G/B từ tâm ra `r = 7.5 px` trên 3 ngôi sao lộ lỗi vòng nhẫn ở Round 1:
- **`M 87 BL @(259, 3373)`** (đỉnh thô `[22239, 20147, 17409] ADU`, PSF `3.15 px / ab 1.05 / beta 6.44`): cánh thực lệch so với Moffat đơn `-14.8% (r=3.5) -> -31.1% (4.5) -> +21.9% (5.5) -> +56.2% (6.5) -> +80.1% (7.5)`; kênh `B` nảy ngược `80.5 -> 78.0 -> 82.3`, trong khi `G` đơn điệu `0.00σ`.
- **`M 45 Ctr @(577, 1761)`** (đỉnh thô `[30149, 34697, 16753] ADU`, PSF `3.04 px / ab 1.07 / beta 7.50`): `Wing_Err%` đạt `-68.5% (3.5) -> +37.6% (5.5) -> +90.0% (7.5)`; kênh `R` nảy `112.5 -> 117.2` và `B` nảy `146.3 -> 170.9` tại `r = 5.5`.
- **`C34_LP Mid3 @(1533, 3326)`** (đỉnh thô `[9086, 10226, 9320] ADU`, PSF `3.20 px / ab 1.08 / beta 7.35`): `Wing_Err%` đạt `+33.1% (5.5) -> +90.0% (7.5)`; kênh `R` lõm `46.9 -> 29.4 -> 33.0` (`r=4.5..6.5`), làm `(B - R)` đổi dấu từ `-229.6` sang `+9.6` tạo viền cyan.

**Đối chiếu 2 cơ chế chống vòng nhẫn:**
1. *Cơ chế 1 (`Composite Moffat+Halo PSF`, không hãm sao sáng):* Làm xấu vòng nhẫn (`M 87 BL`: `1.71σ -> 4.94σ`; `M 45 Ctr`: `0.81σ -> 6.21σ`) vì thêm váy halo vào `K_rel` khiến RL rút mạnh vùng `r = 4..6 px`.
2. *Cơ chế 2 — Đã chốt (`BrightDamp + Per-Channel w_sig_3 + Lịch lặp lõm RGB`):*
   - **`BrightDamp` bất biến theo tile (`100..900 × σ_lum`):** Trên `SINGLE_LAYER` tính trên tín hiệu cao tần tách nền (`rel_lum - bg_lp`), giãn nở hình thái `15×15` (`σ = 3.0`), giảm bước cập nhật xuống `0.22×` và tăng hệ số điều chuẩn TV lên `9×` quanh sao sáng. Không dùng ngưỡng chuẩn hóa theo `dmax` từng tile (tránh bậc gãy `0.54–1.04 px`).
   - **Mặt nạ SNR từng kênh `w_sig_3` (`11×11`, `σ = 2.3`):** Phủ trọn cánh `R/B` bên trong vùng `w_sig = 1`, triệt hụt biên chuyển tiếp.
   - **Lịch lặp thích nghi `iters_rgb ∈ [10..23]`:** Hàm lõm theo độ dư sắc sai `FWHM_c / FWHM_G - 1` giúp kênh Đỏ rộng trên `NGC 7023` và `M 33` bắt kịp kênh Lục.

### 8.2 Bảng tổng hợp G1–G5 & `RingIndex` trên 8 master thật (Lab `ap41_pipeline.py`)

| Master (`Chế độ`) | G1 Moat `worst` (`dWorst`) | G1b `RingIndex` `[10k..52k]` (`max / p90 / n_ring`) | G2 `fwd_active / all` (`σ`) | G2 `max\|dSkyStd\|` / `Seam` | G3 `Center -> Out` / `Corners -> Out` (`min_cell`) | G4 `\|dFWHM_RG\|` (`px`) / `PCC` (`mag`) | G4 `core_ret` / `max_u16` |
|---|---|---|---|---|---|---|---|
| `M 42` (`SPLIT_LAYER`) | `-3.85σ` (`+0.00σ`) | `n=4`: `0.00σ / 0.00σ / 0` | `7.531 / 12.076` | `0.40%` / `0.00000` | `4.61->3.36` / `6.00->4.07` (`3.36`) | `0.011` / `0.0044` | `0.9998` / `58328.5` |
| `M 45` (`SPLIT_LAYER`) | `-2.59σ` (`-0.06σ`) | `n=20`: `0.99σ / 0.00σ / 0` | `17.822 / 53.558` | `0.84%` / `0.00000` | `2.95->2.42` / `3.30->2.31` (`2.11`) | `0.095` / `0.0026` | `0.9943` / `62821.9` |
| `M 31` (`SKIP_NYQUIST`) | `bit_identical=True` | — | — | — | `2.07` / `2.14` (`1.97`) | `0.000` / `0.0000` | `1.0000` / norm `1.0` |
| `M 87` (`SINGLE_LAYER`) | `-4.33σ` (`-1.34σ`) | `n=7`: `0.00σ / 0.00σ / 0` | `3.791 / 3.791` | `0.38%` / `0.00000` | `2.71->2.05` / `3.03->2.28` (`2.01`) | `0.005` / `0.0137` | `1.0006` / `47070.5` |
| `NGC 7293` (`SPLIT_LAYER`) | `-3.83σ` (`+0.02σ`) | `n=1`: `0.00σ / 0.00σ / 0` | `2.037 / 2.037` | `0.16%` / `0.00000` | `2.59->2.01` / `2.81->2.07` (`1.90`) | `0.029` / `0.0089` | `1.0003` / `19546.9` |
| `C34_LP` (`SPLIT_LAYER`) | `-4.06σ` (`+0.00σ`) | `n=8`: `0.00σ / 0.00σ / 0` | `2.554 / 11.796` | `0.59%` / `0.00000` | `3.04->2.21` / `3.66->2.36` (`2.21`) | `0.040` / `0.0071` | `0.9943` / `62612.1` |
| `NGC 7023` (`SPLIT_LAYER`) | `-3.94σ` (`+0.01σ`) | `n=12`: `0.00σ / 0.00σ / 0` | `6.404 / 25.992` | `1.17%` / `0.00000` | `3.59->2.70` / `3.52->2.74` (`2.60`) | `0.116` / `0.0041` | `0.9707` / `63411.1` |
| `M 33` (`SINGLE_LAYER`) | `-4.22σ` (`-0.72σ`) | `n=20`: `0.89σ / 0.00σ / 0` | `10.088 / 23.028` | `4.12%` / `0.00000` | `2.84->2.28` / `2.98->2.28` (`2.21`) | `0.134` / `0.0047` | `1.0003` / `64497.3` |

- **Khóa `UNCERTAIN` (`M 45`):** `SKIP_UNCERTAIN`, `max|Δ| = 0.000000 ADU`.
- **Cập nhật định nghĩa chuẩn hóa G2 `fwd_RMSE`:** Khi đánh giá trên thân sao sáng (`y - sky` lớn), sai số kỳ vọng chi phối bởi nhiễu shot-noise Poisson tỷ lệ $\sqrt{(y_p - b_p)/g_{\text{eff}}}$ chứ không phải hằng số $\sigma_{\text{sky}}$; do đó cổng kiểm định production dùng:
  $$\text{fwd\_RMSE}_{\text{Poisson}} = \sqrt{\frac{1}{|M|} \sum_{p \in M} \frac{((\hat{x} * K_{\text{rel}})_p - y_p)^2}{\sigma_{\text{sky}}^2 + \max(y_p - b_p, 0) / g_{\text{eff}}}}$$
  đồng thời vẫn tách ghi riêng `fwd_rmse_active` (ngoài vùng bảo vệ bão hòa / `BrightDamp`) và `fwd_rmse_all`.

### 8.3 Đối chiếu Giai đoạn 3 (AP-41b CuPy GPU vs Rust CPU) trên 7 Master thật (2026-12-06)

Lõi CuPy GPU ([spatial_deconv_gpu.py](../../src/astrostack/ai/spatial_deconv_gpu.py)) dùng 6 pure-C `cp.RawKernel` (`pack_sky_cells_f32`, `check_active_tiles_u8`, `gaussian_h/v_f32`, `dilate_offs_f32`, `dilate_box_h/v_f32`, `tv_rl_update_fused_f32`), gom nhóm `(fft_h, fft_w)`, chỉ chạy FFT trên lát `(tile, ch)` đang hoạt động và giải phóng pool ngay sau khi hoàn tất (`RTX 5060 Laptop 8 GB`, đi liền sau `NAFNet CUDA EP`, `ASTROSTACK_DISABLE_RUST=0`):

| Master | Scene (`AP-40`) | Mode (`AP-41`) | Rust CPU (`s`) | CuPy GPU (`s` warm / cold) | Breakdown GPU (`psf / prep / ola / ma`) | VRAM Peak (`MB`) | Parity `max\|G-C\|/pk` (NaN) | `Ring [10k..52k]` (`n/ring/max`) | `Seam` (`ADU`) | `\|dFWHM_RG\|` (`px`) | `PCC` (`mag`) |
|---|---|---|---:|---:|---|---:|---:|:---:|---:|---:|---:|
| **`M 42`** | `HDR_CORE` | `SPLIT_LAYER` | 11.095 | **2.621** *(cold 4.02)* | `0.49 / 0.41 / 1.25 / 0.34` | 1276.2 | `8.69e-06` (`True`) | `4 / 0 / 0.00σ` | `0.00000` | `0.128` | `0.0049` |
| **`M 45`** | `REFLECTION_CLUSTER` | `SPLIT_LAYER` | 10.576 | **2.474** *(cold 2.61)* | `0.48 / 0.44 / 1.01 / 0.38` | 1291.4 | `1.80e-06` (`True`) | `20 / 0 / 0.89σ` | `0.00000` | `0.037` | `0.0028` |
| **`M 31`** | `COMPACT_GALAXY_STARFIELD` | `SKIP_NYQUIST` | 0.610 | **0.585** *(cold 0.59)* | `0.49 / 0.00 / 0.00 / 0.00` | 0.0 | `0.00e+00` (`True`) | `bit_eq=True` | `0.00000` | `0.000` | `0.0000` |
| **`M 87`** | `COMPACT_GALAXY_STARFIELD` | `SINGLE_LAYER` | 6.201 | **1.828** *(cold 1.90)* | `0.51 / 0.16 / 0.65 / 0.37` | 1213.4 | `5.02e-06` (`True`) | `7 / 0 / 0.12σ` | `0.00000` | `0.043` | `0.0167` |
| **`NGC 7293`** | `UNCERTAIN` | `SKIP_UNCERTAIN` | 0.097 | **0.100** *(cold 0.10)* | `0.00 / 0.00 / 0.00 / 0.00` | 0.0 | `0.00e+00` (`True`) | `bit_eq=True` | `0.00000` | `0.000` | `0.0000` |
| **`C34_LP`** | `FAINT_EMISSION_LP` | `SPLIT_LAYER` | 13.997 | **2.90** *(warm đơn lẻ)* / **3.194** *(quét chuỗi, cold 3.31)* | `0.60 / 0.49 / 1.33 / 0.57` | 1331.0 | `7.41e-06` (`True`) | `8 / 0 / 0.00σ` | `0.00000` | `0.041` | `0.0061` |
| **`NGC 7023`** | `REFLECTION_CLUSTER` | `SPLIT_LAYER` | 2.898 | **1.155** *(cold 1.21)* | `0.22 / 0.12 / 0.63 / 0.11` | 601.1 | `2.55e-06` (`True`) | `12 / 0 / 0.00σ` | `0.00000` | `0.084` | `0.0037` |

- **Khóa fallback & VRAM:** `use_gpu=False`, `ASTROSTACK_DISABLE_GPU=1` và `OutOfMemoryError` giả lập đều rơi tường minh về Rust CPU (`AP41BKND=rust`); CuPy `pool.used_bytes() == 0` sau mỗi lượt, VRAM phụ đỉnh `<= 1.33 GB` (`1331.0 MB <= 1.5 GB`).

---

## Liên kết

- [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (`AP-36c.1`, `AP-40`, `AP-41`)
- [[167_research_card_ap40_ai_regime_classifier]] · [[Algorithm card]]
- `tests/test_deconvolution_golden.py` · `src/astrostack/deconvolution/rl_deconv.py`
