# R7 — Color calibration PCC/SPCC: research for AstroStack (AI2)

- Date: 2026-11-07
- Author: AI2 (research engineer, READ-ONLY + web)
- Scope: plan v5 §2.8 "Color calibration — giữ v4 (PCC+SPCC)"; source `D:\tapcode\research\astro-stackers\siril\src\algos\photometric_cc.c` (+ `spcc.c`, `colors.c`, catalog io) and current AstroStack code.
- Primary runtime note: analysis only; no code changed.

---

## 0. Tóm tắt trạng thái hiện tại của AstroStack (đọc code, không sửa)

AstroStack đã có 3 lớp color calibration — không phải greenfield:

| File | Chức năng | Ghi chú quan trọng |
|---|---|---|
| `src/astrostack/photometric_calib.py` | SPCC-style fitter | `query_gaia_field()` (TAP Gaia DR3 + cache CSV per-field, chọn field cache dày nhất); `bp_rp_to_temperature()` dùng **Ballesteros 2012**; `temperature_to_rgb()` blackbody Planckian locus → **sRGB D65 matrix đơn giản** (không ICC, không D65→D50); `fit_photometric_model()` đã là **repeated-median** Siril-style, gains `k_r=1/(a+brg*w_rg)`, max-normalize |
| `src/astrostack/celestial/pcc.py` | PCC mirror Siril | plate-solve + match, regression measured vs catalog B−V; fallback `star_white_balance` |
| `src/astrostack/finish_guided.py` (`white_balance_from_catalog`) | Guided finish WB | gains nhân từ median 5×5 patch sao **trắng** BP−RP∈[0.5,0.9], G→1 |

Gaps khoa học chính (sẽ là lộ trình ở §6):

1. **Nhầm dải màu**: Ballesteros 2012 là cho B−V (Siril `colors.c:705`), AstroStack đang áp cho **BP−RP**. Vì BP−RP ≈ 1.1×(B−V) và phi tuyến, error hệ thống este đáng kể (xem §5).
2. Không có instrument response: chưa convolution sensor QE × filter transmission (đó là điểm phân biệt SPCC vs PCC).
3. Không có extinction/airmass model; không có white-reference spectrum (neutral implicit).
4. Không có ngưỡng cảnh báo (/20 sao, deviation >0.1) và chưa có gate ΔE2000.

---

## 1. PCC Siril — trả lời câu hỏi 1

**Nguồn**: `src/algos/photometric_cc.c` (2026, v1.6-dev).

### 1.1 Màu sao lấy từ đâu (catalog hay đo?)
- **Đo từ ảnh**: aperture/PSF photometry trên cả 3 kênh (`psf_get_minimisation`, flux = `10^(-0.4*mag)`); per-star `data[chan] = (1/flux[chan]) * expected_rgb[chan]` (`photometric_cc.c:798-800`).
- **Kỳ vọng từ catalog** (`stars[i]`):
  - Gaia DR3 (online `CAT_GAIADR3` / local `CAT_LOCAL_GAIA_ASTRO`): dùng trực tiếp trường **`teff`** (Gaia) nếu có — chính xác hơn (`photometric_cc.c:789-793`).
  - APASS, NOMAD (không có Teff): dùng **B−V Johnson** → nhiệt độ: `BV_to_T()` = công thức Ballesteros 2012: `T = 4600·(1/(0.92·BV+1.7) + 1/(0.92·BV+0.62))` (`colors.c:705-719`, ref `arXiv:1201.1809`).
- `cat_item` struct giữ cả `teff`, `BV`, `xp_sampled`, `gaiasourceid` (`src/io/siril_catalogues.h:158-183`).

### 1.2 Transform matrix tính thế nào?
- Mỗi sao: `T → xyY (Planckian locus) → XYZ → RGB` qua **lcms2 transform** với ICC profile của working colorspace (`INTENT_RELATIVE_COLORIMETRIC`, có D65→D50 adaptation) (`photometric_cc.c:127-146, 713-742`). Nhiệt độ→xy dùng Kim et al. cubic spline (1667–25000 K) + bảng Mitchell Charity (<1650 K).
- Kết quả **không phải ma trận 3×3**: là **3 hệ số gain K_R,K_G,K_B** = robust mean của per-star data, chuẩn hóa max=1 (`photometric_cc.c:845-858`). Áp dụng `buf*K_c + offset_c` với `offset_c = -bg_c*K_c + mean_bg` (background neutralization, `photometric_cc.c:908-947`).
- **Có cần WCS/plate-solve?** **CÓ, bắt buộc**: `photometric_cc_image_hook` fail nếu không có WCS (`photometric_cc.c:1025-1044`); cone search quanh center từ resolution, mag limit tự động từ FOV (`BRIGHTEST_STARS*2`), clamp theo catalog (Gaia 18, APASS 17, NOMAD 18).

### 1.3 Ngưỡng/chất lượng
- `ngood < 5` → error cứng; `<20` → warning; `deviation > 0.1` → warning gradient/filter (`photometric_cc.c:675-681`). Docs Siril khuyến nghị "hundreds of stars", ví dụ output 433 phân tích / 363 dùng (xem §8 URL).

---

## 2. SPCC — Siril và PixInsight (câu hỏi 2)

### 2.1 Siril SPCC (`photometric_cc.c:372-684`, `spcc.c`)
- **Khác PCC**: không dùng blackbody/teff thuần; dùng **spectrum Gaia DR3 xp_sampled** (product datalink) cho từng sao (`photometric_cc.c:458-471`), flux chuyển về relative photon count chuẩn hóa @550 nm (`spcc.c:88-96`).
- **Expected flux per channel**: `∫ S(λ)·InstrumentResponse_chan(λ) dλ`, với InstrumentResponse = **sensor QE × filter transmission × (DSLR LPF) × (atmos model nếu bật)** (`spcc.c:250-299`). Response lấy từ database JSON `~/.local/share/siril-spcc-database` (`siril_app_dirs.c:160-161`), community đóng góp (dữ liệu 300–1100 nm, quality 1–5).
- **Fit**: image R/G, B/G vs catalog R/G, B/G → **repeated-median robust linear fit** (`repeated_median_fit`, `photometric_cc.c:556,567`); white reference spectrum (mặc định **"Average Spiral Galaxy"** SWIRE; có tùy chọn **Star G2V**) → `wrg,wbg` (`photometric_cc.c:504-515`); `kr=1/(arg+brg*wrg)` (`photometric_cc.c:581-587`).
- **Atmosphere**: Rayleigh-only (`tau_R` theo p/H, transmittance `exp(-τX)`), airmass **Young 1994**, pressure at height; aerosol bỏ qua (cố ý) (`spcc.c:101-184`).
- **WCS**: bắt buộc như PCC.
- **Catalog**: online Gaia DR3 (TAP) hoặc local catalog bản SPCC: mirror **Zenodo 10.5281/zenodo.17988559** — **20.8 GB**, 48 file `.dat` HEALpix level-1, mỗi level-8 healpixel lấy 127 sao sáng nhất, đọc random-access qua HTTP RANGE (`photometric_cc.c:1126-1139`).

### 2.2 PixInsight SPCC
- Cùng ý tưởng spectrophotometric: so measured flux từng kênh với flux kỳ vọng từ **stellar spectra library** (Pickles, STELIB, Gunn & Stryker) + photometry catalog (Gaia EDR3/DR2 trong các bản gần đây), theo sensor và filter curves đã chọn; white reference mặc định **G2V** (tùy chọn khác: Vega, galaxy templates); image phải **plate-solved (WCS)** để match sao; output là hệ số gain tuyến tính per channel (mô hình 3 tham số) chứ không phải ma trận 3×3 tổng quát; có tùy chọn hiệu chỉnh atmospheric extinction.
- Lưu ý năng lực: trang doc chính thức `pixinsight.com/doc/tools/SpectrophotometricColorCalibration/...` hiện **404 cả trực tiếp lẫn Wayback CDX**; mô tả trên tổng hợp từ manual trong-app + nguồn thứ cấp, không có URL công khai để dẫn. Siril docs là nguồn công khai tốt nhất mô tả phương pháp SPCC (mục 2.1) và tuyên bố "SPCC renders PCC obsolete".

---

## 3. Gaia BP−RP làm màu chuẩn (câu hỏi 3)

### 3.1 Chuyển B−V ↔ BP−RP
- **Không nên dùng công thức đơn lẻ**: B−V và BP−RP là hai hệ đo khác nhau. Đường đi đúng về mặt khoa học: sinh **synthetic photometry từ cùng một SED grid** (MARCS/BaSTI) — Casagrande & VandenBerg 2014/2018 (`arXiv:1407.6095`, `arXiv:1801.05508`).
- Chuẩn Gaia: Jordi et al. 2010 (`arXiv:1008.0815`) cung cấp polynomial `T_eff ↔ G_BP−G_RP` (T>4500 K), transformation Gaia↔Johnson-Cousins, và `A_G/A_V`, `E(G_BP−G_RP)`.
- Thực tế survey 2023–2026: **bỏ chuyển đổi**, dùng trực tiếp **Gaia XP spectra** để tính synthetic photometry cho đúng passband (XPSP method — xem §4).
- Với AstroStack: nếu giữ blackbody path, nên dùng `teff_gspphot` (Gaia) hoặc B−V thật; nếu chỉ có BP−RP thì fit cục bộ `BP−RP → B−V` (linear, scatter ±0.05–0.1 mag) chứ không áp nguyên Ballesteros.

### 3.2 Pipeline chuẩn (catalog → expected → đo → giải)
1. **Catalog**: Gaia DR3 cone search (G<16–18), lọc chính, tránh sao đôi/biến quang (parallax/ruwe là tùy chọn).
2. **Expected color**: per star SED (XP sampled spectrum, hoặc blackbody/atmosphere model theo Teff) → convolution với response kênh → expected R/G, B/G.
3. **Đo**: aperture/PSF photometry flux 3 kênh trên ảnh linear → image R/G, B/G (nhớ background neutralization trước).
4. **Giải**: robust fit (repeated median) `image = a + b·catalog` từng cặp tỷ lệ; gains tại white reference; áp nhân theo kênh + offset nền.
5. Kết quả dạng **3 gain (diagonal) + offset**, không phải ma trận 3×3 đầy đủ (đủ cho cast tuyến tính).

### 3.3 Extinction (A_V), airmass
- Siril chỉ mô hình **Rayleigh scattering**: `transmittance = exp(-τ_R·X)`, airmass Young 1994, pressure at height (`spcc.c:101-184`). Aerosol và absorption bands bỏ qua (đúng đắn cho visible, FOV hẹp).
- Luật đầy đủ khi cần: Cardelli, Clayton & Mathis 1989 (`Rv=3.1`, `ApJ 345, 245`).
- Differential extinction nhỏ nếu FOV hẹp (<2°) và target altitude cao; với wide-field cần cảnh báo (Siril warning "imprecise solution... image gradient" `photometric_cc.c:680-681`).

### 3.4 Chọn sao nào
- **White reference G2V** (solar analog; BP−RP≈0.7±0.15) — Siril: "Average Spiral Galaxy" default, "Star type G2(V)" tùy chọn; PI SPCC default G2V.
- Dùng main-sequence sáng, trải rộng B−V (blue→red) để fit ổn định; tránh sao đỏ/già quá (filter divergence) và vùng nebula (màu không phải sao).

---

## 4. Xu hướng ngành 2024–2026 (câu hỏi 4)

- **Survey pipelines chuẩn hóa theo Gaia XP synthetic photometry** (đây là "chuẩn vàng" hiện tại):
  - J-PLUS DR3: calibration 12 passband bằng BP/RP low-res spectra (`arXiv:2301.12395`).
  - DESI Legacy Surveys vs Gaia synthetic photometry — đo systematics (`arXiv:2305.16630`).
  - LAST (Large Array Survey Telescope): **fit system transmission** để calibration chính xác (`arXiv:2412.13257`, 2024).
  - Mini-SiTian (CMOS): XPSP method đạt **few-millimagnitude** (`arXiv:2503.12449`, 2025).
  - Kiểm tra không gian của Gaia DR3 photometry/BP-RP (`arXiv:2408.09779`, 2024); KMTNet KS4 pipeline (`arXiv:2603.17442`, 2026); PhoPS automated pipeline (`arXiv:2607.27414`, 2026).
- **Công cụ thiên văn nghiệp dư dùng Gaia**: Siril 1.4+ SPCC (Gaia DR3 xp_sampled + Zenodo mirror 21 GB), PixInsight SPCC (Gaia EDR3/DR2 + stellar spectra libraries), Astro Pixel Processor (Star Color Calibration catalog-based). ASTAP/DSS chưa có color calibration dựa catalog. GraXpert/StarNet chỉ xử lý background/star — không phải color cal.
- **AI/ML**: chưa có ứng dụng chính thống nào cho color calibration (2024–2026). ML đang được dùng ở các bước lân cận: star detection/PSF (StarNet, các mô hình CNN), background extraction (GraXpert), denoising (AstroStack đã dùng Noise2Void ONNX). Lý do hợp lý: bài toán color cal được physics + catalog giải tường minh; NN thêm rủi ro generalization mà không thêm độ chính xác đo được.

---

## 5. Rủi ro (câu hỏi 5)

| Rủi ro | Chi tiết | Mitigation |
|---|---|---|
| **Transform sai → cast** | Sensor/filter curve sai → gain lệch hệ thống; blackbody thay thế spectrum thật (giả định Planck) sai nhiều ở sao nóng/nguội | Dùng spectrum thật (XP) khi có; dùng robust fit + R² + dev; kiểm tra bằng plot R/G, B/G |
| **Nhầm B−V vs BP−RP** | Ballesteros cho B−V; áp cho BP−RP (hiện trạng AstroStack) gây T sai vài trăm K → cast đáng kể | Dùng `teff_gspphot`; fallback B−V thật; hoặc fit chuyển đổi cục bộ |
| **Sai số photometry catalog vs sensor** | Gaia G/BP/RP ~0.01 mag (sáng), APASS ~0.02–0.05; ratio noise 1–3% | Trung bình nhiều sao (σ ∝ 1/√N); chặn SNR, chọn sao sáng |
| **Quá ít sao** | Siril: <5 fail cứng, <20 warning; docs: "hundreds"; Example 433→363 | Cần ≥20–50 sao inlier cho ổn định ±1–2%; dưới 20 → warning, dưới 5 → abort |
| **WCS/plate-solve sai** | Cả PCC và SPCC đều cần WCS; WCS sai → match sai (Siril docs cảnh báo "some software adds inaccurate WCS") | Kiểm tra RMS sau plate solve; re-solve nếu cần |
| **Ảnh không linear / đã stretch** | Photometry sai hoàn toàn | Gate: bắt buộc ảnh linear (Siril warning khi ICC nonlinear `photometric_cc.c:723-726`) |
| **Cache offline Gaia** | Full-sky XP sampled = **20.8 GB** (Zenodo mirror), 48 file HEALpix level-1, mỗi file ~430 MB; local astro-catalog nhỏ hơn đáng kể | AstroStack đã có cache CSV per-field (KB–MB) — đủ cho PCC; chỉ cần 21 GB nếu muốn SPCC full-sky offline; hoặc tải trước vùng trời hay chụp |
| **Extinction/gradient** | FOV rộng, altitude thấp → differential extinction gây gradient màu | Rayleigh model (Siril) + cảnh báo deviation |0.1 |

---

## 6. Lộ trình khuyến nghị cho AstroStack (câu hỏi 6)

MVP nhỏ nhất khả thi, giữ thiết kế hiện có (repeated-median fitter đã đúng Siril-style; Gaia cache đã có):

**Phase 0 — Fix sai số khoa học (bắt buộc trước khi thêm tính năng)**
- `photometric_calib.py:bp_rp_to_temperature`: chuyển sang ưu tiên `teff_gspphot` (thêm cột vào query/cache); nếu không có, fallback B−V (cần thêm cột hoặc chuyển đổi có fit). Giữ blackbody làm fallback, có comment nguồn.
- Thêm chuẩn hóa white reference thật (G2V spectrum) thay vì neutral implicit (sửa `fit_photometric_model` default `white_reference` và `finish_guided.py`).

**Phase 1 — PCC "khoa học" (đủ dùng, offline)**
- Thêm ngưỡng cảnh báo Siril: `<5` abort, `<20` warning, `dev>0.1` warning gradient (ghi vào result metadata).
- Thêm background neutralization offset khi áp gains (`offset_c = -bg_c·K_c + mean_bg`).
- Golden test: synthetic ảnh (stars với SED đã biết, nền đã biết) → assert gains ±1e-3; parity nếu có GPU.
- Gate đo được: **ΔE2000 trung bình giữa ảnh calibrated và "truth" trên 20 sao solar-analog (BP−RP∈[0.5,0.9])** — mục tiêu: giảm từ ΔE≈8–15 (AWB gray-world hiện tại) xuống ≤3, và không hồi quy (ảnh vốn trắng → gains≈(1,1,1)).

**Phase 2 — SPCC đầy đủ (optional, online-first)**
- Instrument response: tích hợp `QE_sensor(λ)·F_filter(λ)` (bắt đầu bộ response đơn giản do user khai báo theo kiểu Siril JSON; sau đó mới bundle database).
- Expected flux = `∫ S_xp(λ)·response(λ)dλ` từ Gaia `xp_sampled` (chỉ cho sao sáng, G<13–14 để giới hạn payload; hoặc dùng teff→model SED cho sao mờ).
- Atmosphere: optional Rayleigh model (Young 1994, pressure at height) — giống Siril.
- Parity gate: so gain với Siril chạy trên cùng 5 frame test (`D:\Users\LENOVO\Downloads\M 45_sub...` hoặc synthetic) — sai khác ≤1e-2 (do khác biệt photometry/thư viện response), nhỏ hơn threshold sai số photometry.

**Phase 3 — Tích hợp pipeline**
- Cắm vào `integration/pipeline.py` guided finish (đã có `white_balance_from_catalog` → thay thế bằng SPCC khi đủ sao, giữ fallback).
- CLI: `astrostack stack --color-cal pcc|spcc` + report gains/ΔE/n_outliers (tuân thủ doctrine: research card trước khi code, golden/parity tests).

**Định nghĩa "done" cho R7**: Phase 0 + Phase 1 ships với golden tests và gate ΔE2000; Phase 2 SPCC như tính năng optional có gate parity với Siril.

---

## 7. Tham khảo (URL)

- Siril docs PCC: https://siril.readthedocs.io/en/stable/processing/color-calibration/pcc.html
- Siril docs SPCC: https://siril.readthedocs.io/en/stable/processing/color-calibration/spcc.html
- Siril source (local): `D:\tapcode\research\astro-stackers\siril\src\algos\photometric_cc.c`, `spcc.c`, `colors.c`, `src/io/siril_catalogues.h`, `src/io/spcc_json.c`, `src/core/siril_app_dirs.c`
- Zenodo Siril SPCC Gaia XP mirror (20.8 GB, 48 files): https://zenodo.org/records/17988559
- Gaia DR3 XP spectra (tài liệu DPAC): https://www.cosmos.esa.int/web/gaia/dr3-xp-spectra (trang hiện 404 khi fetch; dùng bài survey ở dưới làm nguồn chính)
- Ballesteros 2012 (B−V→T): https://arxiv.org/abs/1201.1809
- Jordi et al. 2010 (Gaia passbands, T_eff↔G_BP−G_RP): https://arxiv.org/abs/1008.0815
- Casagrande & VandenBerg 2014/2018 (synthetic photometry transformations): https://arxiv.org/abs/1407.6095 , https://arxiv.org/abs/1801.05508
- Cardelli, Clayton & Mathis 1989 (extinction Rv=3.1): https://ui.adsabs.harvard.edu/abs/1989ApJ...345..245C
- Young 1994 (airmass, dùng trong Siril spcc.c)
- Xu hướng survey: J-PLUS https://arxiv.org/abs/2301.12395 ; DESI LS https://arxiv.org/abs/2305.16630 ; LAST https://arxiv.org/abs/2412.13257 ; Mini-SiTian XPSP https://arxiv.org/abs/2503.12449 ; Gaia DR3 spatial uniformity https://arxiv.org/abs/2408.09779 ; KMTNet KS4 https://arxiv.org/abs/2603.17442 ; PhoPS https://arxiv.org/abs/2607.27414
- Planckian locus (Kim et al., Mitchell Charity — như chú thích Siril): https://en.wikipedia.org/wiki/Planckian_locus
- PixInsight SPCC: trang doc công khai không còn truy cập được (404 trực tiếp + Wayback); chi tiết trong §2.2 từ manual trong-app và nguồn thứ cấp.
