---
tags: [nghien-cuu, ke-hoach]
aliases: [Kiểm kê thuật toán, Algorithm inventory, Kế hoạch vượt Siril]
cap-nhat: 2026-11-12
nguon: [reports/audit_20261112/01_stacking_audit.md, reports/audit_20261112/02_postprocess_audit.md, docs/03_PARITY/SIRIL_PARITY.md, reports/beauty_20261111/02_drizzle_v2.md, src/astrostack/fits_stack.py, src/astrostack/cli.py]
---

# Đã đủ thuật toán cao cấp nhất chưa — và còn thiếu gì để vượt Siril?

> [!summary] Một câu để nhớ
> **Chưa đủ.** Combine/rejection đã dày (15 method, 4 method Siril-exact), nhưng còn **6 nhóm SOTA** thiếu hoặc chưa nối. Drizzle v2 mới thắng **cấu trúc**, chưa có benchmark cùng máy nên **chưa được nói "vượt Siril"**. Double-warp ở `--drizzle + similarity` đã sửa (P0.0/0.0b); out-of-core đã nhận **3-layer RGB** + **RGB registration** + **RGB normalize** + **RGB drizzle** + **quality/filter** (P0.1/P0.2a/P0.3a/P0.3b); fused có **auto ECC + affine cache** (P0.2b); legacy có **6 drizzle kernel** (P0.3c).

> [!important] Note này giữ **trạng thái + kế hoạch**, không giữ số đo
> Số đo chính thức sống ở [[Canon — Đã chốt]] (F-id) và card/report. Note này chỉ chốt "có/thiếu" và gate. Hai audit nguồn: [01_stacking_audit.md](<../../../reports/audit_20261112/01_stacking_audit.md>), [02_postprocess_audit.md](<../../../reports/audit_20261112/02_postprocess_audit.md>).

> [!warning] Doc cũ không còn đúng
> `docs/03_PARITY/SIRIL_PARITY.md` (2026-11-04) đã lệch code ở drizzle kernel, deconvolution, star removal và background. Khi mâu thuẫn, **audit 2026-11-12 + code thắng**; đừng trích parity doc như trạng thái hiện tại.

## 0. Trả lời thẳng

1. **Có gì:** 15 combine method (mean/median/sigma/winsorized/linear-fit/MAD/median-sigma/percentile/GESD/weighted/weighted_sigma_clip/opt_wmean/min/max/sum); registration phase + ECC similarity + WCS seed; drizzle v1/v2; background poly/RBF; stretch MTF/asinh/GHS Payne; color PCC Gaia; deconv RL+TV/Wiener; denoise NLM/EPF/wavelet/N2V; star removal classical; star recovery/sentinel; PAIS deblend (placeholder).
2. **Thiếu gì:** proper coadd (Zackay–Ofek), PSF-matched coadd, distortion-aware stack/drizzle, X-Trans, IBP/super-resolution, variance map; workflow mosaic/comet/planetary; NN star removal, DeepCR, spatially-varying PSF deconv; BM3D chưa nối; PAIS chưa thật.
3. **Drizzle vs Siril:** **chưa vượt**. Thắng cấu trúc (1 master thay vì materialize N frame; weight f64; NaN semantics; determinism), hoà chất lượng ở same-grid (F13/F14), không sửa PSF (F9), thiếu kernel family/distortion/X-Trans, và throughput chưa có A/B cùng máy. Chỉ được trích "thắng ở 3 bất biến cấu trúc", không được trích "drizzle v2 thắng Siril".

## 1. Bản đồ hiện có

### 1.1 Stacking / registration

| Tầng | Có gì (đã nối) | File | Thiếu / chưa nối |
|---|---|---|---|
| Calibration + cosmetic | bias/dark/flat, dark-optim, cosmetic CFA-aware | `calibration.py`, `cosmetic.py` | dark scaling theo EXPTIME (kiểm lại) |
| CFA / debayer | 4 pattern Bayer, bilinear/RCD/VNG, CFA split | `cfa.py`, `rcd.py` | **X-Trans**; không có Malvar đầy đủ |
| Registration | phase translation, ECC similarity, WCS seed | `registration/phase.py`, `cfa.py`, `wcs_bootstrap.py` | star-triangle affine **không** vào out-of-core; distortion **không** nối; homography chỉ v2 |
| Rejection / combine | 15 method, 4 method Siril-exact (MAD/median-sigma/percentile/GESD) | `fits_stack.py`, `stacking/*` | **proper coadd**, PSF-matched, variance map; GESD chạy Python/pixel |
| Normalize / weight | IKSS 4 mode, auto weights, filters | `fits_stack.py` (F40) | weight theo PSF (thuộc proper coadd) |
| Drizzle | legacy 6 kernel (không expose), v2 square/CFA/GPU/band/homography | `stacking/drizzle*.py`, `drizzle_io.py` | `--drizzle-kernel`; v2 non-square; distortion; IBP; legacy CFA routing; **double-warp similarity** |
| Output phụ | rejection-map, WCS, history | `fits_stack.py` | **variance/uncertainty map** |

### 1.2 Editing / post-processing

| Tầng | Có gì (đã nối) | File | Thiếu / chưa nối |
|---|---|---|---|
| Background | tiled, poly 1–4, RBF, random/grad sampling | `background.py`, `postprocess.py` | manual sample/mask; DIVIDE; banding; 6 nhánh unreachable |
| Stretch | MTF, asinh, GHS Payne B/LP/HP, RGBBLEND, linked luminance | `stretch.py` | MTF không có trên `preview` CLI (library-only); ICC/curves |
| Color | neutralization, star WB, PCC Gaia BP-RP | `color_calib.py`, `photometric_calib.py` | full SPCC (filter/atmosphere/narrowband); local PCC unwired; silent fallback |
| Deconvolution | RL+TV, Wiener, measured Moffat PSF, edgetaper, saturation mask | `deconvolution/*` | **spatially-varying/blind PSF**; GPU; split-Bregman |
| Denoise | NLM, EPF, wavelet, star mask, N2V ONNX | `postprocess.py`, `denoise/*`, `ai/onnx_denoise.py` | **BM3D unwired**; VST/NL-Bayes; Alcyone không có inference |
| Star removal | classical Moffat, CLI; recovery; sentinel | `star_removal.py`, `star_recovery.py`, `sentinel.py` | **StarNet-class NN**; starless+starmap workflow; halo/overlap |
| Deblend / detection | watershed, PAIS placeholder, SExtractor-style FDR | `deblending/pais.py`, `faint_detection.py` | partial attribution thật; PSF photometry deblend |
| Workflow | narrowband palettes, annotation GUI, lucky in-memory | `narrowband.py`, `annotation.py`, `pipeline.py` | **mosaic**, **comet/asteroid**, planetary/SER, overlap normalization |

## 2. Sáu nhóm SOTA còn thiếu

| # | Nhóm | Vì sao quan trọng | Trạng thái | Gate để đóng |
|---|---|---|---|---|
| 1 | **Proper coadd (Zackay–Ofek)** + PSF-matched coadd | SNR sao mờ khi seeing thay đổi; `opt_wmean` chỉ là inverse-variance, không có PSF/FFT | card 39, **0 code**; docstring `opt_wmean` gọi nhầm là Z&O | injection-recovery +5–25% SNR ở CV>10%; không regression `opt_wmean`; wall ≤3× |
| 2 | **Distortion-aware stack/drizzle** | góc field rộng bị lệch; Siril có distortion map | Brown–Conrady có (`registration/distortion.py`) nhưng **không** vào stack; SIP chỉ ở plate solver | synthetic barrel: residual <0,1 px; flux ±2% |
| 3 | **NN star removal + DeepCR** | halo/overlap của Moffat; CR vs transient | classical Moffat; DeepCR **không** có | starless residual <1%; CR F1>0,9 trên injection |
| 4 | **Drizzle kernel family + IBP** | PSF/aliasing/super-resolution thật | v2 **square-only**; legacy 6 kernel nhưng không có flag; **không IBP** | mỗi kernel flux ±2%; IBP synthetic sub-pixel recovery |
| 5 | **Mosaic + overlap normalization** | multi-panel, multi-night | **không có** | 2-panel synthetic: seam step <0,5% |
| 6 | **Variance/uncertainty propagation** | weighting, denoise, coadd cần σ theo pixel | **không có** | σ map lệch <10% so injection |

**Hàng thứ hai** (quan trọng nhưng không chặn "vượt Siril"): X-Trans; SPCC đầy đủ (filter/atmosphere/narrowband); spatially-varying PSF deconv; BM3D+VST; PAIS thật; background manual mask/divide; comet/planetary/SER; RAW/SER import; photometry/AAVSO; pixel math/curves/ICC; starless+starmap recombination.

## 3. Drizzle vs Siril — verdict

- **Thắng cấu trúc (thật, đã đo):** một master thay vì materialize N frame — F15/F4; weight per-channel f64 thay vì u8; `NaN` = không có dữ liệu, `0.0` = dữ liệu hợp lệ; `gpu-det`/`cpu` bit-identical.
- **Hoà chất lượng:** F13 (same-grid TIE: flux 1,032; peak 1,025; FWHM 3,193 vs 3,010) và F14 (RGB16 TIE). Drizzle v2 **không sửa PSF** — F9: raw 4,304 vs warp 4,372 input px; PSF 1,53× vẫn do registration/seeing.
- **Thiếu:** v2 chỉ `square`; không distortion; không X-Trans; không IBP; legacy 6 kernel không có `--drizzle-kernel`; legacy **debayer trước rồi mới drizzle** (không CFA routing); default engine vẫn là **legacy**, không phải v2.
- **Chưa chứng minh:** throughput. Chưa có A/B cùng máy, cùng input, cùng tham số theo protocol P1–P5 của [02_drizzle_v2.md](<../../../reports/beauty_20261111/02_drizzle_v2.md>). Vì vậy **không được nói "nhanh hơn Siril"**.
- **Kết luận:** drizzle v2 là **thắng kiến trúc**, chưa phải **thắng chất lượng**. Muốn vượt Siril bằng drizzle phải đóng 0.3 + 1.2 + 1.3, và chạy 0.5 trên cùng dataset.

> [!danger] Double-warp — đã xác nhận và sửa cả hai (2026-11-12)
> Test synthetic 3°: một frame xoay qua `_drizzle_tile` cho góc **-3,023°** và lệch translation **~4,8 px**. Root cause: tile được prepare từ **source bbox**, trong khi `_prepare_aligned_tile` cần **output region**; scatter lại áp affine lần nữa. Đã sửa: truyền output region (source bbox do hàm tự suy từ affine) + scatter identity. Regression `tests/test_drizzle_similarity_geometry.py` — angle <0,6°, position <0,75 px; **246 test liên quan pass**.

## 4. Kế hoạch

### P0 — correctness + mở đường benchmark 1113 frame (ước lượng 1–2 tuần)

| # | Việc | Vì sao | Gate | Effort |
|---|---|---|---|---|
| 0.0 | ✅ **Đã làm (2026-11-12):** xác nhận double-warp (-3,023°, ~4,8 px), sửa root cause (output region + scatter identity), regression `tests/test_drizzle_similarity_geometry.py` | nghi vấn double-warp ở §3 | angle <0,6°; position <0,75 px; 246 test liên quan pass | S/M |
| 0.0b | ✅ **Đã làm (2026-11-12):** tile-origin translation — `_prepare_aligned_tile` nhận output region, source bbox tự suy từ affine | 0.0 ban đầu chỉ sửa linear, chưa sửa gốc tile | output star position <0,75 px; full-frame vs tiled parity | M |
| 0.1 | ✅ **Đã làm (2026-11-12):** auto-detect 3-layer RGB; `inspect_inputs` allow_rgb; calibration per channel; output `(3,H,W)`; cờ chưa hỗ trợ raise loud | Siril `r_*` là 3-layer; `inspect_inputs` từng từ chối | 20 frame RGB end-to-end; 14 test `test_rgb_input_stack.py`; 184 test liên quan pass | M |
| 0.2 | 🟡 **RGB registration (tiled) đã làm (2026-11-12):** green full-res phase/ECC, source bbox theo affine, warp 3 channel; **fused affine cache ở 0.2b** | RGB trước đó identity; fused chỉ translation | RGB 2 frame shift (3,2;2,4) px: estimate lệch <0,5 px; warp centroid <0,75 px; similarity 3° <0,75°; 14 test RGB; 184 test liên quan pass | L |
| 0.2b | ✅ **Đã làm (2026-11-12):** auto ECC pre-pass trong fused (CLI tự tính similarity maps khi không có cache) + `--fused-affine-cache`; warp dùng `source_map` trực tiếp; checkpoint `affine_digest` | trước đó fused chỉ translation | 50 frame 3° fused vs tiled: median **<0,5 ADU**, p99 **<5 ADU** trên central crop (edge ring excluded); resume với maps **bit-exact**; 5 fused-affine + 8 resume + 79 test liên quan pass | L |
| 0.2c | ✅ **Đã sửa + đo đủ vòng (2026-11-13, F41+F42):** sign contract (matrix mov→ref, source_map = inverse) + **guard hai chìa khóa** (agree-phase ≤5 px HOẶC star support ≥6 pairs + ≥25%) vì phase degenerate trên frame AI-denoised (681/780 frame trả (0,0)). **825 frame: max G 1.469→15.703 (~10,7×), FWHM 3,334→2,955 px (−11,4%)**; F50: FWHM −6,2%, peak +5,4%. Còn mở: fused header `REGMETH` chưa phản ánh per-frame STAR; 99/824 frame star-detect-fail thật. | FWHM + peak cải thiện đo được ở cả 50 và 825 frame; 6 test ghim | P0.5 benchmark trên corpus 3 field | L |
| 0.3a | ✅ **RGB normalize đã làm (2026-11-12):** IKSS 1/4-downsample đọc 3D, `(N,C)` coefficients; `_apply_frame_normalization` đã hỗ trợ channels-last | validation cũ chặn `--normalize` cho RGB | offset per channel ±100–150 ADU align về frame 0; 14 test RGB pass | S |
| 0.3b | ✅ **RGB drizzle legacy + quality/filter đã làm (2026-11-12):** `_drizzle_tile` nhận `rgb_input`; auto weights đọc green; `analyze_fits_quality` đã hỗ trợ 3D; weighted/weighted_sigma_clip cho RGB | trước đó `--drizzle`/weights/filters chặn RGB | RGB drizzle smoke `(3,2H,2W)`; auto-weight + quality JSON + filter smoke; 17 test RGB pass | L |
| 0.3c | 🟡 **Auto route + 6 kernel đã làm (2026-11-12):** `--drizzle-engine auto` → v2 cho CFA đủ điều kiện, legacy cho RGB/không đủ; v2 band tự động >100 frame/2.5 GB; legacy **không** mở CFA routing (v2 sở hữu). Default vẫn legacy (bảo thủ). | trước đó v2 chỉ opt-in, legacy hardcode square | auto CFA→v2 (DRZUNIT=counts), auto RGB→legacy `(3,2H,2W)`; 2 auto test + 6 kernel; 49 test key | L |
| 0.4 | ✅ **Đã đo (2026-11-13):** tiled winsorized vs fused kappa trên 200 frame NGC7293 (cùng registration/normalize): \|Δ\| median **0,673 ADU** (0,06% nền), p99 **2,961** (khớp F32 2,95), per-star peak kappa/winsorized **0,9686** (kappa −3% vì loại thay vì kẹp biên) + F35 verdict-neutral → khác biệt estimator đã đo/đã hiểu. **Quyết định còn mở cho user:** ADR amendment chấp nhận kappa làm default auto-eligible (đóng item này) hay giữ winsorized tiled golden + viết card band/segmented. | lệch flux/PSF <1% hoặc ghi rõ khác biệt + lý do — ĐÃ GHI RÕ | — | M |
| 0.5 | 🟡 User path = **NGC 7293, 825 frame**. Fused translation sigma 4K **123,3 s**, `NSTACK=825`, max **1469**; 50-frame mean: translation max **12.628**, star max **12.546**, ECC fail **0,0445**. Blocker: robust rotation cho star-poor alt-az. | 10m50s của Siril là stack trên 113 GB intermediate, không phải end-to-end | 1113/825 frame `comparable=True`; scoreboard JSON+MD; ≥3/5 mới được nói "vượt" | M |
| 0.6 | 🟡 **Full suite:** 1470 passed / 2 failed / 23 skipped (667 s). 2 fail do monkeypatch `_compute_auto_weights` thiếu `rgb_input`; đã sửa call (chỉ thêm keyword khi RGB), 19 test pass lại. **Full rerun 0-fail chưa chạy.** | ... | full suite 0 failed | S |

> [!tip] Cách test 0.0
> 2 frame CFA tổng hợp, xoay 3°; stack `--register-grbg --registration-model similarity --drizzle --drizzle-scale 1`; so centroid sao sáng nhất với cùng stack **không** `--drizzle` (hoặc với `--drizzle-engine v2`). Kỳ vọng lệch <1 px. Nếu lệch ~3° → double-warp đúng.

### P1 — nâng trần chất lượng (ước lượng 4–6 tuần)

| # | Việc | Gate | Effort |
|---|---|---|---|
| 1.1 | Proper coadd + PSF-matched weights (card 39) | injection +5–25% SNR ở CV>10%; không regression `opt_wmean`; wall ≤3× | L |
| 1.2 | Distortion-aware registration + drizzle (Brown–Conrady/SIP) | synthetic barrel residual <0,1 px; flux ±2% | L |
| 1.3 | Kernel family: `gaussian`, `lanczos2/3`, `turbo` (legacy flag + v2 contract) | mỗi kernel flux ±2%; PSF budget; không alias | M |
| 1.4 | X-Trans detection/debayer/drizzle | synthetic X-Trans: channel means balanced; không nhận nhầm Bayer | M |
| 1.5 | Variance/uncertainty map từ stack | σ lệch <10% injection; header `UNCMAP` | M |
| 1.6 | IBP/super-resolution (opt-in) | synthetic sub-pixel recovery; không ringing; wall ≤5× drizzle | L |

### P2 — mở lớp bài toán (sau P1)

| # | Việc | Gate | Effort |
|---|---|---|---|
| 2.1 | Mosaic + overlap normalization (card 32) | 2-panel seam <0,5%; WCS grid | L |
| 2.2 | Comet/asteroid dual-shift | synthetic comet + stars cùng nét; trail rejection | M |
| 2.3 | Planetary/lucky ra CLI (wire `lucky_stack`, derotation) | 100 frame synthetic: FWHM giảm; CLI có flag | M |
| 2.4 | Background manual sample/mask + DIVIDE + banding | mask input; divide; không silent fallback | M |

### P3 — AI/denoise/deconv + hygiene

| # | Việc | Gate | Effort |
|---|---|---|---|
| 3.1 | Wire BM3D vào `--denoise-mode` + star mask | noise giảm vs wavelet; star flux ±1% | S |
| 3.2 | StarNet-class ONNX star removal (opt-in, fallback deterministic) | starless residual <1%; không ghost | L |
| 3.3 | DeepCR cosmic-ray (opt-in) | injection F1>0,9; không FP trên frame sạch | M |
| 3.4 | Spatially-varying/blind PSF deconvolution | sao góc field cải thiện FWHM; không ringing | M |
| 3.5 | PAIS attribution thật (không placeholder) | attribution vật lý; test crowded field | M |
| 3.6 | Đóng silent fallback ở `color_calib.py:329-331`, `auto_optimize.py:612-613`, `ai/agent.py` plan-vs-execute | loud error + telemetry; không đổi default | S |

## 5. Critical path

- **Nếu mục tiêu là bộ M45 1113 frame:** 0.0/0.0b/0.1/0.2/0.2b/0.3a/0.3b → 0.3c → 0.5. 1.1/1.2 làm song song sau 0.2.
- **Nếu mục tiêu là "đủ thuật toán":** 1.1 → 1.2 → 1.3/1.4 → 2.x; P3 chỉ khi có model/ngân sách.
- **Không làm mosaic/comet trước P0** — mở rộng bề mặt khi correctness chưa sạch là cách chắc nhất để có thêm wrong-result path.

## 6. Không được nói

- "Vượt Siril" khi chưa ≥3/5 gate ([[Canon — Đã chốt]] §4).
- "Drizzle nhanh hơn Siril" khi chưa có A/B theo P1–P5 của card drizzle.
- "Proper coadd" khi `combine/proper_coadd.py` chưa tồn tại; `opt_wmean` **không phải** Z&O.
- "Đã đủ thuật toán" — sáu nhóm ở §2 vẫn mở.
- Kết quả `--drizzle + similarity` đo trước 2026-11-12 (khi còn double-warp).

## Liên kết

- [[Canon — Đã chốt]] · [[Drizzle]] · [[Bản đồ thuật toán]] · [[Nợ kỹ thuật và rủi ro]] · [[Chương trình ảnh đẹp 2026-11]]
- Audit: [01_stacking_audit.md](<../../../reports/audit_20261112/01_stacking_audit.md>) · [02_postprocess_audit.md](<../../../reports/audit_20261112/02_postprocess_audit.md>)
- Drizzle card: [02_drizzle_v2.md](<../../../reports/beauty_20261111/02_drizzle_v2.md>)
- Proper coadd card: [39_research_card_proper_coadd.md](<../../../reports/research_20261107/39_research_card_proper_coadd.md>)

> [!question]- Tự kiểm tra
> 1. Vì sao `--drizzle + similarity` từng sai gấp đôi góc xoay, còn translation thì không?
> 2. Drizzle v2 thắng Siril ở ba điểm nào, và tại sao ba điểm đó chưa đủ để gọi "vượt"?
> 3. Nếu chỉ được làm một việc trước benchmark 1113 frame, đó là việc nào và gate của nó là gì?
