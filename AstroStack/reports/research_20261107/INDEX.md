# Research 2026-11-07 — Star Quality & Optical Analysis Wave + Full Build Research

Trọng tâm: **star size (PSF/FWHM) · star detection + annotation (astrometry.net) · tilt detection · aberration detection (ASIFitsView)** + **toàn bộ research build v5 (R1–R9 + cards 29–38)**.

**KHUNG LỢI ĐÔI ĐƯỜNG (user directive)**: đây là nối tiếp của phần display — nhưng cùng thuật
toán nuôi thẳng vào **stack**: star count/size → frame quality chọn/loại frame, registration
seeding, PSF-aware combine, star recovery. Mỗi method trong digest phải đánh giá cho CẢ hai
mục đích (analysis/display + stacking).

Phục vụ: chất lượng frame (chọn/loại), báo cáo phân tích ảnh trong GUI (annotations, tilt/aberration report), và nền cho recovery/registration tốt hơn.

## Digests

| # | File | Chủ đề | Trạng thái |
|---|---|---|---|
| 41 | [41_astrometry_net_detection.md](41_astrometry_net_detection.md) | astrometry.net: simplexy detection, blind solve, annotation | ✅ DONE — đọc C source thật (branch main, local copy `_src/astrometry_net/`); constants: dpsf=1.0/plim=8/saddle=5σ; **negative finding: KHÔNG có PSF fit trong detection** (model-light, xác nhận split của AstroStack); borrow: dsigma noise estimator, saddle deblend, log-odds verify cho plate-solve, dmedsmooth background 10× rẻ |

## Research Cards (viết xong — chờ duyệt trước khi code)

| Card | File | Thuật toán | Build item |
|---|---|---|---|
| 44 | [44_research_card_hfr_core.md](44_research_card_hfr_core.md) | HFR gravity-center vectorized + aperture cut + weight `n·snr/HFR²` | §11 item 17 |
| 45 | [45_research_card_tilt_aberration.md](45_research_card_tilt_aberration.md) | Tilt plane-fit + ASIF-parity mode + aberration classifier (vượt ASIF) | §11 item 18 |
| 46 | [46_research_card_simplexy_annotation.md](46_research_card_simplexy_annotation.md) | dsigma noise + plim threshold + saddle deblend + log-odds verify + annotation filters | §11 item 19 |

Cards đều có: domain contract, golden tests, perf budget, fallback loud, open questions
(needs frames50 measurement).

## Interaction/Silent-bug audit (user directive — triệt tiêu & silent bug theo plan)

| # | File | Phạm vi | Trạng thái |
|---|---|---|---|
| 47 | [47_interaction_matrix.md](47_interaction_matrix.md) | Ma trận tương tác stack core (B1-B6): cặp triệt tiêu / silent bug, seeds từ 12 cặp đã biết | ✅ DONE — top-5 spot-verified: A1 E25-splice phá min≥3, A2 normalize×drizzle bypass, A3 equalize_cfa per-TILE, A5 warp-unify chưa đóng, A4 normalize tắt device warp; pros: HFR weight × IVW circularity, dmedsmooth halfbox vs ring-240px |
| 48 | [48_silent_bugs_new_code.md](48_silent_bugs_new_code.md) | Silent bugs code mới + historical patterns | ✅ DONE — A1 float-domain đen (FIX ✓), A3 AWB phá palette (FIX ✓), A4 NaN→plane-0 (FIX ✓), A2 postprocess rơi legacy (QUEUE), A5-A10 ghi; 36/36 pass sau fix |
| 42 | [42_star_size_psf.md](42_star_size_psf.md) | Star size: FWHM/HFR/Moffat qua siril/ASTAP/DSS + frame quality | ✅ DONE — 3 họ công thức; khuyến nghị HFR gravity-center core, thay weight exp() bằng n·snr/HFR², phát hiện `quality/tilt.py:_estimate_fwhm` sai (2.355·std) |
| 43 | [43_asif_tilt_aberration.md](43_asif_tilt_aberration.md) | REA ASIFitsView: tilt + aberration 9-zone grid | ✅ DONE — **tilt = 4 quadrant + center zone, stat = mean top-75% sizes, cần ≥21 sao, arrow tips d_k = R·(1+(q_k−q̄)/q̄)**; **"aberration detection" CHỈ LÀ 9 crop trực quan (không có thuật toán!)** — AstroStack có thể vượt: plane-fit thật + phân loại coma/curvature bằng HFR |

## Research & Cards 2026-11-07 (build v5)

| Loại | File | Chủ đề | Kết luận chính |
|---|---|---|---|
| Report | [R1_HSL_color_safety.md](R1_HSL_color_safety.md) | HSL round-trip + guard | lossless 3.87e-7; Siril xóa nền → thiết kế lại; 4 guard |
| Report | [R2_Risks_and_AB_design.md](R2_Risks_and_AB_design.md) | Risks + A/B F50 | bug Siril dead-code; band ăn nhầm sao lam; SCNR reject; thứ tự tích hợp |
| Report | [R3_crossplatform_star_color.md](R3_crossplatform_star_color.md) | 11 nền tảng star color | không tool dùng Gaia/catalog cho màu sao; HSL-preserve chuẩn ngành |
| Report | [R4_internet_fringe_scnr_sat.md](R4_internet_fringe_scnr_sat.md) | Fringe/SCNR/saturation internet | Lab chroma-difference thay hue band; PSF-model cho unclip |
| Report | [R5_papers_color_psf.md](R5_papers_color_psf.md) | Papers color/PSF | O/B/A hue 0.60–0.63 ∈ band; Moffat β=4.765; Siril α sai convention |
| Report | [R6_platesolve_wcs.md](R6_platesolve_wcs.md) | Plate-solve/WCS | Seestar 3.74″/px; quad-hash ASTAP; Gaia D50 ~0.9GB |
| Report | [R7_colorcal_pcc_spcc.md](R7_colorcal_pcc_spcc.md) | PCC/SPCC | 3 gain; bug B−V/BP−RP; SPCC XP spectra |
| Report | [R8_perf_gpu_risks.md](R8_perf_gpu_risks.md) | Perf/GPU risks | "30×" không còn; cosmetic 96.4%; psf_fdr port rẻ |
| Report | [R9_build_release_risks.md](R9_build_release_risks.md) | Build/release | pyinstaller thiếu; nvidia-cufft; PySide6 gọn |
| Card | [29_research_card_siril_star_color_filters.md](29_research_card_siril_star_color_filters.md) | Siril synthstar/unpurple/scnr | Q1–Q4 mở |
| Card | [30_research_card_unclip.md](30_research_card_unclip.md) | Unclip PSF-model | sửa 2 bug Siril; Moffat convention; annulus |
| Card | [31_research_card_unpurple_lab.md](31_research_card_unpurple_lab.md) | Unpurple Lab | công thức RT đầy đủ; protect_blue_stars |
| Card | [32_research_card_overlap_norm.md](32_research_card_overlap_norm.md) | Overlap norm | Brown & Lowe 2007; **không port lúc này** |
| Card | [33_research_card_adaptive_scheduler.md](33_research_card_adaptive_scheduler.md) | Adaptive scheduler | bug cache-key free_mb; cost model linear |
| Card | [34_research_card_platesolve_quadhash.md](34_research_card_platesolve_quadhash.md) | Quad-hash plate-solve | sẵn sàng code; ≤0.25s/frame |
| Card | [35_research_card_background_extraction.md](35_research_card_background_extraction.md) | Background | giữ polynomial + RBF-TPS optional; GraXpert từ chối |
| Card | [36_research_card_denoise_deconv.md](36_research_card_denoise_deconv.md) | Denoise/deconv | RL-FFT+TV bước 1 → Wiener → SB |
| Card | [37_research_card_stretch_ghs.md](37_research_card_stretch_ghs.md) | Stretch GHS | ghs_curve hiện tại = modasinh chứ không phải Payne-GHS |
| Card | [38_research_card_masterframes_e25.md](38_research_card_masterframes_e25.md) | Master frames + E25 | E25 đã implement; gap dark golden-section |

## Integration points đã có sẵn trong AstroStack
- `src/astrostack/plate_solve.py` (quad-hash ASTAP-inspired, ee87645)
- `src/astrostack/annotation.py` + GUI `annotate_check`
- `src/astrostack/faint_detection.py` (psf_fdr — measured no-benefit vs legacy)
- `src/astrostack/detection/`

## Quy trình
3 agent song song (R1 web+source, R2 local-clones, R3 REA ASIF) → tổng hợp → red-team
→ research cards (template `reports/research_20261106/28`) → sub-agent code.

## SAU KHI SYNTHESIZE (bắt buộc — user directive)
1. **PLAN**: cập nhật `BUILD_PLAN_FROM_SCRATCH.md` — thêm work items từ digests 41-43 vào build order (§11).
2. **REPORT**: cập nhật `docs/08_PROGRESS.md` — row session star-quality research.
3. Cards cho thuật toán được duyệt → sub-agent code.
