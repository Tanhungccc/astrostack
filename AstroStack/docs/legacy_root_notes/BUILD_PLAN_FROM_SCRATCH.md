# AstroStack — Master Plan v5 (2026-11-06): "Học trước, rồi làm" + Xây dựng như công ty + Decision Record

> **Nguồn:** 25 digest (`reports/research_20261106/01..25`) + 8 repo source clone (`_src/`) + 4 evidence REA binary. v5 = v4 + **Adjudication (25)** từ tranh luận Blue(23a)/Red(23b) + auto-tune spec (21) + validation standards (22) + open questions (24).

---

## 0. Baseline (2026-11-06 — cập nhật 2026-11-07 sau P0–PR5)
- Suite **974 pass/5 skip/0 fail** (`py -3.13 -m pytest -q`, +111 tests trong ngày thực thi 2026-11-07); primary `py -3.13`; Ryzen 9 8940HX 16C/32T, 15.3GB RAM single-channel, RTX 5060 Laptop 8GB GDDR7 (WDDM).
- **Canary-30 E2E: 39.25s → 23.18s (1.69×) trong ngày thực thi; combine-phase 27.98 → 6.93s (4.04×); warp contract: 4 → 1 (Keys a=−0.75); H2-1 ĐÓNG.**
- Seestar reality [16]: M45 221f dawn ramp dài hơn "38f tail" — gradual từ frame ~100 (E25 gate: 61/160 flagged, ρ=1.0); NGC7293 825f ổn định; GRBG/BZERO32768/GAIN200/EXP10/no WCS; `detect_cfa_pattern` khớp 100%.
- REA CLI hoạt động; ASIFitsView auto-stretch math verified [19]; `dist/AstroStack.exe` stale 3.10 → rebuild 3.13.
- Open: Sentinel redesign (item 2), adaptive scheduler ON (item 9, C33 cache-key fix), WCS bootstrap (item 10, C34 ready), exe rebuild; display slice = WIP session song song (preview/stretch/gui uncommitted).

---

## 1. Kiến trúc (5 lớp — giữ)
Ứng dụng → Orchestration (pipeline DAG, quality scoring, flight recorder, telemetry, checkpoint) → Thuật toán (pure) → Compute abstraction (`perf/`; KHÔNG silent fallback) → I/O (FITS tiled, CFA, WCS, export). Bất biến: linear đến cuối; invalid=NaN/Inf; `(3,H,W)` float32; freeze tile/batch; float64.

---

## 2. Blueprint thuật toán (v5 — theo adjudication [25])

### 2.1 Calibration [02§1] — giữ v4 (+ ghi chú Siril 2026-11-07: dark-optimization **golden-section search** (`core/preprocess.c:87,193`); flat normalize theo global mean finite-positive; out-of-core tile + disk-backed median cube).
### 2.2 Cosmetic/CR [02][04] — giữ v4.

### 2.3 Registration — ladder ĐƯỢC REORDER (AMEND [25]):
1. **Star-match triangle + RANSAC affine (primary — đã có trong `registration/star_alignment.py`)** với relaxed floors cho Seestar star-suppression.
2. **Restricted plate-solve / WCS bootstrap** (giải ref một lần → propagate affine; SIP khi residual cao) — **trước PC**; mở khóa P4 color gates.
3. **Phase-correlation path (PC)** — chỉ last-resort: degenerate/very-faint/large-translation (±60px)/ít sao. Hierarchical FFT + Hann + subpixel (Foroosh/Guizar-Sicairos), peak gate ≥1.5.
4. Degrade ladder 5 bước → reject có lý do.
Gate P2: synthetic <0.2px; F50 real; WCS bootstrap residual <1″; parity.
- Ghi chú Siril: **MPP** (cross-correlation matchTemplate 2-phase, `registration/mpp.cpp`) là phương án star-free cho chuỗi large-drift — chưa trong ladder; xét bổ sung sau PC restore.

### 2.4 Normalization — AMEND: **quality-gate auto-exclusion** [25][16]:
- IKSSlite (clip ±6·MAD→median→bwmv·0.991) + additive/multiplicative/scale + RGB equalize. (Overlap norm [C32] chỉ khi mosaic full-canvas — ngoài scope v5; không port lúc này.)
- **Auto-exclusion policy:** frame bị gated nếu star-masked median >10× robust series median HOẶC monotonic-trend (ramp) — non-destructive, logged, user override. Reference-frame selection loại frame gated.
- **E25 phải PASS với auto-exclusion; warn-only KHÔNG accepted.**

### 2.5 Rejection/stacking — AMEND: **combine data-driven** [25][11]:
- Selection rule: **FWHM CV >10% (hoặc E21 thắng) → proper coadd**; ngược lại → opt_wmean + winsorized; GESD selectable N≥15.
- **1.134 GIỮ NGUYÊN — đảo ngược adjudication #2 [35]:** chứng minh exact — E[Xw²]=0.77847 tại clip z=1.5 → √(1/0.77847)=1.1334 ≈ 1.134. MAD/Sn/Qn chỉ là tùy chọn non-Gaussian.
- PCD σ maps từ frames đã calibrate; IVW w=1/σ² (hoặc w∝t/(bt+r²)); Kahan/Neumaier + chunk-fixed bitwise; Bayer-domain mode (dwarf3).
- Matrix giữ: sigma/MAD/median-sigma/percentile/linear-fit/entropy/Stetson/median-kappa-sigma/min/max; artifact masks (Gruen) + rejection maps.
- Ghi chú Siril: quyền số có **PSF-SNR & wFWHM** (flux ratio matched-stars/noise, `weightingType PSFSNR_WEIGHT`) — bổ sung nguồn khi star-rich đủ.

### 2.6 Drizzle — giữ v4.
### 2.7 Background — giữ v4.
### 2.8 Color calibration — giữ v4 (PCC+SPCC).

### 2.9 Stretch/display — AMEND: **robust-median anchor** [25][19]:
- Formula giữ (ASIFitsView verified): `min=clamp(anchor−k·scale)`, `max=1`, `mid=min+0.85Δ/(0.7Δ+0.15)` (Δ=anchor−min; anchor 15% gray); LUT 65536; identity fast-path; AWB trước stretch + 1 curve chung.
- **Anchor = robust median/MAD, KHÔNG μ/σ** (μ sụp trên ramp tail/star-rich M45). Display-only, master-invariant; UI báo cáo quyết định; tùy chọn linear-raw ban đầu.
- LUT cache + off-thread + 100% + readout + interactive histogram + blink + sRGB + 4×4 dithering.

### 2.10 Denoise/deconv — giữ v4 (+ ghi chú Siril: deconvolution family đầy đủ = Richardson-Lucy, Wiener, **Split-Bregman** (`deconvBregman.cpp`), **blind phase-retrieval** (`phaseRetrieval.cpp` + `estimate_kernel.cpp`); denoise DA3D + NlBayes + wavelet; Anscombe).
### 2.11 Star detect/recover — giữ v4 (+ loại sat 65535 khỏi detection; ghi chú Siril: detect threshold median+5σ + Gaussian blur rồi **verify bằng PSF fit Moffat/Gaussian 8-param LM** (`star_finder.c`, `PSF.c`) — mọi sao đều fit → sub-pixel pos/FWHM/flux; filters `synthstar` (tạo sao giả — template/recovery-validation) + `unpurple` (khử purple fringing = đúng class "sao đổi màu" chromatic-suspect) + `scnr` (selective color noise reduction)).
+ **AMEND 2026-11-07 (digests 41–43, star-quality wave)**: 3 họ đo size (FWHM / HFR-flux / HFR-gravity) chỉ trùng khi Gaussian; moment bậc 2 phân kỳ với Moffat β≤2.5 → dùng HFR gravity-center + aperture cut. ASIF tilt = 4 quadrant + center zone, stat = mean top-75% sizes, ≥21 sao, arrow `d_k = R·(1+(q_k−q̄)/q̄)` — **aberration của ASIF chỉ là 9 crop visual, không thuật toán** → AstroStack vượt bằng plane-fit + per-zone HFR classifier. Weight stack chuẩn ngành = `n_stars·snr/HFR²` (ASTAP/Siril) thay ideal-FWHM exp(); `quality/tilt.py:_estimate_fwhm` (2.355·std) SAI cần thay. **astrometry.net (41)**: detection model-light CỐ Ý (không PSF fit — xác nhận split của AstroStack: cheap seeding + PSF fit riêng cho quality); constants simplexy dpsf=1.0/plim=8/saddle=5σ; noise = pair-diff estimator không phải std. Chi tiết: `reports/research_20261107/41,42,43`.
### 2.12 Star removal — giữ v4 (không bundle StarNet weights [20]).

---

## 2.13 Pipeline Heart — mô hình 6 khối + V spine [33–38] (thay thế mô hình 3 khối)
Red-team [38] chốt: 3-khối là DAG spine đúng nhưng thiếu. Mô hình chuẩn:
- **B1 Calibration+Cosmetic (LÕI)** — pedestal/CFA cast là điều kiện sống còn Seestar.
- **B2 Detection (LÕI, 3 consumers)** — registration matches + recovery (consistency≥2 frames + temporal gates) + rejection-protection; fixed-window COM là contract (KHÔNG re-center — bias 0.17px đo được [33]); pixel-phase floor 0.05–0.10px.
- **B3 Registration (LÕI)** — **4 warp contracts cùng tồn tại = nội dung thật H2-1 [34]: GUI Lanczos-4 / GUI scipy B-spline / tile cv2 Keys−0.75 / GPU B-spline; cv2.INTER_CUBIC đo được = Keys a=−0.75 (unit-delta probe)** → unification là PR1.
- **B4 Normalization+Quality Gate (GHÉP)** — auto-exclusion E25.
- **B5 Robust Integration (LÕI)** — σ_pred model + determinism (float64 in-kernel BẮT BUỘC; float32+Kahan flip mask 1e-5 [35]) + Sentinel.
- **B6 Background+Color+Display (GHÉP)** + **V Verification spine (LÕI)** quan sát mọi mũi tên.
- Fused warp+combine kernel: two-phase gather Keys-taps in registers + inline finite-mask + Neumaier float64; grid (⌈W/32⌉,⌈H/8⌉), affine 6-float smem; ~32–40 regs/thread ~75% occupancy; combine 18.5→5–9s canary, 825f 395→130–200s; semi-fused variant = ship-first [34§2, 35§2].

### 2.14 Ghi chú từ Siril full dissection (2026-11-07) — nguồn tham chiếu
- Báo cáo: `reports/research_20261107/siril_full_rea_dissection.md` (đã audit vs source clone — thiếu sót liệt kê tại mục tương ứng §2.1/2.3/2.5/2.10/2.11); 7 app reports: `research/astro-stackers/_reports/*.md` (Wave 3).
- Điểm đã verify vs source: filter family 10+ ops chưa lập bản đồ (`synthstar`, `unpurple`, `scnr`, `banding`, `clahe`, `epf`, `rgradient`, `linear_match`, `cosmetic_correction`, `ght`); deconv Bregman + blind phase-retrieval; dark golden-section opt; MPP; weighting PSF-SNR; PSF-fit-first star detection; demosaic RawTherapee (`demosaicing_rtp.cpp`); warp Lanczos4 + clamp anti-ringing; rejection maps (`_low_rejmap`/`_high_rejmap`); overlap normalization; gradient-descent bg sampling.
- **`synthstar` + `unpurple` là 2 mục ưu tiên nhất** — chạm thẳng artifact đang mở: spawn sao giả (5S) và "sao đổi màu" (chromatic-suspect).
- **Decision synthesis R1–R5 (2026-11-07):** (1) HSL-preserve = chuẩn ngành (mọi re-insertion lấy màu từ pixel gốc, không tool nào dùng Gaia/catalog cho màu sao) — giữ `blend_hsl_preserve` từ **raw frames**, Gaia BP−RP chỉ anchor dự phòng lõi bão hòa; 4 guard R1 bắt buộc (pre-clamp, NaN, mask H/S theo SNR, sat guard). (2) **unpurple: thay hue band cứng [0.40,0.99] bằng chroma-difference Lab** (RawTherapee `PF_correct_RT.cc`) — hue band ăn nhầm sao O/B/A thật (hue ≈0.60–0.63 nằm chính giữa band; R5 xác nhận severity HIGH). (3) **SCNR min-form REJECT** (PixInsight gốc cũng cảnh báo magenta cast + planetary nebulae); chỉ Max-Mask amount≤0.5 + preserve lightness + mask OIII nếu cần. (4) **unclip: giữ PSF-model, sửa 2 bug Siril** (copy-back dead-code `synthstar.c:292-300` → ring artifact; rescale toàn ảnh dim 30–70% → bỏ/gate) + gate injection-recovery (flux ±3%, peak ±5%); **chốt convention Moffat** — Siril α=0.6667·FWHM không khớp `FWHM=2α√(2^(1/β)−1)` cho β=4.765 (Trujillo 2001 best fit; dải 2.5–4.7). (5) Lupton 2004: vùng bão hòa → màu annulus (khớp guard R1). Chi tiết: `reports/research_20261107/R1..R5*.md`.
- **Cards 29–38 (2026-11-07) — trạng thái research đầy đủ:** `29` (Siril star/color filters) `30` (unclip), `31` (unpurple Lab), `32` (overlap norm — **chốt không port**, chỉ cần khi mosaic), `33` (adaptive scheduler — **bug cache-key free_mb volatile**), `34` (plate-solve quad-hash), `35` (background — giữ polynomial + RBF-TPS optional; GraXpert AI từ chối vì CC BY-NC-SA), `36` (denoise/deconv — RL-FFT+TV bước 1, Wiener bước 2, SB bước 3), `37` (stretch — **ghs_curve hiện tại = Siril modasinh, NOT Payne-GHS** → thêm `ghs_payne_curve` option; giữ default byte-exact), `38` (master frames + E25 — **E25 đã implement đầy đủ**; gap: dark golden-section). Chi tiết: `reports/research_20261107/{29..38}_*.md`.

## 3. Hiệu năng — AMEND: **GPU gate = chỉ H2-1 warp parity** [25]:
- Sau khi H2-1 pass (warp order=3): **default GPU với telemetry + no-silent-fallback + `--backend cpu`**; không chờ phase xong. Planner = budgeting-only.
- Giữ R0 thread/BLAS; R3 fused warp-combine; R4 fused prep; R5 adaptive scheduler; R6 CPU-small. Targets: 412f 1029s→250–350s; 825f 426s→~150s.

### 3.1 CUDA C++ tier policy (ADR 2026-11-07, digests 29–32)
- **Tiền đề "C/C++ tối ưu nhất" đã decompose:** CPU C thua NumPy về thuật toán (qsort vs introselect — benchmark 2026-11-05); NumPy/Numba/CuPy *là* tuned C. CUDA C++ chỉ thắng ở fusion (G1) + stencil/median/gather (G2).
- **Tier ladder:** T0 NumPy/Numba → T1 CuPy expressions → **T2 RawKernel/RawModule NVRTC (in-source CUDA C++, không cần SDK; gate ≥2× canary + parity ≤1e-6 + fallback loud)** → T3 nvcc+pybind11 (**deferred** — nhưng nvcc 13.4 + MSVC 2022 đã cài sẵn trên máy nên T3 khả thi nếu cần).
- **Order of work T2:** (1) fused warp+combine (2–4×, giải H2-1 by construction) → (2) cosmetic sorting-network mosaic (2–4×) → (3) graph replay → (4) à-trous separable → (5) batched PSF fit. Rejected: GHS/STF LUT, CPU C stats, numba.cuda.
- Precedent: `stacking/drizzle.py:138` RawKernel float64-atomics đã ship.

---

## 4. GUI — Workflow 9 bước [17] (giữ v4; preview/GUI kéo sớm hơn — xem §5 vertical slices)

---

## 5. Phases — AMEND: **always-shippable vertical slices** [25]:
- Giữ P0–P8 milestones + gate, NHƯNG mỗi phase kết thúc bằng một slice chạy được: canary image + eye-gate + CLI/GUI slice. Preview/display kéo lên sớm (sau P2). Release sau preview slice.
- P0 baseline + perf/ + R0 → P1 compute abstraction → P2 registration (ladder mới) → P3 stacking core (+E25) → P4 post → P5 display+GUI wizard → P6 orchestration → P7 perf → P8 validation+release (exe 3.13 + REA-verify + THIRD_PARTY_NOTICES).

---

## 6. Ma trận thí nghiệm (E1–E25)
E1–E24 giữ v4; **E25 dawn-ramp: auto-exclusion + normalize + stack không gradient giả, không mất sao — PASS bắt buộc (warn-only fail).**

---

## 7. Quality bar — giữ v4 + validation standards [22]:
Per-stage PASS/WARN/FAIL (block/warn/inform) với threshold đo được (bảng đầy đủ `22_validation_standards.md`): registration truth <0.05px; GPU parity <0.05px; canary ≥99%; sky ±2%; flux ±5%; CFA cast ≤1 ADU; clean false-rej ≤0.30%; CR residual ≤4σ; trail band ≤0.5σ; weighted SNR ±2%; opt_wmean 1e-4; drizzle PSF ≤1.05×; ring ≥0.90; noise cut ≥20%; bg σ growth ≤15%; FWHM ≤1.8×; roundness 0.85–1.0; ΔE2000 ≤2–3 median/≤5 p95; clip ≤0.1%; ring-SNR ≥0.90× Siril. Validator validation: injection-recovery + anti-gaming (8 vectors).

---

## 8. Rủi ro — Risk Register 32 mục [18] (giữ v4 top-10; bổ sung: thresholds cần chứng minh — Q7/Q9; auto-exclusion false-positive ăn sao; proper coadd chi phí khi bật nhầm) + **R33–R47 (2026-11-07, từ R1–R9/C29–C40)** + **R48–R52 (2026-11-07, interaction/silent-bug audit S1/S2 — digests 47/48)**.
- **R48 (P1 silent, S1-A1)**: E25 splice (`fits_stack.py:4494-4499`) KHÔNG re-check min ≥3 như block black/corrupt (4222-4246) → sigma-clip n=2 chạy êm vô rejection, header vẫn SIGMA-CLIP; linear-fit crash muộn (566-569) | Fix: min-check tại splice + loud (spot-verified 2026-11-07).
- **R49 (P1 silent, S1-A2 — cần trace chính xác)**: `--normalize` bị bypass dưới `--drizzle` (`6582-6594` vs `6724-6750`) → dawn ramp bake vào master, không warning/header/telemetry | Fix: normalize trước drizzle path + test ramp-dawn fixture.
- **R50 (P1 silent, S1-A3)**: `equalize_cfa` median lớp màu PER-TILE không per-frame (4 path: 2858/3139/5902-5912/6203-6214) dù docstring nói per-frame → seam màu; **pattern per-tile-stats tái phát sau IKSS** | Fix: global median như IKSS.
- **R51 (P2, S1-A5)**: warp 4→1 "unified" chưa đóng — `reject_saturated` (2942-2969) + `cfa_split` (3236-3255) còn cv2.remap ≠ Keys kernel (lobes âm) → pixel theo flag | Fix: port 2 nhánh còn lại lên fused kernel + WARPCON test.
- **R52 (P2, S1-A4)**: `normalize_active` tắt hẳn device warp (5672-5673) → PR1 ~200× mất khi normalize bật (E25 luôn bật) | Fix: warp-eligible khi normalize (gated theo R6-5) — gộp xử lý B4/B5.
- **Cancellation pair (cards 44/46 constraint)**: HFR weight `n·snr/HFR²` × rejection suppression-draw = **IVW circularity** → A/B weight phải báo riêng delta frame-selection F50 (bài học 50→14); dmedsmooth halfbox=100 vs ring 240px (sanction window ≤50) → **ring-injection test bắt buộc** trước khi sanction card 46.
- **Display-audit ĐÃ FIX (S2, 2026-11-07 — 36/36 pass)**: float [0,1] FITS → đen (domain normalize entry); AWB phá palette (palette→awb=False); 1 NaN + AWB → plane 0 (finite-mask + nan_to_num). QUEUE: A2-S2 postprocess/CLAHE path rơi legacy (mono/awb/manual no-op — post_worker.py:79-89); A5-A10 digest 48 (median-65535 → LUT zero, cache per-tick, docstring 0.15 sai, tilt NaN silent, fwhm-silent-0 :1986).
- **R6-5 (R8, watch):** `warp_eligible` × E25 — fused warp cần `normalize==none` trong khi E25 bật normalize → nếu conflict, combine rơi host remap (mất 2–4×). Xử lý khi làm B4/B5.
- **F2 ĐÃ FIX (2026-11-07, coverage sweep):** `astrostack-adv --stack-method winsorized|linear_fit` từng silently degrade thành sigma-clip (AUDIT_WIRING §2-F2, sống sót qua 5207355) → giờ loud reject kèm chỉ đường `astrostack stack --combine winsorized-sigma|linear-fit` (guard trước I/O, tests/test_adv_stack_method_loud.py). Coverage sweep 92 reports: research_20261107 0 material gap; legacy 1 gap = F2 (đã fix); digests `_coverage_verification*.md`.
- **R33** Adaptive cache-key `free_mb` volatile → fingerprint churn/cache miss/decision flip; batch/tile từ free-VRAM → checkpoint hash đổi → không resume | Fix cache-key trước item 9; froze decision per-run; pin batch/tile; require `--tile-mb auto` (med/H).
- **R34** Exe 3.13: pyinstaller thiếu; cufft chờ torch (không ship) → crash rebuild; onnxruntime-gpu không bundle; 3.7GB | Cài nvidia-cufft-cu12 + nvidia-* 12.x; chỉ giữ onnxruntime-gpu; prune PySide6 (1.5–1.9GB); smoke exe GPU-FFT bắt buộc; driver ≥570.65 (high/H).
- **R35** Port unclip verbatim: dead-code median-blur → ring; rescale global → dim 30–70% | Sửa copy-back; `rescale_policy=local`; gate injection-recovery flux ±3%/peak ±5% trước default (high/H).
- **R36** Unpurple hue band ăn nhầm sao lam O/B/A (hue 0.60–0.63 ∈ band) | Detector Lab chroma-difference (C31); S-gate; starmask candidate-list; opt-in tới khi A/B Q2 pass (high/H).
- **R37** SCNR min-form full-strength: cắt 1/3 nền, ăn OIII teal, thiên kiến magenta | REJECT min-form; chỉ Max-Mask ≤0.5 + preserve lightness + mask OIII (med/H).
- **R38** HSL-preserve H/S từ master = màu nền (master không sao) | Nguồn H/S = raw frames; mask H/S theo SNR; 4 guard R1 (pre-clamp, NaN, SNR mask, sat guard) (high/H).
- **R39** Thresholds chưa chứng minh real: Q9 PC subpixel (chỉ synthetic 0.0169px), C39 coadd trigger 0.10 + supplement, C45/C46 tilt thresholds TBD | Chiến dịch F50 (G4/G6); không freeze default trước evidence (med/H).
- **R40** E25 CLI ✅ nhưng GUI thiếu hook (auto-exclusion, dark-optim, PCC) → GUI khác CLI im lặng | Wire GUI + provenance trước P5/P6; no silent parity claim (med/M).
- **R41** Bug B−V/BP−RP (Ballesteros áp nhầm) → Teff sai vài trăm K → cast; thiếu white-ref G2V, extinction, ngưỡng <5/<20 | Phase 0 bắt buộc trước item 14: `teff_gspphot`; fallback B−V; gate ΔE2000 ≤3 (med/H).
- **R42** Proper coadd chi phí khi bật nhầm: trigger chưa calibrate, FFT 3× opt_wmean; rejection-before-coadd bắt buộc | CombineDecision JSON kèm lý do; G10 wall ≤3×; ε-floor warn; E21 subset rõ ràng (med/M).
- **R43** `ghs_curve` ≡ modasinh (NOT Payne-GHS) — kỳ vọng sai; Payne-GHS cần HP<1 chống star bloat | Thêm `ghs_payne_curve` opt-in; giữ default byte-exact; gate ring SNR/star flux/ΔE≤2 (med/M).
- **R44** Deconv Q1–Q6 mở (kernel undersampling, σ CMOS, iteration freeze, per-channel vs YCbCr, cuFFT determinism) | Giải Q1/Q3 trước freeze RL-FFT; Q6 trước GPU parity (med/M).
- **R45** OOM halving burst → CPU fallback giữa chừng (tile geometry GPU) → vỡ targets 150–350s | Preflight free VRAM; batch nhỏ; telemetry sớm; pin `--tile-mb auto` (2048) (high/M).
- **R46** GraXpert AI license CC BY-NC-SA 4.0 (non-commercial) + S3/onnxruntime → REJECT in-app; chỉ docs external path | Không bundle model; nếu cần AI → hỏi license policy, host riêng, gate vs RBF (med/M).
- **R47** Display slice WIP uncommitted (preview/stretch/gui/test_preview) → baseline trôi, mất mốc 974 pass | Commit slice trước khi chạm B4/B5; giữ eye-gate checklist (med/M).
- **7 gap cấp plan (R10, cần lập lịch):** (G1) GUI hooks E25/dark-optim/PCC chưa track; (G2) A/B F50 (R2 §4) chưa có slot; (G3) metric ΔE2000 chưa tồn tại trong repo (gate §7 cần code utility trước); (G4) chiến dịch bằng chứng frames50 dùng chung (≥6 tính năng chờ); (G5) §2.4 còn "overlap-based" → sửa = "per-frame IKSSlite (overlap norm chỉ khi mosaic, C32)"; (G6) P2 gate F50 real + Q9 subpixel cần evidence thật; (G7) deconv Q1–Q6 mở trước freeze RL-FFT.

---

## 9. Kế hoạch xây dựng như công ty [v4 §9 giữ] + bổ sung:
- **Production-team AI:** mỗi quyết định lớn → Blue vs Red → Adjudicator (đã chạy mẫu: 23a/23b/25). Ritual cố định cho mỗi GATE.
- Auto-tune [21]: `src/astrostack/ai/auto_tune.py` (scenario classify → presets → subsample eval 20-frame → objective U (6 metrics weighted) → apply → decision JSON; guardrails: hard bounds, no-regression, reproducibility freeze, user override wins, eye-gate feedback offline).

---

## 10. Tài liệu (25 digest + 8 repo + 4 evidence REA)
- **Biểu đồ chính thức (heart × plan, 1 file duy nhất):** `.archify/architecture-astrostack-heart-plan-20261107-141356/astrostack-heart-plan.html` — archify 3.2.0, PASS 4 gates (validate/deliver/check/browser-check); biểu thị §2.13 + §11 kèm card "Tài liệu chi tiết" trỏ các INDEX. Bản cũ: `heart-20261107-121600`, `workflow-plan-20261107-133542` (tham chiếu, không dùng).
01–25; `_src/...`; `siril-master/`; bổ sung 2026-11-07: `reports/research_20261107/siril_full_rea_dissection.md` + `research/astro-stackers/_reports/*.md` (Siril/DSS/ASTAP/OpenSkyStacker/AstraLite/Nightlight/SerStacker) + `reports/research_20261107/{R1..R9,29..38}_*.md` (reports/cards 2026-11-07). Citation: Zackay & Ofek 2017 = arXiv:1512.06872/79; synthetic photometry = Montegriffo 2022 (arXiv:2206.06215); "Weiler 2022 A&A 666 A158" không tồn tại; Trujillo 2001 (arXiv:astro-ph/0109067); Lupton 2004 (arXiv:astro-ph/0312483); Brown & Lowe 2007 IJCV; Rippa 1999; Lebrun IPOL 2013; Pierazzo IPOL 2017; Mäkitalo-Foi 2013 (arXiv:1109.6743); Ballesteros 2012 (arXiv:1201.1809); Pecaut & Mamajek 2013 (arXiv:1307.2657); Casagrande & VandenBerg 2014/2018; Cardelli 1989; Young 1994.

---

## 11. Next actions — BUILD ORDER 16 items [37] + §2.14 tail — **TRẠNG THÁI 2026-11-07**
**Build order** (risk-retirement → perf/unlock → hoàn tất B3/B4 trước khi freeze B5 defaults → tail):
1. ✅ **DONE** P0: baseline + bench harness chuẩn + `perf/` skeleton + R0 BLAS hygiene (commit 668936d).
2. ✅ **DONE (2026-11-08, v1 — Option E landed, F1 gap documented)** — Sentinel detection-floor redesign (card 49 Option E amplitude-integrated chain): `_coherence_runs` (sliding window) + `_amplitude_width_ratio` (core/wing) + `_weighted_refit` (symmetric bbox — fix cắt đuôi trail; polarity từ pooled-cell sign — fix noise-dominated support sum) + `_hough_seed_segments` rewrite (rho pooling ±2, floor 2.5) + `_analyze_pass` confirm mới (refit→extend→coherence full extended band→width ratio). **Measured gate** (fixture repo, A=3.5σ single-frame, N=30): L=120 **5/5**, L=60 **3/5** (gap Q5 — window 20px coh max 2.8; follow-ups từ research: partial-length integration/rectangle-fit/MRT gate); F3 clean+star-field FP=0; wide-bar reject; repair/stack 35/35; analysis 15/15. **Amended** card 49 §7 Q5 + refs (Nir 1806.04204, LFDA 1612.04748, MRT 2602.17816).
3. 🔄 WIP Display slice (median/MAD anchor stretch) — session song song (preview/stretch/gui +617 LOC uncommitted).
4. ✅ **DONE** PR1 fused warp+combine semi-fused + Keys a=−0.75 (668936d; parity 6.6e-7, warp+transport ~200×).
5. ✅ **DONE** Warp-contract unification (d167445; 4→1 contract; remap_rgb/fused_grbg_batch deleted; kill OOM mid-run contract-mix bug).
6. ✅ **DONE** GPU default flip verified (d167445; E2E 23.18s, 0 fallback, escapes loud).
7. ✅ **DONE** PR2 PC path restore + ratio gate (13f0b29; G1-PC 0.0169px, GPU parity 0.0000px).
8. ✅ **DONE** PR3 E25 auto-exclusion (d167445; M45 61/160 flagged; warn-only bị cấm).
9. ✅ **DONE** Adaptive scheduler ON (C33 — cache-key fix + run_scope freeze + cost_model + cache-gated auto; production wire: cli preflight + fits_stack plan grid, byte-identical cold; commits 703ae4f + c31ce3b).
10. ✅ **DONE** WCS bootstrap (C34 — quad-hash solver + WCSBootstrapper rung-2 + cli seed/wire; solve 6–11ms, rms 0.20–0.24″; SIP gated OFF; commits ed551c6 + c31ce3b).
11. ⏳ OPEN Cosmetic sorting-network kernel — **đánh giá lại: PR1b đã đưa prep xuống 6.9s; PR1c chỉ còn ~1.2s → DEPRIORITIZE**.
12. ⏳ OPEN Data-driven combine / proper coadd (E21).
13. ⏳ OPEN CI gates (digest 22 verdict rules).
14. ⏳ OPEN PCC/SPCC (C34/R7; **bug Ballesteros B−V cho BP−RP phải fix teff_gspphot**).
15. ⏳ OPEN Exe rebuild 3.13 + REA-verify + THIRD_PARTY_NOTICES + release (**R9: pyinstaller chưa cài 3.13; nvidia-cufft-cu12 thiếu → crash rebuild; smoke exe bắt buộc**).
16. ⏳ OPEN (Tail) Siril-inspired gated bởi §2.14: PSF-fit-first detect + unpurple (Lab chroma-difference, KHÔNG hue band) / scnr (REJECT min-form) / synthstar validation / dark golden-section / MPP.
17. ⏳ OPEN **Star-size HFR core** (digests 42-43, dual-purpose stack+GUI): vectorized gravity-center HFR (ASTAP/nightlight style, ~100× rẻ hơn PSF fit) + saturated-star exclusion Siril-style; weight stack `n_usable·snr/HFR²` thay `exp(−((FWHM−2.5)/2.5)²)`; fix `quality/tilt.py:_estimate_fwhm` (SAI) + silent except `fits_stack.py:1990`.
18. ⏳ OPEN **Tilt/aberration analysis module** (digest 43): 4-quadrant + center zone (mean top-75%, gate ≥21 sao) → VƯỢT ASIF bằng plane-fit slope (px/px → arcmin) + per-zone HFR aberration classifier (ASIF chỉ 9 crop visual); JSON sidecar sau stack; GUI report card.
19. ⏳ OPEN **astrometry.net simplexy detection + annotation** (digest 41 ✅ — đọc C source thật, local copy `_src/astrometry_net/`): BORROW = dsigma noise estimator (pair-diff 52% quantile — thay `np.std` tại `detection/source_extraction.py:16`), plim-in-smoothed-σ threshold, saddle deblend ≥5σ, **log-odds Bayes verify** cho plate_solve (thay median-NN score tại `plate_solve.py:72-85`) + logistic-weighted refine; ADAPT = dmedsmooth background (10× rẻ hơn mesh_background) + annotation filter 2% field + grid exit-point labels; SKIP = index-file machinery (single-field Gaia đủ), dcen3x3 làm centroid cuối.
20. ✅ **DONE** Dark optimization golden-section (C38.P1 — `quality/dark_optimization.py`, per-frame k0 stride-4 downsample, DRKOPT header + telemetry, loud gates; k0 1.283 vs 1.3, parity 0.0038; 9 tests). Card D1-D3 open: `quality/dark_optimization.py` pure ~150 LOC, objective Σ σ/norm trên 512² tâm, k∈[0,2] tol 1e-3 (~16 evals), per-frame k0 qua 1/4-downsample read (dedup E25), gate loud khi thiếu bias-subtracted dark, ≤60ms/frame.
21. ⏳ OPEN **Payne GHS + RGBBLEND** (C37 — discovery: ghs_curve hiện tại ≡ Siril modasinh 1e-16): `ghs_payne_curve` opt-in (b=0.5/LP=0/HP=1 default; HP 0.7–0.9 chống star bloat, highlight slope −45%) + `rgb_blend_clip`; legacy byte-exact. Gates: ring SNR ≥ asinh, star flux >1.5×, ΔE2000 ≤2.
22. ✅ **DONE** RBF-TPS background (C35 — background.py +777, 7 flags `--bg-*`, default poly byte-identical; scipy parity 5.1e-15, boundary gates, M45 E2E 1.9s; commit 3cc5724). GPU fast path = follow-up T2.
23. ✅ **DONE (slice 1: RL-FFT + Wiener)** RL-FFT deconvolution (C36 — Siril-parity FFT core + Wiener 1-pass + --deconv-mode; **fix padcirc-vs-ifftshift half-kernel embed bug**; G-D1 +34-43%/G-D2 1.02%/G-D3 0.76-0.94; RL init = sky-mean (Siril f-init fails G-D3, documented); SB/VST/NL-Bayes = phases 3-4; GPU follow-up T2 ≥2×. Known pre-existing: astrostack-adv JPG auto-export fails (3,H,W) cubes — đưa vào item 24(e): thay 2 bản RL spatial naive = FFT + edgetaper + TV λ=1/3000 + early-stop 0.002 + PSF Moffat β=4.765 đo được; Wiener phase 2, SB phase 3; Anscombe VST chỉ per-frame (KHÔNG cần trên master). Gates G-D1 FWHM ≥25%/flux ±5% · G-D2 ring ≤2% · G-D3 noise ≤1.05×; giữ W1/W2/W3.
26. ✅ **DONE (2026-11-08, card 50)** — Star Recovery v2-MINIMAL: (1) T0 config doc shipped (README Seestar guidance); (2) 5 silent-bug fixes (S1 loud guard + registered-calibrated evidence, S3 registered evidence, S4 E25 kept-list via `StackResult`, S5 per-plane amplitude, S8 STARREC luôn + sidecar + telemetry) + Gaia-bypass fix + `_world_to_pixel` typed (`WcsMappingError`); (3) T2-core: bounded LSQ (xóa max(LSQ,F/V)), fitted centroid, residual gate z≥3.5 AND >0.3×, evidence từ calibrated+registered re-prep; (4) `<stem>_starrrec.json` sidecar; (5) default OFF (opt-in). **Falsification gate PASS**: 20 makemoffat (5-of-40, world-anchored) trên F50 pipeline thật — 20/20 hits, placement max 0.000px, flux median 1.010, max 1.094 (≤3), clones 0. Canary re-measure S5 chính thức pending. Sequencing còn lại: I-6 xong → wire card 34 → T1b (deferred). **Follow-up P1 (mở)**: consistency gate same-cell (~2px) → vote-aggregation theo registration scatter địa phương (thực tế dither làm bản sao lệch cell — phantom vẫn bị loại vì không hội tụ vote); threshold SNR chuẩn hóa thay threshold tuyệt đối. Digests 50-53.

27. ✅ **DONE (2026-11-08, audit RESEARCH_SUPPORT_DISPLAY_CHAIN_ITEM27)** — Neutralize chain = default render: `neutralize_chain` = **SCNR(0.5) → 1× BN no-clip** (Siril float path — clip cứng đẩy floor lên plateau xám 0.12–0.20 + để lại tint; đo F50: no-clip sky ~0.08, B−G 0.004). `background_neutralization(clip_negative=False)` thêm param (default True backward-compatible). `render_master` default-ON neutralize + `--no-neutralize`/`--scnr-amount` + `--subtract-bg 256` flatten gradient vùng (corner B/G 1.003–1.014, G/R 0.992–1.001). `render_neutral.py` bỏ double-neutralize (chứng minh chain đơn). Tests: 4 mới + mở rộng (relative tint ≥10×, negative-tail). F50 demo re-render: `s4/s5_*_neutral.png`.
25. ✅ **DONE (2026-11-08, card 54)** — Tile-auto × combiner interaction: `calculate_optimal_tile_size` nhận `n_frames`; buffered combiners (median/opt_wmean/linear-fit...) giữ cube N×tile float32 → target chia N (F50 opt_wmean: auto 2048→**93MB**, cube ~4.6GB < RAM 15.3GB; thay vì ~36GB swap). CLI `--tile-mb auto` + planner legacy path truyền n_frames. Tests +2 (n_frames division, CLI mock). Gate E2E: F50 opt_wmean auto re-run cần đo lại wall (≤137s target).
24. 🔄 **Silent-bug fix queue (audit S1/S2 — digests 47/48, R48–R52)**: (a) ✅ DONE E25 splice min-check + loud (R48 = digest 47 §2.1; red-first; commit 40cba9d); (b) ✅ DONE **normalize×drizzle bypass (R49, card 54)** — `_drizzle_tile` giờ nhận `norm_locations/norm_scales/normalize_mode` và áp dụng cùng coefficients global (parity với stack path; 20 drizzle tests pass); (c) ✅ DONE equalize_cfa whole-frame per-frame gains (đúng prescription = digest 47 **A3**; per-tile → per-frame, red-first; commit 40cba9d); (d) ✅ DONE **warp-unify 2 nhánh còn lại (R51, card 54)** — reject_saturated + cfa_split dùng `_keys_remap_channel` (2-remap Keys contract; cfa_split 9/9, recovery 18/18 pass); (e) ✅ DONE (WIP display session) postprocess/CLAHE nhận mono/awb/manual; (f) ⏳ OPEN A5–A10 digest 48 (median-65535 LUT, cache per-tick, docstring, tilt-NaN, fwhm-silent-0) — hygiene gộp 1 PR.

### 11.1 Execution log 2026-11-07 (chu trình prep-card → code → parity → suite → commit)
| PR | Commit | Kết quả đo được |
|---|---|---|
| P0 | 668936d | `perf/` 5 module + bench harness + `phase_combine_s` + R0 pins; 39 tests |
| PR1 | 668936d | NVRTC Keys a=−0.75 warp kernel; parity 9/9 (max 6.6e-7); warp+transport ~200×; E2E −21.6% |
| PR2 | 13f0b29 | PC ladder rung; G1-PC 0.0169px; GPU parity 0.0000px; V1 lock (hết silent DFT→star) |
| PR1b | b5c7569 | **bug thật #1**: cosmetic twin B>1 reshape scramble (parity cũ pass ảo) — fix + T1 pin; combine 27.98→6.57s = 4.26× |
| PR3+PR4/5 | d167445 | E25 gate (loud crash; M45 61/160); warp 4→1 contracts; **bug thật #2**: OOM mid-run contract-mix; GPU default verified |
| regression fix | d167445 | **bug thật #3** (bắt bởi suite): gate sync làm mất overlap weight∥normalize → gate stats = normalize pre-pass concurrent; 30 targeted + suite xanh |
| leftovers | b33ce3c | docstrings + AGENTS.md + docs/20 |
**Bugs thật trong ngày: 3** (đều nhờ parity discipline + full suite). PR1c cosmetic kernel DEPRIORITIZED (chỉ còn ~1.2s tiềm năng).

**Optimization plan status: ĐÃ CÓ** (R0–R6, decision matrix 14 ops, tier T0–T3, kernel catalog, simplification discipline [36] — top-10 wins ~5–10× wall). **3 gaps:** (a) bench harness chuẩn hóa canary-30/50; (b) fused kernel design đã frozen nhưng code = 0 → PR1; (c) `src/astrostack/perf/` package chưa tồn tại.
5. Docs/08 + memory mỗi phiên; production-team debate mỗi gate.
