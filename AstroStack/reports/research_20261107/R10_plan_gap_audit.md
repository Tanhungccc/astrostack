# R10 — Red-team audit cuối: plan v5 vs research 2026-11-07 (R1–R9 + C29–C46) + dự thảo Risk Register §8

- Date: 2026-11-07 · Role: AI3 red-team (READ-ONLY — không sửa code, không chạy tests/GPU)
- Scope: `BUILD_PLAN_FROM_SCRATCH.md` (v5, 169 dòng) × `reports/research_20261107/` (R1–R9, cards 29–46, INDEX, _coverage_verification).
- Baseline đã đọc: R1 (HSL safety), R2 (risk + A/B F50), R3 (11 platforms), R4 (fringe/SCNR/sat), R5 (papers color/PSF), R6 (platesolve/WCS), R7 (PCC/SPCC), R8 (perf/GPU risks), R9 (build/release), C29–C39, C44–C46, INDEX.md, _coverage_verification.md, `18_risk_predictions.md` (Risk Register 32 mục), `24_open_questions.md` (Q7/Q9 gốc).

---

## 1. Kết luận ngắn

Plan v5 **về cơ bản là ổn định**: mọi research report/card 2026-11-07 đều được ghi nhận (đa số verbatim tại §2.14/§2.11/§11; `_coverage_verification.md` sweep 27/27 file = PASS). Các "rủi ro mới" mà prompt nêu đều **verify đúng trong nguồn** (Siril dead-code copy-back, GraXpert CC BY-NC-SA, pyinstaller/nvidia-cufft, cache-key free_mb, ghs_curve ≡ modasinh, E25 GUI thiếu, B−V/BP−RP, overlap norm không port).

NHƯNG audit tìm thấy **7 gap thật cấp plan** (mục 2) mà `_coverage_verification.md` bỏ sót vì nó chỉ check "quyết định có vào plan không", không check "điều kiện tiền đề của quyết định có được lập lịch không": (G1) GUI hooks (E25/dark-optim/PCC phase0) không được track trong plan; (G2) chiến dịch A/B F50 (R2 §4) không có slot trong plan; (G3) metric ΔE2000 chưa tồn tại trong repo nhưng là gate §7; (G4) không có chiến dịch bằng chứng frames50 dùng chung (≥6 tính năng đang chờ); (G5) §2.4 còn ghi "overlap-based" mâu thuẫn C32 (không port); (G6) P2 gate "F50 real" + Q9 subpixel chưa có bằng chứng real-data; (G7) deconv Q1–Q6 mở trước khi freeze RL-FFT.

---

## 2. Đối chiếu §2.1–§8 × research — gap thật

| Plan mục | Research có | Trạng thái | Gap thật (nếu có) |
|---|---|---|---|
| §2.1 Calibration (dark golden-section) | C38 (Part 1) + §2.14 | item 20 OPEN; CLI design ready | **G-gui**: GUI không có dark-optim (C38 §9: "GUI path: no exposure validation, no DBIASINC, no dark scaling, no E25" — chấp nhận nhưng phải log provenance; plan không track) |
| §2.2 Cosmetic/CR | v4 + PR1b bug #1 đã fix | ✅ | — |
| §2.3 Registration ladder (WCS bootstrap, PC, MPP) | R6 + C34 + PR2 | item 10 OPEN; C34 ready; SIP order-2 defer có điều kiện (C34 §?) | **G-f50**: gate P2 yêu cầu "F50 real" + WCS residual <1″; PR2 mới chứng minh synthetic (G1-PC 0.0169px). Q9 (subpixel bias dưới undersampling) chưa có đo F50 thật. MPP (star-free) chưa trong ladder — đã ghi chú, OK |
| §2.4 Normalization + auto-exclusion | C38 Part 2 (E25 CLI ✅) + C32 | E25 CLI frozen; GUI ❌ | **G-stale**: §2.4 vẫn liệt kê "overlap-based" trong AMEND nhưng C32 chốt **không port** (chỉ khi mosaic). Sửa text để khỏi ngộ nhận. **G-gui**: E25 GUI hook thiếu (C38 §9) |
| §2.5 Rejection/combine (1.134, PCD σ, E21) | C39 + proof 1.134 (E[Xw²]=0.77847) | item 12 OPEN | **G-thresh**: threshold trigger `fwhm_cv=0.10` + 2 bổ sung (ellip 0.08, noise-nonuniformity 0.25) chưa calibrate (C39 Q7); E22 measured-σ cần E21 subset. §8 đã ghi "thresholds cần chứng minh — Q7/Q9" nhưng chưa có row nghi thức |
| §2.6 Drizzle | v4 | ✅ | — |
| §2.7 Background | C35 (poly giữ, RBF-TPS, reject GraXpert) | item 22 OPEN | — (RBF overshoot góc có trong C35 §7) |
| §2.8 Color calibration | R7 (phase 0 bắt buộc: `teff_gspphot`) | item 14 OPEN | **G-gui**: GUI `white_balance_from_catalog` cũng dính cùng bug B−V/BP−RP (R7 §0); plan chỉ ghi "fix teff_gspphot" cho item 14, không nói chuyển sang SPCC khi đủ sao (R7 phase 3) |
| §2.9 Stretch/display | C37 (ghs_curve ≡ modasinh) + R3/R5 | item 21 OPEN + display slice WIP | **G-wip**: `preview.py`/`stretch.py`/`gui/main_window.py`/`tests/test_preview.py` **uncommitted** (git status 2026-11-07) — baseline 974 pass có thể trôi; plan §0 có ghi "WIP" nhưng không có "bắt buộc commit trước khi chạm B4/B5" |
| §2.10 Denoise/deconv | C36 (RL-FFT+TV → Wiener → SB; Anscombe deferral) | item 23 OPEN | **G-deconv**: Q1–Q6 mở (kernel undersampling Seestar, σ hằng số/CMOS, số iteration freeze, per-channel vs YCbCr, cuFFT determinism) — trước khi freeze RL-FFT default cần Q1/Q3 |
| §2.11 Star detect/recover | 41/42/43 + C44/45/46 | items 17–19 OPEN | **G-thresh**: tilt curvature/coma thresholds TBD (C45 Q1), log-odds accept TBD (C46 Q2), HFR_gc vs HFD-flux (C44) — đều cần frames50 |
| §2.12 Star removal | v4 (không bundle StarNet) | ✅ | — |
| §2.13 Pipeline Heart | C33–C38 | items 9–19 | matching |
| §2.14 Siril notes + decision synthesis | R1–R5 + C29–31 | tail item 16 | **G-ab**: quyết định unclip/unpurple/SCNR/HSL được chốt theo lý thuyết + source, nhưng **A/B F50 (R2 §4) chưa được lập lịch** trong plan (không có E-mục, không có phase slot) — gate "flux ±3%/peak ±5%" chỉ có thể chứng minh bằng A/B |
| §3 perf/GPU | R8 + C33 | items 9/11/12 | **G-r8**: R8 tìm 6 rủi ro timing (R6-1…R6-6) nhưng §8 chỉ đưa R6-5. R6-1 (OOM halving burst → CPU mid-run) severity HIGH chưa có row |
| §4 GUI | v4 | P5/P6 | **G-gui** (như trên) |
| §5 Phases | v4 + always-shippable | ✅ | — |
| §6 E1–E25 | E25 CLI ✅ | ✅ | E25 real-data confirm: M45 `--stats-only` run còn outstanding (C38 Q2) |
| §7 Quality bar | 22_validation_standards | ✅ | **G-deltaE**: ΔE2000 là gate §7 + cần cho Q2 A/B, nhưng **không tồn tại utility trong repo** (R2 §4.3: grep `ciede2000|deltaE|ΔE` rỗng) — phải viết trước khi có thể chạy bất kỳ gate màu nào |
| §8 Risk Register | 18_risk_predictions (32 mục) | chỉ 2 row hiển thị | cần dự thảo mới (mục 4) |

---

## 3. Rủi ro mới trích xuất từ R/C (chưa có trong RR 32 mục)

| # | Rủi ro | Nguồn | Severity | Mitigation đề xuất |
|---|---|---|---|---|
| N1 | Port Siril unclip verbatim sẽ copy **dead-code median-blur** (`synthstar.c:292-300` loop 0 iteration) → ring artifact quanh đĩa sao, và **rescale toàn ảnh** khi max>1 (dim 30–70% master) | R2 R10/R11, C30 | HIGH | Bắt buộc sửa: implement copy-back thật; `rescale_policy="local"`; gate injection-recovery flux ±3%/peak ±5% trước default |
| N2 | Unpurple **hue band [0.40,0.99] ăn nhầm sao lam O/B/A thật** (hue ≈0.60–0.63 nằm giữa band; R5 xác nhận bằng số liệu P&M13). Sẽ tạo "sao đổi màu" mới đúng artifact cần sửa | R2 §1.1, R5 §1.3 | HIGH | Thay detector Lab chroma-difference (C31); gate S ≥ ngưỡng; starmask candidate-list; opt-in đến khi A/B Q2 pass (ΔE trên subset sao lam ≤3) |
| N3 | SCNR **min-form full-strength REJECT**: cắt 1/3 pixel nền theo thống kê, ăn vòng teal OIII (Helix), thiên kiến magenta; không chống speckle | R2 §2, R4 §2 | MED-HIGH | Chỉ Max-Mask amount ≤0.5 + preserve lightness + mask OIII; đo green cast F50 trước |
| N4 | HSL-preserve: lấy H/S từ **master** sẽ tô màu nền (master không có sao); lấy từ raw frames (13% frame) mới đúng; nếu không giải quyết, Q1 có thể TĂNG chroma blobs | R2 §6.4, R1 §5 | HIGH | Nguồn H/S = raw frames hoặc annulus (Lupton 2004); mask H/S theo SNR; 4 guard R1 |
| N5 | Exe rebuild 3.13: pyinstaller chưa cài; `cupy.fft` chỉ chạy nhờ cufft bundled trong torch (không ship) → crash rebuild; onnxruntime-gpu không bundle; 3.7GB size | R9 | HIGH | Cài nvidia-cufft-cu12 + 7 nvidia pkg; keep only onnxruntime-gpu; prune PySide6; smoke exe GPU-FFT bắt buộc; driver ≥570.65 |
| N6 | Adaptive scheduler cache-key `free_mb` volatile → fingerprint churn, cache miss, decision flip run-to-run; batch/tile từ free-VRAM → checkpoint hash khác → không resume được | C33, R8 R1.2-1/R1.2-2/R3-1 | MED | Fix cache-key trước item 9; froze quyết định per-run; pin batch/tile |
| N7 | `ghs_curve` hiện tại ≡ Siril modasinh (NOT Payne-GHS) — nếu ship "GHS" như marketing sẽ sai kỳ vọng; Payne-GHS cần HP<1 chống star bloat | C37 | MED | Thêm `ghs_payne_curve` opt-in (b=0.5, HP 0.7–0.9), giữ default byte-exact; gate ring SNR/star flux/ΔE |
| N8 | E25 đã implement CLI nhưng **GUI thiếu hook** → GUI stack không loại dawn ramp, khác biệt im lặng so với CLI | C38 Part 2 §9 | MED | Wire E25 + dark-optim + provenance logging vào GUI (small PR) trước P5/P6 |
| N9 | Bug khoa học **B−V/BP−RP**: Ballesteros 2012 áp cho BP−RP (hệ số ~1.1 phi tuyến) → Teff sai vài trăm K → cast; chưa có white-ref G2V, extinction, ngưỡng <5/<20 | R7 §0/§5 | HIGH (cho item 14) | Phase 0: `teff_gspphot` trước; fallback B−V thật; gate ΔE2000 ≤3; khóa nếu linear chưa chứng minh |
| N10 | Proper coadd **chi phí khi bật nhầm**: trigger threshold chưa calibrate (C39 Q7), FFT route cost 3× opt_wmean, G10 gate; rejection-before-coadd là bắt buộc (Paper I §VI) | C39 | MED | Không freeze default trước E21 evidence; CombineDecision JSON lý do; ε-floor warn |
| N11 | Overlap norm **không port** (C32) nhưng §2.4 còn liệt kê → kỳ vọng sai; chỉ có giá trị khi mosaic | C32 | LOW | Sửa text plan; revisit khi mosaic/full-canvas ship |
| N12 | Ngưỡng tilt/aberration + log-odds + curvature/coma **TBD chờ frames50** — nếu code trước sẽ fake số | C45 Q1, C46 Q2 | MED | Bắt buộc đo frames50 trước khi chốt classification; không "không fake số" (C45 §6) |
| N13 | Deconv Q1–Q6 mở (kernel undersampling, σ CMOS tương quan, iteration freeze, per-channel vs YCbCr, cuFFT determinism) | C36 | MED | Giải Q1/Q3 trước khi freeze RL-FFT; Q6 (determinism) trước GPU parity |
| N14 | OOM halving burst → CPU fallback giữa chừng với tile geometry GPU → vỡ mục tiêu 150–350s | R8 R6-1 | HIGH | Preflight free VRAM; batch nhỏ; telemetry sớm; pin `--tile-mb auto` |
| N15 | Resume nhạy free VRAM + sentinel flag đổi → "không resume được" trên máy đa nhiệm | R8 R3-1/R3-2 | MED | Document; fix bằng tile geometry cố định khi có thể |

---

## 4. Dự thảo cập nhật §8

> Khối dưới đây sẵn sàng paste thay toàn bộ mục §8 hiện tại trong `BUILD_PLAN_FROM_SCRATCH.md` (giữ nguyên đánh số mục).

```markdown
## 8. Rủi ro — Risk Register (2026-11-07, v5.1: 32 mục [18] giữ + bổ sung 15 mục mới từ R1–R9/C29–C46)

**Giữ nguyên 32 mục [18] + top-10 v4 (đánh số R01–R32 không đổi). Cập nhật trạng thái:**
- R26 (interpreter/exe drift) — **vẫn mở, độ nhạy tăng**: R9 xác nhận exe hiện tại là 3.10; rebuild 3.13 bị chặn bởi pyinstaller thiếu + `cupy.fft` phụ thuộc cufft bundled trong torch (không ship). Xem R34 mới.
- R27 (NVRTC compile fragility) — **giảm**: PR1 warp kernel đã compile OK (Keys a=−0.75, parity 6.6e-7); probe `_probe_cupy_kernel` giữ.
- R09 (star-less stack) — **giảm một phần**: E25 + recovery temporal/consistency gates đã ship; nhưng star-based ramp (moon rise) chưa được cover (C38 Q1).
- R07/R13 (batch/geometry determinism) — **vẫn mở** liên quan R33 (cache-key free_mb).
- R10/R11 (phantom/chroma blobs) — **vẫn mở** đến khi A/B F50 (Q1–Q4) chạy xong.

**Bổ sung mục mới (R33–R47):**

| # | Rủi ro | Nguồn | Prob/Impact | Xử lý |
|---|---|---|---|---|
| R33 | Adaptive scheduler cache-key `free_mb` volatile → fingerprint churn, cache miss, decision flip; batch/tile từ free-VRAM → checkpoint hash đổi → không resume | C33; R8 R1.2-1/2, R3-1 | med/H | Fix cache-key trước item 9; froze decision per-run; pin batch/tile; require `--tile-mb auto` |
| R34 | Exe rebuild 3.13: pyinstaller thiếu; cufft chờ torch (không ship) → crash rebuild; onnxruntime-gpu không bundle; 3.7GB | R9 | high/H | Cài nvidia-cufft-cu12 + nvidia-* 12.x; chỉ giữ onnxruntime-gpu; prune PySide6 (1.5–1.9GB); smoke exe GPU-FFT bắt buộc; driver ≥570.65 |
| R35 | Port Siril unclip verbatim: dead-code median-blur → ring; rescale global → dim 30–70% | R2 R10/R11; C30 | high/H | Sửa copy-back; `rescale_policy=local`; gate injection-recovery flux ±3%/peak ±5% trước default |
| R36 | Unpurple hue band ăn nhầm sao lam O/B/A (hue 0.60–0.63 ∈ band); có thể tạo artifact mới | R2 §1.1; R5 §1.3 | high/H | Detector Lab chroma-difference (C31); S-gate; starmask candidate-list; opt-in tới khi A/B Q2 pass |
| R37 | SCNR min-form full-strength: cắt 1/3 nền, ăn OIII teal, thiên kiến magenta | R2 §2; R4 §2 | med/H | REJECT min-form; chỉ Max-Mask ≤0.5 + preserve lightness + mask OIII |
| R38 | HSL-preserve H/S từ master = màu nền (master không sao); phải từ raw frames/annulus; nếu không, chroma blobs tăng | R2 §6.4; R1 §5 | high/H | Nguồn H/S = raw frames; mask H/S theo SNR; 4 guard R1 (pre-clamp, NaN, SNR mask, sat guard) |
| R39 | Thresholds chưa được chứng minh: (a) Q7 — 1.134 đã chứng minh exact (E[Xw²]=0.77847) nhưng chưa calibrate trên data thật; (b) Q9 — PC subpixel bias dưới undersampling mới có synthetic (0.0169px), chưa F50 thật; (c) C39 Q7 — trigger coadd 0.10 + 2 supplement; (d) C45/C46 — tilt/curvature/coma + log-odds thresholds TBD | 24_open_questions; C39; C45; C46 | med/H | Lập chiến dịch bằng chứng frames50 (xem G4); không freeze default trước evidence; không fake số |
| R40 | E25 CLI ✅ nhưng GUI thiếu hook (auto-exclusion, dark-optim, PCC phase0) → GUI khác CLI im lặng | C38 §9 | med/M | Wire GUI + provenance logging trước P5/P6; no silent parity claim |
| R41 | Bug B−V/BP−RP (Ballesteros áp nhầm) → Teff sai vài trăm K → cast; thiếu white-ref G2V, extinction, ngưỡng <5/<20 | R7 §0/§5 | med/H | Phase 0 bắt buộc trước item 14: `teff_gspphot`; fallback B−V; gate ΔE2000 ≤3; yêu cầu ảnh linear |
| R42 | Proper coadd chi phí khi bật nhầm: trigger chưa calibrate, FFT 3× opt_wmean; rejection-before-coadd bắt buộc | C39 | med/M | CombineDecision JSON kèm lý do; G10 wall ≤3×; ε-floor warn; E21 subset rõ ràng |
| R43 | `ghs_curve` ≡ modasinh (NOT Payne-GHS) — kỳ vọng sai; Payne-GHS cần HP<1 chống star bloat | C37 | med/M | Thêm `ghs_payne_curve` opt-in; giữ default byte-exact; gate ring SNR/star flux/ΔE≤2 |
| R44 | Deconv Q1–Q6 mở (kernel undersampling, σ CMOS, iteration freeze, per-channel vs YCbCr, cuFFT determinism) | C36 | med/M | Giải Q1/Q3 trước freeze RL-FFT; Q6 trước GPU parity |
| R45 | OOM halving burst → CPU fallback giữa chừng (tile geometry GPU) → vỡ targets 150–350s | R8 R6-1 | high/M | Preflight free VRAM; batch nhỏ; telemetry sớm; pin `--tile-mb auto` (2048) |
| R46 | GraXpert AI: license CC BY-NC-SA 4.0 (non-commercial) + S3/onnxruntime → REJECT in-app; chỉ docs external path | C35 §11.3 | med/M | Không bundle model; nếu tương lai cần AI → hỏi license policy, host riêng, gate vs RBF |
| R47 | Display slice WIP uncommitted (preview/stretch/gui/test_preview) → baseline trôi, mất mốc 974 pass | git status 2026-11-07 | med/M | Commit slice trước khi chạm B4/B5; giữ eye-gate checklist (R12) |

**Watch (không phải risk riêng — đã ghi trong research):** R8 R6-6 (WDDM/jitter — semi-fused band đã giảm); psf_fdr port rẻ nhưng measured no-benefit (chỉ khi cần wall-time); Anscombe VST deferral (chỉ per-frame path); MPP star-free (sau PC restore); E25 Q1 (star-based ramp chưa cover — optional v2).
```

---

## 5. Gap còn lại cần research/code TRƯỚC khi freeze (3–5)

1. **G2 — Chiến dịch A/B F50 (R2 §4) chưa có slot trong plan.** Unclip/unpurple/SCNR/HSL (tail item 16) đều có quyết định lý thuyết + gate "flux ±3%/peak ±5%/ΔE", nhưng bằng chứng thực nghiệm (frames50, ABBA, cùng máy/seed, không song song GPU) chưa được lập lịch ở bất kỳ phase/E-mục nào. → Thêm 1 mục build-order (hoặc phase "evidence campaign" trước freeze tail) chạy R2 §4.1–4.6.
2. **G3 — ΔE2000 utility chưa tồn tại trong repo** (R2 §4.3 grep rỗng). Gate §7 (ΔE ≤2–3/≤5 p95) và Q2 A/B đều phụ thuộc nó. → Code `tests/utils/color_metrics.py` (skimage deltaE_ciede2000 wrapper, fixed patch + mask) trước bất kỳ gate màu nào.
3. **G4 — Thiếu chiến dịch bằng chứng frames50 dùng chung.** Ít nhất 6 mục đang chờ đo trên frames50/M45: tilt curvature/coma thresholds (C45 Q1), simplexy log-odds accept (C46 Q2), HFR_gc vs HFD-flux (C44), E25 M45 `--stats-only` confirm (C38 Q2), dark-optim D1/D2 (C38), C39 Q7/Q4 (trigger calibration + subset variable-seeing). → Tạo 1 "evidence bundle" plan item: chạy frames50 + M45 subset, lưu kết quả JSON, cấp cho mọi threshold freeze.
4. **G6 — P2 registration gate "F50 real" + Q9 subpixel bias chưa có bằng chứng real-data** (PR2 mới có synthetic). Nếu F50 đo được bias floor >0.05px, gate §2.3 phải sửa theo floor đo được (24_open_questions Q9). → Chạy shift-injection F50 trước khi chốt P2 gate.
5. **G7 — Deconv Q1/Q3 mở** (kernel undersampling Seestar FWHM 2–2.5px; iteration freeze 0.002) trước khi freeze RL-FFT default (item 23). → Microbench + synthetic đúng sampling trên 5 frame M45.

---

## 6. Nguồn

- `BUILD_PLAN_FROM_SCRATCH.md` (v5, §0–§11)
- `reports/research_20261107/`: R1–R9, C29–C39, C44–C46, INDEX.md, _coverage_verification.md
- `reports/research_20261106/`: 18_risk_predictions.md (RR 32 mục), 24_open_questions.md (Q7/Q9), 22_validation_standards.md
- git status 2026-11-07 (WIP display slice)
```
