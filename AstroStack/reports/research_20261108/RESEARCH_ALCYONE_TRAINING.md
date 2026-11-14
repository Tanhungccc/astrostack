# RESEARCH — Alcyone training: methods + anomalous-signal handling (2026-11-08)

- Purpose: research wave mở cho **Option 2 AI** (Alcyone U-Net 4 tầng 24/48/96/192,
  recipe PAU, teacher SwinIR-M 30.5M) — mọi số đều có nguồn đã verify.
- Produced by: 2 subagent song song (A: training methods · B: anomalous signals)
  + spot-check abstract qua arXiv MCP (4/4 trùng khớp).
- Predecessor: `55_research_card_n2v_master_denoise.md` (rev 2, dual-mode) +
  `denoise_bigresearch/SYNTHESIS.md`.

---

## 0. Executive summary

1. **Recipe PAU của ta được xác nhận độc lập**: bài PAU Survey
   (arXiv:2611.05447, đăng 2026-11-03) — đúng 1 tuần trước ngày research — chốt
   đúng thiết kế ta đã chọn: bounded-output layer + LoRA fine-tune + 2 flux-aware
   loss, NHẤN MẠNH "đánh giá bằng photometric diagnostics, không phải
   image-quality metrics". Số đo họ đạt: σ₆₈ repeated-exposure flux-difference
   0.529 (−47% scatter), median flux ratio ≈1.
2. **Blind-spot/PN2V KHÔNG phù hợp làm primary** cho master đã stack (noise
   tương quan vì stacking/drizzle). N2N inter-frame pairs (từ dither stack) là
   auxiliary target hợp lệ (tiền lệ deepCR/ASTERIS). ASTERIS (arXiv:2602.17205)
   chứng minh self-supervised spatiotemporal +1.0 mag @ 90% completeness, giữ PSF
   + photometry — mục tiêu dài hạn đáng tham khảo.
3. **AstroSURE** (arXiv:2604.16793): transfer chéo instrument (HST→CFHT) là
   failure mode chính → phải khớp noise model sensor đích (gain 19.42 ADU/e-,
   bias ~1018, read-noise 0, Moffat PSF) ngay từ synthetic pretrain.
4. **Anomaly handling = mask + hard-negative injection**, không dạy model "sửa"
   artifact: CR/hot-pixel (astroscrappy/dfcosmic, deepCR/Cosmic-CoNN),
   streak/transient (persistence vs robust coadd — Desai 2016),
   star-suppression Seestar (không có literature — guard bằng empirical
   characterization + giữ riêng khỏi training denoise).
5. **Budget train thực tế**: ~2M-param U-Net trên RTX 5060 → 30–50k iters ≈
   1–2h wall (autocast bf16, Adam 1e-4–3e-4 cosine, batch 16–32 @128²);
   10k = rough model.

---

## 1. (A) Training methods — digest

### 1.1 Supervised vs self-supervised
| Phương pháp | Nguyên lý | Yêu cầu / Cạm bẫy |
|---|---|---|
| **Noise2Noise** (arXiv:1803.04189) | học từ cặp noisy `(x₁,x₂)` cùng scene; hội tụ về target sạch nếu noise zero-mean + độc lập | dither stack cho cặp miễn phí; bias khi noise nonzero-mean/tương quan/cặp bị mean-stack (đã chứng minh trên dữ liệu thiên văn: PAU) |
| **Noise2Void/Noise2Self/Noise2Same** (1811.10980 / 1901.11365 / 2010.11971) | blind-spot, J-invariance | cần noise independence pixel-wise — VI PHẠM bởi PSF-convolved Poisson + debayer + resampling (stack/drizzle) |
| **Neighbor2Neighbor** (2101.02824) | sub-neighborhood sampling relaxes independence | vẫn suy giảm khi tương quan mạnh |
| **AP-BSN** (2203.11799) — + TM-BSN (2604.04484) | asymmetric pixel-shuffle decorrelate noise trước blind-spot | xây cho real-world correlated noise |
| **Supervised synthetic pairs** | forward model khớp sensor → không bias | sim-to-real gap (AstroSURE) |

### 1.2 Astronomy-specific deep denoising (verified)
- **Astro U-net** (Vojtekova 2020, arXiv:2011.07002): U-Net trên HST WFC3/UVIS;
  hồi phục 95.9% sao, lỗi flux trung bình 2.26%, SNR out/in 1.63×. Không public release.
- **deepCR** (Zhang & Bloom, arXiv:1907.09500): U-Net 2-stage (mask + inpainting),
  HST ACS/WFC; ~100% CR @ 0.5% FPR, inpainting tốt hơn LACosmic 2.5–20×.
  **Code + weights public**: `github.com/kmzzhang/DeepCR` (verified). Labels từ
  median aligned HST exposures (astrodrizzle) — chuẩn N2N-style stack-as-clean.
- **Cosmic-CoNN** (Xu 2021/2023, arXiv:2106.14922): framework CR + dataset
  (4500+ LCO images, 23 instruments, Zenodo) + weights.
  **Verified**: `github.com/cy-xu/cosmic-conn` (PyTorch, GPL-3.0).
  Attention-augmented: arXiv:2207.10411.
- **Radio DAE** (Gheller & Vazza 2021, arXiv:2110.08618): faint diffuse cosmic-web,
  SKA-like synthetic.
- **ASTERIS** (Guo 2026, arXiv:2602.17205): transformer self-supervised spatiotemporal
  multi-exposure; +1.0 mag @ 90% completeness/purity, giữ PSF + photometry;
  validate JWST/Subaru (3× more z>9 candidates). Model lớn — tham khảo cho
  mục tiêu dài hạn, không phải budget hiện tại.
- **PAU** (Chen 2026, arXiv:2611.05447): N2V + bounded-output + LoRA + flux-aware loss
  — nguồn trực tiếp của recipe ta (xem §1.4).
- **BGRem** (Nicolaas 2025, arXiv:2510.04718): diffusion bg-noise removal —
  nặng hơn budget.
- **Self2Self-style** (arXiv:2502.16807): single-image + control lỗi định lượng.

### 1.3 Synthetic training-data generation
- **Real-ESRGAN** (arXiv:2107.10833): high-order degradation synthesis on-the-fly
  (blur→noise→resize→JPEG) — generic recipe, transferable thành
  "Moffat PSF + Poisson+Gaussian với gain/bias đo thật".
- **PAU**: real PAUS + PAUS-like simulated (synthetic + real mixed) — khớp plan
  synthetic-pretrain → real-fine-tune.
- **Noise2Astro** (arXiv:2209.07071, verified): N2N trên simulated; hồi phục flux
  98.13% (Poisson) / 96.45% (Gaussian, profile trơn).
- **deepCR**: labels từ median các exposure đã align (astrodrizzle); augmentation
  by overlaying CR masks từ stamp khác.
- Nền tảng coaddition: Lauer 1998 drizzling (astro-ph/9810394), Zackay & Ofek 2015
  optimal coaddition (arXiv:1512.06872); Moffat PSF là chuẩn từ Moffat 1969
  (PASP 81, 496 — classic, không arXiv-verified); PSF-aware restoration training:
  Jia 2023 (arXiv:2311.00186).

### 1.4 Loss functions (điểm chốt)
- L2/MSE vs L1/Charbonnier: deepCR so sánh noise-weighted L1 vs MSE → chọn MSE
  vì ổn định (quote verified). Charbonnier/Huber/Cauchy đều là special case của
  **Barron adaptive robust loss** (arXiv:1701.03077) — auto-tune robustness.
- Robust loss với outlier (CR/hot-pixel): transformed trimmed loss + variation reg
  (arXiv:2308.02293), quantile gradient filtering (arXiv:2609.13040). **Nhưng**:
  không paper astro nào validate trimmed loss cho denoising — CR nên xử lí
  upstream bằng mask/detection (deepCR/Cosmic-CoNN), không đẩy vào denoiser.
  Với master đã stack (CR đã lo ở per-frame) → ít ảnh hưởng.
- **Flux-preserving loss**: PAU là validation trực tiếp duy nhất — 2 flux-aware
  loss terms + bounded-output → phục hồi flux scale, giảm σ₆₈ = 0.529 (−47%).
  Kết luận của họ: **đánh giá photometric, không chỉ image-quality metrics**.

### 1.5 Teacher distillation → small U-Net
- Hinton KD (arXiv:1503.02531): soft targets; với regression/denoising = teacher
  outputs trên cùng input, temperature chỉ quan trọng cho classification logits.
- Bằng chứng KD giúp small denoiser: Feature-Align (arXiv:2103.01524),
  MDRN (arXiv:2204.13873), LiteKD-Net (arXiv:2608.05739).
- Recipe thực tế: **output-space distillation trước** (L1/L2 vs teacher output,
  λ ≈ 0.5–1.0), feature distillation optional thêm sau; student 2M từ teacher
  30.5M → output-space là bước rẻ + ổn định.

### 1.6 Augmentation + normalization cho FITS
- **Butterworth & Spindler 2026** (arXiv:2604.24862) — study astro duy nhất:
  augmentation giúp nhưng bão hòa theo dataset size; augmentation đơn giản là đủ;
  phức tạp tốn thời gian không lợi ích đều.
- AstroSURE: normalize theo statistics sensor đích (domain similarity quyết định).
- Practice chuẩn (không paper-verified): per-crop robust scaling (percentile
  min/max hoặc median±k·MAD) thay vì global; flip/rot90; intensity jitter nhỏ
  khớp gain; giữ linear ADU sau trừ bias.

### 1.7 Practical budget (RTX 5060, 16 GB)
- 2M-param U-Net: autocast bf16/fp16, Adam lr 1e-4–3e-4 cosine decay,
  batch 16–32 @ 128² crops (hoặc 4×64²/step).
- **~30–50k iters ≈ 1–2h wall** = kết quả tốt; 10k = rough model.
- Deterministic seeding, gradient clipping, monotonic validation.
- Validation metric: harness recovery @8 ADU + flux-ratio diagnosis (PAU-style) +
  star-catalog cross-match — **cấm PSNR/SSIM đơn thuần** (chúng thưởng smoothing).

---

## 2. (B) Anomalous signals — digest

### 2.1 Cosmic-ray detection/removal
- Classic: L.A.Cosmic (van Dokkum 2001, PASP 113, 1420; astro-ph/0108003),
  tiền thân linear-filter (Rhoads 2000, astro-ph/0002041),
  CRBLASTER (Mighell 2010; benchmark: Mighell 2011, DOI 10.2514/6.2011-1448, verified),
  **Astro-SCRAPPY** (McCully 2018, `github.com/astropy/astroscrappy`, Zenodo
  10.5281/zenodo.1482018 — verified), dfcosmic (Rhea 2026, arXiv:2602.17938);
  benchmark: Farage & Pimbblet 2005 (astro-ph/0506476).
- DL: **DeepCR** (1907.09500, code/weights public), **Cosmic-CoNN**
  (2106.14922, dataset + weights public).
- Integration: CR removal per-frame TRƯỚC stacking, mask mang theo → vùng đó
  không bao giờ học.

### 2.2 Satellite/airplane trail + transient
- **Canonical pattern**: coadd sâu artifact-free (robust) → flag deviation từng
  exposure — Desai et al. 2016 "Detection and Removal of Artifacts"
  (arXiv:1601.07182). **Persistence = discriminator** cho "knot phantom in few
  frames"; robust stacking (sigma-clipped) loại transient tự động.
- DL trail detectors: DeepStreaks (Duev 2019, arXiv:1904.05920 — ZTF CNN),
  U-Net+Hough (Stoppa 2024, arXiv:2407.19461), U-Net+line-segment
  (arXiv:2509.16771), modified Radon HST (arXiv:2602.17816),
  **STARLINC** (arXiv:2608.29145 — inter-frame correlation, đúng ý tưởng "knot burst"),
  smart-telescope streaks (Parisot & Jaziri 2025, arXiv:2510.17540 — gần nhất
  với Seestar-class). Trail datasets thưa: StreakMind (arXiv:2605.03429),
  DECam archival (arXiv:2603.10790).

### 2.3 Hot pixels / bad columns
- Chuẩn: dark-frame subtraction + static bad-pixel mask + interpolation từ hàng xóm;
  HST/JWST dùng DQ masks. Star-vs-hot-pixel discrimination theo profile shape:
  Hroch 2000 (astro-ph/0002435); dark-current modeling: Forcina & Carbone 2017
  (arXiv:1711.06502); radiation damage: astro-ph/1303.1437.
- **Với training**: bad pixels → (a) weight 0 trong loss (không học tái tạo),
  (b) loại khỏi blind-spot sampling (hot pixel vi phạm noise-independence, trông
  như point source).

### 2.4 Tách tín hiệu mờ thật vs noise tương quan/artifact
- (a) significance/σ detection với ngưỡng trên local background;
- (b) **matched filtering với PSF** — tối ưu lý thuyết cho point sources;
  streak matched-filter theory: Nir, Zackay & Ofek 2018 (arXiv:1806.04204 — cả
  streaks, diffraction spikes, line-like CR);
- (c) **FDR control**: Miller 2001 (astro-ph/0107034); ứng dụng CMB point sources:
  arXiv:1902.06636;
- (d) multi-frame persistence qua coadds + difference imaging: Alard & Lupton 1998
  (astro-ph/9712287);
- (e) wavelet scales: (cho a-trous denoise/source separation) Beckouche, Starck &
  Fadili 2013 (arXiv:1304.3573).
- → Translate sang labels/masks: point-like detector significance > threshold +
  PSF-consistency → star mask; deviation vs multi-frame median → anomaly mask;
  inverse-variance (noise-model) → training weight map. Star–galaxy classifiers:
  Kim & Brunner 2016 (arXiv:1608.04369), AutoSourceID-Classifier (arXiv:2307.14456).

### 2.5 Training-data curation
- (a) real HST + synthetic noise pairs: Astro U-net (2011.07002);
- (b) simulated + self-supervised: Noise2Astro (2209.07071);
- (c) flux-preserving self-supervised real survey: PAU (2611.05447).
- **Datasets dùng được**: MAST HST/JWST calibrated (archive.stsci.edu),
  **SDSS Stripe 82 coadds — 275 deg² repeated imaging, khớp chính xác nhu cầu
  noisy/clean pairs** (Annis 2011, arXiv:1111.6619; IAC legacy: Fliri & Trujillo
  2016, arXiv:1603.04474), HSC-SSP public (hsc-release.mtk.nao.ac.jp),
  **GalSim** cho synthetic photorealistic fields (arXiv:1407.7676).
- Hard negatives: trails/CRs/ghosts/spikes qua coadd-vs-single-frame discrepancy
  (Desai 2016). Label noise: chỉ tin robust coadds trong vùng clean + masked;
  giữ per-pixel weight maps.

### 2.6 On-device AI artifacts (Seestar star suppression)
- **Literature gần như không có** — nói rõ. Gần nhất: streak detection trong
  smart-telescope (2510.17540, ngầm thừa nhận xử lí on-device); community guide
  (trent-pr1ntf/SeeStar-Processing-Guide) khuyên bypass app processing.
- Guard bắt buộc empirical: characterize trên dữ liệu ta (sao có trong median
  stack nhưng thiếu trong single frames → suppression candidate); xem như anomaly
  class; giữ held-out "recovery" set RIÊNG khỏi training denoise.

### 2.7 Chiến lược mask/curation cho Alcyone (khuyến nghị B)
- **Mask trong loss (weight = 0)**: CR/hot-pixel/bad-column masks, trail/phantom
  knots (multi-frame persistence), vignetting rim, star-suppression artifact,
  saturated pixels. **Giữ star mask active** (sao là signal; weight thấp cho
  single-frame-only stars — có thể artifact).
- **Giữ trong training**: faint stars thật (persistent qua frames) + nebula;
  mọi signal persistent + PSF-consistent.
- **Inject cho robustness**: synthetic CR (L.A.Cosmic-like shapes), hot pixels,
  streaks góc/vị trí ngẫu nhiên, rim vignetting, per-frame star knock-outs (mô
  phỏng suppression) — mỗi cái kèm ground-truth mask → injection-recovery thành
  acceptance metric.
- **Validate**: mở rộng `scripts/inject_recover_ring.py` cho mọi denoiser mode:
  faint-flux recovery ≥0.90 @8 ADU, ring SNR ≥0.931 scoreboard, canary flux ratio
  0.8–1.2, background σ tăng ≤10%, hot-pixel không tăng, **0-phantom audit**
  (không hallucination), + PAU-style photometric flux diagnostics.
- **Never train denoiser để sửa Seestar suppression** — mask như anomaly; muốn
  recovery thì làm task riêng, có label tường minh.

---

## 3. References verified (spot-check arXiv abstract: 4/4 khớp)

### TOP-10 (A) training methods
1. PAU Survey — Chen et al. 2026, arXiv:2611.05447 (checked ✓ 2026-11-03)
2. ASTERIS — Guo et al. 2026, arXiv:2602.17205 (checked ✓)
3. AstroSURE — Vaheb et al. 2026, arXiv:2604.16793 (checked ✓)
4. Astro U-net — Vojtekova et al. 2020, arXiv:2011.07002
5. Noise2Astro — Zhang et al. 2022, arXiv:2209.07071 (checked ✓)
6. deepCR — Zhang & Bloom 2020, arXiv:1907.09500
7. Cosmic-CoNN — Xu et al. 2021/2023, arXiv:2106.14922
8. Noise2Noise — Lehtinen et al. 2018, arXiv:1803.04189
9. Noise2Void — Krull et al. 2019, arXiv:1811.10980
10. AP-BSN — Lee et al. 2022, arXiv:2203.11799

### TOP-10 (B) anomalous signals
1. deepCR — arXiv:1907.09500 (DL CR baseline)
2. L.A.Cosmic — van Dokkum 2001, astro-ph/0108003
3. Astro-SCRAPPY — McCully 2018, Zenodo 10.5281/zenodo.1482018
4. Artifact detection/removal — Desai et al. 2016, arXiv:1601.07182
5. PAU Survey — arXiv:2611.05447 (flux-preserving recipe)
6. Astro U-net — arXiv:2011.07002 (star-recovery methodology)
7. Noise2Astro — arXiv:2209.07071
8. DeepStreaks — Duev et al. 2019, arXiv:1904.05920
9. Streak matched-filter — Nir, Zackay & Ofek 2018, arXiv:1806.04204
10. FDR — Miller et al. 2001, astro-ph/0107034

### Khác (inline): Noise2Self 1901.11365 · Neighbor2Neighbor 2101.02824 ·
Barron robust loss 1701.03077 · Hinton KD 1503.02531 · Real-ESRGAN 2107.10833 ·
BGRem 2510.04718 · radio DAE 2110.08618 · augmentation study 2604.24862 ·
Stoppa 2407.19461 · STARLINC 2608.29145 · Alard & Lupton astro-ph/9712287 ·
Stripe 82 1111.6619 / 1603.04474 · GalSim 1407.7676 · Moffat 1969 (classic)

---

## 4. Implications cho Alcyone (tổng hợp A+B)

1. **Recipe hiện tại được external-validate** (PAU = tiền lệ trực tiếp):
   bounded-output ELU(α=0.1) + LoRA fine-tune + aperture-flux losses. Thay
   placeholder `flux_weight=0.3` bằng grid đo thật; thêm **σ₆₈ repeated-exposure
   flux-difference** làm validation metric thứ cấp (bên cạnh gate 8 ADU).
2. **Synthetic pretrain phải khớp domain**: noise với gain 19.42 ADU/e-,
   bias ~1018, read-noise 0, Moffat PSF, intensity jitter (AstroSURE: failure
   mode = cross-instrument transfer). Sau đó real fine-tune NGC7293 + M45.
3. **Self-supervised**: N2N stacking pairs là auxiliary target hợp lệ (deepCR,
   ASTERIS); blind-spot/PN2V không phải primary (noise tương quan).
4. **Loss stack**: L1/Charbonnier baseline + aperture-flux term + bounded output;
   không cần trimmed/Huber nếu CR được xử lí upstream (sẽ vậy).
5. **Distillation**: bắt đầu output-space (λ≈0.5–1.0); thêm feature distillation
   chỉ khi student kém ở fixed budget.
6. **Anomaly trong training**: anomaly triple masks (CR/hot-pixel,
   streak/transient, star-suppression) → loss weight map (0 cho anomaly);
   hard-negative injection kèm GT masks; không bao giờ dạy model "sửa" suppression.
7. **Validate**: mở rộng inject_recover_ring + 0-phantom audit + PAU-style
   photometric diagnostics — không PSNR/SSIM.

---

## 5. Open questions (đưa vào card 56)

| # | Hỏi | Bằng chứng cần |
|---|---|---|
| Q1 | Grid `flux_weight` + dạng aperture-flux loss — chọn theo PAU σ₆₈ hay đo direct? | injection-recovery trên F50 thật |
| Q2 | Teacher SwinIR-M → student 2M: output-space λ nào (0.5/1.0/1.5) đo thật? | distillation A/B |
| Q3 | Synthetic pretrain: GalSim vs in-house Moffat+Poisson (cần bao nhiêu trường mô phỏng)? | sim-to-real probe |
| Q4 | Có dùng N2N pairs từ 50× NGC7293 + M45 làm auxiliary target song song? | A/B |
| Q5 | Stage-0 N2V fixes (mono/2D crash, onnxruntime_gpu, silent death) — làm trước khi build Alcyone? | audit hiện trạng n2v.py |
