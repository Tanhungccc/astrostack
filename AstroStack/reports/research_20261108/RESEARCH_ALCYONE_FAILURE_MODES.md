# RESEARCH — Alcyone failure modes: hallucination + full taxonomy (2026-11-08)

- Purpose: research wave 3 (theo yêu cầu user: "1 model AI có thể gặp phải như bịa/hallucination và vân vân").
  2 subagent song song (A: hallucination/artifact · B: failure-mode taxonomy đầy đủ).
  Mọi ref verified (arXiv API / Crossref / JMLR); unverifiable được đánh dấu.

---

## 0. Executive summary

1. **Hallucination có định nghĩa hình thức + nền tảng toán học**: feature có cấu
   trúc trong output không được dữ liệu hỗ trợ (null-space component của prior).
   Cohen et al. (arXiv:2405.16475) chứng minh **một phần hallucination là không
   thể tránh khỏi về mặt toán học**: thỏa perceptual quality buộc mapping
   non-identity, uncertainty tối thiểu tăng gấp ≥2×. → Ta không thể chứng minh
   "tuyệt đối không hallucination", mà phải **certify bound** trên cấu trúc thêm vào.
2. **Mô hình failure 2 phía cho Alcyone (regression loss)**: rủi ro chính =
   **suppression bias** (xóa tín hiệu mờ — PAU Rf≈0.36); rủi ro phantom chính =
   **OOD/outlier-driven** (CR-like events — Astro U-net hồi phục CR thành sao),
   không phải hallucination trơn mượt. Battery phải gate cả 2.
3. **Failure-mode taxonomy 12 loại** (underspecification, overfit/memorization,
   catastrophic forgetting, shortcut, OOD, calibration, adversarial/perturbation,
   leakage, optimizer pathology, label/target bias, degeneracy, feature attenuation)
   — mỗi loại có ref verified + symptom trong Alcyone + gate rẻ nhất + mitigation.
4. **Ưu tiên #1 (rẻ nhất × giá trị cao nhất)**: **multi-seed × multi-split
   discipline** — với 50 frame thật, rủi ro lớn nhất là "pass 1 seed/split may
   mắn" chứ không phải "model sai trung bình". Báo cáo mọi gate dưới dạng
   median ± spread ≥5 seeds.
5. **Metric mới**: HFF (hallucinated flux fraction) = 0.0 hard trên ≥100
   empty-sky stamps; rule-of-three → ≤3% phantom/stamp @95% CL.

---

## 1. (A) Hallucination & artifact

### 1.1 Định nghĩa + taxonomy
- Formal: spatially coherent feature trong ŷ mà support trong measurement y không
  phân biệt được với noise — đến từ learned prior, không từ data
  (Tivnan 2407.12780; Kim 2512.03345). Bhadra (2012.00646): decompose estimate =
  generalized measurement + null-space component; null-space = hallucination map.
- Cohen (2405.16475): perceptual quality → non-identity mapping → uncertainty tối
  thiểu tăng ≥2× — **một phần hallucination cố hữu**.
- 7 lớp artifact: (1) phantom/spurious point sources (Astro U-net CR-as-star),
  (2) texture injection (granulation-like trên sky phẳng), (3) ringing/overshoot
  (Real-ESRGAN), (4) frequency artifacts (grid/checkerboard từ strided conv/tiling),
  (5) pseudo-deconvolution/PSF narrowing (cấm khi không có PSF model),
  (6) super-resolution fiction (chỉ hợp lệ cho SR, không cho denoise),
  (7) repeated-inference/tiling non-reproducible.
- Phân biệt: noise amplification (residual uncorrelated zero-mean) vs blur (residual
  anticorrelated với truth) vs bias (component tồn tại nhưng bị scale — PAU) vs
  hallucination (component mới). Model có thể vừa bias vừa mode-collapsed (PAU N2V).

### 1.2 Causes (xếp hạng cho pipeline ta)
1. Ill-posedness + prior over-commitment (inherent).
2. Sim-to-real / noise-model gap → prior dominates ở đúng vùng likelihood sai (HalluGen
   sFRC: OOD nâng mạnh hallucination; Astro U-net CR failure).
3. Loss weighting: L1/L2 dập hallucination nhưng mua blur/bias (PAU); perceptual/
   adversarial mời texture injection. Alcyone L1/L2 → bias-risk-dominated.
4. Capacity/data ratio: 1.1M trên 50 frame thật = near-overfit; prior memorize
   pattern training (BIGPrior).
5. Architecture RF: quá lớn/aggressive downsampling → fabricate extended faint; U-Net
   bottleneck = prior bottleneck.
6. Tiling: seam + boundary priors.
7. Post-processing stretch: khuếch đại residual nhỏ thành "sources" — ảnh stretch
   đẹp KHÔNG là bằng chứng.
8. Repeated inference: snowball (Antun: instability, more data → worse).

### 1.3 Detection battery (A)
| Test | Method | Pass |
|---|---|---|
| Faint-flux injection recovery | inject PSF 8–40 ADU; aperture-flux Rf | median Rf ≥0.90 @≥8 ADU; scatter ≤15% |
| 0-phantom hard-negative | detect trong empty-sky stamps (no truth) | 0 detections ≥4σ; purity ≥0.99 |
| Null/constant-field | zero/constant/pure-noise | output trong 3σ_sky; không coherent structure |
| Cross-frame consistency | split odd/even rows → denoise → match catalog | ≥95% positional/flux agreement |
| Residual whiteness + scale | autocorr + band-limited S/N; sFRC | autocorr(lag≥2) ≤0.05; no band excess >2σ |
| Background σ/bias | sky mean, σ pre/post | Δμ ≤0.05σ; σ_out ∈[0.5,0.85]×σ_in |
| PSF conformance | output FWHM vs input PSF | ±5%; không narrow spikes |
| Number-count/magnitude sanity | differential counts in/out | không artificial faint-end upturn |
| Occlusion/attribution | occlude patches → output features có input support? | 0 feature thiếu support |

### 1.4 Alcyone-specific
- **HFF = 0.0 (hard)** trên ≥100 empty-sky stamps (rule-of-three → ≤3% @95% CL).
- Validation-time (ONNX frozen, tile config cố định): toàn bộ battery.
- Inference-time (rẻ): outlier flagging (flux/σ z-score ngoài envelope → refuse hoặc
  tag), per-tile variance sanity, per-tile residual energy monitor.
- **Gap so với plan cũ**: (1) whiteness *scale* audit; (2) matched completeness/purity
  cùng 1 catalog; (3) cross-frame split-consistency; (4) OOD/outlier probes (saturated,
  CR remnants); (5) per-region attribution (bright-core/halo/sky); (6) tiled-border
  tests; (7) **stretch-amplification gate** (clean-looking display ≠ evidence).

---

## 2. (B) Failure-mode taxonomy (12 loại)

| # | Mode | Ref verified | Symptom Alcyone | Gate rẻ nhất | Mitigation |
|---|---|---|---|---|---|
| 1 | Underspecification/Rashomon | D'Amour 2011.03395; Breiman 2001 (DOI 10.1214/ss/1009213726) | 1 run pass, run khác fail; metrics = lottery | **≥5 seeds × ≥3 splits; median±std mọi gate** | ensemble/checkpoint-averaging; chọn theo holdout, không train loss |
| 2 | Overfit/memorization | Zhang 1611.03530 | memorize noise texture 50 frames; collapse trên unseen | train/val injection gap; whiteness val; 0-phantom val | pretrain mạnh + fine-tune nhẹ (low LR, early stop); weight decay |
| 3 | Catastrophic forgetting/drift | Goodfellow 1312.6211; Dohare 2306.13812; Kumar 2202.10054 | sau fine-tune, mất kỹ năng pretrain (Poisson/PSF) | **golden-vector suite trước/sau mỗi stage**; canary; PSF | LP-FT warm-start; freeze block đầu; LoRA delta (Biderman 2405.09673) |
| 4 | Shortcut/texture bias | Geirhos 1811.12231/2004.07780 | exploit Moffat core shape thay vì photon noise thật | injection 8ADU sparse; ring SNR; cross-field val | noise-mix realistic; OOD suite; không để sky-only dominate loss |
| 5 | OOD/shift | Gulrajani 2007.01434; Wild-Time 2211.14238; SHIFT 2206.08367; AstroSURE 2604.16793 | synthetic overfit; real khác PSF/CFA/nonlinearity | OOD suite; leave-one-field-out; M45-vs-NGC7293 | fine-tune real; noise augmentation; per-instrument adapter |
| 6 | Calibration/confidence | Guo 1706.04599; Kuleshov 1807.00263; Kendall&Gal 1703.04977 | không thể "không chắc" — lỗi không được flag | heteroscedastic variance head; PIT/CRPS | quantile calibration; abstention dưới floor; σ trong sidecar |
| 7 | Adversarial/perturbation | Antun 1902.05300 | Δinput 0.1–1 ADU → artifact nặng; faint biến mất | **perturbation test (Antun-style)** | Lipschitz-ish regularization; test shift/rotation |
| 8 | Leakage/augmentation | Kapoor 2207.07048; Kaufman 2011 (DOI 10.1145/2020408.2020476) | frame lẫn train/val; augment flip/rot dính split | frame-level disjointness; leakage audit | tách bộ file FITS; không augment qua boundary; provenance hash |
| 9 | Optimizer pathology | Pascanu 1211.5063; Dohare 2306.13812 | plateau/gradient spike/mất plasticity | loss/LR/grad-norm curves; early-NaN abort | grad clip; LR schedule; restart best; reinit dead units |
| 10 | Label/target bias | Frénay 2014 (DOI 10.1109/TNNLS.2013.2292894); Lima S-PLUS 2110.13901; Mitra 2011.08206 | flux mờ bị attenuate; color terms lệch ΔE2000 | **amplitude-response curve (flux vs recovered)**; ΔE2000; PAU σ₆₈ | bias-correct per-brightness bin; loss weighting faint; báo bias |
| 11 | Degeneracy/trivial | Vincent 2010 (JMLR 11:3371); Ulyanov 1711.10925 | identity (output≈input) hoặc constant/smoothed | 0-phantom; injection; canary; whiteness | corrupt input; zero-signal frames; penalize identity |
| 12 | Feature attenuation | Rahaman 1806.08734; Dohare 2306.13812 | high-frequency (PSF wing, faint compact) bị attenuate; spectral bias | **power-spectrum slope check**; PSF; ring SNR | frequency-aware loss; residual learning; activation sparsity |

**Đánh giá**: các gate hiện có ĐÃ che: 2, 4 (một phần), 5, 10, 11, NaN/ONNX/determinism.
**Mới cần thêm (xếp theo likelihood×impact)**: 1 (seed/split), 3 (golden-vector regression),
7 (perturbation), 10 (amplitude-response), 6 (calibration), 8 (leakage audit),
12 (power-spectrum), + production drift monitoring.

---

## 3. Evaluation pitfalls — seed/split (A2 quan trọng nhất)

- Multi-seed bắt buộc (D'Amour: training-domain performance under-determines deployment).
- No single split: leave-one-field-out + 1 field held-out vĩnh viễn (M45); synthetic
  pretrain split disjoint với fine-tune split (frame-level, không file-level).
- Model selection trên validation, không train; không tunning trên holdout.
- Minimum robustness reporting: (1) bias curve (recovered vs true flux) theo brightness
  bins; (2) per-object/color ΔE2000; (3) detection completeness/purity; (4) stability/
  perturbation report; (5) residual diagnostics trên validation; (6) seed/split variance.

## 4. Production drift monitoring (inference)

Anchor: Breck 2017 ML Test Score (DOI 10.1109/BigData.2017.8258038); Gama 2014 concept
drift (DOI 10.1145/2523813.2523822); Wild-Time 2211.14238.
- Input drift: sky level, background σ, median counts, FWHM, bad-pixel fraction,
  gain/bias header, temperature.
- Output drift: residual whiteness, bg residual σ, per-tile variance map, clipping freq.
- Canaries log mỗi run + alarm ngoài training-time tolerance; EWMA + thresholds set từ
  validation spread; human review trước promotion.

---

## 5. References (verified)

Hallucination: Hallucination Index 2407.12780 · Kim/HalluGen+SHAFE 2512.03345 ·
sFRC 2603.04673 · Cohen info-theoretic 2405.16475 · Bhadra tomographic 2012.00646 ·
BIGPrior 2011.01406 · Local Diffusion 2404.05980 · GSR mitigation 2507.14367 ·
VHA 2610.25770 · multimodal survey 2405.09589 · SRGAN 1609.04802 · Real-ESRGAN
2107.10833 · Blau&Michaeli 1711.06077 · Antun 1902.05300 · Astro U-net 2011.07002 ·
PAU 2611.05447 · PSF deconv NN 2210.01666 · deconv AE 2310.19605 · aperture photometry
deconvolved 2611.01670 · spurious VLA 2610.02028.
Taxonomy: D'Amour 2011.03395 · Breiman 2001 (DOI 10.1214/ss/1009213726) · Zhang
1611.03530 · Goodfellow 1312.6211 · Dohare 2306.13812 · Kumar 2202.10054 · Biderman
2405.09673 · Geirhos 1811.12231/2004.07780 · Gulrajani 2007.01434 · Wild-Time
2211.14238 · SHIFT 2206.08367 · Guo 1706.04599 · Kuleshov 1807.00263 · Kendall&Gal
1703.04977 · Kapoor 2207.07048 · Kaufman (DOI 10.1145/2020408.2020476) · Pascanu
1211.5063 · Frénay (DOI 10.1109/TNNLS.2013.2292894) · Lima S-PLUS 2110.13901 · Mitra
2011.08206 · Vincent 2010 (JMLR) · Ulyanov 1711.10925 · Rahaman 1806.08734 · Breck
2017 (DOI 10.1109/BigData.2017.8258038) · Gama 2014 (DOI 10.1145/2523813.2523822) ·
AstroSURE 2604.16793. Breck 2019 "Data Validation" [UNVERIFIED] — không load-bearing.

---

## 6. Hệ quả lên card 56 (rev 3)

1. **Bắt buộc mới**: seed/split discipline (≥5 seeds × ≥3 splits, median±std), golden-vector
   regression gate trước/sau mỗi stage, perturbation stability test, amplitude-response
   bias curve, leakage audit (frame-disjointness), power-spectrum check, production drift
   sidecar.
2. **Metric chốt**: HFF = 0.0 hard; median Rf∈[0.95,1.05] + faint-tail; σ₆₈ ≤ baseline
   N2V; 0-phantom ≥4σ; PSF ±5%; whiteness autocorr ≤0.05.
3. **Cấm**: clean-looking display làm bằng chứng (stretch-amplification gate).
4. **Thứ tự**: harness + seed/split scaffolding build TRƯỚC train (cùng wave với
   silent-bug must-have).
