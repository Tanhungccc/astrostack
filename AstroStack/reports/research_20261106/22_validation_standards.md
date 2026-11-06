# 22 — Validation Standards: measurable acceptance gates for every pipeline step

**Date:** 2026-11-06 · **Author:** research agent · **Runtime:** `py -3.13`
**Purpose:** every pipeline stage gets an objective "hợp lệ" verdict — numeric + visual —
with measured baseline targets (from this repo's gate docs), a validator-validation
protocol, and verdict rules. Read-only research; no code changed.

**Sources:** docs/13–18 gate reports (slice 1–7 measured results), docs/08_PROGRESS.md,
reports/acceptance_825/{RING_SNR_BASELINE, STACKER_SNR_CURVE, RESEARCH_FAINT_SIGNAL,
RESEARCH_CLEANING_PROTECTION, STAR_RECOVERY_TEMPORAL_GATES, OPS_BASELINE}.md,
BUILD_PLAN_FROM_SCRATCH.md (v4, E1–E25), reports/research_20261106/14_perception_stretch.md,
scripts/inject_recover_ring.py, reports/acceptance_825/qa_metrics.py.

---

## 0. Conventions

- **Severity:** `block` = pipeline stops / commit refused, with reason; `warn` = telemetry
  flag, auto-tune may adjust; `inform` = report-only.
- **Where it runs:** `ut` = pytest module (fast, synthetic-determined); `ci` = CI gate
  (none exists in-repo — `.github/workflows/` absent; proposed below); `rt` = runtime
  telemetry (flight recorder JSONL, `scripts/telemetry_monitor.py`); `vg` = visual gate
  (eye-gate crop PNG, passes on human sign-off).
- **Targets are project-measured baselines** (gate result in parentheses) unless marked
  "theory" / "user".
- **Metric families:** all numeric gates must be computable from FITS arrays + truth
  tables; no wall-clock inside a committed gate except cost gates.

---

## 1. Per-stage validation table

### 1.1 Calibration (bias/dark/flat, master provenance)

| Metric | Formula/definition | Input data | Target/tolerance (reasoning) | Severity | Runs |
|---|---|---|---|---|---|
| Dark/flat correctness | calibrated = (light − bias − dark_scaled) / flat_norm; residual vs analytic truth | synth bias/dark/flat + light (tests/synth/frames.py) | sky ±2% RMS; gradient restored: L/R sky ratio 1.0002 vs raw 0.6973 (measured; analytic 0.698) | block | ut |
| CFA plane balance after flat | R/G/B sky plane medians after flat-divide | synth GRBG flat chain | spread ≤ 1 ADU (measured 0.55 ADU) | block | ut |
| Provenance | header BIASCOR/DARKCOR/FLATCOR/NSTACK/STACKMTH reflect actual masters + params | output FITS header | exact-match header keys (measured PASS) | warn | ut |
| Master determinism | sha256 of two identical runs | same inputs | byte-identical | warn | ut |
| Noise-model fidelity | gain/bias from photon-transfer (30 frames): gain 19.4183 e-/ADU, bias 1018.3 | flat-pair series | reported; used downstream — ratio inside ±2% | inform | rt |

### 1.2 Cosmetic / cosmic-ray (CR)

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| CR removal rate | injected CR pixels flagged/removed per frame | injection-recovery CR fixture (ε=5σ, CR≥97% [cleaning research]) | ≥ 97% removed; residuals ≤ 4σ_final per speck, mean ≤ 0.5σ_final (measured max 2.61, mean 0.151) | block | ut |
| False-positive rate | clean pixels flagged hot/CR | clean noise frames | ≤ 0.30%/sample, Gaussian ±3σ floor 0.27% (measured CPU 0.1108%; CUDA batch=8 inflates 3.42%/sample = 12.7× theory → warn) | warn | ut+rt |
| Star protection | star flux lost to cosmetic patch | canary faint stars | flux preserved ≥ 99% (measured 16/16, mean 1.0113) | block | ut |
| GPU parity | max|Δ| CPU↔CUDA masks | same frames, idle GPU | flips = 0; masks identical (measured 0) | block | ut+ci |

### 1.3 Registration

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Translation truth | mean/max \|est − truth\| over 30-frame synthetic drift ≤ 60 px | synth shift fixture | < 0.05 px (measured mean 0.0186, max 0.0287; 60 px-drift frame 0.0285) | block | ut |
| Real-field sanity | F50 real estimates plausible, monotone vs frame index | NGC7293 F50 | worst |Δ| CPU↔GPU < 0.05 px (measured 0.0001) | block | ci |
| Canary survival | flux ratio of faint stars after warp | canary 30-frame | ≥ 0.99 per star (measured mean 1.0113, min 1.0050) | block | ut |
| Alignment residual / FWHM consistency | master star FWHM after registration vs raw | real or synth master | FWHM ≤ 4 px (measured 41 px → 4 px after clip-bug fix; regression gate) | block | ut+vg |
| Inlier ratio | RANSAC star-match inliers / total matches (affine path) | star pairs | ≥ 0.5; < 0.3 → warn + fallback to translation | warn | rt |
| GPU/CPU estimate parity | per-frame estimate diff | F50 real + synth | worst < 0.12 px module / 0.05 px F50 (measured 0.0001) | block | ci |
| Peak gate | phase-correlation peak ratio vs 2nd peak | FFT phase maps | ≥ 1.5 else fal (BC/estimate rejected | warn | rt |
| Determinism + cost | sha256 identical; module wall | two runs | ident; < 30 s CPU (measured 15–25 s) | warn | ut |

### 1.4 Normalization

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Sky residual | (normalized sky − ref)/ref | synth variation fixture (truth scale/offset) | ± 2% (measured −0.02%); unnormalized control must be > 2% off (9.3%) | block | ut |
| Flux preservation | per-star flux vs truth | same fixture | ± 5% (measured +2.2% mean, max 3.2%) | block | ut |
| No CFA cast | R/G/B sky planes after normalize | GRBG split | within 1 ADU and each ±2% of ref (measured spread 0.08 ADU) | block | ut |
| Dawn-ramp robustness (E25) | M45 38-frame ramp: no fake gradient, no star loss, correct warning | M45 221f subset | stack free of false gradient; per-frame median > 10× series median → warn | block+warn | ut+rt+vg |

### 1.5 Rejection

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| True rejection (CR speck) | residual at injected 100σ specks | spike-injected fixture | per-speck < 4σ_final, mean ≤ 0.5σ_final; map flags exactly offender (measured 2.61 / 0.151; cross-frame 1/20) | block | ut |
| True rejection (trail) | band residual after single-frame 40×3 trail; offender flag | trail-injected fixture | band ≤ 0.5σ_final (measured −0.031); offender 100% flagged, non-offender ≤ 0.3% (measured 0.181%) | block | ut |
| Clean-field false-rejection | % clean samples rejected | clean frames | ≤ 0.30%/sample (Gaussian ±3σ floor 0.27%; measured 0.1108%) — do NOT target 0.1% (below floor) | block | ut |
| Offender score precision | P75 offender score vs threshold, on dilated mask | trail fixture with dilated mask | score non-diluted (sentinel bug: P75 diluted q=21 < 39) | warn | rt |
| GPU σ-clip parity | decision counts + stack diff | same batch | batch ≤ 2 degeneracy rejects nothing → block; batch=8 false-rej ≤ 3× theory | block | ut+ci |
| Determinism | sha256 twice | same inputs | identical | warn | ut |

### 1.6 Combination

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Weighted-SNR optimality | combined σ vs 1/√(Σ1/σᵢ²) | known IVW weights | ± 2% (measured 16.50 vs 16.49, −0.03%) | block | ut |
| Sky/truth | analytic weighted mean ± 2% | same | sky +0.002% | block | ut |
| opt_wmean ≡ winsorized | allclose kappa=4 analytic | fixture | 1e-4 (measured); flux ± 5% (max 2.4%) | block | ut |
| SNR gain vs √N | SNR(N)/SNR(1) vs √N on clean-sky patch | N-series canary | slope ≥ 0.8×√N (theory; FPN ceiling documented — compare within same field) | warn | rt |
| Noise floor | local MAD in smooth patch after combine | stack | must fall with N, never rise > 15% vs previous N (bg σ growth ≤ 15% [E24]) | warn | rt |
| Bitwise reproducibility | accumulator float64; Kahan/Neumaier; chunk-invariant | batch 1/3/7/24 | bitwise identical (proven for sentinel accumulator) | warn | ut+ci |
| Parity | CPU/GPU stack max|Δ| rel | same frames | ≤ 1e-5 rel (measured 0.0; opt_wmean 1e-4 allclose) | block | ci |

### 1.7 Drizzle

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Output grid | (256,256) → (512,512) float32, header DRIZSC/DRIZPFR | synth fixture | exact (measured) | block | ut |
| PSF preservation | FWHM drizzle vs direct integer stack | single-star fixture | ≤ 1.05× direct, ≤ 1.10× truth (measured 1.0116 / 1.023); concentration ≥ 0.98× | block | ut |
| Coverage | overlap pixels weight>0 / total | same | ≥ 99.9% (measured 100%); coverage_mean ≥ 0.95 | block | ut |
| Flux conservation | aperture flux vs truth, 1/scale² corrected | mono direct | ± 5% (measured max 2.16%); pipeline E2E ± 15% (measured +12.8% bias, geometry) | block | ut |
| Determinism | sha256 twice | same | identical | warn | ut |

### 1.8 Background extraction

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Residual background σ | σ of residuals after bg fit on sky-only samples | gradient/polynomial fixtures | ≤ 1.05× local noise σ; smooth gradient residual ≤ 0.5σ | block | ut |
| Signal preservation | ring flux ratio after bg subtract | soft-edge ring 8/16/32 ADU | ≥ 0.90 (measured 0.927/0.933/0.946 [denoise]; ABE kept ring 99.6%) | block | ut |
| No ring eating | sliding-median kernel veto: kernel < signal → banned for data bg | ring metric | kernel ≥ 256 only display-aid; model must be star-masked | block | rt+vg |

### 1.9 Color calibration

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| ΔE2000 vs catalog | CIEDE2000 median of calibrated star colors vs Gaia DR3 synthetic photometry (Montegriffo) | stars SNR≥100, unsaturated, BP-RP excess < 1.4 | median ≤ 2–3, p95 ≤ 5 [E24, user] | warn | ci+vg |
| Color-term residual | linear fit residual of color transform | same stars | < 0.02 mag | warn | ci |
| Cast removal | R/G/B sky ratio after PCC/SPCC | real stack | balance_RG/BG within 1% of 1.0, | warn | rt |

### 1.10 Denoise / deconvolution

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Signal recovery | band-wise recovery of injected ring per wavelet scale | inject_recover_ring (8/16/32 ADU) | big scales ≥ 0.92 (ring ≥ 0.90; measured 0.927/0.933/0.946) | block | ut |
| Noise reduction | clean-region MAD drop vs no-denoise | same | ≥ 20% (measured 87.5%) | warn | ut |
| Ringing | max overshoot oscillation in flat region adjacent to strong star | deconv fixture | ≤ 3% of peak; no new halos (visual) | warn | ut+vg |
| Star PSF preservation | FWHM before/after (deconv star-only) | star field | FWHM ratio 0.9–1.1; roundness 0.85–1.00 | warn | ut+vg |

### 1.11 Stretch / display

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Histogram placement | sky → 0.25 luminance (MTF target bg); black = median −2.8σ | stretched PNG | sky level 0.20–0.30 (user-perceived natural) | warn | vg |
| Clipping % | % pixels at 0/255 after stretch | same | ≤ 0.1% total; star-core saturation ≤ 3–5% of star pixels [E24] | warn | rt+vg |
| Star bloat | FWHM post-stretch ≤ 1.8× image scale; no growth vs pre-render | same | ≤ 1.8× (E24) | warn | vg |
| Color preservation | shared luminance LUT; per-channel banned | RGB | 1 curve; ΔE2000 vs linear ≤ 3 | warn | vg |
| sRGB encoding | PNG pipeline must sRGB-encode (gamma 2.2 fix) | PNG | mid-tone visible (measured largest fix) | block | vg |

### 1.12 Final image / perceptual gates (E24 + ring baseline)

| Metric | Formula/definition | Input data | Target/tolerance | Severity | Runs |
|---|---|---|---|---|---|
| Ring SNR vs Siril | SNRloc(G) ratio with Siril reference | 150-frame real (test150) | ≥ 0.90 (user acceptance; Siril 1.738; ours v14 3.014 = 1.78× Siril, measured) | block | ci+vg |
| ΔE2000 | median of calibrated star colors | as §1.9 | ≤ 2–3 [E24] | warn | ci |
| FWHM / roundness | PSF fit on recovered stars | final master | FWHM ≤ 1.8× scale; roundness 0.85–1.00 | warn | vg |
| bg σ growth | σ(background) vs N curve | N-series | ≤ 15% growth at fixed N (metric stability note) | warn | rt |
| Star-flux retention | top-0.1% energy / aperture flux vs pre-stretch | final vs linear | ≥ 0.90 bright (measured 0.909; min 0.433 documented) | warn | rt |
| Visual gates | crop PNG (core + ring + corner) human sign-off | renders | no artifacts: rim dark (crop-before-bg fix), no color cast, stars tight | block | vg |

---

## 2. Validating the validators

### 2.1 Injection–recovery (does the metric respond to truth?)

| Validator | Inject | Expect |
|---|---|---|
| Star metrics | synthetic stars 5/10/20σ (4 tiers, isolated + pair @10px) | detection 20/20 ≤1px; no phantom; flux ratio → 1.0 |
| CR/trail | 20×100σ specks; 40×3px single-frame trail | residual ≤ 4σ_final; offender flag 100% |
| Ring SNR | soft-edge ring 8/16/32 ADU | recovery ≥ 0.90; SNR rises with amplitude; drops > 1.5× on degraded variant (measured 4.90×) |
| Background | polynomial gradient + star mask | residual σ ≈ noise; ring contrast ≥ 95% |
| Color | synthetic star colors w/ known hue/sat | ΔE2000 vs injected truth ≤ 2 |
| Stretch | known histogram shape | sky placement, clip %, star bloat all change monotonically with stretch params |
| Registration | known shifts incl. 60 px, subpixel | error < 0.05 px; clip-bug class → 41 px FWHM regression gate |

### 2.2 Sensitivity (does the metric change with known degradation?)

Each metric must (a) move monotonically with injected degradation, (b) have a
measured "degraded-control" delta that exceeds noise (e.g., ring SNR 4.9× drop on
amplitude 30→8; canary 6–23%→60% on clip fix; false-rej 0.1108% → 3.42% on CUDA
batch bug). If a metric is flat against a controlled degradation, it is not a gate.

### 2.3 Anti-gaming (metrics that can be fooled)

| Metric | Gaming vector | Guard |
|---|---|---|
| Clean-field false-rejection | reject everything → 0 "false" positives? No — rejected clean samples count as false | define false-rej = clean samples rejected, not absolute count |
| Noise floor / σ | clip outliers → lower σ looks like noise reduction but is signal loss | pair σ gate with flux-recovery gate (same run) |
| Ring SNR | star mask can be self-protecting (psf-FDR mask protected trail = 100% self-protection) | use dynamic blob gate + registration-residual veto (measured sentinel fix) |
| Clip % | stretch to pure black/white reduces "histogram spread" | clip must be paired with fidelity gates (ΔE, flux) |
| SNR gain √N | FPN saturation flattens curve — cherry-pick N | fix N series, same field, same noise estimator |
| Registration parity | silent GPU→CPU fallback yields identical estimates (fake 0.0000px) | telemetry `gpu_fallback` + probe mirrors production (CudaBackend init) |
| Visual gates | stretched Siril-ref biases ratio (0.356 vs 0.106) | score like-for-like stretch; record both |

---

## 3. Verdict rules (per step)

| Step | PASS | WARN (auto-tune / flag) | FAIL (stop with reason) |
|---|---|---|---|
| Calibration | all §1.1 blocks pass | provenance warn logged | gradient residual > 2% or plane spread > 1 ADU → stop, re-master |
| Cosmetic/CR | CR ≥ 97%, FP ≤ 0.30% | FP 0.3–1% → tighten threshold; CUDA batch inflation → force CPU | CR < 90% or FP > 1% → stop |
| Registration | truth < 0.05px, canary ≥ 99% | parity 0.05–0.12px → keep CPU default; inliers < 0.3 → fall back translation | FWHM > 4px or canary < 90% → stop (clip-bug class) |
| Normalize | sky ±2%, flux ±5% | ramp frames detected (warn per-frame median) | control gate fails → stop |
| Rejection | residual ≤ bound, FP ≤ 0.30%, parity 0 | FP 0.3–1% → warn | FP > 1% or batch≤2 degeneracy → stop, force CPU |
| Combine | SNR ±2%, opt_wmean 1e-4, parity 1e-5 | SNR-slope < 0.8×√N → flag FPN ceiling | parity > 1e-5 rel → stop (bitwise doctrine) |
| Drizzle | PSF ≤ 1.05×, coverage ≥ 99.9%, flux ±5% | pipeline flux 5–15% (geometry note) | PSF > 1.10× or coverage < 99% → stop |
| Background | residual ≤ 1.05σ noise, ring ≥ 0.90 | signal 0.80–0.90 → warn kernel/degree | ring < 0.80 → stop (modelling eats signal) |
| Color | ΔE ≤ 3 median | ΔE 3–5 p95 → warn coefficients | ΔE > 5 or color-term > 0.02 mag → stop |
| Denoise | recovery ≥ 0.90, MAD drop ≥ 20% | ringing 3–5% → warn strength | recovery < 0.80 or SNR not rising → stop |
| Stretch | clip ≤ 0.1%, FWHM ≤ 1.8× | clip 0.1–0.5% → auto-tune HP | clip > 0.5% or sky ≠ 0.25±0.05 → stop render |
| Final | ring ratio ≥ 0.90, no artifacts (vg) | one warn metric flagged | visual gate fail or ring < 0.90 → stop release |

Action on `warn`: telemetry JSONL entry + auto-optimize may retune (stretch/denoise);
`fail` → `StackError` with the failing gate + measured value in message (no silent
fallback — per risk-register #1).

---

## 4. Mapping to experiment matrix (E1–E25) and CI gates

- **P2 registration:** E-gates → §1.3 truth + F50 parity (E13 GPU parity across all
  steps); CI: `tests/test_firststep_registration.py`, `test_firststep_gpu_registration.py`,
  `probe_f50_parity.py` at each P2 commit.
- **P3 stacking core:** E2/E3/E4/E7 (synthetic truth, rejection, combine, SNR curve) →
  §1.4–1.6; E25 dawn-ramp → §1.4 last row; E22 PCD σ maps → §1.6 (run as new
  combine variant against opt_wmean); E21 proper coadd vs opt_wmean → §1.6 SNR gate.
- **P4 post-processing:** E8/E9 → §1.8–1.10; E24 beauty gates → §1.9–1.12.
- **P5 display:** E11 (< 500 ms viewer) → §1.11 + `vg`; auto-stretch [19] verified.
- **P8 release:** E12 Siril PSNR/SSIM, E17 825f wall ≤ 200 s (rt), E1–E25 full pass,
  eyes on crop PNGs, suite ≥ 900.
- **CI (proposed):** no `.github/workflows/` exists. Recommended pipeline:
  `pytest -q` (all `test_firststep_*` + suite) → parity probes (idle-GPU gate) →
  `scripts/inject_recover_ring.py` → ring-SNR baseline vs Siril → `qa_metrics.py`
  on canary outputs → artifact upload of crop PNGs for `vg`. Cost gates (G5) keep
  module < 30–90 s.

## 5. Residual gaps (honest)

- E1–E11, E14–E16, E18–E20 names not enumerated in BUILD_PLAN v4; mapped by phase and
  the listed E-numbers only.
- No CI host today; gates run as pytest + probe scripts.
- Star-flux min 0.433 (8/16 stars never blended, temporal-gate physics) documented —
  per-star ±10% gate unachievable literal; keep floors.
- Siril ring ratio measured on stretched ref; like-for-like scoring pending.
