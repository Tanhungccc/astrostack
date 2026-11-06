# 21 — AI Auto-Tune System Spec

Date: 2026-11-06. Status: research spec (design only, no code change).
Scope: one module + integration contract that makes AstroStack **self-adjust parameters per situation** and is **judged by objective metrics** (not guesswork). Companion to the per-step validation gates (`docs/15..18_*_GATES.md`) which define the objective standards; this doc defines the optimizer-side math and glue.

---

## 1. Summary

- Auto-tune = **scenario classification → preset lookup (fast path) → cheap refinement on a subsample stack → no-regression gate → apply + freeze decision**. Numeric refinement is **coordinate descent first, GP-Bayesian-optimization second (optional, long budgets)**; discrete choices (combine/registration method, palette) come from the preset layer.
- Uses **existing telemetry only**: `quality.analyzer.analyze_fits_quality` (`QualityReport`: background_median, noise_sigma, detected_sources, median_fwhm_px, median_ellipticity, patch_mae), registration shifts, frame count, CFA header. No new heavy passes.
- The utility function `U` is a **weighted composite of per-step validation metrics** (SNR gain, background residual ratio, FWHM score, color error, artifact count, time), each normalized to [0,1].
- Guardrails: hard param bounds, memory/VRAM budget, **no-regression vs safe baseline**, reproducibility freeze in output header + sidecar JSON, hysteresis, user `pinned` overrides always win, fallback to presets on any eval failure.
- Objective judgement: synthetic scenario suite (extend `tests/synth/frames.py`) + real-data A/B + offline eye-gate correlation study.

---

## 2. Research digest (verified sources)

Patterns and what transfers to a desktop app (budget seconds–minutes, one machine):

| # | Source (verified) | Pattern | Transfers to AstroStack |
|---|---|---|---|
| R1 | Snoek, Larochelle, Adams, "Practical Bayesian Optimization of Machine Learning Algorithms", NeurIPS 2012 (arXiv:1206.2944) | GP-based BO with EI/UCB acquisition; outperforms expert hand-tuning | Yes for **refinement** with long budgets; needs ≤ ~20–50 evaluations → 20-frame subsample stacks |
| R2 | Bergstra, Bardenet, Bengio, Kégl, "Algorithms for Hyper-Parameter Optimization", NeurIPS 2011 | SMBO; TPE; **random-search baseline beats grid**; cheap surrogate | Random/space-filling start + TPE-style cheap surrogate for refinement |
| R3 | Shahriari, Swersky, Wang, Adams, de Freitas, "Taking the Human Out of the Loop: A Review of Bayesian Optimization", Proc. IEEE 2016 | Taxonomy: multi-fidelity, parallel, constrained BO | **Multi-fidelity = subsample stack as cheap fidelity**; constraint = no-regression gate |
| R4 | Hutter, Hoos, Leyton-Brown, "Sequential Model-Based Optimization for General Algorithm Configuration", LION5 2011 (SMAC) | SMBO over config space with **censored/early-stopped evaluations**, per-parameter bounds | Budget-based early stop of unpromising candidates |
| R5 | Browne et al., "A Survey of Monte Carlo Tree Search Methods", IEEE TCIAIG 2012 | MCTS for **discrete/combinatorial** search spaces | Optional for discrete stage selection (e.g., which postprocess chain), not for numeric knobs |
| R6 | "Bayesian optimization with safety constraints: safe and automatic parameter tuning in robotics", Machine Learning 2021 (SafeOpt lineage) | Safe BO: **only expand into regions provably safe**; monotone improvement gating | Our no-regression acceptance rule (candidate must not degrade any component cap) |
| R7 | Akhtar et al., BO4IC (Bayesian Optimization for Image Calculator), MSc thesis 2025, Zenodo DOI 10.5281/zenodo.22818956 | BO over image-processing params (compression) with SMAC3; **conclusion: proxy metrics that don't correlate with the true objective give worthless gains** | Cautionary: validate our composite against expert eye-gates and the acceptance gates — never optimize an unvalidated proxy |
| R8 | "Astronomical Images Quality Assessment with Automated Machine Learning", DATA 2023 | AutoML for astro image quality scoring | Supports building quality metrics from measurable properties; we stick to physical metrics (σ, FWHM, flux), not learned scores |
| R9 | Optuna docs (optuna.org) | TPE/MOTPE/NSGA-II/CMA-ES/GPSampler samplers; pruning of unpromising trials; multi-objective; define-by-run | Pruning pattern = our time-budget early stop |
| R10 | Siril auto-stretch & PixInsight STF auto (verified in-repo: `reports/research_20261106/rea_siril.exe.evidence.json`, `zhist_getStretchParams.json`, `zhist_runRAW16AutoStretch.json`; digest 02) | Desktop astro prior art is **statistics-anchored presets** (median/MAD-based stretch windows), not optimization loops | Reuse the existing `smart_stretch`/`_robust_sky_stats` statistics-anchored logic; auto-tune only adjusts the *parameters*, not the algorithms |

**Distillation for a desktop app**
1. **Most budget should go to a handful of evaluations of a cheap proxy** (subsample stack ~1–5 s each), not to a sophisticated surrogate. Coordinate descent on the 3–5 most sensitive params typically captures the majority of gain; GP-BO adds value only when many continuous dims interact (expert/long budget).
2. **The proxy is the evaluation** — stacking a 20-frame subsample and measuring physical metrics is our "metamodel". A learned surrogate of human preference is explicitly out of scope for v1 (R7 warning).
3. **Safety is a monotone gate** (R6): only accept a candidate that improves `U` *and* does not regress any component cap. Bounds table §5 makes the feasible set explicit.
4. **Random/quality-aware initialization beats grid** (R2): refinement starts from the scenario preset and perturbs one axis at a time.
5. **Early stop** (R4/R9): if a candidate's partial eval is already below baseline mid-run, abort.

---

## 3. Situation catalog

Dimensions, cheap measurable proxy (all from existing telemetry), expected effect on parameter choice.

| Dimension | Proxy (from telemetry) | Expected effect on parameter choice |
|---|---|---|
| Sky level & noise σ | `background_median`, `noise_sigma` per frame / master (analyzer); sky median/MAD (`_robust_sky_stats`) | Bright/noisy sky → tighter `sky_sigma` stretch window, stronger ABE (order ↑), higher `sigma_low`; dark sky → wider window, gentle ABE |
| Star count / density | `detected_sources` per unit area; median star separation | Sparse → star-based registration + astrometric catalog OK; dense → DFT registration, larger star-mask/deblend distances, `star_recovery_min_frames` ↑ |
| Median FWHM | `median_fwhm_px` | Poor seeing (FWHM ↑) → drizzle scale ↑ only if undersampled, deconv PSF size ↑, deblur guarded; good seeing → keep defaults |
| Gradient strength | ABE surface_rms / noise (reuse `abe_background_subtract` info); `patch_mae` residual structure | Strong gradient → ABE order 2–3 + `clip_scale` guard; weak → global median fallback OK |
| Outlier fraction (CR/satellite/trail) | Rejection-map flag rate on subsample; hot-pixel count; GESD/sigma-clip flags | Contaminated → `sigma_clip`/`weighted` combine with higher iterations, `opt_kappa` ↑, sentinel k ↑; clean → mean/optimally-weighted combine |
| Frame count N | `n_files` | Small N (<8) → no median/aggressive rejection, use weighted mean, subsample = all frames; large N → subsample 20, rejection robust |
| CFA vs mono | `detect_cfa_pattern` / Bayer header | CFA → equalize-CFA path, mon color calibration; mono → skip color calibration (existing `auto_configure` rule) |
| Dither amplitude | stddev of registration shifts (from registration pass) | Large dither → drizzle benefits, virtual dither off; near-zero dither → virtual dither on, rejection less effective |
| Filter | header keyword `FILTER`/`INSTRUME` | Narrowband (Hα/SII/OIII) → palette mapping (SHO/HOO), star-based WB skipped; broadband → normal color path |

Scenario ID = discretized tuple over these dimensions (e.g., `(brightness=mid, density=sparse, seeing=good, contamination=clean, regime=large, sensor=mono, dither=small)`). Hysteresis (§6.5) keys on this ID.

---

## 4. Objective / utility function

Each component is a score in [0,1]; `U` is their weighted mean.

### 4.1 Components (measured on the candidate output vs. baseline)

- **SNR gain** (stacking quality): `ΔSNR = log10(SNR_cand / SNR_base)` with SNR from median star SNR or background-noise ratio (existing `measure_image_snr`).
  `s_SNR = logistic((ΔSNR − t0)/κ)`, `t0 = 0.05` (≈12% gain at half-max), `κ = 0.1`.
- **Background residual ratio**: `r = σ_res / σ_in` (robust MAD of residual after background removal ÷ input noise σ).
  `s_bg = 1 − clip(r, 0, 1)`.
- **FWHM score** (reuse `compute_fwhm_score` semantics): `s_fwhm = exp(−((FWHM_med − T)/T)²)`, `T = max(2.5 px, achievable)` — symmetric: over-sharpening is penalized too.
- **Color error penalty**: `ΔC = max over channel pairs |sky_median_c − sky_median_c'| / σ_in` after calibration.
  `s_color = 1 − clip(ΔC / τ, 0, 1)`, `τ = 3`.
- **Artifact count penalty**: `A` = residual outlier pixels above threshold (rejection-map + post-stack residual).
  `s_art = 1 − clip(A / A_budget, 0, 1)`, `A_budget = 1e-4 · n_pixels`.
- **Time penalty**: `s_time = (1 − t/T_budget)^γ`, `γ = 1` (linear), where `t` = wall time of evaluation (subsample or full).

### 4.2 Composite and weights

`U = Σ_i w_i · s_i`, `w_i ≥ 0`, `Σ w = 1`. Default "balanced" weights and priority profiles:

| Profile | w_SNR | w_bg | w_fwhm | w_color | w_art | w_time |
|---|---|---|---|---|---|---|
| Balanced (default) | 0.30 | 0.20 | 0.15 | 0.15 | 0.10 | 0.10 |
| Faint detail | 0.40 | 0.20 | 0.10 | 0.10 | 0.10 | 0.10 |
| Speed | 0.15 | 0.10 | 0.10 | 0.10 | 0.05 | 0.50 |
| Scientific (correctness) | 0.15 | 0.20 | 0.10 | 0.25 | 0.25 | 0.05 |

A candidate is **accepted** iff `U_cand ≥ U_base − δ` (`δ = 0.02`) **and** no per-component hard-cap regression: `s_art` not < `s_art,base − 0.05`, `s_bg` and `s_fwhm` not < base − 0.10. Otherwise → keep baseline (no-regression guard). Baseline = safe preset run on the same subsample.

### 4.3 Safe parameter ranges (bounds table)

Global [min, max] per tunable knob; scenario notes in the last column (the optimizer never leaves these bounds — this is the SafeOpt constraint set).

| Param (CLI name) | Type | Bounds | Step/scale | Scenario notes |
|---|---|---|---|---|
| `sigma_low` | float | [0.5, 10] | log | ↑ with contamination, ↓ clean high-SNR |
| `sigma_high` | float | [2, 20] | log | ↑ with bright stars/trails |
| `sigma_iterations` | int | [1, 8] | 1 | ↑ with N and contamination |
| `opt_kappa` | float | [2, 8] | linear | ↑ with outlier fraction |
| `quality_threshold` | float | [0, 100] | linear | sky-dependent; low for faint fields |
| `registration_min_quality` | float | [0, 100] | linear | ↑ when star density high |
| `drizzle_scale` | float | [1, 3] | 0.5 | only if FWHM < 2.5 px |
| `drizzle_pixfrac` | float | [0.2, 1.0] | 0.1 | ↑ with dither amplitude |
| `warm_fraction` | float | [0, 0.05] | 0.005 | ↑ warm sensor / long exposures |
| `sentinel_k` | int | [1, 10] | 1 | ↑ with satellite/trail rate |
| `tile_mb` | int | [16, 256] | 2× | memory/VRAM budget driven |
| `filter_fwhm_min/max` | float | [0.5, 25] | linear | set by scene FWHM spread |
| `filter_round_min/max` | float | [0, 1] | 0.05 | keep defaults unless known optics |
| `finish_scnr` | float | [0, 1] | 0.1 | only for CFA broadband |
| `stretch_factor` (asinh/ghs) | float | [1, 12] | 0.5 | ↑ dim nebula, ↓ bright sky |
| `midtones` (mtf) | float | [0.05, 0.6] | 0.05 | scene-dependent |
| `sky_sigma` | float | [4, 64] | 1 | ↓ bright sky; ↑ dark sky |
| `star_percentile` | float | [99.0, 99.95] | 0.1 | ↑ crowded fields |
| `deconv_iterations` | int | [0, 60] | 5 | 0 unless FWHM > 3 px |
| `deconv_psf_size` | int | [5, 25] | 2 | ≈ FWHM × 3 |
| `speckle_core_sigma` | float | [4, 16] | 1 | ↑ with recovered-star speckle |

Discrete knobs (method choice) are resolved by the **preset layer**, never by the numeric optimizer: combine ∈ {mean, median, sigma_clip, weighted, opt_wmean}, registration ∈ {dft, star, catalog}, stretch method ∈ {asinh, mtf, ghs}, palette ∈ {none, SHO, HOO}. MCTS (R5) is noted as the future extension for discrete stage chains.

---

## 5. Guardrails

1. **Bounds**: optimizer is projected onto §4.3 bounds every step (SafeOpt constraint set).
2. **Memory/VRAM**: before any eval, estimate footprint (frames × tile_mb × bytes), compare against free RAM/VRAM (existing `device`/`guards` utilities), cap `tile_mb`; abort refinement (→ preset) if the budget would be exceeded.
3. **Time budget**: mode-gated — fast ≤ 30 s, balanced ≤ 3 min, best ≤ 10 min total auto-tune overhead. Evaluation loop prunes (R4/R9): stop a candidate mid-stack if partial metrics already bound it below baseline.
4. **No-regression**: acceptance rule §4.2; always vs the safe preset on the same subsample.
5. **Reproducibility freeze**: chosen params + justification are written as FITS header cards `AUTUN01..AUTUNnn` (one per param, value+reason) and as a sidecar JSON `auto_tune_decisions/<stem>.json`; a telemetry event `autotune/decision` records scenario fingerprint, weights, U-components, elapsed. Identical inputs → identical decisions (no RNG; deterministic subsample draw).
6. **Hysteresis**: the scenario ID is hashed; retuning only happens when the fingerprint changes beyond a distance threshold or N grows >25%, so consecutive runs don't flip-flop.
7. **User overrides win**: the existing `config.pinned` set (used by `auto_configure`) freezes any user-set field; auto-tune never touches pinned fields.
8. **Fallback**: any exception in eval → fall back to the preset (fast path) unchanged, record `status="fallback"`.

---

## 6. Module spec: `src/astrostack/ai/auto_tune.py`

Lives next to the existing `agent.py` (which already provides `ImageAnalyzer`, `recommend_config`, `auto_configure` — the fast-path preset layer). Adds the evaluation/refinement layer.

### 6.1 Data structures

```python
@dataclass(frozen=True)
class SituationFeatures:
    sky_median: float; noise_sigma: float
    star_density: float            # detected_sources / (sampled area px²)
    median_fwhm_px: float | None
    gradient_strength: float       # ABE surface_rms / noise_sigma
    outlier_fraction: float        # rejection-map flag rate on subsample
    n_frames: int
    is_cfa: bool
    dither_amp_px: float           # stddev of registration shifts
    filter_code: str | None
    mean_exposure_s: float | None

@dataclass(frozen=True)
class ScenarioID:
    brightness: str; density: str; seeing: str
    contamination: str; regime: str; sensor: str; dither: str

@dataclass
class TunableParam:
    name: str; lo: float; hi: float; step: float
    log_scale: bool = False; discrete: tuple = ()

@dataclass
class ParamSet:
    values: dict[str, float | str]   # param name -> value

@dataclass
class Evaluation:
    params: ParamSet
    U: float
    components: dict[str, float]      # s_SNR, s_bg, s_fwhm, s_color, s_art, s_time
    elapsed_s: float
    baseline: bool = False

@dataclass
class DecisionRecord:
    scenario: ScenarioID
    features: SituationFeatures
    base_params: ParamSet
    chosen_params: ParamSet
    baseline_eval: Evaluation
    final_eval: Evaluation
    weights: dict[str, float]
    refine_steps: list[str]          # e.g. ["preset", "cd:sigma_low 4.0->3.2", "accepted"]
    status: str                      # "preset" | "refined" | "fallback"
    reasons: list[str]
    header_cards: dict[str, str]
```

### 6.2 Pipeline stages (pseudo-code)

```python
def auto_tune(telemetry_inputs, user_priorities, pinned, budget) -> (config_overrides, DecisionRecord):
    # 1. telemetry (cheap; bounded patches; one registration pass for dither)
    feats = collect_situation_features(frames, sample=min(20, n))
    # 2. classify
    sid = classify_scenario(feats)
    # 3. preset fast path (existing recommend_config/auto_configure rules + preset library)
    preset = preset_library.lookup(sid)            # dict param->value
    preset = overlay_user_pinned(preset, pinned)    # pinned always wins
    if not budget.refine_allowed(sid, n):
        return preset, DecisionRecord(status="preset", ...)
    # 4. cheap refinement on subsample (after registration)
    subsample = draw_subsample(frames, k=20)       # deterministic (hash-seeded)
    shifts = register_subsample(subsample)         # cached; reused by every eval
    base = evaluate(preset, subsample, shifts, weights)   # U0
    cand, steps = coordinate_descent(base, tunable, weights, budget)
    if budget.long and len(continuous_knobs) >= 4:
        cand, steps = gp_bo_refine(cand, base, continuous_knobs, weights, budget)
    if not accept(cand, base):                     # §4.2 no-regression
        cand, steps = base, steps + ["rejected->baseline"]
    # 5. apply + freeze
    overrides = cand.values
    record = DecisionRecord(sid, feats, base.params, cand.values, base, cand,
                             weights, steps, status, reasons)
    freeze_header_and_sidecar(record, output_header)
    append_telemetry(record)
    return overrides, record
```

Evaluation function (the proxy):

```python
def evaluate(params, subsample, shifts, weights) -> Evaluation:
    t0 = monotonic()
    stack = stack_subsample(subsample, shifts, params)   # 20-frame stack
    m = measure_validation_metrics(stack, subsample)     # §4.1 components
    comps = normalize_components(m, params)              # each in [0,1]
    U = dot(weights, comps)
    return Evaluation(params, U, comps, monotonic()-t0)
```

Coordinate descent: over the top-k sensitive params (sensitivity rank comes from the preset library annotations; default k=3), try `{lo, mid, hi}`-style neighbors one axis at a time; accept any improving move that passes the §4.2 gate; stop when no single-axis move improves U by > 0.01 or the budget is exhausted. GP-BO refinement (long budget): Optuna-style `GPSampler`-equivalent with EI and a categorical-free continuous subspace, still capped by the same gate.

### 6.3 Preset library

`PRESETS: dict[ScenarioID -> ParamSet]` seeded from current defaults + `auto_configure` recommendations, extended with the scenario columns of §4.3. Each preset carries a `reason` string for the decision record.

---

## 7. Pipeline integration

**Before** (pre-stack, existing): `auto_configure` runs `ImageAnalyzer` and chooses the workflow skeleton (mode, combine, registration, calibration, palette, drizzle on/off). `--auto-tune`/GUI switch adds the auto-tune layer **after** `auto_configure`, so the enum skeleton comes from the preset layer and auto-tune only refines numeric knobs.

**Eval loop location**: after registration, **on the subsample**, before the full stack — registered subsample frames are reused by every candidate evaluation so one registration pass is amortized. The full stack then runs once with the chosen params.

**After**: decision freeze (header cards + sidecar JSON + telemetry). The GUI shows a one-line rationale ("auto-tuned: sky bright → sky_sigma 12, sigma_low 3.5 [balanced, +8% U]") with a **View decision / Revert to baseline** action that re-runs with the base preset.

**Feedback / learning signal (offline)**: the GUI eye-gate (accept/reject on the preview) stores `(scenario, params, U_components, verdict)` into `auto_tune_eyegate.jsonl`. v1 does **no online learning**; the corpus is used offline to re-validate weight profiles and extend presets (this is how the system is *judged*, §8).

---

## 8. Judging the system (objective validation)

1. **Synthetic scenario suite**: extend `tests/synth/frames.py` to synthesize the 9 dimensions independently (sky/noise, density, FWHM, gradient, CR/trail injection, N, CFA/mono, dither, filter). Assert: (a) `U(auto_tune) ≥ U(defaults)` on every scenario ≥ +2% mean lifting, (b) **no gate regression** vs baseline on the existing doc/15–18 criteria (SNR σ formula, residual ≤ 0.5σ, artifact flags, determinism sha256, byte-parity), (c) wall-time overhead within §5.3 budgets.
2. **Real-data A/B**: M45 subset (AGENTS.md test5) + one light-polluted field + one narrowband set: paired full stacks (auto vs default preset), compare U components and the same gate criteria.
3. **Eye-gate correlation study**: over ≥ 30 sessions, Kendall τ between user verdicts and U ranking of (auto, baseline, alt-preset) previews; if τ < 0.5, weight profiles are wrong → recalibrate offline (R7 lesson).

---

## 9. References

- R1 Snoek, J., Larochelle, H., Adams, R.P. *Practical Bayesian Optimization of Machine Learning Algorithms*, NeurIPS 2012 (arXiv:1206.2944).
- R2 Bergstra, J., Bardenet, R., Bengio, Y., Kégl, B. *Algorithms for Hyper-Parameter Optimization*, NeurIPS 2011.
- R3 Shahriari, B., Swersky, K., Wang, Z., Adams, R.P., de Freitas, N. *Taking the Human Out of the Loop: A Review of Bayesian Optimization*, Proc. IEEE 104(1), 2016.
- R4 Hutter, F., Hoos, H., Leyton-Brown, K. *Sequential Model-Based Optimization for General Algorithm Configuration*, LION5, 2011.
- R5 Browne, C. et al. *A Survey of Monte Carlo Tree Search Methods*, IEEE Trans. on Computational Intelligence and AI in Games 4(1), 2012.
- R6 *Bayesian optimization with safety constraints: safe and automatic parameter tuning in robotics*, Machine Learning (Springer) 110, 2021.
- R7 Akhtar, E., Hundal, G., Lin, K., Souza, C., Zeng, R. *BO4IC — Bayesian Optimization for Image Calculator*, MSc thesis, 2025, Zenodo DOI 10.5281/zenodo.22818956.
- R8 *Astronomical Images Quality Assessment with Automated Machine Learning*, Int. Conf. on Data Science, Technology and Applications (DATA), 2023.
- R9 Optuna documentation, optuna.org (TPE/MOTPE/NSGA-II/CMA-ES/GPSampler, pruning, multi-objective, define-by-run).
- R10 Siril auto-stretch internals — in-repo REA evidence: `reports/research_20261106/rea_siril.exe.evidence.json`, `zhist_getStretchParams.json`, `zhist_runRAW16AutoStretch.json`; digest `02_siril_algorithms.md`. PixInsight Screen Transfer Function (STF) auto.
- In-repo companion standards: `docs/15_NORMALIZE_COMBINE_GATES.md`, `docs/16_REJECTION_GATES.md`, `docs/17_STAR_RECOVERY_GATES.md`, `docs/18_DRIZZLE_DENOISE_GATES.md`, `docs/19_GPU_DEFAULTS_VALIDATION.md`; `src/astrostack/ai/agent.py` (`auto_configure`, `pinned`), `src/astrostack/quality/analyzer.py` (`QualityReport`), `src/astrostack/quality/quality_score.py`, `src/astrostack/auto_optimize.py`, `.astrostack-telemetry.jsonl`.
