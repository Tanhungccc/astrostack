# Research Card — Data-driven combine / proper coadd (E21 + E22)

- Date: 2026-11-07 · Status: draft (for team review)
- Target phase: P3 (stacking core) · Plan ref: `BUILD_PLAN_FROM_SCRATCH.md` §2.5 (combine data-driven AMEND) + §11 item 12 (E21)
- Primary digests: `11_stacking_theory.md` §1/§2/§3/§4 (stacking theory), `25_adjudication.md` §2.5 (selection rule), `24_open_questions.md` Q8 (PSF variation), `22_validation_standards.md` §1.6 (combination gates, E21/E22), `DESIGN_SENTINEL_STACKING.md` §1b (σ_model floor, gain 19.4183 / bias 1018.3 / read-noise 0)
- Sources (verified online, 2026-11-07): Zackay & Ofek 2017a ApJ 836,187 (arXiv:1512.06872) and 2017b ApJ 836,188 proper coaddition (arXiv:1512.06879); NIST EDA 1.3.5.17 (GESD); Foi et al. 2008 (Poisson-Gaussian model)

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

## 1. Goal

Add a **proper coadd** combine mode (Zackay & Ofek Paper II, arXiv:1512.06879) plus a **data-driven trigger** that selects it at run time: per-frame PSF heterogeneity (FWHM robust CV; optionally shape anisotropy) and noise non-uniformity from calibrated frames. When the trigger fires, stack with per-frame matched filters instead of per-pixel scalar weights; otherwise keep `opt_wmean` + winsorized (status quo). Goal quality bar: E21 gate passes on the 825-frame Seestar set — proper coadd wins or ties the weighted-SNR theory target (±2%) with no regression on `opt_wmean` outputs, no silent fallback, GPU parity ≤1e-4 rel, wall ≤3× opt_wmean when chosen.

Deliverables: pure math core (`proper_coadd`), trigger metrics (`decide_combine_mode`), PSF/transparency/variance estimators feeding it, CLI/pipeline wiring, E21/E22 test harness.

---

## 2. Algorithms

### 2.1 Statistical model (Paper II §II)

Model per frame `j` (registered, background-subtracted, calibrated):

```
M_j = (F_j · T) ⊗ P_j + ε_j,   V[ε_j] = σ²_j ≈ B_j   (background-dominated: (F_j·T)⊗P_j ≪ B_j)
```

- `T` — true constant sky image; `P_j` — PSF, normalized `Σ P_j = 1`; `F_j` — transparency (flux-based zero point); `B_j` — spatially-homogeneous variance (sky + read + dark); `⊗` — convolution. Gain is assumed applied (counts in e⁻; AstroStack works in ADU, so all variance terms below are ADU²).

### 2.2 Matched-filter coadd (Paper I Eq. 27, Paper II Eq. 5)

Optimal statistic for faint-source detection (Neyman-Pearson / weighted addition, Paper I App. A–C):

```
S = Σ_j (F_j / σ²_j) · (P̃_j ⊗ M_j),    P̃_j(x) = P_j(−x)
```

Any additional frame always increases sensitivity → frame rejection is a damaging operation (Paper I §III). In Fourier (rfft2-friendly):

```
Ŝ(f) = Σ_j (F_j / σ²_j) · conj(P̂_j(f)) · M̂_j(f)      (Paper II Eq. 6)
D(f) = Σ_j (F²_j / σ²_j) · |P̂_j(f)|²                  (weighted PSF power sum)
```

### 2.3 Proper coadd image (Paper II Eq. 7 + Eq. 10) — the shipped operator

```
R̂(f) = Ŝ(f) / sqrt(D(f) + ε·Dmax)      ε·Dmax floor guards high-f (Dmax = max_f D(f))
R     = irfft2(R̂)
P̂_R(f) = sqrt(D(f)) / F_R,  F_R = sqrt(Σ_j F²_j/σ²_j)   # coadd PSF (Eq. 10)
```

Properties (Paper II §IV, §VIII — verified in text):
- Noise: every frequency of `Ŝ` is uncorrelated; after dividing by `sqrt(D)` the noise is **equal-variance and uncorrelated** → `R` is a *proper image* (standard analysis codes run on it unchanged).
- PSF: `P_R` is as sharp or sharper than the best input PSF (numerator/denominator both scale with |P̂_j|, triangle inequality → numerically stable, no division by near-zero; unlike naive deconvolution).
- Sufficiency: `{R, P_R, F_R}` is a sufficient statistic for any constant-time measurement/hypothesis test (Fisher-Neyman proof, Paper II §V).

**Why not the unwhitened form.** Some community implementations divide by `D(f)` (→ delta PSF, deconvolution; noise = 1/D per frequency grows unbounded). Paper II explicitly rejects this (Homrighausen et al. 2011 critique, §I/§IV). We ship Eq. 7 with the ε floor.

**Reduction property (golden anchor).** If all `P_j` are identical (symmetric), the matched filters cancel and `R` ≡ inverse-variance weighted mean of the frames up to the PSF-centroid shift (digest 11 §1 special case). This is the required parity anchor vs `opt_wmean`.

**Image-space equivalent for small kernels** (CPU reference, tile-compatible; no FFT):

```
Num(x) = Σ_j (P̃_j ⊗ M_j)(x) / σ²_j(x)
Den(x) = Σ_j (P̃_j ⊗ P_j)(x) / σ²_j(x)      # cross-correlation of PSF with itself
R_im(x) = Num(x) / sqrt(Den(x)) · g(x)      # g: per-pixel normalization matching Eq. 7
```

Kernel support = PSF cutout (≤15 px) → local operators (Paper II §VIII: allows slowly-varying per-frame PSF). For per-pixel variance maps use the pre-whitening approximation: `M_j/σ_j(x)` and `P_j/σ_j(x)` (valid when PSF smooth vs σ map; digest 11 §1).

### 2.4 Data-driven noise (PCD σ maps — E22)

Variance model (ADU²), per-frame per-pixel (CMOS Poisson+Gaussian, digest 11 §3; current combiner convention `fits_stack.py:1159-1161`, `backends.py:1312-1314`):

```
σ²_j(x) = read_noise² + gain · max(level_j(x) + bias, 0)      # level from calibrated frame(s)
```

- **`noise_source="model"` (default):** `level` = per-pixel robust winsorized median across frames (already computed by `opt_wmean`; one shared level map → weights decoupled from per-frame noise realization → unbiased). Frame-varying factors only through `F_j` (frames normalized in B4).
- **`noise_source="measured"` (E22 experiment):** empirical per-frame local σ from star-masked regions (Z&O recommendation: fit Gaussian to pixel-value histogram in 256×256 blocks, reject top 10% of pixel values — Paper II §VII) → mesh/interpolate → per-frame σ map. Catches registration-residual/sky-drift excess the model ignores (documented: `DESIGN_SENTINEL_STACKING.md` §1b iii).
- **`noise_source="hybrid"`:** model × per-frame calibration factor `c_j = measured_σ²_j / model_σ²_j` (clamped 0.5–2).

E22 = run `measured` vs `model` on the 825-frame set; gate: measured σ map re-estimated from stack residuals must match prediction within 15% (extend §1.6 “noise floor” gate).

### 2.5 Rejection before coadd (Paper I §VI — requirements)

Proper coadd is a *summation* operator — NOT robust to outliers (CRs, hot pixels, trails). Winsorizing/median on the matched-filter scores is not a valid substitute (weights differ; weighted median exists but is subtle). Design: artifacts are removed **before** coadding — reuse existing per-frame rejection/cosmetic outputs as NaN masks (cosmetic correction + sigma-clip/CR masks + sentinel repair band when present); masked pixels get weight 0 in `Num`/`Den` accumulators. A CR on a frame does not corrupt the coadd because its matched-filter response is spread over the PSF kernel — but it must still be masked to avoid biased residuals in the wings.

### 2.6 Trigger: is FWHM CV >10% enough? (plan §2.5, adjudication #2)

Primary metric (already available from `quality/`):

```
fwhm_j = median over isolated stars (per frame)
CV = robust_MAD(fwhm_1..N) / median(fwhm_1..N)     # MAD-based CV, not σ/μ (star outliers)
```

Decision: `CV > 0.10 → proper coadd`, else `opt_wmean` + winsorized (spec §2.5).

**Sufficiency analysis (verdict: keep as primary, add two cheap supplements):**
1. FWHM CV is a *width-only* proxy. The information loss formulas (Paper I App. D) are driven by the ratio `k = s_used/s_true` — width mismatch is exactly what CV measures, so CV>10% ⇒ expected survey-speed loss from a single-filter coadd ≥ (2·1.1/(1.1²+1))² ≈ 0.3% (Eq. 31-32); with CV 20–40% the loss is 3–15%. Good primary signal.
2. **Supplement A (shape anisotropy):** elliptical/rotating PSFs (field rotation, tilt) are invisible to width CV. From the same star fits, add `ellip_disp = robust_MAD(ellipticity magnitudes)` and use `max(CV_fwhm, ellip_disp) > threshold` (thresholds: 0.10 / 0.08).
3. **Supplement B (noise non-uniformity):** the trigger must also force per-pixel σ maps when noise varies spatially: `γ = robust_std(local_σ_mesh)/median(local_σ_mesh) > 0.25` on the reference frame → combine with measured/hybrid noise regardless of PSF state (affects both opt_wmean and coadd weights).
4. Guards: require ≥8 frames and median registration response above its `registration_min_quality` (poor alignment turns matched filtering into a loss; don't silently degrade — select opt_wmean loudly with reason string).
5. E21 override: if E21 evidence on the canonical set shows proper coadd winning on stacks that *do not* cross CV>10%, the threshold is a config default (promotable, per adjudication “conditional → default” concession).

### 2.7 When proper coadd beats mean/median (answer, from Paper I/II)

- vs **unweighted mean**: always when noise/transparency differ (BLUE argument, Paper I App. B); proper coadd adds the PSF term.
- vs **median**: median is only better under >5% contamination (digest 11 §4.4); proper coadd beats it for sensitivity whenever PSFs vary and contamination is handled up front; combining both is wrong (median of matched-filter images is seeing-biased, Paper I §VI).
- vs **opt_wmean** (the actual competition): opt_wmean is BLUE `iff` PSFs are identical (scalar per-pixel weights). With FWHM CV >10%, the matched filter per frame recovers 5–25% survey speed (Paper I §VII.2 table: 8–18% over [7]/[16] weighting; Paper II same on 4 PTF datasets). The gain is exactly the variance of PSF mismatch — this is the quantitative basis of the trigger.

---

## 3. Data flow

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | calibrated frames (post-B4 normalize) | `(3,H,W)` channels-first or `(H,W)` mono | float32 | NaN = rejected/masked pixels |
| PSF fits | per-frame `P_j` cutouts | `(N, K, K)` | float32 | K=15 odd; Moffat/Gaussian/empirical; fit on debayered-brightest-channel? — per channel if RGB |
| variance | per-frame σ maps | `(N, H, W)` (or shared level map) | float32 | model/measured/hybrid (§2.4) |
| transparency | `F_j` | `(N,)` | float64 | from B4 normalization factors (or PSF-flux zero points, see Q2) |
| filter | `P̃_j ⊗ M_j` | `(N, H, W)` processed in tiles | float32 | kernel cross-correlation; halo padding |
| accum | `Num`, `Den` | 2 × `(H,W)` | float64 | Kahan/Neumaier float64 accumulation (doctrine §6) |
| out | `R` coadd | `(3,H,W)` | float32 | flux-like units; channels-first for CLI |
| sidecar | `P_R`, `σ_R`, trigger JSON | `(K,K)` + `(H,W)` + JSON | float32 | PSF cutout + measured output-noise map + decision/provenance |

Layout invariant: channels-first CLI (`(3,H,W)`), channels-last GUI (`(H,W,3)`) — same split as existing combiners; postprocess assumes channels-first. NaN propagation: pixels with <1 valid frame in the kernel footprint → NaN.

---

## 4. File map

| File | Change |
|---|---|
| `src/astrostack/combine/proper_coadd.py` | **NEW.** Pure xp-agnostic core: `proper_coadd`, `measure_frame_psf` (wraps `quality/psf.py` fits), `agg_psf_stats`, `decide_combine_mode`, `estimate_local_sigma_map` (measured/hybrid), `compute_coadd_psf` |
| `src/astrostack/combine/__init__.py` | **NEW.** Exports + `ProperCoaddParams` dataclass |
| `src/astrostack/fits_stack.py` | EDIT. Add `"proper_coadd"` + `"auto"` to the combine-method registry (`:254-315`); auto mode runs the trigger before combine; `proper_coadd` plugs beside `_OptWMeanTileCombiner` (same tile-buffer profile; halo-padded tiles); header cards `COADD=1/COADDPSF/COADDNS` + trigger JSON path |
| `src/astrostack/gpu/stacking_gpu.py` (+ `backends.py` CudaBackend) | EDIT. `proper_coadd_combine` — batched FFT route (CuPy `rfft2`/`irfft2`, float64 accum on complex spectra), GPU PSF-fit/download path reuses `registration_gpu` patterns; fallback loud |
| `src/astrostack/cli.py` | EDIT. `--combine` choices += `proper_coadd|auto`; `--combine-noise model|measured|hybrid`; `--coadd-psf-size/--coadd-eps`; help text |
| `src/astrostack/integration/pipeline.py` | EDIT. GUI pipeline: auto-mode trigger (uses `quality/fwhm.py` + registration telemetry), pass-through to the GUI stacker |
| `tests/test_proper_coadd.py`, `tests/test_proper_coadd_gpu_parity.py` | **NEW.** Golden vectors (§8) |
| `tests/test_combine_methods.py` | EDIT. Register `proper_coadd` in the methods matrix + `auto` decision tests |
| `scripts/inject_recover_proper_coadd.py` | **NEW.** E21 injection-recovery driver (mirrors `inject_recover_ring.py`) |

Out of scope (separate cards): drizzle interaction (inherits NaN masks automatically), Bayer-domain coadd (dwarf3 mode, plan §2.5 — deferred), PSF photometry iteration (Paper I Eq. 36, Q6).

---

## 5. Interfaces (pure, xp-compatible)

```python
# combine/proper_coadd.py — numpy/cupy-agnostic via module-level `xp` + backend FFT dispatch

@dataclass(frozen=True)
class ProperCoaddParams:
    psf_size: int = 15                  # odd cutout; kernel support
    psf_model: str = "moffat"           # "moffat" | "gaussian" | "empirical"
    n_psf_stars: int = 20               # isolated bright stars used for PSF fit
    psf_fit_plane: str = "luma"         # "luma" | "green" | "per-channel"
    eps_floor: float = 1e-3             # relative floor on D(f): eps·Dmax
    fwhm_cv_threshold: float = 0.10     # trigger A (original spec)
    ellipticity_disp_threshold: float = 0.08   # trigger supplement A
    noise_nonuniformity_threshold: float = 0.25 # trigger supplement B
    noise_source: str = "model"         # "model" | "measured" | "hybrid"
    sigma_mesh_block: int = 256         # local-σ block size (Paper II §VII)
    sigma_mesh_upper_reject: float = 0.10  # drop top 10% pixel values per block (Z&O)
    hybrid_clamp: tuple[float, float] = (0.5, 2.0)
    min_frames_for_trigger: int = 8
    accum_dtype: str = "float64"
    fft_backend: str | None = None      # None = xp default; "pyfftw" | "scipy"

def measure_frame_psf(frame: xp.ndarray, stars: list, *, params) -> PSFFitResult: ...
def agg_psf_stats(results: list[PSFFitResult]) -> PsfHeterogeneity:
    """robust CV of FWHM, ellipticity dispersion, PA dispersion, n_stars_used."""
def decide_combine_mode(hetero: PsfHeterogeneity, *,
                        noise_nonuniformity: float | None = None,
                        n_frames: int, registration_ok: bool,
                        params) -> CombineDecision:
    """CombineDecision.mode ∈ {"opt_wmean","proper_coadd"}, .reason, .metrics."""
def proper_coadd(frames: xp.ndarray, psfs: xp.ndarray,
                 transparencies: xp.ndarray, variances: xp.ndarray, *,
                 params) -> ProperCoaddResult:
    """frames (N,H,W) or (C,N,H,W); variances (N,H,W) or shared (H,W).
    Returns coadd (H,W)/(C,H,W), P_R (K,K), sigma_R map (H,W), n_valid, meta."""
def compute_coadd_psf(psfs, transparencies, variances, *, params) -> xp.ndarray: ...
def estimate_local_sigma_map(frames_star_masked: xp.ndarray, *,
                             block: int = 256, upper_reject: float = 0.10,
                             interpolate: str = "bilinear") -> xp.ndarray: ...
```

Decision output is explicit and recorded (`CombineDecision` JSON): the user always sees why a mode was chosen — no silent switching.

---

## 6. Params & defaults

| Param | Default | Source (paper/measured) |
|---|---|---|
| `fwhm_cv_threshold` | 0.10 | plan §2.5 (adjudication #2) |
| `ellipticity_disp_threshold` | 0.08 | new; same rationale as CV (Paper I App. D) |
| `noise_nonuniformity_threshold` | 0.25 | new; E22 calibration on M45/825f |
| `eps_floor` | 1e-3 · Dmax | digest 11 §1 (guard D≈0 bands) |
| `psf_size` | 15 px | Seestar FWHM 3–8 px → 2–3× kernel margin |
| `psf_model` | moffat (β=4.765 convention per R4) | existing `quality/psf.py` (Siril convention) |
| `sigma_mesh_block` | 256 | Paper II §VII (256×256 arcsec² blocks) |
| `sigma_mesh_upper_reject` | 0.10 | Paper II §VII (top 10% pixel values rejected) |
| `hybrid_clamp` | [0.5, 2] | fresh; tune via E22 |
| `min_frames_for_trigger` | 8 | digest 11 §4.2 (small-N) |
| gain 19.4183 / bias 1018.3 / read-noise 0 | from calibration library (docs/09_HANDOFF.md:58) | same convention as opt_wmean |

---

## 7. Edge cases

- **All PSFs identical** → must reduce to IVW (golden test; §8 G1).
- **Undersampled / tiny FWHM (<2 px)** → kernels alias; use empirical PSF (not analytic) if fit width <1.5 px; warn if `psf_fwhm < 1.5` on >50% frames (coadd gain small, opt_wmean fine).
- **Bright stars / source-dominated noise** → background-dominated assumption breaks: weights slightly off; bounded (Paper I §IV: wrong T₀ by 2× costs ≤1% survey speed). No blocking; document. Exact photometry = Paper I Eq. 36 iteration (Q6).
- **Saturated cores** (65535) → masked by existing `saturation_limits` path; kernel footprint over saturation gets NaN coverage → NaN output only where truly no data.
- **NaN/coverage** → masked pixels weight 0 in Num/Den; output NaN where <1 valid sample in footprint; halo padding at tile edges restores full-kernel context.
- **Frame with failed PSF fit** (<n_psf_stars stars) → loud reject-from-coadd? No: use the *ensemble median PSF* for that frame + telemetry `coadd_psf_fallback`; if >50% frames fall back → trigger degrades to opt_wmean loudly (reason string).
- **Zero variance pixels** (dead/zero-level) → floor `σ² ≥ gain·1e-6` (same as opt_wmean) so weights stay finite.
- **Register residual excess** → if median registration response below `registration_min_quality` → choose opt_wmean loudly (do not coadd poorly aligned frames).
- **Very large N (825+)** → FFT batch route; per-tile halo memory accounted in `_stack_tile_shape`.
- **Empty/one-frame stacks** → proper coadd with N=1 ≡ matched filter of one frame (valid); trigger still runs, coadd harmless; n_frames<8 → default opt_wmean.

---

## 8. Test plan

House rule: golden vectors + CPU/GPU parity are the primary evidence. All tests run with `py -3.13 -m pytest`.

| # | Gate | Test | Criterion |
|---|---|---|---|
| G1 | Reduction to IVW | Synthetic 10 frames, identical Gaussian PSF (FWHM 4 px), known σ map: proper coadd vs `opt_wmean` (same variance model) | max rel |Δ| ≤ 1e-4 (allclose) |
| G2 | Theoretical S/N | Synthetic: 20 frames, FWHM uniform 2–6 px, sky/transparency per Paper I §VII.1; inject faint-star grid; measure recovered S/N vs Eq. 54 (Paper I §V) | median S/N ratio ∈ [0.98, 1.02] |
| G3 | Trigger | Constructed sets: CV=3% (→opt_wmean), CV=15% (→proper_coadd), ellipticity-only (→proper_coadd via A), noise-nonuniformity-only (→measured σ) | decision + reason strings exact |
| G4 | Injection-recovery (E21) | `scripts/inject_recover_proper_coadd.py` on variable-seeing synthetic + M45/825f subset: recover ring stars final SNR 3–10 | flux ±5%; proper coadd ≥ opt_wmean detection S/N (median ratio ≥1.0, target +5–25% under CV>10%) |
| G5 | E22 σ maps | Known-gain synthetic; `measured` σ vs truth | median rel error ≤ 10%; hybrid clamped |
| G6 | Rejection-first | CR/trail injected in 1 frame; with pre-mask + coadd vs without | with: clean (≤0.5σ residual); without: documented, non-fatal |
| G7 | GPU parity | Same tiles CPU vs CUDA (batched FFT route) | max rel |Δ| ≤ 1e-4 (float64 accum); decision JSON identical |
| G8 | Determinism | Same input, 2 runs | bitwise identical outputs (fixed frame order, float64 accum) |
| G9 | Noise floor gate | §1.6 “noise floor”: local MAD smooth patch vs N curve | falls with N; σ_R map predicts patch std within 15% |
| G10 | Cost gate | 825f wall `--combine auto` (trigger→proper_coadd path) | ≤ 3× opt_wmean wall (telemetry phases) |

---

## 9. Perf budget

Machine: RTX 5060 (16 GB), `py -3.13`, CuPy 14.2, GPU default (H2-1 warp parity). Targets:

| Route | Budget | Anchor |
|---|---|---|
| CPU reference (image-space kernels) | ≤ 5× CPU opt_wmean | 825f × 3000²×3: opt_wmean CPU ~90s ⇒ coadd ≤450s (reference only, not default) |
| GPU batched FFT (default) | ≤ 3× GPU opt_wmean | opt_wmean GPU on 825f ~25–30s ⇒ coadd ≤90s |
| Trigger overhead (per frame: PSF fit on ≤20 stars + FWHM/CV) | ≤ 60 ms/frame | already ~free via quality pipeline |
| PSF fit + aggregate | ≤ 5s on 825f | parallelizable on 20 stars/frame |

Fused route (T2, later): matched filter inside the fused warp+combine kernel is deferred (kernel support small but needs per-frame PSF in registers; candidate for a second T2 pass once the combine kernel is welded). Not in this card's budget.

---

## 10. Fallback policy

No silent fallback (doctrine §5). Explicit ladder:

1. GPU failure / OOM in `proper_coadd_combine` → `BackendError` → host path re-run (existing pattern), telemetry `coadd_gpu_fallback`.
2. Trigger data insufficient (n_frames<8, PSF fit <50% frames, registration response low) → `opt_wmean` chosen **with** `CombineDecision.reason` recorded in header/JSON (never implicit).
3. `noise_source="measured"` fails (mesh degenerate) → downgrade to `model` loudly (reason string), not silent.
4. ε floor engaged at >5% of frequencies → warn `coadd_eps_engaged` (high-frequency noise amplification capped); keep output, flag against G9.
5. Feature absent (no `quality/psf.py` fit) → `proper_coadd` errors loudly rather than approximating with a Gaussian (exception: ensemble-median fallback per §7 with telemetry).

---

## 11. Open questions

- Q1 (blocks G10): FFT-route vs kernel-route on GPU for K=15 vs K=31 — microbench before freeze; FFT batch wins at large K only. Evidence: perf bench on 825f.
- Q2 (blocks G2): `F_j` source — B4 normalization factors (median-based) vs PSF-flux zero points (Paper II §VII warns aperture-based zero points are seeing-dependent). If B4 normalization is aperture/median-based, recompute F_j from matched-star PSF fluxes. Evidence: compare both on M45.
- Q3 (blocks G5): measured-σ block size vs field structure on Seestar (vignetting FPN) — 256² blocks may be too small on 3000² fields; sweep 128/256/512.
- Q4 (blocks G4): E21 needs the canonical “variable-seeing” subset of the 825-frame set (FOCUSPOS/CCD-TEMP drift documented) — define the subset up-front with the data owner; else E21's conclusion is dataset-inconclusive.
- Q5 (blocks G1): exact image-space equivalent of Eq. 7 with per-pixel σ — validate the pre-whitening approximation numerically on synthetic non-uniform σ maps (Paper II §IV relies on smooth σ).
- Q6 (deferred): Paper I Eq. 36 PSF-photometry iteration for bright flux (source-noise term) — only if photometric precision becomes a requirement; for stacking/display the background-dominated form suffices.
- Q7 (trigger calibration): after E21 runs, revisit `fwhm_cv_threshold=0.10` and the two supplements with measured loss curves (promote/demote as evidence dictates — adjudication #2 stance).

---

*Sources:* Zackay & Ofek 2017a, ApJ 836,187 — arXiv:1512.06872 (https://arxiv.org/abs/1512.06872); Zackay & Ofek 2017b, ApJ 836,188 — arXiv:1512.06879 (https://arxiv.org/abs/1512.06879); Foi et al. 2008 (Poisson-Gaussian); NIST EDA handbook 1.3.5.17; plan v5 §2.5/§11 item 12; digests 11/22/24/25; `DESIGN_SENTINEL_STACKING.md` §1b.
