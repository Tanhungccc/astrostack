# Research Card 38 — Master-Frame Preparation (bias/dark/flat + dark optimization) & E25 Auto-Exclusion

- Date: 2026-11-07 · Status: draft (for team review)
- Target phase: P1–P4 calibration chain + E-gates · Plan ref: v5 §2.1 (Calibration), §2.4 (Normalization/E25)
- Primary digests: `research_20261106/41_pr2_pr3_implementation_cards.md` PART B (E25 impl card); `16_seestar_data_reality.md` (M45 dawn ramp); `22_validation_standards.md` §1.4 E25; `26_clean_code_doctrine.md`; `27_doctrine_red_critique.md`
- Sources verified live: Siril `src/core/preprocess.c` (GitHub mirror `gnthibault/siril`, master, fetched 2026-11-07), `src/core/command.c`, `src/stacking/stacking.h`, `src/gui/preferences.c`, Siril FAQ (siril.org/faq), Siril readthedocs Commands.html, astrobackyard.com/how-to-take-flat-frames, en.wikipedia.org/wiki/Shot_noise

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

# PART 1 — MASTER-FRAME PREPARATION (bias/dark/flat + dark optimization)

## 1. Goal

Make AstroStack's calibration chain complete and **quality-gated**: (a) document the state of the already-built master creation + application (CLI out-of-core + GUI integration), (b) close the only algorithmic gap vs Siril — **per-frame noise-minimizing dark optimization (golden-section search)**, as an opt-in sibling of the existing exposure-ratio dark scaling, with a frozen policy, pure core, and test plan per doctrine 26.

## 2. Siril reference (verified in source, 2026-11-07)

### 2.1 Dark optimization — golden-section search (`src/core/preprocess.c`)

**Objective — `evaluateNoiseOfCalibratedImage` (`preprocess.c:43-88`)** — runs on a **512×512 square centered in the image**:

```
dark_scaled = dark * k                      (soper OPER_MUL, line 61:66)
residual    = raw − dark_scaled             (imoper OPER_SUB, line 67)
noise(k)    = Σ_channels σ_channel / normValue_channel
              (statistics(STATS_SIGMEAN) on the centered square; normValue = mean)
```

**Search — `goldenSectionSearch` (`preprocess.c:91-128`)**:

```
GR = (√5 − 1) / 2 ≈ 0.618            (#define GR, line 90)
interval [a=0, b=2];  tol = 1e-3      (lo=0, up=2 passed from darkOptimization, line 173)
c = b − GR·(b−a); d = a + GR·(b−a)
f(c)==f(d) → return 1.0;  f<0 (error) → return −1.0
loop: f(c)<f(d) → b=d, d=c, fd=fc, c=… ; else a=c, c=d, fc=fd, d=…
stop when |c−d| ≤ tol → return (a+b)/2
```

- Iteration cost: interval 2 / tol 1e-3 ⇒ ≈ log(2000)/log(1.618) ≈ 16 function evaluations per frame (2 initial + ~14), each = 2 full-image copies + one subtract + stats on 512×512.
- **Where it runs** — per frame, inside the per-image hook: `prepro_image_hook` (`preprocess.c:275-278`): `if (use_dark_optim && use_dark) darkOptimization(fit, prepro)`. Then the ordinary dark subtraction is **skipped** (`preprocess.c:133-134`: `!args->use_dark_optim`), because the optimized dark is already subtracted.
- **Flags** — CLI: `calibrate … -opt` sets `use_dark_optim = TRUE` (`command.c:3784`); GUI: "Optimization" checkbox next to the master-dark field, sensitive only when dark is enabled (`gui/callbacks.c:548-562`). Docs (readthedocs Commands.html): "`-opt` … requires the supply of bias and dark masters, and automatically calculates the coefficient to be applied to dark, or calculates the coefficient thanks to the exposure keyword with `-opt=exp`". FAQ: *"The correct way to process these images is to use dark optimisation in Siril, which scales the level of the dark to the level of additive noise in the image, simulating a master dark made at a different temperature"* — i.e. the canonical use case is **non-cooled cameras** (dark current drifts with temperature); requires a **calibrated (bias-subtracted) master dark**.
- **K0 semantics**: optimal dark scale in [0, 2]; k0=1.0 means plain dark; k0 < 1 means the dark is over-level (e.g. warmer dark temperature), > 1 under-level. No fallback beyond k0<0 → error (raise, no silent path).

### 2.2 Flat normalization (`preprocess.c:204-240`)

- Default `normalisation = 1.0` (`command.c:3809`); with `autolevel`, normalization = **mean of the central 1/3×1/3 area** of the flat (vignetting-robust), plus dtype conversion factors for 16-bit↔float (`preprocess.c:216-238`). Flat apply = `raw / flat * normalisation` (`preprocess.c:146-152`, `siril_fdiv`).
- Preprocessing order (verified `preprocess.c:132-154` + `prepro_image_hook`): **bias → dark (or dark-optim) → flat → cosmetic → debayer**.

### 2.3 Master combination (Siril stacking engine)

- Stack methods enum: `STACK_SUM/MEAN/MEDIAN/MAX/MIN` (`src/stacking/stacking.h:22-27`); rejection enum `PERCENTILE/SIGMA/MAD/SIGMEDIAN/WINSORIZED/LINEARFIT/GESDT` (`stacking.h:32-37`); documented default rejection = **WINSORIZED** (`gui/preferences.c:138`). Masters are produced by stacking calibration frames (median typical; sigma-clip rejection available) — no dedicated tiled-master path in Siril (whole-frame in memory).

## 3. AstroStack current state (verified in code, 2026-11-07)

| Chain step | CLI / out-of-core | GUI integration pipeline |
|---|---|---|
| Master creation | `src/astrostack/calibration.py::create_master` (:144-470): tiled **median** (default) or mean, disk-backed float32 scratch; `reject_saturated` → integer-ceiling samples NaN'd; header `CALTYPE/CALMETH/NCOMBINE/CALDEV/DBIASINC/SATREJ`; `_validate_matching_exposures` (:98-141) enforces ≈equal EXPTIME/EXPOSURE for dark/flat (rel 1e-3); `_read_headers` (:63-95) enforces BAYERPAT/BUNIT/INSTRUME/GAIN (+FILTER for flats) consistency and rejects inputs already marked CALTYPE | `src/astrostack/integration/pipeline.py::_make_masters` (:569-578): in-memory plain `np.median` per kind; no I/O guard, no headers, no exposure validation |
| Apply (order) | `fits_stack.py` tile pipeline: bias → dark → flat (`backend.calibrate_frame`, `backends.py:377-410` CPU / :829-910 GPU) | `_load_calibrated`/`_load_image_with_cfa` (:645-706): **dark-first guard** (dark covers bias; bias used only when no dark), then flat division |
| Dark bias semantics | `DBIASINC` header + `dark_bias_subtracted` flag; bias-inclusive dark ⇒ dark alone subtracts both (:4105-4123) | Always treats dark as bias-inclusive (documented guard comment) |
| Dark scaling | ✅ exposure-ratio linear scale: `dark_scale = light_exposure / dark_exposure` when exposures mismatch within 1e-3 (`fits_stack.py:4675-4691`), applied `dark_tile * scale` before calibrate (:2825-2826, :3106-3107). **This is exactly Siril `-opt=exp`** | ❌ none (flat exposure model) |
| Dark optimization (golden section) | ❌ **missing — the gap** | ❌ missing |
| Flat normalization | ✅ `flat_mean` = mean over finite positive bias-corrected flat pixels, computed tiled (`fits_stack.py:4930-4951`); divide `calibrated * flat_mean / corrected_flat` with NaN where invalid (`backends.py:397-404`) | ✅ `flat_mean = mean(flat)`; `image / (flat/flat_mean)` (:666-671) |
| Auto-exclusion E25 | ✅ `auto_exclusion.py` + `fits_stack.py:4330-4420`, before normalize & reference (Part 2) | ❌ not wired |

**Gap list (actionable):**
1. **Dark optimization (Siril `-opt` equivalent)** — missing in both paths; only exposure-ratio scaling exists. This is the headline item of this card.
2. **Per-frame vs per-stack**: Siril optimizes per frame; AstroStack's exposure scaling is one scalar per stack. A per-frame golden-section pass is the parity-correct upgrade.
3. **Dark current model nuance**: scaling dark by exposure assumes dark current is linear in time (true to first order) and ignores temperature drift; golden-section covers the temperature error *and* exposure error jointly — that is its value for non-cooled cameras.
4. GUI path: no exposure validation, no DBIASINC metadata, no dark scaling, no E25 — acceptable as a light path but should log provenance; do not silently pretend parity (doctrine 26 §7).

## 4. Proposed design — dark optimization `quality/dark_optimization.py` (new, pure)

**Contract (mirror Siril but xp-compatible + deterministic):**

```python
@dataclass(frozen=True)
class DarkOptimParams:
    lo: float = 0.0            # Siril lo (preprocess.c:170)
    hi: float = 2.0            # Siril up
    tol: float = 1e-3          # Siril tol (preprocess.c:174)
    square: int = 512          # Siril SQUARE_SIZE (preprocess.c:40)
    max_eval: int = 40         # safety bound (golden ≈16; parity guard)
    policy_id: str = "darkopt-v1"

def dark_noise_objective(raw: xp.ndarray, dark: xp.ndarray, k: float,
                         square: int = 512) -> float:
    """Σ_channels σ/norm on centered square of raw − k·dark. Pure, [verified] Siril."""
def golden_section_dark_scale(raw: xp.ndarray, dark: xp.ndarray, *,
                              params: DarkOptimParams = DarkOptimParams()) -> float:
    """Return k0 ∈ [lo,hi]; raise StackError if degenerates (fc==fd → 1.0,
    f<0 → error) or after max_eval. Never silent (doctrine 26 §5)."""
```

- **When to run (frozen policy)**: opt-in `--dark-optim` (CLI) / config flag (GUI). Requires a **bias-subtracted dark master** (`--dark-bias-subtracted`) — enforce with the same loud error pattern as `fits_stack.py:3907-3908`; without it, raise `StackError("dark optimization requires a bias-subtracted dark master")` (Siril FAQ: calibrated dark required).
- **Where it hooks (CLI out-of-core)**: after master loading, before the tile loop — compute per-frame k0 over the **1/4-downsample full-frame read** (reuse the E25/`collect_ramp_stats` read pattern) and pass per-frame `dark_scale` into the existing `dark_tile * scale` path (`fits_stack.py:2825`). Per-frame k0 keeps the tiled pipeline and adds one downsample read.
- **Perf budget** (RTX 5060 laptop, Ryzen 9, 4K frame): objective on 512×512 ≈ few ms; 16 evals + 1/4-downsample read ≈ **≤ 60 ms/frame CPU**; GPU not needed (tiny) — CPU-only, no CuPy work. This is a per-frame cost only when `--dark-optim` is set.
- **Fallback policy**: if the objective can't be evaluated (NaN/Inf in raw or dark), raise with reason; never fall back to exposure-ratio silently. `k0 == 1.0` from the `fc==fd` short-circuit is a *result* (dark exactly right), not a silent fallback.

## 5. Test plan (new `tests/test_dark_optimization.py`)

1. **Golden vector 1**: synthetic raw = sky + 1.3·dark + shot noise ⇒ `k0 ≈ 1.3` (err ≤ 0.05). FP-exact fixture (no noise) ⇒ k0 exactly 1.3 within tol.
2. **Golden vector 2**: raw = sky + 0.7·dark ⇒ `k0 ≈ 0.7`.
3. **Parity**: k0 from 1/4-downsample path vs full-frame path ≤ 0.05 (reads must not change the winner).
4. **Degenerate**: dark all-NaN ⇒ StackError; flat raw (no noise) ⇒ k0 = 1.0 (Siril `fc==fd`).
5. **Per-frame behavior**: 30-frame synthetic with a monotone dark-current drift ⇒ per-frame k0 tracks the drift; stack background stays flat.
6. **Gate interplay**: `--dark-optim` + `--dark-bias-subtracted` required; wrong combination raises (no silent run).
7. **Determinism**: two runs → identical k0 + sha256 of stack.
8. **E13 parity anchor**: CPU k0 identical across repeated runs (no GPU path).

## 6. Params & defaults (table)

| Param | Default | Source |
|---|---|---|
| `lo`, `hi` | 0.0, 2.0 | Siril `preprocess.c:170` [verified] |
| `tol` | 1e-3 | Siril `preprocess.c:174` [verified] |
| `square` | 512 | Siril `SQUARE_SIZE` `preprocess.c:40` [verified] |
| objective | Σ σ/normValue | Siril `evaluateNoiseOfCalibratedImage` [verified] |
| gate | requires bias-subtracted dark | Siril FAQ [verified] |

## 7. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| D1 | CFA color cameras: objective sums channels — verify per-channel σ/norm is the right mix for Bayer (vs green-only). | Synthetic CFA run, compare k0 vs mono ground truth | `--dark-optim` freeze |
| D2 | Interaction with cosmetic correction ordering (Siril runs cosmetic *after* dark-optim subtract). | F50 subset run both orders | hook placement freeze |
| D3 | Should k0 be cached by (dark master sha256, sensor temp) across runs? | telemetry over M45 | later optimization only |

---

# PART 2 — E25 AUTO-EXCLUSION (dawn-ramp gate)

## 8. State: implemented, frozen rule v1 (verified 2026-11-07)

The plan's "auto-exclusion policy" is **already implemented and gated** (card 41 PART B; `quality/auto_exclusion.py`); E25 gate = **PASS with auto-exclusion; warn-only = FAIL** (adjudication ruling 3). Verified wiring:

- **Rule v1 frozen** (`auto_exclusion.py::ExclusionPolicy`, :86-110): `M*` = median of per-frame `star_masked_median`; **R1 (level)**: exclude iff `star_masked_median_i > 10×M*`; **R2 (monotone ramp)**: trailing `W=12` frames (min 8), fire iff `spearmanr(index, median_series) ≥ 0.9` AND `p ≤ 0.05` AND `max(median over W) > 3×M*`; excluded set = monotone tail after last frame with `median ≤ 1.5×M*` (onset = that index +1). Verdict vocabulary KEEP/EXCL_R1_LEVEL/EXCL_R2_RAMP; empty-stack guard raises `StackError` (:457-461).
- **Gate statistic**: one-pass σ-clipped median over the same 1/4-downsample full-frame read normalize uses (`clipped_median`, :164-189 — clip above only, MAD→σ ×1.4826; degenerate MAD=0 → plain median).
- **Ordering**: runs after `--filter-*` + black/corrupt reject, **before normalize pre-pass and reference selection** (`fits_stack.py:4320-4420`); splices `paths/patterns/frame_weights`; hands per-channel median/MAD pairs to normalize via `ramp_norm_cache` (no re-read); reference = `paths[0]` of the **kept** set.
- **CLI**: `--auto-exclude` (default on), `--keep-ramp-frames` (audit override), `--stats-only` (read-only report, writes nothing) (`cli.py:628-653`, :913-980).
- **Tests** (`tests/test_auto_exclusion.py`, 24 tests): synthetic dawn-ramp fixtures (`test_noisy_long_tail_r2_fires_like_m45`, `test_no_ramp_series_zero_exclusions`, `test_all_frames_ramping_raises_stack_error`), ordering (`test_exclusion_before_reference_selection`), override (`test_keep_ramp_frames_override_preserves_all`), warn-only-fails-by-design (`test_e25_warn_only_mode_fails_gate_by_design`), normalize-cache byte-parity, frozen-defaults.

## 9. Gap analysis vs task brief

| Brief item | Status |
|---|---|
| Threshold numbers | ✅ frozen (10× / 3× / 1.5× / ρ≥0.9 / p≤0.05 / W=12 / min 8) — card 41 §B.2 |
| Monotonic-trend detect (linear fit slope vs Mann-Kendall) | ✅ Spearman rank correlation chosen (frozen). Rationale documented: rank-based ⇒ robust to the nonlinear dawn ramp shape and to a few outlying frames; a linear-fit slope is more sensitive to the ramp's curvature and to the bright tail; Mann-Kendall is equivalent in signal but more code for the same test power — not a v1 requirement. |
| Reference selection interplay | ✅ exclusion precedes reference selection; `paths[0]` of kept set; empty-kept raises |
| Interplay with quality gate | ⚠️ E25 reads *sky-level* stats only (by design: star-masked median). It does not consume star-based quality scores (analyzer/PSF). Acceptable because dawn ramp is detectable from sky level alone; opened as Q1 below. |
| Test plan (dawn-ramp synthetic) | ✅ exists (see §8) with real-data calibration pending: **M45 `--stats-only` run** (card 41 §B.5) is the outstanding evidence item |
| GUI wiring | ❌ GUI pipeline has no E25 hook (same gap as dark optimization) |

## 10. Open questions (E25)

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | Should E25 also consume per-frame star-based quality (FWHM/roundness) to catch "flat-field-brightness" ramps (e.g. Moon rise) that leave star-masked median low? | M45 + a synthetic moon-rise ramp; compare verdicts | optional v2 |
| Q2 | M45 full `--stats-only` run (221f) to confirm frozen thresholds on real dawn ramp — card 41 §B.5 outstanding. | M45 data | threshold freeze (already frozen v1; re-confirm) |
| Q3 | `EXCLPOL` policy_id is stamped; verify telemetry sha256 determinism across runs (doctrine 26 §8). | determinism test | merge |

---

## 11. Summary of recommended next actions (code)

1. `quality/dark_optimization.py` (new, pure, ~150 LOC) + `tests/test_dark_optimization.py` per §5.
2. CLI: `--dark-optim` flag, gate on `--dark-bias-subtracted`, per-frame k0 into `fits_stack` tile path.
3. GUI: wire 1+2 + E25 hook (separate small PR) — provenance logging, no silent parity claims.
4. Run M45 `--stats-only` (E25 Q2) + F50 dark-optim telemetry (D2).

*End of card 38. Read-only research; only this file written. Source snapshots kept under `reports/research_20261107/_src/` (preprocess.c, command.c, stacking.h, preferences.c from siril master, 2026-11-07).*
