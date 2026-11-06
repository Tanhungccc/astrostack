# 41 — Implementation Cards PR2 (PC last-resort + ratio gate) & PR3 (E25 auto-exclusion)

Prep-C freeze · 2026-11-07 · Status: **frozen for implementation**.
Inputs: card `28_research_card_p2_pc_path.md` (primary), digest 13 §4, digest 16 (M45 ramp), `25_adjudication.md` rulings 1+3, `37_build_order_core_map.md` §2 items 7–8 / §4, `22_validation_standards.md` §1.3/§1.4.
**Every line anchor below re-verified against current code on 2026-11-07** (grep/read, not copied from card 28).

---

## 0. Verification deltas vs card 28 (must-read first)

Card 28 was written from memory-adjacent evidence; current-code check found **one structural gap and three anchor corrections**:

| # | Finding | Evidence | Consequence for PR2 |
|---|---|---|---|
| V1 | **A second `RegistrationMethod` enum exists** in `src/astrostack/integration/pipeline.py:49-53` (`AUTO/DFT/STAR_BASED`), and `IntegratedPipeline._ensure_supported_registration` (:766-792) **silently rewrites `DFT → STAR_BASED`** with a note ("DFT method is not implemented — used star-based"). Worse, `_estimate_shift` (:803-830) **hardcodes `register_images(method="star")`** and then **raises** `raise ValueError("Star/RANSAC registration did not produce a reliable match")` when `result.method != "star"` (:819-821). This is a silent-fallback + hard-fail combination that card 28 did not list. | `integration/pipeline.py:49-53, 766-792, 803-830` | PR2 must (a) let DFT through `_ensure_supported_registration`, (b) route the resolved method into `_estimate_shift` (star default; DFT → `"auto"` ladder), (c) accept `method == DFT` in the result check. GUI (`main_window.py:364` reg_map) feeds this enum — the dead `"dft"` mapping revives here, not only in `registration/pipeline.py`. |
| V2 | `gpu/registration_gpu.py:10` does `from astrostack.cfa import _parabolic_offset, _resample_1d` — **cfa privates have a cross-module consumer**. | import line verified | The promotion to `registration/phase.py` **requires import-compat shims in `cfa.py`** (re-import), not just "public API unchanged". |
| V3 | `cli.py:211-219` `--registration-model` (choices `translation|similarity`) is the **out-of-core** stacker path, where translation **already is** PC (`fits_stack.py:2381`). No `phase` choice belongs there; the PR2 CLI change is exclusively `cli_advanced.py --reg-method` (`:195-196` reg_map, `:596-598` choices) + docstring. | cli.py / cli_advanced.py verified | Mission's "registration-model phase re-add" is re-interpreted: **`--reg-method dft` in cli_advanced**, out-of-core flag untouched. |
| V4 | Anchor drift ±2 lines vs card 28: the plausibility guard is `pipeline.py:332-335` (exact), the star-fail raise is `:251-257` (exact, comment at :254-256), `correlation_peak=1.0` at `:371`, stale AUTO comment block `:105-113`, stray `(phase correlation removed)` at `:128`. `ai/agent.py:343-348` also carries policy text "phase correlation is legacy and not recommended" that must be updated to ladder policy. | verified | Frozen anchors below use the verified numbers. |

Also confirmed absent: **no** `auto_exclusion`/ramp-gate code anywhere in `src/` (grep-verified; only cosmetic "ramp" hits in `wavelets.py`/`onnx_denoise.py`), and no `.github/workflows/`. PR3 is genuinely greenfield.

---

# PART A — PR2 CARD: restore PC last-resort path + peak/secondary ratio gate

**Branch name:** `pr2/pc-last-resort` · **Build order:** item 7 of digest 37 (after PR1 fused warp, before PR3) · **Gate:** G1-PC < 0.2 px; E13 GPU parity ≤ 0.05 px; zero silent `(0,0)`; Q9 bias table; peak-gate row (22 §1.3, warn/rt).

## A.1 Goal

Promote the surviving, measured hierarchical PC estimator (out-of-core stacker path) into a pure module `registration/phase.py`, restore `RegistrationMethod.DFT` as **ladder step 3 (last resort)** in the in-memory pipeline behind the peak/secondary ratio ≥ 1.5 gate + existing z-score gate, with typed reject reasons and no silent fallbacks anywhere. Adjudication ruling 1 ladder: star → relaxed floors → (WCS, separate card) → **PC translation-only** → reject-with-reason.

## A.2 Promote, do not rewrite — exact function move list

Source of truth today: `src/astrostack/cfa.py:205-480`. All measured numbers (G1 0.019 px, F50 GPU parity 0.0001 px, 60 px-drift 0.0285 px) were produced by this code — do not touch its math while moving.

| Function | cfa.py lines | Moves to `registration/phase.py` as | Current callers (must keep working) |
|---|---|---|---|
| `_correlation_surface` | 205-226 | `phase_correlate_surface` | `_phase_shift_core`, `_coarse_peak` (cfa), new phase.py |
| `_parabolic_offset` | 229-235 | `parabolic_offset` | **`gpu/registration_gpu.py:10`** (V1 shim), `_refine_peak` |
| `_refine_peak` | 238-275 | `refine_subpixel_guizar_1d` (same body, rename) | `_phase_shift_core`, `estimate_translation_hierarchical` |
| `_resample_1d` | 278-284 | `resample_1d` | **`gpu/registration_gpu.py:10`** (shim), `_refine_peak` |
| `_prepare_phase_image` | 287-315 | `prepare_phase_image` (add `hann: bool = False` kwarg — see A.4) | `estimate_translation`, `estimate_translation_hierarchical` |
| `_coarse_peak` | 347-365 | private in phase.py (used by `estimate_pc_translation`) | only `estimate_translation_hierarchical` |
| `_phase_shift_core` | 164-189 | folded into `estimate_pc_translation` single-stage branch | `_phase_shift`, `_phase_shift_fftw` |
| FFT dispatch `_fft_backend/_rfft2/_irfft2` | 91-146 | stay in cfa.py; phase.py imports them from `astrostack.cfa` (they carry pyFFTW backend selection used by tests) | everything |

**Shim contract (V2):** `cfa.py` keeps module-level names working via
```python
from astrostack.registration.phase import (  # compat shims — one source of truth
    phase_correlate_surface as _correlation_surface,
    parabolic_offset as _parabolic_offset,
    resample_1d as _resample_1d,
    refine_subpixel_guizar_1d as _refine_peak,
    prepare_phase_image as _prepare_phase_image,
)
```
Public `estimate_translation` (:318-344) and `estimate_translation_hierarchical` (:368-480) **stay in cfa.py unchanged** — `fits_stack.py:2381` and `repair.py` (imports `RegistrationEstimate`) depend on them; their superpixel units + ×2 sensor scaling (`fits_stack.py:2382-2390`) are a different contract than the in-memory pixel units (card 28 §3 layout invariant). Back-porting the ratio gate/Hann to the out-of-core estimator is card-level open question C4 — **deferred**, decided by the same fixtures after PR3 (parameter-flagged only if identical ≤0.05 px).

**Plane choice (C3, frozen):** in-memory path extracts the **green channel** for 3-plane input (channels-first `(3,H,W)` → plane 1; channels-last `(H,W,3)` → `[...,1]`), mono passes through. Rationale: AGENTS gotcha (shared-luminance stretch) — luminance is color-cast-sensitive; green matches the out-of-core green-superpixel design. A/B green vs `grbg_green_superpixels` on F50 recorded as evidence; expected delta < 0.1 px (fixture `write_registration_lights` exists precisely because the two grids differ by ~0.1 px artifact, `tests/synth/frames.py:754-767`).

## A.3 Peak/secondary ratio gate — frozen formula

```
ratio    = c_peak / c_second
c_second = max(surface) outside a 2 px (Chebyshev) disk around the wrapped integer peak
accept   iff ratio ≥ PCParams.peak_ratio_min (1.5)  AND  response_z > 0
```
`response_z = (peak − mean)/std` — **the existing z-score gate is retained as the second condition** (current check sites: `cfa.py:178-182`, `:363-364`, `:451-455`; GPU mirrors `registration_gpu.py:644-647, 692-699`). The ratio is **new code** — verified missing everywhere today.

- **Where measured:** on the correlation surface of the **accepted stage** — full-res surface in the hierarchical path (including the strong-zero-lag origin-override case: when origin wins, the peak used for the ratio is the origin 3×3 max, secondary still excludes the ±2 px disk around origin, `cfa.py:430-446` semantics). For the GPU twin the ratio is computed **on-device** from the retained `surfaces` batch (one masked `cp.max` reduction per frame over a disk-masked copy — no full-surface download; the row/column downloads at `registration_gpu.py:704-705` stay as-is).
- **Repurpose:** `RegistrationResult.correlation_peak` (legacy constant `1.0` at `pipeline.py:371`) carries `ratio` for PC results; star-path results keep `1.0`. Gate row digest 22 §1.3 "Peak gate ≥ 1.5 else fail (warn, rt)".
- **Secondary-peak exclusion radius 2 px** (provisional, C2): validated by the F50 ratio distribution + the hand-built two-lobe golden vector; sensitivity check over {1,2,3} recorded in telemetry, do not silently retune.

## A.4 Hann window — default ON + A/B validation plan (C1)

`prepare_phase_image(..., hann=False)` today; `estimate_pc_translation` defaults `PCParams.hann=True` per digest 13 §4.3. GPU `_window` (`registration_gpu.py:52-56`) is dead code — revive behind the same param. **Guard:** skip Hann when `min(H,W) < 512` (card 28 §7.5 — taper eats the ±60 px overlap on small frames).

A/B plan (decision recorded in telemetry `pc_hann` field; flip default OFF only on regression):
1. **E3/G1 synthetic ±60 px** — `write_registration_lights` + `make_frame_shifts(large_drift=60)`, 30 frames, Hann ON vs OFF; gate: mean/max |err| < 0.2 px both arms (expected: both pass; ON must not degrade).
2. **F50 real** (NGC7293 `test150/` staged subset per digest 16; no `probe_f50_parity.py` exists in `scripts/` — the run uses the module-level fixture pattern of `test_firststep_gpu_registration.py`): ratio distribution + accepted-frame count Hann ON vs OFF; accepted-PC rate must stay ≤ ~5 % on this star-rich set.
3. **Q9 subpixel-bias table** — synthetic at Seestar sampling (FWHM 2–2.5 px), shifts swept [0,1) px × SNR {10, 20, 50, 100}; bias vs shift table written to `reports/perf_cpu_gpu/q9_bias_table.json`; pass = per-axis bias < 0.05 px (0.2 px is the freeze gate, 0.05 px is the Q9 *evidence* bar that decides the default `subpixel` method).

## A.5 Ladder wiring (exact insertion points)

**`registration/pipeline.py`** (all anchors verified):
1. `:105-113` — `AUTO` resolves to `STAR_BASED` then DFT **raises** (`ValueError("DFT/phase registration removed; use star-based.")`); `HYBRID` = stars only; stray comment `:128`. Rewrite: `AUTO`/`HYBRID` = full ladder; `DFT` = PC-forced (single call, no star attempt); delete the stale module docstring line "combining DFT and star-based methods" and the `:17` removal comment.
2. `:251-257` — star-fail point. New flow:
   ```python
   attempt = _try(downscale)
   if attempt is None and downscale > 1:
       attempt = _try(1)
   if attempt is None:
       pc_result = _register_phase(ref, mov, pc_params)   # ladder step 3
       # returns RegistrationResult(method=DFT, correlation_peak=ratio,
       #   confidence=min(1, 0.5*ratio + 0.5*min(1, response_z/10)) capped < 0.5,
       #   metadata={"pc": True, "translation_only": True, "pc_response_z": …,
       #             "pc_level": …, "pc_subpixel": …, "reason": "star_match_failed"})
   ```
   PC failure here raises its typed reason (see A.6) — **never** pins `(0,0)`.
3. `:332-335` — plausibility guard (`rot>45°, scale∉[0.7,1.3], |t|>0.8·frame, conf<0.05`). When the star attempt failed **here**, one PC attempt with the same metadata contract (`reason="plausibility_failed"`), plus the **rotation veto**: if the rejected candidate matrix had `|rot| > 2°`, skip PC entirely (card 28 §7.6 — translation-only output on a rotated frame smears stars; Q15 threshold 2° provisional). `abs(dx)>0.8·w` maps to `pc_shift_out_of_bounds` via the tighter `max_shift_frac=0.5` PC bound (kept; card 28 §6).
4. `register_image_list` (:174-188) — today catches everything and pins `(0,0)`; PR2 makes the pin a **documented reject entry**: log the reason string, keep the frame out of the registered list, and report it in the returned translations as a sentinel the caller can filter — matches card 28 §10.3 (rejection list, not silent stack).
5. `integration/pipeline.py` (V1): `_ensure_supported_registration` (:766-792) stops rewriting DFT→star (return the resolved method; unknown still hard-errors); `_estimate_shift` (:803-830) passes the resolved method into `register_images(...)` (star default preserved; DFT/AUTO → ladder) and accepts `result.method == RegistrationMethod.DFT` in the :819 check; PC usage appends to the existing `self._fallback_reasons` list (pattern already present for catalog skips).

## A.6 Typed errors, interfaces, no-silent-fallback

`astrostack/errors.py` has a bare `StackError(RuntimeError)` only. Add:
```python
class PCRegistrationError(StackError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"phase-correlation registration failed [{reason}]: {detail}")
```
Reasons (exact strings, telemetry keys): `pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`. Every estimator-internal failure raises — no downgrade to `(0,0)`, no clip, no ratio override (GPU parity guard `_refine_peak_dft`'s `<3 samples` degrade, `registration_gpu.py:557-565`, becomes a `pc_no_peak` raise in the CPU path and is preserved on GPU with its existing per-frame fallback semantics).

Dataclasses (frozen, per doctrine 26): `PCParams` and `PCEstimate` exactly as card 28 §5 (levels `(4,1)`, `fine_window 8`, `refine_order 32`, `subpixel "guizar1d"`, `hann True`, `peak_ratio_min 1.5`, `saturation_mask False`, `max_shift_frac 0.5`), plus `plane: str = "green"`. `registration/__init__.py` exports `estimate_pc_translation`, `PCParams`, `PCEstimate`.

Sign convention (A1 trap, `gpu/registration_gpu.py:62-69`): PC returns the **measured displacement**; `_register_phase` builds `transform_matrix = [[1,0,dx],[0,1,dy]]` consumed by `_apply_affine` (content moves −t) — exactly one negation end-to-end, guarded by golden vector 10.

## A.7 CLI + dead mappings + README rewrite

- `cli_advanced.py:192-196` — restore `"dft": RegistrationMethod.DFT` in reg_map (comment rewritten: DFT = last-resort ladder rung, gated ≥1.5). `:595-599` — `choices=["auto", "dft", "star"]`, help "dft = FFT phase correlation, last-resort translation-only rung of the auto ladder (peak/secondary ≥ 1.5)".
- Dead mappings **revive for free, verify only**: `ai/agent.py:673` and `:824` (reg_method_map already contains `"dft"`); `gui/main_window.py:364` (reg_map contains `"dft"`). Policy text update: `ai/agent.py:343-348` — agent keeps `reg_method="star"` default but the comment becomes ladder wording (star → auto ladder incl. PC last resort); no behavior change.
- `cli.py:211` `--registration-model` — untouched (out-of-core translation is already PC); help text clarified to say so.
- **README.md:15-22 replacement text** (verbatim to land):
  > Registration ladder (plan v5 §2.3): (1) star triangle + RANSAC affine (primary, `star_alignment.py`); (2) relaxed-floor retries; (3) WCS/restricted plate-solve bootstrap (separate card, in progress); (4) **hierarchical phase correlation, translation-only, last resort** (`phase.py`) — accepted only when the peak/secondary ratio ≥ 1.5 and the response z-score > 0; metadata flags `translation_only: True`, confidence capped < 0.5; skipped when the failed star attempt shows rotation > 2°; (5) reject with a typed reason (`pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`) — a frame that fails every rung is never stacked. `--reg-method dft` forces rung 4 directly. The former "do not reintroduce a DFT branch" note is superseded by BUILD_PLAN v5 §2.3 (adjudication 25 ruling 1).

Also update README "Supported Methods" (:66-70) and `correlation_peak` doc (:76).

## A.8 GPU twin + parity tests

- `gpu/registration_gpu.py`: add `_peak_secondary_ratio_batch(cp, surfaces, rows, cols, radius=2)` (masked reduction, returns per-frame ratio host-side); wire `_window` behind `hann` kwarg of `phase_translation_batch` (default False for the out-of-core path until C4 decides — **the out-of-core GPU path keeps current behavior in PR2** to avoid touching `fits_stack.py` gates); expose `pc_translation_batch` = `phase_translation_batch` alias documented for the in-memory path.
- Extend `tests/test_firststep_gpu_registration.py::test_gpu_registration_estimates_match_cpu_within_005px` (:282-334) with a PC-forced sibling: same fixtures, `use_gpu=True/False` through `_register_phase`, worst |Δ| ≤ 0.05 px **and** ratio parity |Δratio| ≤ 0.05. Existing measured twin parity 0.0001 px (PHASE5_GPU_HIER_PARITY.md §2) is the anchor; regressions here block merge.

## A.9 Test list (PR2)

New `tests/test_registration_phase.py` (card 28 §8 golden vectors, frozen names):
1. `test_pc_integer_shift_7m3_under_005px` 2. `test_pc_half_pixel_shift` 3. `test_pc_subtenth_shift` 4. `test_pc_large_shift_60px` 5. `test_pc_bias_sweep_snr_table` (Q9) 6. `test_pc_sparse_two_star_field` 7. `test_pc_saturated_blob_mask_ab` 8. `test_pc_degenerates_raise_typed_reasons` (all-NaN→`pc_flat_field`; flat→`pc_no_peak`; 200 px wrong-order→`pc_shift_out_of_bounds`; two-equal-peaks→`pc_ratio_below_gate`; **no silent (0,0)**) 9. `test_pc_ratio_two_lobe_excludes_disk` 10. `test_pc_wrap_sign_end_to_end`.

Extended files: `tests/test_firststep_registration.py` → `test_g1_pc_truth_under_02px` (fixture `registration_truth` + `write_registration_lights`, 30-frame drift ≤ 60 px, `method="dft"`), `test_g1_pc_no_silent_zero_shift`, `test_ladder_star_fail_falls_to_pc_with_reason` (3-star frame → method DFT + metadata reason; 0-star blank → typed raise). `tests/test_firststep_gpu_registration.py` → `test_gpu_pc_parity_matches_cpu`. `tests/test_integration_registration.py` → `test_integrated_pipeline_dft_not_silently_rewritten` (V1 regression lock).

## A.10 Caveats (frozen, each with its guard)

1. **Plane choice** — green per A.2; C3 A/B recorded, luminance rejected (color cast).
2. **Saturated-field spurious PC** — M45 carries hundreds of 65535 clips/frame (digest 16); moving saturated blobs mint secondary peaks. Ratio gate is the primary guard; `saturation_mask=True` (mask ==65535 + 1-px dilation → inpaint) opt-in, default OFF, decided by golden vector 7 A/B (Q13).
3. **Undersampling bias logging** — every accepted PC result logs `(dx_frac, dy_frac, subpixel_method, ratio, response_z, hann, level_used, wall_ms)` to telemetry; the accumulated table IS the Q9 debias evidence from real runs (no separate instrumentation pass needed).
4. **Rotation** — translation-only; 2° candidate-rotation veto (A.5.3); PC never feeds the stack on rotation (adjudication ruling 1).
5. **Zero-lag static pattern** — origin-override ported unchanged (`cfa.py:430-446`).
6. **Hann <512 px guard** — A.4.
7. **Odd/divisibility** — `min(shape) < 32` raises (legacy); GPU block-mean requires divisibility by `coarse_scale` — assert at entry (frames are 2160×3840, divisible by 4).

## A.11 File map + LOC budget (PR2)

| File | Change | ΔLOC |
|---|---|---|
| `src/astrostack/registration/phase.py` | **NEW** — promoted privates + `PCParams/PCEstimate` + `estimate_pc_translation` + `peak_secondary_ratio` + green-plane extraction | ~380 |
| `src/astrostack/cfa.py` | remove moved bodies, add shims, public API untouched | ~±0 |
| `src/astrostack/registration/pipeline.py` | `_register_phase`, ladder at :251-257/:332-335, AUTO/HYBRID, docstring, reject list | +~90 |
| `src/astrostack/registration/__init__.py` | exports | +6 |
| `src/astrostack/errors.py` | `PCRegistrationError` | +12 |
| `src/astrostack/integration/pipeline.py` | `_ensure_supported_registration` + `_estimate_shift` wiring (V1) | +15/−10 |
| `src/astrostack/gpu/registration_gpu.py` | ratio batch kernel, `_window` wiring, alias | +45 |
| `src/astrostack/cli_advanced.py` | reg_map + choices + help | +8 |
| `src/astrostack/ai/agent.py` | policy comment (mappings already present) | +4/−2 |
| `src/astrostack/registration/README.md` | A.7 rewrite | ~40 |
| tests (`test_registration_phase.py` NEW + 3 extended) | 10 golden vectors + gates | ~650 |

Total ≈ **+900 / −40 LOC**. Perf budget: PC adds ≤ 60 ms/frame CPU on frames that already failed the star path (0 cost on solvable frames); GPU ≤ +20 ms/frame; expected invocation ≤ 5-10 % on suppressed fields (card 28 §9).

---

# PART B — PR3 CARD: E25 dawn-ramp auto-exclusion (adjudication ruling 3)

**Branch name:** `pr3/e25-auto-exclusion` · **Build order:** item 8 of digest 37 (after PR2; before B5 defaults freeze) · **Gate:** E25 PASS with auto-exclusion; **warn-only counts as FAIL** (adjudication §3: "E25 must pass with auto-exclusion; warn-only is NOT acceptable"). Digest 22 §1.4 E25 row updated by adjudication §4 to the same effect.

## B.1 Inputs — per-frame quality stats already computed (exact fields, exact sites)

| Stat | Where | Field(s) | Reuse verdict |
|---|---|---|---|
| Patch background / noise | `quality/analyzer.py` `analyze_fits_quality` → `QualityReport` (`:19-34`): `background_median`, `noise_sigma`, `contrast_p99_minus_p01`, `detected_sources`, `median_fwhm_px`, `median_ellipticity` | **used by `--filter-*`** in `fits_stack.py:4004-4030` (pattern to copy) | `background_median` = median over ≤9 patch *border* medians (`analyzer.py:186, 376-379`) — not full-frame, not star-masked; usable as a cross-check, **not** the gate statistic |
| Global per-frame location/scale | `fits_stack.py:133-193` `_estimate_frame_normalization` — median + `1.4826·MAD` over a 1/4-downsampled full read (`:151-177`); computed at `:4115` **only when `normalize != "none"`**, *after* the filter block | `locations`, `scales` arrays | The I/O pattern (1/4 downsample, `_read_tile`) is the template for the gate's own stats pass; but it runs too late and only under normalize |
| Auto-weight scores | `fits_stack.py:1920-2021` `_compute_auto_weights` — star count × FWHM × SNR on the center crop | `raw_scores` | Orthogonal (quality ≠ brightness); ramp tail frames would score 0 anyway (0 stars — digest 16: tail frame peaks>12σ = 0*) but the weight path is combine-conditional |
| Registration response | `fits_stack.py:2483-2490` (z-score per frame) | `estimate.response` | Too late (post-registration), keep as telemetry only |

**Freeze:** the gate gets its **own** bounded pre-pass `collect_ramp_stats(paths, shape)` reusing the `_frame_stats` I/O pattern (1/4 downsampled full read, `_read_tile`, thread pool) and computing one new robust statistic per frame: **`star_masked_median`** = one-pass sigma-clipped median — `med = median(x)`, `mad`; keep `x < med + 3·1.4826·mad`; return `median(x_kept)` (≥16 px else NaN). This is "median over star-masked samples" at 1/16 the I/O of true star masking, needs no star detection, and on the M45 tail (min 21884 ADU, median 28311) still returns ≈28k — the whole frame is bright, so the clip cannot hide it. Same pass also caches the raw 1/4-downsample medians per frame for the trend test. The normalization pre-pass then **consumes these cached stats** instead of re-reading (dedup of the two passes; keeps the P1.4 concurrency note intact).

## B.2 Rule v1 (frozen)

`M* = median(all per-frame star_masked_median)` — robust to ≤50 % contamination (M45: 183 stable vs 38 ramp; 30-frame fixture: 24 vs 6).

- **R1 (level):** exclude frame *i* iff `star_masked_median_i > 10 × M*`.
- **R2 (monotonic ramp):** let `W = 12` trailing frames (min 8). Fire iff `spearmanr(frame_index, median_series over W)`.statistic ≥ 0.9 **and** p ≤ 0.05 **and** `max(median over W) > 3 × M*`. When R2 fires, the excluded set is the **monotone tail**: every frame after the last index with `median ≤ 1.5 × M*` (onset = that index + 1). `scipy.stats.spearmanr` (scipy already a dependency).
- Verdict per frame: `KEEP | EXCL_R1_LEVEL | EXCL_R2_RAMP` (reason string rides telemetry + header).
- A gate that would exclude **all** frames (M* NaN, or every frame > 10×) raises `StackError("auto-exclusion would reject every frame")` — never an empty stack.

## B.3 Ordering — gate BEFORE normalize AND BEFORE reference selection

Verified current order in `stack_fits`: black/corrupt reject (~`:3930-3992`) → `--filter-*` block `:3995-4048` → normalize pre-pass `:4052-4148` → auto-weights `:4062-4102` → registration `:4413` (reference = **`paths[0]`** hardcoded at `:2358` in `_estimate_registrations`). Adjudication hidden-risk #1: reference selection must exclude gated frames.

**Freeze:** insert the gate immediately **after the `--filter-*` block** (`:4048`), splicing exactly like that block does (`paths/patterns/frame_weights` re-sliced on `kept_indices`, `:4031-4035`). Consequences, all automatic once spliced there: normalize stats and registration reference see only kept frames; `paths[0]` can never be a ramp frame (if frame 0 is gated, the next kept frame becomes reference — splice guarantees it). Both new params on `stack_fits` (`:3457-3509`): `auto_exclude: bool = True`, `keep_ramp_frames: bool = False` (explicit user override; when True the gate still **computes and logs** the verdicts but excludes nothing — override is auditable, not silent).

**Interaction with normalization:** the gate runs before `_estimate_frame_normalization`, so `M*`, locations, scales and the IKSS add/scale coefficients are computed over the kept series only — the ramp can no longer inflate MAD or drag the reference level (adjudication §3: "scalar add+scale cannot remove the spatial dawn-sky gradient" — exclusion removes the *frames*; residual gradients on surviving frames are the existing 2D-polynomial background job, out of scope here).

**Sentinel interplay:** exclusion ≠ sentinel repair. Sentinel (`--sentinel-*`, `fits_stack.py:3503-3508`) repairs *samples* inside kept frames; the gate removes *frames* before any stacking pass. An excluded frame is never read by sentinel, never counted in `NSTACK/NFRAMES/NCOMBINE` (`:4555-4557`), and writes no SENT* cards. Header cards written by the gate (near the `:4555` block): `NEXCL` = excluded count, `EXCLPOL` = policy id string (e.g. `ramp-v1`), plus `HISTORY "EXCLUDED: <names>"` wrapped lines. Telemetry event `frames_auto_excluded` via `_telemetry` (`:2024`): `{count, reasons: [{name, median, ratio_vs_ref, rule}], keep_ramp_frames}`.

Sequence-table status column (GUI hook, later): the GUI already has a `QTableWidget` per-frame table with a status column (`gui/main_window.py:608-680`, status item at column 6). PR3 ships CLI/stderr only: one line per excluded frame + summary; the GUI wiring reads the telemetry event in a later slice (no GUI code in this PR).

## B.4 E25 test spec (frozen)

Fixture: extend `tests/synth/frames.py` with `write_ramp_lights(...)` — 30 frames from `canary_truth`/`registration_truth` scene, frames 0-23 at stable sky ≈ 1300 ADU, frames 24-29 ramping background **1.3k → 35k** (linear per-frame multiplier; stars unchanged → they become progressively buried, matching digest 16's tail signature where peaks>12σ = 0). Deterministic seeds per the module's contract.

Assertions (new `tests/test_auto_exclusion.py`):
1. `test_e25_ramp_exactly_six_excluded` — gate fires on **exactly** frames 24-29 (rule R1 ≥10× on the last frames; R2 catches the tail onset), reasons recorded, kept set = 24.
2. `test_e25_stack_background_stable_no_gradient` — `stack_fits` on the same set: stacked sky on `sky_mask` within **±2 %** of the 1300 ADU truth, and no row/column background tilt > 2 % across the frame (the fake-gradient check; compare vs the stacked-sky of the 24 stable frames alone).
3. `test_e25_canary_flux_preserved` — canary-star flux vs truth within **±2 %** (tighter than the generic ±5 % normalize row because exclusion must not cost flux).
4. `test_e25_warn_only_mode_fails_gate_by_design` — same fixture with `auto_exclude=False`: asserts the stack **shows** the drift (bg drift > 2 %), i.e. the test *documents* that a warn-only implementation fails E25; this is the adjudication's non-negotiable encoded as code.
5. `test_exclusion_before_reference_selection` — ramp frame placed first on disk (sorted names) → reference must be a kept frame (registration estimates exist for all kept, none reference the excluded frame).
6. `test_keep_ramp_frames_override_preserves_all` — `keep_ramp_frames=True`: zero exclusions, verdicts still logged.
7. `test_all_frames_ramping_raises_stack_error` — degenerate all-ramp set → typed `StackError`.
8. `test_stats_only_mode_read_only` — see B.5.

## B.5 Real-data check — M45 221f, read-only, stats-only mode

**Spec:** add `--stats-only` to the `stack` subcommand (`cli.py`, next to the `--filter-*` flags at `:603-608`). Runs discovery + `collect_ramp_stats` + the B.2 rules, prints the per-frame table (`name, star_masked_median, ratio_vs_M*, spearman_window_stat, KEEP/EXCL_*`), writes one `frames_auto_excluded` telemetry line, writes **nothing else** (no output FITS, no registration, no tiles) and exits 0. Read-only on the data.

Command (M45 221f):
```
PYTHONPATH=src py -3.13 -m astrostack.cli stack "D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub" out_stats_only.fits --stats-only
```
Expected (digest 16): ~183 KEEP (medians 1245-1328) and the last ~38 frames flagged EXCL (medians climbing to 28311; ratio 22-29×). **This is verification, not a gate**: the count may land anywhere in 30-45 given the gradual ramp onset (R2 tail rule); a wildly different count (e.g. 60+ or <20) means the 1/4-downsample clipped-median statistic is misbehaving on real Bayer data → investigate, don't retune silently.

## B.6 False-positive margin analysis (from digest 16 numbers)

- Stable series spread **within** a set is tiny: M45 stable medians 1245-1328 (±3.3 %), NGC7293 sweep 1135-1214 (±3.4 %).
- Ramp amplitude: M45 tail median 28311, mean 34988 (up to 35k) → ratio vs stable **22.6× (median) to 28-29× (mean)**; the mission's headline "1135-1214 vs 35k = 29×" is the NGC7293-vs-M45-tail cross-set bound.
- Threshold 10× therefore sits ≥ **2.2× above the observed ramp floor** (22.6×) and ≥ **2.9× above the worst stable frame** relative to spread — a legit bright frame would need to be >10× the series median to trip R1; nothing in either real set approaches that (max legit deviation ±3.4 %). R2 additionally requires *monotonicity*, which a single-step legitimate change (filter/flat swap) fails by construction (adjudication: "gate on monotonic trend detection, not level alone").
- Residual FP risk: a *gradual* legitimate brightening (e.g. moonrise over 50 min) is indistinguishable from dawn by any per-series statistic — the documented answer is the explicit override `--keep-ramp-frames` + non-destructive logging, not threshold gymnastics.

## B.7 File map + LOC budget (PR3)

| File | Change | ΔLOC |
|---|---|---|
| `src/astrostack/quality/auto_exclusion.py` | **NEW** — pure numpy core: `FrameStat`, `ExclusionPolicy` (frozen dataclasses: thresholds W, 10×, 3×, 1.5×, ρ 0.9), `collect_ramp_stats`, `decide_exclusions` (no I/O, no logging) | ~220 |
| `src/astrostack/fits_stack.py` | stats-pass dedup, gate block after :4048, splice, header cards at :4555 block, telemetry, 2 params, normalize consumes cached stats | +~110 |
| `src/astrostack/cli.py` | `--keep-ramp-frames`, `--stats-only` (+ plumbing at :954 block) | +~30 |
| `tests/synth/frames.py` | `write_ramp_lights` | +~70 |
| `tests/test_auto_exclusion.py` | **NEW** — E25 suite (8 tests) + policy unit tests (purity, determinism) | ~450 |

Total ≈ **+880 LOC**.

---

# PART C — Sequencing, doctrine, budgets

1. **Order: PR2 before PR3** (digest 37 §2 items 7→8). PR2 unblocks registration robustness that PR3's reference-selection test rides on (a kept reference frame must register cleanly even on suppressed fields); PR3 touches `fits_stack.py` normalize/registration plumbing that PR2's C4 decision (ratio-gate back-port to the out-of-core estimator) will re-open — sequencing avoids two PRs editing `fits_stack.py:2381-2394` concurrently.
2. **Doctrine (26/27) compliance, both PRs:** pure cores (`phase.py` xp-agnostic; `auto_exclusion.py` numpy-only, no I/O), frozen dataclasses for all parameter bundles and verdicts, typed errors with reason strings, **no silent fallback** — PC raises typed reasons and lands in the reject list; exclusion logs and excludes; every threshold change requires a new parity/gate run (LÕI contract, digest 35 §5.3).
3. **Gates hit:** PR2 → 22 §1.3 rows (Peak gate ≥1.5 warn/rt; Translation truth PC-variant <0.2 px block; GPU/CPU parity ≤0.05 px block) + G1-PC + E13. PR3 → 22 §1.4 E25 row (block) with adjudication's auto-exclusion amendment; normalize rows (sky ±2 %, flux ±5 %) re-run unchanged on the gate's kept set.
4. **Perf:** PR2 ≤ 60 ms/frame CPU on star-failed frames only, ≤ +20 ms GPU; PR3 one extra 1/4-downsample pass ≈ the existing normalize pass (hidden behind the P1.4 concurrency slot; normalize reuses the cache so net wall impact ≈ 0 when normalize is on, +1 pass when off).
5. **Open questions carried:** PR2: C1 (Hann, A.4), C2 (exclude_radius, A.3), C3 (plane, A.2 — frozen green, A/B evidence), C4 (out-of-core back-port, deferred to post-PR3), Q9 (A.4.3), Q13 (sat mask), Q15 (2° veto). PR3: none blocking — the 10× / ρ0.9 / W12 constants are frozen for v1 and E25 + the M45 `--stats-only` run are their calibration evidence.

*End of digest 41. No source file was modified; this digest is the only artifact.*
