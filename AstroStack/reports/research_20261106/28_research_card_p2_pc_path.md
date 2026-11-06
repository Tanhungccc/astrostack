# 28 — Research Card: P2 Phase-Correlation (PC) Last-Resort Path

Author: research agent · 2026-11-06 · Read-only research; only this file written.
Sources: digest `13_registration_astrometry.md` §4 (primary), §6/§7/§9.4; digests 05/16/22/24/25;
plan v5 §2.3 (`BUILD_PLAN_FROM_SCRATCH.md`); measured code+perf evidence (`reports/perf_cpu_gpu/PROFILE_REGISTRATION.md`,
`reports/perf_cpu_gpu/PHASE5_GPU_HIER_PARITY.md`, `RESEARCH_CPU_GPU_OPTIMIZATION.md`).

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

# PART 1 — REUSABLE TEMPLATE (copy this block for every new card)

```markdown
# Research Card — <module / path name>

- Date: YYYY-MM-DD · Status: draft/reviewed/approved
- Target phase: P# · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §#
- Primary digest(s): reports/research_20261106/NN_*.md §#

## 1. Goal
<one line: what this module must do, for whom, at what quality bar.>

## 2. Algorithms
<exact formulas, each with a verified reference ([verified]/[n] tag), and the
decision of which variant to implement first and why.>

## 3. Data flow
<tensors in/out: shape, dtype, layout (channels-first/last, superpixel?), intermediate buffers.>

## 4. File map
<files to create/touch, with what goes where; match repo layout; list dead code to remove.>

## 5. Interfaces
<pure function signatures, xp-compatible (numpy/cupy), no hidden I/O or logging.>

## 6. Params & defaults
| Param | Default | Source (paper/Siril/ASTAP/measured) |
|---|---|---|

## 7. Edge cases
<undersampling, saturation, suppressed stars, NaN/0 pixels, boundary effects, degenerate frames — each with expected behavior.>

## 8. Test plan
<unit golden vectors; CPU/GPU parity; which E# / G# gates hook where (file::test).>

## 9. Perf budget
<per-frame ms target, measured anchor numbers, machine.>

## 10. Fallback policy
<no-silent-fallback; explicit degrade-ladder step; reason strings; telemetry.>

## 11. Open questions
<numbered, each with evidence needed to close and the gate it blocks.>
```

---

# PART 2 — DEMO CARD (filled): P2 Phase-Correlation Path

# Research Card — P2 phase-correlation (PC) last-resort registration

- Date: 2026-11-06 · Status: draft (for team review)
- Target phase: P2 · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §2.3 (ladder reorder, item 3) + gate "P2: synthetic <0.2 px; F50 real; parity"
- Primary digest: `13_registration_astrometry.md` §4 (core), §6 (Seestar ladder), §7 (decision tree), §9.4 (sketch); perf `05_perf_rtx5060.md`; open questions `24_open_questions.md` Q9/Q13/Q15; gates `22_validation_standards.md` §1.3/§4.

## 1. Goal

Restore a translation-only FFT phase-correlation estimator as **step 3 (last resort)** of the v5 registration ladder — used only when star-triangle matching (step 1) and the later WCS bootstrap (step 2) cannot produce a solution — gated by a peak/secondary ratio ≥ 1.5, emitting a per-frame quality score, with no silent fallback.

## 2. Algorithms

### 2.1 Core (13 §4.1)

Normalized cross-power spectrum, pure-translation model:

```
C(u,v) = F_ref(u,v) · F_mov*(u,v) / |F_ref(u,v) · F_mov*(u,v)|      (Ø-safe: |F·F*| == 0 → 0)
c(x,y) = IFFT(C)                     # correlation surface; peak at the shift
(px,py) = argmax c                   # cyclic; wrap to smallest signed shift
```

Convention verified in code: "`surface[i,j]` is the correlation at a cyclic shift of `(i,j)` pixels, so an image that moved by `(dx,dy)` peaks at `(dy,dx)`" — `src/astrostack/cfa.py:211-214` (`_correlation_surface`). Sign handling for the wrap: `(x + w/2) % w − w/2` (`cfa.py:187-188`).

### 2.2 Subpixel refinement — what to implement FIRST and why

| Method | Formula | Precision | Verdict |
|---|---|---|---|
| **Guizar-Sicairos Fourier upsampling** (implemented as separable 1-D profile DFT resampling at `order` samples/px + fine-grid parabola) | row/col through peak resampled by matrix-multiply DFT (`kernel = exp(2πi·offsets⊗freq)`), argmax on fine grid, parabola polish; ref Guizar-Sicairos, Thurman & Fienup 2008, Opt. Lett. 33:156 [verified, 13 §10 ref 2] | 0.01 px-level | **PRIMARY — implement first** |
| **Foroosh closed form** | `r = c(x0+1)/c(x0)`; `δ = r/(1+r)` (axis-wise); ref Foroosh, Zerubia & Berthod 2002, IEEE TIP 11(3):188–200 [verified in 04; 13 §10 ref 1] | ~0.02–0.05 px on band-limited data | SECONDARY — diagnostic + cheap fallback |
| Parabolic log-fit on 3×3 | `(ln c₋ − ln c₊)/(2(ln c₋ − 2 ln c₀ + ln c₊))`, clamp ±0.5 | biases smooth star fields by up to 35 % of a pixel (measured, audit A5 — `cfa.py:155-159`) | REJECT as primary; used only as polish on the fine grid |

**Why GS first:** (a) the GS-1D variant **already exists and is measured** — `cfa._refine_peak`/`_resample_1d`/`_parabolic_offset` (`cfa.py:229-284`): G1 synthetic truth 0.019 px mean, real-F50 GPU parity 0.0001 px (`PHASE5_GPU_HIER_PARITY.md` §2; `PROFILE_REGISTRATION.md`); (b) Foroosh assumes the peak is an ideal sinc — the prepared field (high-passed, possibly Hann-windowed) is not; under Seestar undersampling (Q9) its bias is exactly the unproven quantity, so it must not be the primary until Q9's bias sweep passes; (c) Foroosh is 3 lines, ships in the same PR as a cross-check: on clean fixtures assert `|δ_foroosh − δ_gs| ≤ 0.1 px`, log both, and fall back to Foroosh only if the GS profile resample degenerates (< 3 fine samples, mirroring the GPU guard `registration_gpu.py:556-565`).

### 2.3 Hierarchical coarse→fine (13 §4.4)

```
stage 1: prepared ← highpass(ref), highpass(mov)          # σ=3 Gaussian high-pass + zero-mean (§3)
         coarse  ← area-downsample both by coarse_scale    # cv2.INTER_AREA / block-mean (anti-Moiré; NOT strided decimation)
         (dx0,dy0) ← argmax of FULL coarse surface (+response z-score)   # global argmax ⇒ full-frame coverage
stage 2: full-res surface; integer peak restricted to (2·window+1)² cyclic window around (dx0,dy0)
         strong-zero-lag override: if the origin (0,0) 3×3 block beats the window peak → use (0,0)   # static-sensor-pattern frames
         subpixel refine (GS-1D, order=refine_order); wrap; plausibility gate
```

Anti-alias rule from 13 §4.4: coarse levels must use smoothing/box average (existing `cv2.resize(INTER_AREA)` at `cfa.py:407-408` and GPU block-mean `_area_downsample` satisfy this). Translation only — rotation/scale are **not** modeled; see §7 rotation guard.

### 2.4 Peak/secondary ratio gate (13 §4.5)

```
ratio = c_peak / c_second
c_second = max of surface outside a 2 px disk around the wrapped peak
accept iff ratio ≥ peak_ratio_min (1.5) AND response z-score > 0
```

**Gap in current code:** the legacy estimator gates on the z-score response only (`(peak−mean)/std`, `cfa.py:178, 362-364, 451-455`); the secondary-peak ratio is **not computed anywhere**. The restored path must add it (CPU in `phase.py`, GPU on-device over the downloaded `surfaces` row). `RegistrationResult.correlation_peak` (currently a legacy constant `1.0`, `registration/pipeline.py:371`) is repurposed to carry this ratio.

### 2.5 Windowing (13 §4.3)

Hann 2-D window `w(y)·w(x)` on **both** prepared images before FFT suppresses edge-discontinuity leakage (bright object near an edge biases the no-window shift by up to ~0.1 px). **Caveat carried into §6/§11:** every measured number so far (G1 0.019 px, F50 parity 0.0001 px, 60 px-drift frame 0.0285 px) was produced **without** Hann (the GPU helper `_window` at `registration_gpu.py:52-56` exists but is dead code). Hann = param default **ON** per digest, re-validated by G1 before freeze; OFF is the documented fallback if the gate regresses.

## 3. Data flow

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | ref, mov frames | `(H,W)` mono, `(3,H,W)` channels-first, or `(H,W,3)` channels-last | uint16 or float32 | `register_images` already accepts 2-D/3-D |
| plane extract | green or luminance | `(H,H)`→`(H,W)` float32 | float32 | green channel preferred (matches the out-of-core green-superpixel estimator design; avoids color-cast sensitivity — AGENTS gotcha "shared luminance stretch") |
| prep | high-pass | `(H,W)` float32 contiguous | float32 | `_prepare_phase_image` semantics: σ=3 Gaussian high-pass, zero-mean, **NO percentile/MAD clip** (measured failure: clipping flattened star cores → 60 px true shift reported as (0,0) → 40 px trails, `cfa.py:288-297`); NaN/Inf → median fill + `cv2.inpaint(TELEA, r=3)` |
| FFT | spectrum | `(H, W//2+1)` complex64 | complex64 | rfft2 pair per image per level |
| surface | correlation | `(H,W)` float32 | float32 | coarse level `(H/s, W/s)` |
| refine | 1-D profiles | 2 × `(2·refine_order·half_width+1)` float64 | float64 | host, tiny |
| GPU batch | moving stack | `(B,H,W)` float32 device | float32 | `B = registration_batch_size` (VRAM-aware, `registration_gpu.py:164`) |
| out | `PCEstimate` | scalars | float64 dx,dy + float32 scores | **pixel units on the in-memory path** (NOT superpixel); out-of-core stacker keeps its superpixel units and the ×2 sensor scaling (`fits_stack.py:2382-2390`) — do not mix |

Layout invariant: linear intensity until the end; invalid = NaN/Inf never silently dropped into a "good" estimate (plan v5 §1 invariant).

## 4. File map

### Where PC was removed (evidence, file:line)

| Location | What is there today |
|---|---|
| `src/astrostack/registration/pipeline.py:17` | comment: "Phase correlation (DFT) removed; star-based RANSAC is the only path." |
| `src/astrostack/registration/pipeline.py:112-113` | `method == RegistrationMethod.DFT:` → `raise ValueError("DFT/phase registration removed; use star-based.")` |
| `src/astrostack/registration/pipeline.py:251-257` | `_try(downscale)` → `_try(1)` cascade, then the hard failure: "Insufficient stars for triangle matching; registration failed." — **this is the exact insertion point for step 3** |
| `src/astrostack/registration/pipeline.py:332-335` | implausible-transform guard (`rot>45°, scale∉[0.7,1.3], |t|>0.8·frame, conf<0.05`) raises — second insertion point |
| `src/astrostack/registration/README.md:15-22, 70, 161-162` | "DFT/phase-correlation registration was removed … Do not reintroduce a DFT branch in this package" — **superseded by plan v5 §2.3 AMEND; must be rewritten when the path lands** |
| `src/astrostack/cli_advanced.py:192-196, 595-599` | CLI dropped the `dft` choice (`--reg-method choices=["auto","star"]`, help "(DFT was removed; star/RANSAC only)") |
| `src/astrostack/ai/agent.py:673, 824` and `src/astrostack/gui/main_window.py:364` | `"dft": RegistrationMethod.DFT` mappings survive (dead today, revived for free) |

### Surviving, measured, reusable PC machinery (do NOT rewrite)

| File | Piece |
|---|---|
| `src/astrostack/cfa.py:205-226` | `_correlation_surface` (Ø-safe normalization, rfft2/irfft2, pyFFTW/scipy backends) |
| `src/astrostack/cfa.py:229-284` | `_parabolic_offset`, `_refine_peak` (GS-1D), `_resample_1d` |
| `src/astrostack/cfa.py:287-315` | `_prepare_phase_image` (high-pass, no-clip rule, inpaint) |
| `src/astrostack/cfa.py:318-480` | `estimate_translation` / `_coarse_peak` / `estimate_translation_hierarchical` (out-of-core stacker path, still live via `fits_stack.py:2381`) |
| `src/astrostack/gpu/registration_gpu.py:96-132, 544-710` | GPU twin `phase_translation_batch` / `_correlate_translations_hierarchical` (parity 0.0001 px; per-frame fallback to single-scale) |
| `src/astrostack/gpu/registration_gpu.py:52-56` | `_window` (Hann) — currently dead; reuse if Hann defaults ON |

### Plan of change

| File | Change |
|---|---|
| `src/astrostack/registration/phase.py` | **NEW.** Pure xp-agnostic core: `phase_correlate_surface`, `refine_subpixel_guizar_1d`, `refine_subpixel_foroosh`, `estimate_pc_translation`, `peak_secondary_ratio`, `prepare_phase_image` (moved/promoted from `cfa.py` privates — `cfa.py` re-imports from here to keep one source of truth; `estimate_translation*` public API in `cfa.py` unchanged for `fits_stack`) |
| `src/astrostack/registration/pipeline.py` | EDIT. Implement `_register_phase(ref, mov, params)` wrapping `estimate_pc_translation`; insert at the `:251-257` star-failure point and at the `:332-335` plausibility guard; `RegistrationMethod.DFT` becomes reachable again; `HYBRID`/`AUTO` resolve to the full ladder; metadata + reason strings |
| `src/astrostack/registration/__init__.py` | EDIT. Export `estimate_pc_translation`, `PCParams` |
| `src/astrostack/registration/README.md` | EDIT. Replace "removed / do not reintroduce" with the v5 ladder (star → WCS → PC-last-resort → reject) |
| `src/astrostack/cli_advanced.py` | EDIT. Restore `--reg-method dft|auto|star` + help |
| `src/astrostack/gpu/registration_gpu.py` | EDIT. Add on-device `peak_secondary_ratio`; wire `_window` behind the Hann param; expose `pc_translation_batch` for the in-memory path |
| `tests/test_registration_phase.py` | **NEW.** Golden vectors (§8) |
| `tests/test_firststep_registration.py`, `tests/test_firststep_gpu_registration.py` | EDIT. PC-forced variants of G1/E13 |

Out of scope for this card (separate cards): step 2 WCS bootstrap (plan §2.3 item 2), `fits_stack.py` out-of-core path behavior (already PC-based; only the shared ratio gate may be back-ported there, flagged behind a param).

## 5. Interfaces (pure, xp-compatible)

```python
# registration/phase.py — numpy/cupy agnostic via module-level `xp` and backend FFT dispatch
@dataclass(frozen=True)
class PCParams:
    levels: tuple[int, ...] = (4, 1)       # coarse decimation factors, first→last (13 §4.4)
    coarse_window: int = 8                 # unused if coarse argmax is global (keep for API parity)
    fine_window: int = 8                   # (2·w+1)² cyclic search around coarse prediction
    refine_order: int = 32                 # DFT samples per pixel (GS-1D)
    subpixel: str = "guizar1d"             # "guizar1d" | "foroosh"
    hann: bool = True                      # 13 §4.3; re-validate G1 (§2.5 caveat)
    peak_ratio_min: float = 1.5            # 13 §4.5
    saturation_mask: bool = False          # mask 65535+dilation before prep (Q13, default OFF)
    max_shift_frac: float = 0.5            # reject |shift| > 0.5·frame (legacy guard, cfa.py:463-467)

def prepare_phase_image(img: xp.ndarray, *, valid: xp.ndarray | None = None,
                        hann: bool = False) -> xp.ndarray: ...
def phase_correlate_surface(ref: xp.ndarray, mov: xp.ndarray, *,
                            fft_backend: str | None = None) -> xp.ndarray: ...
def peak_secondary_ratio(surface: xp.ndarray, px: int, py: int,
                         exclude_radius: int = 2) -> float: ...
def refine_subpixel_guizar_1d(surface: xp.ndarray, px: int, py: int, *,
                              order: int = 32) -> tuple[float, float]: ...
def refine_subpixel_foroosh(surface: xp.ndarray, px: int, py: int) -> tuple[float, float]: ...
def estimate_pc_translation(ref: xp.ndarray, mov: xp.ndarray, *,
                            params: PCParams = PCParams(),
                            fft_backend: str | None = None) -> PCEstimate: ...

@dataclass(frozen=True)
class PCEstimate:
    dx: float; dy: float          # measured displacement mov vs ref, pixel units, smallest signed wrap
    peak_ratio: float             # c_peak / c_second          (gate ≥ PCParams.peak_ratio_min)
    response_z: float             # legacy (peak−mean)/std     (must be > 0)
    subpixel_method: str          # which refine produced dx,dy
    level_used: int               # coarse decimation of the accepted stage
```

Raises `StackError` (subclass with reason: `pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`) — never returns a silent `(0,0)`.

```python
# registration/pipeline.py
def _register_phase(ref, mov, params: PCParams) -> RegistrationResult
# RegistrationResult: method=RegistrationMethod.DFT,
#   translation=(dx, dy), transform_matrix=[[1,0,dx],[0,1,dy]],  (see §7 sign convention)
#   correlation_peak=peak_ratio, confidence=map(peak_ratio, response_z) ∈ [0,1],
#   metadata={"pc": True, "translation_only": True, "pc_response_z": …, "pc_level": …,
#             "pc_subpixel": …, "reason": "star_match_failed"|"plausibility_failed"}
```

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| `levels` | `(4, 1)` | measured-good current estimator (`cfa.py:368-377`); 13 §4.4 allows `(8,4,2,1)` or "fixed 1/8 then 1" — 1/8 rejected as default because Seestar FWHM ≈ 2–2.5 px (Q9) leaves < 0.3 px FWHM after 1/8 area-downsample ⇒ aliasing-starved coarse field; full-frame ±60 px jitter is already covered by the *global* coarse argmax at 1/4 (±60 px ⇒ 15 coarse px, found without a window) |
| `coarse_window` | 8 (unused; global argmax) | current code `cfa.py:410-417` |
| `fine_window` | 8 | current code (absorbs coarse quantization ±scale/2 px ≈ ±2 px at 1/4) |
| `refine_order` | 32 | current code; parity-verified byte-for-byte CPU↔GPU (`PHASE5_GPU_HIER_PARITY.md` §1) |
| `subpixel` | `"guizar1d"` (GS first) | measured 0.019 px G1 + 0.0001 px F50 parity (§2.2); Foroosh only as diagnostic/fallback pending Q9 bias sweep |
| `hann` | ON (re-validate) | 13 §4.3 (paper); counter-evidence: all measured parity was achieved Hann-OFF — flip OFF if G1 regresses; record decision in telemetry |
| `peak_ratio_min` | 1.5 | 13 §4.5; also `22_validation_standards.md` §1.3 "Peak gate ≥ 1.5 else fail (warn, rt)" |
| `saturation_mask` | OFF (default) / ON for M45-like 65535-heavy sets | Q13 + plan §2.11 ("loại sat 65535 khỏi detection"); phase-only correlation is scale-invariant so clipping is banned, but input-level masking of saturated pixels → inpaint is distinct and opt-in |
| `max_shift_frac` | 0.5 | legacy guard `cfa.py:463-467`; star path uses 0.8·frame (`pipeline.py:332-333`) — keep the tighter PC bound, report, let the ladder decide |
| `exclude_radius` (secondary peak) | 2 px | same-lobe shoulder suppression; not anchored in literature — validate on F50 (§8 vector 9) |
| `confidence` mapping | `min(1, 0.5·ratio + 0.5·min(1, response_z/10))` | project-defined; anchor = star-path confidence ≥ 0.3 acceptance band (13 §7); calibrate on F50 |

## 7. Edge cases

1. **Undersampling (Seestar FWHM ≈ 2–2.5 px, marginal Nyquist).** Phase-only noise piles up at high frequency (13 §4.1); the σ=3 high-pass + optional Hann keeps the spectrum band-limited-ish. Subpixel bias above the <0.2 px PC gate is open (Q9) — if the bias sweep fails, switch default to "DFT-upsample + calibrated debias table" (Q9 remedy). PC output is flagged `translation_only, low-confidence` regardless.
2. **Saturation 65535 (M45: hundreds/frame).** Phase-only is scale-invariant so no value clipping (measured 40-px-trail failure, `cfa.py:288-297`); saturated blobs **move** between frames and can mint a secondary peak — the ratio gate is the guard. Opt-in `saturation_mask=True` masks `==65535` (+1-px dilation) as invalid → median fill/inpaint before high-pass.
3. **Seestar star suppression (AI denoise kills faint stars).** This path exists *for* this case (13 §6 mitigation (c)): PC uses low-frequency structure, needs 0 detected stars. Expect ratio gate to fire more often on such fields — that is correct behavior (reject with reason, never stack unaligned).
4. **NaN / 0 pixels.** NaN/Inf → median fill + TELEA inpaint (`cfa.py:299-311`); all-invalid → raise `pc_flat_field`. Pedestal zeros (BZERO 32768 uint16) are harmless after zero-mean high-pass. GPU twin fills with `nanmedian`, no inpaint — parity impact measured ≤ 0.0001 px, keep as-is and note in telemetry.
5. **Hann edge effects.** Window tapers the outer rows/cols; with ±60 px shifts the effective overlap shrinks — negligible at 4K, relevant below 512 px frames: skip Hann if `min(H,W) < 512` (guard in `estimate_pc_translation`).
6. **Rotation/scale.** PC recovers translation only (13 §4.4). Guard: if the failed star attempt produced a *candidate* matrix with |rot| > 2° (or the session WCS says so), **skip PC** and go straight to step 4 — stacking a rotated frame translation-only smears stars (13 §6 "do not stack it").
7. **Strong static sensor pattern (zero-lag).** Existing origin-override (`cfa.py:430-446`) keeps degenerate Seestar frames consistent with the single-stage behavior — port unchanged.
8. **Wrap/alias of large shifts.** Surface is cyclic; wrap to smallest signed shift; |shift| > 0.5·frame → raise `pc_shift_out_of_bounds` (indicates input order mistake — ref/mov swapped).
9. **Sign convention (A1 regression trap).** Peak `(px,py)` = measured displacement d of mov content vs ref (`cfa.py:211-214`). `transform_matrix = [[1,0,dx],[0,1,dy]]` matches the star path (`x_mov = L·x_ref + t`; `_apply_affine` warps output→input so content moves by −t = the correction). Exactly one negation end-to-end; the historic double-negation bug (2× shift) is documented at `gpu/registration_gpu.py:62-69` — new code must not negate again.
10. **Odd dimensions.** `min(shape) < 32` → raise (legacy guard); INTER_AREA on non-divisible sizes is fine on CPU; GPU block-mean requires divisibility (frames are 2048×1024 / 2160×3840 — assert or pad).

## 8. Test plan

### Golden vectors (`tests/test_registration_phase.py`, CPU pytest, no GPU needed)

1. Integer shift (+7, −3) px synthetic star field → |err| ≤ 0.05 px, ratio ≥ 1.5.
2. Half-pixel shift (+0.5, +0.5) → |err| ≤ 0.05 px (GS); record Foroosh delta.
3. Sub-tenth shift (+0.1, −0.13) → |err| ≤ 0.05 px.
4. Large shift ±60 px (Seestar jitter) → |err| ≤ 0.05 px (existing synth fixture covers this drift; `tests/synth/frames.py:40` SHIFT_PAD=72).
5. Noisy sweep: SNR 10–100, shifts over [0,1) px → bias table (this **is** the Q9 evidence run).
6. Sparse-field: 2 "stars" only → must still return (PC needs no stars); ratio logged.
7. Saturated blob (65535 core) injected near edge, `saturation_mask` ON vs OFF → both accepted, shift error ≤ 0.05 px, ratio_ON > ratio_OFF.
8. Degenerates: all-NaN frame → `pc_flat_field`; flat field → `pc_no_peak`; wrong-input-order 200 px shift → `pc_shift_out_of_bounds`; two-equal-peaks surface (ratio ≈ 1.0) → `pc_ratio_below_gate`. No silent (0,0) anywhere.
9. Ratio definition: hand-built two-lobe surface → `c_second` excludes the ±2 px disk; F50 real-frame ratio distribution recorded (calibrates `exclude_radius`).
10. Wrap: shift near ±(H/2) handled, sign matches §7.9 convention end-to-end through `_apply_affine` on a 1-star-offset image.

### Parity & gates

- **G1 / E3 (synthetic truth):** PC-forced variant of `tests/test_firststep_registration.py::test_g1_registration_truth_under_005px` (fixture `tests/synth/frames.py::registration_truth`, 30-frame drift ≤ 60 px). Star path keeps < 0.05 px; **PC gate = < 0.2 px** (plan v5 §2.3 "P2: synthetic <0.2px"). E3 belongs to the P3 synthetic-truth/rejection group in the v4 matrix kept by v5 §6 (mapped at `22_validation_standards.md:218`) — the PC card's hook is the same fixture, run with `method="dft"`.
- **E13 (GPU parity across all steps,** `22_validation_standards.md:215`**):** extend `tests/test_firststep_gpu_registration.py::test_gpu_registration_estimates_match_cpu_within_005px` to force the PC path: worst |Δ| ≤ 0.05 px (F50 / module ≤ 0.12 px per §1.3 row). Existing measured GPU twin parity: 0.0001 px noisy, 0.000002 px exact (`PHASE5_GPU_HIER_PARITY.md` §2).
- **Peak gate:** ratio ≥ 1.5 telemetry row (§1.3 "Peak gate", severity warn, runs rt) on F50 + canary-30 + M45 dawn-ramp subset (E25 frames) — accepted-PC frames must not exceed ~5 % of a healthy F50 run; more ⇒ investigate, don't widen the gate silently.
- **Canary survival ≥ 0.99** (`test_g1_canary_survival_flux_preserved`) re-run with PC frames included in the stack.
- **Determinism:** two identical runs → identical estimates + sha256 (§1.3 row; `test_registration_determinism_identical_estimates` pattern).
- **Ladder integration:** `register_images(method="auto")` on a 3-star frame now returns `method=DFT` + metadata `reason="star_match_failed"` instead of raising; on a 0-star blank frame it raises with a reason string (documented in `registration/README.md`).

## 9. Perf budget

Machine: RTX 5060 Laptop 8 GB + Ryzen 9 8940HX 16C/32T, single-channel RAM ≈ 42 GB/s (digest 05 §0).

| Item | Measured anchor | Budget |
|---|---|---|
| PC estimator FFT (4K, CPU, one frame, both levels) | **0.034 s/frame** (`PROFILE_REGISTRATION.md` §2; digest 05 line 24 — "non-issue") | ≤ 60 ms/frame CPU (FFT 34 ms + prep + GS refine + ratio) |
| Full CPU registration path context | 1.65 s/frame, 96 % cosmetic (1.59 s) | PC adds ≤ 4 % to a failing frame; **0 cost on star-solvable frames** |
| GPU hierarchical path total | 0.157–0.172 s/frame incl. read+prep (5.7–6.5× vs CPU) | PC path on device ≤ +20 ms/frame; ratio computed on-device (no extra download of the full surface — reuse the already-downloaded row/column profiles + one masked max reduction) |
| Expected invocation rate | PC = last resort | ≤ ~5–10 % of frames on suppressed fields; ladder wall impact ≤ 2 % on 412-frame run (898 s → target 250–350 s, digest 05 §5) |
| VRAM | batch staging ≈ 34× frame float32 peak (`registration_gpu.py:166-169` context) | ratio reduction adds ≤ 1 surface copy per batch — within the pool cap guard `_raise_pool_cap_if_small` |

## 10. Fallback policy (no-silent-fallback, plan v5 §1 + §2.3)

1. **Within PC:** every failure raises a typed `StackError` reason (`pc_flat_field` / `pc_no_peak` / `pc_ratio_below_gate` / `pc_shift_out_of_bounds`). No estimator-internal downgrade to `(0,0)`, no percentile clipping, no "trust me" ratio override.
2. **Ladder degrade (v5 §2.3, 5 steps, each logged with reason):**
   1. star triangle + RANSAC affine (primary) →
   2. restricted plate-solve / WCS bootstrap (separate card) →
   3. **PC translation-only, `correlation_peak = ratio`, metadata `translation_only: True`, confidence capped < 0.5** →
   4. relaxed-floors / restricted-solve retries (13 §7) →
   5. **reject frame with reason string** — the frame is not stacked.
3. **Rejections are explicit:** `register_images` re-raises the PC reason when PC is the final step and fails; `register_image_list` keeps its per-frame try/except but must log the reason string (today it logs the exception and pins (0,0) — that pin becomes a *documented* reject-with-reason entry, and the frame goes to the rejection list, not the stack).
4. **Telemetry:** every PC invocation records `(reason, dx, dy, ratio, response_z, hann, level, subpixel, wall_ms)`; the flight recorder can therefore answer "how often did PC fire and did it change the stack" (feeds E-gate review).
5. **GPU:** pool-cap guard and foreign-compute skip behave as today (`PHASE5_GPU_HIER_PARITY.md` §1 — no new flags, no default changes); a GPU PC failure degrades to the CPU estimator *with a logged reason*, never to silence.
6. **README/CLI honesty:** `--reg-method dft` reappears only when the path passes G1-PC + E13; until then the CLI keeps the restricted choice set and the README says so.

## 11. Open questions (from digest 24 + card-level)

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q9 (digest 24, high) | Is PC subpixel shift unbiased under Seestar undersampling (FWHM ≈ 2–2.5 px)? Foroosh/GS assume band-limited data. | Test-plan vector 5: synthetic at exact Seestar sampling/PSF/noise, sweep shifts [0,1) px at SNR 10–100, bias vs shift; if bias > 0.05 px → debias table or switch default subpixel (Q9 remedy) | P2 gate "synthetic <0.2 px" freeze |
| Q13 (med) | Do 65535-saturated pixels corrupt the correlation surface (moving blobs minting secondary peaks)? | Vector 7 A/B (`saturation_mask` ON/OFF) on M45-like frames; count ratio-gate trips | `saturation_mask` default |
| Q15 (med) | Does alt-az field rotation invalidate the translation-only PC output over ~50 min sessions? | Inter-frame residuals from star matches on real M45/NGC7293 (§7 guard: skip PC when candidate rotation > 2°) | rotation guard threshold (2° provisional) |
| C1 (card) | Hann ON vs OFF: all measured parity (0.019 px G1 / 0.0001 px F50) was achieved without Hann; 13 §4.3 recommends it. | G1-PC + F50 ratio distribution with Hann ON; flip OFF if the <0.2 px gate or ratio distribution regresses; decision recorded in telemetry | `hann` default freeze |
| C2 (card) | `exclude_radius` for `c_second` (2 px provisional) and the confidence mapping — both project-defined, no literature anchor. | Vector 9 distribution on F50 + canary-30; sensitivity of accepted-frame count to radius ∈ {1,2,3} | §1.3 "Peak gate" rt row |
| C3 (card) | Plane choice for the in-memory path: green channel vs luminance vs green-superpixel-equivalent (the out-of-core estimator is green-only by design). | A/B on F50: estimate delta between green-channel PC and `grbg_green_superpixels` PC (×2 units) — expect < 0.1 px; pick and document | `phase.py` `plane` default |
| C4 (card) | Should the ratio gate + Hann be back-ported to the out-of-core `cfa` estimator (`fits_stack.py` path) so both paths share one behavior? | Same fixtures through `estimate_translation_hierarchical`; if identical within 0.05 px, back-port behind a param | P2 vs P3 sequencing |

---

*End of card 28. Template (Part 1) is the reusable artifact; Part 2 is the filled demo for the P2 PC path. No source file was modified.*
