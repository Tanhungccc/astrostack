# Card 48 — Star-support arbitration for translation registration (measurement)

Date: 2026-11-16 · Status: **IMPLEMENTED** for the tiled (CPU+GPU) and drizzle-v2
routes; the fused device route is measured, stamped and announced as a gap (§12)
Author runtime: `py -3.13`, CPU only, `ASTROSTACK_GAIA_OFFLINE=1`
Predecessor: card 47 (which found the stale masters and attributed them to a
zero-lag collapse, but did not measure an arbiter).
Evidence: `reports/research_20261106/48_registration_support_evidence.json`
Probe: `scripts/probe_registration_zerolag_20261116.py` (read-only, 139 pairs)

---

## 1. Domain contract — the question this card answers

`astrostack.cfa.estimate_translation_hierarchical` (the production CPU
translation estimator used by `fits_stack.py:3338` and `:3427`) can return
`(0, 0)` for frames whose sky actually moved 15–80 px. Stacking those frames
unaligned erases stars; this is how `NGC7293_master{,_v2,_v3}.fits` ended up
starless (card 47: peak/sky 1.14–1.75, aperture star retention 0.046).

The question is **not** "add a threshold to the correlation peak". Two
defences already exist and are deliberately switched off:

| Defence | Where | Why off |
|---|---|---|
| star-map override `prefer_star_shift` | `fits_stack.py:3506-3519`, gated by `ASTROSTACK_STAR_GUARD=1` | "it can pick a wrong star-map candidate on dense fields (measured 37.9 px disagreement on NGC7293)"; CPU path has no guard ⇒ GPU guard breaks parity-first policy |
| star-lattice estimator | `fits_stack.py:3164-3173` (`_lattice_registrations`), gated by `ASTROSTACK_REG=lattice` | "off by default while it is being validated on every field" |

So the open question is: **what arbitrates between "phase says (0,0)" and
"the star map says 60 px" without trusting either peak?** This card measures
one candidate arbiter — nearest-neighbour *star-pair support* of the accepted
answer — and shows it separates the classes with a 54× margin across fields
and matching tolerances.

## 2. Hypotheses tested (all rejected except the last)

| ID | Hypothesis | Verdict from measurement |
|---|---|---|
| H1 | Zero-lag static pattern amplitude (`origin_response`, and the ratio origin/global used in the 2026-11-10 Eagle incident) | **Insufficient.** origin/global median is 1.00 on Helix *and* 1.00 on correctly-registered consecutive pairs ⇒ no discriminating power; `R5_zerolag_ratio>1.5` caught 0/13 |
| H2 | The structural branch: `use_origin` (cfa.py:391-405, origin 3×3 beats the clipped window peak) | **Real but partial.** 36/53 contradicted pairs (68 %) came through it; 17/53 did not — their surface maximum genuinely *is* zero lag, so `global_response == window_response` and no branch of the window/origin comparison ever fires |
| H3 | Global surface peak vs the accepted lag | **Insufficient.** For the collapse pairs the global peak coincides with zero lag, so any response-margin or distance rule is blind (11/13 in the short-window test, 0 for the surface-dominated class) |
| H4 | **Star-pair support of the accepted answer** (prior-free, does not read the surface) | **Decisive.** 53/53 contradicted pairs have support ≤ **0.011**; 75/75 consistent pairs ≥ **0.593**; 49/53 of the failures are exactly (0,0) and 4 are wild non-zero answers |

## 3. Arbiter definition (the measured quantity)

For a candidate shift `(dx, dy)` in superpixel units, with `R` = brightest
`max_stars` sub-pixel centroids of the reference (k_sigma gate) and `M` the
same for the moving frame:

```
match(c)   = { p ∈ R : min_{q ∈ M} ‖p + (dy, dx) − q‖₂ ≤ tol }
support(c) = max( |match_fwd| , |match_bwd| ) / min(|R|, |M|)
residual(c)= median ‖p + (dy, dx) − NN(p)‖₂ over the matched pairs
```

* Both directions are scored and the better one used, so a sign-convention
  slip cannot be mistaken for physics (they are also stored separately).
* `tol` is a *detection* radius, not a quality metric — the separation was
  checked at tol ∈ {1.0, 2.0, 3.0} superpixel px and does not move (§5).
* Candidates scored per pair: the accepted answer (`chosen`), `(0,0)`,
  `window_peak`, `global_peak`, `star_map_translation`, `centroid_mode_shift`.
* Verdict labels (independent of the gate, and exactly as encoded in the
  evidence JSON): **consistent** = `support(chosen) >= 0.30`;
  **contradicted** = `support(chosen) < 0.30` and some candidate `>= 0.30`;
  **no_reliable_translation** = every candidate `< 0.30`.

## 4. Measurement protocol (anti-self-deception)

* Input chain **identical to production**
  (`fits_stack._estimate_registrations.read_green`): `_read_image` →
  `convert_pattern_to_grbg(mosaic, _bayer_pattern(path))` →
  `cosmetic_correction(sigma=8.0, warm_fraction=0.0)` →
  `grbg_green_superpixels`. (Saturated-pixel masking is not applied; production
  applies it only when a saturation limit is known — noted as a risk in §8.)
* Reference = frame `--offset` (default 0); movers sampled with `--stride` so a
  session-scale baseline is covered, not just consecutive frames. **This matters:
  on consecutive LP frames the production path registers correctly** (20 pairs,
  support 0.71–0.85, shifts −16/−60 … −78/+58 px full-res, 0 failures). Card 47's
  audit window was too short to show this split; see §7 corrections.
* Fields: NGC 7293 LP (825-frame set, `Light_NGC 7293_10.0s_LP_*.fit`,
  3840×2160 CFA) at strides 1 (consecutive, `bench_siril/in`), 10, 25, 50;
  M45 (221 frames, 10 s IRCUT) stride 20; NGC 7023 (826 frames, mixed 10/20 s,
  1920×1080) stride 20. Total **139 pairs**, 8 runs.
* Statistics: per-class minima/maxima (no naked means for the headline claim);
  residuals reported as median/p90.

## 5. Results

### 5.1 Separation (139 pairs, 10 runs, tol ∈ {1,2,3})

| Class | n | `support(chosen)` | winner `support` | median matched residual (superpixel px) | error vs star answer (full-res px) |
|---|---|---|---|---|---|
| consistent | 75 | **0.593 … 0.98** | — | chosen 0.288 (p90 0.527) | 0 by definition |
| contradicted | 53 | **0.000 … 0.011** | ≥ 0.300 (min observed) | winner 1.039 (p90 1.300, range 0.37–1.74) | median 52.9, p90 94.3, **max 812.5** |
| no_reliable_translation | 11 | 0.000 … 0.058 | 0.142 … 0.275 (median 0.20) | — | long baseline, rotation-dominated |

**Margin: 0.011 (worst bad) ↔ 0.593 (best good) = 54×.** Every
`s_min ∈ {0.10 … 0.55}` gives 53/53 caught, 11/11 no-reliable flagged,
**0/75 false alarms** (see `threshold_scan` in the evidence JSON).

### 5.2 Per-field behaviour

| Sample | pairs | chosen (0,0) | contradicted | median origin/global response |
|---|---|---|---|---|
| Helix LP consecutive (stride 1) | 20 | 4 | **0** | 0.79 |
| Helix LP stride 10 | 16 | 9 | 11 | 1.00 |
| Helix LP stride 25 | 16 | 16 | 15 | 1.00 |
| Helix LP stride 50 | 16 | 15 | 9 (+6 no-reliable) | 1.00 |
| M45 stride 20 | 11 | 1 | **0** | 0.03 |
| NGC 7023 stride 20 | 14 | 0 | 1 (wild −99/−202 spx, 812 px error) | 0.01 |

Two facts fall out: (a) the failure is **baseline-dependent** — dither steps
beyond ~2–5 min on this field make the static pattern win the whole surface;
(b) it is **field-dependent** — M45/NGC 7023 have zero-lag amplitude 30–100×
weaker than the true peak and never collapse, which is exactly why short-window
audits looked clean.

### 5.3 Tolerance dependence (new, and it constrains `s_ok`)

Detection of the failure is tol-invariant — Helix stride 25 flags 11/12 at
tol 1.0, 11/12 at tol 2.0 and 11/12 at tol 3.0, and M45 flags 0 at every tol.
But **candidate magnitude is not**: at tol 1.0 five Helix pairs move from
`contradicted` to `no_reliable_translation` (winner support falls below 0.30),
and the class split changes from 11/0 to 6/5. So `s_ok = 0.30` is only
meaningful **together with tol = 2.0 spx**; the implementation must pin the
pair (a test at tol 1.0 asserting "no silent accept, whatever the class") and
must never treat `no_reliable` as success.

### 5.4 Which candidate wins (53 contradicted)

`centroid_mode_shift` 31 · `window_peak` 12 · `star_map_translation` 9 ·
`global_peak` 1.

Consequence for the gate design (§6): the override must be **chosen by support
among candidates**, which is what `select_shift_by_star_match` already does —
the historical "37.9 px wrong pick" objection applies to trusting
`star_map_translation` *alone*, and this measurement says it wins only 9/53.
Blind star-map override is confirmed wrong; support-scored arbitration is
confirmed right.

## 6. Gate specification (for the implementation PR — not applied yet)

Pure formula core (new module `src/astrostack/registration/support.py`):

```python
@dataclass(frozen=True)
class SupportVerdict:
    support: float            # support(chosen)
    best: tuple[float, float] # winning candidate lag (superpixel units)
    best_support: float
    residual_px: float        # median matched residual of `best`
    state: str                # "ok" | "override" | "unreliable"

def star_support(ref_pts, mov_pts, dx, dy, *, tol=2.0) -> tuple[float, float, float]
    """(support_fwd, support_bwd, residual) — pure, device-agnostic, no I/O."""

def arbitrate_shift(ref_pts, mov_pts, candidates, *, s_min=0.25, s_ok=0.30,
                    tol=2.0, r_max=1.5) -> SupportVerdict
    """state=ok          if support(chosen) >= s_min
       state=override    if support(chosen) < s_min and best_support >= s_ok
                         and residual(best) <= r_max
       state=unreliable  otherwise  (caller must refuse or change model)"""
```

Wiring: called in `cfa.estimate_translation_hierarchical` right before it
returns (the origin branch lives at cfa.py:391-405; it already holds `surface`,
and the star lists come from `phase.star_centroids`), plus `fits_stack` handling
`state="unreliable"` as a
**typed per-frame rejection** (frame dropped with telemetry, or escalation to
`--registration-model star`), never a silent accept. `RegistrationEstimate`
gains `support: float` so the value lands in telemetry/`status.jsonl`.

Parameter sources (doctrine #9):

| Param | Value | Source |
|---|---|---|
| `s_min` | 0.25 | measured gap 0.011↔0.593 (§5.1); 0.25 chosen because it **equals an existing production constant**: `min_quality: float = 0.25` in `_estimate_registrations` (fits_stack.py:3238) and `registration_min_quality: float = 0.25` (fits_stack.py:4621, :4840) — one constant, not two |
| `s_ok` | 0.30 | lowest winning candidate support observed in the contradicted class (0.308) |
| `r_max` | 1.5 spx | p90 of winner residual (1.300), max 1.738 ⇒ 1.5 accepts ~p95 and rejects the loosest |
| `tol` | 2.0 spx | `select_shift_by_star_match` default `tol=2.0` (phase.py:632); separation invariant at 1.0/3.0 |
| `max_stars` | 120 | `star_centroids` default (phase.py:536) |
| `k_sigma` | 6.0 | `star_centroids` default (phase.py:536) |

Perf budget (measured on 3840×2160 CFA, `py -3.13`, this session):

| Step | Cost |
|---|---|
| production `estimate_translation_hierarchical` | 60 ms/frame |
| `star_centroids` on the moving frame | 49 ms (reference 53 ms, memoized) |
| support of one candidate (cKDTree, 120 stars) | 0.17–0.5 ms |
| candidate generation, only when suspect | `star_map_translation` 164–219 ms, `centroid_mode_shift` 100 ms |

⇒ healthy field: **+50 ms/frame** (~0.8 % of a 6 s/frame stack, and ≈ free when
the star model already ran `detect_stars`); collapse case: +320 ms and a saved
master. Gate ≥2× speed rule (CUDA ADR) is not implicated — this is a correctness
gate, not a fast path.

## 7. Corrections to card 47

Card 47 stated "11/19 frames whose true dither was 58–79 px returned (0,0)" and
attributed the stale masters to zero-lag collapse. That is **confirmed but
incomplete**, and two details must be corrected:

1. The audit sample (first 20 consecutive LP frames) actually registers
   **correctly** through the production chain (20/20 pairs, support 0.71–0.85,
   shifts up to −16/−60 px). The collapse appears at baselines ≥ ~2–5 min
   (stride 10–50), i.e. it is a **session-scale** failure, not a per-frame one —
   which is why the first-20-frame audit and the healthy-field checks disagreed.
   The 11/19 figure from the earlier audit was measured on a mixed-baseline
   sample; it reproduces as 11/16 (stride 10) and 15/16 (stride 25) here.
2. `use_origin` (cfa.py:391-405) is *a* mechanism but not *the* mechanism:
   36/53 contradicted pairs (68 %) came through it; the remaining 17 have their
   surface maximum genuinely at zero lag. A gate aimed only at the origin branch
   fixes 68 % of the failure (H2 in §2). 49/53 accepted answers were exactly
   (0,0); the other 4 were non-zero but supported by ≤ 0.011 of the field.
3. New, unrelated-in-mechanism case found in NGC 7023: a wild phase answer
   (−99.6, −202.3 spx = 812 px, support 0.01) where no zero lag is involved.
   A support gate catches it; every peak-shape rule tested does not.

## 8. Risks, limits and open questions

* **`no_reliable_translation` class (11/139)**: at long baselines no translation
  hypothesis pairs ≥ 0.30 of the field (best 0.14–0.28, median 0.20). These need
  a rotation-aware model or frame rejection; the gate must *say so* rather than
  invent a shift. Open: what does the existing `--registration-model star` ladder
  do on exactly these pairs?
* **Residual asymmetry**: overridden winners carry median 1.04 spx (≈ 2.1 px
  full-res) vs 0.29 spx for already-consistent pairs — probably field rotation
  inside the frame over the baseline. Must be verified before `override` becomes
  a default; `r_max` is the current guard.
* Saturated-pixel masking (`saturation_limits`) is not in the probe chain; on
  saturated LP frames the static pattern may be stronger than measured.
* GPU parity: `gpu/registration_gpu.py` mirrors the hierarchical scheme and does
  **not** apply the star guard unless `ASTROSTACK_STAR_GUARD=1`. The gate has to
  be specified once and wired to both backends in the same PR, or it re-creates
  the parity hole (doctrine #7/#10).
* Sampling: M45/NGC 7023 were sampled at stride 20 only, 25 pairs total;
  the false-alarm rate of `s_min` on *dense* fields (the historical objection)
  is therefore measured on M45 only. A 100-pair multi-field sweep is the first
  task of the implementation PR.
* The probe uses private helpers (`phase._coarse_peak`) — acceptable for a
  read-only instrument, but the implementation must not: the gate is written
  against public API only.

## 9. Test plan for the implementation PR (golden-first)

1. **Synthetic golden**: 1920×1080 star field (fixed PSF σ=1.6 spx) + additive
   static pattern (amplitude ratio 25:1, the Eagle/M16 measured value) shifted
   by 30 spx ⇒ `estimate_translation_hierarchical` returns ≈(0,0); the gate must
   return `state="override"` with `best` within 1 spx of truth.
   Second vector: pattern ratio 1:0 (no pattern) ⇒ `state="ok"`, no override.
2. **No-reliable vector**: rotate 0.5° between frames ⇒ `state="unreliable"`,
   typed raise at the caller, zero silent accepts.
3. **Real-field pins** (values from
   `reports/research_20261106/48_registration_support_evidence.json`):
   Helix stride 25 reference frame 0, 16 pairs ⇒ ≥ 11 `override`;
   M45 stride 20, 11 pairs ⇒ 0 `override` and 0 `unreliable`;
   NGC 7023 pair `20260802-*` wild shift ⇒ `override`.
4. **Tol robustness**: same assertions at tol 1.0 and 3.0.
5. **Telemetry**: `status.jsonl` gains `REGSUP` (support) and `REGSTATE`;
   a stack with ≥ 1 `unreliable` frame must record it (no silent fallback).
6. **Full suite** `py -3.13 -m pytest -q` (baseline 1589 passed / 23 skipped) and
   the 50-frame Helix re-stack must show aperture star retention ≥ 0.8 and
   peak/sky ≥ 10 (the card 47 gate) — i.e. the fix is proven on the artifact that
   exposed the bug.

## 10. Reproduction

```
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_zerolag_20261116.py \
  --name helix_lp_consec --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
  --max-pairs 20 --json reg_zerolag_helix20.json
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_zerolag_20261116.py \
  --name helix_s25 --frames "D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub/*.fit" \
  --stride 25 --max-pairs 16 --json reg_zl_helix_s25.json
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_zerolag_20261116.py \
  --name m45_s20 --frames "D:/Users/LENOVO/Downloads/M 45_sub-20261024T190531Z-1-002/M 45_sub/*.fit" \
  --stride 20 --max-pairs 11 --json reg_zl_m45_s20.json
```

Exit convention: 0 = measurements produced, 2 = no usable sample (same as card 47).

## 11. Decision taken (2026-11-16)

User chose **policy (a)**: refuse the frame + telemetry + suggest
`--registration-model star`, over (b) conditional refusal and (c) automatic
escalation to the star ladder.  Implemented — see §12.

## 12. Implementation record (same day)

**Formula core** — `src/astrostack/registration/support.py` (pure, numpy, no I/O,
device-agnostic): `star_pair_support` (the §3 formula, verbatim), `arbitrate`
(state machine), `candidate_shifts` (zero / star_map / mode / window+global
surface peaks), `gate_estimate` (rewrite `dx/dy` **and** `source_map` with the
engine's own `scale`), `gate_translation_estimate` (notices + per-engine policy).
Thresholds and their sources are in the module docstring, unchanged from §6.

**Wiring** — one gate, called wherever the host green planes already exist:

| Route | Call | Policy on `unreliable` |
|---|---|---|
| tiled CPU (`--engine tiled`, `model=translation`) | `fits_stack._estimate_registrations` → `_support_gate_translation` | **cull the frame** (`_cull_unsupported_frames`, same mechanism the lattice guard uses); if every mover is unplaceable the run stops with a typed `StackError` |
| tiled GPU batch (`phase_translation_batch`) | same call, on the host planes `prepare_registration_luminance` already downloaded | same ⇒ **CPU/GPU parity by construction**, not by a second implementation |
| drizzle v2 pre-pass (`--drizzle-engine v2`) | `stacking/drizzle_v2_stack._estimate_registrations` | **raise** — that pre-pass cannot drop a frame without desynchronising its caller |
| **fused device route** (`--engine fused`) | **not arbitrated** | announces the gap: one stderr notice (`warn_fused_gate_not_applied`) + `REGGATE=NOT_APPLIED` header (`REPLAYED` when shifts come from the gated tiled cache via `--fused-affine-cache`) |

**Provenance added**: `RegistrationEstimate.support` / `.reg_state`; `REGMETH`
becomes `PHASE+SUPPORT` when any shift was replaced; HISTORY line
`REG nnnn support=0.957 state=override` (only for overrides); registration cache
bumped to **v2** carrying both fields (`null` support → NaN, never 0.0);
telemetry event `{"event": "registration_support", "override": n, "culled": m, …}`.

**Escape hatch**: `ASTROSTACK_REG_GATE=off|warn` (default `enforce`).  `off` prints
one loud notice per process saying that (0,0) translations will be stacked
unaligned; `warn` measures and reports but changes nothing (A/B mode).

**Measured end-to-end effect** (synthetic 4-frame GRBG set with a static pattern
strong enough to collapse phase — `tests/test_registration_support.py`):
| Route | `REGMETH` | star peaks | `star_integrity` |
|---|---|---|---|
| tiled, gate enforced | `PHASE+SUPPORT` | **49** | ok (peak/sky 4.32) |
| tiled, `ASTROSTACK_REG_GATE=off` | `PHASE` | **0** | refused by card 47's gate |
| fused (device, no gate) | `PHASE` | **0** | peak/sky 2.27 — the gap the notice describes |

Recovered shifts on the synthetic set: accepted `(0,0)` at 2 % star support
replaced by `star_map` at 96–98 % with residual 0.16–0.20 px, error 0.02 px
against truth on all three movers.

**Real-data confirmation** (2026-11-16, same day, version 4 of the session — NGC
7293 LP frames at stride 25 = ~5 min baselines, 4 frames, `--engine tiled
--device cpu --registration-model translation`):

| run | `REGMETH` | peak/sky | NaN (G) | `>10·MAD` maxima |
|---|---|---|---|---|
| gate enforced | `PHASE+SUPPORT` | **8.97** | **124** | 126 |
| `ASTROSTACK_REG_GATE=off` | `PHASE` | 7.82 | 4320 | 160 |

The gate repaired exactly the two frames that collapsed: `(0,0)` at 0 % support →
`star_map (30.85, 10.99)` at 79 % support (residual 0.76 px) and `mode (17.37,
−20.37)` at 77 % (residual 1.01 px).  Read the peak column with care: **`n_peaks`
is not an alignment metric** — misregistration splits one star into several local
maxima, so the count rises (160 > 126) while the PSF degrades, exactly the caveat
`star_integrity` documents.  The alignment-sensitive numbers here are peak/sky
(+15 %) and the NaN holes (35× fewer).

That A/B also found a **false refusal in the card-47 gate**: tiled stacks of
dithered frames carry NaN where no frame covered a pixel, and `np.median`/`np.max`
over the raw array made `peak/sky = 0.00`, refusing a master with 126 real star
peaks.  Fixed the same day (finite-sample statistics + reported `nan_fraction`,
ceiling 0.5; 2 new tests).  Lesson recorded in `AGENTS.md`: in image-level gates,
NaN is a state, not a value.

**Tests** — `tests/test_registration_support.py`, 21 tests: formula pinned to the
docstring (denominator `min(|R|,|M|)`, both directions, NaN residual), premise
guard (the vector must still collapse phase, or the suite tells you to retune),
override-to-truth within 0.5 px, clean field ⇒ `ok`, star-poor field ⇒
`unmeasured` (blind, never confident), rotation ⇒ `unreliable`, tol 1/2/3
invariance, `warn` never moves pixels, `off` loud once, cull keeps the reference
and refuses when nothing can be placed, cache roundtrip incl. the `null`-support
bug, and the two other engines' wiring (drizzle v2 override + raise, fused notice
gating).  `tests/test_sentinel_repair.py` cache-version pin updated to v2 with
the reason stated — that pin is what caught the `null`-support roundtrip defect.

**Still open**
* Fused device port (kernel or a cheap device-side support measure) — until then
  `--engine auto` on fixed-pattern sessions must be told to run tiled first.
* `no_reliable_translation` (11/139 measured) hands off to nothing today: the
  notice suggests `--registration-model star` but does not switch to it.
* Telemetry is one aggregate event per run; per-frame `REGSUP`/`REGSTATE` rows in
  `status.jsonl` would let a supervisor watch the override rate climb.
* `s_ok` false-alarm rate is measured on M45 (11 pairs) + NGC 7023 (14 pairs)
  only; a ≥100-pair multi-field sweep should run before the gate is presented as
  validated on dense fields (the class that broke `ASTROSTACK_STAR_GUARD`).
* Card 47's stale masters stay stale; re-stacking Helix with the gate on is the
  natural next acceptance run.

