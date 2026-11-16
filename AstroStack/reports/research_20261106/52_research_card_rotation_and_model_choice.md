# Card 52 — measured field rotation, and why no registration constant is right (AP-7)

Date: 2026-11-16 · Status: **measured; the un-hardcode shipped, the bound did NOT**
Runtime: `py -3.13` CPU (GPU untouched — doctrine #10) · Author: assistant
Follows: card 48 (star-pair support as arbiter), card 49 (fused probe gate), card 51 (one brain, one pipe), card 50 (metric core)
Opens: **AP-7b** (rotation-vs-resolution curve + preflight wiring), lesson **S26**

---

## 1. Question

`ai/agent.py:472` hardcoded `registration = "star"` for every OSC dataset while
`cli.py:1727` makes `registration_model != "star"` one of the 14 drizzle-v2
clauses — card 51 §1 called this a self-lock: whenever the brain recommended
drizzle it also blocked the better drizzle engine. AP-7 was supposed to remove
the constant and hand drizzle v2 back to AP-4.

Three questions, answered by measurement before any code:

1. Is there field rotation in the sessions we own, and how big is it in pixels?
2. Which arbiter can actually see it (card 48 taught that a weak arbiter is worse
   than none)?
3. If we switch the model, what does the *image* do? (canon F48: pixel-affecting
   defaults change only with evidence + gates.)

## 2. Method

Read-only probe: `scripts/probe_registration_model_20261116.py`
Evidence: `reports/research_20261106/52_registration_model_evidence.json` (16 pairs, 4 fields,
`+1/+4/+10/+30` frames), `52_rotation_fit_parity.json` (8 pairs, wide baselines
`+1/+30/+150/+300/+500`), `52_wide_baseline_rotation.json`, `52_pixel_truth_units.json`.

Every input goes through the production chain (card 48 rule: a probe must not
invent preprocessing): `fits_stack._read_image` → `cfa.convert_pattern_to_grbg` →
`cosmetic_correction(sigma=8.0, warm_fraction=0.0)` → `cfa.grbg_green_superpixels`.

Two independent rotation estimators per pair, deliberately:

* **anchor** — production star chain, full triangle matching + RANSAC
  (`registration/pipeline.py:511-537`, `min_inliers` 4/6, `ransac_threshold=2.0`),
  `rot = degrees(atan2(m[1,0], m[0,0]))`;
* **new** — `registration.model.rotation_from_paired_centroids`, a closed-form
  Procrustes/Umeyama similarity fit on the centroid lists the support gate has
  *already* extracted (Chronos law Đ4: no extra frame read, no triangle matching).

Scored against the live arbiter (`support.measure_translation_support`, same
formula and `SupportGateParams` as production), plus a real 2-frame stack A/B with
the card-50 metric core (`qc.beauty_metrics.measure_master`).

## 3. Results

### 3.1 Rotation exists, is monotone in Δt, and is invisible at short baselines

| field | Dec | pair | Δt | anchor rot | centroid-fit rot | Δ | corner displacement (plane px) |
|---|---|---|---|---|---|---|---|
| NGC 7293 (helix_825) | −33° | +1 | 11 s | +0.0058 | −0.0004 | 0.0175 | 0.007 |
| | | +30 | 401 s | −0.0184 | −0.0099 | 0.0085 | 0.162 |
| | | +150 | 1670 s | −0.0755 | −0.0795 | 0.0040 | 1.303 |
| | | +300 | 3330 s | −0.1237 | −0.1414 | 0.0177 | 2.317 |
| | | +500 | 5560 s | −0.1746 | −0.1936 | 0.0190 | **3.172** |
| M 45 | +19° | +1 | 23 s | −0.0091 | −0.0093 | 0.0002 | 0.152 |
| | | +30 | 418 s | +0.0101 | +0.0069 | 0.0032 | 0.114 |
| | | +150 | 2093 s | +0.0472 | +0.0435 | 0.0038 | 0.712 |
| 4 fields × 4 pairs (short) | | +1…+30 | ≤682 s | \|rot\| ≤ 0.033 | | | ≤ 0.61 |

* The two estimators agree to **≤ 0.019°** and the sign matches in **7 of 8** pairs;
  the exception is the 11-second pair, where both are at the noise floor. The
  cheap estimator is therefore usable in production at zero extra I/O.
* Sign is **consistent within a field and opposite between fields**, and
  monotonically grows with Δt → real field rotation, not scatter.
* Noise floor of a single pair ≈ **0.015°**, i.e. at 11 s baselines the measurement
  is meaningless. An early reading of this card ("rotation negligible, translation
  always adequate") was an artifact of only measuring short baselines and had to
  be re-measured at wide ones. **That retraction is part of the record.**
* `PC_ROTATION_VETO_DEG = 2.0` (card 28 §7.6, marked *provisional*) corresponds to
  **32.8 plane px** of corner displacement — ~22× looser than card 48's own
  `r_max_px = 1.5`. It is a garbage tripwire for a failed PC output, not a model
  chooser, and must not be reused as one.

### 3.2 The star model is not a safe superset: it can alias catastrophically

NGC 7293, Δt = 802 s (+60 frames), raw triangle+RANSAC fit:

```
rot = -7.2217 deg   tx = 2980.6 px   scale = 1.11704   confidence = 0.0291
star-pair support of its own translation = 0.000
gate escalation answer: star_map (48.80, -36.54) at 0.7699 support
```

7.2° in 13 minutes is physically impossible (the monotone trend above says ~0.04°).
Production survives this only because the plausibility guard
(`registration/pipeline.py:624-636`: `|rot| > 45°`, scale outside 0.7–1.3,
`|dx| > 0.8·w`, `confidence < 0.05`) rejects it — i.e. by a magnitude fence, not by
anything that understood rotation. The correct answer was a translation, recovered
by the support gate at 77 %.

### 3.3 Arbiters that look decisive and are not (negative results)

| candidate arbiter | measured behaviour | verdict |
|---|---|---|
| MAD of the difference of a shifted pair | separated correct alignment from zero-lag by only **1–3 %**, and flipped its winner between pairs | **rejected** — noise-dominated: stars occupy a fraction of a percent of pixels |
| FWHM of a 2-frame mean | margin over zero-lag 1.03–1.14, winner flips | **rejected for large offsets** — two frames 164 px apart put each star beside *empty sky*, so the PSF of each copy stays sharp. FWHM only senses misregistration of order a few px |
| star-pair support (card 48) | 16/16 pairs correct with the right convention, ~0 for the wrong ones (median 0.738 vs 0.005) | **kept** — and reused unchanged, no new threshold |

### 3.4 Convention audit (this is where the card's own two errors live)

The gate's shift convention was pinned **by construction**: shift a real plane by a
known offset and ask the production helper what wins.

| candidate scored | median support | ok pairs |
|---|---|---|
| true offset | **0.97** | 5/5 |
| negated | 0.01 | 0/5 |
| half | 0.01 | 0/5 |
| double | 0.01 | 0/5 |
| zero | 0.01 | 0/5 |

Therefore: `star_pair_support(ref_pts, mov_pts, dx, dy)` scores whether
**`ref + (dx,dy)` lands on `mov`** — the `source_map` (ref→source) convention —
while `compute_affine_transform` solves `ref ≈ A·mov + t`, so the gate's shift is
**−t**. Getting this wrong twice produced the false finding "the star model's
translation pairs no stars at all":

* first as a *units* error, because `mosaic[1::2,1::2]` and
  `grbg_green_superpixels(mosaic)` are **the same 1536×1080 sampling**: "full
  resolution" in this codebase means the *Bayer mosaic* (3072×2160, hence
  `FULL_RES_PER_SUPERPIXEL = 2.0`), while registration and the gate live at half
  that. Dividing a plane-space shift by 2 invented an error that never existed.
* then as the *sign* error above.

Both are now pinned by `tests/test_registration_model.py` (axis-named returns: the
first published version named the `(y,x)` translation components `tx, ty` and added
them back swapped — rotation tests stayed green while the translation-only residual
read 36–117 px on real pairs where physics says ~0).

### 3.5 The decisive A/B: switching the model changes the picture, and not in the
### direction the roadmap wanted

Same machine, same 4 frames (`bench_siril/in`, indices 0/15/30/45 → Δt 168/336/504 s),
gate ON. Measured corner smear of those exact pairs: **0.242 / 0.797 / 0.633 px**,
and frame +30's phase answer collapsed to `(0,0)` and was **repaired by the gate**
(`star_map (28.01,−30.91)`, 71 % support, residual 0.54 px) — the protection worked.

**Gated tiled route, by hand** (`astrostack.cli stack --engine tiled`, both `3840×2160`,
same rectangle, so directly comparable). Headers: `REGMETH=PHASE+SUPPORT` +
`REGMODEL=TRANSLATION` with pure-translation maps (`map0=1,0,-76.36`) versus
`REGMODEL=STAR` with maps carrying linear terms
(`map0=1.0001244,0.0000953 / map1=-0.0003,0.9999473`); the translations themselves
differ by 0.24-0.80 px. (`REGMETH` names the *estimator*, `REGMODEL` the *transform
model* -- both are needed to read these runs, which is why the harness prints both.)

| metric | `translation` (+gate) | `star` | change |
|---|---|---|---|
| fwhm_px | 3.778 | **3.427** | translation **9.3 % worse** |
| elongation | 1.210 | 1.133 | 6.8 % worse |
| n_stars | 132 | **162** | 19 % fewer |
| snr_per_sqrt_s | 6.345 | 6.691 | 5.2 % worse |
| peak/sky | 10.50 | **11.17** | 6.0 % worse |
| delta_e_sky | 1.219 | 1.220 | equal |
| bg_gradient_pct | 0.1037 | 0.1027 | equal |

Headers show the mechanism: `REGMETH=PHASE+SUPPORT` with pure-translation maps
(`map0=1,0,-76.36`) versus `REGMETH` star maps carrying linear terms
(`map0=1.0001244,0.0000953 / map1=-0.0003,0.9999473`) and translations differing by
0.24–0.80 px. So star's win is sub-pixel affine precision, not rescue from a
catastrophe.

**RAM autopilot route** (`cli_advanced stack`, 4 same frames, compared over the
identical source rectangle computed from the masters' `CLIPX/CLIPY/CLIPW/CLIPH` —
an earlier take compared different canvases and manufactured a fake +315 % gradient
change, the exact card-50 mistake):

| metric | `STAR_BASED` | `AUTO` | change |
|---|---|---|---|
| peak/sky | **9.64** | 7.88 | AUTO **−18 %** |
| snr_per_sqrt_s | **5.33** | 4.82 | −9.5 % |
| fwhm_px | 4.017 | 3.988 | 0.7 % better |
| n_stars | 60 | 71 | +18 % |
| bg_gradient_pct | 0.0373 | 0.0997 | worse ×2.7 |

**F48 gate: FAIL on both routes.** `AUTO` on the RAM engine is worse because that
pipeline can veto an unsupported shift (AP-1) but cannot repair one, so AUTO's extra
phase rung adds frames it cannot fix.

### 3.5b Reproduced independently -- and the magnitude depends on the call path

To stop this being one hand-run result, the harness is now permanent:
`scripts/ab_registration_model_20261116.py` (the AP-7b instrument). It stacks the
same frames through `stack_fits` under each model, crops both masters to the
intersection computed from their own `CLIP*` keys (falling back to the full array
when a route writes none -- the engines differ here, so the harness reads headers
instead of assuming), measures the corner smear of the *same* pairs with the new
estimator, and prints a F48 verdict + JSON (`53_model_ab_helix_lp.json`).

| metric | `translation` | `star` | change | direction |
|---|---|---|---|---|
| fwhm_px | 3.786 | 3.629 | **-4.16 %** | star better |
| n_stars | 133 | 147 | +10.53 % | star better |
| peak/sky | 9.691 | 10.31 | +6.43 % | star better |
| elongation | 1.209 | 1.179 | -2.51 % | star better |
| snr_per_sqrt_s | 6.267 | 6.257 | -0.16 % | equal |
| delta_e_sky | 1.116 | 1.117 | +0.10 % | equal |
| bg_gradient_pct | 0.0810 | 0.0790 | -2.36 % | star better |

Measured smear of these exact pairs: **0.283 / 0.911 / 0.750 plane px**; frame +30
collapsed to `(0,0)` and was repaired by the gate at 53 % support -- the protection
worked and `translation` still lost. Two honest notes: the FWHM gap is 4.16 % here
against 9.3 % in the hand-run, because the CLI tiled route applies its own
normalization/rejection defaults while the harness calls
`stack_fits(combine="mean", normalize="addscale")` directly; and 4.16 % sits inside
the 5 % F48 band, so *this single point* does not by itself reject a `translation`
default. What both runs agree on, and what the rule must respect: **star never
loses, and the loss shows up below 1 px of smear.** One point is not a curve --
hence `SAFE_CORNER_PX = None`, and AP-7b exists to sweep it.

### 3.6 What this does to the rule I came here to write

The rule I intended to ship was "translation unless the corner smear exceeds card
48's `r_max_px = 1.5 px`". §3.5 falsifies the bound: translation lost 9.3 % FWHM at
**0.797 px**, and lost on *every* axis. A bound somewhere below 0.8 px is required,
and there is exactly one data point on that curve — quoting 0.15 px from it would be
fake precision, which the method forbids. So the shipped module records the bound as
**not established** and returns the model that measured better, with the numbers in
the reason string.

## 4. Shipped code

| file | what |
|---|---|
| `src/astrostack/registration/model.py` (new) | `rotation_from_paired_centroids` (Procrustes/Umeyama on already-extracted centroids, 8 px catch radius + 4 px acceptance radius + one MAD rejection pass), `corner_displacement_px`, `choose_registration_model`, `ModelDecision(value, reason, evidence)`, `SAFE_CORNER_PX = None` |
| `src/astrostack/ai/agent.py` | `registration = "star"` constant **removed** → `"auto"`; new `_registration_method_for_ram()` routes `auto` → `STAR_BASED` on the RAM engine with the A/B in the docstring (behaviour-neutral, F48); pinned fields still never rewritten |
| `src/astrostack/pilot/plan.py` | `build_plan(..., rotation_decision=)`; `auto` resolves through the rule (one implementation, doctrine #7); a decision supplied against an already-fixed recommendation **raises**; pin keeps its contract but now says what the measurement would have chosen; `choose_drizzle_engine` docstring corrected (the self-lock description is history, cited) |
| `scripts/probe_registration_model_20261116.py` | the probe, including the convention grid and the two rejected arbiters |
| `scripts/ab_registration_model_20261116.py` (new) | permanent same-rectangle model A/B harness (AP-7b instrument): stacks each model through `stack_fits`, crops by `CLIP*`, measures the smear of the same pairs, prints a F48 verdict + JSON |
| `tests/test_registration_model.py` | 20 tests: golden vectors (pure rotation 0.25° → 1e-3, pure translation → identical residuals i.e. the swap regression, 0.42° needs 2 passes / 8 px catch, 2 px catch starves → `None`, implausible scale → `None`, outlier resistance, determinism), the corner formula against the 2.86 px anchor, and rules 0/1/2/3 |
| `tests/test_pilot_plan.py` | `auto` is not a constant; the measured star answer still blocks v2 *and names the clause*; translation is reachable **only** against an explicit bound; pin and raise paths |
| `tests/test_auto_config.py` | RAM route: `auto` → `STAR_BASED`, pin untouched, and RAM/plan agreeing on today's answer by different roads |

Suite: see §6.

## 5. Consequences for the roadmap (this is the part that changes plans)

1. **AP-7 is only half done and the second half is not what was scoped.** The
   constant is gone; the *unlock* of drizzle v2 is **not** available by choosing
   translation, because translation measurably loses (or ties) on every axis.
   AP-7b is opened: sweep `scripts/ab_registration_model_20261116.py` over
   >=4 fields x >=4 baselines, regress the `fwhm_px`/`n_stars` loss against
   `max_corner_px`, and set `SAFE_CORNER_PX` where the loss crosses the 5 % F48
   band. Only then can the plan pick translation with evidence and hand v2 back.
2. **The drizzle-v2 clause `registration_model != "star"` deserves a second look.**
   It encodes an engine limitation (v2 warps translation-only), not a data fact.
   If star genuinely wins on real sessions, the right fix is to give v2 an affine
   warp — or accept that v2 does not apply to rotating sessions and stop calling it
   a self-lock. Recorded against AP-7/AP-12 rather than silently inherited.
3. **AP-4's prerequisite is re-pointed** from "AP-7 un-hardcode" to **AP-7b**
   (the bound), because a plan that resolves to `star` today still blocks the
   engine AP-4 was supposed to claim.
4. **A cheap production rotation meter now exists** and costs no extra read — it
   belongs on the Chronos stream (Đ4) and in the per-frame report.

## 6. Verification

* targeted: `tests/test_registration_model.py` 20 passed · `tests/test_pilot_plan.py`
  + `tests/test_auto_config.py` + `tests/test_registration_support.py` +
  `tests/test_gui_status.py` — see commit message for the run.
* full suite on `py -3.13`: recorded in the commit (`/tmp/full_ap7.log` this session).
* real data: 4 fields × 4 short pairs + 2 fields × 5 wide pairs (probe JSONs), plus
  the two A/B stacks above with headers (`REGMETH`, `REGGATE`, `CLIP*`) kept in the
  masters.

## 7. Perf budget measured

* probe pair: 0.73–2.09 s (dominated by two frame reads + star detection); the
  centroid-fit rotation itself runs on ≤120 points and is microseconds.
* production cost of the new estimator: **0 extra frame reads** (Đ4) — it reuses the
  gate's centroid lists; observed as part of the 2.73 s fused gate run of card 49.
* the model A/B runs: tiled 4 frames ≈ 1–2 min each on CPU, RAM path ≈ 30 s.

## 8. Fallback policy

No silent fallback anywhere in this card. `rotation_from_paired_centroids` returns
`None` (not a guess) when < 8 pairs survive or the scale is implausible;
`choose_registration_model` returns the measured-better model with an explicit
"no bound established" reason rather than inventing a bound; `build_plan` raises when
a measurement is supplied against a fixed recommendation; the RAM route is pinned to
the measured-better method and says so in the config path.

---

Retractions kept on purpose: §3.1's "rotation negligible", §3.4's two convention
errors, §3.5's first invalid A/B (different canvases), and the 1.5 px bound of
§3.6. Each was a plausible reading that measurement overturned.
