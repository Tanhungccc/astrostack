# Card 53 — the cosmetic warm/hot gate eats stars (AP-19 root-cause candidate)

Date: 2026-11-16 · Status: **cause identified, fix NOT yet implemented**
Runtime: `py -3.13` CPU/GPU-torch untouched (doctrine #10) · Found while verifying AP-4 M2
Roadmap: opens **AP-23**, re-points **AP-19**, lesson **S28** · Canon: F48 (pixel-affecting defaults)

---

## 1. Trigger: a real-data run of `pilot.run` looked worse than the card 52 A/B

The M2 verification run on 4 Helix LP frames (`bench_siril/in`, indices 0/15/30/45)
produced a master with **fwhm 3.941, n_stars 78, peak/sky 5.37**, while card 52 §3.5
measured `star` on the same frames at **3.427 / 162 / 11.17**.  Same engine, same
registration model.  So a *non-tested variable* differed — and chasing it found a bug.

## 2. Attribution, one knob at a time

Everything else fixed (`registration_model=star`, `combine=mean`,
`normalize=addscale`, `device=cuda`, 4 frames):

| variable | fwhm_px | n_stars | peak/sky | verdict |
|---|---|---|---|---|
| `combine` median vs mean | 4.010 / 3.939 | 72 / 81 | 5.60 / 6.35 | real but small (~15 %) |
| `normalize` addscale vs none | 3.939 / 3.949 | 81 / 82 | 6.35 / 6.80 | negligible |
| **`warm_fraction` 0.0 → 0.3** | **3.436 → 3.939** | **163 → 81** | **10.33 → 6.35** | **this is it** |
| `warm_fraction` 0.0 → 0.15 | 3.981 | 93 | 6.55 | same damage class |

Measured damage of the autopilot's own choice at 4 frames:
**+14.6 % FWHM, −50 % detected stars, −39 % peak/sky**.  Cross-check that pins the
attribution: `astrostack.cli` defaults `--warm-fraction` to **0.0** (cli.py:573), and
this card's `warm_fraction=0.0` run gives fwhm 3.436 / n_stars 163, i.e. it reproduces
card 52's CLI-measured 3.427 / 162 to within 0.3 % — the two doors differ by exactly
the knob that `recommend_config` turns on.  And `recommend_config` raises
`warm_fraction` when SNR is *low* (`median_snr` 5 → 0.5, 15 → 0.4, else 0.3,
agent.py:486-491), i.e. the repair is most aggressive exactly on the faint data where
compact sources matter most.  This is a live production default: GUI and
`cli_advanced stack` both run it through `auto_configure`.

## 3. Mechanism (read from the writer, then confirmed by counting flags)

`cosmetic_correction(sigma=8.0, warm_fraction=f)` — `src/astrostack/cosmetic.py:406-556`:

* **hot gate** (line ~520): requires `dev_same > σ·scale`, `dev_cross > σ·scale`,
  and `centre > same_max`.  The last test was written to protect stars, and it does
  protect the *wings* — but a star **core** is precisely the pixel that exceeds its
  brightest same-colour neighbour, and a compact PSF (FWHM ≈ 3.5 px at this format)
  also clears `dev_cross > 8·scale`.  So the core passes.
* **warm gate** (line ~533): `centre > warm_level` with
  `warm_level = same_median + f·(σ·scale) = same_median + 2.4·scale` at f = 0.3,
  plus `centre > cross_median + scale`.  Two consequences:
  1. **2.4 MAD above the same-colour neighbourhood median is a noise-tail threshold,
     not a thermality threshold.**  A few percent of pure-noise pixels exceed it by
     chance, and they are then replaced by the local same-colour median, which
     flattens the background field the star detector later measures against.
  2. **No neighbourhood-level guard.**  A warm site is warm *alone*: its same-colour
     neighbours sit at sky.  A PSF wing is elevated *together with* its neighbours.
     The gate cannot tell those apart, so every wing pixel that is above
     `median + 2.4·scale` and below its brightest neighbour qualifies — and gets
     replaced toward sky.  The docstring's claim "stars fail the cross-channel
     isolation test" is therefore only true for the hot branch, not for warm.

Counting where the flags actually land (frame 0 of the A/B set, sky 1198 ADU,
class MAD 59.3, 120 detected stars, footprint radius 5 px ≈ 0.11 % of the frame):

| `warm_fraction` | pixels repaired | % of frame | of which inside star footprints | footprint pixels touched |
|---|---|---|---|---|
| 0.0 (hot only) | **75** | 0.001 % | **74 = 98.7 % of all flags** | star cores are the hot gate's main product |
| 0.15 | 817 145 | **9.85 %** | 1 411 | ~15 % of footprint area |
| 0.30 | 147 286 | **1.78 %** | 813 | ~8.6 % of footprint area |

Two separate over-reach modes, both real:
- the **hot** gate spends ~all its budget on star cores (74/75);
- the **warm** gate repairs 1.8–9.9 % of the frame, and shaves ~9–15 % of each star's
  footprint, which is exactly what broadens the PSF and kills detections.

## 4. What the cure must satisfy (not implemented yet — this is the spec)

1. **Isolation must mean "alone against sky", not "above my own neighbourhood
   median by 2.4σ".**  Candidate guard: a flagged pixel's same-colour neighbourhood
   must itself be at background, e.g. `same_max ≤ sky + k·scale` (k measured, not
   guessed); for warm pixels additionally require the excess to be *non-PSF-shaped*
   (the site is the local maximum of a monotone-decreasing profile only if it is a
   star — reject that case).
2. **An absolute significance floor for warm detection**, scaled by the number of
   pixels at risk: flagging 1.8 % of a frame as thermally elevated on a 10 s sub
   exposure is not physical; the flag rate itself is a measurable acceptance metric
   (target: the hot-flag rate at `warm_fraction=0`, i.e. ≤ 1e-5 of pixels, and even
   those should not be star cores).
3. **Prefer real calibration over statistical guessing** — with a master dark,
   thermality is removed by subtraction, so `warm_fraction` should default to 0
   whenever a dark is available (the analysis already reports `has_dark`) and the
   autopilot should *lower* the knob, not raise it, as SNR drops.  The current
   direction (SNR ↓ ⇒ warm ↑) is backwards: low SNR means the noise tail crosses any
   relative threshold more easily.
4. **Verification protocol before shipping** (doctrine #8, gate >5 % = reject):
   ≥4 fields × `warm_fraction ∈ {0, 0.15, 0.3, 0.5}`, same frames, same rectangle,
   metrics = card-50 `measure_master` + `star_integrity`, plus the flag-location
   table above.  Ship only if stars come back without re-introducing the spikes the
   gate was built for — the 43-file Helix folder and M45 both contain real hot
   pixels, so a "just disable it" answer is not acceptable either.
5. A golden test must pin the PSF case explicitly: synthetic star + synthetic warm
   pixel, identical statistics ⇒ repair mask may flag the warm pixel and must NOT
   touch any pixel inside the star's footprint.  That test does not exist today
   (`tests/test_cosmetic.py` passes and the damage is invisible to it).

## 5. Consequences for the roadmap

* **AP-23 opened** — cure the cosmetic over-reach (spec §4) and re-run the card-50
  matrix.  This is the first quality item with a *measured mechanism* behind it.
* **AP-19 re-pointed** — "we detect 19–25 % fewer stars than Siril" now has a
  quantified candidate that reaches ~50 % in a 4-frame session; AP-19's earlier
  hypotheses (S/N floor, fused rejection, debayer) must be re-measured *after*
  AP-23, because they were all measured with the repair switched on.
* **F48 reminder**: the autopilot changed a pixel-affecting default
  (`warm_fraction`) with a rule that has since been shown to run in the wrong
  direction.  A pinned-by-user escape hatch exists, so nothing was unrecoverable —
  but "no manual knobs" is exactly why the default has to be right.
* AP-4 M3 (re-pointing GUI/CLI/agent at `pilot.run`) should NOT ship before AP-23:
  the executor is correct, but the plan it faithfully executes contains this
  default.  That ordering is a decision, not a delay.

## 6. Reproduce

```
# metric attribution (4 Helix LP frames, everything else fixed)
PYTHONPATH=src PYTHONUTF8=1 py -3.13 - <<'PY'   # see §2 table
...  stack_fits(..., registration_model='star', combine='mean',
                 normalize='addscale', warm_fraction=0.0 / 0.15 / 0.30)
PY
# flag locations: cosmetic_correction(mosaic, sigma=8.0, warm_fraction=f) and
# intersect the returned mask with star_centroids() footprints (radius 5 px,
# plane->mosaic scale 2).
```

Card 52 §3.5's A/B numbers stay valid (they were produced by
`scripts/ab_registration_model_20261116.py`, which pins `warm_fraction` through the
plan) — but any *cross-card* comparison of absolute fwhm/n_stars must now state
`warm_fraction`, because it is a first-order variable.
