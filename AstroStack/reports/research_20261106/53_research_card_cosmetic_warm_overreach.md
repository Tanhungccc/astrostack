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

---

# IMPLEMENTATION RECORD (same day) — shipped, and it changed the plan twice

Status: **AP-23 implemented** (guards + default), AP-19 partially closed, **AP-24
opened**, lesson **S29**.  Contract file: `tests/test_cosmetic_star_protection.py`
(11 cases, written *before* the fix; 8 of them failed red on the old gate, exactly
as §2/§3 predicted).

## 7. What the guards are

`src/astrostack/cosmetic.py` gained two named, measured constants; the rule is
implemented once and mirrored by construction in **four** copies that already
existed (numpy host, CuPy single-frame, CuPy batch/fused-prep, and the NVRTC
kernel — the kernel's literals are now *injected* from the Python constants via
`_guard_defines()` so they cannot drift):

| constant | value | provenance |
|---|---|---|
| `WARM_MIN_EXCESS_SIGMA` | 4.0 local MADs | pure-noise frame measures 4.5e-5 flagged at this floor = P(z>4/1.13)~3.2e-5 analytic tail; genuine repeating sites measure ~4 MADs, so flooring higher cannot preserve the feature |
| `SPIKE_ISOLATION_RATIO` | 0.75 | `rho=(centre-cross_median)/(centre-same_median)`: ~1.0 single-site defect vs ~0.17 star core (measured: undersampled stars, annulus/core 0.93 @1 px) |

`recommend_config` no longer raises warm with falling SNR — it recommends
**0.0** always (`agent.py`, reason string records why and cites this card).

## 8. Measured effect on real data (4 Helix LP frames, one knob at a time)

| `warm_fraction` | before the guard | after the guard |
|---|---|---|
| 0.0 | fwhm 3.436 / n_stars 163 / peak-sky 10.33 | **3.346 / 166 / 17.19** |
| 0.15 | 3.981 / 93 / 6.55 | 3.360 / 165 / 17.43 |
| 0.30 | 3.939 / 81 / 6.35 | 3.360 / 165 / 17.43 |
| 0.50 | — | 3.360 / 165 / 17.43 |

* Warm damage is gone: worst delta vs warm=0 is **+0.4 % fwhm, −0.6 % detections**
  (was +14.6 % / −50 %), i.e. inside the doctrine-8 2 % gate.
* The knob is now inert for any `fraction <= 0.6` (all of them resolve to the
  4-MAD floor) — it can no longer be turned into a weapon by a policy bug.
* **Second, unexpected win at warm_fraction=0.0**: peak/sky 10.33 -> **17.19**
  (+66 %), fwhm −2.6 %, detections +2 %.  That is the *hot* gate being stopped
  from erasing star cores — the 74-of-75 finding from §3, which §2's metric table
  had attributed to "negligible" because 75 pixels looked too few.  They were 75
  of the most important pixels in the frame.  Card 52's `star` arm (11.17) is now
  the *old* number for the same frames and route.

## 9. The cost, measured — and why it is accepted

`tests/test_sentinel_repair.py` broke, and the reason is a real trade, not a
regression to hide.  Same 24-frame synthetic sequence, residual on the injected
trail band:

| injected structure | guard off (pre-fix) | guard on |
|---|---|---|
| 1-px-wide line, 960 ADU | 0.32 sigma (cosmetic ate 150 px) | **0.57 sigma** (81 px) |
| 2-3 px-wide trail | **−0.21 sigma** (negative: over-subtracted scar) | +0.85 sigma (3 px) |

A pixel in the middle of a 1-px *line* has two bright cross-neighbours, so rho
~0.5: the gate now reads lines as **structure**, which is the intended semantics —
a satellite/debris trail must be rejected by the stack with the offender named
(`SENTFRM=5`, sentinel path), not erased in place by a hot-pixel filter.  Both
tests now also assert `resid > 0`: the pre-fix "better" number was a dark scar,
which is a *worse* answer that happened to score well.  The narrow-line test keeps
the strict <=0.5 sigma idea as a 0.6 sigma bar with the two measurements written
into its docstring.

## 10. Post-AP-23 head-to-head vs Siril (all four fields re-run from scratch)

20 frames/field, defaults both sides, `--engine tiled`; the stored card-50 Siril
columns were re-measured, not reused (see S29 for why reuse became suspect).

| field | fwhm_px ours/Siril | n_stars ours/Siril | snr/√s | delta_e_sky | bg_gradient_pct |
|---|---|---|---|---|---|
| helix_lp | 3.473 / 3.663 = **0.95 win** | 279 / 350 = **0.80** | 1.503 / 1.396 = 1.08 | 1.243 / 0.335 = 3.7 loss | **0.066 / 0.164 win** |
| m45 | 3.552 / 3.638 = **0.98 win** | 827 / 842 = 0.98 parity | 2.024 / 2.168 = 0.93 | 1.739 / 0.655 loss | 0.340 / 0.544 win |
| helix_825 | 3.452 / 3.570 = **0.97 win** | 225 / 276 = **0.82** | 1.598 / 1.524 = 1.05 | 0.827 / 0.108 loss | 0.316 / 0.641 win |
| ngc7023 | 3.764 (Siril refused: <6 stars) | 147 | 0.970 | 49.7 | 0.079 |

* **AP-19 partially closed**: the Helix star deficit moved −25 % -> **−20 %**
  (helix_lp detections +6.9 %) and −19 % -> −18 % on the 825-frame folder.  The
  remaining deficit is real and still unexplained — §2's other hypotheses must be
  measured with the repair now correctly inert.
* **AP-18 (`delta_e_sky`) is untouched** (3.7–7.6x worse), so the colour axis has
  an independent cause.  It stays the gate of AP-5.
* Caveat recorded honestly: `snr_per_sqrt_s` moved −5.7 % on helix_lp and +5.7 %
  on helix_825 between the two runs.  It is the only metric in the table without a
  published standard error, so treat single-run differences below ~10 % as noise
  until it gets one (`fwhm_se` exists, `snr_se` does not).

## 11. New work this produced

* **AP-24** — replace per-frame statistical warm detection with the
  **repeat-site map** measured in §3/§5: sites flagged in >=75 % of frames at the
  same detector coordinate (845 sites over 8 frames = 1.0e-4 of the frame).
  Noise cannot repeat; stars move with the dither; a thermal site does not.  It
  fits Chronos Đ4 (rides the same read stream) and gives the *dark-free* warm map
  the autopilot should actually want.
* **S29** — the benchmark harness itself had the card-47 stale-artefact bug:
  `--reuse-siril` returned any `seq/stacked.fit` present in a **fixed** temp dir,
  so three fields were compared against the Helix LP Siril master until the
  identity manifest (`seq/frames.identity.json`, sha256 of name|size|mtime) and
  the field-specific default work dir landed.  Reuse now refuses without a
  matching manifest instead of quietly lying.
