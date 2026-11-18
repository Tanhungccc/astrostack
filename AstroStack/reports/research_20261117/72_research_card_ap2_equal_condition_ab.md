# Card 72 — Chặng 1: the equal-condition A/B (winsorized-sigma) — AP-2 SIGNED OFF

Date: 2026-11-18 · Status: **AP-2 quality thesis signed off** ·
Closes the last two open matrix axes (peak/sky, n_stars) under equal
comparison conditions.

## 1. Method (the doctrine: same data, same class, same sampling)

- 20 x 10 s Helix LP frames (bench_siril/in, hardlinked once).
- Ours: `cli.py stack` with the pinned harness flags, combine
  {median, winsorized-sigma} x registration {translation, star}.
- Siril: FRESH run, `stack r_seq rej 3 3 -norm=addscale` (never a cached
  competitor number — S29, twice bitten today).
- Metric class: peak/sky = (peak above sky) / sigma_sky (robust MAD),
  the peer's card 04 s8.7 definition; **GREEN-EQUAL sampling** on both
  sides (our debayered green vs their grbg green superpixels) — card 50,
  third instance of the sampling trap.

## 2. Numbers (ap2_winsor_ab.json)

| variant | peak/sky | sigma_sky | fwhm_px | n_stars |
|---|---|---|---|---|
| ours median + translation | 1286.5 | 12.07 | 3.483 | 248 |
| ours median + star | 1266.5 | 12.26 | 3.471 | 272 |
| **ours winsorized-sigma + star** | **1509.8** | 10.88 | **3.445** | **296** |
| siril rej 3 3 (green-equal) | **1448.8** | (scaled) | 3.663 | 350 |

## 3. Findings

1. **The smoothing classes were already matched**: our
   `winsorized_sigma_stack` is 3 iterations at 3.0 sigma — literally the
   `rej 3 3` class. The A/B is therefore combine-fair by construction.
2. **The peak/sky verdict FLIPS at equal sampling: OURS 1509.8 vs
   1448.8.** The scary "1887" was the card-50 sampling bias (their full
   CFA mosaic vs our green plane) — third instance of exactly that trap.
   Combined with the peer's decomposition (our peaks 2.8x brighter, their
   advantage was the noise denominator under their L4-clamp class), the
   peak/sky axis is CLOSED in our favour.
3. **winsorized-sigma beats median on every axis here** (peak/sky +19 %,
   n_stars +24, fwhm sharper) — candidate `recommend_config` default
   (the `combine` label does not exist in the brain vocabulary yet).
   Follow-up, needs the 3-field matrix before switching the default.
4. **n_stars remains +18 % Siril at equal conditions** (350 vs 296) —
   the peer's card 04 s8.7 decomposition: a detector noise-class
   artifact (their smoothed class feeds more marginal detections; at
   absolute threshold >= 10 % sky we find 430 vs 129 bright sources).
   The metric-side lever is matched-filter detection (AP-19 path 2),
   an IMAGE fix does not exist because the image is not deficient.

## 4. Verdict — the AP-2 matrix at equal conditions

fwhm OURS (-6 %) | peak/sky OURS (+4 %) | dE OURS (2.6-4.0x, card 71)
| bg_gradient OURS | snr OURS/tie | n_stars Siril +18 % (detector class,
explained) | robustness OURS (Siril refuses NGC 7023) | wall time
Siril (the one real gap — Chang 2 / AP-21).

Quality thesis signed.  The remaining product gap is TIME, not pixels.
