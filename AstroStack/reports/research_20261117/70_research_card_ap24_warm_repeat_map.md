# Card 70 — AP-24: the warm repeat-site map (noise does not repeat)

Date: 2026-11-18 · Status: **implemented (§3)** · Roadmap: **AP-24**

## 1. The rule (already measured — card 53 §5)

Card 53 proved the per-frame warm test impossible: genuine warm sites on
10 s subs measure ~4 MADs, inside the sky-noise tail (a relative threshold
"repaired" 1.78 % of a real frame and cost fwhm +14.6 %).  The measurable
signature is RECURRENCE: **a site flagged in >= 75 % of the frames at the
same detector coordinate is thermal** (measured 845 sites / 8 frames =
1.0e-4 of the frame area).  Noise never repeats; stars drift with the
dither and so never hold one coordinate long enough.

## 2. What was built

* `cosmetic.warm_excess_flags(mosaic)` — the per-frame flag = exactly the
  per-frame gate's own repair mask at its absolute floor (one
  implementation, zero drift: it CALLS `cosmetic_correction` at a positive
  `warm_fraction`, where the level is the measured `WARM_MIN_EXCESS_SIGMA`).
* `cosmetic.repeat_site_map(flag_maps, min_fraction=0.75)` — pure repeat
  rule (>= boundary pinned: 3/4 kept, 2/4 dropped).
* `cosmetic.warm_site_map_from_frames(paths, reader, shifts=…)` — session
  entry with the rule's OWN premises enforced BEFORE the pass (S30):
  >= 4 frames (75 % of fewer cannot separate a site from a coin flip) and
  measurable dither when shifts are supplied (a still session would alias
  STARS as warm sites).
* **Application**: `cosmetic_correction(..., site_map=…)` ORs the mapped
  sites into the repair set and fixes them with the SAME same-colour median
  the gate uses.  The site map is INPUT DATA, not a detection rule, so it
  rides the **CPU reference path only** — the four kernel copies of the
  detection rule (numpy / CuPy single / CuPy batch / NVRTC) are untouched
  (doctrine #10: GPU fast paths must not grow new semantics).
* Plumb: `stack_fits(warm_site_map=…)` → both prep paths (mosaic tiles AND
  the `cfa_split` plane path, cropped per source window) → `WARMAP=<sites>`
  header.  `pilot.run` auto-computes the map for dithered CFA sessions
  (>= 4 frames), records it (`RunResult.warm_sites`, audit, summary
  `warm-map=N`) and marks `applied` honestly — the drizzle-v2 route has no
  site-repair input yet (`why_not` recorded, not silently skipped).

## 3. Pins (tests/test_warm_repeat_map.py, 9)

Fixed sites recovered, noise NEVER repeats (8 frames, p=0.02 → 0 sites),
drifting star footprints never alias, the >= boundary exact (3/4 vs 2/4),
a marginal site (~5σ — the card-53 population) escapes the per-frame hot
rule and is repaired ONLY via the map (same-colour median semantics), the
site repair touches exactly its own site, session guards raise loudly.
Full suite **1909 passed / 24 skipped / 0 failed** (one wall-clock perf
flake under peer load).

## 4. Recorded costs and limits

* The map pass is a dedicated SECOND read of every frame (the stacking
  pass needs the complete map first) — Chronos D4: fold the flags into
  AP-21's stream pass when that lands.
* The flags come from the frames as read (pre-calibration): without a
  master dark the thermal sites survive calibration, so the flags match
  what the repair sees; with a future dark the map source should ride the
  calibrated stream (same AP-21 fold-in).
* `warm_fraction` per-frame guessing stays 0 (the plan's measured reason
  is unchanged); the map is the warm source the plan needed.
