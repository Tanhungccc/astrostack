# Star-recovery temporal gates (satellite/cosmic phantom fix)

Date: 2026-11-05 · runtime: `py -3.13` · scope: `src/astrostack/star_recovery.py`,
`cli.py`, `tests/test_star_recovery.py`.

## Problem

v15 (150-frame NGC 7293) contained 60k-ADU phantom recoveries from the
"satellite trail" (163 pixels >20k near col 11; max ADU 63181).  The WIP
commit 089fbf7 added aggregate object priors (z ≥ 6, compactness ≥ 0.55,
elongation ≥ 0.4) to reject it — but those gates did not help (v17 still
had 65 phantom pixels) and they REGRESSED star placement (top-50 coverage vs
Siril: 50/50 → 14/50).

## Root causes (measured)

1. **The "trail" is a compact knot, not a streak.**  In the raw frames the
   object is a round 3–4 px blob (65535 ADU) drifting slowly; it appears in
   bursts (frames 71–75 and 112–116).  Shape priors cannot reject it — it
   is round in every frame.
2. **Strict aggregate priors reject real stars.**  Staged runs on the same
   v14 master (top-50 vs Siril): PSF-only 46/50 · gates 14/50 · soft gates
   (z4 / compact0.40 / elong0.30) 22/50, with the same phantom suppression.
3. **The temporal signature separates them.**  Suppressed stars survive the
   Seestar AI denoiser in ~13% of frames at RANDOM positions (detections
   spread across the sequence); the satellite lights a cell in tight
   consecutive runs.

## Fix (validated config)

`recover_suppressed_stars` now defaults to:

- soft aggregate priors: **z ≥ 4, compactness ≥ 0.40, elongation ≥ 0.30**
- cross-frame consistency: candidate must pass per-frame evidence in
  **≥ 2 frames**
- temporal gates: verifying frames must span ≥ 5% of the stack **and**
  have a **median gap ≥ 2** (consecutive clusters are rejected)
- bounded frame batching (chunk = 2×workers) to avoid the unbounded
  pool.map prefetch spike seen on 825 full-res frames

Staged measurements (same v14 master, 150 frames, zero-offset vs Siril):

| config | top50 | hot col11 | weak trail | max_lum | n_stars |
|---|---:|---:|---:|---:|---:|
| v15 (pre-gates) | 50/50 | 28 | 84 | 59875 | 5867 |
| v17 (gates) | 27/50 | 21 | 80 | 59875 | 4248 |
| v18b (gates+consistency) | 25/50 | 21 | 80 | 59875 | 3569 |
| A PSF-only + temporal | 38/50 | 9 | 44 | 40678 | 2266 |
| B strict gates + temporal | 14/50 | 9 | 44 | 40678 | 1694 |
| E soft gates + temporal (final) | 22/50 | 9 | 44 | 40678 | 2242 |

The temporal gates remove the 60k-knot phantom in every config (max_lum
63181 → 40678; the 40k peak is a legit bright star).  v19 = v14 + config E
(rendered `FINAL_v19.png`); full 825 = `ngc7293_v20_825.fits` (STARNSRC
5104, STARNCON 5176, rendered `FINAL_v20_825.png`).

## Remaining known gap

Star-position precision vs Siril remains ~4–5.5% (recall ~6%) at the best
translation: the bright end is correctly placed (top-50 ≈ 22–38/50 at zero
offset), but our master carries thousands of faint blobs that do not match
Siril star positions.  This is the fragment-swarm/incompleteness problem
documented in `XCHECK_STARS.md`; it does not block the eyeball gate.

## Reproduce

```
XCHECK_OURS=ngc7293_v19.fits py -3.13 -I scripts/star_xcheck.py
py -3.13 -I reports/acceptance_825/run_gate_ab.py   # staged A/B/C/E
PYTHONPATH=src py -3.13 -m astrostack.cli stack <825 frames> \
    reports/acceptance_825/ngc7293_v20_825.fits --device cuda \
    --tile-mb 256 --workers 31 --overwrite --register-grbg \
    --cfa-pattern GRBG --registration-model translation \
    --normalize addscale --combine mean --star-recovery
```
