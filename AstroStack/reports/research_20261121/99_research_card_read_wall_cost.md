# Card 99 — read-call wall cost: 1.47 s — the narrow frame-major priced and deprioritized

Date: 2026-11-21 · Status: **measurement-only; the queue item priced and
moved down** · Lane: AP-21 (Chronos).

## 1. The measurement (wall, not thread-time)

Card 94 priced the 520 window reads at 27.97 **thread**-seconds — S39's
lesson says that is not wall, and the engine-loop restructure it
motivated (the narrow frame-major) sits behind the S27 pins: the riskiest
change in the repo for an unknown gain.  Measured the gain FIRST, at
wall level, with the extreme of the form: arm A runs the engine on the
real 20-frame session normally, arm B serves every
``fits_stack._read_tile`` from a preloaded full-mosaic dict (one read per
frame — what the narrow form converges to).  Interleaved x3, device=cpu,
tile_mb=64, translation model:

| arm | run 0 | run 1 | run 2 | median |
|---|---|---|---|---|
| normal | 44.20 | 38.55 | 39.08 | **39.08 s** |
| preload | 37.81 | 37.27 | 37.61 | **37.61 s** |

**Delta = 1.47 s wall** — the ceiling of the whole restructure (a real
narrow form with band-group windows would capture less).

## 2. Where the delta applies

The probe ran the **tiled CPU** route.  The product's default is the
fused GPU route, whose batch path already reads **per band** (each
frame's band window once — the narrow shape by construction).  So the
1.47 s lives on the CPU/tiled route only — the fallback path and the
CPU-first doctrine's home, not the product wall.

## 3. Decision

**Deprioritized.**  A per-tile engine-loop restructure behind the S27
pins (max|Δ| = 0 invariance, the C1b goldens, the warp contracts) is not
worth <= 1.5 s on the non-product route.  An LRU of full mosaics does
NOT capture it either — the loop scans frames cyclically per tile, so
any cache smaller than the frame set thrashes at 0 % hit rate; the fix
is the restructure or nothing.  Recorded here so the item carries its
price instead of a thread-time ghost.

Queue after this: guided 1.3 s · BE 1.1 s · NLM twin (only without the
local_bayes stamp) · micro · the statistics memo's next consumers
(card 98 §3).
