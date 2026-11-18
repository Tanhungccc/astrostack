# Card 74 — Chng 2, increment 4: the sigma-clip single-drain route (D4, 2.2x engine)

Date: 2026-11-19 · Status: **landed** (bit-exact, measured) · Lane: AP-21.

## 1. Root cause: the default combiner drained the stream per pass

Phase probe (wall timers, no profiler distortion): a 20-frame sigma-clip
run spends its engine wall in the tile producer — `prepare_aligned_tile`
**1564 s cumulative over a 124 s wall** (threaded), **1920 calls = 4 per
tile**.  The cause is the streaming `TileStacker`: sigma-clip iterates
`sigma_iterations + 1` passes and **drains the whole per-tile stream per
pass** (the code comment says so), so every frame tile is read + debayered
+ warped FOUR times.  (cProfile of the same run is inflated and its
numpy/astropy rows mis-attribute through shared code objects — twice I
had to re-attribute by call tree; the wall-timer probe is the truth.)

## 2. The fix: `_SigmaClipAutoRouteCombiner` (card 74)

One drain when the tile cube fits `SIGMA_CLIP_BUFFER_MAX_BYTES` (2 GiB —
PROVISIONAL, sourced to the measured product class: 20 frames x 24-tile
grid = 0.38 GB per tile, 5x headroom), the historical streaming path
above it (the 800-frame sessions it was built for), and the chosen route
is telemetry-stamped (S31: decided != silent).  The buffered mirror
(`_SigmaClipRejectionTileCombiner`) was already the exact arithmetic
mirror of the streaming moments — its claim is now PINNED by
`tests/test_sigma_clip_route.py` (4 tests): bit-exact vs streaming at 4
parameter combos, ONE drain when buffered, FOUR drains when streaming
above the gate, and both routes equal elementwise.

## 3. Measurements

- Engine wall (20-frame Helix LP slice, `--combine sigma-clip --tile-mb 64`):
  **124.3 s -> 57.7 s (2.2x)**; `prepare_aligned_tile` calls 1920 -> 480
  (exactly 4x), warp calls 28.0 s -> 10.4 s cum.
- End-to-end pixel gate: old code vs new code **in the same machine
  state = 0 px (max |delta| = 0)**.

## 4. NEW FINDING — the engine is deterministic back-to-back but NOT
across machine states (S-candidate, pre-existing)

Two runs minutes apart: **0 px differ**.  Runs separated by hours (peer
GPU load in between): **50676 px of 24.9 M differ (0.2 %), max 99.76 ADU,
identical NaN pattern**.  Reproduced with the OLD code (git-stash
experiment: old-code rerun vs the old-code cProfile reference = the same
50676 px) — so the drift is pre-existing and lives outside the combiner.

Suspects to investigate (own card): `CudaBackend.recommended_batch_size`
/ OOM-retry band halvings under varying free VRAM; `optimal_threads()`
load-dependent worker counts; any batched reduction whose grouping
changes float summation order.  Until explained, **every A/B over a long
gap must pin both sides inside one machine state** (or re-run both sides
fresh) — the S33 interleaving rule at run scale.  This also explains any
stale golden that "moved" without a code change.
