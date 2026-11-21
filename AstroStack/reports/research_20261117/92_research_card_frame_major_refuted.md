# Card 92 — frame-major-at-full-output REFUTED; the tile size is a flat knob (64-512)

Date: 2026-11-19 · Status: **measurement-only** (no code changed — the
previous suite green (2020) stands) · Lane: AP-21.

## 1. The hypothesis and its refutation

The tile stream (14.4 s of the instrumented engine) suggested the
frame-major restructure: one tile = the whole output, so the producer
runs per-FRAME (20 whole sequential reads + 20 prep/warp dispatches)
instead of per-TILE (480 window reads + 24 dispatches).  The buffered
mirror and the VRAM batch machinery already support it — and the S27
pins guarantee tile-size pixel-invariance, so it is a pure perf knob.

**Measured (20 Helix LP frames, device="cuda", sigma-clip):**

| tile_mb | wall |
|---|---|
| 2048 (one tile = frame-major) | 27.1 / 22.4 s |
| 64 (the default) | 9.1 / 8.6 s |

One big tile is **2-3x SLOWER**.  Mechanism: the multi-pass sigma-clip
mirror re-reads its cube per iteration — a 2 GB full-output cube x 4
passes = ~8 GB of RAM traffic, while a 64 MB tile's cube streams through
cache.  Frame-major at the FULL-OUTPUT level trades dispatch overhead
for memory bandwidth and loses badly.  (Same family as card 55's C1
revert: fewer bytes is not cheaper work.)

## 2. The tile-size sweep (the C4 knob, measured)

| tile_mb | wall |
|---|---|
| 16 | 12.3 s |
| 32 | 9.4 s |
| 64 | 8.6 s |
| 128 | 8.3 / 8.7 s |
| 256 | **5.7 / 9.0 s** (same config — machine noise ±30 %) |
| 512 | 7.9 s |
| 2048 | 22-27 s |

**64-512 are flat within the noise band**; the extremes (16 MB: dispatch
churn; 2048 MB: memory traffic) are clearly worse.  The default stays
`tile_mb=64` — there is no measured basis to change it (the doctrine's
bar for a default change).  C4 lives: `max |Δ| = 0` held at EVERY
config in the sweep (the S27 pins + cards 88/89's fixes), so tile size
is exactly the RAM knob the doctrine asked for.

## 3. Consequences for the queue

- the frame-major architecture survives only in the narrower "read+prep
  ONCE per frame, warp per tile" form — whose wins are syscall-count
  level (the read map already tiles each frame exactly once, 1.01
  eq/frame).  Deprioritized behind the named queue.
- the engine's core is now ~8-9 s for 20 frames (the A/B scope); the
  product engine phase (23.4 s) carries gate/normalize/stats work and a
  ~5 s setup block that is still unattributed — the next probe target.

## 4. Queue

product setup block (~5 s, unattributed) · `read_tile` · NLM twin ·
micro items · services (local_bayes ~8 s of the finish chain).
