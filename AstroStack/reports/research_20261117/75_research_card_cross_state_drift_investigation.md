# Card 75 — the cross-state drift: investigation log + two cleared suspects,
# one narrowed signature, one new parity finding

Date: 2026-11-19 · Status: **investigation in progress, mechanism open** ·
Follows card 74 s4 (the drift: 50676 px of 24.9 M, max 99.76 ADU, runs
hours apart identical-NaN).

## 1. Cleared suspects (each an on-demand A/B, same machine state)

| suspect | experiment | result |
|---|---|---|
| VRAM-dependent batch partitioning (the `recommended_batch_size` docstring's own warning) | `ASTROSTACK_CUDA_BATCH=1` vs `=8` | **0 px** — cleared |
| load-dependent worker count | `--workers 1` vs `--workers 12` | **0 px** — cleared |
| registration differences | header diff of the two drifted masters | identical (REGMETH/REGMODEL + all HISTORY except the elapsed-time stamp) — cleared |

Why the batch warning is a red herring for THIS drift: the accumulators
sum fp32 samples in **float64**, and a fp64 sum of ~1e3-magnitude fp32
values is exact for any grouping (totals « 2^53), so partitioning cannot
move these moments at all.  The property is now PINNED anyway by
`tests/test_batch_partition_invariance.py` (4 tests: frame/moment batch
partition invariance, clip-window invariance, batch-API == per-frame-API)
— CPU-runnable via a numpy shim (S23: device-twin contracts need
CPU-runnable pins).

## 2. The drift signature, narrowed

Changed pixels are confined to **y in [3703, 3839]** — the bottom 137
rows of the 3840-row master (x spans full width), 17 % of that region —
with a SMOOTH amplitude (median 8.0 ADU, p90 14.2, max 99.8).  Not
clip-flip spikes (those are bimodal at outlier/(N-1)); this looks like
resampling/coverage-edge behaviour at the frame border.

## 3. NEW finding — the tiled per-frame warp fallback is outside the pinned contract

The warp parity gate (`tests/test_fused_warp_parity.py`) pins device vs
the canonical two-remap CPU reference at **rel <= 1e-5** with bit-identical
NaN/out-of-bounds maps.  But `_warp_tile_rgb_keys`'s LOUD host fallback
is a THIRD implementation — a plain `cv2.remap(INTER_CUBIC)` with
host-built maps — and it is NOT pixel-parity with the device route:
measured (same state) **24.9 M px differ, median 1.9 ADU (rel ~5e-4),
max 1259.9 ADU at star cores**.  So the loud fallback is loud (doctrine 5
satisfied) but swaps the pixels up to 1.3 kADU where it fires; the fused
route's fallback stays within 1e-5 because it uses the canonical chain.
Consequence to record: route fallbacks are not pixel-identical by
contract — only the fused fallback is within the pin.  (This is NOT the
drift mechanism: the drift is bottom-rows-only, the route gap is
everywhere — two different signatures.)

## 4. Open — next experiments

1. Force the OOM band-halving path (`_OOM_MAX_HALVINGS`) under memory
   pressure and compare chunked vs unchunked bands — the halving changes
   band chunk geometry at run level (the S27 tripwire pins tile size, not
   necessarily the retry chunks).
2. Spaced repetitions (30+ min apart) with batch/workers/warp-device all
   PINNED — if the drift survives full pinning, the remaining suspects
   are GPU-kernel/BLAS scheduling inside the warp or debayer.
3. Per-row changed-pixel counts + correlation with the per-frame `valid`
   coverage at the bottom edge (does the drift hug the coverage boundary?).

The measurement-integrity rule (same-state A/B or both-fresh) is already
in AGENTS; this card is the evidence behind it.
