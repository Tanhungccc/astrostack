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

## 5. Results of the s4 experiments (2026-11-19, same-session A/Bs)

**Exp 1 — forced band-halving: CLEARED (0 px).**  A proxy combiner
raised a synthetic OOM on each tile's first attempt, driving the REAL
`_OOM_MAX_HALVINGS` path (160-row bands -> 80-row chunks; 23 loud
"retrying with 80-row chunks" prints, ZERO CPU fallbacks).  Chunked vs
unchunked masters: **0 px differ** — the halving is pixel-invariant
(the S27 halo covers chunk windows too).  The tiles are 24 full-width
160-row bands (the first probe attempt used a >=200-row threshold and
never fired — a vacuous 0 px that I caught because no halving print
appeared; the instrumentation must SHOW its trigger).

**Exp 2 — valid-coverage correlation: partial, not the boundary.**
Coverage (per-frame affine in-bounds mask summed over 20 frames):
changed pixels exist at FULL coverage (21871 of 50676 at N_valid=20,
0.3 % of those pixels) and the changed FRACTION rises as coverage drops
(8 % at N_valid=13) — coverage amplifies but does not localize.  The
sharp y=3703 boundary is NOT a coverage boundary (mean N_valid 19.73
on both sides).  New structural fact: 3703 sits inside the LAST band
(rows 3680-3840); the drift occupies only that band's lower 137 rows.

**Item 3 — fallback contract synced (landed).**  `_warp_tile_rgb_keys`'s
loud host fallback now routes through `_cpu_keys_warp_batch` (the exact
`_host_cv2_reference` two-remap chain the parity tests pin): device
~= chain <= 1e-5 by the existing pin, chain == chain bit-exact, and the
fallback inherits the kernel's NaN out-of-bounds semantics (the old
cv2.remap zero-filled).  Pins: `tests/test_per_frame_warp_fallback_contract.py`
(3 tests, CPU-runnable).

**Consequence found while re-greening the suite**: `test_sentinel_repair`
had a quality bar calibrated on the OLD off-contract fallback (0.57
sigma).  Under the canonical warp the sentinel's remnant on the 1-px
trail construction is **+4.54 ADU = 0.81 sigma** — and that is what GPU
machines ALWAYS produced (the chain IS the device kernel's math).  The
sentinel contract holds (repaired by sentinel, offender named, residual
POSITIVE, 99.5 % removed); the bar moved 0.6 -> 0.9 with the measured
row in the docstring.  This is the card-75 finding biting a quality
threshold: the off-contract fallback was feeding different pixels to
quality decisions.

## 6. What remains open for the drift

Batch partitions, workers, registration, band-halving, warp-route mix:
all cleared.  The changed region (last band's lower 137 rows, coverage-
amplified) + smooth 8-14 ADU still lacks a mechanism.  Remaining
suspects: GPU/debayer scheduling in the producer threads under external
load, or a state-dependent path in the last-band tail.  Next: a spaced
reproduction with everything pinned (ASTROSTACK_CUDA_BATCH, --workers,
warp device) and a diff against this card's signatures.

## 7. Signature sharpened (same session, telemetry + pixel forensics)

**Telemetry forensics** (`.astrostack-telemetry.jsonl` — the audit log
worked exactly as designed; it is a DOT-file, easy to miss in listings):
the runs record `dispatch vram_free_mb` (7041 MB here — it varies with
peer GPU load), the cosmetic prep splits 20 frames into VRAM-bounded
sub-chunks (8/8/4), and `gpu_warp_kernel mode=cpu_cv2_fallback
reason=combiner_unsupported` fires exactly for host-only combiners
(winsorized-sigma blocks the semi-fused device warp — a per-run
deterministic decision, not the drift).

**Pixel forensics of the drifted pair** (50676 px, last band's lower
137 rows):

- 83 % of the region's pixels are BIT-identical; 17 % differ.
- Changed pixels are SKY pixels (median 1206 = the sky level; only 16
  of them bright) — so this is NOT an outlier-flip at star cores.
- Signed delta: mean -2.4 ADU, std 9.9, per-row mean -2..-3.8 constant
  across the region, all three channels alike; sharp zero above y=3703.
- Magnitude math: |delta| median 8-14 = a ~2-3 sigma sample entering /
  leaving the sigma-clip window ((2-3 sigma)/(N-1) with N=20) and max
  99.8 = one ~2 kADU sample flipping — i.e. **clip-window flips at
  moderately-outlying samples**, with a slight positive-sample-removed
  bias in one run.

**Sixth suspect cleared**: the cosmetic sortnet twin's VRAM-bounded
sub-chunk split — tested on the REAL GPU: [8] vs [3,3,2] vs [1x8]
partitions give 0 px (the `_cosmetic_class_mads` floors are per-frame,
the card-42 claim holds where it can actually run — its pin skips on a
busy GPU per S23).

**Still open**: WHY the clip windows differ in exactly rows 3703-3839
(= 3840-137; the boundary is sharp and does not match any chunk/tile/
coverage boundary found so far).  The pinned spaced-reproduction (all
variables fixed: ASTROSTACK_CUDA_BATCH, --workers, warp device, fresh
pairs in one session) with a per-pass moment dump at the boundary rows
is the next experiment — it will show whether the pass-1 moments already
differ (sample-level) or only the pass-2 decisions (window-level).

## 8. Reproduction achieved — and the samples are EXONERATED

**Reproduction**: the drift triggers across a load gap (a 12-minute full
suite run between stack runs) with probability ~2/3 in this session:

| pair | route | result |
|---|---|---|
| A vs B | streaming | 24699 px, one band's lower rows (y 2254-2414), median 6.9, max 45 |
| A vs B | buffered | **0 px** |
| E vs F | streaming | **1 035 543 px**, y 2737-2897 (crosses a band boundary), median 3.65, max 102.7 |
| G vs H | streaming | 0 px (trigger is probabilistic) |

**The producer is bit-deterministic**: 1920 tile hashes (24 bands x 20
frames x 4 stream passes — the instrument shows its own trigger) are
IDENTICAL across the drifted E/F pair.  Every warped/prepared tile the
stream ever saw was the same.  So the drift lives in the streaming
sigma-clip ACCUMULATION/DECISION chain — despite add_moment_batch being
partition-invariant on the real GPU (7 partitions tested) and the shim,
and despite batch_size being a constant 8 here (the VRAM formula
saturates at min(8, ...)).

Buffered-route immunity is now triple-confirmed (0 px x3): the card-74
route change protects the product path by construction (one drain, host
gather, sequential fp64), while the streaming path (only reachable above
the 2 GiB budget — 800-frame sessions) still drifts.

## 9. The armed instrument (next drifted pair = answer)

`drift_repro3.py` dumps EVERY `finish_moments` result (full height, 96
calls/run = 24 bands x 4 passes) and all 24 band result arrays per run.
Comparison is stage-by-stage: pass-1 moments differ => the accumulation
sees different samples than the hash probe (torn reads?); moments
identical but band results differ => the final-mean path; band results
identical but masters differ => the memmap write.  Validated on the
non-drifting G/H pair (all stages identical).  The trigger is
probabilistic — keep the probe armed and compare the next pair.

Live suspect ranking for the streaming chain: GPU memory-pool state
(`pool_guard` drains, recycled buffers) interacting with multi-threaded
CuPy use across 31 producer threads; CuPy stream/concurrency effects on
the moment kernels; a torn read of shared state.  None of these survive
the hash evidence for the SAMPLES, so it must be between
`add_moment_batch` input and the written band — a narrower box than it
looks: the moments, the clip mask, or the float32 cast on the way out.

## 10. Two more suspects killed by tooling; a new signature re-opens the box

**compute-sanitizer --tool racecheck** (CUDA 13.4) over the EXACT
production calls in the suspect box (CUDA `create_moment_accumulator` /
`add_moment_batch` / `finish_moments` + `warp_device_batch`, 3 trials x
4 passes x 3 batches): **0 hazards**.  GPU-kernel data races are dead
(the full-pipeline racecheck timed out at 1 h — the micro-target covers
the box in minutes; keep this pattern for future kernel-suspect work).

**Accumulator garbage is dead**: both backends create moment
accumulators with explicit `cp.zeros` / `np.zeros` (checked after the
pool-state suspicion).

**New signature — the drift windows are NOT band-aligned**: A/B drifted
rows 2254-2414 (band boundary 2240/2400, offset +14 at both ends), E/F
2737-2897 (boundary 2720/2880, offset +17 both ends), the original
3703-3839 — each a ~160-row window at a VARIABLE offset.  A differing
BAND result would change exactly one 160-row, boundary-aligned band.
So the band arrays cannot be the source — the divergence must lie in a
row-chunked layer that is not band-aligned: the result_map memmap write,
the final FITS write, or an unmodelled row-block somewhere.

**Write-path verification added** (and passing on 8 clean runs): each
run's master is now compared row-by-row against its own band dumps —
`master[y:y+rows] == moveaxis(band)` exactly.  On the next drifted pair
this check answers write-path-vs-band-results directly, no further
inference needed.

Live suspect ranking after s10: the result_map/memmap-to-FITS write path
under memory pressure; an unmodelled row-block layer; host-side
torn/aliased memmap views.  The instrument (band dumps + per-pass
moments + write-path check) catches all three on the next trigger.

## 11. ROOT CAUSE FOUND AND FIXED — the pinned-staging pool tore async DMAs

**The break-through was topology, not timing**: the pairwise master
matrix showed **13 of 14 runs IDENTICAL across all states, gaps and
routes** — the "cross-state drift" was really **2 corrupted runs out of
22** (B_stream, F_stream), both on the streaming route.  A rare per-run
fault, not a state difference.  And 18/18 runs carrying the combiner
wrapper were clean vs 2/6 without it — a statistically significant
Heisenbug (p~0.04): the wrapper's per-frame hashing changed the
consumer/producer timing and masked the race.

**The race** (`astrostack/gpu/staging.py::staged_upload`): the pool
hands the SAME pinned buffer to the next same-size upload, but
``device.set(staged)`` is an **async DMA** — the next upload overwrites
the buffer while the previous copy is still queued behind other stream
work (the 31-thread producer's warp kernels).  The first upload's device
copy silently receives the second batch's bytes.  Empirical repro on the
real GPU, 5/5 corrupted (0.5-67 M wrong px in upload A; upload B fine).

Why every earlier probe missed it: the producer-side hashes saw CLEAN
tiles (the overwrite happens after production, before the combiner's
consume); the moment kernels were racecheck-clean (the race is host-side
buffer reuse, not a kernel hazard); accumulators were zero-init; batch
partitioning was exact.  The buffered combine path was immune because it
uploads ONCE per band (no second upload to race).

**The fix**: each pool entry carries a last-use CUDA event; a reuse
synchronises on it BEFORE overwriting (`entry.event.synchronize()`),
and `entry.event.record()` follows each `device.set()`.  Verified:
the 5/5 corruption repro is now 5/5 clean; H2D throughput 6.4-6.6 GB/s
(256 MB uploads, near PCIe peak — the 5.8x pinned-staging win is kept).
Pinned by `tests/test_staged_upload_reuse_safety.py` (3 tests): a
CPU-runnable stub that SIMULATES DMA semantics (a copy reads the pinned
buffer at flush time — the corruption reproduces deterministically on
CPU, S23-compliant), a demonstrator that must show the race when no wait
happens, and the flush-then-reuse correctness case.

Full suite **1974 passed / 24 skipped / 0 failed**.

## 12. What the investigation cost and what it bought

The chase (cards 74-75) cleared NINE suspects with hard evidence (batch
partitions, workers, registration, band-halving, warp-route mix, GPU
kernel races via racecheck, accumulator garbage, cosmetic-twin
partitioning, producer samples) and produced four shipped improvements
along the way: the sigma-clip single-drain route (2.2x engine), the
canonical warp fallback (contract parity), batch-partition invariance
pins, and now a real data-corruption fix.  The method that found it:
instrument until the instrument is proven non-vacuous, exonerate by
hash, and let the PAIRWISE MATRIX re-frame the question when the model
stops fitting the evidence.
