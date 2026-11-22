# Card 104 — engine anatomy: the compile is refuted, the statistics and the reads are real

Date: 2026-11-22 · Status: **measurement-only (+ one context correction
to card 99)** · Lane: AP-21.

## 1. Suspect #1 (the NVRTC compile) is REFUTED

`get_warp_module(cp)` measures **0.14 s** in a fresh process
(`_compile_ms = 132.9`) — the module's on-disk compile cache (card 39
§5.2) works exactly as designed.  The imports are cheap too (numpy
0.17 s, cupy 0.53 s).  The engine's cold-vs-warm gap is NOT a per-process
setup cost in the compile sense.

## 2. What the cold engine's thread-time is actually spent on

py-spy (raw, 200/s) over a cold product engine run — 86.8 thread-seconds
(S39: thread-time, not wall):

| leaf | share |
|---|---|
| `read_tile` (fits_io window reads) | **26.9 % + 1.9 %** |
| **`_class_mads_from` (cosmetic.py 483/502/507)** | **25.2 %** |
| `partition` (numpy medians — inside the MADs + the stats) | 18.2 % |
| `_frame_rejection_reason` | 3.1 % |
| scipy fft (phase correlation) | 2.0 % |

So **over half the engine's thread-time is the per-frame statistics**
(class-MAD floors + the medians behind them) and the window reads.

## 3. The cold-vs-warm delta: the page cache, and a context correction

Same process, the same 20 frames: cold 10.99 s vs warm 5.65 s in the
interleaved design — the delta lives in `_read_image` (2.09 s cold ->
0.00 s warm) plus ~3.4 s of one-time engine setup.  An earlier take
measured 21.16 -> 7.20 s (a 14 s delta) on a colder machine state —
the spread is the card-55 §1 / S38 class: **the engine's wall depends on
the OS page-cache state**, and every wall figure in this ledger must
carry it.

**Context correction to card 99.**  Its "1.47 s ceiling" for the narrow
frame-major was measured on files read many times (warm cache).  On a
cold cache the read phase costs far more (the same 520 windows against
disk vs against RAM), so the restructure's ceiling is NOT 1.47 s for a
product's typical first run — card 99's DEPRIORITIZATION stands only
for the warm-cache class and is hereby marked cache-conditional.  A
clean cold-cache A/B is confounded on this machine (the file-copy trick
warms the cache through the OS write-back path — measured, the
"preload" arm came out SLOWER), so the price is bounded by the profile
share (27 % of thread-time) until a flush-capable environment exists.

## 4. The named targets (in order)

1. **the class-MAD statistics (25 % of thread-time)** — cards 89/90 cut
   one instance; the per-frame 4-class medians + MADs (8 partitions per
   frame) remain the single biggest statistic in the engine.  Any
   change must keep the exact medians (they gate cosmetic repair =
   production pixels);
2. **the window reads (27 %)** — the narrow frame-major, now
   re-priced as cache-conditional (card 99 + this card);
3. the one-time engine setup (~3.4 s cold: lazy imports, CUDA context,
   kernel builds) — partially card 85's territory.
