# Card 126 — the export "context gap" was machine noise (refuted, closed)

Date: 2026-11-22 · Status: **refuted and closed** · Lane: the queue's
last unexplained number (card 103: 3.98 s in-product vs 1.5 s isolated).

## 1. The hypotheses, tested

| hypothesis | measurement | verdict |
|---|---|---|
| the memory context (the f64 stretch's 600 MB alloc under pressure) | after 12 x 400 MB alloc+free: **1.55 s**; with 270 MB held: **1.52 s** | **refuted** |
| the thread context (the engine's worker threads) | the engine's pools are closed before the finish chain runs | not applicable |
| the machine state of the card-103 run | `save_jpg_preview` measured INSIDE a real `run_auto_finish`: **1.57 s** | **the answer** |

The export is 1.5-1.6 s wherever it runs.  The card-103 figure (3.98 s)
was a single measurement on a loaded machine — the S38 class again, and
this time the "unexplained gap" it created was pure noise.

## 2. The lesson, third time in this lane

Cards 103/117/126 all say the same: a single wall measurement on this
box can be off by 2x under peer load.  The queue's numbers carry their
measurement count and machine state from here on (the stamp rule), and
an "unexplained gap" is a hypothesis to TEST (done here: both memory
forms, the thread form, and the in-chain re-measurement), not a mystery
to keep.

## 3. The queue's honest close

With this refuted, every Chronos queue item is either landed, priced,
or locked:

- landed: cards 95-102 (the finish chain), 105-116 (the quality
  parity), 118-124 (the warm map / the deblend), 120 (the read-back),
  121-122 (the stream fold);
- priced and closed: 99 (the narrow frame-major, 1.47 s warm ceiling),
  117 (the warm-map merge), 119 (the device-context rule), 123 (the
  services gates), 125 (the finish-chain memo review), **126 (this)**;
- locked by the user: the deblend windowed-exp, and Design B of the
  refine parity (cards 113-116).

The product wall stands at the ~53-55 s class (the last full run:
54.5-55.7 s before cards 101-122; the startup and finish-chain cuts
since are per-component measured).  The remaining structural lever is
the engine's read share (27 % of thread time, cache-conditional) —
AP-21's stream-pass territory, the lane's own endgame.
