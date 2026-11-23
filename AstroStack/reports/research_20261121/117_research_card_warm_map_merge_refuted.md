# Card 117 — the warm-map loop-merge: REFUTED (0.25 s ceiling), and what the measurement exposed

Date: 2026-11-22 · Status: **refuted-and-deprioritized (the card-99
pattern), with a bigger finding flagged** · Lane: the Chronos queue's
warm-map Đ4 fold.

## 1. The merge's true ceiling: 0.25 s

The proposed fold (one read per frame serving both the quality gate and
the AP-24 warm-site map) was priced exactly, on the real 20-frame
session:

| what runs now | wall |
|---|---|
| the gate's scoring (10 unsampled frames: the reads + the scorer) | 4.17 s |
| the warm-site map (its own 20 reads + the site accumulation) | **8.72 s** |
| **the overlap the merge would remove (kept ∩ unsampled re-reads)** | **0.25 s** |

The gate reads the frames the analysis did not score; the warm map runs
AFTER the gate's drop decision on the kept frames.  The overlap of the
two read sets is 10 frames × ~25 ms — a quarter of a second.  The merge
also needs a semantic restructure (the warm map must cover the KEPT
frames, the drop decision needs all scores first).  **Not worth it** —
the same verdict class as card 99 (priced, moved down) and card 107
(measure the access class first).  The code's own comment already names
the real fold target: AP-21's stream pass, when that lands.

## 2. What the measurement exposed: the warm-site map itself

8.72 s for 20 frames (the reads account for ~0.7 s — the site
accumulation is the rest), and this session found **0 repeat sites**:
the work was paid for an empty result.  That is a bigger number than
any remaining item on the queue except the engine's read share — and
it sits in the startup window, before the engine.

Two leads, named for the next card:
- the accumulation's algorithm (the per-frame site detection) is the
  cost — its own anatomy deserves the card-104 treatment;
- the premise check (a session whose map comes back EMPTY) could be
  made cheap and early — but the honest path is to measure the
  accumulation first, not to guess a skip.

Note the spread: an earlier phase timeline read this block at ~1.9 s;
this measurement says 8.72 s on the same data.  Both numbers are
stamped with their context (the machine-state class of card 55 §1 /
S38) and the anatomy card must re-measure before acting.

## 3. Queue, re-priced

- **the warm-site map's accumulation (~8 s, the startup window)** ← the
  new top item;
- the read-back 2.1 s · the engine reads 27 % (cache-conditional) · the
  other services 6.4 s · the export context gap;
- the warm-map loop-merge: refuted (0.25 s).
