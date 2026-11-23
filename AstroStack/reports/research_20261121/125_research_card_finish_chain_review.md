# Card 125 — the Guided/BE/memo review: the redundancy is ~0.1-0.2 s, not worth a memo

Date: 2026-11-22 · Status: **reviewed and closed (priced below the
noise floor)** · Lane: the queue's "guided/BE/per-run memo review".

## 1. What the review measured (the real master)

The same-state statistics the finish chain computes more than once:

| statistic | wall | how often |
|---|---|---|
| `luma(work_hwc)` — the guided block's `_lum`, `guided_finish_pass`'s internal `L`, and the solve's `lum` | **34 ms each** | 3x on the same state |
| `build_protect_mask` (the recurrence map) | 620 ms | 1x (needs the luma) |
| `guided_finish_pass` (its own luma + the wavelet d1 stats) | 954 ms | 1x |

**The total redundant statistics ≈ 0.1-0.2 s** — below the machine's
noise floor (±10-30 % on this box).  The card-98 memo already covers
the one place where the same state was measured twice at real cost (the
local_bayes preconditions vs `measure_noise_ratio`, ~0.12 s and the
run's structural win); extending the memo to the guided/BE chain would
cost the plumbing for less than a blink.

## 2. The verdict (the card-99/117 pattern)

**Reviewed, priced, closed.**  The guided's 954 ms and the protect's
620 ms are the ALGORITHMS (the à-trous wavelet + the recurrence map —
pinned math, cards 67/96-era), not repeated statistics.  The BE and
neutralize stage their own states (each transforms the image), so
their statistics are not redundant by construction — the memo's
one-state-one-measurement rule has nothing to fold there.

## 3. The queue's honest state

With this closed, the Chronos queue's remaining items are:
- the engine reads 27 % (the narrow frame-major — cache-conditional,
  card 99's priced ceiling 1.47 s warm);
- the export context gap (card 103: 3.98 s in-product vs 1.5 s
  isolated — the memory/thread context, still unexplained);
- the deblend's windowed-exp (LOCKED: the user's decision, keep the
  full-plane definition).

The startup window (the analysis ~2.7 s, the quality gate ~2.6 s, the
read-back 62 ms after card 120) and the finish chain (~8.3 s after
cards 95-102/120-122) are where they were; the product wall stands at
the ~53-55 s class.
