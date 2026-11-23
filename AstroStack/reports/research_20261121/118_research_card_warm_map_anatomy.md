# Card 118 — the warm-site map's anatomy: mask_only landed, the cost mapped

Date: 2026-11-22 · Status: **landed (a small honest win + the anatomy
that re-prices the queue)** · Lane: the warm-site map (~8 s, card 117's
top item).

## 1. What landed

`cosmetic_correction(..., mask_only=True)` — the AP-24 flag pass
(`warm_excess_flags`) never needs the CORRECTED image, only the mask.
The device path was downloading the 33 MB repaired frame for nothing; it
now downloads the 8 MB mask only, and the host path skips the repair
copy.  The masks are bit-identical to the full path's (pinned).

## 2. What the anatomy says (and a measurement lesson)

The first py-spy read said `asnumpy` was 52 % of the frame's wall — that
was the COLD run's transfers and compiles mixed into the sample.  The
warm measurement is the honest one:

| stage | wall |
|---|---|
| `_class_mads_from` | 167 ms host / 623 ms device (cold; the compile) |
| the same-colour neighbourhood median | ~150 ms |
| the thresholds + the mask | ~20 ms |
| **per frame, warm** | **~333 ms** (339 before mask_only) |

So the warm-site map's 7.4 s (from 8.72 s) is 20 frames x ~330 ms of
STATISTICS — the same class as the engine's card-104/105 work: the
class MADs and the neighbourhood medians.  The lever is the same shape
(the medians' device/GIL question, cards 105/118), not a structural one.

The `use_gpu=True` route measures the same as the host at this size —
the device path's win needs bigger arrays or a batch, exactly like the
quality scorer (card 116).

## 3. The queue, re-priced honestly

- the warm-site map ~7.4 s — its cost is per-frame statistics (the
  class MADs + the neighbourhood median); the same work the engine's
  class-MADs lane (card 105) already put on the device for the tiled
  route — the flag pass could share that path when AP-21's stream pass
  lands (the code's own note);
- **the "0 sites found" waste is real but the fix is a skip-rule, and a
  skip-rule needs the anatomy first** (done) — named;
- then: the read-back 2.1 s · the engine reads 27 % · the other
  services 6.4 s · the export context gap.

Full suite 2061 passed / 0 failed / 1 xfailed.
