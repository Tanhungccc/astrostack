# Card 119 — device paths are context-dependent: measured neutral, reverted

Date: 2026-11-22 · Status: **measured and reverted (the doctrine's
benchmark gate)** · Lane: the warm-site map's per-frame statistics.

## 1. The attempt

Card 118's anatomy said the warm-site map's cost is per-frame
statistics (the class MADs 167 ms + the same-colour median ~150 ms of
~333 ms).  The natural move: wire card 105's device class-MAD path into
`cosmetic_correction`'s host branch (bit-identical medians, the 105b
lock for the concurrent callers).

## 2. Measured: NEUTRAL

| arm | warm-site map, 20 frames |
|---|---|
| device class-MADs | 7.68 s |
| **host class-MADs** | **7.41 s** |

Inside noise — the device path is not a win here (the masks stay
bit-identical, so it is not wrong; it is useless).  Reverted.

## 3. The lesson this adds to cards 105 and 116

A device path's win has TWO preconditions, and this session has now
measured both failing at least once:

- **size** (card 116): at 1200-px frames the ~50 kernel launches of
  per-call overhead eat the compute gain — the quality scorer's host
  path won 394 ms vs 680 ms;
- **concurrency** (this card): card 105's class-MAD win was the GIL
  RELEASE under the engine's parallel screening (many workers
  contending).  A sequential per-frame loop has no contention to
  release, and the 33 MB upload eats the kernel gain.

The rule to carry: a device twin is not "faster" — it is faster *for a
given size and a given concurrency*, and both must be stamped on the
measurement.  (Cards 105/116/119 now all stamp them.)

## 4. The warm-site map's honest state

~7.4 s of per-frame statistics on 20 frames; the remaining levers are
structural, not local: the AP-21 stream-pass fold the code itself names
(the flags ride the engine's read), or a skip-rule for the
"0 sites found" case (the anatomy is now complete enough to design
one).  Queue: the read-back 2.1 s · the engine reads 27 % · the other
services 6.4 s · the export context gap.

Full suite 2061 passed / 0 failed / 1 xfailed.
