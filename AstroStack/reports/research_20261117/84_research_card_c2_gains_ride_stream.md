# Card 84 — C2': the equalize_cfa gains ride the C1b screening read (Chronos Đ4)

Date: 2026-11-19 · Status: **landed** (0 px; wall below the noise floor at
this scale) · Lane: AP-21.

## 1. The fold

`_estimate_frame_cfa_gains` was a SECOND whole-frame read per frame for
the four Bayer-class medians (card 54 R50: whole-frame statistics or the
gains go tile-local and the master gets tile-grid colour steps).  The
C1b screening pass already reads every frame once — the medians now ride
THAT array (`_screen_frames(cfa_patterns=…, cfa_medians_out=…)`) and seed
the per-run gains cache, so no frame is read twice (Chronos law Đ4).

One implementation: the pure `_cfa_class_medians(mosaic, pattern)`
(stride-4 parity sampling, whole-frame by construction) serves BOTH the
fold and the standalone reader — values bit-identical by construction
and pinned.  Coverage: only the one-read mode collects (gate active,
CFA, tiny/rgb excluded); anything it does not cover falls back to the
lazy reader — same values.  Unknown patterns fail LOUDLY in both routes
(same `StackError`, doctrine 5).  Kill switch: `ASTROSTACK_CFA_GAINS_RIDE=0`.

## 2. Measurement (S38 discipline: device stated)

50-frame Helix LP, `device="cuda"`, `equalize_cfa=True`, 2x2 interleaved:

| arm | wall (s) |
|---|---|
| gains ride (fold) | 102.3 / 93.2 |
| old re-read | 89.0 / 93.1 |

**0 px** between every pair (the correctness contract, exact).  Wall:
**indistinguishable within the machine-noise floor** — the same arm
spread 102.3 vs 93.2 s (±10 % peer load).  Why the fold cannot show a
wall win HERE: the 50 frames (1.6 GB) sit in the page cache, so the
removed re-read was ~10 ms/frame, and the medians themselves still run
(they moved into the screening worker pool instead of the producer
path).  The card-54 "+92.5 ms/frame" was the whole gains estimation
(read + medians) — only its read share is removed.

## 3. What the fold is actually worth

- **read-map (Đ4):** with `equalize_cfa` on, the map drops from 4.01 to
  **3.01 frame-equivalents/frame** — equalize no longer adds a full
  frame read, on ANY session size;
- **large sessions (50-800 frames):** the bytes do NOT fit the page
  cache there (the same class where card 82's raw reader matters) — the
  removed re-read becomes real disk I/O per frame;
- the per-frame medians leave the producer's serial path (they run in
  the screening pool across frames).

Rule inherited (card 55 §3 / S33): at page-cache scale, reads are cheap —
**a removed read is worth read-map cleanliness and large-session I/O,
not 20-frame wall.** Do not quote a wall win for this card.
