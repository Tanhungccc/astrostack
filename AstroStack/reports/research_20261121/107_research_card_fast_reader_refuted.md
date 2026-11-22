# Card 107 — REFUTED: the fast reader is slower for FULL-frame reads

Date: 2026-11-22 · Status: **refuted and reverted (measurement-only
aftermath of card 106's named queue)** · Lane: AP-21.

## 1. The attempt

Card 106 named two read-fold targets: the quality gate's remaining
reads and the AP-24 warm-site map (which re-reads EVERY frame through
`fits.getdata(memmap=False)`).  The natural move was the card-82 fast
raw reader (`fits_io` window reads: raw seek+read+convert, GIL-free).
A `fits_io.read_full()` helper was added and wired into both call sites.

## 2. The measurement says no

10 real frames, values bit-identical in both paths:

| path | wall (10 frames) |
|---|---|
| `fits.getdata(memmap=False)` | **0.37 s** |
| `read_full` (the card-82 fast path) | **0.74 s** |

The fast reader is **2x SLOWER for whole-frame reads** — the opposite
of its window-read result.  Reverted entirely (call sites + helper);
the tests are back to the card-106 state, 34 green.

## 3. Why the two access classes differ

Card 82's win was measured on WINDOW reads: raw seek+read of the exact
bytes needed, skipping astropy's section machinery.  A FULL-frame read
has nothing to skip: astropy's `getdata(memmap=False)` is already one
sequential load, and the fast path still pays the metadata parse plus
its own conversion/alloc path — more work for the same bytes.

The rule this adds to card 55 §3's ("fewer bytes read is not cheaper
reading"): **the fast reader's advantage is window-shaped; for whole
frames the plain read wins.**  Any future read-fold must measure the
access class first.

## 4. What survives

Card 106's quality-gate reuse (5.29 -> 2.59 s) stands.  The warm-map's
re-read of every frame remains the Đ4 fold candidate — but the fold is
a LOOP MERGE (one read per frame feeding both consumers), not a reader
swap; that is the named follow-up, and it must be measured against this
card's refuted baseline.
