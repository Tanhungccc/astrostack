# Card 121 — the AP-24 flags ride the screening read (the D4 fold, part 1)

Date: 2026-11-22 · Status: **landed (part 1 of the stream fold)** ·
Lane: the warm-site map 7.4 s (the user's priority-1 directive).

## 1. What landed

The warm-site FLAG pass now rides the engine's screening read — one
frame is measured once (Chronos D4 at the image level):

- `warm_excess_flags(mosaic, *, sigma, class_mads=None)` accepts the
  caller's class-MAD floors — the screening already computes them
  (cards 89/105) on the same read, so the flag pass shares them instead
  of recomputing (the 167 ms/frame of card 118's anatomy);
- `_screen_frames(..., warm_flags_out=...)` collects the per-frame
  flags during the screening's read (the `cosmetic_mads_out` pattern),
  in the same parallel pass.

## 2. What remains (part 2, named)

The map CONSTRUCTION (`repeat_site_map`) and its consumption — the
engine must build the site map from the collected flags and hand it to
the tile repair (the `warm_site_map` route parameter), so the pilot's
second full read of every frame disappears; the pilot's current block
becomes the override/fallback.  The order is forced by the algorithm:
the map must exist before the tiles repair, and the screening precedes
the tiles — so the engine is its only possible home.

The parity requirement stands (the user's): the warm-pixel coordinate
list must be bit-identical — the flags are the same
`cosmetic_correction` mask (mask_only, the same class-MAD values
shared), and `repeat_site_map` is pure, so the construction site cannot
change the values.

## 3. Measured context (unchanged this card)

The warm-site map's cost is ~7.4 s of per-frame statistics (card 118);
this fold removes the second READ (~0.7 s) and the class-MAD
recomputation (~3.4 s of the 7.4) from the flag pass when part 2 lands —
the remaining ~3 s is the same-colour neighbourhood median (the
thresholds' other input).

Full suite 2061 passed / 0 failed / 1 xfailed.
