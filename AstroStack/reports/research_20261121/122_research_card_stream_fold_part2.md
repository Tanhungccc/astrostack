# Card 122 — the AP-21 stream fold, part 2: the engine builds the warm map (parity 0.000000)

Date: 2026-11-22 · Status: **landed (the fold complete)** · Lane: the
warm-site map 7.4 s (the user's priority-1 directive).

## 1. What landed

The warm-site map is now built INSIDE the engine from the flags that
ride the screening read (card 121 part 1): `stack_fits` collects the
per-frame flags in the same parallel pass, drops the rejected frames'
flags with the frames, and calls `repeat_site_map` (pure) before the
tile routes receive the map for repair.  The pilot's block is now ONLY
the caller's explicit override: the SECOND FULL READ OF EVERY FRAME IS
GONE (the D4 fold the code's own comment named), along with the flag
pass's class-MAD recomputation.  Kill switch ASTROSTACK_WARM_MAP_FOLD=0
restores the legacy route.

The skip-rule the directive asked for already existed in the right
form: an empty map keeps warm_site_map None so the cosmetic fast paths
stay alive (card 105b) — the engine's build honours it.

## 2. The parity gate (the user's requirement), measured

Fold route vs legacy route on the real 20-frame session — max|delta| =
**0.000000 ADU**, NaN pattern identical.  The warm-pixel coordinate list
is bit-identical: the flags are the same `cosmetic_correction` mask
(mask_only, shared class-MADs) and `repeat_site_map` is pure.

## 3. Wall (stamped, not quoted)

127 s (fold) vs 38.4 s (legacy) with the machine loaded during the
first — inside the noise class (S38).  The structural saving is
per-component and that is where it is claimed: the second read (~0.7 s)
and the class-MAD recomputation (~3.4 s of the map's 7.4 s) are gone by
construction.

## 4. Tests

29 passed / 1 skipped (the pilot + warm-map suites); the full suite
2061 passed / 0 failed / 1 xfailed.

## 5. Queue

services khác 6.4 s (the memo / guided / BE review) · the engine reads
27 % (cache-conditional) · the export context gap.
