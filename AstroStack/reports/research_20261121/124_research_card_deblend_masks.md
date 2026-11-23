# Card 124 — the deblend's masks: the grid rebuilt per source (2x, bit-exact)

Date: 2026-11-22 · Status: **landed** · Lane: the deblend 24 s (the
biggest single service, card 123).

## 1. The anatomy (the real master, the stage split)

| deblend stage | wall |
|---|---|
| `watershed_deblend` (the gaussian(1) + peak_local_max + label + watershed) | 5.85 s (39 875 segments!) |
| `partial_attribution_masks` (20 sources) | **12.89 s** |

Inside the masks: `np.mgrid[:h, :w]` was rebuilt **per source** (a 133 MB
allocation each) and the per-source exponentials cover the full
8.3 Mpx plane.

## 2. What landed (bit-exact)

The coordinate grids are built ONCE and the separable row/column form
reuses them — the expressions are the same per element, so the values
are identical (the wave3 deblend pins green, 4 passed).

| | before | after |
|---|---|---|
| `partial_attribution_masks`, 20 sources | 12.89 s | **6.28 s (2.05x)** |

## 3. What remains (named, needs the user's call)

The rest of the 6.28 s IS the exponentials (20 sources x 2 full-plane
exps of 8.3 Mpx = ~332 M exp evaluations).  The obvious lever is the
Gaussian's locality: at sigma=8 the field beyond ~48 px is < 1e-5 of
the peak, so a windowed computation would be ~100x smaller — but it
changes the far-field values from ~1e-9 to exactly 0, moving the
normalised masks at the 1e-5 level.  That is a mask-definition change
(the doctrine reserves it for the user), so it is named here with its
measured bound and not done.

The watershed's 5.85 s is its own class (39 875 segments at threshold 0
— the segmentation granularity is the plan's input, not a bug).

## 4. Queue

the guided/BE/memo review · the engine reads 27 % (cache-conditional) ·
the export context gap · the deblend's windowed-exp decision (named
above).
