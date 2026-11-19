# Card 77 — the coarse background estimator (blockmean-2 median)

Date: 2026-11-19 · Status: **landed** (end-to-end 0 px, measured) · Lane:
AP-21 / finish-chain wall.

## 1. What it is

`quality.star_detection.estimate_background` ran a full-resolution
21x21 median filter per detector call — 28.1 s of a 31 s `make_star_mask`
and the top remaining cost of the finish chain.  The background is
low-frequency by construction; the coarse path runs the median on a
2x2-blockmean grid with half the window and interpolates back.

## 2. Measurements

- estimator itself: 28.1 s -> 2.6 s on 3840x2160 (**11x**).
- detection agreement (threshold 5 sigma, uncapped): 925 vs 924 stars
  (0.1 % count difference), 98.9 % within 1.5 px — the flipped stars are
  all threshold-marginal.
- **end-to-end `process` A/B on real frames: 0 px (identical) masters**,
  wall 147.1 s -> 124.6 s (**-15 %**).  The pipeline's consumers turn out
  to be robust to the marginal star flips — the output does not move at
  all.
- kill switch `ASTROSTACK_BG_COARSE=0` runs the exact filter.

## 3. Side finding — scipy rank filters sort NaN LAST

A single NaN does NOT poison an odd-sized median window (NaN sorts to
the end; the median stays finite) — both paths share that semantics, and
a NaN-majority region poisons both.  The first prototype was polluted by
a NaN-belief, not by NaN.  Pinned in `tests/test_bg_coarse.py` (6 tests:
smooth-field agreement, detection agreement, kill switch, tiny images,
odd shapes, NaN semantics).

## 4. The A/B that derailed into a cross-lane bug

The intended quality A/B (process with the switch on/off) started
REFUSING every run — `fwhm_regression (master 4.23 px > session 2.94 px)`.
That refusal was NOT this change: the same code and frames reproduce it
today while the 2026-11-18 acceptance passed...  see card 78 for what it
actually was (a peer's PSF-modifying master service + the check's
anchor).
