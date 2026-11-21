# Card 101 — the plate solve picked the WRONG FIELD (product bug) + the fix

Date: 2026-11-22 · Status: **landed (bug fixed, 4 new pins)** · Lane:
finish chain correctness (found while pricing card 100 §3's pre-filter).

## 1. The bug (a product-correctness bug, not a perf item)

`solve_stack_wcs` walked the Gaia cache files in ALPHABETICAL order and
returned the FIRST one that produced *any* solution.  Measured on the
real 20-frame Helix LP master against all 106 cached fields: **EVERY
cache file "solves" the image** — including fields on the opposite side
of the sky — and the alphabetically-first file (RA 185) beat the true
field (RA 337.4, Dec -20.8) by 162 files' worth of alphabet.  The
finish chain then built the guided pass's PROTECT MASK and the WB's
WHITE STARS from a garbage WCS: the product's default finish path has
been running on the wrong sky.

Why rms never caught it: spurious fits on the wrong field measure
BETTER rms (0.04-0.11") than the true field (2-6") — their few inliers
are fit exactly.  The discriminant is the MATCH COUNT: wrong fields
carry 4-8 inliers (median 5 — piling on solve_plate's min_matches=4
floor), the true field and its overlapping neighbours 13-34.

## 2. The fix (three layers, each measured)

**The gate.** `SOLVE_MIN_INLIERS = 10` (source: the measured margin —
false ceiling 8, true floor 13).  A candidate below the floor is
skipped and the scan CONTINUES.  Asymmetric by design: a rejected field
falls to the named "Guided finish skipped" path, a false accept
corrupts pixels silently.

**The pre-screen** (the pre-filter card 100 §3 asked for).  Two failed
designs first, both measured: (a) compare ALL triangle pairs and accept
on `any()` — with 220 x 4060 pairs the minimum distance is tiny for
EVERY field (the extreme-value effect): 0 discrimination at tolerances
0.03-0.12; (b) the seed's three stars are fit by the similarity, so
counting them as "hits" let any field score 3/4 for free.  The screen
that discriminates is **identity-consistent**: a seed triangle from the
image's top-7 stars (35 seeds) maps onto a catalogue triangle through a
similarity, and the OTHER bright stars must land on catalogue stars —
residuals converted back to IMAGE pixels (the first version compared
distances in mixed units: degrees vs pixels, so eps=6 meant six
DEGREES and everything matched).  Measured anatomy: **90/90 wrong
fields rejected, 7 strong true fields kept**, and the strongest-scoring
file is attempted FIRST (the scored ordering), so the true field is
usually the first real match.

**The two-pass fallback.**  Weak true fields (partial-overlap tiles)
score 1-3 and are filtered out of pass 1; if pass 1 finds nothing, pass
2 runs the unfiltered scan.  A false reject can therefore cost wall
time, never a solution.  `SOLVE_MIN_INLIERS` remains the correctness
boundary in both passes.

## 3. Measured

| path | solve wall | field picked |
|---|---|---|
| old (first-any-hit) | 5.27 s | **RA 185 — WRONG** |
| gate only | 100 s (63 attempts) | correct |
| + scored ordering + bounded screen | **5.0-6.3 s** | **correct (337.42, -20.85)** |

The screen is capped at the 5 CLOSEST catalogue triangles per seed: the
unbounded candidate loop measured ~3000 fits/file (21 s of screening
over 106 files — worse than the match it screens).

**Provenance (S31).** The finish header now stamps `WCSFIELD` (the
cache file that solved) and `WCSRMS` — before this card the header
carried NO WCS/WB card at all, so the wrong-field bug was unauditable
from the artifact.

## 4. Pins

`tests/test_solve_quality_gate.py` (4): decoy-first is skipped and the
true field wins · the gate boundary (9 rejected / 10 accepted) · all-low
input yields no solve (the named fallback) · the screen scores a
consistent field through any rotation/scale/shift above the floor.  The
90/90 wrong-field rejection lives in the anatomy measurement, not in a
synthetic decoy (a uniform-random decoy is a harder case than any real
wrong field — documented in the test).

Debug lessons kept: an all-pairs `any()` over hundreds of thousands of
comparisons has NO discriminative power (extreme values); a fitted
model's own points are never evidence for it; and the residual units
must match the space the threshold was measured in.

## 5. Blast radius, measured (the honesty addendum)

The fix changes the finish artifact materially — and its quality impact
on THIS session turns out to be mild.  Old (wrong-field) vs new
(card-101) finish of the same master:

- **pixels: 54.0 % differ by > 1e-3 ADU, max |Δ| = 1263.8 ADU** (the
  guided pass's protect mask marks different pixels, and the WB's
  inputs change);
- star content is preserved EQUALLY by both: 200 detections in each,
  median core intensity 101.6 (old) vs 99.0 (new) — the guided denoise
  is gentle, and the wrong-field protect mask did not eat the stars on
  this field;
- the WB gains: star R/G 1.0550 (old) vs 1.0559 (new), B/G 1.0263 vs
  1.0329 — the garbage-field WB averaged out to ≈ 1 (random samples),
  so it was a near no-op HERE, not on principle;
- **the masters are never modified by the finish chain** (the chain
  writes `<stem>_finish.fits`), so the AP-2 image-quality sign-off —
  measured on masters — is UNAFFECTED by this bug;
- the finish artifacts measure as sky-subtracted images (sky ≈ 0.1 ADU
  after BE/neutralize), so the master-scale beauty params are the wrong
  domain for them (delta_e 45-47 and 0 stars are the instrument, not
  the image — a measurement-domain reminder in the card-50 class).

The bug was structural, not cosmetic: the alphabetical scan gets WORSE
as users accumulate cache fields (more wrong fields to lose to), and
the un-auditable WCS meant none of this was visible from the artifact.
