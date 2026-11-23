# Card 115 — the refine parity twin: EXACT values, +11 s of analysis wall

Date: 2026-11-22 · Status: **landed (parity exact; the cost REOPENS the
A/B decision with real numbers)** · Lane: closing card 111's gap.

## 1. The parity is now EXACT

One scorer input (``image_normalized`` — the min/max-to-float64 step
``compute_quality_score`` used internally, now shared), one
detection+refine definition (``detect_and_refine_stars``: card 114's
device twin of ``detect_stars_log`` + the host Powell refine), one
estimator (card 112's ``median_fwhm_from_positions``).  Measured on the
real frame, three interleaved runs:

| | GPU | CPU |
|---|---|---|
| fwhm | 3.7727177405 | 3.7727177405 |
| score | 6.9498297713 | 6.9498297713 |
| snr / star_count | identical | identical |

**Bit-identical.  The quality gate no longer depends on the device.**
`test_cpu_and_gpu_scorers_agree` — xfail since card 111 — is GREEN
(the suite: 2061 passed / 0 failed / 1 xfailed).

Two defects the parity work itself exposed and fixed on the way: the
Powell refine converges DIFFERENTLY on float32 windows (one star's
centroid moved 0.18 px, the median fwhm 3.77 -> 4.58), and the GPU path
fed its prepared frame without the scorer's normalisation step.

## 2. The cost — and why it reopens card 113's question

The refine is scipy's `minimize(Powell)` per star and it is GIL-BOUND
(card 113 measured the class).  With the parity in place the GPU path
pays it too, and the analysis's 10-frame sample pays it SERIALLY:

| | warm analysis wall |
|---|---|
| before (the GPU's cheap polish) | 2.3 s |
| **now (the shared Powell)** | **13.2 s** |

**+11 s** — far beyond card 113's +4.2 s estimate and far beyond the
doctrine's 5 % regression gate (the product's ~55 s wall would grow
~20 %).  The card-113 premise that motivated Design A ("the refine cost
is tiny because it is a few stars") does not hold: the cost is scipy's
per-fit overhead (20 ms/star), not the data volume.

## 3. The decision, with real numbers this time

- **A (landed): exact historical values, +11 s analysis wall.**
- **B (a 3-line change now that the parity structure exists):** the
  shared refine becomes the cheap weighted polish on BOTH paths —
  device-independent still EXACTLY (one definition), the wall returns
  to ~2.3 s (and CPU-only machines drop from ~9 s to ~2.5 s) — but the
  fwhm values shift on both paths (the historical 3.7727 becomes the
  polish's reading).  The definition change is the user's call (the
  doctrine).
- **A middle option (named, not recommended):** keep the Powell values
  and parallelise the 300 fits across processes (the windows are 15x15 —
  the transfer is trivial); that buys the wall back at the cost of
  process-pool machinery inside the analysis path.

The parity goal of card 111 is ACHIEVED either way — the choice is
purely historical-value continuity vs +11 s.

## 4. Tests

`tests/test_quality_device_parity.py`: 5 green (the parity, the
detection twin, the shared estimator, the star-count agreement, the
host determinism).  Full suite 2061 passed / 0 failed / 1 xfailed.
