# Card 97 — local_bayes anatomy: the audit is the honest half (5.09 s mapped)

Date: 2026-11-19 · Status: **anatomy + one bit-exact hoist** · Lane:
AP-21 (services wall).

## 1. The map

`denoise_local_bayes` measured 5.09 s in the product while its GPU core
ran 1.49-1.89 s.  Section probes on the real master:

| section | wall |
|---|---|
| preconditions (luma, median, robust_sigma, 20-sigma star check) | ~0.2 s |
| **`denoise_rgb_gpu` (the core)** | **1.89 s** |
| **`measure_noise_ratio(work, out)`** | **2.34 s** |
| **`_pinned_fwhm_ratio(work, out)`** | **0.52 s** |
| copies / NaN-state restore | ~0.1 s |

**The AUDIT is 2.86 s — the honest half of the service.**  The noise
ratio is a high-pass metric: two `gaussian_filter` passes at sigma 8
plus the sigma 40 sky-mask field over 25 Mpx planes (the sigma-40
kernel alone is a 321-tap separable correlation).  The values are
evidence for the S31 contract ("the audit can never claim a denoise
that did not happen"): the BAYESK stamp is the claim, these ratios are
its support.

## 2. What was done (and what deliberately was NOT)

- **done (bit-exact):** the sky-mask fill (`np.where(finite, li, sky)`)
  was built twice — once for the smooth, once for the high-pass; hoisted
  to one fill per plane.  Elementwise, pinned by the existing service
  tests.
- **NOT done (named decision, not a drive-by):** the sigma-40 sky field
  is band-limited and could run on a decimated grid (a ~4-8x cut of the
  2.34 s), but that changes the sky mask at its threshold boundary and
  therefore the ratio at the 1e-3 level.  The ratio is UNPINNED evidence
  (no decision reads it), so a documented precision bound would be
  defensible — but changing a metric's definition is the user's call
  under the doctrine, not mine mid-queue.  Recorded here as the named
  option.
- also named: the chain computes luma/median/sigma statistics
  independently in the denoise, the noise ratio, BE and the chroma
  flatten (~1.5-2 s of redundant plane statistics) — a per-run image
  statistics memo is the clean fix, sized for a future card.

## 3. Queue

the narrow frame-major (card 94) · guided 1.3 s · BE 1.1 s · NLM twin ·
micro · the statistics memo (named above).
