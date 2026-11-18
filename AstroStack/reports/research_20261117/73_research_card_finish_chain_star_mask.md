# Card 73 — Chng 2, increment 1: finish-chain profile + star-mask rasterisation

Date: 2026-11-19 · Status: **landed** (bit-exact, measured) · Lane: AP-21
(Chronos) / the wall-time program after AP-2 was signed off.

## 1. Where the finish chain actually spends its wall (cProfile, real
2106x3778 master, `run_auto_finish(denoiser="auto")`)

| phase | wall | note |
|---|---|---|
| `nlmeans_denoise` | 149 s | NL-means fallback (no N2V model for this stack), of which `denoise_nl_means` (skimage) 62 s + `make_star_mask` 84 s |
| `make_star_mask` | **84 s** | TWO full-res float64 mgrid planes (~512 MB) + r2 over the WHOLE frame PER STAR (<= 500 x 32 Mpx = 16 Gpx of arithmetic) |
| `solve_stack_wcs` (guided finish) | 39 s | triangle plate solve + its own star detection (median-filter background 31 s) |
| `estimate_background` (shared detector) | 31 s | scipy `median_filter` rank filter, full res |

## 2. The fix: per-star bounding-box rasterisation (bit-exact)

The same predicate `r2 <= star_radius^2` on the SAME float64 coordinates,
evaluated only inside each star's `[floor(y)-r, floor(y)+r]` box (~13x13
px) instead of the whole frame.  Parity is not "close" — it is
**elementwise equal** (S27 gate `max |delta| = 0`), pinned by
`test_star_mask_bbox_rasterisation_is_bit_exact` which keeps the
full-grid implementation as a live oracle (corner stars at (2,2)/(2,125)
/(125,2)/(125,125), an overlapping pair, fractional centroids).

Measured: `make_star_mask` on the real master 84.4 s -> **29.3 s**
(-65 %; the remainder is `detect_and_refine_stars`, the shared detector,
now the whole cost).  Interleaved micro-A/B (S33, 1056x1888 x 120 stars,
3 reps): 9.72 s -> 7.44 s (1.3x) with bit-exact parity x3 — at probe
scale the function is detector-bound, and the rasterisation saving
scales with area x stars (it was 55 s of the 84 s on the real master).

## 3. What the profile queued next (the chain is now ~90-130 s)

1. **NL-means 58-89 s** — skimage `denoise_nl_means` single-threaded;
   parameter changes alter pixels (needs a quality card), parallel
   channel-wise calls are the plumbing-neutral option.
2. **Duplicated star detection in one chain** (make_star_mask 29 s +
   plate-solve detection ~30 s on the same luminance): the D4 law at the
   image level — detect once, reuse.  Same detector on the same input is
   bit-exact, so the reuse is a parity-preserving win.
3. `estimate_background`'s full-res `median_filter` 31 s is the shared
   detector's contract cost — its own card before touching (it feeds the
   quality gates).
