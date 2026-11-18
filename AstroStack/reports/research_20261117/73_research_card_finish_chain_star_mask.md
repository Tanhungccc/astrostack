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

## 4. Increments 2-3 (same evening, same master)

**Increment 2 - `solve_plate(image_pixels=...)`, detect once per image.**
The guided-finish cache loop re-solved the SAME image against up to
**106 local Gaia cache CSVs** and re-ran image-side detection per
attempt.  The detections are now computed once in `solve_stack_wcs` and
passed through; parity is bit-exact (same pixels enter the same matcher),
pinned by `test_precomputed_image_pixels_are_bit_exact` + a typed
shape/size guard test.  Honest measurement note: triangle's own detector
is cheap (~1-2 s), so the wall win is modest on this machine — the real
multi-attempt tail is CATALOG-side work per CSV; the fix is still the
right D4 shape and protects any future/expensive detector.  The
31 s `median_filter` I first attributed to per-attempt detection belongs
to `make_star_mask`'s `quality.star_detection` path — profile reading
lesson: follow the call TREE, not the sorted list.

**Increment 3 - threaded NL-means over planes (bit-exact).**
`nlmeans_denoise` already loops planes independently; the loop now runs
in a ThreadPool (skimage's NLM is a nogil cython kernel).  Interleaved
A/B (S33) on a 1053x1888 RGB crop: 14.7 s serial vs 6.1 s threaded =
**2.4x**, elementwise equal (mono-entry per-plane vs RGB-entry output is
the parity proof).

**Chain wall after all three increments (same 2106x3778 master, cProfile):**

| phase | before | after |
|---|---|---|
| `nlmeans_denoise` (whole) | 149 s | **62 s** |
| - `make_star_mask` | 84 s | 31 s (detector-bound) |
| - `denoise_nl_means` | 62 s | ~26 s (threaded 2.4x) |
| `solve_stack_wcs` | 38-39 s | 38 s (multi-attempt tail capped) |

Full suite **1960 passed / 24 skipped / 0 failed**.
