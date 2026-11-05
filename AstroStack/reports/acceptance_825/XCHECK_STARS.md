# Star cross-check + debayer audit - acceptance_825 (NGC 7293)

Date: 2026-11-05 - runtime: `py -3.13` - tool: `scripts/star_xcheck.py` (numpy + scipy + cv2 + astropy; imports `astrostack.cfa` for the audit).

Inputs: Siril reference stack `test150/result.fit` and our recovered master `ngc7293_v12.fits` (both channels-first `(3, 3840, 2160)`; Siril normalized ~0.0012 scale, ours linear ADU), plus the first 3 raw Seestar frames for the debayer audit.

## 1. Star-position cross-check: are the recovered speckle clusters at real star positions?

### Detection (identical recipe on both masters, thresholds scaled to each noise)

White luminance (mean of R,G,B); background = median filter size 31 (reflect); residual robust sigma = 1.4826*MAD; threshold = 8 sigma; local maxima via `maximum_filter` size 5; greedy brightest-first separation 4 px; cap 3000.

| master | robust sigma | 8-sigma threshold | local-max candidates | stars (after separation) | capped |
|---|---:|---:|---:|---:|---|
| Siril `result.fit` | 1.575e-04 | 1.260e-03 | 992 | 991 | no |
| ours `ngc7293_v12.fits` | 10.198 ADU | 81.58 ADU | 4214 | 3000 | yes |

### Registration offset between the two grids

The two pipelines register onto different grids (RING_SNR_BASELINE notes ~26 px between ring centroids), so matching at the literal zero offset is not meaningful by itself. A coarse-to-fine translation scan (+/-60 px step 4, then +/-3 px step 1) maximises the number of within-3-px nearest matches:

- best offset (dy, dx) = **(-25, -32) px** applied to OUR positions (Siril_grid = ours_grid + offset); 125 nearest matches at that offset (upper bound on one-to-one).
- cross-check anchors agree: ring centroids Siril (1873, 1063) vs ours (1880, 1089) imply (-7, -26); the brightest recovered cluster (3123, 1303) vs the same Siril star (3118, 1282) implies (-5, -21).
- one-to-one matches at the anchor offsets: ring centroids (-7, -26): 67; brightest cluster (-5, -21): 88 - no translation of our clusters reproduces the Siril star grid.
- matched pairs at the literal zero offset: 113 (3.8% of ours).

### Match results at the best offset (one-to-one greedy, radius 3 px)

- Siril stars: **991**, ours (recovered clusters): **3000**
- matched pairs: **125**
- matched % of OUR clusters (precision): **4.2%**
- matched % of Siril stars (recall): **12.6%**
- median match distance: 1.00 px
- random-alignment expectation: ~10 pairs (0.3% of ours) - the observed matches are a real but small coincident subset.

### Flux ratio at matched positions (aperture r=3 px on each image's own background-subtracted luminance)

- median raw gain factor Siril/ours: 5.804e-05 (scale difference between the stretched reference and the ADU stack)
- after scaling ours by the median gain: ratio median = **1.00**, mean = 1.51, IQR = [0.60, 1.41] over 125 matched pairs (1.0 = same aperture flux as Siril's stars)

### Nearest-neighbour distance histogram (every Siril star -> nearest of our clusters, offset-corrected)

```
   distance (px) |  count  bar
    0.0-1.0      |     21  #####
    1.0-2.0      |     79  ##################
    2.0-3.0      |     25  ######
    3.0-4.0      |      5  #
    4.0-5.0      |      5  #
    5.0-7.0      |     21  #####
    7.0-10.0     |     38  ########
   10.0-15.0     |     79  ##################
   15.0-25.0     |    138  ###############################
   25.0-50.0     |    182  #########################################
   50.0-100.0    |    224  ##################################################
          >100.0 |    174  #######################################
```

For 3000 random points the nearest-neighbour distance would peak at ~21 px. The observed histogram instead shows (a) an excess at 0-3 px - the coincident subset - and (b) a deficit below ~40 px followed by a long tail: real star positions are systematically EMPTY in our master (star suppression holes), while the recovered clumps scatter their fragments 10-50 px away from the stars they reconstruct.

### Are the BRIGHTEST Siril stars covered by a recovered cluster?

Siril stars ranked by peak flux; a star is covered when our nearest cluster (within 3 px) exists, at the zero offset and at the best offset:

| brightest Siril stars | covered at (0, 0) | covered at best offset |
|---:|---:|---:|
| top 50 | 50 (100%) | 49 (98%) |
| top 100 | 98 (98%) | 97 (97%) |
| top 300 | 109 (36%) | 121 (40%) |

This table overturns a naive reading of the 4.2% precision: the **brightest recovered stars sit at the REAL star positions at the zero offset** (top 50: 100% covered, top 100: 98%; random expectation ~0.3%). Coverage collapses beyond rank ~150 (36-40% at top 300, ~11% overall): the recovery re-adds only the bright end of the star population, and the suppressed mid/faint stars remain holes in the master.

### VERDICT

> matched% (ours at Siril star positions) = **4.2%** -> NOISE / MISPLACED - the recovered speckle clusters do NOT sit at real star positions (matched < 30%).

Split verdict (the population is bimodal, the single number is misleading):

- **BRIGHT recoveries are at REAL star positions**: the top-50 brightest Siril stars are 100% covered by a cluster at the zero offset (98% for top 100), with ~1 px median match distance and matched aperture fluxes within ~+/-40% (IQR above). Placement accuracy of the bright recovered stars is NOT the problem.
- **The rest of the capped 3000 detections is a fragment swarm**: each reconstructed star is a clump of many 4-px-separated local maxima spread over ~10-50 px; those fragments dominate the cap-3000 list and push precision down to 4.2% (no translation - including the scan optimum (-25, -32) or the two anchor offsets - makes them match: every global offset yields only ~110-125 pairs).
- **Mid/faint Siril stars are mostly MISSING** from our master: coverage falls from 98% (top 100) to ~36-40% (top 300) and 12.6% overall, and the NN histogram shows real star positions are systematically empty (deficit below ~40 px, long tail).

Under the mission thresholds (>60% real / <30% noise) the recovered cluster population as a whole is classified as noise/misplaced, but the bright recovered subset is correctly placed; the actionable defects are the fragment swarm and the incompleteness, not bright-star positioning.

Overlay: `XCHECK_STARS.png` - central 1200x1200 of the stretched Siril luminance, Siril stars = cyan circles, our clusters = red circles at their NATIVE grid positions (zero offset - the bright recoveries coincide with Siril stars there; the +/-60 px scan found no offset that matches better than 125 vs 113 pairs).

## 2. Debayer algorithm audit

### Which algorithm runs today

- `debayer_any_pattern(mosaic, pattern)` defaults to `method="bilinear"` and calls `debayer_grbg_bilinear` after `convert_pattern_to_grbg`.
- `debayer_grbg_bilinear` is a genuine (non-directional) bilinear interpolator: reflect-padded 3x3 neighbourhoods; G measured at G sites, mean of the two horizontal (at R sites) / vertical (at B sites) G neighbours elsewhere; R/B measured at their sites, mean of the two in-row / in-column same-colour neighbours at G sites and of the four diagonals at the opposite colour sites. Mask-aware NaN-safe variant included (`valid_mask`).
- Deviation from textbook bilinear: at R/B sites the G estimate uses TWO orthogonal neighbours instead of the four-neighbour mean. On white noise this leaves ~sqrt(2) more variance in half of the G samples; on smooth structure both are first-order exact (measured below).
- `method="vng"` (gradient-selected G + HQLI-style R/B in `debayer_rggb_vng`) and `method="rcd"` (`rcd.debayer_grbg_rcd`) exist as opt-in upgrades; nothing in the stack calls them by default.
- The CLI stack debayers tile-wise (`fits_stack.py` "CFA debayer" TileOperation) but each tile's source region carries a 2-3 px margin beyond the mapped output region, so the 1-px reflect-pad halo never reaches output pixels - no tile seams.
- `grbg_green_superpixels` is registration-only (phase-correlation input), not part of the debayer output path.

### Production debayer vs reference bilinear (3 raw frames, interior 2 px)

Reference: textbook bilinear for GRBG (4-neighbour G at R/B sites), written in this script; identical reflect-padded boundaries. MAD = mean |diff| in ADU; PSNR against the frame peak.

| frame | pattern | MAD R | MAD G | MAD B | PSNR R | PSNR G | PSNR B | frac \|dG\|>1 ADU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Light_NGC 7293_10.0s_LP_20260724-235042.fit` | GRBG | 0.000 | 10.06 | 0.000 | inf | 65.1 | inf | 48.2% |
| `Light_NGC 7293_10.0s_LP_20260724-235053.fit` | GRBG | 0.000 | 10.13 | 0.000 | inf | 63.9 | inf | 48.2% |
| `Light_NGC 7293_10.0s_LP_20260724-235105.fit` | GRBG | 0.000 | 10.18 | 0.000 | inf | 65.9 | inf | 48.2% |

(R/B differences are exactly 0 by construction - both implementations use identical 2/4-neighbour averages for R and B; the entire difference is the G estimator at R/B sites.)

### Synthetic self-test (linear gradient + known flat colours)

- linear RGB gradient, interior max error: ours 1.22e-05 ADU, reference 1.22e-05 ADU (both exact - bilinear is first-order exact on linear fields)
- known flat colours (R/G/B), interior max error: ours 0.00e+00 ADU, reference 0.00e+00 ADU

### Conclusion

`debayer_any_pattern` already runs a bilinear-class interpolator (bilinear-or-better per the audit decision rule) -> **no code change**. The only measurable gap vs textbook bilinear is the 2-vs-4-neighbour G estimator at R/B sites (~sqrt(2) excess G noise on half the samples; PSNR(G) numbers above). If a further debayer-quality step is ever wanted, opt-in `method="rcd"` / `"vng"` already exist; the ring-SNR gap vs Siril is NOT explained by a nearest/superpixel debayer.

## Reproduce

```
py -3.13 -I scripts/star_xcheck.py
```

Runtime ~4 min (two full-frame 31x31 median filters dominate).