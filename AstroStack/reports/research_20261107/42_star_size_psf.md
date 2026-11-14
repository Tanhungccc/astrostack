# Digest 42 — Star size / PSF measurement (FWHM · HFR · Moffat) + frame-quality usage

- Date: 2026-11-07 · Status: complete (research only, no src/ changes)
- DUAL-PURPOSE FRAME (user directive): every method evaluated for (A) the stacking
  pipeline — per-frame quality scoring / rejection, registration seeding, PSF-aware
  combine — AND (B) the analysis GUI — reports, tilt/aberration surfaces.
- Sources read as code (file:line verified): Siril `src/algos/PSF.c`, `PSF.h`,
  `src/algos/star_finder.c`, `src/algos/ccd-inspector.c`, `src/core/sequence_filtering.c`,
  `src/registration/global.c`, `src/stacking/median_and_mean.c`;
  ASTAP `astap_main.pas` (HFD procedure), `unit_stack.pas`, `unit_image_sharpness.pas`,
  `unit_inspector_plot.pas`; DSS `DeepSkyStackerKernel/RegisterCore.cpp`,
  `RegisterEngine.{h,cpp}`, `Stars.h`, `StackingEngine.cpp`; nightlight
  `internal/star/findstars.go`, `internal/ops/ref/refframe.go`; astra_lite
  `src/image/stars.rs`, `src/options/quality.rs`, `src/core/frame_processing.rs`;
  OpenSkyStacker `libstacker/src/{stardetector,adjoiningpixel}.cpp`; SerStacker
  `QFrameQualityEstimation.h`. AstroStack: `faint_detection.py`, `quality/*`,
  `registration/star_alignment.py`, `fits_stack.py`, `stacking/pipeline.py`, `cli.py`.
- Prior coverage (do not redo): digest 06 (DSS entropy/Stetson), 07 (ASTAP HFD annulus
  for plate-solving), 33 (Block 1 detection/centroiding). This digest adds the *size*
  mathematics, the *aggregation → frame-quality* layer, and the keep/replace calls.

---

## 1. Canonical definitions and exact conversions

Three families of "star size" are in circulation. They coincide for a pure 2D Gaussian
and diverge for real (Moffat-winged) PSFs — the divergence is the core robustness fact.

### 1.1 The three size measures

Let `I(x,y)` be the background-subtracted intensity, `r` distance from centroid,
`F = Σ I` total flux.

**(a) FWHM — Full Width at Half Maximum** (model-dependent):
- 2D Gaussian `I(r) = A·exp(−r²/(2σ²))`: `FWHM = 2σ·√(2 ln 2) = 2.35482·σ`
  (constant `_2_SQRT_2_LOG2 = 2.35482004503`, Siril `PSF.h:12`).
- Moffat `I(r) = A·(1 + r²/α²)^(−β)`: `FWHM = 2α·√(2^(1/β) − 1)`
  (Siril `PSF.c:77-101` via `S = FWHM²·0.25/(2^(1/β)−1)`; AstroStack `quality/psf.py:65-70`).
- Typical ground-based seeing: **β ≈ 2.5** (Trujillo et al. 2001, canonical; Gaussian
  differs by only ~10% at β=2.5); purely turbulence-dominated → β > 4 (Fusco et al. 2020);
  Saglia et al. 1993 average ≈ 3.0. Siril bounds the free fit parameter
  `MOFFAT_BETA_UBOUND = 10` (`PSF.h:10`) and rejects stars with `beta < min_beta`
  (`star_finder.c:123-126`).

**(b) Half-flux radius HFR / diameter HFD** (model-free): radius of the circle that
contains exactly half the total flux:
```
F(r_hfr) = ½·F(∞)      ⇒      HFD = 2·r_hfr
```
- Gaussian: `1 − exp(−r²/2σ²) = ½` → `r_hfr = σ√(2 ln 2)` → **HFD = 2.3548σ = FWHM exactly**.
- Moffat: `HFD = 2α·√(2^(1/(β−1)) − 1)` (note the β−1). At β=2.5: HFD = 1.533α while
  FWHM = 1.130α — HFD/FWHM ≈ 1.36. HFR is wing-robust (finite for all β > 1), which is
  exactly why it is the preferred *measured* (non-fitting) size metric.

**(c) Flux-mean-distance (gravity-center) radius** — what ASTAP, nightlight and astra_lite
actually compute, because it needs no sorting/iteration:
```
HFR_gc = Σᵢ Iᵢ·rᵢ / Σᵢ Iᵢ        HFD_gc = 2·HFR_gc
```
- Gaussian (infinite aperture): `HFR_gc = σ·√(π/2) = 1.2533σ` → `HFD_gc = 2.5066σ`,
  i.e. **+6.4% above the true half-flux HFD** — ASTAP's own numerical note
  (`astap_main.pas:17300-17305`), and the exact analytic value above.
- Moffat β=2.5, infinite aperture: `HFR_gc = α·(β−1)·(√π/4)·Γ(β−3/2)/Γ(β) = 0.500α`,
  i.e. HFD_gc = 1.000α vs true half-flux 1.533α — **−35% under-read**. In practice the
  measuring aperture is finite (cut at `r_aperture`), which truncates the wings and
  pulls the reading back up; consequence: **gravity-center HFD is aperture-sensitive
  on heavy-tailed profiles** (§3).
- **Second moment `r_rms = √(Σ I·r²/Σ I)`**: for a 2D Gaussian `r_rms = √2·σ` →
  `FWHM = 1.6651·r_rms`. For a Moffat, `Σ I·r²` diverges for β ≤ 2.5 — second moments
  are tail-explosive; DSS and Siril only ever take moments along the *central row/column*
  (a 1D cut, always finite) for this reason.

**Practical conversion (what a GUI should print):** report HFR as measured; report FWHM
only from a model fit; if a single number must serve both, use
`FWHM_est = HFD_true ≈ HFD_gc / 1.0645` for seeing-limited data (Gaussian assumption) and
state the assumption. For β=2.5 the same conversion under-reads FWHM by ~11% — acceptable
for *ranking* frames, wrong for absolute seeing numbers.

### 1.2 Aggregating per-star sizes into a frame statistic

Every implementation uses a robust central statistic, never a mean:
- median over accepted stars: ASTAP (`SMedian(hfd_list)`, `unit_stack.pas:1846`),
  astra_lite (median of the resampled common-star image, `stars.rs:635-641`),
  AstroStack (`np.median`, `quality/fwhm.py:283`).
- 25%-truncated mean: Siril `siril_stats_trmean_from_sorted_data(0.25, …)`
  (`ccd-inspector.c:133-139`).
- fixed-shape weighted mean of the top-N: DSS (`RegisterEngine.cpp:86-112`).

---

## 2. Implementation survey (what each stacker actually does)

### 2.1 Siril — full NLLS PSF fit, seeded from detection (`PSF.c`)

**Model.** Elliptical Gaussian or Moffat with free β, 8 parameters
`(B, A, x0, y0, SX, r, α_angle [, β])`, fit by Levenberg–Marquardt
(`gsl_multifit_nlinear_trs_lm`, `PSF.c:665`) with analytic Jacobians
(`psf_Gaussian_df_ang` `PSF.c:390`, `psf_Moffat_df_ang` `PSF.c:478`), tolerances
`XTOL=GTOL=FTOL=1e-3`, ≤20 iterations per stage (`PSF.c:39-45`). Conventions:
`SX = ρ_x²` is a squared width, roundness parameterized `r = (cos φ + 1)/2` and
`β = UBOUND·(cos ψ + 1)/2` so bounds are enforced inside an unconstrained solver —
a trick worth copying for `scipy.optimize` avoidance. Outputs: FWHM from fit via
`FWHM_from_s(s) = 2.3548·s` (Gaussian) or `2·s·√(2^(1/β)−1)` (Moffat) (`PSF.c:97-101`),
roundness `= fwhmy/fwhmx`, angle, RMSE, per-parameter covariance errors (`PSF.c:718-733`).

**Seeding from detection** (`psf_init_data`, `PSF.c:104-329`) — the part AstroStack's
registration seeding can borrow:
1. subtract bg; optionally median-filter the box first when data does not come from the
   detector ("peaker") to kill hot pixels (`prepare_init_matrix`, `PSF.c:53-75`);
2. half-max crossings along the central row/column → `FWHMx, FWHMy` init
   (`PSF.c:136-157`); if the star is smaller than 3 px FWHM (`MIN_LARGE_SAMPLING`,
   `PSF.c:42`) stop — the simple init is used;
3. else, walk all pixels above half-max in a *connected* region (cursors expand/contract
   row by row so a second star in the box is excluded, `PSF.c:169-294`) and accumulate
   counts + first/second moments → centroid `x0 = Sx/S`, inertia matrix, 2×2 SVD →
   principal axes, `FWHM = 2·√(S/(π·r))` with `r = √(Ixx/Iyy)` (`PSF.c:297-320`).
   This is a fast ellipse-proxy that never touches a nonlinearity — a good cheap
   "size + ellipticity" estimator on its own.

**Saturation.** The detector records `has_saturated` and the saturation plateau edge by
walking outward from the peak through pixels `> sat` (`star_finder.c:339-415`); the
sub-pixel width seed is measured *from the plateau edge* (second-derivative
zero-crossing of the smoothed profile, skipping the saturated core: `star_finder.c:420-470`).
Validation skips the RMSE test for saturated stars "to keep them for alignment purposes"
(`star_finder.c:118-122`) — saturated stars stay usable as registration anchors even
though their flux/FWHM are unusable. Amplitude init for saturated stars is knowingly
wrong ("no quick and easy way to estimate A", `PSF.c:194-197`).

**Per-frame/sequence quality usage:**
- `seq_filter_fwhm` / `seq_filter_weighted_fwhm`: keep frames with `fwhm ≤ max_fwhm`;
  when the user gives a *percentage*, the threshold is the value at that percentile of
  the sorted per-frame FWHMs (`generic_compute_accepted_value`,
  `sequence_filtering.c:368-408`); when a k is given, iterative k-σ trimming
  (median + k·sd, remove upper tail, repeat) (`sequence_filtering.c:410-470`).
- **wFWHM** — FWHM penalized by registration failure:
  `wFWHM = 2·FWHM·(n_fitted − n_inliers)/n_fitted + FWHM = FWHM·(3 − 2·inliers/fitted)`
  (`global.c:504-506`; same formula in `3stars.c:274`). A frame that loses half its
  matched stars has 2× the FWHM. This couples *detection quality* into the size metric —
  directly applicable to AstroStack's registration seeding.
- **Stack weighting**: `weight = 1/wFWHM²`, justified in-source as "proportional to
  1/wFWHM², the SNR of point sources at equal noise" (`median_and_mean.c:1158-1176`).
  Point-source SNR ∝ 1/FWHM at fixed noise: the theoretically clean weighting.
- **GUI tilt/aberration** (`ccd-inspector.c:74-150`): per star `f = (fwhmx+fwhmy)/2`;
  4 quadrant 25%-trmeans → tilt; inner disk (r ≤ 0.25·R_halfdiag) vs outer ring
  (r > 0.75·R) trmeans → off-axis aberration; printed as
  `Tilt[FWHM]% = 100·(worst − best)/center` (`unit_inspector_plot.pas:486-488` is the
  ASTAP analogue).

**Cost.** GSL LM fit on a ≤ 50×50 window per star, 20–40 iterations — the most expensive
method in this digest (~10–50× the moment methods). Used on *selected* stars (typically
≤ 100/frame in registration, 2 for psf analysis), never on all candidates.

### 2.2 ASTAP — HFD workhorse + `quality = nstars/HFD²`

`HFD(...)` procedure (`astap_main.pas`, ~16900–17360) is the best pure "measure a size
from a postage stamp" routine in the corpus. Pipeline:

1. **Auto-center**: COG of pixels `> 3·sd_bg` over a box of radius `rs`; if fewer than
   2/9 of the box pixels are illuminated (`boxed` check), shrink `rs` by 2 and retry
   (`astap_main.pas:17095-17136`) — self-tightening window against neighbors.
   Reject: total flux `Σval ≤ 12·sd_bg` (no star), `signal_counter ≤ 1` (hot pixel).
2. **Aperture finding**: build a radial distance histogram of pixels `> 3·sd_bg` within
   `rs` (sub-pixel bilinear sampling via `value_subpixel`, 4-pixel bilinear weights,
   `astap_main.pas:17330-17350`); scan outward until the histogram drops below
   `0.1×` its running peak ("drop-off detection", `astap_main.pas:17151-17180`) —
   robust to a central obstruction (defocused donut) via `HistStart` latch. Abort
   ("hfd=999") if the star fills the box or illuminated area < 35% of the aperture disk
   (that's not a star disk — it's a cluster).
3. **HFD over the *square*** `r ≤ r_aperture`:
   `hfd1 = 2·Σ(val·r) / Σ(val)` with `val = bilinear(xc+i, yc+j) − star_bg`
   (`astap_main.pas:17185-17201`). The comment block
   (`astap_main.pas:17276-17305`) documents the Miyashita gravity-center approximation,
   the +6.4% Gaussian offset (see §1.1c), the reference set (Miyashita astro-limovie;
   lost-infinity.com part 6; CCDWare ITS paper p.10), and why summation is over the
   *square* ("works more accurate than for round area" — full pixel census, no annulus
   binning loss).
4. **FWHM by half-max pixel counting**: `star_fwhm = 2·√(pixel_counter/π)` where
   `pixel_counter` counts sub-pixel samples `≥ valmax/2` (weighted `1/25` per sub-sample
   in the 5× oversampled photometry path, `astap_main.pas:17196-17248`). Area→diameter
   conversion; robust to wings, immune to fit failure. Notes block at
   `astap_main.pas:17322-17332` spells out the recipe (border-mean bg, 3σ signal,
   count ≥ half-max pixels).
5. **SNR** per star: `snr = flux_e / √(flux_e + π·r²·sd_bg_e²)`
   (`astap_main.pas:17250-17263`, with ADU→e⁻ gain/binning correction) — same formula
   AstroStack should reuse for per-star SNR.
6. Floor `hfd1 = max(0.8, hfd1)` — the hot-pixel/undersampling guard.

**Frame quality** (`unit_stack.pas`):
- Per frame after `analyse_image`: `head.hfd_median = SMedian(hfd_list)`,
  `head.hfd_counter = n_stars` (`unit_stack.pas:1846-1848`); sentinel `21.47` when no
  stars, `99` when analysis impossible.
- `quality = hfd_counter / (hfd_median·binning)²` (`unit_stack.pas:2438`) —
  binning-neutral, sharpness-weighted star count.
- **Outlier rejection** (`list_remove_outliers`, `unit_stack.pas:1631-1732`): compute
  mean & SD of `quality` over checked frames of a group; uncheck frames with
  `mean − quality > sd_factor·SD`; `sd_factor` either absolute or a percentage converted
  through `inverse_erf(p/100)` (a "keep p% of a Gaussian" rule). HFD > 90 → unchecked
  outright. Best frame = argmax quality.
- **Reference frame choice**: `put_best_quality_on_top` uses the same
  `n_detections/HFD²` (`unit_stack.pas:13158-13213`) — the reference is the sharpest
  densest frame, which then seeds registration.
- **Tilt/aberration GUI**: `analyse_image_extended` computes median HFD per 3×3 grid
  cell + outer ring (`unit_stack.pas:1875-2100`); inspector reports
  `Off-axis aberration[HFD] = median_outer_ring − median_22` and
  `Tilt[HFD]% = 100·(median_worst − median_best)/hfd_median`
  (`unit_inspector_plot.pas:449-488`).
- **Saturation**: no explicit saturated-star mask — instead saturated frames self-reject
  via inflated HFD (>30/35 bounds at detection, >90 at selection). Crude but zero-cost.
- Bonus: `unit_image_sharpness.pas` — for Moon/Sun (no stars): `sharpness =
  100·W·H/√(Σ (up−center)² + (right−center)²)` over step-2 neighbors (CFA-safe),
  scaled to read like an HFD curve.

**Cost.** One pass over a ≤ 2·rs square per star with bilinear interpolation; rs ≈ 14;
no iteration beyond the boxed-loop. ~O(π·rs²) per star ≈ 600 px — 100–1000× cheaper than
Siril's fit. This is the right cost class for *every frame in a stack*.

### 2.3 DSS — 1D second moments + weighted-circularity score

`RegisterCore.cpp`:
- **Centroid**: intensity-weighted mean per row, averaged over rows (and the transpose)
  (`RegisterCore.cpp:40-68`) — a two-pass 1D COM, equivalent to the 2D COM but cheaper
  in cache.
- **Size**: σ_x from the *central row only*, σ_y from the *central column only*,
  bg-subtracted and clamped ≥ 0 (`RegisterCore.cpp:82-113`):
  `m_fMeanRadius = (σx + σy)·(1.5/2)` (`RegisterCore.cpp:116`) — i.e. mean radius
  ≡ 1.5·mean(σx,σy). Displayed **FWHM = meanRadius·(2.35/1.5) ≈ 2.3548·mean(σx,σy)**
  (`RegisterEngine.h:65-70`, `RadiusFactor = 2.35/1.5`). The 1.5 is thus the σ→radius
  convention; the 2.35/1.5 factor converts back to Gaussian FWHM. Roundness gate:
  `|σx − σy| < RoundnessTolerance = 2.0 px` (`RegisterEngine.h:15`,
  `RegisterCore.cpp:117`).
- **Shape** (`findStarShape`, `RegisterCore.cpp:128-227`): 36 rays every 10°, march
  outward in 0.1 px steps with 4-pixel bilinear dispatch, accumulate `ΣL` and `Σr²·L`;
  per-ray radius `= 1.5·√(Σr²L/ΣL)`; major/minor axes from opposite-ray diameter sums;
  `eccentricity = √(1 − (minor/major)²)`.
- **Circularity** (the quality ingredient, `RegisterCore.cpp:524`):
  `m_fCircularity = (I − bg)/(0.1 + maxΔradii)` where `maxΔradii` is the max radius
  spread over the 8 test directions; a perfectly round star scores 10, elongated → <1.
  In-code comment documents the design intent.
- **Frame quality** (`RegisterEngine.cpp:86-112`): sort stars by circularity (desc),
  take the top 100 (`MaxNumberOfConsideredStars`, `Stars.h:79`), weight by a fixed
  26-entry "Gaussian-ish" weight table (10×6, decaying to 1.2; then 1.0 to rank 40,
  0.1 beyond), `quality = Σw·circularity/Σw`. Removed stars excluded.
- **Stack usage** (`StackingEngine.cpp:804-828`): frames sorted by quality (starting
  frame pinned first); only the top `m_fKeptPercentage` % proceed — percentile
  rejection. The best-quality frame becomes the registration reference.
- **FWHM as reported metric**: `m_fFWHM` = mean of star `m_fMeanRadius·2.35/1.5`
  over all stars (`RegisterEngine.h:65-70`) — a plain mean, not robust, but DSS
  only displays it.
- Background for moments: local histogram 50% quantile per sub-rectangle, cached across
  threshold iterations (`RegisterCore.cpp:286-330`); hot-pixel guard and the 1.3:1
  perpendicular-diameter speckle test documented at `RegisterCore.cpp:253-285`.

**Cost.** Moments on central row/column + 36-ray march of ~2·radius steps — moderate;
no linear algebra. The 36-ray march is the most expensive part and is only needed for
eccentricity/axes, not for size.

### 2.4 nightlight — minimal HFR + plausibility gate (Go)

`findstars.go`:
- Threshold `location + scale·starSig` (robust location/scale from elsewhere); candidates
  are bright pixels with a 1-row overlap guard (`findBrightPixels`, :105-129); bad pixels
  rejected vs 1.5-radius local median (sigma from a 1% random sample, :134-169);
  descending-mass overlap filter with a 256-px bin grid (grid-accelerated N² guard,
  :209-271).
- **COM refinement**: iterate `x += Σx·v/Σv` over a ±radius square with
  `v = max(0, data − (location + 0.5·scale·starSig))` until shift² < 1e-4, ≤10 rounds
  (`shiftToCenterOfMass`, :274-322).
- **HFR** (`calcAndFilterHalfFluxRadius`, :327-396): over a circular mask radius `radius`:
  `hfr = Σ(dist·max(0, v − location))/Σ max(0, v − location)`; **sanity**: `hfr > radius`
  → drop; **plausibility**: inner mean brightness must exceed outer by factor
  `starInOut`: `innerMass·n_outer > starInOut·outerMass·n_inner` (:382) — a cheap
  contrast gate that kills noise blobs and gradient ridges. Returns `avgHFR` = mean over
  survivors.
- **Frame quality / reference selection**: `score = len(Stars)/HFR`
  (`refframe.go:212-219`, mode `%starsHFR`) — same family as ASTAP's `n/HFD²` but
  linear in HFR. Per-frame stats exported as CSV (`exportstats.go:97-106`).

**Cost.** The cheapest correct implementation in the corpus (single flat-array pass,
circular mask, no interpolation). Ideal template for a NumPy vectorized port.

### 2.5 astra_lite — the "common star image" aggregate (Rust)

`stars.rs` — unique and worth stealing for the GUI report:
- Threshold from a *horizontal-gradient median estimator*: per 32-px chunk,
  `diff = median5(left edge) + median5(right edge) − 2·median3(center)`; threshold
  `k·0.5·√median(diff²)` with k = 30/15/9 by sensitivity (`calc_threshold_for_stars_detection`,
  :112-153) — a gradient-based noise scale that is star-field independent.
- Extrema detection on median9-filtered rows with 3+4-neighborhood medians (:155-246);
  auto-retighten threshold ×1.5 while > 10·max_stars extrema (:248-276).
- Per-star: flood fill from the peak at `border = bg + (max−bg+1)/3` (≈⅓ amplitude,
  :350); bg = median of the 65×65 box (:338-347); normalized COM over the filled set
  (:352-399); **overexposure test**: >¼ of pixels along the central row AND column within
  10% of the max range → plateau → overexposed (:511-555); shape gate: real perimeter
  < 3× circle perimeter of equal area (:491-509); non-overexposed stars with area >
  2× median area are dropped (:470-482).
- **CommonStarsImage** (:557-645): resample each non-overexposed star (preferring
  stars near image center, ~100 of them) into one supersampled (k×, k=4) canvas at
  normalized peak, take the **per-pixel median across stars** → one aggregate PSF.
  Then from that single image: `HFD = 2·(Σ d·v/Σv)/k` (mean-distance, :655-685);
  `FWHM = 2·√(area≥halfmax/π)/k` (:687-699); `ovality = (max−min width over 32
  angles at half-max)/k` (:701-748); FWHM→arcsec via `2·atan(FWHM/2·pixsize/focal)`
  (:750-764). One aggregate → all size metrics, with outlier stars removed by the
  median itself.
- **Frame gates** (`quality.rs` + `frame_processing.rs:558-565`): optional hard limits
  `fwhm < max_fwhm` (default 5 px) and `ovality < max_ovality` (default 2 px) →
  include/exclude; plus CCD-temperature gate. No continuous weighting.

**Cost.** Slightly above nightlight (one resampled canvas), but delivers HFD + FWHM +
ovality + seeing-arcsec from one pass, and the median-of-stars construction suppresses
both noise and the one diffracted satellite trail.

### 2.6 OpenSkyStacker — detection without size (for completeness)

`stardetector.cpp`: sky background = downsample-8 → medianBlur(5) → upsample →
GaussianBlur(31) (`generateSkyBackground`, :158-171); subtract; threshold
`stdDev·coeff·1.5`, minPeak `stdDev·coeff·2` (:125-131); flood-fill connected pixels
(:212-246); FOCAS-style deblending (`adjoiningpixel.cpp:41-118`); `createStar()` gives
area, peak, total value, intensity-weighted centroid (`adjoiningpixel.cpp:120-146`).
**No FWHM/HFR at all** — size appears only as `area`. Frame scoring: none (uses triangle
matching on centroids). Lesson: centroid-only detection is sufficient for registration
but starves quality scoring — AstroStack already went further than OSS here.

### 2.7 SerStacker — planetary/lucky imaging (for completeness)

No star PSF metrics; frame quality = local-variance sharpness
(`QFrameQualityEstimation.h:13,71-79`, `compute_local_variance_map`), plus FFT/DCT
auto-correlation sharpness routines (`core/improc/generic/c_fft_auto_correlation_routine.*`).
Relevant only if AstroStack ever ingests SER planetary video; ignore for DSO.

### 2.8 PixInsight (web gap-fill; no local source)

- **StarDetector**: parameters `sensitivity`, `growth` (how far the structure trace
  grows to delimit the source — increase for robustness to nearby structures), "min
  structure size" (px², for badly tracked/unfocused/low-SNR frames), hot-pixel removal
  = radius of a pre-detection median filter, saturation threshold excludes saturated
  stars, noise-reduction convolution for very low SNR. Sources: [PCL StarDetection
  thread](https://pixinsight.com/forum/index.php?threads/pcl-stardetection.16870),
  [StarDetector optimal parameters](https://pixinsight.com/forum/index.php?threads/stardetector-optimal-parameters-for-linear-and-nonlinear.24974).
- **PSF Flux** (ImageWeighting doc): hybrid PSF/aperture photometry — sum of
  `(pixel − fitted local background)` over an elliptical region defined at the
  **one-tenth-maximum (FWTM)** isophote of the fitted PSF; fitted amplitude not used.
  Region grows from the detected structure until the *median inside stabilizes*
  (adaptive sampling region). Mean PSF flux uses elliptical area rather than pixel
  counts for undersampled images. Source: [New Image Weighting Algorithms in
  PixInsight](https://pixinsight.com/doc/docs/ImageWeighting/ImageWeighting.html).
- **PSF Signal Weight (SubframeSelector default family)**: ∝
  `(Σ PSFflux)·(Σ meanPSFflux)/(noise·M*)` — total signal × signal concentration,
  normalized on synthetic Moffat β=4/FWHM=5 px fields; **PSF SNR** drops the
  concentration term; plain **SNRWeight** (scale/noise, bilateral robust SD) is
  IVW-compatible but gradient-sensitive (documented airplane-trail failure). Flux
  outliers rejected via Robust Chauvenet (Maples et al. 2018).
- The FWTM (1/10-max) aperture choice and "grow until median stabilizes" are the two
  ideas AstroStack can lift directly into its own measurement loop.

---

## 3. Robustness cross-comparison

| Concern | Siril (fit) | ASTAP (HFD) | DSS (moments) | nightlight (HFR) | astra_lite (aggregate) |
|---|---|---|---|---|---|
| **Sub-pixel accuracy** | fit-level (<0.01 px on clean stars); seeds via half-max crossings + 2nd-deriv zero crossings | bilinear 4-pixel sampling at COG + optional 5× oversampling (photometry path) | 1D row/col COM; rays stepped 0.1 px with bilinear | iterative COM to 1e-4 px²; HFR on integer pixels (no interpolation) | resampled canvas at 1/k px (k=4) |
| **Saturation** | explicit: plateau walk, skip RMSE test, keep star for alignment; A init known-bad | implicit: inflated HFD → frame rejected via >30/35/90 bounds | none explicit (plateau distorts σ both ways) | none explicit (plausibility gate partially saves) | explicit plateau detector (row+col, >¼ pixels within 10% of max) |
| **Crowded field** | connected-region walk above half-max excludes neighbors in the box; box from detector | boxed-loop shrinks rs until ≥2/9 pixels illuminated; abort if cluster | overlap guard: stars closer than `Σradius·2.35/1.5` rejected; 8-dir maxΔradii in circularity | descending-mass overlap filter with bin grid | flood fill + "2× median area" drop; overexposed kept |
| **Background gradient** | B is a free fit parameter (per-star, excellent) | annulus median bg (rs..rs+3) recomputed per star; 3σ threshold on top | local histogram-quantile bg per sub-rect, cached | global `location` (robust) + inner/outer brightness gate | per-star median bg of 65×65 box |
| **Heavy tails (Moffat wings)** | none (fit absorbs) | HFD_gc aperture-sensitive (§1.1c); half-max FWHM immune | 1D moments immune by construction | mean-distance HFR, aperture-cut by `radius` | mean-distance HFD on normalized median PSF |
| **Failure modes handled** | divergence→typed errors (PSF_ERR_*, `PSF.h:44-52`) | no-star/hot-pixel/cluster aborts → 999 | roundness gate, overlap guard | hfr>radius drop, starInOut gate | auto-threshold retighten, wrong-cnt cap |

Key robustness facts to internalize:
1. **Every serious implementation subtracts a *local* background per star** before any
   size math (fit B, annulus median, box median). A global sky level poisons HFD
   measurements on gradient fields.
2. **The half-max pixel count (`2·√(area/π)`) is the most wing- and outlier-robust size**
   and needs no model — but it quantizes at small FWHM (a 2-px star gives area ∈ {1..4},
   FWHM ∈ {1.13, 1.60, 1.96, 2.26}); ASTAP floors it at 0.8 and astra_lite mitigates
   with the k× supersampled aggregate image.
3. **Mean-distance HFD needs an aperture cut and a −6.4% (Gaussian) correction** to be
   compared against FWHM; without the cut it under-reads Moffat β=2.5 badly.
4. **Saturation must exclude the star from size aggregates but keep it for counting
   and registration** (Siril is the only one doing this cleanly).

---

## 4. How stackers turn size + count into frame selection

Three selection models exist in the wild (frames can mix them):

| Model | Who | Formula | Rejects via |
|---|---|---|---|
| **Continuous weight** | Siril stacking | `w = 1/wFWHM²` (`median_and_mean.c:1176`), wFWHM = FWHM·(3−2·match_ratio) | never drops, down-weights |
| | PixInsight | `PSFSW ∝ (Σflux·Σmeanflux)/(noise·M*)` | down-weights (or sort+drop%) |
| | AstroStack (current) | `w = n_stars·exp(−((FWHM−2.5)/2.5)²)·sigmoid(SNR)` center-crop (`fits_stack.py:1930-2010`) | down-weights + percentile zeroing |
| **Statistical outlier** | ASTAP | `quality = n/HFD²`; drop if `mean−q > sd_factor·SD`, sd_factor from % via inverse_erf (`unit_stack.pas:1631-1732`) | drops worst tail |
| | Siril seq | percentile (`-filter-fwhm 25%`) or iterative k-σ (`sequence_filtering.c:368-470`) | drops worst tail |
| **Hard threshold** | astra_lite | `FWHM < 5`, `ovality < 2`, CCD temp ±1 °C | binary gate |
| | ASTAP | HFD > 90 → unchecked; hfd_min floor 0.8 px | binary gate |
| **Reference-only** | DSS | sort by circularity-score, keep top `kept%`; best = registration ref (`StackingEngine.cpp:804-828`) | drops tail |
| | nightlight | ref frame argmax `n_stars/HFR` (`refframe.go:218`) | seeds registration |
| | ASTAP | best ref argmax `n/HFD²` (`unit_stack.pas:13158-13213`) | seeds registration |

Cross-cutting observations for AstroStack:
- **Count and size combine multiplicatively, never additively**: `n/HFD²` (ASTAP),
  `n/HFR` (nightlight), `n·fwhm_score` (AstroStack), `Σflux·Σmeanflux` (PI). Count
  measures information volume; size measures per-star information *quality*.
- **Registration outcome belongs inside the size metric** (Siril wFWHM): a frame whose
  stars fail to match is effectively blurrier *for the stack*.
- **Percentile/k-σ rejection beats absolute thresholds** because absolute FWHM is
  instrument- and focus-dependent; the frame population carries the scale. DSS's
  `m_fKeptPercentage` and Siril's `-filter-fwhm 25%` are the same idea.
- **The best frame is not only kept — it becomes the registration reference** (DSS,
  ASTAP, nightlight all do this; AstroStack currently picks by other means).

---

## 5. Method comparison (accuracy × cost × robustness)

| Method | What you get | Accuracy (size) | Cost/star | Crowded | Saturated | Best use |
|---|---|---|---|---|---|---|
| Gaussian/Moffat NLLS fit (Siril `PSF.c`) | FWHM_xy, roundness, angle, β, flux, errors | highest; <1% bias on clean stars, sub-0.01 px | very high (LM, 20-40 it) | good (connected-region seed) | poor for flux, kept for position | GUI single-star report, deconvolution seeds, plate-solve refinement |
| HFD gravity-center, circular, bilinear (ASTAP `astap_main.pas`, nightlight) | HFD(+6.4% Gauss bias), flux, SNR | good (±2-5% typical, aperture- and bg-sensitive) | low (~600 px) | good (boxed shrink / overlap filter) | implicit-only | **per-frame quality scoring, registration seeding** |
| Half-max pixel count `2√(area/π)` (ASTAP `star_fwhm`, astra_lite) | FWHM estimate | coarse below 2 px, unbiased above | lowest | fine | plateau inflates area | aggregate star image (GUI report) |
| 1D second moments central row/col (DSS) | σ_x, σ_y → FWHM·2.35/1.5, roundness gate | moderate (noise-sensitive σ) | lowest | weak (row can hit neighbor) | biases σ down | hot-pixel-safe pre-filter, cheap roundness |
| Common-star-image median aggregate (astra_lite) | one PSF: HFD+FWHM+ovality+arcsec | excellent *frame-level* statistic | low (n·k² canvas) | median removes outliers | excluded before averaging | **GUI size report, focus trend, per-frame quality** |
| Local-variance / autocorrelation (SerStacker, ASTAP `unit_image_sharpness`) | sharpness scalar | n/a (not PSF) | lowest | n/a | n/a | starless frames (Moon/Sun/planetary) |

---

## 6. Concrete recommendations for AstroStack (dual-purpose)

### (a) One star-size implementation for per-frame quality (stacking)

**R1 — Adopt HFR as the single measured size core.** Port the ASTAP/nightlight
gravity-center HFD into a pure NumPy function (doctrine §3: xp-compatible, no I/O),
vectorized over all stars of one frame in one pass:

```
# per star, over a fixed circular window of radius R (from detection, e.g. R = 3·hfr_est):
v   = clip(patch − bg_local, 0, None)          # bg_local = per-star annulus/box median
hfr = Σ(dist·v)/Σ(v)                           # dist = precomputed radial distance map
keep = (hfr ≤ R) and (Σv_inner·n_outer > starInOut·Σv_outer·n_inner)   # nightlight:382
fwhm_est = hfr·2.5066/2.3548·2/2 ...           # document: HFD_gc = 1.0645·FWHM (Gaussian)
```

Cost class: ~O(π·R²) per star, no solver — 2 orders below the current PSF-fit path
(`quality/psf.py` LM/scipy curve_fit per star), which is why `--weight auto` can then
afford *full-frame* scoring instead of a center crop.
**Saturation rule (Siril-style):** exclude plateau stars (`astra_lite` test: >¼ of the
central row+column within 10% of max−bg) from the HFR median, keep them in the count and
in registration; report `n_saturated` separately. Cap HFR by the window radius
(nightlight:357) as the implausibility guard.

**R2 — Replace the weight formula with the Siril/ASTAP family.** Current
`n_stars·exp(−((FWHM−2.5)/2.5)²)·sigmoid(SNR)` (`fits_stack.py:1924,1989`; `quality/quality_score.py:39-58`)
has two defects: the hard-coded `ideal_fwhm = 2.5` breaks on any instrument that does not
sample at ~2.5 px (absolute weights collapse; ranking survives only by accident of
monotonicity), and `fwhm_score → 0` for coarse-sampled undersampled stacks where DSS-style
measures still rank fine. Replace with
`w = n_stars_usable · snr_score / (hfr_median²)` — Siril's 1/wFWHM² point-source-SNR
weighting with ASTAP's count term; keep AstroStack's existing median + MAD clamp +
percentile-zeroing normalization (that part is already *better* than Siril's raw
proportional weights). Keep/replace decision: **keep the frame-level machinery, replace
the per-star size estimator and the score formula.**

**R3 — Rejection policy: percentile + MAD, not fixed thresholds.** Expose
`--filter-fwhm` accepting either an absolute value (Siril `seq_filter_fwhm`) or `NN%`
(percentile of the run's own distribution — `sequence_filtering.c:368-408`); the
percentile default (e.g. keep best 90%) is what makes the feature instrument-agnostic.
AstroStack `cli.py:618-619` already has min/max — add the `%` mode. `stacking/pipeline.py:45`
`quality_threshold = 30` against a neutral default score of 50 currently rejects nothing
by default — make that explicit (documented "no rejection unless quality data provided")
or switch it to the percentile form.

**R4 — Feed the same numbers into registration seeding.** (i) ASTAP picks the *reference
frame* by max `n/HFD²` (`unit_stack.pas:13158-13213`) — AstroStack should do the same
instead of frame 0. (ii) Port Siril's **wFWHM** coupling: after triangle matching,
`wFWHM = FWHM·(3 − 2·inliers/fitted)` per frame (`global.c:504-506`); frames with poor
match ratios get large wFWHM → down-weighted in the stack (R2) and filtered (R3) with
*zero extra measurement passes* — the data already exists in the registration result.
(iii) The fixed 13×13 COM window in `registration/star_alignment.py:147-170` is already
equivalent to Siril's `MIN_HALF_RADIUS` seeding philosophy — add the HFR read from the
same window pixels (no second read).

**R5 — Doctrine compliance fix.** `fits_stack.py:1990-1993` `_score_frame`'s
`except Exception: return 0.0` is a silent swallow (violates doctrine §5): a frame that
fails scoring must produce a logged counter + telemetry event (StackError-free, but
loud), not a quiet zero weight. Same file's docstring already claims "saturation is
excluded deliberately" — R1 adds the actual mechanism.

### (b) GUI surface (star size report alongside tilt/aberration)

**R6 — One detection pass → full report, ASTAP/Siril layout.** From the per-star table
(x, y, HFR, flux, snr, saturated, overexposed) compute exactly the two incumbent
report sets:
- *Tilt* (Siril `ccd-inspector.c:74-150`): quadrant 25%-truncated-mean HFR →
  `tilt% = 100·(worst−best)/center`; *Off-axis aberration*: inner (r ≤ 0.25R) vs outer
  (r > 0.75R) trmeans. ASTAP's 3×3 grid medians (`unit_stack.pas:1875-2100`) are the
  richer variant; AstroStack's `quality/tilt.py` + `aberration.py` should merge into
  this one pass.
- *Size report*: median HFR (+MAD), median FWHM_est, ovality (astra_lite 32-angle
  half-max widths on the common-star image — cheap and much more informative than the
  single σ-based eccentricity), star count, n_saturated, FWHM in arcsec when plate scale
  is known (`stars.rs:750-764`).
- **Build the astra_lite "common star image"** (median of ~100 brightest unsaturated
  stars resampled 4×): one picture + HFD/FWHM/ovality readout for the report tab. This
  is the single highest-value GUI artifact in the corpus for the effort.

**R7 — Delete `quality/tilt.py:_estimate_fwhm`** (`tilt.py:40-51`): `2.355·std(patch)`
is not a PSF width — the patch std includes wings, noise, and neighbors; it silently
scales with aperture size and would corrupt any tilt percentile built on it. Replace
with the R1 HFR core.

### (c) Keep/replace decision for existing faint_detection PSF work

**R8 — Keep `faint_detection.py` as the detection path; do not extend it into sizing.**
The SExtractor mesh background + PSF-matched filter + BH-FDR trio is doctrinally clean
(pure, referenced, tested) and is the right tool for *recovering suppressed faint stars*
— but the project's own INDEX records `psf_fdr` as "measured no-benefit vs legacy" for
current data; that is a *detection-usage* verdict, not an argument against the module.
Its `psf_matched_significance`/`default_psf_kernel` machinery remains the correct
seeding substrate if/when faint-star recovery is re-enabled; note the kernel
(`sigma=1.0`, `radius=4`, `faint_detection.py:238-249`) must track the *measured* HFR
from R1 rather than a hard-coded σ=1 when it is used for matched filtering.

**R9 — Keep `quality/psf.py` (Moffat/Gaussian fits) for the GUI and deconvolution;
stop using it in hot loops.** The formulas are correct (`compute_fwhm_moffat`,
`psf.py:65-70`); the fit is the only tool here that yields β, roundness, angle and
uncertainties — exactly what a single-star inspector needs (Siril parity). But LM per
star over 50 stars/frame is the wrong cost class for per-frame scoring (R2) — gate it
behind the GUI. Unify the Gaussian parameterization: `psf.py:48-63` uses
`exp(−(r/σ)²)` (FWHM = 1.665σ) while the registration GPU kernels use the
`exp(−r²/(2σ²))` convention (FWHM = 2.355σ) — one wrong cross-read breaks parity
tests; document both in one place (docstring = parity contract, doctrine §6).

**R10 — Do not port Siril's full NLLS into the stack path.** Nothing in the corpus
uses per-star PSF fitting for frame *scoring* — Siril computes fits only during
registration on ≤ a few hundred selected stars, and its stacking weights consume the
already-aggregated numbers. AstroStack should mirror that split: fit where few stars ×
high value (GUI, deconv, plate-solve refinement); moments/HFR where many stars × cheap
(frame quality).

### Test plan sketch (for the eventual research card)

- Golden vectors: synthetic Gaussian σ=2 and Moffat (α=2, β=2.5, 2.5) stars on
  gradient bg: assert HFD_gc ≈ {2.5066σ, 1.000α} ± aperture correction, FWHM_est within
  5% after correction, saturated plateau excluded, crowded double at 1.5·FWHM separated
  by the boxed shrink.
- Parity: CPU/GPU HFR identical ≤1e-6 (doctrine §2) — the reduction is a masked
  weighted mean, trivially parity-gated.
- Regression gate: M45 5-frame set (`AGENTS.md`): weight ordering must match a
  hand-ranked order; reject-frame percentile mode must be a no-op at 100%.

---

## 7. Source index (file:line quick reference)

| Topic | Ref |
|---|---|
| Siril fit constants/tolerances | `siril/src/algos/PSF.c:39-45`; β bound `PSF.h:10`; `_2_SQRT_2_LOG2` `PSF.h:12` |
| Siril half-max seeding + inertia SVD | `PSF.c:104-329` (init), `:297-320` (moments→FWHM) |
| Siril Gaussian/Moffat models + Jacobians | `PSF.c:352-433`, `:436-530` |
| Siril FWHM_from_s conversions | `PSF.c:77-101` |
| Siril saturation walk | `star_finder.c:339-415`; width seeds `:420-470` |
| Siril star validation gates | `star_finder.c:100-131` (roundness, FWHM-too-large, RMSE/A, β floor) |
| Siril wFWHM formula | `registration/global.c:504-506`; `3stars.c:274` |
| Siril 1/wFWHM² weighting | `stacking/median_and_mean.c:1158-1176` |
| Siril percentile/k-σ frame filter | `core/sequence_filtering.c:57-90`, `:368-470` |
| Siril tilt + aberration trmeans | `algos/ccd-inspector.c:74-150` |
| ASTAP HFD proc (auto-center, boxed, histogram, subpixel) | `astap_main.pas:16900-17360` (boxed `:17095-17136`, drop-off `:17151-17180`, HFD sum `:17185-17201`, notes `:17276-17332`) |
| ASTAP star_fwhm pixel count + SNR | `astap_main.pas:17206-17263` |
| ASTAP per-frame analyse + median | `unit_stack.pas:1734-1848` |
| ASTAP quality formula | `unit_stack.pas:2438` |
| ASTAP outlier removal + inverse_erf | `unit_stack.pas:1631-1732` |
| ASTAP best-ref by n/HFD² | `unit_stack.pas:13158-13213` |
| ASTAP 3×3 grid medians (tilt/aberr) | `unit_stack.pas:1875-2100`; report `unit_inspector_plot.pas:449-488` |
| ASTAP sharpness (starless) | `unit_image_sharpness.pas:33-53` |
| DSS centroid + σ radius | `RegisterCore.cpp:40-116` |
| DSS 36-ray shape/eccentricity | `RegisterCore.cpp:128-227` |
| DSS circularity formula | `RegisterCore.cpp:524` (comment `:517-523`) |
| DSS quality score (weights table) | `RegisterEngine.cpp:86-112` |
| DSS FWHM display + RadiusFactor | `RegisterEngine.h:15,62-70` |
| DSS quality sort + kept% | `StackingEngine.cpp:804-828` |
| nightlight HFR + plausibility | `internal/star/findstars.go:327-396` |
| nightlight COM iteration | `findstars.go:274-322` |
| nightlight ref score n/HFR | `internal/ops/ref/refframe.go:212-219` |
| astra_lite threshold + detection | `src/image/stars.rs:112-276` |
| astra_lite flood fill + overexposure | `stars.rs:315-555` |
| astra_lite common-star image + HFD/FWHM/ovality | `stars.rs:557-764` |
| astra_lite frame gates | `src/options/quality.rs:12-48`; `src/core/frame_processing.rs:558-565` |
| OpenSkyStacker detection | `libstacker/src/stardetector.cpp:108-246`; `adjoiningpixel.cpp:120-146` |
| SerStacker local-variance quality | `apps/SerImager/src/camera/QFrameQualityEstimation.h` |
| AstroStack current weight auto | `src/astrostack/fits_stack.py:1924-2001` (silent `except Exception: return 0.0` at `:1990-1993`) |
| AstroStack PSF fits + conversions | `src/astrostack/quality/psf.py:30-82` |
| AstroStack profile FWHM | `src/astrostack/quality/fwhm.py:13-129` |
| AstroStack score components | `src/astrostack/quality/quality_score.py:39-110` |
| AstroStack detection + fixed COM window | `src/astrostack/registration/star_alignment.py:47-180` (`:147-170` COM) |
| AstroStack tilt FWHM (to delete) | `src/astrostack/quality/tilt.py:40-51` |
| AstroStack threshold rejection | `src/astrostack/stacking/pipeline.py:45,150-162` |
| AstroStack FWHM CLI filters | `src/astrostack/cli.py:618-619` |
| PixInsight ImageWeighting / StarDetector | [pixinsight.com/doc ImageWeighting](https://pixinsight.com/doc/docs/ImageWeighting/ImageWeighting.html); [PCL StarDetection](https://pixinsight.com/forum/index.php?threads/pcl-stardetection.16870) |
| Moffat β values | Trujillo et al. 2001 (β≈2.5); Fusco et al. 2020 (β>4 turbulence); Saglia et al. 1993 (≈3.0) |
| HFD references (ASTAP cites) | Miyashita astro-limovie; lost-infinity.com part 6; CCDWare ITS paper p.10 |
