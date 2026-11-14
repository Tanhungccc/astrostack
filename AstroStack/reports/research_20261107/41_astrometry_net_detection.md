# Digest 41 — astrometry.net star detection (simplexy) + blind solver + annotation

- Date: 2026-11-07 · Status: complete (research only, no src/ changes)
- DUAL-PURPOSE FRAME (user directive): every algorithm evaluated for (A) the stacking
  pipeline — detection seeding for registration, frame quality — AND (B) the analysis
  GUI — annotation display, solve quality reporting.
- Sources READ AS CODE (branch `main`, dstndndstn/astrometry.net, tree verified via
  GitHub API 2026-11-07; local copies under `reports/research_20261107/_src/astrometry_net/`):
  `util/simplexy.c`, `include/astrometry/simplexy.h`, `util/dsmooth.{c,inc}`,
  `util/dsigma.inc`, `util/dmedsmooth.c`, `util/dobjects.c` (dmask), `util/dfind2.c`,
  `util/dpeaks.c`, `util/dallpeaks.{c,inc}`, `util/dcen3x3.c`, `util/dselip.c`,
  `util/image2xy.c`, `solver/solver.c`, `include/astrometry/solver.h`,
  `solver/verify.c`, `solver/tweak2.c`, `solver/onefield.c`, `solver/engine.c`,
  `solver/quad-builder.c`, `solver/hpquads.c`, `solver/build-index.c`,
  `include/astrometry/index.h`, `plot/plotannotations.c`, `plot/plotgrid.c`,
  `plot/plotxy.c`.
- Prior coverage (do not redo): digest 42 (HFR/HFD/FWHM/Moffat sizing + frame-quality
  aggregation), digest 34 / card 34 (ASTAP-style plate solving), `faint_detection.py`
  docstrings (SExtractor mesh + matched filter + BH-FDR).
- Integration targets skimmed before writing: `src/astrostack/plate_solve.py`,
  `src/astrostack/annotation.py`, `src/astrostack/faint_detection.py`,
  `src/astrostack/detection/source_extraction.py`.

Note on repo history: the task brief mentions `util/blind.c` — in the current tree the
blind solver lives in `solver/solver.c` (+ the `onefield.c`/`engine.c` drivers). There
is **no `fitpsf` in the modern tree** (it lived in the old sdss/ branch): see §4 —
astrometry.net deliberately does NOT fit PSFs during detection.

---

## 1. simplexy — the detection core (`util/simplexy.c`)

Pipeline (docstring `simplexy.c:22-52`, code `simplexy_run` `simplexy.c:174-492`):

```
1. background   : bg(x,y) = grid-median-filtered image (dmedsmooth, halfbox=100)
                  bgsub = image − bg                        [simplexy.c:227-242]
2. smooth       : smoothed = dsmooth2(bgsub, sigma=dpsf)    [simplexy.c:278-296]
3. noise        : sigma = dsigma(image, sp=5)               [simplexy.c:305-314]
4. threshold    : limit = (sigma / (2·sqrt(pi)·dpsf)) · plim
                  (+ globalbg if set)                       [simplexy.c:316-328]
5. mask         : dmask — flag pixels > limit, paint a box
                  of half-size 3·dpsf around each           [simplexy.c:331-335, dobjects.c:27-70]
6. blobs        : dfind2_u8 — 8-connected components of mask [simplexy.c:356-360]
7. peaks        : dallpeaks — per-blob cutout, re-smooth by dpsf,
                  3x3 local maxima, saddle deblend, dlim dedup,
                  dcen3x3 centroid                          [simplexy.c:389-401]
8. flux         : flux = bgsub[peak pixel]; background = image[peak] − flux
                  (peak-pixel value, NOT aperture flux)     [simplexy.c:413-435]
```

### 1.1 Exact constants (`include/astrometry/simplexy.h:10-20`)

| Param | Default | Meaning | File:line |
|---|---|---|---|
| `dpsf` | **1.0** | Gaussian σ (px) of the smoothing/detection kernel (σ, not FWHM) | simplexy.h:10 |
| `plim` | **8.0** | detection significance in units of *smoothed-image* σ | simplexy.h:11 |
| `dlim` | **1.0** | minimum separation (px) between kept peaks | simplexy.h:12 |
| `saddle` | **5.0** | saddle depth (in σ) required to split two peaks | simplexy.h:13 |
| `maxper` | **1000** | max peaks per object | simplexy.h:14 |
| `maxsize` | **2000** | max blob bbox dimension (bigger = extended, skipped) | simplexy.h:15 |
| `halfbox` | **100** | half-size (px) of the sliding median background box | simplexy.h:16 |
| `maxnpeaks` | **100000** | global peak cap | simplexy.h:17 |
| u8 overrides | `plim=4.0`, `saddle=2.0` | limited-dynamic-range (JPEG-ish) images | simplexy.h:19-20 |

The key noise-propagation constant (`simplexy.c:316-323`):

```
sigma_smoothed ≈ sigma_pixel / (2·sqrt(pi)·dpsf)      # ignores pixelization
limit          = sigma_smoothed · plim
# dpsf=1: limit ≈ 0.2821·sigma·8 ≈ 2.26·sigma_pixel measured on the SMOOTHED image
```

This is the whole SNR story of astrometry.net detection: one Gaussian conv, one
threshold expressed in smoothed-σ, no iterative clipping at detection time.

### 1.2 Background: `dmedsmooth` (grid median + parabola-splice interpolation)

`util/dmedsmooth.c`. NOT a per-pixel median filter — a subsampled grid:

1. Grid points every `halfbox` px (overlapping windows `±halfbox`, `dmedsmooth.c:28-55`);
   window contents are medianed by `dselip` (sort + pick k-th, `dselip.c:37-47`).
2. Full-resolution background = weighted sum of grid values with a **C¹ splice of two
   parabolas** (`dmedsmooth.c:192-231`), per axis:
   - `|dy| < 0.5`  → `k(dy) = 0.75 − dy²`   (peak 0.75 at 0, 0.5 at ±0.5)
   - `0.5 ≤ |dy| < 1.5` → `k(dy) = 0.5·(|dy|−1.5)²`  (0 at ±1.5)
   - else 0. Separable `xkernel·ykernel`; supports unequal grid spacing at edges.
3. Masked/NaN pixels are excluded from the window statistics (`dmedsmooth.c:105-124`).

Cost: one median of `(2·halfbox+5)²` px per grid point ≈ `(N/100)²` medians of ~42k px.
This is dramatically cheaper than SExtractor's mesh+bicubic (AstroStack
`faint_detection.mesh_background`) and has no per-cell mode-estimator to go wrong on
sparse cells — the trade is a blockier background, acceptable for detection seeding.

### 1.3 Noise: `dsigma` — diagonal-difference estimator (`util/dsigma.inc`)

```
sample diffs: d_k = |I(x, y) − I(x+sp, y+sp)|   on a grid of spacing dx=dy=20
              (sp=5 → the pair straddles 5 px diagonally)   [dsigma.inc:56-62]
if ndiff ≤ 10: sigma = rms(d_k)                            [dsigma.inc:65-71]
else:  Nsigma = 0.7, 0.8, 0.9, ...  (escalate until nonzero)
       k     = floor(N · erf(Nsigma/sqrt(2)))              # expected #pairs below Nsigma
       sigma = dselip(k, N, diff) / (Nsigma·sqrt(2))       # k-th sorted |diff| deconvolved
                                                            [dsigma.inc:85-103]
```

Rationale (comment `dsigma.inc:73-83`): a diagonal pair diff is ~N(0, √2·σ) when neither
pixel is on a source; sorting the diffs puts the (few) source-contaminated pairs at the
top where they barely move a low quantile. With Nσ=0.7 the estimator uses the ~52%
quantile of |diff| → robust to ~48% contamination. **This is the cheap, robust σ that
`detection/source_extraction.py:16` (`np.std(img)` over the whole image, stars included)
should be replaced by.**

### 1.4 Smoothing: `dsmooth2` (`util/dsmooth.inc`)

Separated Gaussian; `npix = 2·ceil(3·sigma)+1` (`dsmooth.inc:25`), kernel normalized to
sum 1, edge-clamped (`MAX(0,…)`, `MIN(nx-1,…)` — no zero padding). u8/i16 variants via
C template include. For dpsf=1 this is a 7×7 equivalent 1D-7 kernel.

### 1.5 Threshold mask: `dmask` (`util/dobjects.c:27-70`)

```
for each pixel > limit: paint mask[±3·dpsf box] = 1     # boxsize = 3·dpsf (dobjects.c:31)
if nothing flagged: log threshold + image max, return 0 (loud, not silent)
```

The 7×7 paint box guarantees every significant pixel is surrounded by mask so the
connected blob is big enough for a 3×3 centroid (`dobjects.c:99-101` comment).

### 1.6 Connected components: `dfind2` (`util/dfind2.c`)

Single pass, 8-connectivity (left pixel + the three pixels above, `dfind2.c:42,77-96`),
union-find with path compression (`collapsing_find_minlabel`), label relabeling at the
end. O(N) with tiny constants — this is what `skimage.measure.label` does in AstroStack;
nothing to borrow, but note **8-connectivity** (skimage default is 4 for `label` unless
`connectivity=2`).

### 1.7 Peak finding + deblending: `dpeaks` (`util/dpeaks.c`)

```
1. (optional re-smooth)                          [dpeaks.c:53-59]
2. local maxima: pixel strictly ≥ its 8 neighbors AND ≥ minpeak (minpeak = sky sigma)
                                                 [dpeaks.c:64-82]
3. sort peaks descending by value                [dpeaks.c:103-105]
4. trim, walking from the dimmest to the brightest (i = N-1 … 0):
   a. saddle test (deblend):  level = max(peak − saddle·sigma, sigma)
                              clamp: level = min(level, 0.99·peak)
                              CC of {smooth > level}; if any brighter peak j < i is in
                              the SAME component (or this peak's component is empty),
                              drop peak i.                    [dpeaks.c:152-172]
   b. proximity: drop if within dlim px of a brighter kept peak [dpeaks.c:174-180]
```

Semantics: two peaks stay split only if the saddle between them dips ≥ `saddle·σ = 5σ`
below the dimmer peak (and the level never falls below 1σ). This is a *much* simpler
deblend criterion than SExtractor's multi-threshold branching, and it is exactly the
behavior a registration seeder wants (close double = one centroid unless clearly two).

### 1.8 Centroiding: `dcen3x3` + fallbacks (`util/dcen3x3.c`, `util/dallpeaks.c`)

Per object (in `dallpeaks.inc`):
- object bbox < 3×3 or > `maxsize` → skip (`dallpeaks.inc:86-98`);
- cutout copied from the **background-subtracted** image (zeros outside the blob,
  `dallpeaks.inc:113-122`), re-smoothed with `dsmooth2(dpsf)` (`:125`);
- peaks found as above with `minpeak = sigma` (`dallpeaks.inc:126-127`);
- centroid of each peak, in priority order (`dallpeaks.inc:147-188`):
  1. `dcen3x3` on the 3×3 smoothed neighborhood,
  2. `dcen3x3` on a 5×5 stride-2 sample (result ×2),
  3. `max_gaussian` — gradient ascent on the Gaussian-weighted image
     (`dallpeaks.c:36-119`: step 0.1 px, step /10 each round until ≤ 0.002, window
     ±6σ). *The only "PSF fit" in detection — a Gaussian-weighted peak refinement.*

`dcen3x3` itself (`dcen3x3.c:82-128`): for each of 3 rows and 3 columns, fit a 1D
quadratic through the 3 values and take its vertex (`dcen3b`, `dcen3x3.c:60-78`:
`x* = −b/2a` with `a = (f2 − 2f1 + f0)/2`, `b = f1 − a − f0`); the 6 vertex traces form
two lines `x = (y−1)·mx + bx`, `y = (x−1)·my + by`, intersected analytically
(`dcen3x3.c:104-115`). Result rejected outside [0,2]. Accuracy ≈ 0.05–0.3 px — plenty
for a blind solver, NOT for photometry/quality (use the PSF fit of digest 42 there).

### 1.9 Driver: `image2xy` (`util/image2xy.c`)

- Optional rebin: Gaussian smooth σ=S then S×S block average (`image2xy.c:25-41`).
- **Retry ladder** (`image2xy.c:76-97`): if 0 peaks found and allowed, downsample ×2
  and retry (up to `downsample_as_required` times) — a principled response to
  badly-underampled data.
- Output coordinates rescaled: `x_out = (x + 0.5)·S + 0.5` (`image2xy.c:99-106`).
- Only x, y, flux (peak), background come out. No size, no shape — those are measured
  later, if at all (see §4).

## 2. The blind solver (`solver/solver.c`)

### 2.1 Field quads and the code frame

Stars are sorted by brightness (the field list order); quads are built incrementally:
each new star becomes B (diagonal) then C/D (`solver_run`, `solver.c:898-1034`), with a
hard cap of **1000 field objects** (`solver.c:791-794`). For each (A,B) pair a cached
`pquad` holds the transform into the **code frame** (`check_scale`, `solver.c:560-572`):

```
s²  = |B−A|² (px²)                       # gate: minminAB2 ≤ s² ≤ maxmaxAB2
costheta = (dy + dx)/s²                  # 45° rotation baked in
sintheta = (dy − dx)/s²
# => in code coords A=(0,0), B=(1,0), and AB is the DIAGONAL of the unit square,
#    midpoint (0.5, 0.5)
```

C,D candidates must lie in the circle centered (0.5,0.5), radius 1/√2
(`check_inbox`, `solver.c:574-606`):

```
r = x² − x + y² − y ≤ codetol·(√2 + codetol)     # codetol = 0.01 default
```

(the un-toleranced form `≤ 0` is derived in `quad-builder.c:88-93`). The 4D code is
`[cx, cy, dx, dy]` = code coords of C and D; both parities are tried
(`try_all_codes`, `solver.c:1050-1093`, flip = `1 − code`), plus permutations of C,D
(`try_permutations`, `solver.c:1151-1274`) pruned by `cx ≤ dx` and `mean(x) ≤ 0.5`
margins when the index was built with that canonicalization (`solver.c:1206-1238`,
margin `1.5·codetol`, `solver.c:815-818`).

Scale gates before any tree lookup (`solver.c:825-827`, `resolve_matches`
`solver.c:1318-1343`):

```
abscale = d²sky(A,B) / d²px(A,B)  ∈ [funits_lower·(1−codetol), funits_upper·(1+codetol)]²
then fit_tan_wcs(quad) → arcsec/px must be inside [funits_lower, funits_upper]
```

A matching index quad (kdtree radius search on the 4D code, tol² = codetol², `solver.c:1255-1256`) yields a TAN WCS from the 4 star pairs alone (`fit_tan_wcs`, `solver.c:1329`).

### 2.2 Index files (what's inside, how built)

An index = 3 FITS-backed structures (`util/index.c`, `include/astrometry/index.h`):
- `starkd` — kdtree of catalog stars (healpix-partitioned), with per-star **jitter**
  (`DEFAULT_INDEX_JITTER = 1.0 arcsec`, `index.h:21`);
- `quadfile` — quads as star indices (dimquad=4 default);
- `codekd` — kdtree over the 4D codes.

Build parameters (`build_index_defaults`, `build-index.c:720-737`): `sweeps=10` (stars
per healpix cell used), `passes=16`, star **reuse quota** `Nreuse=8` quads per star,
loosened pass-by-pass up to `Nloosen=20` for star-poor cells (`hpquads.c:529-583`),
`dimquads=4`. Catalogs: USNO-B/Tycho-2/UCAC/2MASS/Gaia depending on index (the
`catalog.c` layer is catalog-agnostic).

**Verdict for AstroStack: skip index machinery entirely** — AstroStack queries Gaia DR3
per field (`plate_solve.py` docstring), so the precomputed code index buys nothing at
single-field scale. What IS worth taking is the *matching geometry* (code frame +
circle test) as a cheap triangle filter — see §5.2.

### 2.3 Verification: the log-odds (Bayes factor) match score (`solver/verify.c`)

This is the intellectual core of astrometry.net and the single most borrowable idea.
After a WCS hypothesis exists (from one quad), EVERY field star is scored:

```
per-star positional variance (distance-from-quad "gamma" growth):
    sigma²(R) = verify_pix² · (1 + R²/Rquad²)         # verify.c:104-106
combined with catalog error (set by caller, solver.c:1394-1395):
    sigma²  ←  sigma² + (index_jitter/scale)²          # index jitter in px

walk field stars in brightness order (testperm), maintaining mu = #matched so far:
    logbg = log(1 / A_eff)                             # uniform background density
                                                          (A_eff = W·H reduced by RoR)
    logd  = log(distractors + (1−distractors)·mu/NR) + logbg
                                                          # distractor density
                                                          (verify.c:158-160, 517-539)
    NN ref star within 5·sigma  (kdtree, sig2·25)      # verify.c:545
    logfg = log((1−distractors)/(2π·sigma²·NR)) − d²/(2·sigma²)
                                                          # Gaussian foreground peak
                                                          (verify.c:556-563)
    logfg = max(logfg, logd)                            # a star is never worth less
                                                          than "distractor" (569-573)
    logodds += logfg − logd
    conflicts (two field stars claim one ref star): keep the better, recount the
    other as distractor + adjust intermediate distractors (576-630)

bail out as soon as logodds < logodds_bail = log(1e-100)   # solver.h:36
stop looking when logodds > logratio_stoplooking
```

Speed/quality machinery around the walk (`verify_apply_ror`, `verify.c:279-446`):
- **Radius of relevance** (`verify.c:274-277`): `ror² = Rquad² · max(1, A_eff·(1−d)/(4π·NR·sigma²) − 1)`
  — stars and catalog entries outside it are dropped before scoring (they can't
  contribute information);
- **uniformize**: field stars binned (`verify_get_uniformize_scale`) so clumps don't
  dominate the walk; **dedup** at 1σ (`verify_deduplicate_field_stars`, `verify.c:201-217`).
Defaults (`include/astrometry/solver.h:30-36`, `engine.c:669-673`):

| Knob | Default | Meaning |
|---|---|---|
| `verify_pix` | 1.0 px | detection positional noise (ANPOSERR) |
| `codetol` | 0.01 | 4D code L2 tolerance |
| `distractor_ratio` | 0.25 | 25% of field stars assumed non-catalog |
| `logratio_totune` | 1e6 | log-odds to trigger tune-up |
| `logratio_tokeep/tosolve` | **1e9** | log-odds to accept a solution |
| `logratio_toprint` | 1e6 | to report |
| `logratio_bail_threshold` | 1e-100 | early abort |
| quad size fraction | min 0.1 (of smaller dim), max 1.0 (of diagonal) | solver.h:307-318 |

### 2.4 Two-step "solve then tweak" (`solver.c:1412-1430`, `solver/tweak2.c`)

1. A quad match with `1e6 ≤ logodds < 1e9` triggers an immediate **tune-up**:
   `solver_tweak2(sp, mo, order=1, NULL)` (`solver.c:1416`) — TAN-only refinement — then
   the refined SIP WCS is **re-verified from scratch** at the 1e9 threshold
   (`solver.c:1422-1429`). A solution is never accepted on the quad's word alone.
2. Final refinement `tweak2` (`tweak2.c:206-470`), per order `1 → tweak_aborder`
   (engine default 2, `engine.c:669-670`; struct default 3, `solver.h:32-33`):
   - anneal up to 100 steps: `gamma = 0.9^step`, forced 0 on the last step
     (`tweak2.c:267-287`);
   - per field star: `sigma²ᵢ = (field_jitter² + (index_jitter/scale)²)·(1 + gamma·R²/Rquad²)`
     (`tweak2.c:338-341`);
   - run `verify_star_lists_ror` → per-star odds (`tweak2.c:358-365`); weight
     `w = logistic(per-star log-odds)` = `verify_logodds_to_weight`
     (`verify.c:1535-1543`: `exp(l)/(1+exp(l))`, clamped to 1 above l=40, 0 below −700);
   - matched pairs (θ array) → weighted `fit_sip_wcs` of the current order, with the
     tangent point optionally moved to a fixed CRPIX first (`tweak2.c:457-469`);
   - the quad center for the next step = weighted mean of matches (`tweak2.c:440-450`);
   - abort if < 2 matches (`tweak2.c:427-438`).

So the final WCS is a **log-odds-weighted, annealed, per-order SIP least squares** —
outliers contribute weight ≈ 0 without any explicit rejection rule. This pattern
transplants directly onto AstroStack's affine (or future SIP) refine in
`plate_solve.py:87-107`, which currently uses unweighted LSQ over pairs within a fixed
40 px tolerance.

## 3. Annotation (`plot/`)

astrometry.net's annotation is a Cairo plotting layer (`plot/plotannotations.c`) driven
by a solved WCS; the same geometry rules AstroStack's `annotation.py` implements, with
different constants:

1. **DSOs (NGC/IC)** (`plot_ngc`, `plotannotations.c:385-459`):
   - `imscale` = arcsec/px from WCS; `imsize` = `imscale·min(W,H)/60` arcmin
     (field size along the smaller dimension, `:390-393`);
   - **size filter**: skip object if `size < imsize · ngc_fraction` with
     `ngc_fraction = 0.02` default (`plotannotations.c:424-429, 478`) — i.e. objects
     smaller than **2% of the smaller image dimension** are not drawn at all;
   - radius in px: `r_px = 0.5 · size_arcmin · 60 / imscale` (`:439`), drawn as a
     circle + label (label text stacked at the marker, collision-stacked by cairo).
2. **Bright stars** (`plot_brightstars`, `plotannotations.c:293-332`): only **named**
   stars (`:306-307`); skip if angular distance > `1.2 × field radius` (`:309-310`);
   marker + name label (`:326-330`).
3. **Constellations**: lines between member stars, labels at the centroid of member
   positions (`:257-290`); line-label offset 5.0 (`:485`).
4. **RA/Dec grid** (`plot/plotgrid.c`): lines at multiples of user-set `rastep`/`decstep`
   (`plotgrid.c:248-283`); **label anchors are found by bisection** — walk outward in
   10° steps until the grid line exits the footprint, then binary-search the exact exit
   point (`plot_grid_find_dec_label_location`, `plotgrid.c:91-150`).
5. **Field stars** (`plot/plotxy.c`): plain markers at detected x,y (radius fixed by
   `markersize`, not flux-scaled — `plotxy.c:23-33`).

Compare AstroStack `annotation.py`: fixed `LARGE_RADIUS_ARCMIN = 8` label-only rule
(annotation.py:20,175-182) vs anet's *relative* 2%-of-field rule; fixed 120-brightest
cap (annotation.py:156-164) vs anet's size-based pre-filter; `DEFAULT_SMALL_RADIUS_PX
= 10` fallback vs anet's always-computed `0.5·size/scale` radius.

## 4. What astrometry.net deliberately does NOT do

- **No PSF/shape fitting in detection.** No `fitpsf` in the modern tree; the only
  Gaussian-model step is the 6σ-window gradient ascent (`max_gaussian`,
  `dallpeaks.c:36-119`) used as a *centroid fallback*. Detection outputs are
  (x, y, peak flux, local background) — no FWHM, no HFR, no ellipticity. All "size"
  knowledge in the solver is statistical (σ growth models), not per-star measured.
  → AstroStack's split (cheap seeding detection + `quality/psf.py` Moffat fit, digest 42)
  is exactly this architecture; do not expect detection-time shapes from this codebase.
- **No aperture photometry** — flux = single bg-subtracted pixel (`simplexy.c:427-435`).
  Fine for ranking; wrong for frame quality (digest 42's aperture/PSF flux stands).
- **No star-pair hashing like ASTAP** — astrometry.net hashes *quads* (4D codes) against
  prebuilt kdtrees; ASTAP/AstroStack hash triangles at runtime. Different trade; see §5.2.
- **No saturation handling in detection** (downstream code checks later).

## 5. Integration recommendations (borrow / skip / adapt)

### 5.1 Detection quality — feeds BOTH registration seeding and GUI frame stats

Targets: `src/astrostack/detection/source_extraction.py` (toy), `faint_detection.py`
(mesh+MF+FDR — measured no-benefit vs legacy), `registration/star_alignment.py` seeder.

- **BORROW — noise estimator.** Replace `np.std(img)` (`source_extraction.py:16`) with
  the `dsigma` diagonal-difference estimator (§1.3): sample `|I(x,y) − I(x+5,y+5)|` on a
  ~20 px grid, take the `erf(0.7/√2)≈52%` quantile, divide by `0.7·√2`. Star-free,
  O(N/400), no iterations; makes every downstream `k·sigma` threshold honest.
- **BORROW — threshold arithmetic in smoothed-σ units.** After a Gaussian conv with
  σ=dpsf, threshold at `plim · sigma/(2√π·dpsf)` (§1.1) with `plim≈8` (print-worthy
  stars: 5–6; dense fields: 10). Gives the same knob meaning across images; the u8
  lesson (`plim=4` for 8-bit data, simplexy.h:19-20) maps to AstroStack's display-range
  frames.
- **BORROW — saddle deblend rule.** Peaks split only if the saddle drops ≥ 5σ below the
  dimmer peak, level floored at 1σ (§1.7). `source_extraction.py` has zero deblending;
  connected components merge close doubles into one label today. Implementation: label
  at level, check shared-component, ~10 lines with `scipy.ndimage.label`.
- **BORROW — blob gates.** Skip bbox < 3×3 (hot pixels partially survive convolution)
  and > `maxsize` (nebulae); enforce `dlim = 1` px minimum peak separation; use
  8-connectivity (`scipy.ndimage.label(..., structure=np.ones((3,3)))`).
- **ADAPT — `dmedsmooth` as the fast background path.** Grid median every ~100 px +
  parabola-splice interpolation (§1.2) is ~10× cheaper than
  `faint_detection.mesh_background` (per-cell κ-σ clipping + bicubic
  `map_coordinates`) and is enough for *detection seeding*; keep `mesh_background` for
  the analysis path where the mode estimator matters (nebula knots). If the GUI draws
  per-frame detection previews, this is the one to use.
- **SKIP — dcen3x3 as final centroid** (keep as coarse init; final centroids belong to
  the PSF fit, digest 42), **SKIP peak-pixel flux** (aperture flux instead), **SKIP
  dselip** (`np.median` on the window).

### 5.2 Plate-solve robustness — upgrade `plate_solve.py` + card 34

Current `plate_solve.py`: exhaustive rotation×center grid (4° steps, 7×7 centers) scored
by "median of the 8 smallest NN distances" (plate_solve.py:66-85) — no principled
acceptance threshold, unweighted affine refine (plate_solve.py:96-107), fixed 40 px
tolerance.

- **BORROW — log-odds verification as THE score/accept criterion** (§2.3). With a Gaia
  patch in hand, `NR` and `A_eff` are known, so the model is fully instantiable:
  `logodds = Σᵢ [logfg(θᵢ) − logd(μᵢ)]` over field stars in brightness order, with
  `distractor_ratio = 0.25` initially (or estimated as `1 − N_catalog_in_footprint/N_detected`),
  `sigma² = (σ_det² + (σ_Gaia/scale)²)·(1 + R²/Rquad²)`, bail `log(1e-100)`, accept
  `log(1e9)`. This replaces the scale-free median-NN score with one whose threshold has
  a meaning ("1:10⁹ against chance alignment"), and it is *cheap* — one NN query per
  field star. It also gives the GUI a quality number (`log-odds`, plus
  nmatch/ndistractor/nconflict counts, `verify_count_hits`) to display per solve.
- **BORROW — weighted, annealed refine** (§2.4): pairs weighted by
  `logistic(per-pair log-odds)`; two passes over the same pairs with σ grown by
  `(1 + R²/Rquad²)` then γ→0. Drop the fixed `tol_px=40` for a two-stage tolerance
  (coarse 40 px ≈ tune-up; after first refine, accept only ≤ 2–3·σ pairs — the
  "5σ NN window" of verify.c:545).
- **BORROW — quad-geometry filter for the coarse search**: the 45°-code frame +
  circle-membership test (§2.1) is an O(1) rejection of any Gaia triangle whose shape
  can't match a detected triangle before LSQ; and `quadsize_fraction = 0.1–1.0` of the
  diagonal (solver.h:307-318) says *which* triangle pairs to try first (longest
  baselines carry rotation+scale best). Concretely: sort candidate pairs by baseline,
  keep those in [0.1·min_dim, 1.0·diag].
- **BORROW — small hygiene**: cap field stars at 1000 (solver.c:791-794); combined
  positional error `σ_px² = σ_det² + (σ_cat_arcsec/scale)²` (solver.c:1394-1395) —
  at Gaia's ~0.3 mas this term is negligible, but the formula future-proofs brighter
  catalogs (Tycho 20 mas etc.).
- **SKIP — index files / code-kdtree / healpix quotas** (§2.2): single-field Gaia query
  + small N makes prebuilt indexes pure overhead. **SKIP PARITY_BOTH** (Seestar images
  don't flip) — but keep a parity flag in the API. **SKIP dimquad>4** (5-star quads
  only help catalog-poor indexes).

### 5.3 GUI annotation — upgrade `annotation.py`

- **BORROW — relative size filter**: add the anet rule "skip DSOs smaller than
  2% of min(W,H) in arcmin" (§3.1) alongside the current absolute
  `LARGE_RADIUS_ARCMIN = 8`. The relative rule is what keeps overlays readable when the
  user zooms into a 30' field vs a 3° field; the current 120-cap (annotation.py:156-164)
  then trims the remainder. Combined rule: filter → sort by mag → cap.
- **BORROW — named-only bright stars** (§3.2): annotation.py draws every catalog row in
  the footprint (annotation.py:153-165); anet draws only labeled stars. For the
  `stars.csv` layer, restrict to named/proper-name rows or a magnitude cutoff derived
  from field size, and trim to `1.2 × field radius` (drop the corner-clipping ones the
  footprint box admits).
- **ADAPT — radius from real size**: anet always uses `r_px = 0.5·size·60/imscale`
  (§3.1); annotation.py clamps to [4, 60] px (annotation.py:184-187) — keep the clamp
  (cairo circles that big are useless) but compute from actual size rather than the
  10 px default whenever size exists.
- **ADAPT — RA/Dec grid with exit-point label anchors** (§3.4): draw grid lines at
  "nice" steps (choose step so ~4–8 lines cross the field: 0.1°/0.2°/0.5°/1°/2°/5°/10°),
  and place each label where the line *exits* the image (bisection between an inside
  point and an outside point, `plotgrid.c:137-147`) — the mechanism that keeps labels
  inside the frame for arbitrary rotation.
- **SKIP — constellation lines, HD catalog, target JSON** (web-UI features; vendor data
  not vendored in AstroStack).

### 5.4 One-paragraph doctrine check

Every borrow above is a math core with a known reference and is CPU-first vectorizable
(dsigma = one fancy-indexed diff + quantile; saddle test = one `ndimage.label`; log-odds
verify = one kdtree/brute-force NN over ≤ 1000 stars + a scalar loop — pure numpy,
parity-testable against the C formulas quoted here). Parity/golden tests can pin exact
values: the C is deterministic and the constants table (§1.1, §2.3) is complete, so a
synthetic frame → expected (x, y, flux) list is a valid golden vector per doctrine rule 2.
