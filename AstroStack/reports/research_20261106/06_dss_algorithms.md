# DSS (DeepSkyStacker) Algorithm Digest — 2026-11-06

Source: shallow clone of `https://github.com/deepskystacker/DSS.git` at commit `a29427e` (2026-11-01), DSS version **6.2.2** (CurrentVersion.txt).
Path: `reports/research_20261106/_src/dss/` — read-only text analysis; nothing built or run.

## 0. License & codebase shape

- **License: BSD 3-Clause** (`LICENSE`; headers repeat it). Compatible with AstroStack (BSD/MIT) — code may be adapted with attribution.
- ~227,500 lines of C/C++ across 1,059 files (whole repo, incl. bundled qwt/vcpkg). Kernel (`DeepSkyStackerKernel/`) ≈ 37,844 cpp LOC + headers; GUI (`DeepSkyStacker/`) 26,203; CLI (`DeepSkyStackerCL/`) 962; Live 6,339; ZClass 2,178; AVX SIMD layer ≈ 6,760 LOC. No GPU code anywhere (only OpenMP + AVX2, simde fallback for ARM).

---

## 1. Registration

### 1.1 Pre-processing (per light frame)
- **Luminance bitmap**: RGB → gray luminance `GetLuminance` (RegisterEngine.cpp:661-673). Optional hot-pixel removal before it (RegisterEngine.cpp:683-684), optional 3×3/5×5 (CFA, same-color) median filter on the luminance image before star detection (RegisterEngine.cpp:703-713; Filters.cpp:260-321).
- **Background estimate** for registration: per-tile local histogram median of gray values, quantized to 8192 bins (value*32), 50th percentile (RegisterCore.cpp:286-304). Background result cached per tile across threshold iterations.

### 1.2 Star detection — `DSS::registerSubRect` (RegisterCore.cpp:255-565)
Grid of subrects `5*STARMAXSIZE` (±25 px) with 50% overlap; 3 px separator strips hand overlap; each tile processed independently.

Candidate test at every pixel ≥ `intensityThreshold = 256*detectionThreshold + backgroundLevel`:
1. **Peak test** in 8 directions (up/right/down/left + diagonals) out to `STARMAXSIZE`: reject if any neighbor is >5% brighter, or ≥2 neighbors just brighter (RegisterCore.cpp:378-412).
2. Each direction must find **2 pixels darker than 25% of center (above background)**; the distance of the 2nd darker pixel is that direction's radius; require max radius > 2 px (star not too small).
3. **Hot-pixel trap** (RegisterCore.cpp:354-369): reject if ≥7/8 neighbors darker than center−background and ≥4 much darker (<60%).
4. **Roundness**: all 8 radii must match within `deltaRadius` ∈ {0..3} (outer loop) — checked separately for orthogonals and diagonals; additional diameter-ratio ≤ 1.5 check for stars with max radius ≤ 10 (RegisterCore.cpp:425-464).
5. **Dedup/overlap**: distance to any existing star < `(r1+r2) * 2.35/1.5` (RadiusFactor) → merge/reject (RegisterCore.cpp:532-542).

Star parameters (all computed exactly):
- **Center**: intensity-weighted centroid computed per row (sum x·I / sum I) then averaged over rows; same for columns (RegisterCore.cpp:27-80).
- **Mean radius**: profile RMS along x and y through the center, `meanRadius = (σx + σy) * 1.5/2`.
- **Circularity** `m_fCircularity = (I − background) / (0.1 + maxDeltaRadii)` (maxDeltaRadii = spread of 8 radii; perfect circle → weight ×10).
- **Eccentricity / axes**: radial intensity profile sampled every 10° out to 2×radius, `r = 1.5·sqrt(Σ pos²·I / Σ I)`; major/minor axes from diameters at θ and θ+180 (RegisterCore.cpp:136-222); `eccentricity = sqrt(1 − (minor/major)²)`.
- **FWHM** = meanRadius × (2.35/1.5) (RegisterEngine.h:65-70).

### 1.3 Auto-threshold & frame scoring
- **Auto-threshold** (RegisterEngine.cpp:403-613, 743-768): iteratively halve/multiply threshold until ≥80 stars on first frame / ≥65 on later frames (comment says 50/30 in one place, code uses 80/65, Oct-2025 change). Multiplier = geometric mean of two factors `1.05 − exp(−τ·x)` with `τ = ln(0.05)/(5+N_wanted)`, x = avg(n₁,n₂) and n₁−n₂; factor clamped to [0.05, 2]; if >3× wanted stars, one extra step with `sqrt(prevThres/currThres)`; floor 0.05% threshold. First frame's result seeds the next frame's start threshold (series-consistent).
- **Quality score** (RegisterEngine.cpp:86-118): sort active stars by circularity descending; weighted average of the top **100** circularities with a 26-entry Gaussian-ish weight table (10.0×6, 9.5…1.2), then 1.0 up to 40 stars, then 0.1. **Independent of star count** (unlike old Score).

### 1.4 Star matching — `CMatchingStars` (MatchingStars.cpp)
- **Large-triangle matching** (`ComputeLargeTriangleTransformation`, :998-1138): all-pairs distances sorted descending in both sets; match distance pairs within **2.0 px** (`MAXSTARDISTANCEDELTA`); build triangles with side-ratio filter `< 0.9` (`TriangleMaxRatio`); vote every consistent (ref,tgt) star pair into a flat voting grid. Fallback: `ComputeMatchingTriangleTransformation` (:914-995) matches triangles by normalized ratio pair (fX, fY) within 0.002 tolerance.
- **Vote cut**: keep pairs ≥ votes of the 2·N_stars-th entry (min 1), sorted by votes desc.
- **Robust polynomial fit** (`ComputeSigmaClippingTransformation` :714-787 + `ComputeCoordinatesTransformation` :473-711): iteratively fit on top pairs:
  - **Bilinear**: `x' = a0 + a1·X + a2·Y + a3·X·Y` (X,Y normalized by frame W/H) — 4 unknowns, least squares via normal equations (MᵀM)⁻¹Mᵀ (BilinearParameters.cpp; MatchingStars.cpp:384-436).
  - **Bisquared** (9 terms, +X²,Y²,X²Y,XY²,X²Y²) and **Bicubic** (16 terms, +X³,Y³,…) chosen automatically: ≥40 pairs → bicubic, ≥25 → bisquared, else bilinear (:9-51).
  - **Outlier elimination**: after each fit, drop pairs whose residual > 2σ (mean residual), else > 1σ, else the single worst pair; require max residual ≤ 3 px to accept (else deactivate and refit).
  - **Corner locking** (default on): 4 image corners added as pseudo-pairs with vote 10⁷, so the fit is anchored to frame corners (uses bilinear result to map corners, :719-779).
  - **Refinement**: after acceptance, add unused pairs while max residual ≤ 2 px; stop after 3 failures.
- **Offsets/rotation extraction**: `dx = a0·W`, `dy = b0·H`; angle = atan2 of transformed (0,0)→(W,0) (BilinearParameters.cpp). Registered frame stores `m_fXOffset/m_fYOffset/m_fAngle`.
- Reference frame = best-quality frame (or user-selected); other frames must have ≥5 stars and ≥ max(30, 1/5 of ref stars) to attempt matching (StackingEngine.cpp:482-560).

---

## 2. Stacking (per-pixel across aligned frames)

All estimators run per-channel (color) or single-channel, per output pixel, over the N aligned values (zero values skipped). Non-fast methods first warp each frame into a float temp bitmap (0..255 scale), then combine in `SetScanLines` (GreyMultiBitmap.cpp:50-152, ColorMultiBitmap.cpp:50-211).

| Method (enum, DSSCommon.h:65-76) | Math | Source |
|---|---|---|
| Average `MBP_AVERAGE` / fast `MBP_FASTAVERAGE` | `mean = Σxᵢ/N`; fast path = online running mean `(old·n + x)/(n+1)` in float, with per-fraction weight for drizzle | DSSTools.h:114; avx_avg.cpp:88-156; StackingEngine.cpp:1897-1910 |
| Median `MBP_MEDIAN` | partial-select median; even N → mean of two middle | DSSTools.h:40-84 |
| Maximum `MBP_MAXIMUM` | per-channel max | avx_avg.cpp:158-223. (No *Minimum* in current enum — removed.) |
| Kappa-Sigma `MBP_SIGMACLIP` | iterate ≤5 times: clip `x∉[μ−κσ, μ+κσ]`, recompute μ,σ from survivors; final = mean of clipped set | DSSTools.h:606-672; κ default **2.0**, iters **5** (Workspace.cpp:129; TaskInfo.h:26) |
| Median Kappa-Sigma `MBP_MEDIANSIGMACLIP` | per iteration: out-of-band values **replaced by the median** (not removed); after iterations, average the result | DSSTools.h:677-721 |
| Auto-adaptive weighted avg `MBP_AUTOADAPTIVE` | Stetson 1989: iterate 5×: `σ² = Σ(xᵢ−μ)²/N`, `wᵢ = 1/(1+((xᵢ−μ)/σ)²)`, `μ ← Σwᵢxᵢ/Σwᵢ`; escape if first σ ≤ 5 → plain mean | DSSTools.h:726-832; AVX identical (avx_output.cpp:463-606) |
| Entropy average `MBP_ENTROPYAVERAGE` | see 2.1 | |

Defaults: light stacking method **Average** (auto-promoted to Fast Average), dark/flat/offset **Median**, κ=2.0, 5 iterations (Workspace.cpp:127-143).

### 2.1 Entropy average
1. **Entropy field** per frame (`CEntropyInfo`, EntropyInfo.cpp:11-181): window `lWindowSize=10` → 21×21 px squares. Per square, per channel: 16-bit histogram; Shannon entropy `H = −1/(N·ln2) · Σ_v n_v·ln(n_v/N)` bits/pixel (avx_entropy.cpp:77-130 — note: computed over *counts*, so it measures pixel-value diversity: sky = high entropy, flat/burned = low entropy).
2. Per-pixel entropy = inverse-distance-weighted blend of the square and its 1-2 neighbors (EntropyInfo.cpp:119-181).
3. Accumulate `out += color·entropy`, `coverage += entropy` (avx_avg.cpp:224-321; avx_1.cpp:134-164).
4. Final: `out / coverage` per channel — i.e. entropy-weighted average; pixels never covered keep value (StackingEngine.cpp:1181-1230). Frames with better (noisier-but-detailed) sky structure get effectively more weight.

### 2.2 Drizzle / super-resolution
- **Integer scale `m_lPixelSizeMultiplier`** (1/2/3/4) — output rectangle and all transformed coordinates multiplied by it (StackingEngine.cpp:2058-2068, 2227-2228).
- **Drop-based drizzle, no PSF kernel / pixfrac=1**: each input pixel maps to `ptOut = transform(i,j)·mult`; `ComputePixelDispatch(ptOut, mult)` samples the point at `mult²` sub-positions (offsets −(m−1)/2…+(m−1)/2) and splits each by bilinear 4-neighbor weights onto the output grid (PixelTransform.h:136-201; avx_1.cpp:107-183). Neighbor weights = area fractions; accumulated in float.
- **Bayer drizzle** (only with Fast Average + raw CFA): per-channel coverage map `coverage += fraction` for each Bayer color; after stacking, normalize each channel `out × maxCoverage/channelCoverage` (StackingEngine.cpp:1234-1389).

### 2.3 Background calibration (normalization to reference) — BackgroundCalibration.cpp
Per frame: per-channel histogram median/max (avx histograms). Reference target = min/mid/max of the RGB medians (mode RGB) or per-channel median. Fitted through points (0→0, median→ref, max→max):
- **Offset**: `clamp(x + (ref−median), min, max)` (:75-92).
- **Linear**: two-piece `x<median ? a0x+b0 : a1x+b1` (is piece mapping 0..median..max) (:94-111).
- **Rational**: `clamp((x+a)/(b·x+c), min, max)` — smooth nonlinear, solves for a,b,c through the 3 points (:113-137).
Applied to every pixel before stacking (avx_1.cpp:121), so stacked channels are normalized to the reference frame's background. Default: linear, RGB mode, middle (BCI_LINEAR/BCM_RGB/RBCM_MIDDLE).

### 2.4 Calibration masters (apply order, MasterFrames.cpp:106-120)
1. Optional Debloom mask (DeBloom.cpp, 1331 LOC — bloom/halo removal via star mask);
2. subtract master offset (bias);
3. subtract master dark;
4. apply flat: pixel ÷ (flat / per-color mean); CFA flats normalized per Bayer color mean (FlatFrame.cpp:119-251);
5. hot-pixel interpolation from dark (DarkFrame.cpp ~965-1360: detect outliers vs local σ in master dark; interpolate from neighbors);
6. debloom image. Cosmetic defect removal additionally available (CosmeticEngine.cpp).

### 2.5 Output
Stacked float bitmap (0..255 internal scale, channel-separated). Written via `WriteFITS` in selectable format 8/16/32-bit int or 32-bit float (FITSUtil.cpp:1338-1390). No automatic stretch on save — linear data; display uses MTF/bezier stretch + saturation (StackedBitmap.cpp; mtfstretch.cpp).

---

## 3. Threading / parallelization
- **OpenMP** everywhere over row blocks (`schedule(static)` with block sizes 20/50/100 rows); registration parallelizes 4 disjoint image quadrants with `omp sections`, edge strips handled in master thread, `std::set` merges (RegisterEngine.cpp:547-590).
- Stacking: parallel over rows with `firstprivate` per-thread AVX buffers; atomics for run-once progress (StackingEngine.cpp:1692-1707); combine phase parallel over rows with per-row scanline pointers (MultiBitmapProcess.cpp:187-251).
- **Double-buffered I/O**: `std::async` prefetch of next light frame while current stacks; temp scanline files (50 MB parts) written async (StackingEngine.cpp:2168-2177; MultiBitmapProcess.cpp:55-156).
- **AVX2 SIMD** with scalar fallback; simde for ARM; per-fl SIMD check (avx_simd_check). No GPU, no CUDA/OpenCL anywhere.

---

## 4. What DSS has that (AstroStack / Siril) lack — adoption notes

AstroStack already has: median, MAD sigma-clip variants, winsorized, weighted, linear-fit rejection, GPU drizzle (`src/astrostack/stacking/`), so DSS's value is:

1. **Quality/circularity scoring + auto-threshold** → frame ranking that is independent of detected-star count. Adopt: compute circularity in `astrostack/registration/star_alignment.py`, reuse the Gaussian weight table, and the adaptive threshold loop (RegisterEngine.cpp:449-481). Cheap, high value for "best frame" selection.
2. **Triangle matching + sigma-clipping polynomial fit with corner locking** — robust rotation handling (DSS supports rotation; AstroStack is translation-only). Math: normal-equations least squares on normalized coords; iterated 2σ/1σ outlier rejection; corners as locked pseudo-pairs. Port directly to `registration/` (BSD allows).
3. **Entropy average** — unique; ~150 lines in Python (histogram-per-tile + IDW interpolation + weighted accumulate). New module `stacking/entropy.py`.
4. **Auto-adaptive weighted average** (Stetson) — 30 lines; new module `stacking/auto_adaptive.py` (formula in 2).
5. **Median Kappa-Sigma** — hybrid replacement-by-median variant; `stacking/median_sigma.py`.
6. **Background calibration models (linear/rational/offset, reference-normalized)** — AstroStack has no background matching; add a pre-stack per-frame normalization in `fits_stack.py` or `stacking/pipeline.py` (rational model especially good for gradient relief).
7. **Bayer drizzle per-channel coverage normalization** — extends existing `drizzle.py` (currently mono/RGB); add per-Bayer-color coverage map and `maxCoverage/channelCoverage` rescale.
8. **Comet stacking + homogenization** (niche; sigma/average 11×11 smoothing to erase trails, MultiBitmapProcess.cpp:255-348) — optional.
9. **WCS-based alignment fallback** (wcsinfo.cpp) when star matching fails — optional.

Siril notably lacks: entropy average, auto-adaptive weighted average, rational background calibration, circularity-based quality scoring, and the corner-locked polynomial fits.

---

## 5. Quick notes / edge cases
- Zero-valued pixels are excluded from every per-pixel estimator (black regions never pull results) (GreyMultiBitmap.cpp:91).
- Kappa-Sigma uses the *classical* mean±κσ (not MAD); Siril's IKSS uses MAD — different behavior, both valid.
- The `Minimum` stacking method was removed from DSS's current enum (legacy only).
- Entropy squares use 16-bit histogram; 32-bit inputs are shifted right by 16 (avx_entropy.cpp:72-75).
- Auto-threshold lowest usable threshold is 0.05%; below that registration aborts for that frame.
- Drizzle without coverage normalization for non-Bayer paths assumes uniform coverage (scale is integer only).
- Comet stacking reorders images by time for homogenization (`m_vImageOrder`).
