# Siril algorithm recipe sheet (from vendored C source)

Source tree: `D:\tapcode\AstroStack\siril-master` (clone of codeberg.org/siril/siril.git, master as of 2026-11; file headers say 2012–2026). All references below are relative to that tree. Line numbers are exact at time of reading.

---

## 1. Calibration (preprocessing)

### Bias / dark / flat application — `src/core/preprocess.c`

Pipeline per frame (`preprocess()`, `preprocess.c:120-155`):

1. **Bias**: if `use_bias` and `bias_level < FLT_MAX` (synthetic offset) → `soper(raw, bias_level, OPER_SUB)` (subtract constant); else subtract master bias `imoper(raw, bias, OPER_SUB)`.
2. **Dark**: if `use_dark && !use_dark_optim` → subtract master dark `imoper(raw, dark, OPER_SUB)`. After subtraction, if `neg_ratio > 0.2` warn "calibration frames are probably incorrect" (`preprocess.c:134-135`).
3. **Dark optimization**: `darkOptimization()` (`preprocess.c:157-212`). If dark has exposure → linear time scaling coefficient `k0 = light_exposure / dark_exposure`; else golden-section search over k∈[0,2], tol 0.001, minimizing background noise of calibrated image (`goldenSectionSearch`, `preprocess.c:87`). Then `dark_tmp = k0*dark; raw -= dark_tmp`.
4. **Flat**: `siril_fdiv(raw, flat, normalisation)` → `raw = normalisation * raw / flat` (`preprocess.c:146`, `src/core/arithm.c:540-542`).
   - Normalization coefficient default: `normalisation = 1.0` (`src/core/command.c:12408,12442`); with **autolevel** (`prepro_prepare_hook`, `preprocess.c:328-363`) it is the **mean of the central third of the flat** (`startx=width/3, starty=height/3`, 1/3–2/3 box, `stat->mean`), with bit-depth rescale for ushort→float / float→ushort conversions.
   - `compute_grey_flat()` (CFA equalize; `src/core/siril.c:453-512`): guesses CFA pattern by minimum green variance over 6x6 blocks (Welford), then scales R and B channels by `coeff1 = meanR/meanG`, `coeff2 = meanB/meanG`.
   - **Division semantics** (`imoper_to_float`, `arithm.c:497-510`): `bval==0 → result 0`; result clamped to [0,1] (`>1→1`, `<−1→0`); negatives counted in `neg_ratio`. Us-ort path clamps by `roundf_to_WORD` after multiplying by norm (`arithm.c:360-390`).

### Pixel invalidation NaN/Inf

- No global NaN/Inf → 0 pass exists in the pipeline. Instead: **zero-valued pixels are the canonical "invalid" marker** for stacking (see §3 "null pixel" removal) and stats re-assign non-null, non-NaN data (`statistics_float.c:230-251`, `reassign_to_non_null_data_float` excludes `0` and `isnan`). Float min/max loops skip NaN (`statistics_float.c:264-270`). `AND`/`OR` operators do not remap NaN.

### Demosaicing — `src/algos/demosaicing_siril.c`, `src/algos/demosaicing.c`

- Pattern parsing: `get_cfa_pattern_index_from_string` (`demosaicing.c:39-140`) maps `RGGB/BGGR/GRBG/GBRG` → `sensor_pattern`; also `BGRGRG`/`RGRBGB` (X-Trans). `get_validated_cfa_pattern()` (`demosaicing.c:307`) prefers keyword `BAYERPAT`, falls back to preference.
- **No conversion to a canonical GRBG layout**: Siril keeps the sensor pattern and runs pattern-specific interpolation. (The AstroStack `convert_pattern_to_grbg` is AstroStack-side, not Siril.)
- **Bilinear debayer** `bayer_Bilinear` (`demosaicing_siril.c:203-289`): row-interleaved 3-pixel RGB output; green sampled directly (G=R/G/B positions), R/B via 4-neighbor average (t0/t1 with `(a+b+c+d+2)>>2`), 2-neighbor average at row ends; border 1px cleared via `ClearBorders`; `blue` sign flip per pattern (`BGGR/GBRG → blue=-1`).
- VNG (`bayer_VNG`, line 293) and AHD (line 456) implementations (dcraw-derived).
- `debayer_ushort`/`debayer_float` (`demosaicing_siril.c:821+`) allocate 3× output; X-Trans path via `XTrans` interpolation.
- Registration uses `interpolate_nongreen()` (`src/io/image_format_fits.c:4315-4395`): every non-green CFA pixel replaced by weighted average of green neighbors (weight 1 orthogonal, `RECIPSQRT2` diagonal), then Bayer keyword cleared.

---

## 2. Normalization

### Estimators — `src/stacking/normalization.c`

Choices (`do_normalization`, `normalization.c:46-79`; factor computation `compute_factors_from_estimators`, `:144-181`). For image i, layer L, with reference index `ref` (layer `reglayer`, default 1 when RGB):

|null `normalize` | estimated quantity | coefficient formula |
|---|---|---|
| ADDITIVE | location `μ_i` | `offset_i = pscale_i*μ_i − μ_ref` |
| ADDITIVE_SCALING | location + scale | `scale_i = σ_ref/σ_i`; then additive offset as above (with pscale applied) |
| MULTIPLICATIVE | location `μ_i` | `mul_i = μ_ref/μ_i` |
| MULTIPLICATIVE_SCALING | location + scale | `scale_i = σ_ref/σ_i`; `mul_i = μ_ref/μ_i` |

- Normal (IKSS) mode: location/scale from **IKSSlite** (below). Fast mode (`lite_norm`): location = **median**, scale = **1.5·MAD** (comment says 1.5·MAD ≈ sqrt(bwmv) for Gaussian, `normalization.c:117-123`).
- **RGB equalization** = drive all layers from the same reference layer `reflayer = reglayer` (green, layer 1) when `equalizeRGB` (`normalization.c:157-159`).
- Overlap-based normalization (`compute_normalization_overlaps`, `:666-938`; only with `maximize_framing`): builds pairwise overlap stats (median/MAD or IKSSlite over common area, `_compute_estimators_for_images`, `:458-599`), then solves a **linear system** `A x = B` via GSL LU (`solve_overlap_coeffs`, `:296-355`) for multiplicative scale (`Sij` matrix), then additive offsets (`Mij` matrix re-normalized by scales). Requires ≥3 non-zero overlap pixels per pair (`:567`).

### IKSSlite — `src/algos/statistics_float.c:198-228`

1. Take median `m` and MAD `mad` as input.
2. Clip data to `[m−6·mad, m+6·mad]` (in place compaction).
3. `location = median(kept)`.
4. `mad = MAD(kept)`; if 0 → error.
5. `scale = sqrt(bwmv(kept, mad, location)) · 0.991` (0.991 keeps consistency with full IKSS).

bwmv (biweight midvariance) — `statistics_float.c:102-126`:
```
factor = 1/(9·mad);  yi = (x−median)·factor
up   = Σ (x−median)²·(1−yi²)²      (yi² clamped at 1)
down  = Σ (1−yi²)·(1−5·yi²)
bwmv = n·up/down²
```
Full IKSS (`IKSS`, compiled out under `#if 0`, `:149-196`): iterate: median+SD→bwmv scale s; clip at `m±4s`; stop when `(s0−s)/s < 10e-6`; `scale = 0.991·s`; if `s < 2e-23` → scale 0.

### Fastnorm (median+MAD)

`quickmedian_float` (sorting.h) + `siril_stats_float_mad` (`statistics_float.c:78-100`): `MAD = median(|x−median|)`.

---

## 3. Rejection stacking

All per-pixel rejection lives in `src/stacking/rejection_float.c` (float) and `src/stacking/median_and_mean.c:709-961` (ushort). Common pre-step (`rejection_float.c:132-162`): **remove null pixels** (`stack[frame]==0`, and with drizzle also `dstack==0`); if ≤1 kept → return; for PERCENTILE/SIGMA/MAD: median computed first and if median==0 → return 0.

Default params (`src/core/settings.c:233-235`): method **WINSORIZED**, low/High σ **3.0/3.0**, weighting none.

| Method | Algorithm | Refs |
|---|---|---|
| **Percentile** | reject if `(median−p)/median > plow` or `(p−median)/median > phigh` (fraction of median). Single pass, discard. | `rejection_float.c:32-45,178-191`; ushort `median_and_mean.c:595-608,768-782` |
| **Sigma** | iterate: `σ = SD(stack)` (sample SD, /(N−1)), `median = quickmedian` (recomputed after 1st pass); reject if `|p−median| > k·σ` with k=(siglow,sighigh); discard, `while (changed && N > 3)`; if `N−r ≤ 4` stop rejecting. | `rejection_float.c:50-61,192-227` |
| **MAD** | identical loop but `var = MAD(stack)` instead of SD. | `rejection_float.c:197-199` |
| **Median sigma (SIGMEDIAN)** | iterate: σ=SD, median; **replace** outliers by median (not discard); repeat `while (n>0)`. | `rejection_float.c:228-240` |
| **Winsorized sigma** | outer loop: σ0=SD(stack); winsorize a copy at `median ± 1.5σ` (ushort rounds via `roundf_to_WORD`); `σ = 1.134·SD(winsorized)`; repeat inner until `|σ−σ0| ≤ σ0·0.0005`; then sigma-clip original with that σ; discard; outer loop `while (changed && N>3)`. | `rejection_float.c:241-277`; ushort `median_and_mean.c:837-873` |
| **Linear fit** | sort stack; fit `y = a·i + b` via `siril_fit_linear` (x pre-centered `m_x=(N−1)/2`, weighted accumulating `m_dx2`; `median_and_mean.c:1500-1508`, `src/stacking/siril_fit_linear.c`); `σ = mean|residual|`; reject if `|a·i+b−p| > k·σ`; discard; repeat. | `rejection_float.c:278-318` |
| **GESDT** | ESD/Grubbs: sort; `max_outliers = floor(N·sig[0])` (sig[0] = fraction, default e.g. 0.1); critical values `λ_j = (n−1)·t / sqrt(n·(n−2+t²))` with `t = t(1−α/(2n), n−2)`, α = sig[1] (significance), n decreasing; per iteration Grubbs stat `G = max|x−mean|/SD` over sorted stack, flag if `G > λ`, remove element, repeat; then `confirm_outliers`: the largest j with R_j>λ_j marks all 1..j as outliers (hot if ≥median, cold if <median). Requires ≥3 frames, ≥4 pairs. | `median_and_mean.c:686-707,909-955,1434-1444`; `rejection_float.c:319-356,83-116` |

### Accumulation / per-pixel math — `src/stacking/median_and_mean.c`

- `mean_and_reject()` (`:963-1108`): after rejection, plain mean of kept OR weighted mean over `o_stack` (original order) for `val ∈ [pmin,pmax]` and `val>0`, weight `w = drizzle_w · mask · frame_weight`; `mean = Σ val·w / Σ w`; if `norm==0` fallback to unweighted mean over kept. Rejection counts recorded per block, then per channel (`irej`, `:1757-1766`).
- Stacking loop (`stack_mean_or_median`, `:1560-1746`):
  - Per frame per pixel: `pix_idx` shifted by `round(scale·dx)` with `scale = 2` when `upscale_at_stacking`; out-of-bounds → pixel = 0 (`:1626-1645`).
  - **Normalization applied here** (`:1653-1695`): ADDITIVE / ADDITIVE_SCALING: `tmp = pixel·pscale; out = tmp − poffset` (null pixels stay null); MULTIPLICATIVE / MULTIPLICATIVE_SCALING: `out = pixel·pscale·pmul`.
  - Mean output: `result = mean_and_reject(...)`; median output: `quickmedian(stack, N)` (`:1721-1723`).
  - NaN handling: floats pass through; a NaN in the stack is only removed if it equals 0.f — otherwise it propagates into mean/median (no explicit NaN guard in the loop).
- Block/thread data: per-thread `_data_block` pool with `stack` (sorted copy), `o_stack` (original), `rejected`, `w_stack` (winsorized/GESD), `xf/yf` (linear fit) buffers (`:1398-1522`). `stack_compute_parallel_blocks` splits into row blocks; row start at bottom (`pdata_idx = (ry − start_row − y − 1)·rx`, `:1606`).

---

## 4. Frame weighting & filtering

### Weighting — `median_and_mean.c:1118-1240`

- **Noise** (`compute_noise_weights`): `w_i = 1/(scale_i²·bgnoise_i²)`, normalized so `mean(w) = 1` (`:1118-1142`).
- **wFWHM**: `w_i = (1/fwhm_i² − 1/fwhm_max²) / (1/fwhm_min² − 1/fwhm_max²)`, normalized; uses `weighted_fwhm` from registration (`:1144-1189`).
- **Star count**: `w_i = ((n_i − n_min)/(n_max − n_min))²`, normalized; constant if `n_max==n_min` (`:1191-1237`).
- **NBSTACK**: equal weights (no-op).
- Weighting only active for `stack_mean_with_rejection` (`command.c:11694-11699`).

### Filtering — `src/core/sequence_filtering.c`

Criteria (`:526-549`): FWHM ≤, weighted FWHM ≤, roundness ≥, quality ≥, background ≤, nb stars ≥. Threshold computation:
- percentage mode (`generic_compute_accepted_value`, `:373-416`): sort registration values (values ≤0 → DBL_MAX/DBL_MIN extremes), threshold at `percent` quantile (lower-is-better for FWHM/background: `val[(int)(percent·(n−1)/100)]`; higher-is-better: `val[(int)((100−percent)·(n−1)/100)]`).
- k-sigma mode (`generic_compute_accepted_value_with_rejection`, `:420-473`): iterative rejection of upper tail while `value > median + k·sd`, then threshold = last kept value.

---

## 5. Registration

Methods in this tree: **DFT phase correlation** (`register_shift_dft`), **FWHM/PSF shift** (`register_shift_fwhm`), **3-star PSF** (`register_3stars`), **global star matching** (`star_align_*`, `src/registration/global.c`), **KOMBAT** template matching (`register_kombat`), **astrometric/WCS** (`astrometric.c`, `astrometry_solver.c`).

> **ECC registration is NOT present in this vendored version** — no `ecc` symbol anywhere in `src/` (checked .c/.cpp/.h). The requested "ECC similarity (rotation ±5°, scale 0.90–1.10)" parameters do not exist here.

### Phase correlation (DFT) — `shift_methods.c:59-320`

- Square selection required (`assert(selection.w == selection.h)`); no windowing applied.
- `ref = FFT(selection_ref)`; per frame `img = FFT(selection_frame)`; `convol = ref · conj(img)`; inverse FFT; peak = argmax over real part (`crealf`); integer shift `(shift % size, shift / size)` wrapped `> size/2 → −= size`.
- If `nb_layers==1` (CFA) → `interpolate_nongreen` first (`:114-116`).
- Quality per frame = `QualityEstimate` (gradient-based, see §4/quality.c); best frame selected; quality normalized to [0,1] (`normalizeQualityData`, `:35-53`).
- FFTW plans with wisdom file; multi-threaded via `fftwf_plan_with_nthreads(com.max_thread)` (`:130-132`).

### FWHM/PSF shift — `shift_methods.c:528-600`

PSF fit on one star per frame (`seqpsf`), shift = `(ref_xpos − xpos, ypos − ref_ypos)`; track smallest FWHM as best frame.

### 3-star — `src/registration/3stars.c`

PSF on up to 3 user-selected stars; if ≥2 stars found: `fwhm = mean(fwhmx)`, `roundness = Σfwhmy/Σfwhmx`, `weighted_fwhm = 2·fwhm·(nb_ref_stars − nb_stars)/nb_stars + fwhm` (`:270-276`); transformation computed from 2–3 star coordinates (similarity/homography via opencv fit). A frame is included only if ≥2 (or 1 with `onestar`) stars found.

### Global star matching — `global.c:267-340`, `matching/atpmatch.c`, `matching/match.c`

- Star detection: `star_finder.c` (PSF list); reference limited to `MAX_STARS_FITTED = 2000` brightest (`core/siril.h:230`).
- **Triangle invariants**: `atFindTrans` builds triangles from N brightest stars (`AT_MATCH_NBRIGHT 20`, `atpmatch.h:71`), triangle space radius `AT_TRIANGLE_RADIUS 0.002` (`:41`), match radius `AT_MATCH_RADIUS 5.0` (`:50`), max dist `AT_MATCH_MAXDIST 50` (`:61`), ratio `AT_MATCH_RATIO 0.9` (`:78`); rotation constraint off by default (`rot_angle = rot_tol = AT_MATCH_NOANGLE -999.0`; `match.c:149-150`); min scale/max scale first attempt **0.9 / 1.1**, then unrestricted (`−1,−1`) on retry (`global.c:286-299`); `NB_OF_MATCHING_TRY 3` tries, adding 50 objects per retry (`match.h:7`, `global.c:287`).
- **RANSAC homography**: `cvEstimateHomography` (`src/opencv/opencv.cpp:396-478`) → OpenCV `findHomography(img, ref, CV_RANSAC, defaultRANSACReprojThreshold=3, mask)`; SHIFT → `estimateTranslation3D`; SIMILARITY → `estimateAffinePartial2D`; AFFINE → `estimateAffine2D`. Inliers counted from mask; failure if `Inliers < min_pairs` (default **10**, `command.c:10695`) or `Inliers/pair_matched < 30%` (MIN_RATIO_INLIERS, `global.c:44`; warning-only for homography).
- **Homography composition/warp**: `cvTransformImage` (`opencv.cpp:517-582`): `warpPerspective` with BORDER_TRANSPARENT; interpolation (nearest/bilinear/bicubic/lanczos4); optional clamping for cubic/lanczos (guide image via `OPENCV_AREA`, `CLAMPING_FACTOR`, dilate); Y-flip conversions (`cvPrepareH`, `:480-507`); distortion maps via `remap` when disto present.
- Registration output: world-corrected frames written via `applyreg.c` (compute_roi → framing); WCS update via `update_wcsdata_from_wcs`, `reframe_wcs` (`sum.c:423-437`, `stacking.c:1787-1789`).

### Upscale ×2 — `src/stacking/upscaling.c`

`upscale_image_hook` (`:109-118`): `cvResizeGaussian(fit, rx·2, ry·2, OPENCV_NEAREST, FALSE)`; pixel size keywords halved; sequence swapped (`:195-220`); shifts multiplied by 2 later in stack (`median_and_mean.c:1626-1632`).

### Maximize framing — `applyreg.c:77-113`, `stacking.c:675-699`

Union of transformed frame corners (4 corners through H) → `roi(x0,y0,w,h)`; stack offset from reference translation.

---

## 6. Output

- **32-bit decision** (`stacking.c:42-67`): mean-with-rejection and median always output 32-bit unless `force_16bit`; sum if input float or `nb > 256` for 8-bit; min/max only if input float.
- **Norm to [0,1]** (`norm_to_0_1_range`, `median_and_mean.c:562-587`): skip 0s for min/max; `out = (x − mini)/(maxi − mini)` (0 kept 0). Called when `use_32bit_output && output_norm` (`:1783-1784`).
- **Float output without output_norm**: clamped to [0,1] (`set_float_in_interval`, `:1734-1736`). Ushort output: `round_to_WORD(result)`; 8-bit input scaled by `65535/255` when `output_norm` (`normalize_to16bit`, `:552-560`).
- **Sum** (`sum.c:241-381`): non-drizzle → normalize by global max (`ratio = 1/max` for float output; ushort `ratio = 65535/max` if overflow); drizzle → weighted average `Σ(w·x)/Σw` with `factor=1` for float else `INV_USHRT_MAX_SINGLE`.
- **RGB equalization** = normalization against green layer (see §2).
- Metadata from reference: `copy_fits_metadata(&ref, fptr)` (`median_and_mean.c:1331`); sum imports from ref file (`sum.c:287-301`); `stackcnt`, EXPSTART/EXPEND computed from sorted dates (`compute_date_time_keywords`, `stacking.c:579-606`); WCS reframed and updated.

---

## 7. Post-processing

### Background extraction — `src/algos/background_extraction.c`

- Sample: `SAMPLE_SIZE = 25` (must be odd) boxes → median per channel (`get_sample`, `:417-459`; RGB medians via `update_median_samples`).
- **Polynomial model** (`computeBackground_Polynom`, `:288-415`): basis 1, x, y (+ x²,xy,y²; + x³,x²y,xy²,y³; + x⁴,x³y,x²y²,xy³,y⁴ for orders 1..4); weighted least squares via GSL `gsl_multifit_wlinear` (weights 1); needs `n ≥ nbParam` samples; evaluates model on full grid.
- **RBF model** (`computeBackground_RBF`, `:119-286`): thin-plate kernel `k(r)=r²·log(r)`, GSL solve with `smoothing` parameter.
- **Correction** (`remove_gradient`, `:1013-1039`): SUBTRACT → `img −= background; img += background_mean`; DIVIDE → `img /= background; img *= mean(img)`. (Also automatic gradient removal path `ag_*` multiscale low-pass + structure protection, `:1230-1390+`.)

### PCC — `src/algos/photometric_cc.c`

- Per star: aperture photometry (`psf_get_minimisation`) → `flux = 10^(−0.4·mag)`; temperature from Gaia Teff or Johnson B‑V (`BV_to_T`); blackbody→working-RGB via lcms (`TempK2rgb`, `cmsCreateTransformTHR` XYZ→RGB INTENT_RELATIVE_COLORIMETRIC, `:733-739`); `data_i = (1/flux_i)·rgb_i`.
- Robust mean per channel (`siril_stats_robust_mean`) after sorting; NaN/FLT_MAX rejected; normalize by max factor (`:843-858`).
- Background: robust median in `[median + t0·σ, median + t1·σ]`, `σ = 1.4826·MAD` (`get_stats_coefficients`, `:879-906`).
- Apply (`apply_photometric_color_correction`, `:908-947`): `offset_c = −bg_c·kw_c + bg_mean`; `pixel' = pixel·kw_c + offset_c`.

### SPCC — `spcc.c` + `photometric_cc.c:372-684`

- Per star: image ratios `irg = fluxR/fluxG`, `ibg = fluxB/fluxG`; expected ratios from Gaia DR3 XP spectrum × instrument response (atmosphere model `tau_R`, airmass, transmittance in `spcc.c:103-190`; integrate over band or full range).
- Robust linear fit `image = a + b·catalog` per R/G and B/G via `repeated_median_fit` (iterative median residual trimming).
- White reference (library spectrum, e.g. G2V): `wrg, wbg`.
- Coefficients: `kr = 1/(a_rg + b_rg·wrg)`, `kg = 1`, `kb = 1/(a_bg + b_bg·wbg)`, normalized by max.
- Same background/application as PCC.

### MTF stretch — `src/filters/mtf.c`

- Curve (`MTF`, `:126-135`): for x in [lo,hi], `xp = (x−lo)/(hi−lo)`, `y = (m−1)·xp / ((2m−1)·xp − m)`; output clamped 0/1 outside.
- Autostretch defaults (`mtf.h:12-13`): **shadows clipping −2.80 σ** (`AS_DEFAULT_SHADOWS_CLIPPING`), **target background 0.25** (`AS_DEFAULT_TARGET_BACKGROUND`) — verified.
- `find_linked_midtones_balance` (`mtf.c:299-365`): per channel `c0 = median + shadows_clipping·MAD·1.4826` (guard 0.001), `m2 = mean(median) − c0`; `shadows = c0`, `midtones = MTF(m2, target_bg, 0, 1)`, highlights = 1; inverted-image branch (median/2 > 0.5) mirrors.
- Application: ushort via LUT (`lut[i]=round(65535·MTF(i/65535))`), float direct.

### GHS — `src/filters/ght.c`

- Generalized hyperbolic stretch: 4-segment piecewise function with pivot points LP→SP→HP, asymmetry B (−1 log, <0, 0 exp, >0 pow), amount D, black point BP; coefficients precomputed in `GHTsetup` (`:60-277`); evaluation in `GHT` (`:279-346`). Stretch types: PAYNE_NORMAL, PAYNE_INVERSE, LINEAR, ASINH, INVASINH.
- Colour: luminance-weighted (`0.2126/0.7152/0.0722` or even) or per-channel stretches.
- Defaults from GUI (histogram.c) — interactive; no fixed default iteration count (single-shot transform, not iterative).

### Asinh — `src/filters/asinh.c`

`k = asinh(β·x)/(x·asinh(β))` per pixel (LUT for ushort), β = stretch, offset = black point, optional human-luminance weighting; clip modes: clip / rescale / global rescale (dialog UI `asinh_dialog.ui:129-132`).

### Deconvolution / denoise

- `src/filters/deconvolution.c`: non-blind Richardson-Lucy (`DECONV_RL`, `rl_method = RL_GD`) and Wiener; kernel estimation (spectral irregularity / synthetic / from stars); defaults `iterations = 3`, kernel threshold 0, intermediate/final deconvolution weight 3000 (`:140-176`).
- Denoise: `wavelets.c` (wavelet denoise), `nlbayes/` (non-local Bayes), `epf.c` (edge-preserving filter), `da3d/`.

---

## 8. Display — `src/gui-gtk4/image_display.c`

- Modes (`siril.h:292-299`): LINEAR, LOG, SQRT, SQUARED, ASINH, STF, HISTEQ.
- **STF (AutoStretch)**: compute per channel (unlinked) or shared (linked) MTF params via `find_*_midtones_balance(gfit, −2.8, target_bg=0.25)` cached (`stf[3]`, `:1995-1999`); LUT `index[i] = round(MTFp(i/norm, stf)·255)` (`:2662-2667`); HD mode (float images) uses a finer remap (`make_hd_index_for_current_display`, `:2555-2579`).
- **HISTEQ**: cumulative histogram remap `index[i] = round((cumsum_i/npixels)·255)` (`:1964-1988`).
- Static modes are pure LUT transforms (`make_index_for_current_display`, `:2590-2675`): slope scaling for each mode (log: `log(i/10)·255/log(Δ·0.1)`; sqrt; squared; asinh `asinh(i/1000)·255/asinh(Δ·0.001)`).

---

## Threading architecture

- **OpenMP** (`#ifdef _OPENMP`) everywhere: `#pragma omp parallel for num_threads(com.max_thread) schedule(guided/static/dynamic)` with per-thread index via `omp_get_thread_num()` (normalization `normalization.c:259-286`; stacking `median_and_mean.c:1560-1563`; preprocessing/registration loops).
- **Per-thread buffers**: stacking allocates `pool_size = nb_threads` `_data_block` structs (each with pixel stack, o_stack, rejected, w_stack, xf/yf) sized by the largest block (`median_and_mean.c:1402-1522`); blocks distributed dynamically, thread takes `data_pool[omp_get_thread_num()]`.
- cfitsio reentrancy check gates multi-threaded file I/O (`stacking.c:1360-1376`; `normalization.c:261`). `g_atomic_int` for progress; `#pragma omp critical/atomic` for shared counters.
- GSL/lcms/FFTW plans thread-local or guarded (FFTW wisdom file; `fftwf_plan_with_nthreads`).
- Adaptive threading: `limit_threading(&threads, threshold, n)` caps threads for small arrays (e.g. statistics `statistics_float.c:88,110`).

## Not found / notes

- **ECC registration: absent** (no `ecc` symbol). The 0.90–1.10 scale range that *is* present corresponds to star-matching first attempt (`global.c`).
- No histogram-equalization *filter* in `src/filters/` — the display HISTEQ mode (§8) and CLAHE (`src/filters/clahe.c`, op `filters.clahe`) are the only histogram-based equalizers.
- Flat normalization default is central-third mean, not global mean-of-finite-positive (autolevel path); with autolevel off coefficient defaults to 1.0.
- Siril does not convert CFA to GRBG internally; interpolation is pattern-aware.
