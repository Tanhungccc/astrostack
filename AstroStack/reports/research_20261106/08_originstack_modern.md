# 08 — OriginStack / dwarf3 / MapStacker: modern Python stacker mining

Date: 2026-11-06. Sources cloned read-only under `reports/research_20261106/_src/`
(`originstack`, `dwarf3`, `map_stacker`). Nothing built, imported, or staged.

---

## 0. TL;DR

- **OriginStack v2.22.2** is the deepest modern Python/Rust open-source stacker
  (LICENSE: GPL-3.0-or-later since 2.11.0; releases ≤2.10.1 stay MIT —
  CHANGELOG.md:844-851). ~54.5k lines Python + ~12.1k lines Rust kernels.
  Its differentiators vs Siril: per-frame **streaming/memmap memory model**
  (0.4–1.2 GB RAM for hundreds of frames), **drizzle with PSF/Wiener and Magic
  kernels + IBP super-resolution**, **proper coadd** (Zackay-Ofek 2017) on by
  default, **CFA drizzle** (splat raw Bayer samples), **local Gaia DR3 plate
  solve** (no astrometry.net), **Gaia-based solar colour calibration**,
  **patch-weighted lucky-imaging stacking**, wavelet-domain combine, and a huge
  postprocess chain (NN denoise/deconv, ACDNR, directional wavelet, starless
  processing, halo removal).
- **dwarf3 v0.22–0.23** (MIT): scriptable, deterministic, *reproducible*
  pipeline for DWARF 3 FITS. Notable/unique: **Bayer-domain stacking** for EQ
  mounts (integer shifts rounded to even pixels, stack raw 4 planes, debayer
  once — "no interpolation until the end"), mask-aware sigma-clip, full
  traceability (per-frame rejection log). Simpler algorithms than OriginStack.
- **MapStacker**: closed-source (binaries-only releases repo). Multi-AP mesh
  warp for lucky imaging (SER). Nothing to mine; see §16.

---

## 1. Repos studied

| Repo | Version | License | Python LOC | Rust LOC | Tests |
|---|---|---|---|---|---|
| OriginStack (`hd152/originstack`) | 2.22.2 (VERSION) | GPL-3.0-or-later (≤2.10.1 MIT) | 54,485 (`src/**/*.py`) | 12,087 (`ext/astro_native/src/*.rs`) | 32,806 |
| dwarf3 (`ovitrac/dwarf3`) | 0.22.0-beta (docs say 0.23.0-rc1) | MIT | ~4k (`src/dwarf3/`) | – | – |
| MapStacker (`a26413768/map_stacker-releases`) | binary only | closed source | – | – | – |

---

## 2. OriginStack pipeline: order, phases, streaming memory model

`src/pipeline.py` `stack_target()` (pipeline.py:808) orchestrates **Calibration
(masters) + Phase 1-4**. CLI phases print as "Processing & Quality Analysis",
"Registration", "Stacking", "Post-processing".

1. **Calibration** (masters bias/dark/flat, incl. synthetic flat from lights;
   `--flat-from-lights`).
2. **Phase 1 — Process & Analyse** (pipeline.py:1040-1136): per-frame
   load/calibrate/debayer (RCD or Malvar-He-Cutler), hot-pixel/cosmic/trail
   rejection, then `compute_quality_metrics` (quick gate pass) → `quality_gate`
   → expensive diagnostics only on **accepted** frames (parallel threads,
   pipeline.py:333). Target inference (SIMBAD, prefetched in background thread)
   + auto-advisor presets run between phases 1 and 2.
3. **Phase 2 — Registration** (pipeline.py:1143-1221): reference selection
   (quality × alignment-centrality), per-frame shifts/transforms, residual
   check, optional elastic fields / distortion model / patch quality maps.
   See §7.
4. **Phase 3 — Stacking** (pipeline.py:1238-1319): `run_stacking_phase`
   (stacking.py:1848). Align into a common crop (see below), optional local
   normalization, combine by method, optional proper coadd (default ON),
   optional drizzle/CFA drizzle/IBP; `--full-field` extends the stack past the
   common crop; WCS settled (session info.json mapped through registration,
   refined by local Gaia solve). Noise model + photometry / time-series run
   while aligned frames are still on disk.
5. **Gaia colour calibration on the linear stack** (pipeline.py:1530) *before*
   Phase 4, applied to the linear FITS copy too (per-channel multiplicative
   scales; `COLCAL*` header cards).
6. **Phase 4 — Post-process** (pipeline.py:1532-1577): `postprocess_stack`
   (postprocess.py:883), see §12. Then uncertainty propagation (optional),
   HDR blend, output FITS (channels-first) + preview JPG + optional TIFF/XISF
   + photometry/annotation/transient detection.

**Memory model — how it stays at 0.4–1.2 GB for any frame count:**
- `FrameStore` (frame_store.py:304) decides RAM vs temp-file memmap per array;
  mode `auto`:
  - `RESERVE_FRAC = 0.20` of total RAM always left free (frame_store.py:52).
  - Phase-1 frame arrays (RGB + luminance, float32, (N,H,W,3)+(N,H,W))
    **prefer disk** (`prefer='disk'`), RAM only if the temp disk would be left
    short (`max(10%, 5GB)` free). Reason measured: shared-memory arrays made
    Phase 1 erratic while 16 workers wrote fresh zero pages (frame_store.py:16-23).
  - The aligned-stack array prefers RAM when it fits (otherwise disk).
  - Phase-1 arrays can be **LZ4-compressed per frame in Rust**
    (`_CompressedFrameArray`, frame_store.py:84; byte-shuffled LZ4 ≈1.33x on
    noisy float32, estimate 0.8x) when uncompressed size > 1.5x available RAM.
- Phase-1 worker *processes* write via `multiprocessing.shared_memory`
  (`shm:` prefix); main-process arrays are plain numpy (frame_store.py:25-29).
- Per-array `reserve_mb` accounts for workers (`~cpu_count × (frame × 9/1e6
  + 200) MB`, pipeline.py:974).
- Combine of disk-backed aligned stacks is **banded** (`_combine_in_bands`,
  stacking.py:52): row bands of ≤1.5 GB read sequentially per frame, combined
  in RAM, identical result.
- Rejection masks >200 MB become disk memmaps (`_make_rej_mask`, stacking.py:221);
  tile size adapts to RAM (`_adaptive_tile_size`, stacking.py:307).
- `--stream / --live` give true O(1)-RAM streaming (§13).

---

## 3. Stacking / rejection modes (exact recipes)

Dispatch in `run_stacking_phase` (stacking.py:1949-2188). All combine kernels
have Rust fast paths (row-parallel, streaming memmap) with numpy fallbacks.
Auto method selection (pipeline.py:1228): <8 frames → percentile; else sigma_clip.

| Mode | Math / params | Code |
|---|---|---|
| **sigma_clip** (default auto) | per-pixel iterative clip. Estimator default **MAD** ×1.4826 (`rejection_estimator='mad'`); std = PixInsight "Linear Clipping". Center = median (MAD) or mean (std). Iterate ≤`rejection_iters` (default 3) at `rejection_sigma` (default 3.0); early-stop when rejected <0.1%. Guarantee ≥1 survivor per pixel (keep old mask). Weighted mean of survivors (quality weights). | `_sigma_clip_tile` stacking.py:651; `sigma_clip_combine` :816; Rust `sigma_clip_combine` combine.rs:524 |
| **winsorized** | same loop but outliers **clipped to [center±σ·spread] bounds** instead of removed, then weighted mean (PixInsight Winsorized Sigma Clipping). Legacy `--winsorize` maps here (pipeline.py:1235). | stacking.py:707-726 |
| **median** | plain tiled median (no rejection), Rust kernel. | `median_combine` :1006 |
| **percentile** | reject pixels outside [low, high] percentiles per pixel (defaults 20/80), weighted mean of survivors. For N<8 (auto). | `percentile_clip_combine` :1071 |
| **ESD** | Generalized Extreme Studentized Deviate: per-pixel **Grubbs test**; critical value λ=(n-1)/√n · t/√(n-2+t²), t at α/(2n), Bonferroni-corrected, iteratively remove most extreme point; default max_outliers = **N//4**, significance 0.05. For small N (~<15). | `_esd_clip_tile` :1122; `_esd_lambda_table` :1209; `esd_combine` :1228 |
| **linear_fit** | PixInsight Linear Fit Clipping: sort per-pixel stack ascending, least-squares line value-vs-rank, reject samples whose residual > σ_low below / σ_high above (defaults 4.0 / 2.0 — asymmetric, brighter outliers rejected more readily), iterate ≤5, keep ≥2 survivors. | `_linear_fit_clip_tile` :1288; `linear_fit_clip_combine` :1365 |
| **ivw** | Inverse-variance weighted mean — **Gauss-Markov minimum-variance linear estimator**. Per-frame weight 1/noise² (noise = Phase-1 background σ). With `--ivw-gain` + sky: adds per-pixel Poisson shot term var = noise² + max(signal−sky,0)/gain. **No rejection** (needs pre-filters). Optionally returns per-pixel σ map (1/√Σw) → `--uncertainty-map`. | `_ivw_tile` :1436; `ivw_combine` :1474; Rust `ivw_combine_with_sigma` combine.rs:1255 |
| **wavelet** | per-frame `wavedec2` (db4, default 4 levels), **sigma-clip-combine each subband's coefficients across frames** (reuses native sigma_clip kernel), reconstruct. Preserves fine filaments; slower (N transforms). Note: incompatible with drizzle. | `wavelet_combine` :1742 |
| **patch_weighted_mean** | lucky-imaging style: per-pixel weight = bilinearly-sampled per-patch quality grid (from Phase 1/2 Brenner scores) × global weight, optionally ×(1−rejection mask) for sigma_clip/winsorized/percentile/esd (`_PATCH_WEIGHTED_METHODS`, :1845). Fused Rust path `patch_weighted_sigma_combine_fast` (combine.rs:1311). | `patch_weighted_mean_combine` :1590 |
| **mean** (fallback) | weighted mean (drizzle-less, non-aligned-memmap path also exists). | stacking.py:2187, 2560-2590 |

Global quality weights (stacking.py:1893-1931): default `sqrt(score/max score)`;
or per-component `SNR^w_snr × FWHM^w_fwhm × stars^w_stars` (all default 1.0),
optional noise factor, then sqrt-compressed.

---

## 4. Drizzle super-resolution

`drizzle_scale > 1` (default 1.0) → per-frame single affine warp directly to
the upscaled output grid (compose alignment + crop + upscale, stacking.py:2343-2358),
float64 accumulator, divide by summed weights. Output = crop × scale.

- **Kernels** (`--drizzle-kernel`):
  - `lanczos3` (default): Rust true Lanczos-3 warp (`warp_affine_lanczos3`,
    warp.rs); numpy fallback = scipy quintic spline order 5.
  - `psf`: **Wiener-regularized inverse filter of the estimated PSF**
    (windowed, Hann-tapered, `k = DRIZZLE_PSF_WIENER_K` default ~0.01-ish),
    tabulated per subpixel phase (config `DRIZZLE_PSF_PHASES`), non-separable
    full 2D taps. Raw PSF as kernel is rejected (double-blur, stacking.py:333-346).
  - `magic`: Costella base Magic Kernel (quadratic B-spline, box³, support
    1.5 px, non-negative, softer than Lanczos; not "Magic Kernel Sharp").
    `_magic_kernel_1d` stacking.py:410.
- **pixfrac** (`--drizzle-pixfrac`, default 1.0): <1 → footprint shrink; each
  output pixel weighted by overlap with shrunken input-pixel drop
  (`half_drop = pixfrac/2` in input units; stacking.py:2427-2443). Holes
  (coverage 0) left at zero, not divided.
- **`--drizzle-method splat`**: original Fruchter-Hook area-overlap drizzle —
  square drops of side `pixfrac×scale` splatted into num/den accumulators
  (Rust `drizzle_splat_frame`, drizzle.rs:383).
- **Iterative back-projection** (`--super-res-iters`, default 0): after
  drizzle, refine by Irani & Peleg 1991 — forward-simulate each frame from the
  estimate (exact inverse of drizzle's mapping + PSF blur), back-project the
  residual, `estimate += relax·update` (default `IBP_RELAX`). Requires PSF
  estimate; not with elastic registration (stacking.py:551-648).
- `--drizzle-kernel psf` and IBP both need `estimate_psf` (Moffat/Gaussian fit
  to reference stars, psf_deconvolution.py).
- CFA drizzle runs *after* normal stacking (§7).

---

## 5. Proper coaddition (Zackay & Ofek 2017) — default ON

`proper_coadd=True` default (cli.py:3052), `--no-proper-coadd` to disable.
Stacking.py:2197-2224 calls `proper_coadd(aligned, reference_stack, fwhm)`.

Math (proper_coadd.py:1-36, 459-635):
```
R_hat = [Σ_j (F_j/s_j²) conj(P_hat_j) M_hat_j] / sqrt(Σ_j (F_j²/s_j²) |P_hat_j|²)
```
- Weighted mean gives every frame one weight for all frequencies; proper coadd
  weights **per frequency** by PSF and noise — white-noise sufficient statistic,
  output PSF = weighted RMS of frame MTFs (never below weighted mean = sharper
  stars).
- Per-frame inputs **measured, not assumed**: elliptical Moffat PSF (one per
  frame, all channels; FWHM-parametrized, beta∈(1.5,20)) fitted jointly to
  ~30 bright isolated unsaturated stars (stamps 29×29, core 17×17, LM
  least-squares); flux scale F_j = median ratio of integrated model fluxes vs
  reference; noise s_j = lag-4 difference MAD per channel.
- Outlier rejection in image space before FFT: sample replaced by reference
  when `|resid| > k·sqrt(s_j² + (0.15·signal)²)` (k=5), flag-rejection frames
  clean against the normal sigma-clipped stack.
- Zero-padded to next-fast FFT sizes; per-thread float32 accumulators merged in
  fixed order (deterministic); tiled FFT path for memmap stacks.
- Output renormalized to median-frame flux scale; statistics `poisson_factor`
  for photometry.

---

## 6. CFA drizzle (splat raw Bayer samples)

`--cfa-drizzle` (cfa_drizzle.py). Idea: normal OSC stacking debayers every sub,
so 2/3 of color data is interpolation; this path splats **only the measured**
Bayer samples (recovered from debayered mem_rgb for `malvar`/`rcd` methods —
they preserve the raw sample at its own position) as square drops of side
`pixfrac×scale` through the same affine `_drizzle_matrix`. Per-channel lattices
(R/G/B at Bayer positions); gaps filled by other frames' subpixel offsets
(dither + alt-az rotation). Rejection per sample vs the normal stack
(reference): drop when `|sample − ref| > reject_sigma·sqrt(sig²+(0.15·signal)²)`
(default reject_sigma=4; 15% signal tolerance for seeing moves). Weights =
1/sig². Where coverage < 35-70% of full lattice, blend back to the reference
stack (cfa_drizzle.py:239-250). Requires session Bayer pattern; skipped with
elastic registration.

---

## 7. Registration (Phase 2)

- **Reference selection** (`select_reference_frame`, registration.py:991):
  cheap pyramid-only FFT pass of all frames vs tentative best-quality frame →
  geometric median of shifts → score = `quality_norm·(1−w) + centrality·w`
  (w = `ALIGNMENT_CENTRALITY_WEIGHT`); central frame minimizes interpolation
  error. Optional `--consensus-ref`: best quality in middle 20% of session
  time (robust to field rotation, registration.py:1680-1727).
- **Per-frame cascade** (`run_registration_phase` :1574; `_register_one` :1801):
  1. star-catalog affine match seeded with pyramid shift (`match_stars_affine`);
  2. seed-free blind rigid star-pattern match (`_blind_match_transform`) —
     rescues shifted-outlier frames from alt-az rotation;
  3. image-domain pyramid + FFT phase correlation translation
     (`calculate_shift`, :365; upsample 10, phase CC, masked correlation
     option, corr_downsample=2) then re-seed star match.
  Limit checks: shift ≤ `MAX_REALISTIC_SHIFT_FRAC·W/H`, rotation ≤
  `AFFINE_MAX_ROTATION_DEG`.
- **Post-registration residual check** (registration.py:1950-2036): re-detect
  stars in warped frames, RMS residual vs reference; **adaptive threshold**
  scaled to reference FWHM/SNR (`σ ≈ FWHM/(2·SNR)`), floored at 1.5 px, capped;
  if the fixed gate would reject most of the session, judge against the
  session's own residual distribution (median + 4 robust σ). `--reg-residual-reject`
  drops failures.
- **Transparency gate** (`--transparency-min`): relative flux of a fixed star
  ensemble per frame.
- **Elastic registration** (`--elastic-registration`): per-frame local
  displacement fields fit from the matched-star residuals (smooth field,
  `fit_displacement_field` :1434), applied on top of affine.
- **`--distortion-model`**: one session-wide radial distortion fit, applied as
  per-frame displacement fields.
- **Patch quality maps** (`--patch-registration`): Brenner sharpness per patch
  (grid, not full-res — bilinear sampling at combine) → lucky-imaging weights.
  Phase-1 computes scores while frames are in worker memory (fast path).

---

## 8. Quality analysis (Phase 1)

`compute_quality_metrics` (quality.py:781). Levels: `quick` (SNR-only gate
score), `gate` (+stars/FWHM/contrast/dynamic range), `full` (+Laplacian and
Brenner sharpness, wavelet multiscale entropy ratio, PSF anisotropy/ellipticity,
Strehl proxy, atmospheric dispersion, Zernike PSF decomposition). Metrics:
- SNR = (p95 − background)/noise, noise = 1.4826·MAD(background); percentiles
  all from one pass.
- Star detection: **matched-filter detector** (native/numpy, no SEP/DAO
  dependency; `star_detect.py`), on 2x-downsampled luminance with scipy
  local-maxima fallback.
- Score = `snr_factor × star_factor × fwhm_factor × 100`
  (snr/2, stars/50, FWHM gentle penalty above 2 px).
- Gate `quality_gate` (frame_processor.py:1871) has 3 stages: `hard_limit`
  (validation: NaN/Inf, flat, saturated, mostly-zero, dynamic range → `validate_image_data`
  quality.py:255), `statistical` (z-score outlier on SNR/star count etc.),
  `percentile` (score < 90th-percentile reference).
- Frame validation native kernel `validate_frame_stats` (Rust).

---

## 9. Plate solve vs local Gaia DR3

- `--plate-solve` → ASTAP (`--astap-path`) or astrometry.net (solver `auto`);
  also uses session info.json WCS when present (pipeline.py:1794-1818).
- **Local Gaia solve** (`local_solve.py`) is the workhorse for WCS refinement,
  no external solver:
  - `hint_from_header` (:249): TAN WCS center/scale, else RA/DEC or
    OBJCTRA/OBJCTDEC + FOCALLEN/XPIXSZ → scale.
  - **HEALPix-like banded tile index of Gaia DR3** (`tile_bounds`, bands;
    `fetch_tile` downloads missing tiles only when online; cone catalog from
    tiles, `cone_catalog` :156). Gaia offline cache (`gaia_cache.py`) picks the
    densest covering field.
  - `solve_local` (:452): detect image stars (matched filter, threshold lowered
    progressively); trial over candidate centers (hint + rings at half-field
    steps), scales (grid, ±tol from hint or 0.3-30"/px), 2 parities; match by
    `match_rigid_unknown_rotation` then iterated mutual-NN affine least-squares
    (6 iterations, tol 6→2 px); refit tangent point; accept if inliers ≥
    max(MIN_INLIERS, 25% of min(image,cat)) and RMS ≤ MAX_RMS_PX; budget 120 s.
  - Outputs TAN WCS cards (`CRVAL/CRPIX/CD`, `PLTNSTAR`, `PLTRMS`).
  - `solve_raw_frame` (:584): solves a 2×2-binned sub (no debayer needed) from
    header pointing, scales back to native pixels — used for Seestar/Dwarf
    without session solve. **0.4 s vs 120 s for the stack** (pipeline.py:746).
- Pipeline: stack WCS settled by mapping the first sub's/session solve through
  registration+crop, then refined with `solve_header` against Gaia (pipeline.py:697-773).

---

## 10. Gaia-based colour calibration (`--color-calibrate`, default method `solar`)

Runs on the **linear stack before Phase 4** (pipeline.py:1530). color_calibrate.py:
- `fit_channel_scales_solar` (:450): for every detected isolated unsaturated
  star matched to **Gaia DR3** (aperture photometry with local sky annulus,
  SNR>20), fit instrumental colour indices `−2.5 log10(B/R)`, `−2.5 log10(G/R)`
  vs Gaia BP−RP with **Theil-Sen** lines; scales cancel the fitted indices at
  **BP−RP = 0.82 (Sun, G2V)** → a G2V star renders white (PixInsight SPCC
  default white reference). Camera profile supplies slope priors when few stars
  (fits intercepts only). Re-queries Gaia deeper when bright stars saturate or
  magnitude slice is thin; rejects crowded fields (B−R scatter > 0.2 mag);
  clamps scales to [0.5, 2].
- `fit_channel_scales_spcc` (:234): per-star blackbody spectrum at Gaia
  `teff_gspphot` integrated against channel response curves (Gaussians at 620/
  540/460 nm ±45 nm by default, or real QE curves) — proper SPCC-style
  spectrophotometric integration; falls back to BP−RP→B−V polynomial (Jordi et
  al. 2010) per star without Teff.
- Older `fit_channel_scales` (:332): fixed formula B=G+(B−V), R=G−0.5(B−V);
  Gaia first, 2MASS via VizieR fallback.
- `apply_scales_inplace` (:651) protects **clipped star cores** (saturated
  plateaus blended toward brightest scaled channel — otherwise every bright star
  becomes a colored disc).
- Combined with photometry: `run_photometry` fits zero points / colour terms per
  channel vs Gaia (pipeline.py:1820-1867).

---

## 11. Dynamic background extraction

`--bg-method {mesh, dbe, wavelet, physical}` (default dbe?):
- **mesh** (`extract_background`, background.py:208): mesh of cells (default
  256 px), sigma-clipped median per cell (3σ, 5 iters), outlier cells rejected
  (>2.5σ), polynomial surface fit (degree 3 fallback 2 with spline refinement)
  + harmonic fill of NaN holes.
- **DBE** (`dynamic_background_extraction`, background.py:1950; `_dbe_*`
  helpers): patch-based sampler avoiding stars (wing-aware star mask) and
  emission (Ha-excess, galaxy exclusion ellipse fitted to second moments, coma
  exclusion for comets); gradient patches re-admitted; local-linear surface fit
  on coarse grid, sample-gap filling, polynomial/radial fill of exclusions.
- **wavelet**: subtract large-scale (starlet/à-trous, n_scales=6) background.
- **physical**: `_apply_physical_sky` (postprocess.py:158) — physical sky model.
- `--flat-from-lights` synthetic flat; `sky_floor_normalize`, `remove_sky_residual`,
  and final `sky_neutralize` (moves each channel median to mean for display).

---

## 12. Post-processing chain (Phase 4)

`postprocess_stack` (postprocess.py:883) — each step toggleable, snapshotted
for the desktop app, cacheable (`--from-stack` re-runs Phase 4 alone with early
cache). Order (with defaults):
1. `_postprocess_early` (:311): per-channel hot pixels; star detection once;
   aberration/PSF-tilt inspector; **saturated-star-core repair**; **star halo
   removal** (Gaia-anchored extended PSF model or Gaussian halo); background
   extraction (§11); star exclusion masks.
2. **Starless processing** (`--starless-process`): split starless layer (NN
   `star_n2n` or inpaint), denoise only the starless layer, re-add stars.
3. Denoisers: bilateral (`--denoise-bilateral`), **ACDNR** (adaptive, sigma
   1.5, k 3, chroma boost 2), **directional wavelet denoise** (curvelet-ish,
   cycle-spins, variance stabilization, noise-flatten by coverage), **NN
   Noise2Noise** (`--denoise-nn`), **anisotropic diffusion** (Perona-Malik,
   20 iters, auto kappa). All take the star mask.
4. NN deconvolution (`--deconvolve nn` — trained deconvolver, blend 0.75 with
   denoiser, PSF-tilt equalization; `--deconvolve` = Richardson-Lucy / blind
   PSF / TV / sparse with star-protection mask to stop ringing).
5. SCNR (green, amount 1.0); photometric gray-locus calibration (skipped if
   Gaia-calibrated).
6. **`--star-reduce`** (`star_reduce` step): arguably star reduction.
7. **Multiscale local contrast** (`--local-contrast`, strength 0.7) on starless
   layer if present.
8. `sky_neutralize` (background extraction toggle) etc.
- Star removal (`star_removal.py`): `remove_stars` (:111) inpaints stars by
  **normalised convolution** of local background (Gaussian fill σ = max(6,
  1.5·max star disk), per channel, denom = blurred keep-mask); `build_star_mask`
  uses FWHM-scaled disks (radius_scale 1.8); safety cap on masked area.
- Preview stretches: linear, arcsinh, GHS, masked, multiscale, SETI, CLAHE,
  noisefloor; **layered stretch** = starless layer + stars.

---

## 13. Streaming / live stacking (`--stream`, `--live`)

`stream_stack.py` — two-pass O(1)-RAM genuine streaming for a complete
directory: **Pass A survey** loads/calibrates/debayers/analyzes each frame once,
writes calibrated RGB to a disk memmap cache (reusing `_MemmapManager`), keeps
only lightweight FrameRecord in RAM. **Pass B fold**: read cached RGB back,
register vs fixed reference (score-argmax reference in v1; cascade: blind star
match → pyramid/FFT), warp, fold into **running Welford (mean, M2, n_acc)**
with online sigma-clip (`online_sigma_clip_seed_burnin` / `_fold_frame`,
stacking.py:880-1003; burn-in window default 10 frames; min samples before
rejection = 3; coverage masks exclude unwarped pixels; Rust kernels fold.rs).
Then same Phase 4 + output. Limits documented: no elastic/drizzle/patch, hard-
limit-only gate, sequential. `live_stack.py` extends this to a growing watched
directory.

---

## 14. GPU/CPU split, Rust kernels, file formats

- **GPU = CuPy** (`gpu_context.py`, `GpuContext`, `xp`/`xndimage` dispatch).
  Used for: registration FFT cross-correlation (worker cap by VRAM,
  `GPU_FFT_WORKER_MB`), alignment warps when no native Rust warp or elastic
  fields, Phase-1 processing (`--gpu-phase1`). Native Rust kernels run on CPU
  even with `--use-gpu` (registration.py:1986-1988). Graceful fallback to CPU
  everywhere; CUDA-OOM hook.
- **Rust kernels (`ext/astro_native`)** — the workhorse for the hot loops:
  - warp.rs: `warp_affine_lanczos3` (+ `_into` in-place variant) — true
    Lanczos-3, separable fast path when no rotation.
  - combine.rs: all per-pixel combiners (sigma_clip, percentile, ESD with
    Grubbs LUT, linear_fit, ivw + sigma, median, patch_weighted_sigma fused),
    row-parallel streaming, center/spread MAD, online burn-in/fold.
  - drizzle.rs: `drizzle_accumulate_lanczos3` (fused warp+weight+accumulate),
    `drizzle_splat_frame` (area-overlap), `cfa_drizzle_frame`.
  - coadd.rs: `proper_coadd_prep` (+rows/scatter/tile variants), `proper_coadd_accum32`.
  - wavelet.rs: db4 DWT2/IDWT2 (AVX2 row path).
  - debayer.rs (RCD), cfa_equalize, background.rs, calibrate.rs, codec.rs
    (LZ4 frame compression), detect.rs (matched filter), filters.rs, hotpix.rs,
    moving.rs, photometry.rs, psf.rs, quality.rs (`validate_frame_stats`,
    `frame_sky_noise`), rcd.rs, registration.rs (FFT phase correlation), stats.rs,
    trails.rs, transient_triage.rs, pca.rs, nn.rs.
- **File formats**: input FITS (io_fits.py), SER (io_ser.py), RAW (io_raw.py),
  TIFF (io_tiff.py), XISF (io_xisf.py writer). Output FITS (channels-first
  float32, `RAWSTACK=True`), TIFF (float32, planar separate), XISF, JPG
  preview. Session info.json (Origin capture app) drives WCS/Bayer/GPS.

---

## 15. dwarf3 (scriptable pipeline)

- License MIT (2025 Olivier Vitrac). Structure: `src/dwarf3/{align,cache,cli,
  color,config,debayer,io,processing,quality,report,stack,backend}.py`. Docs:
  `docs/METHODS.md` (detailed) + README.
- Flow: discovery (exclude `failed_*`, `stacked-*`) → explainable scoring
  (background median/MAD noise, saturation fraction, star proxy connected
  components; score = (1+star)/(noise·(1+10·sat)·(1+bg)); keep top
  `keep_fraction=0.92` ≈ DWARF 3 internal 470/510) → debayer → registration →
  sigma-clip → color.
- **Unique features**:
  1. **Bayer-domain stacking (EQ mode, auto-detected)**: if field rotation
     <0.1°, round shifts to even pixels (`Δ = 2·round(Δ/2)`) → stack the raw
     RGGB planes (integer shifts only) → debayer once after stacking. "No
     interpolation until the end" = maximum sharpness/color fidelity.
  2. **Robust EQ**: apply affine transforms to the 4 separated Bayer planes,
     stack planes, demosaic once — handles residual rotation at full res.
  3. Alt-Az mode: debayer first, full affine registration (astroalign triangle
     matching), **mask-aware stacking** (weight by validity mask; coverage map
     output), edge feathering.
  4. Determinism/traceability: identical inputs → identical outputs, every
     rejection logged, transforms persisted to JSON, `run_manifest.json`.
  5. Color: Bayer auto-compensation (channel medians of background → gains,
     clamped 0.5-2), gray-world WB, **CCM 3×3 camera→sRGB presets** (rich/
     vivid/ha_emission; rich matrix rows sum to 1), SCNR, LAB tuning; asinh /
     two-stage stretch.
- Not present vs OriginStack: no memmap streaming, no drizzle/CFA drizzle, no
  proper coadd, no plate solve/color calibration vs Gaia, no GPU. Python +
  numpy + astroalign + cv2.

---

## 16. MapStacker (brief)

Closed-source; only binary releases (`a26413768/map_stacker-releases`, README
only) + marketing site. Lunar/planetary lucky-imaging SER stacker, native
Windows/Linux/macOS, English + Traditional Chinese. Features per README:
**multi-alignment-point (AP) mesh-warp local registration** (corrects local
seeing distortion), automatic quality ranking + top-% selection, manual
reference/frame rejection, RGB channel alignment + drizzle upscaling, batch,
SER input incl. debayer. Nothing to copy from code (source private); concept of
multi-AP mesh warp ≈ OriginStack's patch registration + elastic fields.

---

## 17. Concrete adoption notes for AstroStack

High-value, directly portable ideas (OriginStack is GPL-3.0-or-later — code
must not be copied into AstroStack without relicensing; recipes/ideas are free):

1. **Memory model**: `FrameStore` RAM-vs-memmap with 0.20 reserve + prefer-disk
   for Phase-1 arrays + prefer-RAM for aligned stack; LZ4 per-frame compression
   on disk; banded combine of disk stacks; tiled combine with adaptive tile
   size; disk-backed rejection masks. This is the single biggest "stack 1000
   frames in 1 GB" enabler.
2. **Warp: one affine per frame straight into the output grid** for both
   normal stacking and drizzle (compose crop+upscale into M/off) — no separate
   aligned intermediate.
3. **Drizzle kernels**: Wiener-regularized PSF inverse-filter kernel table
   (with the honest double-blur warning), Magic kernel base form, pixfrac
   footprint shrink, IBP refinement. Easy to implement with existing scipy
   affine_transform.
4. **Proper coadd recipe** is fully specified above (per-frame elliptical
   Moffat fit + F_j + s_j; Fourier combine) — the single most underused
   algorithm in stackers; beats weighted mean on variable seeing.
5. **CFA drizzle**: splat raw Bayer samples; needs RCD/Malvar debayer that
   preserves raw samples.
6. **Gaia-based solar colour calibration** (Theil-Sen B/R, G/R vs BP−RP, G2V
   white, clipped-core protection) — a clear differentiator and cheaper than
   plate-solve-per-stack via the local tile index.
7. **Local Gaia plate solve** in Python (image stars + rigid match + iterated
   affine NN) with a small banded tile index — replaces astrometry.net/ASTAP
   dependency.
8. **Patch-weighted lucky imaging** (Brenner grids sampled bilinearly) and
   **wavelet-domain combine** for faint structure.
9. **Quality gate with hard-limit → statistical → percentile stages**; quick
   vs full metrics; matched-filter star detection.
10. **Adaptive residual gate** (FWHM/SNR-scaled threshold + session-relative
    fallback) — avoids the "144/145 frames rejected" failure mode.
11. **Streaming stack**: two-pass with disk RGB cache + Welford online
    sigma-clip (no per-frame full-stack array needed).
12. **AstroStack-specific**: OriginStack assumes channels-last RGB intermediate;
    AstroStack's CLI is channels-first — keep the existing transpose boundary.
    The `--merge` multi-night combine (star-aligned proper coadd across
    sessions, merge.py) is another strong feature to match.

### Unique/notable vs Siril
- Siril has no drizzle (re-encoded in 1.3 as "resample/drizzle"-adjacent?),
  no proper coadd, no CFA drizzle, no Gaia-local plate solving, no NN
  denoise/deconv, no patch-weighted lucky imaging, no streaming. Siril's CLI
  is scriptable but not a library; OriginStack is a Python library with a
  per-run auto-advisor and checkpoints. dwarf3 is the reproducibility exemplar
  (deterministic + full audit trail) — a cheap, high-value goal for AstroStack.
