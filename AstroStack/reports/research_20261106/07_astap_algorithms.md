# ASTAP — Algorithm Deep-Mine Digest

Source: mirror clone of `CanardConfit/ASTAP` (SourceForge primary) at `reports/research_20261106/_src/astap/`.
Commit `9c056562` (2026-11-03), version `2026.11.01`, Object Pascal / Lazarus / Free Pascal.
License: MPL-2.0 (`LICENSE`). Total Pascal LOC: ~171k (incl. duplicated CLI copies in `command-line_version/`; the GUI + CLI solve share algorithms).
All `file:line` refs below are relative to the clone root.

---

## 1. Plate solving (flagship)

Pipeline: bin → star detect → quads → (spiral × threads) → 1st pass affine fit → re-seed → 2nd pass with full image → optional SIP.
Headless entry: `solve_image` (`unit_astrometric_solving.pas:1517`).

### 1.1 Star detection (`unit_star_align.pas:1365` `find_stars`, inner `find_stars_routine:1377`)

- Inputs: mono image; background/noise already measured via sigma-clipped histogram (see §6), plus manual `hfd_min`, `max_stars`.
- **Detection**: pixel > `backgr + detection_level`; requires ≥3 of 8 neighbours in a 3×3 box above `backgr + detection_level_around` (hot-pixel rejection).
- **4 retry passes** with decreasing thresholds (`:1483-1539`):
  1. `detection_level = head.star_level`, around-level `6*noise` (only if star_level > 30·noise)
  2. `star_level2`, around-level `4*noise`
  3. `30*noise`, around `4*noise`
  4. raster: 12×12 (aspect-scaled) tiles, per-tile local `SigmaClippedMeanFromHistogram`, `detection_level = 5.5*noise`, around `2.2*noise`, `snr_min` lowered 10→7
- Per candidate: `HFD()` measures centroid/SNR; keep if `hfd<=30`, `snr>snr_min`, `hfd>hfd_min`.
- **Duplicate suppression**: mark disk of radius `3*HFD` as occupied (`:1421-1432`).
- If more than `max_stars` (default **500**) survive, keep brightest by SNR histogram with sqrt-scaling (`get_brightest_stars:1183`).
- **HFD measurement** (`astap_main.pas:17028`):
  - Annulus (radius rs=14 px default, width 3 for high precision / 1 fast) → median background `star_bg`, MAD→SD (`mad*1.4826`), floor 1.
  - Signal = `> 3*sd` above bg; centroid = flux-weighted center of gravity (not 2D Gaussian!); iteratively shrink aperture until ≥2/9 of box pixels illuminated ("boxed") to shed companion stars (`:17104-17144`).
  - Sub-pixel bilinear sampling; histogram in radius from centroid; aperture stops at ≤10% of peak ring count (`:17173-17180`).
  - `HFD = 2·Σ(val·r)/Σval` (Kazuhisa Miyashita method, `:17210-17214`), clamp `hfd>=0.8`.
  - `FWHM = 2·sqrt(pixels_above_halfmax/π)`.
  - `SNR = flux_e/sqrt(flux_e + r²π·σ_bg²)` (`:17253`), optional ADU→e⁻ via gain·binning².
- **Binning** (auto): 1× if height ≤2500, else 2× (`report_binning_astrometric:605`); solve additionally ensures scale ≥1.5″/px.

### 1.2 Quad construction (`unit_star_align.pas:591` `find_quads`)

- For each star, find 3 nearest neighbours; X-presorted with bandwidth `2√N` (`:637`).
- Build 6 pairwise distances, sort descending d1..d6; hash code = `(d1, d2/d1 … d6/d1)` (`:840-851`).
- Dedupe via integer-sum key hash grid (rounded x+y per star) (`:723-748`).
- Sparse star counts → `find_many_quads` with group sizes 5/6/7 for N<60/30/15 (`:605-621`).

### 1.3 Matching: `find_fit` / `find_fit_using_hash` (`:875`, `:1007`)

- Ratio match: all five ratios within tolerance (default **quad_tolerance = 0.007**, `unit_stack.lfm:2663`).
- Brute force (<120 quads) or hash-binned (≥120; bin = `Trunc(ratio1/tol)`, ±1 neighbour bin).
- Scale check: median of `d1_image/d1_db`; drop quads with `|ratio−median| > tol·median` (`:951-976`).
- Keep matches only if ≥ minimum_count (3 for solve, 6 for stacking).

### 1.4 Solution (plate constants) — `find_offset_and_rotation` (`:1805`)

- LSQ **6-parameter affine**: for matches, A = [x y 1] over quad centers; solve per axis `X_ref = a·x+b·y+c` via `lsq_fit` (`:73`) — QR by Givens rotations, back-substitution.
- `clip_and_refit` (`:1758`): one re-fit after dropping matches with residual >20 px.
- Sanity gates: x/y scale ratio ∈[0.9,1.1]; skew (sine of axis non-perpendicularity) <0.04 (~2.2°) (`:1850-1863`).
- **Second pass** (`solve_image` loop `:1765-1890`): re-seed at computed center, re-run with database stars clipped to image boundary (2025 change, `:1149-1166`) for maximum accuracy.

### 1.5 Search strategy

- Square spiral around seed (RA,Dec), step = FOV² (wide-field DB: step=0.1·FOV), radius default **20°** (`unit_stack.lfm:2501-2519`); pole-aware RA step scaling (`make_position:988-1080`).
- Oversize factor for database field: 2 below 35 stars, 1 above 140, `2√(35/N)` in between (`:1720-1724`).
- **Threads**: `ring_threads` (`:982`) → ring0:1, ring1:4, ring2:8 … capped at `GetSystemCoreCount` (physical cores, ≤64; `solve_thread_count:954`). Workers claim spiral positions; lowest-index solution wins (`:1186`); early stop once best < current index.
- Auto-FOV loop: try 9.5°→0.38° (W08: 90°→12°), /1.5 each iteration (`:1617-1633`).

### 1.6 WCS output (`:1902-2008`)

- CRPIX = image center; CRVAL = solved center from affine at center.
- CDELT1/2 = row norms of affine; CROTA from position angle of one-pixel offsets; flip detected by determinant sign (`:1871`); CD matrix built from CDELT·CROTA (`:1934-1937`).
- Optional **SIP**: `add_sip` (`:652`) → `Calc_Trans_Cubic` (`unit_calc_trans_cubic.pas:385`): 10-coefficient cubic per axis (normal equations + Gauss pivot), computed in ~50 ms.
- Header keywords: `PLTSOLVD`, `HFD_MEAN`, `COMMENT 7` (solve time + offset), `WARNING`.

### 1.7 Star database (H18 family) — `unit_star_database.pas`

- Formats: **290** areas (~9.53° tiles) and **1476** areas (~5.14° tiles, ring layout `:106-153`); plus **W08** wide-field single file (mag≤8, full sky, loaded to RAM as `single` array).
- Records: 5-byte (RA 3B, DEC 2B; DEC high byte packed into preceding magnitude record) or 6-byte (adds B−V×50 `shortint`); resolution RA ~0.077″, DEC ~0.039″ (`:162-175`).
- Sorted bright→faint in 0.1 mag groups; magnitude marker record (`ra=$FFFFFF`) sets current magnitude (`:157-159`, `:3372-3377`).
- Read = linear skim with per-field skip via `ΔRA·cosδ` filtering (`read_star:3282`, `:3412-3415`); 122 880-byte block cache shared across threads (`:2873-2875`, `tile_block:3072`); up to 4 tiles per read via `find_areas` (`:2705`).
- Star count per field scales with FOV² · database density; brightest-first read guarantees same visible set as image.

---

## 2. Stacking (`unit_stack_routines.pas`, `unit_stack.pas`)

### 2.1 Calibration — `apply_dark_and_flat` (`unit_stack.pas:12895`)

- Master dark matched by exposure+temperature (renewed on change); subtract threaded (`calibrate_image`).
- Dark normalization factor from central 16×16 block; datamax corrected.
- Flat: normalized to central 16×16 mean; OSC flats get per-Bayer-color normalization (4 quadrants) + warning if >2× imbalance; mono divide; gain clamped [−4,4] to suppress dead areas (`:12963-13032`); `CALSTAT` header tracks applied D/F/B.

### 2.2 Registration

- Star alignment: identical quad/solve machinery, min. 3 quads, tolerance 0.007 (`:1177`).
- Astrometric alignment: WCS→affine vector (`astrometric_to_vector:117`); optional solar-drift compensation (`:803`).
- Warp = inverse mapping, bilinear interpolation, weight accumulation (`unit_threaded_stacking_mean.pas:19-106`): `dest += (src − background)·weightF`, `weight += weightF`; background subtracted per frame before adding.

### 2.3 Modes

- **Average** (`stack_average:1050`): accumulate, then `dest/weight`; pedestal = max(500, backgr) to keep noise ≥0 (`:1167`).
- **Sigma clip** (`stack_sigmaclip:1261`): pass 1 collects weighted mean+variance (one-pass Welford-style sums, `stack_arrays_variance`); pass 2 keeps sample iff `(val−mean)² < sd_factor² · variance` (`unit_threaded_stacking_combining.pas:109`), variance floor 1 ADU²; default **sd_factor=2.0** (`unit_stack.lfm:1274-1288`).
- **LRGB** (`stack_LRGB:330`): 3×3 color-matrix combine (user rr/rg/rb… factors), 7-channel input [R,G,B,R2,G2,B2,L].
- **Mosaic** (`stack_mosaic:869`): stitching with overlap blending, max background deviation, optional equalize-background, SIP/vector aware.

### 2.4 Frame filtering

- HFD >90 → excluded; quality = `nrstars/sqr(hfd·binning)`; frames below `mean − sd_factor·σ` auto-unchecked (`unit_stack.pas:1657-1718`); best frame marked.

### 2.5 Background/equalizing

- Background = mode/peak of histogram; noise via `SigmaClippedMeanFromHistogram` (`unit_star_align.pas:1272`): clip at `mean−3σ` low / `+2σ` high, iterate until convergence 0.1 (`:1282-1359`).
- Manual/auto equalize: `artificial_flatV1/V2` (box/gradient removal), background subtraction, gradient removal via two-point planar fit interpolation.

---

## 3. FITS viewer

- **Stretch**: asinh `stretch_c[i]=asinh((i/65535)·S)/asinh(S)`, S ∈ {2…800}, default off; color = stretch luminance only, keep RGB ratio (`astap_main.pas:12598`, `:8776-8785`).
- **Swipe**: left-drag pans image+markers (`:17627`); blink in stack menu (aligned via solve, `align_blink`).
- **CCD inspector** (`unit_inspector_plot.pas:130`): same star detection + HFD; produces median-HFD per 3×3 field zones, tilt/flatness via `measure_star_aspect` (`:883`), contour/Voronoi/vector maps of HFD, background maps; outliers filtered (`filter_hfd:700`).
- **Annotations** (`unit_annotation.pas`): deep-sky (deep_sky.csv), variable stars (GCVS), solar system (MPC ephemerides, `unit_ephemerides.pas`), star circles sized by magnitude.

---

## 4. Photometric calibration vs Gaia (Johnson V / Gaia Bm)

- **Zero point** (`unit_annotation.pas:2085-2448`): for each Gaia star in field (database magnitude), measure flux with HFD photometry aperture (default 5×HFD, annulus background, 3σ threshold, sub-pixel); require SNR>30, HFD∈[0.8,15), unsaturated (9-neighbour < datamax−1000).
  - `flux_ratio = flux / 10^((21−mag)/2.5)`; `MZERO = 21 + 2.5·ln(mean_ratio)/ln(10)` (`:2366-2367`); magnitude = `MZERO − 2.5·log10(flux)`.
  - With V50 dual-band DB and B filter: use `mag = V + (B−V)` (`:2154-2157`).
  - Limiting magnitude at SNR=7: `flux_7 = 7·√π·median(HFD·σ_bg)` with aperture correction `1−exp(−0.5·(apert·2.3548)²)` (`:2424-2437`).
- **Gaia → Johnson-Cousins/SDSS** (`unit_online_gaia.pas:33` `transform_gaia`, DR3 relations, x=BP−RP):
  - `V = G + 0.02704 − 0.01424x + 0.2156x² − 0.01426x³` (valid x∈[−0.5,5])
  - B via Tycho: `B = V + 0.850·(BT−VT)` with BT/VT polynomials; R, I, SDSS g/r/i similar cubic/quartic polynomials with validity ranges.
  - Quality gate: `(BPflux+RPflux)/Gflux` < 4 unless G>BP (`:59`).
- MullAAVSO differential photometry with Gaia ensemble: `m_var = 21 − 2.5·log10(ratio·flux_var)`; error from SNR and check-star scatter (`unit_aavso.pas:2444+`).

---

## 5. Threading/parallelization

- `unit_mtpcpu.pas`: `GetSystemCoreCount` (affinity-aware); solve threads = physical cores (hyper-threading excluded, measured), cap 64 (`solve_thread_count:954-969`).
- Spiral search: parallel workers + critical-section position claims + deterministic stop-at index.
- Stacking/calibration/demosaic/blur/mosaic: row-partitioned `TThread` pools with `Min(cores, height)` (`unit_threaded_stacking_mean.pas:126`, etc.); master flat/dark also threaded.
- Database tiles: shared block cache, pinning per thread (``:_star_database.pas:3443`).

---

## 6. What ASTAP has that Siril / AstroStack lack (adoption notes)

| Capability | ASTAP implementation | AstroStack adoption note |
|---|---|---|
| Solver speed | Bright-then-field-limited DB skim + quad hash + 2-pass + ring-parallel spiral | Port quad+hash matching (§1.2-1.4); iterative refinement pass; this is the biggest win — plate solve in ~0.3-2 s |
| Integrated catalog | H18 (1476/290) Gaia DR3 binary DB, 0.077″/0.039″ | Build from Gaia DR3 via `star_database_creation/` tools (zip sources in repo); 5-byte records + block cache are simple to reimplement in Python/numpy |
| CCD inspector | HFD map, tilt/aspect, contour/Voronoi, background maps | Reuse AstroStack HFD/star-list; add grid-median visualization; cheap |
| Photometric calibration | MZERO from Gaia ensemble + DR3 transforms | Add to `export.py`/pipeline; the mzero math (§4) is ~20 lines |
| Astrometric stacking | WCS-based alignment incl. SIP, solar-drift, ephemeris alignment | AstroStack has WCS from `fits_io`; apply affine from solver instead of star match |
| Mosaic + equalize background | Stitch with overlap + artificial flat | Not present; medium effort |
| Viewer stretch | asinh luminance-preserving | Replace/adjust current stretch; keep shared luminance (matches AstroStack gotcha) |
| Wide-field solve | W08 full-sky in-memory DB | Useful for ultra-wide/quick tests |
| Quality filter | `nrstars/sqr(hfd·binning)` outlier removal | Directly portable to AstroStack stacking; note Siril/fit filtering is weaker |

Key portable recipes, in priority order: (1) quad+hash matching + 6-param LSQ + clip/refit; (2) magnitude-sorted DB skim with block cache; (3) HFD with annulus-MAD background, sub-pixel centroid; (4) sigma-clip stack with one-pass variance; (5) MZERO Gaia calibration; (6) asinh luminance-preserving stretch.

---

## 7. Numeric defaults table

| Parameter | Default | Source |
|---|---|---|
| quad_tolerance | 0.007 | unit_stack.lfm:2663 |
| max_stars (solve/stack) | 500 | unit_stack.lfm:2597-2619 |
| search radius | 20° | unit_stack.lfm:2501-2519 |
| downsample auto | 1× (2× if H>2500) | unit_astrometric_solving.pas:605 |
| sd_factor (sigma clip) | 2.0 | unit_stack.lfm:1274-1288 |
| pedestal | max(500, backgr) | unit_stack_routines.pas:1167 |
| HFD annulus | 14 px (3/1 width) | astap_main.pas:1408 |
| detection SNR min | 10 (7 faint pass) | unit_star_align.pas:1476/1513 |
| max HFD accepted | 30 px | unit_star_align.pas:1409 |
| SIP order | cubic (10 coeff/axis) | unit_calc_trans_cubic.pas:55-60 |
| solve threads | physical cores (≤64) | unit_astrometric_solving.pas:954-969 |
