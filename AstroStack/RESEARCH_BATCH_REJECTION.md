# Research: Hierarchical / Batch Stacking vs. Pixel-Rejection — How Production Stackers Actually Do It

*Researched 2026-11-05/06 via web + primary sources (source code of Siril, DeepSkyStacker, SWarp, LSST pipe_tasks; official docs and release notes; archived PixInsight reference documentation). Every claim below is either verified against a fetched page/source (marked VERIFIED, with the source) or explicitly marked UNVERIFIED.*

---

## 1. Executive answer to the owner's question

**Does hierarchical stacking ("stack batches into intermediate masters, then stack the masters") structurally break sigma-clipping rejection?** Yes, in three distinct, well-understood ways — and the industry answer is to *not* reject hierarchically at all:

1. **Dissolution.** Sigma clipping at the final stage sees master values, not frame values. A satellite trail present in `k` of `n` frames of a batch contributes a fraction ~`k/n` of its brightness to the master. If `k` is small the trail is already diluted and partially absorbed into the final statistic; if `k` is large (or the batch is small, e.g. `n=3..6`), the trail *becomes* the master's median/sigma and passes the final clip untouched.
2. **Loss of statistical power.** Rejection power grows with the number of independent samples. Going from e.g. 300 frames to 10 masters shrinks the sample per pixel by 30x. At **N=2 (master + new frame), sigma clipping has exactly zero discriminative power** — the median of two values is their mean, so both deviate symmetrically from it. Siril's own live stacking is the in-the-wild proof: it stacks the running master against each incoming frame two-at-a-time **with pixel rejection disabled entirely** (see §2.4).
3. **Statistic invalidation.** Even with correct weights, the per-pixel sigma across masters is not the per-pixel sigma across frames: masters carry averaged, correlated noise and per-batch normalization differences. Clipping thresholds tuned for frame-level statistics mis-calibrate at master level.

**How every surveyed production system avoids the problem:** none of them rejects hierarchically. All out-of-core stackers — Siril (row/row-block buffers), DeepSkyStacker (temp "part files" per frame, scan-line combination), PixInsight (per-image row read buffers), SWarp/ESO/DES (line multibuffers), LSST (2000×2000-pixel stack subregions) — stream **rows/tiles of ALL frames simultaneously**, so the per-pixel statistic at every output pixel is computed with *full visibility of every frame's value*. Memory is bounded by `#frames × (tile/row size)`, not by `#frames × (full image)`. Rejection is exact regardless of frame count.

Where incremental (truly frame-at-a-time) stacking is unavoidable (live stacking), the surveyed systems either (a) drop pixel rejection and use running sums/means with per-frame weights (DSS Live, Siril Live) or (b) keep re-stacking from stored frames (DSS Live's "file stacker" mode). No production system does incremental *robust* (median/MAD) rejection with running statistics only, because exact mergeable median/MAD does not exist without storing per-pixel samples or an exact histogram (§5).

**Design implication for AstroStack:** the out-of-core tiled design already implements the production pattern (tiles span all frames). Batch-to-master stacking should be treated as a *last resort for extreme memory pressure*, and if used, must carry per-master frame counts (`n_i`) as weights (the Siril `nbstack` weight exists for exactly this case), must reject at the batch stage too, and the final stage should use count-weighted statistics — with the documented caveat that small-batch trails will survive. A strictly better option for the final stage is merging approximate quantile sketches (t-digest/GK) per pixel instead of master values (§5).

---

## 2. Siril

### 2.1 Rejection algorithms (VERIFIED — docs + source)

From the official stacking documentation ([siril.readthedocs.io, stable, "Stacking"](https://siril.readthedocs.io/en/stable/preprocessing/stacking.html)) and the `stack` command reference ([Commands, stable](https://siril.readthedocs.io/en/stable/Commands.html)) — rejection applies to *average stacking with rejection*; median stacking has no rejection:

- **Percentile Clipping** — "this is a one step rejection algorithm ideal for small sets of data (up to 6 images)" (docs/tutorial text)
- **Sigma Clipping** — "an iterative algorithm which will reject pixels whose distance from median will be farthest than two given values in sigma units (σ_low, σ_high)"
- **MAD Clipping** — same as sigma clipping but uses the Median Absolute Deviation; "generally used for noisy infrared image processing"
- **Median Sigma Clipping** — rejected pixels are *replaced by the stack's median value* instead of being excluded
- **Winsorized Sigma Clipping** — more robust outlier detection (Huber); the CLI default
- **Generalized Extreme Studentized Deviate Test (ESD/GESDT)** — "excellent performances with large dataset of more 50 images"
- **Linear Fit Clipping** — fits y = ax + b per pixel stack, rejects outliers; good "with sky gradients with differing spatial distributions and orientations. These algorithms are very efficient to remove satellite/plane tracks." (tutorial text)

CLI: `stack seq rej {n[one]|p[ercentile]|s[igma]|m[edian]|w[insorized]|l[inear]|g[eneralized]|ma[d]} sigma_low sigma_high`. Rejection maps (`-rejmap[s]`) show per-pixel rejection counts; the docs note: "We can very clearly see the trace of a satellite that has been removed" in a rejection map.

### 2.2 Memory model: no "sequential stacking" mode exists — full rejection is always available out-of-core (VERIFIED — source)

**The premise that Siril has a "sequential stacking" mode that forbids sigma clipping is NOT supported by any checked source.** Grepping the complete source of Siril 0.9.12 (tag archive) and current master (1.4.x/1.5.0-dev) finds *no user-facing sequential mode at all*. What actually exists:

- Modern Siril (master, `src/stacking/median_and_mean.c`, `stack_compute_parallel_blocks()`): *"median or mean stacking require that the value of each pixel from all images is available. We cannot load all images in memory ... so we prepare blocks. Blocks are a part of a channel that will be read from all images, and the stacking will be done on each pixel of the block before going to the next."* I.e. **row-block streaming over ALL frames**; every rejection algorithm stays available for any sequence length. Source: [gitlab.com/free-astro/siril, src/stacking/](https://gitlab.com/free-astro/siril/-/tree/master/src/stacking).
- Memory ceiling is user-tunable (`setmem ratio`, range 0.05–4): *"Siril will limit itself to a ratio of the amount of free physical memory and will decrease the size of work tasks if needed"*; a ratio > 1 pages to on-disk memory, "very slow and unrecommended" (0.9.12 GUI tooltip, `src/gui/siril3.glade`; `setmem` in 0.9.12 `src/core/command.c`). Old `mem_mode` config values were memory-management modes (RATIO/AMOUNT/UNLIMITED), not rejection modes.
- OS limit that does exist: *"Some operating systems limit the number of images that can be opened at the same time, which is required for median or mean stacking methods. For Windows, the limit is 2048 images."* (docs, stacking page). This is a file-handle limit, not a rejection limitation.
- **UNVERIFIED:** claims floating around the web that older Siril (≤0.9.x) had a "sequential stacking" checkbox disabling advanced rejection. Not found in 0.9.12 source or docs; possibly confusion with other software or a pre-0.9.5 version.

### 2.3 Satellite-trail "removal tool" (VERIFIED — source + docs)

- Siril has **no trail-removal tool**. What it has is **streak *detection*** (`detect_streaks` command; 1.5.0 docs page ["Satellite detection"](https://siril.readthedocs.io/en/latest/Streaks.html)): it "Detect[s] up to three streaks in the loaded image" for **satellite position measurement** (CSV output, equatorial coords if plate-solved). It operates on a **single loaded image** (i.e., a subframe or any single image), using OpenCV's **Probabilistic Hough Lines Transform** with an iteratively decreasing k·σ threshold and star suppression ("simple replacement of stars by a dark disk"). Added per ChangeLog: "Added streak detection for satellite observations (!1037)". No `inpaint`/trail-removal code exists (`ChangeLog` grep: zero hits for "trail").
- Actual trail *removal* in Siril happens **at stacking time via sigma-class rejection** (see the rejection-map satellite quote in §2.1) — the standard workflow is per-pixel rejection, not a detection tool.

### 2.4 Live stacking = running master + new frame, NO pixel rejection (VERIFIED — source)

`src/livestacking/livestacking.c` (master): for each incoming frame Siril builds a 2-image sequence (`create_seq_of_2`: running master + new frame) and calls the ordinary `stack_mean_with_rejection` path — but leaves `type_of_rejection` at `NO_REJEC` (never set in the live path; `init_stacking_args()` defaults it to `NO_REJEC`, `src/stacking/stacking.c:644`). Normalization is ADDITIVE_SCALING and the master gets **NBSTACK weighting**. Consistent CLI knob: `stack -weight=nbstack` — "to weight input images based on how many images were used to create them, useful for live stacking" ([Commands, stable](https://siril.readthedocs.io/en/stable/Commands.html)). So Siril's own incremental mode *agrees with the owner's concern*: two-input sigma clipping is useless, and it is switched off; the σ values that do appear in the live path (`sigma[0]=-1.0, sigma[1]=3.5`) belong to cosmetic (hot-pixel) correction, not stacking.

---

## 3. DeepSkyStacker (4.x / 5.x / 6.x)

### 3.1 Rejection methods (VERIFIED — official technical page + source)

Official technical info ([deepskystacker.free.fr/english/technical.htm](http://deepskystacker.free.fr/english/technical.htm)):

- **Average**, **Median** (default for dark/flat/bias masters), **Maximum**
- **Kappa-Sigma Clipping** — "This method is used to reject deviant pixels iteratively. Two parameters are used: the number of iterations and the standard deviation multiplier used (Kappa). For each iteration, the mean and standard deviation (Sigma) of the pixels in the stack are computed. Each pixel which value is farthest from the mean than more than Kappa * Sigma is rejected."
- **Median Kappa-Sigma Clipping** — like the above "but instead of rejected the pixel values, they are replaced by the median value"
- **Auto Adaptive Weighted Average** — "adapted from the work of Dr. Peter B. Stetson (The Techniques of Least Squares and Stellar Photometry with CCDs, 1989)... computes a robust average obtained by iteratively weighting each pixel from the deviation from the mean comparatively to the standard deviation"
- **Entropy Weighted Average (HDR)** — German/Jenkin/Lesperance 2005; "very CPU and memory intensive"

Source-code confirmation (`DeepSkyStackerKernel/MultiBitmapProcess.cpp`): methods `MBP_AVERAGE, MBP_MEDIAN, MBP_MAXIMUM, MBP_SIGMACLIP, MBP_ENTROPYAVERAGE, MBP_AUTOADAPT, MBP_MEDIANSIGMACLIP, MBP_FASTAVERAGE`, implemented per pixel via `KappaSigmaClip(vValues, m_fKappa, m_lNrIterations, ...)`, `MedianKappaSigmaClip(...)`, `AutoAdaptiveWeightedAverage(...)` ([github.com/deepskystacker/DSS](https://github.com/deepskystacker/DSS)).

### 3.2 Memory model (VERIFIED — source)

Batch stacking is out-of-core via **per-frame temp part files**: each registered/calibrated frame is written to a `CBitmapPartFile` (row-range strip file); `CMultiBitmap::GetResult()` then reads the part files and combines scan-line by scan-line (`SetScanLines`, `CCombineTask(startRow, endRow, ...)`) computing kappa-sigma per pixel over **all frames' values** (`MultiBitmapProcess.cpp` comments note file reading is ~7% of time). So DSS keeps full-visibility rejection with disk-backed memory — same pattern as Siril/SWarp.

### 3.3 Satellite trail detection — does not exist (VERIFIED — release notes)

**The premise of a "newer DSS satellite/plane trail detection feature" is not supported.** All release notes on the official GitHub ([github.com/deepskystacker/DSS/releases](https://github.com/deepskystacker/DSS/releases), 5.1.0 (2023) → 6.2.3-Beta3 (2026-10), 23 releases checked) contain **zero** satellite/trail-detection features (only unrelated "Trailing end-of-line" bug-fix wording). Community guidance is to rely on kappa-sigma rejection or drop affected frames ([DeepSkyStacker groups.io thread](https://groups.io/g/DeepSkyStacker/topic/removing_satellite_or/90053294)). "Trail Detection Sensitivity / Remove Satellite Trails" settings seen in social posts belong to **Seestar** smart-telescope apps, not DSS (per search-corroborated reports — secondary, UNVERIFIED detail).

### 3.4 Live stacking = pure running sum, no rejection at all (VERIFIED — source)

`DeepSkyStackerKernel/RunningStackingEngine.cpp::AddImage()`: loads the new frame, applies `RemoveHotPixels` (cosmetic only), then **adds** its (bilinearly resampled, background-calibrated) pixels into a float accumulator bitmap: `fPreviousRed += red * Pixel.m_fPercentage; ...`. There is **no kappa-sigma, no median, no outlier rejection anywhere in the running engine** (grep: zero rejec/median/kappa hits in `RunningStackingEngine.*`). The public bitmap is the normalized running average. So with only running statistics, DSS Live deliberately gives up outlier rejection — exactly the failure mode the owner worries about — and mitigates it only per-frame (cosmetic correction, star-based frame QC) and by the user re-stacking stored frames afterwards. Secondary corroboration: users report live-stack artifacts that disappear when re-stacked in full DSS ([Cloudy Nights: "Livestack vs traditional stacking"](https://www.cloudynights.com/forums/topic/676528-livestack-vs-traditional-stacking)).

---

## 4. PixInsight ImageIntegration

### 4.1 Rejection algorithms (VERIFIED — official reference doc, archived 2019 snapshot; plus release notes)

Official reference ([archived ImageIntegration.html](https://web.archive.org/web/2019/https://pixinsight.com/doc/tools/ImageIntegration/ImageIntegration.html)) summary text: **"Seven pixel rejection algorithms: min/max, percentile clipping, sigma clipping, Winsorized sigma clipping, averaged (Poisson based) sigma clipping, linear fit clipping and CCD noise model rejection"**, plus "Asymmetric pixel rejection... Range rejection to exclude too dark and saturated pixels. Separate normalization for the pixel rejection and pixel combination processes. Pixel rejection maps automatically generated." Post-2019 additions, per official release notes:

- **Generalized ESD (Extreme Studentized Deviate) test** — added/improved in [1.8.8-6](https://pixinsight.com/forum/index.php?threads/pixinsight-1-8-8-6-released.15028) ("much faster... ESD runs now essentially at the same speed as Winsorized sigma clipping"); ESD's `outliers` parameter "defines an upper bound for the number of outliers ... in each pixel stack" (forum-documented, secondary).
- **Biweight location pixel combination** (implicit rejection) — [1.9.6 "Lockhart" notes](https://pixinsight.net/dev/index.php?articles/pixinsight-1-9-6-lockhart-released.28/): "A new Biweight location pixel combination rejects outliers implicitly, with practically the statistical efficiency of the mean... When rejected samples carry more than 10% of the weight of a pixel stack, the combination blends into the weighted average, so star cores are not fragmented."
- **"CC-clip" (correlation-coefficient clipping)** — mentioned by secondary sources as a recent addition; **UNVERIFIED** (not found in any official release note or doc page I could fetch).
- Community algorithm-selection guidance by frame count (forum tutorials/cribsheet): percentile clipping for very small stacks (~≤10), sigma/winsorized for ~10–20, averaged sigma / linear fit for larger stacks and gradient-contaminated data ([forum: "Rejecting data – which algorithm?"](https://pixinsight.com/forum/index.php?threads/rejecting-data-which-algorithm.2437), [Jim's Cribsheet](https://pixinsight.com/forum/index.php?attachments/pixinsight-cribsheet-rev10-pdf.2853)).

### 4.2 Large-scale pixel rejection — trails rejected AT INTEGRATION (VERIFIED — official announcement)

Introduced in PixInsight 1.8.5 (May 2017), announced by Vicent Peris/Juan Conejero ([forum announcement](https://pixinsight.com/forum/index.php?threads/new-in-pixinsight-1-8-5-new-large-scale-pixel-rejection.10683)):

- Purpose: "a better rejection of meteors and other 'track-like' outliers"; overcomes "large and bright spurious objects with high uncertainty borders" — demonstrated removing **plane trails, satellite trails, meteors, RBI artifacts, trailed stars in comet-aligned integrations**; treats high and low outlier structures symmetrically.
- Operates **inside ImageIntegration, alongside per-pixel rejection** (e.g. Winsorized sigma clipping), with toggles for high/low large-scale rejection and **Layers / Growth** parameters; "basically, you only have to enable it"; enables loosening the σ clip (e.g. 5–6σ) while still removing trails → "higher SNR, much better rejection of outliers".
- **UNVERIFIED:** the internal algorithm (multi-scale/structure-map details are not published in the announcement or docs I could access). 1.8.8-6 notes do confirm an "analysis phase used for large-scale pixel rejection" exists as a distinct stage ([1.8.8-6 notes](https://pixinsight.com/forum/index.php?threads/pixinsight-1-8-8-6-released.15028)).
- The separate **SatelliteTrailRemover** (RC-Astro; now bundled as a PixInsight script, "Removes or repairs satellite trails and other linear artifacts", per the [PI 1.9.4 scripts tracking thread](https://www.cloudynights.com/forums/topic/1000368-pixinsight-194-scripts-status-tracking-thread/page/5)) is a **single-image tool**: it detects candidate straight lines in the loaded image, user reviews them, then a "Repair" button inpaints along the trail ([Cloudy Nights thread](https://www.cloudynights.com/forums/topic/947299-satellite-line-repair-script)). Since it is an image operation it can be applied to subframes (pre-stack) or the final integration (post-stack); typically used on the stack or on problem frames. Internal algorithm (line detection + inpainting; Hough-like detection) — **UNVERIFIED detail**; original rc-astro.com product page is no longer online.

### 4.3 Memory model: per-image ROW buffers — never hierarchical (VERIFIED — official doc)

Archived official reference doc, Memory management section: *"working buffers used to read pixel rows. There is an independent buffer per input image. ... The default value of 16 MiB is usually quite appropriate. Decrease this parameter if you experience out-of-memory errors during integration. ... The minimum value is zero, which will force ImageIntegration to use a single row of pixels per input image."* Plus a "Stack size" parameter for "the working integration stack structure in MiB". I.e. **row-streaming across all input images with per-pixel full-visibility statistics**, memory = `#images × row buffer`.

### 4.4 Does PI ever integrate hierarchically? (VERIFIED-NO)

No hierarchical/multi-level integration mode exists in ImageIntegration (no such option in the reference doc's full parameter set, nor in any release notes checked). Stacking pre-integrated masters is a *user-level* workaround for RAM limits discussed on forums, with the known trade-offs; official large-set capability comes from the row-buffer streaming design instead. (Statements about forum consensus on master-stacking quality loss are community-level, secondary sources — e.g. [telescope.live blog](https://telescope.live/blog/removing-satellite-trails-during-stacking): trail rejection "works best with ~10+ subframes"; batch-master stacks with fewer frames retain trails.)

---

## 5. Professional survey pipelines

### 5.1 SWarp (Terapix/Astromatic; workhorse for CFHT, ESO/OmegaCAM, Euclid, DES) (VERIFIED — source)

Source ([github.com/astromatic/swarp, src/coadd.c](https://github.com/astromatic/swarp)):

- Combination types (`src/coadd.h`): `COADD_MEDIAN, COADD_AVERAGE, COADD_MIN, COADD_MAX, COADD_WEIGHTED, COADD_CLIPPED` (weighted average **with sigma clipping**), `COADD_SUM, COADD_WEIGHTED_WEIGHT, COADD_MEDIAN_WEIGHT, ...`
- Memory: **line multibuffers** — "Allocate memory for the 'multi-buffers' storing 'packed' pixels from all images for the current line(s), prior to co-addition", sized by `prefs.coaddbuf_size` (MB); `nbuflinesmax = coaddbuf_size*1024*1024 / ((2*multiwidth+3*outwidth+2*coadd_nomax)*sizeof(PIXTYPE))` with a minimum of 1 line. Input images are re-read ("Refill the buffers with new data") as output lines advance. So SWarp coadds **out-of-core, one/few output lines at a time, across all input frames** — full-visibility clipping.
- SWarp ≥1.32 added internal buffering specifically "to handle memory limits during re-gridding/co-addition" ([SWarp manual v2.16.4](https://star.herts.ac.uk/~pwl/Lucas/rho_oph/swarp.pdf)).

### 5.2 DES — SWarp + Gruen et al. (2014) clipped-mean extension (VERIFIED via multiple papers)

DES coadds use SWarp with the **"clipped mean"** algorithm added by [Gruen et al. 2014](https://academic.oup.com/mnras/article/495/4/4040/5840549) (also cited as [Fermilab PUB-17-524 / DES DM description](https://lss.fnal.gov/archive/2017/pub/fermilab-pub-17-524-ae.pdf)): "Coaddition is implemented with SWarp (Bertin et al. 2002), using a clipped mean algorithm we have added to the software (Gruen et al. 2014a), which rejects outliers from resampled frames" ([SLAC SLAC-PUB-16759](https://slac.stanford.edu/pubs/slacpubs/16750/slac-pub-16759.pdf)); "exceptionally stable to a wide range of artifacts in individual frames" ([Dell'Antonio et al. 2020, ApJ](https://iopscience.iop.org/article/10.3847/1538-4357/abb5ab/pdf)). VISIONS (ESO/VVVX) and Euclid Q1 ICL processing also use the SWarp CLIPPED mode (secondary sources). Same pattern: **all frames' resampled pixels per output pixel, iteratively clipped, streamed line-wise by SWarp**.

### 5.3 LSST/Rubin — per-patch warp stacks, subregion streaming, MEANCLIP (VERIFIED — official task docs + source)

`AssembleCoaddTask` (["AssembleCoaddTask", pipelines.lsst.io v23](https://pipelines.lsst.io/v/v23_0_0/modules/lsst.pipe.tasks/tasks/lsst.pipe.tasks.assembleCoadd.AssembleCoaddTask.html); code now split across `lsst.pipe.tasks` / coaddition packages, [github.com/lsst/pipe_tasks](https://github.com/lsst/pipe_tasks)):

- **Tiling for memory:** warps are per-tract/**patch** (the sky map patch is the memory-bounded unit); inside a patch, "Width, height of **stack subregion size; make small enough that a full stack of images will fit into memory at once**" — default `subregionSize = (2000, 2000)` pixels. Combination walks subregions over the *whole* warp stack.
- **Rejection statistic:** `statistic` config, "Main stacking statistic for aggregating over the epochs", **default `'MEANCLIP'`** (sigma-clipped mean) with `sigmaClip=3.0`, `clipIter=2`; per-pixel mask planes map clipped inputs to a `CLIPPED` coadd mask bit (`coaddBase.py: setRejectedMaskMapping` — "If a pixel is rejected due to CLIPPED, set the coadd pixel to CLIPPED").
- **True online/incremental mode exists but only for a plain MEAN:** `doOnlineForMean` (default False): "Perform online coaddition when statistic=\"MEAN\" to save memory?" — i.e. LSST keeps the online (running-statistics) variant as an explicitly non-default memory hack *that gives up clipping*. This is the survey-pipeline echo of the same trade-off: robust rejection needs all samples (or a sketch) — running means alone can't clip.

### 5.4 ESO pipelines (VERIFIED — manuals)

The HAWK-I pipeline's `hawki_img_stacking` recipe (and the VST/OmegaCAM equivalent) resamples jittered frames and coadds with sigma-clipped combination via an embedded SWarp-based engine; σ and iteration parameters are recipe config ([HAWK-I pipeline manual](https://ftp.eso.org/pub/dfs/pipelines/instruments/hawki/hawki-pipeline-manual-2.5.13.pdf)). ESO Reflex workflows invoke SWarp for the final coaddition stage. (Exact per-recipe buffer internals not inspected — manual-level claim only.)

**Survey-pipeline summary:** thousands of exposures are coadded with clipped statistics **within memory limits by (1) tiling the sky (tract/patch/strip) and (2) streaming stack subregions/lines across all frames** — two-pass (statistics then combine) happens per tile if needed, never by collapsing frames into masters.

---

## 6. Academic: mergeable / streaming statistics for robust stacking

| Tool | Exact? | Mergeable? | Memory | Verdict for pixel stacks |
|---|---|---|---|---|
| Welford running mean/var (Chan–Golub–LeVeque parallel merge) | **Exact** (mean/var) | **Yes** — "works for combining arbitrary sets A and B": `M2_AB = M2_A + M2_B + δ²·n_A·n_B/n_AB`, `δ = x̄_B − x̄_A` | O(1) | Fully sufficient for mean+σ clipping statistics at master-merge time ([Wikipedia: Algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance)) |
| **t-digest** (Dunning) | No — approximate ("part per million accuracy for extreme quantiles", "typically <1000 ppm accuracy for middle quantiles") | Yes — "digests can be merged"; map-reduce friendly | ~O(compression), few hundred bytes | Good approximate mergeable median/quantiles; tails (outliers!) are its most accurate region ([github.com/tdunning/t-digest](https://github.com/tdunning/t-digest)) |
| **Greenwald–Khanna (GK01)** | No — ε-approximate quantiles with worst-case guarantee | Yes — summaries over disjoint sets combine into a valid ε-summary | O((1/ε)·log(εN)) | Deterministic worst-case error guarantee for merged medians ([SIGMOD 2001](https://dl.acm.org/doi/10.1145/376284.375670), [PDF](https://sanjeevkhanna.org/papers/sigmod01_quantiles.pdf)) |
| **DDSketch** (Datadog) | No — relative-error guarantee | Yes — "first fully-mergeable, relative-error quantile sketching algorithm with formal guarantees"; merging does not degrade accuracy | O(1) per add, log-bucketed | Cheap mergeable quantiles for positive values ([arXiv:1908.10693](https://arxiv.org/abs/1908.10693), [VLDB](https://www.vldb.org/pvldb/vol12/p2195-masson.pdf)) |
| **P² algorithm** (Jain & Chlamtac 1985) | No — approximate | **No** (not designed to merge) | Fixed (5 markers/quantile) | Online quantile estimate for single-pass live stacking; cannot combine batch sketches ([paper](https://www.academia.edu/20523835/)) |
| Ben-Haim & Yom-Tov streaming histogram | No | Yes | Fixed k clusters | Mergeable fixed-memory quantile alternative ([JMLR 2010](https://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf)) |
| Exact mergeable median | — | Only with **exact histograms over a bounded domain** (e.g. 65 536 bins for uint16) | O(domain) per pixel | Mathematically exact but per-pixel 64 Ki×count histograms are impractical at pixel granularity; viable only per-tile for a *single* pixel region or with coarse binning |
| **Exact mergeable MAD / median** | — | **Does not exist** in sublinear memory (exact median requires order information of all samples) | — | Fundamental limitation; approximate sketches are the only merge option |
| **"One-pass winsorized sigma clipping"** | — | — | — | **No such established algorithm found** (searched; closest are iterative batch algorithms and online mean/var via Welford). Winsorized clipping is inherently at least two-phase (estimate location/scale → clip/re-estimate), or one-pass only in the Welford-statistics sense with final clip decisions deferred |

Key engineering takeaways for AstroStack:

- **Mean+variance merging is exact and free** — a two-stage pipeline can carry exact merged mean/variance (Welford/Chan) per pixel with counts `n_i`, enabling count-weighted σ at any merge depth. What it cannot give is a robust median/MAD.
- **Median/MAD are the robust pair, and they are not exactly mergeable** — if hierarchical merging is required *and* robust rejection at the final stage is required, use per-pixel mergeable quantile sketches (t-digest/GK/DDSketch). Approximation error (ppm-level for t-digest tails) is negligible vs. the noise of the rejection problem.
- **The industry consensus is to sidestep the problem**: keep all frames on disk and stream tiles across all frames (Siril blocks / DSS part files / PI row buffers / SWarp multibuffers / LSST subregions). Memory cost is `N × tile`, which for N≈10³ frames and 2000×2000 tiles is a few tens of GB — why LSST defaults to 2000×2000 subregions and allows tuning.

---

## 7. Facts table

| Stacker | Batch-stack rejection modes | Live / incremental mode | Out-of-core memory model | Satellite/plane trail handling | Trail stage |
|---|---|---|---|---|---|
| **Siril** (1.4/1.5) | Percentile (≤6 img), Sigma (iterative, vs median), MAD, Median-Sigma, Winsorized, Linear-Fit, GESDT (>50 img) | Running master + new frame (N=2), **rejection OFF**, additive-scaling norm, `nbstack` weight | Row-blocks across ALL frames (`stack_compute_parallel_blocks`); memory = free-mem ratio (0.05–4; >1 pages to disk); Windows file-handle limit 2048 imgs | **No removal tool**; `detect_streaks` (OpenCV **Probabilistic Hough**, single image) is for satellite *position measurement* only; trails removed by σ-class rejection at stacking (visible in rejection maps) | Integration (rejection); detection tool = per-image |
| **DeepSkyStacker** (4.2.6/5.1/6.2) | Average, Median, Max, Kappa-Sigma (iterative), Median Kappa-Sigma, Auto-Adaptive Weighted (Stetson), Entropy Weighted (HDR) | **Running sum** accumulator, zero rejection (only per-frame hot-pixel removal + background calib) | Per-frame temp **part files** (row strips); scan-line combination over all frames | **No trail feature** (checked all release notes 5.1.0–6.2.3); users rely on kappa-sigma or frame rejection | Integration (rejection) |
| **PixInsight ImageIntegration** | No-rej, Min/Max, Percentile, Sigma, Winsorized, Averaged (Poisson) σ, Linear-Fit, CCDNoiseModel, **GESD** (≥1.8.8-6), Biweight combination (1.9.6); "CC-clip" UNVERIFIED | None (no live mode) | **Independent per-image ROW read buffers** (default 16 MiB, min = 1 row/image) + integration stack buffer; never hierarchical | **Large-Scale Pixel Rejection** (1.8.5+, high/low, Layers/Growth) inside integration; separate **SatelliteTrailRemover** script (line detect + inpaint, single image) | Integration (large-scale rejection); script = single-image (pre- or post-stack) |
| **SWarp** (Terapix; DES/ESO/Euclid engine) | Median, Average, Min, Max, Weighted, **CLIPPED** (weighted avg + σ-clip; DES/Gruen extension) | n/a | **Line multibuffers** storing pixels from all images for current output line(s); `coaddbuf_size` (MB) tunable, min 1 line | Relies on CLIPPED combine mode; Gruen et al. 2014 clipped-mean noted "exceptionally stable to a wide range of artifacts" | Coaddition (integration) |
| **LSST/Rubin `assembleCoadd`** | MEANCLIP default (σ-clip mean, σ=3.0, 2 iter), mask-plane propagation (`CLIPPED` bit); online MEAN exists (memory-saving, no clipping) | `doOnlineForMean` = online mean only, non-default | Sky tiling (tract/**patch**) + **stack subregions (2000×2000 default)** sized so "a full stack of images will fit into memory at once" | Via MEANCLIP + per-frame QA/PSF-matched warps; no dedicated trail tool | Coaddition (integration) |
| **ESO HAWK-I / OmegaCAM pipelines** | σ-clipped stacking recipes (`hawki_img_stacking`, embedded SWarp engine) | n/a | Embedded SWarp line buffering | σ-clip in recipe | Coaddition |

---

## 8. Directly relevant prior art for hierarchical merging

- **Siril `nbstack` weighting** — official recognition that masters carry different evidence counts; "weight input images based on how many images were used to create them, useful for live stacking" ([Commands](https://siril.readthedocs.io/en/stable/Commands.html)). If AstroStack stacks masters, this is the minimum correct statistic (weighted mean with w_i = n_i), but it still cannot restore per-frame rejection power.
- **Siril live stacking disables rejection at N=2** — corroborates that master-vs-frame incremental merging cannot robustly reject.
- **DSS Live running sum** — corroborates that "running statistics only" live modes give up outlier rejection entirely (satellite trails accumulate into the running mean).
- **PI large-scale rejection** — the one production feature specifically built to catch extended outliers (trails) *at integration*; it needs all frames present at integration, which hierarchical stacking destroys.
- **LSST `doOnlineForMean`** — even at survey scale the incremental option is limited to the plain mean and explicitly not the default; robustness is kept by streaming subregions instead.

---

## 9. Sources

Primary / official:

1. Siril stacking docs (methods + rejection algorithms + Windows 2048-image limit): https://siril.readthedocs.io/en/stable/preprocessing/stacking.html
2. Siril `stack` command reference (rejection types, `-weight=nbstack`, rejection maps): https://siril.readthedocs.io/en/stable/Commands.html
3. Siril satellite/streak detection (Probabilistic Hough, single image): https://siril.readthedocs.io/en/latest/Streaks.html
4. Siril source, master (block streaming, live stacking, rejection defaults): https://gitlab.com/free-astro/siril (src/stacking/median_and_mean.c, src/stacking/stacking.c, src/livestacking/livestacking.c, src/algos/line_detection.c, ChangeLog)
5. Siril 0.9.12 source archive (setmem ratio, mem_mode, no sequential mode): https://gitlab.com/free-astro/siril/-/archive/0.9.12/siril-0.9.12.tar.gz
6. Siril stacking tutorial wiki (percentile ≤6 images; GESDT >50; linear fit vs satellite/plane tracks): https://free-astro.org/index.php?title=Siril:Tutorial_stacking/en
7. DeepSkyStacker technical info (kappa-sigma, median kappa-sigma, Stetson auto-adaptive, entropy HDR): http://deepskystacker.free.fr/english/technical.htm
8. DeepSkyStacker source (part-file memory model, RunningStackingEngine running sum, MBP methods): https://github.com/deepskystacker/DSS (DeepSkyStackerKernel/MultiBitmapProcess.cpp, MultiBitmap.h, RunningStackingEngine.cpp)
9. DeepSkyStacker releases 5.1.0–6.2.3 (no trail-detection feature): https://github.com/deepskystacker/DSS/releases
10. PixInsight ImageIntegration reference doc (archived 2019: seven rejection algorithms; per-image row buffers 16 MiB default, min 1 row): https://web.archive.org/web/2019/https://pixinsight.com/doc/tools/ImageIntegration/ImageIntegration.html
11. PixInsight 1.8.5 large-scale pixel rejection announcement: https://pixinsight.com/forum/index.php?threads/new-in-pixinsight-1-8-5-new-large-scale-pixel-rejection.10683
12. PixInsight 1.8.8-6 release notes (GESD speed; "analysis phase used for large-scale pixel rejection"): https://pixinsight.com/forum/index.php?threads/pixinsight-1-8-8-6-released.15028
13. PixInsight 1.9.6 release notes (Biweight location combination): https://pixinsight.net/dev/index.php?articles/pixinsight-1-9-6-lockhart-released.28/
14. SWarp source (line multibuffers, COADD_* types incl. CLIPPED): https://github.com/astromatic/swarp (src/coadd.c, src/coadd.h)
15. SWarp manual v2.16.4 (buffering for memory limits): https://star.herts.ac.uk/~pwl/Lucas/rho_oph/swarp.pdf
16. LSST AssembleCoaddTask docs (MEANCLIP default, sigmaClip 3.0, clipIter 2, subregionSize 2000×2000, doOnlineForMean): https://pipelines.lsst.io/v/v23_0_0/modules/lsst.pipe.tasks/tasks/lsst.pipe.tasks.assembleCoadd.AssembleCoaddTask.html
17. LSST pipe_tasks source (CLIPPED mask mapping): https://github.com/lsst/pipe_tasks
18. HAWK-I pipeline manual (σ-clipped stacking recipes): https://ftp.eso.org/pub/dfs/pipelines/instruments/hawki/hawki-pipeline-manual-2.5.13.pdf
19. Gruen et al. 2014 clipped-mean SWarp extension (as used by DES): https://academic.oup.com/mnras/article/495/4/4040/5840549 ; https://slac.stanford.edu/pubs/slacpubs/16750/slac-pub-16759.pdf ; https://lss.fnal.gov/archive/2017/pub/fermilab-pub-17-524-ae.pdf
20. Wikipedia — Algorithms for calculating variance (Welford + Chan merge): https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
21. t-digest README (mergeable, ppm tails / <1000 ppm middle): https://github.com/tdunning/t-digest
22. Greenwald & Khanna 2001 (ε-approximate mergeable quantile summaries, O((1/ε)log(εN))): https://dl.acm.org/doi/10.1145/376284.375670 ; https://sanjeevkhanna.org/papers/sigmod01_quantiles.pdf
23. DDSketch (fully-mergeable relative-error quantile sketch): https://arxiv.org/abs/1908.10693 ; https://www.vldb.org/pvldb/vol12/p2195-masson.pdf
24. P² algorithm (Jain & Chlamtac 1985, fixed-memory online quantiles, non-mergeable): https://www.academia.edu/20523835/
25. Ben-Haim & Yom-Tov, JMLR 2010 (mergeable streaming histogram/quantiles): https://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf

Secondary / community (used for context, individually weaker):

26. PI forum — Satellite Trail Rejection in WBPP (enable Large-Scale High): https://pixinsight.com/forum/index.php?threads/satellite-trail-rejection-in-wbpp.25061
27. Cloudy Nights — satellite line repair script behavior (detect + inpaint): https://www.cloudynights.com/forums/topic/947299-satellite-line-repair-script
28. Cloudy Nights — PI 1.9.4 scripts tracking (SatelliteTrailRemover provenance): https://www.cloudynights.com/forums/topic/1000368-pixinsight-194-scripts-status-tracking-thread/page/5
29. telescope.live — trail rejection "works best with ~10+ subframes": https://telescope.live/blog/removing-satellite-trails-during-stacking
30. DeepSkyStacker groups.io — removing satellite/airplane trails: https://groups.io/g/DeepSkyStacker/topic/removing_satellite_or/90053294
31. Cloudy Nights — Livestack vs traditional stacking (live artifacts vs full restack): https://www.cloudynights.com/forums/topic/676528-livestack-vs-traditional-stacking
32. Dell'Antonio et al. 2020, ApJ (DES clipped-mean stability): https://iopscience.iop.org/article/10.3847/1538-4357/abb5ab/pdf
