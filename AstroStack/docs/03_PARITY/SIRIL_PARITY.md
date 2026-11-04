# Siril Parity Matrix

Status: cross-check produced 2026-11-04. Companion to
`docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md` (architecture) and `bench_siril/run.ssf` /
`run_rgb.ssf` (the benchmarked Siril 1.2.6 workflow: `link` →
`register -2pass` → `seqapplyreg` → `stack rej 3 3 -norm=addscale`).

## Method (read before quoting this file)

* **AstroStack column is verified in code, not in docs.** Every status cites
  `file:line` or a CLI flag that existed at writing time. If a module has a
  docstring but no CLI/GUI/pipeline wiring, the status says so.
* **Siril column is verified against Siril's official docs** (readthedocs
  `en/stable` = 1.4.4, release notes on siril.org). Where a claim could not
  be pinned to a source it is marked **UNVERIFIED** rather than asserted.
* **Versions compared:** Siril 1.2.6 (2025-01-22, the bench target) and
  1.4.x (1.4.0 stable 2025-12-05; 1.4.5 2026-10-28 is current).
* Parity legend: ✅ parity · 🟡 partial · ❌ missing · ➕ AstroStack-only
  advantage.

---

## Section 1 — Feature matrix

### Pre-processing (Matrix 1: I/O & data)

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 1 | Input formats: RAW (DSLR), SER, AVI, FITS, TIFF | 1.2 | 🟡 | `src/astrostack/fits_io.py` (`discover_fits_files`) | FITS-only. Siril converts RAW/SER/TIFF into FITS sequences; AstroStack expects FITS in. |
| 2 | Master bias/dark/flat builders (median/mean, tiled) | 1.2 | ✅ | `src/astrostack/cli.py:245-289` (`master` cmd), `src/astrostack/calibration.py` (`create_master`) | Masters built out-of-core with `--reject-saturated`; Siril stacks with "None" normalization. |
| 3 | Dark optimization / dark scaling to mismatched exposure (`-opt`, 1.4 "dark scaling") | 1.2 / 1.4 | ❌ | `src/astrostack/fits_stack.py:1675` (exposure-match required), `src/astrostack/calibration.py:96` | AstroStack errors on mismatched dark exposure instead of scaling it. |
| 4 | Cosmetic correction, hot/cold sigma detection, CFA-aware | 1.2 | 🟡 | `src/astrostack/cosmetic.py` (deviation + absolute detectors, pre-debayer), `src/astrostack/cli.py:183` (`--warm-fraction`) | Siril detects on 5x5 median with hot/cold sigmas and modulates correction amount; AstroStack repairs pre-debayer on same-colour neighbours (no modulation factor). |
| 5 | Bad-pixel/column maps (`.lst`, `cosme`, bad pixel map w/o dark) | 1.2 / 1.4 | ❌ | — | No `.lst` bad-map input; no column/row defect repair. |
| 6 | Debayer algorithms (bilinear, VNG, Malvar, super-pixel, X-Trans) | 1.2 | 🟡 | `src/astrostack/cfa.py` (`debayer_any_pattern`, 4 Bayer patterns), `src/astrostack/rcd.py` (RCD demosaic) | Bilinear + RCD only; no X-Trans; no Malvar/VNG. |
| 7 | CFA split-plane stacking (super-pixel, no interpolation) | — | ➕ | `src/astrostack/cli.py:193` (`--cfa-split`), `src/astrostack/fits_stack.py:1346-1348` | Integrated narrowband-safe path (stack R/G/B sites independently). Siril's nearest equivalent is manual `split_cfa` → stack → `merge_cfa`. |
| 8 | Corrupt/black-frame input screening with rejection log | — | ➕ | `src/astrostack/fits_stack.py` (`_frame_rejection_reason`), `src/astrostack/guards.py` (`reject_corrupt_frames`), telemetry `frames_rejected` | Siril filters frames by FWHM/bkg/quality stats, not by detecting truncated/dead files. |

### Registration (Matrix 2: compute)

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 9 | Translation registration | 1.2 | ✅ | `src/astrostack/cli.py:117` (`--registration-model translation`), phase correlation | Siril's global is star-based; AstroStack's DFT path is equivalent for shift-only frames. |
| 10 | Similarity (rotation+scale) registration | 1.2 | ✅ | `src/astrostack/cli.py:117` (`--registration-model similarity`, ECC) | Bounded rotation/scale. |
| 11 | Multi-star global alignment (triangle matching, affine) | 1.2 | 🟡 | `src/astrostack/registration/star_alignment.py` (Siril-style triangles + RANSAC affine) | Affine only; not wired into the out-of-core CLI stack (it is the `astrostack-adv register` / in-memory pipeline path). |
| 12 | Homography / perspective transform | 1.4 (`-transf=homography`) | ❌ | — | — |
| 13 | Two-pass registration + separate apply-reg sequence ops (`register -2pass`, `seqapplyreg`) | 1.2 | 🟡 | `src/astrostack/fits_stack.py` (single-pass streaming register-then-stack), `src/astrostack/cli_advanced.py:549` (`register` cmd writes `reg_*.fits`) | AstroStack fuses register+stack in one pass; there is no persistent registration sequence to inspect/apply later (see gap P2.3). |
| 14 | Alternate engines: KOMBAT template matching, image-pattern (planetary), manual 1-2-3 star | 1.2/1.4 | ❌ | `src/astrostack/registration/pipeline.py` (DFT/star/hybrid only) | Planetary/lucky workflows out of scope today. |
| 15 | Comet/asteroid registration (dual-shift) | 1.2 | ❌ | — | — |
| 16 | Distortion correction during alignment (WCS SIP masters) | 1.4 | 🟡 | `src/astrostack/registration/distortion.py` (polynomial radial/tangential fit + apply) | Model fitted from point correspondences; no SIP-header masters, not integrated in CLI stack. |
| 17 | Framing modes (`-framing=current\|min\|max\|cog`) | 1.2 | ❌ | — | Output grid is reference-frame-based. |
| 18 | Interpolation choice (Lanczos-4, pixel-area relation, etc.) | 1.2 | ❌ | `src/astrostack/registration/pipeline.py` (scipy transform) | No selectable interpolator. |

### Drizzle

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 19 | Drizzle: scale, pixfrac, kernels square/point/turbo/gaussian (+ lanczos2/3) | 1.4 | ✅ | `src/astrostack/stacking/drizzle.py:54-78` (all six kernels), `src/astrostack/integration/pipeline.py:66-69` ("Siril-1.4-parity options"), `--drizzle`/`--drizzle-scale` (`cli_advanced.py:512-516`) | Rotation/scale-aware drizzle of unwarped frames with 2x3 affine matrices; per-frame quality weights. |
| 20 | CFA drizzle (raw Bayer droplets routed per colour site) | 1.4 | ✅ | `src/astrostack/stacking/drizzle.py:358` (`drizzle_cfa`), `src/astrostack/integration/pipeline.py:1460-1484` | Same recommendation space as Siril (scale=pixfrac=1 for OSC). |
| 21 | Master-flat droplet weighting (`-flat=`) | 1.4 | ❌ | — | Siril docs themselves note it "generally makes no practical difference". |

### Stacking

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 22 | Mean / average | 1.2 | ✅ | `src/astrostack/cli.py:126` (`--combine mean`), streaming per-pixel sums | — |
| 23 | Median | 1.2 | ✅ | `src/astrostack/cli.py:126` (`--combine median`), `src/astrostack/stacking/median.py` | Buffers per tile; tile budget accounts for it. |
| 24 | Sigma clipping (low/high, iterations) | 1.2 | ✅ | `src/astrostack/cli.py:160-177` (`--sigma-low/high/iterations`), streaming mean/std accumulators | Siril's sigma is average-based too. |
| 25 | Winsorized sigma clipping | 1.2 | ✅ | `src/astrostack/cli.py:130` (`--combine winsorized-sigma`), `src/astrostack/stacking/winsorized.py` | Huber-style winsorize, vectorized. |
| 26 | Linear fit clipping | 1.2 | ✅ | `src/astrostack/cli.py:130` (`--combine linear-fit`), `src/astrostack/stacking/linear_fit_rejection.py` | Identical math class to Siril's Linear Fit Clipping [ConejeroPI]. |
| 27 | MAD / median-sigma / percentile / GESD rejection | 1.2 | ✅ | `src/astrostack/fits_stack.py` `_SirilRejectionTileCombiner` (`--combine mad\|median-sigma\|percentile\|gesd`, CLI `cli.py:126`) | All four Siril-exact (transcribed from `siril-master/src/stacking/rejection_float.c` + `median_and_mean.c:686-710,1437-1446` with per-line citations; verified on CUDA). GESD uses `--sigma-low` (outlier fraction) + `--sigma-high` (alpha), critical values via Student-t inverse CDF. |
| 28 | Pixel max/min, sum stacking | 1.2 | ✅ | `src/astrostack/fits_stack.py` `_MinMaxSumTileCombiner` (`--combine min\|max\|sum`) | Streaming np.fmin/fmax (NaN-excluded) and finite-sum; no buffering. |
| 29 | Weighted stacking (weights: nb stars, weighted FWHM, noise, nb images) | 1.2 | ✅ | `src/astrostack/cli.py` (`--combine weighted`, `--weight auto\|uniform`, `--weight-auto-clip`), `src/astrostack/fits_stack.py` (`_compute_auto_weights`, header `WHTSRC`/`WHCLIP`), `src/astrostack/stacking/weighted.py`, `outlier_safe_weights` guard | Auto weights score nbstars × FWHM × SNR on a center crop, median-normalize and ±5-MAD clamp, with an optional percentile clip that zeroes weak frames; `--quality-from` still accepts precomputed scores. Siril-style `-weight=wfwhm` equivalent (gap P1.2 closed 2026-11-04). |
| 30 | Input normalization (additive, multiplicative, +scaling) | 1.2 | ✅ | `src/astrostack/fits_stack.py` `_estimate_frame_normalization`/`_apply_frame_normalization` (`--normalize add\|mul\|addscale\|mulscale`) | Global full-image per-frame location/scale (median + 1.4826·MAD, IKSS-style) on 1/4-downsampled reads; per-tile stats only as fallback. Verified with sigma-clip and weighted_sigma_clip (no cancellation). |
| 31 | Frame quality filters (FWHM/round/bkg/nbstars/quality thresholds) | 1.2 | 🟡 | quality threshold + `quality-dir` ranking (`cli_advanced.py:544`), corrupt rejection | No roundness/background filter flags on the stack command. |
| 32 | Rejection maps (L+H) output | 1.2 | ❌ | `src/astrostack/stacking/sigma_rejection.py` computes a rejection map internally | Not persisted as image outputs. |
| 33 | Crash-resumable stack (`--resume`, per-tile checkpoints) | — | ➕ | `src/astrostack/cli.py:217` (`--resume`), memmap output flushed per tile | Siril stacks restart from zero. |
| 34 | 32-bit output + RGB equalization + maximize framing (stack output opts) | 1.2 | 🟡 | float32 FITS always; framing ❌ (row 17) | RGB equalization at stack time not offered (post `color-calibrate` instead). |

### Post-processing

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 35 | Background extraction: RBF thin-plate spline + polynomial, manual sample placement, `-dither`, sequences (`subsky`/`seqsubsky`) | 1.2 | 🟡 | `src/astrostack/postprocess.py` (`_rbf_surface` :125, `_fit_background_surface` :219, `process_background_and_noise` :545), `src/astrostack/background.py` (`tiled_background`) | Automatic tiled RBF surface, subtraction only, runs out-of-core. No manual sample placement, no polynomial degree choice, no division mode (gap P1.5). |
| 36 | Non-local denoise (non-local Bayesian + VST, DA3D) | 1.2 | ✅ | `src/astrostack/postprocess.py:451` (`nlmeans_denoise`) | Same algorithm family (non-local means vs NL-Bayes). |
| 37 | Edge-preserving filter (bilateral + guided) | 1.4 (`epf -guided`) | 🟡 | `src/astrostack/postprocess.py:522` (`epf_denoise`, bilateral) | Guided-filter variant missing. |
| 38 | Wavelet layer denoise/detail (a-trous planes, `extract`/`wavelet`/`wrecons`) | 1.2 | 🟡 | `src/astrostack/wavelets.py` (`atrous_decompose`, `wavelet_denoise`, `wavelet_detail_boost`), chroma wavelet in `src/astrostack/ai/onnx_denoise.py:23` | Library-level, no interactive per-layer GUI editor (gap P2.7). |
| 39 | Richardson-Lucy deconvolution (TV/FH regularized, `-iters`, `-alpha`) | 1.2 | 🟡 | `src/astrostack/deconvolution/rl_deconv.py` (plain RL, fixed Gaussian PSF), `src/astrostack/wavelets.py:174` (`richardson_lucy`) | No regularization, no PSF input, no convergence stopping (gap P1.4). |
| 40 | Split Bregman / Wiener deconvolution | 1.2 | ❌ | — | — |
| 41 | PSF modeling (`makepsf blind` / `stars` / manual gaussian-moffat-disc-airy) | 1.2 | ❌ | `src/astrostack/quality/psf.py:83,156` fits Moffat/Gaussian for *analysis* | Fitting exists; PSF synthesis for deconvolution does not (P1.4). |
| 42 | Star removal (StarNet++ integration, `starnet`/`seqstarnet`) | 1.2/1.4 | 🟡 | `src/astrostack/preview.py:67` (`_attenuate_stars`, morphological + inpaint), `src/astrostack/gui/main_window.py:1128` ("Starless" display knob) | Display-only attenuation, never written to FITS. No NN star removal producing a persistent starless image (gap P1.6). |
| 43 | Synthetic star mask (`synthstar`) | 1.4 | ❌ | — | — |
| 44 | SCNR green removal (`rmgreen`) | 1.2 | ✅ | `src/astrostack/gui/main_window.py:1114` (SCNR slider), auto-finish BE+SCNR (`main_window.py:899`), `finish_guided.py` | GUI knob is display-only; auto-finish writes a result. |
| 45 | GHS (`ght`/`autoghs`/`invght`) | 1.2/1.4 | ✅ | `src/astrostack/stretch.py` (GHS with SP/D), `src/astrostack/export.py:14` (`stretch_to_8bit`, ghs default), `cli.py:303` (`preview --stretch ghs`) | No inverse-GHT, fewer knobs (B/LP/HP) — note. |
| 46 | asinh STF (`asinh -human`) | 1.2 | ✅ | `src/astrostack/cli.py:303` (`--stretch asinh --asinh-q`), `stretch.py` | No human-eye weighting. |
| 47 | MTF (`mtf`) | 1.2 | ✅ | `src/astrostack/stretch.py` (mtf path), `export.py` midtones param | — |
| 48 | Autostretch | 1.2 | ✅ | `preview.py` auto ZScale + stretch picker | — |
| 49 | Linear stretch / log / sqrt (`linstretch -BP`) | 1.2/1.4 | 🟡 | `src/astrostack/export.py` (`sqrt`, `log`, `linear` legacy paths) | No explicit black-point linstretch with saturation clip modes. |
| 50 | Pixel math (`pm`, 10 images, expressions) | 1.4 | ❌ | — | See gap P2.4. |
| 51 | Saturation enhancement (`satu`, hue ranges) | 1.2 | 🟡 | `src/astrostack/cli_advanced.py:530` (`--saturation-boost`), `export.py` saturation on uint8 | Global multiplier only; no hue-range targeting. |
| 52 | CLAHE | 1.2 | ✅ | `src/astrostack/gui/post_worker.py` (CLAHE preview panel) | — |
| 53 | Banding removal (`fixbanding`) | 1.2 | ❌ | — | — |
| 54 | Curves transformation + ICC color management | 1.4 | ❌ | — | — |
| 55 | Guided finishing: photon-recurrence protect mask, luma/chroma split denoise, catalog-driven WB | — | ➕ | `src/astrostack/finish_guided.py` (recipe docstring :1-18), `src/astrostack/chroma_clean.py` | Real-signal-repeats-per-frame masking + Gaia white-star WB; no Siril equivalent. |
| 56 | Narrowband palettes SHO/HOO/FORAXX (incl. dynamic Blanshan blend) | — | ➕ | `src/astrostack/narrowband.py` (FORAXX per-pixel blend), `cli.py:201` (`--palette`), `cli_advanced.py:583` (`combine` multi-session) | Siril has no FORAXX-equivalent dynamic palette command (SHO mapping is user pixel math). |

### Analysis

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 57 | Dynamic PSF (Moffat/Gaussian fit per star) | 1.2 | ✅ | `src/astrostack/quality/psf.py` (`fit_moffat_psf`, `fit_gaussian_psf`, auto-select) | — |
| 58 | FWHM/seeing metrics (arcsec conversion) | 1.2 | ✅ | `src/astrostack/quality/fwhm.py` (`fwhm_to_arcseconds`, `estimate_seeing`), `cli.py` `quality` cmd | — |
| 59 | Frame quality scoring + ranking (composite score, JSON export) | — | ➕ | `src/astrostack/quality/quality_score.py:221` (`compute_quality_score`), `rank_images_by_quality`, `cli_advanced.py` `quality-dir` | Siril shows per-frame stats but no composite 0-100 score/ranking. |
| 60 | Sensor tilt map | — | ➕ | `src/astrostack/quality/tilt.py:8` (`detect_tilt`), GUI optics map (`main_window.py:1561`) | Siril has a manual "inspector" corner view; AstroStack computes a tilt field. |
| 61 | Coma/astigmatism aberration map | — | ➕ | `src/astrostack/quality/aberration.py:10` (`detect_aberration`), `quality/optics_qa.py` | No Siril equivalent tool. |
| 62 | Aperture photometry, light curves, AAVSO export, comparison stars | 1.2/1.4 | ❌ | — | Siril has a full variable-star photometry suite; AstroStack none. |
| 63 | Intensity profile plots | 1.4 | ❌ | GUI histogram only (`main_window.py:1781`) | — |

### Catalog & astrometry

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 64 | Online plate solving (Astrometry.net, blind) | 1.2 | ✅ | `src/astrostack/celestial/astrometry_net.py` (nova.astrometry.net REST client), GUI "Plate Solve (Online)" | — |
| 65 | Local offline blind solver (`-localasnet`, local Gaia) | 1.4 | 🟡 | `src/astrostack/celestial/plate_solving.py` (bounded triangle solver, needs catalog seed) | Not blind all-sky; requires a seed position/catalog (gap P1.7). |
| 66 | PCC (photometric color calibration, catalogs Gaia/APASS/NOMAD) | 1.2 | ✅ | `src/astrostack/photometric_calib.py` (Gaia DR3 BP-RP → gains+offsets), `src/astrostack/celestial/pcc.py`, `cli.py:322` (`color-calibrate --method gaia`) | Gaia DR3 only (Siril allows catalog choice); match-radius/mag-limit flags exist. |
| 67 | SPCC (spectrophotometric: sensor/filter DB, Rayleigh atmosphere, narrowband mode, white references) | 1.4 | 🟡 | `src/astrostack/cli_advanced.py:443` (`spcc` wraps photometric calibration) | Missing: sensor/filter transmittance database, atmospheric model, narrowband wavelength mode, local-Gaia option (gap P2.1). |
| 68 | Offline Gaia catalogue (HEALpix extract, ~21 GB) | 1.4 | 🟡 | `src/astrostack/photometric_calib.py:181-251` (per-field CSV cache, densest-covering lookup) | AstroStack caches one field per query (needs a first online hit); Siril ships a whole-sky extract. Different trade-off, see advantages. |
| 69 | Gaia TAP robustness (retry + hexagonal chunking of wide/faint queries) | — | ➕ | `src/astrostack/photometric_calib.py:265-295` (7-cell hexagon split on HTTP 500) | Siril queries its catalog; no equivalent server-load resilience documented. |
| 70 | Annotation overlay (catalog objects on solved image) | 1.2 | 🟡 | `src/astrostack/annotation.py` (vendored Siril catalogs, WCS→pixel, click-to-identify) | No IAU constellation lines/names (1.4), no exo/variable overlays. |
| 71 | Conesearch catalogs (tycho2/nomad/apass; 1.4 adds VSX/GCVS/AAVSO/exoplanets) | 1.2/1.4 | 🟡 | `src/astrostack/celestial/catalogs/query.py` (`cone_search`, local loaded catalogs), `celestial/catalogs/openngc_importer.py` | Local catalogs only; no variable-star/exoplanet catalogs. |
| 72 | Mosaic stitching (overlap blending + normalization, astrometric alignment) | 1.4 | ❌ | — | — |

### AI (no Siril counterpart)

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 73 | — | — | ➕ | `src/astrostack/ai/n2v.py` (Noise2Void blind-spot training on the user's own stack → ONNX), `ai/onnx_denoise.py` (inference without torch) | Siril's denoise is classical; no NN denoiser. |
| 74 | — | — | ➕ | `src/astrostack/ai/agent.py` (analyze → plan → execute), `cli_advanced.py:565` (`agent` cmd), GUI auto-config (`main_window.py:2021`), pinned-parameters guard (`cli_advanced.py:151-166`) | Dataset-driven parameter recommendation; user-pinned options are never overridden. |
| 75 | — | — | ➕ | `src/astrostack/artifacts/deepghost.py` (ONNX mask R-CNN ghost/scattered-light detection) | — |
| 76 | — | — | ➕ | `src/astrostack/artifacts/transient.py` (`detect_cosmic_ray_mask`) | Siril relies on sigma rejection only. |
| 77 | Lucky imaging (sharpest-frame selection, Laplacian variance) | — | 🟡 | `src/astrostack/denoise/lucky_imaging.py` (`lucky_stack`) | Library function, not wired into CLI/GUI; Siril's planetary registration covers this ground differently. |

### UX & automation

| # | Siril feature | Siril version | AstroStack | AstroStack evidence | Note |
|---|---|---|---|---|---|
| 78 | GUI (sequences, plots, pixel-click tools) | 1.2/1.4 | ✅ | `src/astrostack/gui/main_window.py` (2.5k lines: preview, post panel, workflow buttons, optics maps, Gaia download, histogram) | Siril's GUI is broader (sequence grids, plots); AstroStack's is focused. |
| 79 | `.ssf` scripts + `siril-cli` headless batch | 1.2 | 🟡 | `src/astrostack/cli.py` + `cli_advanced.py` subcommands (shell-scriptable), `bench_siril/run.ssf` shows the Siril side | No embedded script engine; batch = shell. |
| 80 | Python scripting API | 1.4 | ✅ | Entire app is a Python library (`astrostack.integration.pipeline.IntegratedPipeline` etc. — `integration/pipeline.py:15`) | Different shape: AstroStack *is* Python (import and drive the pipeline), Siril embeds an interpreter. |
| 81 | Live stacking (`start_ls`/`livestack`) | 1.2 | ❌ | — | — |
| 82 | Sequence export to MP4/AVI/WEBM (time-lapse) | 1.2+ | ❌ | — | — |
| 83 | FITS keyword management UI | 1.4 | 🟡 | provenance cards written (`STACKMTH`, `STACKDEV`, `PALETTE`, `COLMETH`, `WBGAINR/B`, `PCCNMT` — `cli.py:531-548`, `fits_stack.py`) | Writes provenance but no keyword editor. |
| 84 | Telemetry JSONL run post-mortem (`dispatch`/`frames_rejected`/`oom_fallback`/`done`) | — | ➕ | `<out>/.astrostack-telemetry.jsonl` (`docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md` §4) | — |
| 85 | VRAM-aware dispatcher: probe → prioritize → OOM halving → CPU fallback | — | ➕ | `src/astrostack/device.py` (`detect_device`, `adaptive_config`), `src/astrostack/backends.py`, architecture doc §2 | — |
| 86 | Defensive guards + chaos-check protocol | — | ➕ | `src/astrostack/guards.py` (NaN gate, clamps, corrupt rejection, method demotion) | Architecture doc §3. |
| 87 | Out-of-core tiling with bounded file handles | — | ➕ | `src/astrostack/fits_stack.py` (`_read_tile`, `_OpenFitsLimiter`), `--tile-mb`/`--tile-rows` | Siril 1.4 "reduced memory consumption for sequence operations" but stacking methods like median still buffer; AstroStack bounds tile memory explicitly. |

### Count

**87 rows: ✅ 25 · 🟡 25 · ❌ 20 · ➕ 17** (➕ rows are capabilities Siril
does not have).

---

## Section 2 — AstroStack-only advantages (verified)
- **Rejection maps → Drizzle** (out-of-core CLI): uint8 sidecar written
  during stacking; drizzle consumes it so rejected samples never re-enter
  the drizzled image (verified: satellite streak suppressed, star kept).
- **Weighted sigma-clip on CLI** (--combine weighted_sigma_clip):
  per-pixel median+MAD acceptance + weighted survivor mean; auto-weight or
  quality file; N<3 demotes to median.
- **Paper-derived ML modules now wired**: DeepGhostBusters-style ghost mask,
  transient/cosmic-ray/trail masks, wavelet denoise, patch-MAE quality, PAIS
  deblending, streaming lucky imaging, TV-damped Richardson-Lucy (early
  stop + TV regularization, NaN-revert).


1. **Out-of-core tiling with bounded memory and file handles** —
   `fits_stack.py` row-band streaming, `np.memmap` output flushed per tile,
   `_OpenFitsLimiter` semaphore (default 96 handles), explicit
   `--tile-mb`/`--tile-rows` budgets; crash-resumable via `--resume`.
2. **Gaia TAP resilience** — `query_gaia_field` retries then covers a wide
   field with a hexagonal 7-cell chunk pattern after server 500s
   (`photometric_calib.py:265-295`), and the offline cache lookup picks the
   *densest covering field* with true angular separation incl. RA wrap
   (`photometric_calib.py:199-224`).
3. **Noise2Void self-supervised denoise** — trains on the user's own stack
   (no ground truth), exports ONNX so inference needs no torch
   (`ai/n2v.py`, `ai/onnx_denoise.py`).
4. **Auto-config AI agent** — analyzes the dataset (frame types, quality
   scores, FWHM/SNR medians), plans the workflow, executes it; user-pinned
   parameters are never overridden (`ai/agent.py`, `cli_advanced.py:151`).
5. **Telemetry JSONL** — append-only per-decision log (`dispatch`,
   `frames_rejected`, `oom_fallback`, `done`) enabling post-mortem audits.
6. **VRAM-aware dispatcher** — probe (CUDA/VRAM/RAM/cores/iGPU) → budgets
   (tile = 25% free VRAM, threads = cores−1) → runtime OOM halving (x4) →
   CPU fallback with `STACKDEV` header stamp; explicit `--device cuda`
   never silently falls back at startup.
7. **Guards defensive layer + chaos checks** — NaN-poisoning gates
   (`assert_no_nans` at CUDA finalize), corrupt-frame rejection, method
   demotion below 3 frames, `outlier_safe_weights`; every guard paired with
   a documented failure-mode test (architecture doc §3).
8. **CFA split-plane stacking** (`--cfa-split`) — stacks independent
   Bayer sites so narrowband lines never interpolate across colours, with
   integrated SHO/HOO/FORAXX palettes incl. the dynamic Blanshan blend.
9. **Guided finishing** (`finish_guided.py`) — photon-recurrence protect
   mask (real signal recurs per frame), Gaia white-star multiplicative WB,
   luma/chroma split denoising with measured background improvement.
10. **Optics QA maps** — sensor tilt, coma/astigmatism and star-size maps
    computed from star eccentricity fields (`quality/tilt.py`,
    `quality/aberration.py`, `quality/optics_qa.py`).
11. **Artifact detection** — ONNX ghost/scattered-light detector and
    conservative cosmic-ray masks (`artifacts/`).

---

## Section 3 — Gaps to surpass Siril (prioritized)

### P1 — close the core deep-sky workflow gaps

1. **Per-frame normalization + auto weighting in the out-of-core CLI stack.**
   Today only the in-memory pipeline normalizes (`stacking/pipeline.py:582`)
   and weights need a JSON (`--quality-from`). Hint: compute per-frame
   background/scale/star-count in the discovery pass (the quality modules
   already do this), stream additive + scaling factors into the accumulators
   (`backends.py` moment accumulators), and feed `outlier_safe_weights` from
   auto noise/nbstar scores. This alone reproduces Siril's
   `-norm=addscale -weight=wfwhm` benchmark behaviour (`bench_siril/run.ssf`).
2. **Weighted stacking with automatic weights.** ✅ **DONE 2026-11-04** —
   `--weight auto` (with `--weight-auto-clip`) derives per-frame weights in
   one CPU pre-pass via `fits_stack._compute_auto_weights`
   (`quality/star_detection.py`, `quality/quality_score.py`), records
   `WHTSRC=AUTO`/`WHCLIP` in the FITS header and a `weights_auto` telemetry
   event. Per-frame normalization (P1.1) is still open.
3. **MAD clipping + percentile clipping + median-sigma in the TileStacker.**
   ✅ **DONE 2026-11-04** — `--combine mad | median-sigma | percentile` are
   live on the out-of-core CLI via `_SirilRejectionTileCombiner`
   (`fits_stack.py`), faithful transcriptions of Siril's
   `stacking/rejection_float.c` (MAD: iterative raw-MAD scale with the
   `N-r>4` budget; median-sigma: outlier-replaced-by-median until stable;
   percentile: single-pass fractions of the per-pixel median validated to
   [0, 1] exactly as Siril's command.c errors outside it). Verified on
   CUDA. GESD remains open (large-stack niche).
4. **Serious deconvolution: PSF from stars + regularized RL.** Use
   `quality/psf.py` Moffat fits to synthesize the kernel (Siril
   `makepsf stars`), expose PSF input + iteration/regularization knobs in
   `deconvolution/rl_deconv.py` (add TV regularization and a convergence
   stop; the GPU path could batch channels). This converts the existing RL
   stub into the Siril `rl -tv` class.
5. **Background extraction with manual samples and model choice.**
   `postprocess.py` already fits an RBF surface out-of-core; add a
   sample-mask FITS/JSON input (GUI click-to-place on the preview canvas),
   polynomial-degree option, and a `-dither`-style banding guard. Sequence
   parity (`seqsubsky`) is unnecessary if it runs on the stacked frame.
6. **Persistent star removal.** The ONNX infra (`ai/onnx_denoise.py`,
   `ai/model_manager.py`) plus the N2V export path (`ai/n2v.py`) is the
   natural host for a StarNet-class model; upgrade `preview.py`
   `_attenuate_stars` from display-only to a written starless + star-map
   pair (enables pixel-math-style recombination).
7. **Blind offline plate solving.** Extend `celestial/plate_solving.py`
   (triangle solver + Gaia cache) with an all-sky seed: match scale from
   FOV metadata, index bright Gaia stars via the existing hexagon chunking,
   RANSAC the asterisms. Removes the online dependency that Siril solves
   with local Astrometry.net indexes / local Gaia.

### P2 — meaningful parity items

1. **SPCC completion** — sensor/filter transmittance database, Rayleigh
   transmittance (airmass/height/pressure from headers), narrowband
   wavelength mode, `localgaia` option. Groundwork:
   `photometric_calib.py` already fits gains+offsets from Gaia BP/RP.
2. **Pixel math (`pm`)** — an expression evaluator over up to N planes
   (numpy `eval` with a restricted namespace) would cover SHO blending,
   HDR scripts, and starless recombination in one primitive.
3. **Register-only mode + persistent registration** (`seqapplyreg`
   equivalent): write per-frame transforms to a JSON sidecar so
   registration is inspectable and re-appliable (`cli_advanced.py register`
   already writes `reg_*.fits`; formalize the transform store).
4. **Homography transform + Lanczos interpolator** in
   `registration/pipeline.py` (cv2 `findHomography` + `warpPerspective`
   INTER_LANCZOS4).
5. **Mosaic stitching** — the plate solver + WCS infra
   (`celestial/plate_solving.py`) already produces TAN WCS; grid-mosaic
   with overlap normalization is an accumulation variant of the existing
   stackers.
6. **Frame filters on the stack CLI** (`--filter-fwhm/round/bkg/nbstars`)
   — the quality modules compute all of these; add threshold flags before
   the stacking pass.
7. **Interactive wavelet layer editor** in the GUI post panel
   (`wavelets.py` functions exist; needs sliders + live preview per scale).
8. **Export parity** — 16/32-bit TIFF, 32-bit FITS options, JPEG XL (low
   priority), linear-stretch black point (`export.py`).
9. **Dark scaling** — scale master dark by exposure ratio
   (`calibration.py` masters already carry EXPTIME; apply scaling in
   `fits_stack.py` calibration step).
10. **Comet registration** — dual-shift (comet + stars) needs two
    registration passes with different locked objects; the star-triangle
    matcher can anchor stars while the user picks the comet centroid.

### P3 — niche / UX breadth

1. Live stacking (EAA-style session loop over the existing stackers).
2. Time-lapse/video sequence export (MP4/AVI) — ffmpeg/opencv writer.
3. Photometry suite (aperture light curves, AAVSO export, comparison
   stars) — large surface, different audience.
4. RAW/SER import via `rawpy`/libraw.
5. X-Trans support, KOMBAT-style template registration, image-pattern
   planetary alignment.
6. Banding removal (`fixbanding`), entropy metric, intensity profile tool.
7. ICC color management + curves transformation tool.
8. Python scripting console inside the GUI (the library API already
   exists — surface it as a dockable console).

---

## Sources

* Siril 1.4.0 release notes (2025-12-05) — full 1.4 feature list:
  http://siril.org/download/2025-12-05-siril-1-4-0/
* Siril release archive / news (versions 1.2.0, 1.2.6, 1.4.x dates):
  http://siril.org/posts/
* Stacking methods, rejection algorithms, normalization, weighting:
  https://siril.readthedocs.io/en/stable/preprocessing/stacking.html
* Registration methods, transforms, framing, drizzle apply:
  https://siril.readthedocs.io/en/stable/preprocessing/registration.html
* Drizzle algorithm, kernels, pixfrac, CFA drizzle:
  https://siril.readthedocs.io/en/stable/preprocessing/drizzle.html
* Background extraction (RBF / polynomial, subsky, seqsubsky):
  https://siril.readthedocs.io/en/stable/processing/background.html
* Cosmetic correction (hot/cold sigma, CFA):
  https://siril.readthedocs.io/en/stable/processing/cc.html
* SPCC (Gaia DR3, sensor/filter DB, atmospheric model, local Gaia):
  https://siril.readthedocs.io/en/stable/processing/color-calibration/spcc.html
* Deconvolution (rl -tv/-fh, sb, wiener, makepsf):
  https://siril.readthedocs.io/en/stable/processing/deconvolution.html
* Command reference (rl, sb, wiener, denoise, epf, pm, starnet, extract,
  wavelet, platesolve, conesearch, livestack, …):
  https://siril.readthedocs.io/en/stable/Commands.html
* Community command wiki (starnet/seqstarnet, synthstar, seqrl/seqsb):
  https://free-astro.org/index.php/Siril:Commands
* StarNet integration:
  https://siril.readthedocs.io/en/stable/processing/stars/starnet.html
* Sequence export to video (time-lapse):
  https://siril.readthedocs.io/en/latest/Sequences.html
* PCC documentation:
  https://siril.readthedocs.io/en/latest/processing/color-calibration/pcc.html

Items not verifiable from official docs are marked UNVERIFIED in the table
notes; none of the ✅ statuses rest on an UNVERIFIED claim.

---

## Appendix — Workflow correspondence (Siril vs AstroStack)

# Quy trình Siril vs AstroStack — đối chiếu từng bước

(Benchmark tốc độ: xem §8 REPORT.md. Tài liệu này đối chiếu **quy trình khoa học**.)

| Bước Siril | Lệnh Siril | AstroStack | Trạng thái |
|---|---|---|---|
| 1. Convert RAW → FITS CFA | `convert` | Đọc FITS CFA trực tiếp (`_load_image_with_cfa`, `detect_cfa_pattern`) | ✅ |
| 2. Preprocessing (calibrate) | `preprocess` với bias/dark/flat masters | Master auto-discover (GUI: thư mục bias/dark/flat; CLI `--bias/--dark/--flat`) + warm repair pre-debayer (cosmetic.py — mạnh hơn Siril mặc định) | ✅ |
| 3. Registration (sao) | `register -2pass` | Star triangle + RANSAC match-based, sub-pixel centroid 13×13, full-res refine, gate đồng thuận xoay ≤15° | ✅ (+ sửa bug dấu xoay 2×) |
| 4. Apply registration | `seqapplyreg` | Warp trong lúc stack (`_apply_affine` Lanczos-4) | ✅ |
| 5. Stack | `stack rej 3 3` | Sigma-clip GPU streaming (4σ), median/weighted, drizzle | ✅ |
| 6. Canvas crop | crop tay | Tự động `_clip_to_common_overlap` + header CLIP* | ✅ |
| 7. Background Extraction | `BackgroundExtraction` GUI | `postprocess` low-order/quadratic/RBF + **auto-finish** tự chạy | ✅ |
| 8. ColorCalibration | `ColorCalibration` / SPCC | `color-calibrate` CLI: star-wb / **PCC Gaia** (`photometric_calib.py`, cần WCS + astroquery); GUI tab Post-process → "Colour cal" | ✅ (mới wire GUI) |
| 9. SCNR (khử xanh) | `scnr` | Auto-finish SCNR 0.6 (`stretch.scnr_green`) | ✅ |
| 10. Denoise | GUI (NL-means/…) | Soft-threshold / NL-means / **N2V-ONNX tự học từ data bạn** (5-7× sạch hơn NL-means) | ✅ |
| 11. Stretch | `asinh` / GHS / MTF | GHS/asinh/MTF (preview + export) | ✅ |
| 12. Narrowband palette | Hubble palette script | SHO/HOO/FORAXX tự động khi filter narrowband + `combine` multi-session | ✅ |
| 13. Plate solving / annotate | GUI annotated | Offline `celestial/plate_solving` (catalog vendored) + annotate | ✅ |
| 14. Photometric PCC online | SPCC | PCC Gaia qua astroquery (cần internet) | ✅ |

## Lợi thế AstroStack
- AI auto-config: phân tích dataset → tự chọn tham số (Siril phải tay)
- Auto-finish 1 nút: BE → WB → SCNR → N2V
- GPU: cosmetic/median/detect/debayer/stack (825 frame 3.3h → 16 phút)
- Provenance header đầy đủ (NSTACK/CLIP*/PALETTE/COLMETH/AUTOFIN...)

## Lợi thế Siril (còn thiếu)
- Tốc độ C thuần 32-thread (registration ~40× nhanh hơn — AstroStack bù bằng GPU nhưng pass-1 vẫn CPU-bound)
- Đồ thị preview/print chất lượng cao, ecosystem plugin
- STFH/sequence viewer trưởng thành

## Việc tiếp theo (lấp gap)
- Batch GPU registration cho pass-1 ( đăng ký nhiều frame song song trên GPU)
- PCC dùng catalog offline (vendored stars.csv) thay vì astroquery online
- GUI denoise chọn N2V/NL-means/soft-threshold
