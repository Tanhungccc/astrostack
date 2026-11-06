# Research Digest 09 — HoshinoWeaver, OpenSkyStacker, seestar_alp

Date: 2026-11-06. Read-only shallow clones in `reports/research_20261106/_src/{hoshinoweaver,openskystacker,seestar_alp}`. All file:line refs below are relative to those clone roots. Nothing was built/run/imported from the clones.

---

## 1. HoshinoWeaver (HNW) — `_src/hoshinoweaver`

Python 3.11+ DAG engine + C++/OpenMP + CUDA native kernels. LICENSE: **MPL-2.0** (`LICENSE`). LOC: ~28.8k Python (`hoshicore/`) + ~16.7k C++/CUDA (`csrc/`), ~21k tests; `ui/resource.py` (663k lines) is generated base64 resource data, not code.

### 1.1 DAG / YAML operator engine (the standout architecture)

- **Compile chain** (`docs/dag_engine.md:5-31`): Raw YAML → `meta_resolve()` (routes/switch syntax removed) → `flatten_sub_dags()` (`.yaml` node references inlined, namespaced `parent.child`) → `validate_and_build_order()` → `ValidatedDag` → `instantiate_and_wire()` → execute. Modules: `engine/meta.py`, `engine/flatten.py`, `engine/build.py`, `engine/wiring.py`, `engine/executor.py`, `engine/registry.py`, `engine/preflight.py`, `engine/runtime_plan.py`, `engine/visualize.py` (Mermaid).
- **Spec format** (`dag/stack.meta.yaml`): declared `inputs` (typed, e.g. `sequence`), `nodes` with `op:` class-or-subgraph ref, `inputs:` wiring to other nodes' outputs or global inputs, `configs:` typed tree with defaults, and `routes:`/`route_configs:` for algorithm selection (`options:` map + `default:`; user choice swaps in an op class or a whole subgraph YAML). Subgraph reuse is explicit: `base/stacker.meta.yaml` is one shared stacker subgraph exposing routes `mean | sigma_clip | median | huber_mean | max_mix | max`; `aligned_stack.meta.yaml` uses it twice (sky/ground) with different masks and routes.
- **Runtime**: one `asyncio.Task` per node, topological order; nodes communicate via `RichContextQueue` (maxsize=1, bounded memory), `set_length()/get_length()` length-first propagation so downstream preallocates, `None` sentinel terminates streams; `FileCacheQueue` variant spools frames to disk and passes paths (`engine/executor.py`, `component/queue.py`). First real failure cancels all nodes via `force_cancel()`; `DAGExecutionError` carries root-cause + failed/cancelled node lists (GUI dialogs use it).
- **Resource preflight**: ops declare `estimate_resources()` (peak RAM/disk); `preflight.py` aggregates and offers fallbacks (e.g. switch `buffer_mode`).
- **What it enables**: multi-pass algorithms as subgraphs (e.g. sigma-clip = MeanStackerOp → DiskBufferWriterOp → SigmaClipIteratorOp over a replayed buffer, `ops/sigma_clip_ops.py:1-38`), pluggable algorithm routes per node, sky/ground parallel stacks, and custom user pipelines from YAML without code.

### 1.2 Stacking algorithms

- **Mean / FGP online moments**: streaming per-pixel `sum_mu`, `square_sum`, `n` accumulators with dtype upscaling and optional integer-domain weighting (`int_weight`) to avoid float64 intermediates (`component/merger.py:22-41,170-261`). Result is a `FastGaussianParam` (mean/var/n) — the starting point for 2-phase algorithms.
- **Sigma-clip**: two pass: pass 1 mean FGP; `SigmaClippingMerger` precomputes `rej_high_img = floor(mu + std*rej_high)`, `rej_low_img = ceil(mu - std*rej_low)` and a **fused CUDA/CPU kernel** accumulates only *rejected* pixel statistics in one pass; result = total FGP − rejected FGP (`merger.py:264-330`). Defaults rej_high/low=3.0, max_iter=5.
- **Huber mean**: pass 2 weights per-frame `r=(img−ref_mean)/(ref_std+ε)`, `w=1` if `|r|≤c` else `c/|r|`, c=1.345 (95% asymptotic efficiency); accumulates weighted sum/total (`merger.py:333-430`).
- **Median**: chunked histogram median (`csrc/ops/cpu/median/median_ops.cpp`, `common/median_histogram.h`).
- **Max (trail) stacker**: `MaxMerger` + per-frame `threshold_max_merge` with optional morph-open kernel to clear isolated hot pixels; fade-in/out via per-frame weight (`ops/trailstacker.py`, `component/noise_equalization.py:193-237`).
- **Noise equalization (Max stacking)** — original research, full derivation in `docs/noise-equalization.md`: max-stack of lens-corrected frames amplifies spatially non-uniform noise (vignetting gain term low-frequency; interpolation weights of distortion correction mid/high-frequency). Correction formula `M_corrected = M − (σ̂_ij − σ_ref)·ĉ_n^eff` (`noise-equalization.md:79-81,151`). σ̂ per-pixel sigma-clipped std; σ_ref = median over background; ĉ_n^eff estimated empirically as median or RANSAC slope of `(M−μ̂)/σ̂` over background pixels (`component/noise_equalization.py:18-60,108-173`), avoiding Gaussian/γ-domain assumptions. Defaults: top_fraction=0.02 background, sigma_reject=3.0.
- **Satellite-line removal**: sliding window of W (odd) frames; consecutive frames are star-aligned (rotation-only policy) into the center frame's coordinate system via homography `H = K_center·R·K_inv`, then **per-pixel median over the aligned window** — median rejects single-frame anomalies (satellites) while keeping consistent stars (`ops/satellite_clean_op.py:35-41,246-285,310-332`). Sky/ground mask selects aligned-median vs unaligned-median.

### 1.3 Alignment

- **Star detection**: grayscale normalize → wavelet reconstruct (db8 level 4, 1/4 downscale) or DoG bandpass → threshold + morphology + contours/ellipse fit, area/intensity/eccentricity filters, "rescue" of elongated stars via quality scaling (`component/norma/detection.py`). CUDA fused pixel-components kernel (`csrc/ops/cuda/detection/star_detect_fused_pixel_components_ops.cu`).
- **Two alignment paths** (`ops/alignment_ops.py:40-60`): (1) `homography` — rotation(+focal) only, zero-distortion perspective camera, `cv2.warpPerspective`; (2) `distortion` — joint optimization of rotation + focal + distortion (n_dist=4) + principal point via scipy `least_squares` (LM, robust Huber loss, residual_space angular/cross/pixel) with named policies ROTATION_ONLY / FOCAL_ONLY / full (`component/norma/optimization.py:28-77`). EXIF intrinsics or manual 35mm-equiv focal fallback 20mm (`component/norma/intrinsics_from_exif.py`).
- **Matching**: asterism (triangle-shape) matching with mutual-nearest refinement, CUDA kernels for point features / bidirectional-nearest / asterism ` (`csrc/ops/cuda/alignment/*`).
- **Sequence bundle adjustment (BA)**: 4 stages — match nearby pairs, propagate pairwise rotations to initialize poses, jointly optimize one shared camera + one rotation per frame (scipy LM), reject high-residual edges, refit, then describe disconnected frames (`component/norma/bundle.py:1-30`; `ops/bundle_ops.py`). Bundle windows support multi-frame mosaic/timelapse geometry (`component/norma/bundle_window.py`). "Joint alignment" = same-camera shared intrinsics for consistency and speed.
- **Sky/ground split**: user mask loaded and inverted; two independent stacker subgraphs (each with own algorithm route) run masked; results masked and summed (`dag/aligned_stack.meta.yaml:109-223`).

### 1.4 CUDA vs OpenMP split

- CUDA (`csrc/ops/cuda/`): star detect fused pixel components; matching bidirectional-nearest, asterism mutual-nearest, point features; Huber weighted chunk (FGP); camera-model remap fused (unproject/project + warp in one kernel); sigma-clip fused chunk; star mask + star shrink; wavelet. Metal (macOS) supported for a subset.
- OpenMP (`csrc/cmake/HnwOpenMP.cmake`): all CPU kernels parallelized (MSVC `/openmp:experimental` for SIMD). Backend selection is runtime: `auto→cuda→cpu→numpy` with graceful fallback (`_custom_op/_dispatch.py`, `backend_registry.py`).
- Historical CPU profile (1000×24MP uint16, `docs/time_cost.md`): detect 113s, full camera-model align 398s (remap 243s was the bottleneck → fused CUDA remap).

### 1.5 Unique vs Siril / adoption notes for AstroStack

- MPL-2.0 — **readable and reusable** (closest to permissive of the three; Siril is GPL-3).
- The YAML DAG + route system is the most adaptable architecture of the three: we could mirror it (simplified) to give AstroStack composable, configurable pipelines instead of hardcoded CLI flags.
- Noise-equalization max-stack formula is directly transplantable (our CLI max stack could adopt it); the empirical ĉ_n^eff avoids domain assumptions.
- Satellite-window median removal is a clean recipe: rotation-only alignment + windowed median; our registration stack could add it as a post-filter.
- Fused rejection-accumulation sigma clip and online FGP moments are strong performance patterns for our out-of-core stack; integer-domain weighting is a nice precision win.
- BA with shared camera is more than we need; the two-path alignment (homography cheap vs distortion refined) is a good UX pattern.

---

## 2. OpenSkyStacker (OSS) — `_src/openskystacker`

C++/Qt5 desktop + `cl/` CLI. LICENSE: **MIT** (`LICENSE`, © 2017-2018 Benjamin Schubert). LOC: ~6.5k C++ (libstacker + GUI + cl). Uses OpenCV, LibRaw (RAW), CCfits (FITS).

### 2.1 Pipeline (`libstacker/src/imagestacker.cpp:230-376`)

1. All frames must be same type/size (validated).
2. Master bias/dark/darkflat/flat = simple **means** stacked in raw Bayer domain (`util.cpp:584-722`).
3. Each light: calibrate **in Bayer domain before debayer** (subtract bias/dark, divide flat), then LibRaw demosaic (linear interpolation, camera WB, 16-bit) → float32 normalized (`util.cpp:227-275`).
4. Align to reference (below), warp affine; successful frames accumulate in float32; final = sum / count of aligned frames; saved as **32-bit TIFF** (always).

### 2.2 Star detection (`libstacker/src/stardetector.cpp`)

- Grayscale float32; sky background = resize 1/8 → median blur 5 → resize back → Gauss 31 (`:158-171`); subtract → star image (crop 10% border for stats).
- Threshold is **configurable**: `threshold = stddev × coeff × 1.5`, `minPeak = stddev × coeff × 2.0`, default coeff = 20 (`:19,128-129`). GUI `Options` exposes it; README advises aiming for 60-80 stars.
- 4-neighborhood flood fill above threshold with pixel-clearing (`:212-246`), peak-value filter, deblend overlapping components (`adjoiningpixel.cpp`).

### 2.3 Alignment — FOCAS triangle matching (`focas.h/.cpp`, `hfti.h`)

- Build all triangles among top 40 stars; normalize sides by longest; keep b/a < 0.9 (`generateTriangleList`); sort by x, binary search + vote into `Table_match` (`findMatches`, `binSearchTriangles`, `checkTolerance`, TOL=0.002).
- Top matches → affine transform solved by **HFTI Fortran least-squares**; iterative rejection: sort residuals, drop from the 60% point, re-solve, until CLIP=3-sigma convergence (`findTransform`).

### 2.4 Simplicity tradeoffs / notable

- Mean-only stacking of lights (no sigma-clip/median); no rejection; no star trails; no multi-band; GUI is deliberately small. It is a "hobby minimal" counterpoint: fast to understand end-to-end.
- Noteworthy: calibration-before-debayer in Bayer domain; flat normalized to mean 1.0; per-frame parallel processing via QtConcurrent; failed alignments just drop out of the average (no error surface); output always 32-bit TIFF float.
- No distortion model → pure affine; works for short focal lengths / small dither.

### 2.5 Adoption notes for AstroStack

- MIT → cleanest license of the three; concepts (not code) transfer.
- The threshold-as-multiplier-of-stddev star detector (after median/Gauss background removal) is a minimal robust approach we could benchmark against our `star_detect`; the "count stars at threshold" UI feedback loop is a good UX trick.
- Bayer-domain calibration ordering is a real, simple correctness improvement pattern worth checking against our pipeline.
- Its simplicity underlines what Siril/AstroStack add: rejection stacking, distortion-aware alignment, background modeling.

---

## 3. seestar_alp — `_src/seestar_alp`

Python (Flask + HTMX) controller for ZWO Seestar smart telescopes; Alpaca device drivers. LICENSE: **GPL-3.0** (`LICENSE.txt`). LOC: ~52k Python incl. tests (~26k in `device/`+`imaging/`+`front/` core).

### 3.1 Live stacking preview — the device stacks, ALP displays

- The Seestar firmware performs on-device stacking; ALP subscribes to events, and on `"Event": "Stack"` (with `stacked_frame`+`dropped_frame` counters) requests the current stack via `get_stacked_img` (message id 23, port 4800) (`device/seestar_imaging.py:118-144`).
- Binary protocol: 80-byte header (size/id/width/height) then payload; stacked payload is a **zip** whose `raw_data` is either uint16 RGB (`w*h*6` bytes → `np.frombuffer(...).reshape(h,w,3)` + `COLOR_RGB2BGR`) or uint16 single-channel Bayer GRBG (`w*h*2` → `COLOR_BAYER_GRBG2BGR`) (`device/protocols/imager.py:190-205,303-360`). Preview frames (id 21) and RTSP streaming (port 4700/4800) are the other modes.
- Display: MJPEG multipart HTTP; each frame is sent twice as a Chromium multi-frame-delay workaround (`seestar_imaging.py:250-340`). Preview stretch = MTF with "15% Bg, 3 sigma" (`imaging/stretch.py`, adapted from GraXpert; `device/processors/graxpert_stretch.py`).
- SNR per stack frame via block-based auto threshold (`imaging/snr.py`, `device/analysis/snr_analysis.py`).

### 3.2 Mosaic

- Scheduler generates one scheduled item per panel with `start_mosaic` + RA/Dec, gain, autofocus, retry params (`scripts/manual-mosaic.py`). Panel spacing from `Util.mosaic_next_center_spacing` (`device/seestar_util.py:54-73`): tile height 1.29°, width = 0.05° at dec 0 scaled by 1/cos(dec); `delta = span × (100 − overlap%)/100`; poles → RA step clamped to 1°. Movement and stitching are done by the device firmware (ALP only orchestrates).

### 3.3 Plate solving / Seestar integration

- Plate solving is device-side: request `start_solve` (JSON-RPC, port 4700) and read results (`device/seestar_device.py:850-856`); used for BPA/polar alignment and goto sanity. The emulator solves via **astrometry.net solve-field** with 4100-series Tycho-2 indexes (`emulator/astrometry/download_index.sh`).
- Command surface is tiny: `iscope_start_stack{restart}`, `start_mosaic`, `start_solve`, `iscope_start_view{mode}`, `scope_get_equ_coord`, etc. (`device/seestar_remote.py:132-174`).

### 3.4 What AstroStack could learn for Seestar workflows

- The zip-wrapped uint16 transport + GRBG Bayer decode (imager.py) is the exact recipe for ingesting Seestar stacked images; both payload shapes are trivial to support.
- Firmware-gated feature detection rather than strict version checks (AGENTS.md policy) is a good pattern for Seestar quirks.
- NOT the place to learn stacking algorithms: all real stacking lives in closed firmware; ALP is a control/orchestration reference (scheduler, mosaic geometry, Alpaca device model, GPL-3 code license — keep at arm's length for code reuse).

---

## 4. Cross-comparison quick table

| | HoshinoWeaver | OpenSkyStacker | seestar_alp |
|---|---|---|---|
| License | MPL-2.0 | MIT | GPL-3.0 |
| Stacking | mean/sigma-clip/median/Huber + max + noise-eq + satellite-clean | mean only | device firmware (not in repo) |
| Alignment | homography or distortion camera model; BA for sequences | affine (FOCAS triangles + HFTI) | n/a (device) |
| Output | uint8/uint16 PNG/JPG/FITS(loader) | 32-bit TIFF float | MJPEG preview |
| Architecture lesson | YAML DAG + route subgraphs + fused kernels | minimal readable stacker | orchestration/Seestar ingestion |
