# AstroStack — Project History

Consolidated from the root status reports (`FINAL_REPORT.md`, `PHASE1_COMPLETION_REPORT.md`,
`PHASE2_*`, `PHASE3_GPU_COMPLETE.md`, `PROJECT_DASHBOARD.md`, `STATUS.md`,
`docs/04_HISTORY/BUG_INVESTIGATION_2026-11-02.md`, `docs/05_AUDITS/`, `docs/06_CELESTIAL/PHASE4_CELESTIAL_DATABASE.md`,
`integration_summary.md`). Those one-off reports are superseded by this file.
For current architecture see `docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md`; for operations see `docs/02_OPERATIONS/OPERATIONS.md`.

## 1. Project at a glance

- **Goal**: Windows-first astrophotography stacking app (CLI + PySide6 GUI). Out-of-core FITS
  stacking; optional CuPy/CUDA backend; no generative AI ever creates or edits image pixels.
- **Hardware target**: RTX 5060 Laptop GPU (8 GB VRAM, SM 8.9), Intel i7-13700H, Windows 10/11.
- **Reference implementation**: vendored Siril source (`siril-master/`) — used as a *mathematical
  reference only* (GPLv3; no code copied).
- **Primary test dataset**: Eagle Nebula, 475 frames, 3840x2160 GRBG 16-bit, 10 s exposures
  (~7.88 GB), plus a 6,027-entry logical stress set (~100 GB of hard links to 6 base files).
- **Active window**: 2026-10-26 to 2026-11-04 (about 10 days, developed with parallel AI agent teams).

## 2. Timeline

```mermaid
timeline
    title AstroStack build phases (2026)
    section Foundation
        Oct 26 : Phase 1 — statistics (MAD/BWMV/IKSS) in C + CUDA + pybind11, AI agent framework, GUI skeleton
    section Algorithms
        Oct 27 : Phase 2 — quality (2a), registration (2b), stacking (2c), integration + CLI (2d)
    section GPU + Celestial
        Oct 28 : Phase 3 — CUDA quality/registration kernels (implemented, not hardware-verified)
        Oct 28 : Phase 4 — celestial: plate solving, catalogs, PCC design
    section Correctness era
        Nov 01 : Siril-parity audit (A1–A15) + color-pipeline audit (Helix)
        Nov 02 : Full codebase bug investigation (104 findings)
        Nov 03+ : Fix batches — registration geometry, color pipeline, guards/dispatcher/telemetry ("Wave 1")
    section Consolidation
        Nov 04 : Docs consolidated; MATSIX architecture doc; Siril-parity doc
```

### Phase table

| Phase | Date | Delivered | Size / tests | Report of record |
|---|---|---|---|---|
| 1 — Foundation | 2026-10-26 | Siril statistics ported: MAD, MAD-sigma (x1.4826), BiWeight Midvariance (c=9), IKSS-lite/full, SIMD std dev. C library + CUDA kernels + pybind11 bindings + CMake (SM 89). Python `algorithms/statistics.py` with native fallback. AI agent framework (`ai/agent.py`, `ai/model_manager.py`), PySide6 GUI skeleton, 3 build targets | ~7,867 lines, 67+ tests | `FINAL_REPORT.md`, `PHASE1_COMPLETION_REPORT.md`, `STATUS.md` |
| 2a — Quality | 2026-10-27 | Moffat + Gaussian PSF fitting (auto-select by R²), LoG star detection, FWHM, quality score 0–100 (`src/astrostack/quality/`) | ~1,200 lines, 29 tests | `docs/archive/PHASE2A_QUALITY_ESTIMATION.md (archive)` |
| 2b — Registration | 2026-10-27 | DFT phase correlation (Hann window, parabolic sub-pixel), star triangle matching + RANSAC affine, Brown-Conrady distortion (k1/k2/p1/p2), auto/hybrid pipeline (`src/astrostack/registration/`) | ~1,800 lines, 27 tests | `PHASE2B_REGISTRATION_COMPLETE.md` |
| 2c — Stacking | 2026-10-27 | Sigma rejection (MAD-based), median, quality-weighted (power-law), drizzle (Fruchter & Hook 2002), orchestration pipeline (`src/astrostack/stacking/`) | ~1,400 lines, 27 tests | `PHASE2C_COMPLETION.md` |
| 2d — Integration | 2026-10-27 | `integration/pipeline.py` (IntegratedPipeline, FAST/BALANCED/BEST modes, `quick_stack()`), `cli_advanced.py` (stack/quality/register/calibrate/info), `docs/02_OPERATIONS/OPERATIONS.md §9` | ~900 lines | `PHASE2_FINAL_REPORT.md`, `PROJECT_DASHBOARD.md` |
| 3 — GPU acceleration | 2026-10-28 | CUDA kernels for quality estimation and registration (cuFFT Hann→R2C→correlate→parabolic, triangle hash, cuRAND RANSAC, texture warp), `use_gpu` plumbing, `--gpu/--no-gpu`, batch sizing = floor(6000 MB / frame / 2.0) capped 100, `examples/gpu_benchmark.py`. **Stacking kernels never built; native extension never compiled/verified** — all speedup numbers in that report are targets, not measurements | ~2,150 lines CUDA | `PHASE3_GPU_COMPLETE.md` (header states "IMPLEMENTED, NOT HARDWARE-VERIFIED") |
| 4 — Celestial | 2026-10-28 | Triangle-hash plate solving + PCC + annotation design against Siril catalogs. Current verified scope: catalog query + bounded local triangle/RANSAC TAN-WCS solver (`celestial/`); blind all-sky solving, CUDA catalog acceleration, annotation drawing not verified | design doc | `docs/06_CELESTIAL/PHASE4_CELESTIAL_DATABASE.md` |
| Correctness era | 2026-11-01 → 11-03 | Siril-parity audit A1–A15 (suite 219 → 245), color-pipeline audit, 104-finding bug investigation, fix batches, guards layer + hardware dispatcher + telemetry ("Wave 1"), color-calibrate CLI wired end-to-end (200 tests at that point) | suite grew to 333+ tests | `docs/05_AUDITS/AUDIT_IMAGE_PROCESSING.md`, `docs/05_AUDITS/AUDIT_COLOR_PIPELINE.md`, `docs/04_HISTORY/BUG_INVESTIGATION_2026-11-02.md`, `integration_summary.md` |

### Beyond the reports (verified current state, 2026-11-04)

- Out-of-core CLI `stack --combine` accepts `mean`, `median`, `sigma-clip`, `winsorized-sigma`,
  `weighted`, `linear-fit` (`src/astrostack/cli.py`) — the in-progress wiring noted by
  `ARCHITECTURE_MATSIX.md` §6 has landed. `weighted` requires `--quality-from` scores JSON.
- Guards layer, device dispatcher (`device.py`), FD limiter, telemetry JSONL, frame rejection,
  warm-pixel repair, CFA-split narrowband stacking (`--cfa-split`, `--palette SHO/HOO/FORAXX`)
  are implemented — none of the early phase reports mention them; they come from the fix waves.
- The native C++/CUDA extension (`astrostack_native`) remains optional and unbuilt; the verified
  GPU path is CuPy.

## 3. Difficulties encountered & how they were solved

Format: problem → root cause → fix → status. Sources: `docs/04_HISTORY/BUG_INVESTIGATION_2026-11-02.md`
(104 findings: 4 P0, 18 P1, 30 P2, 52 P3), `docs/05_AUDITS/AUDIT_IMAGE_PROCESSING.md` (A1–A15),
`docs/05_AUDITS/AUDIT_COLOR_PIPELINE.md`, `AGENTS.md`, `docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md`.

### 3.1 The registration triple-bug (the "59 px mystery")

Field symptom: on Seestar light-pollution frames whose stars were suppressed per-frame, the
stacker confidently applied a bogus ~59 px drift and produced a soft, streaked stack.

| # | Problem | Root cause | Fix | Status |
|---|---|---|---|---|
| 1 | RANSAC could never reach the correct transform hypothesis | `star_alignment.py` `group_slices` advanced 3 points per match while each match occupies 18 points (6 permutations x 3 pairs) — only match 0's permutations were ever sampled; a garbage affine (scale 1.26, −2879 px) won from 3 bad matches in 2000 draws | Rebuild `group_slices` per match/permutation; regression test with correct matches interleaved among wrong ones | Fixed (fix-wave batch 1) |
| 2 | Wrong solution passed the confidence gate (0.069 > 0.05) | Confidence counted *points* (each inlier pair tripled by 6 permutations), not unique matches; docstring claimed "fraction of inlier matches" | Dedupe `(ref_idx, mov_idx)` pairs; confidence = unique inlier pairs / unique total pairs | Fixed |
| 3 | Translation registration under-corrected by exactly 2x | Shift measured on green superpixels (H/2) but applied in full-resolution sensor coordinates without x2 — every frame resampled with half the needed shift ("double stars", soft stack) | Consume superpixel units correctly at the consumer; regression tests `tests/test_cfa_translation.py` (audit item A2; similarity ECC seed fixed as consequence A3) | Fixed |
| 4 | `astrostack-adv stack` doubled star offsets (audit A1) | `integration/pipeline.py` warped with cv2 `warpAffine`, which treats the matrix as a *forward* map; every other consumer used the backward map — two paths disagreed by sign | Unified on the backward-map (`_apply_affine`) convention; `tests/test_registration_geometry.py` | Fixed |
| 5 | Sub-pixel shifts under-reported up to 35% (audit A5) | `cv2.phaseCorrelate` refines the peak with a separable parabola, biased on band-limited star fields | Phase-only correlation surface + 256x DFT peak resampling (Guizar-Sicairos et al. 2008) + 3-point parabola; wrapped signed periodicity (−3 px no longer +93 px) | Fixed |

Cross-cutting lesson recorded in the bug report: the three independent registration failures
(decimation aliasing → unreachable hypothesis → mis-counted confidence) *together* explain the
field phenomenon; a consensus guard alone ("phase-consensus guard" backlog idea) has nothing to
consensus on until all three are fixed.

### 3.2 Per-frame star suppression on Seestar LP frames

- **Problem**: frames from the Seestar S30 Pro under light pollution had suppressed stars;
  triangle matching fed on noise; `detection/source_extraction.py` used whole-image std as noise
  (inflated by stars/LP) and a 0.3 quantile marked 70% of pixels as sources.
- **Root cause**: detection parameters not scaled for decimated input (`[::ds]` without
  anti-aliasing at default `downscale_for_estimation=4`) — ~3 px FWHM stars vanish; two-stage
  refinement scored the coarse matrix on decimated coordinates, so support was always ~0 and the
  consensus gate killed frames with real rotation.
- **Fix**: fix batches — coarse/refined in one coordinate space, anti-aliased decimation;
  corrupt-frame rejection (`_frame_rejection_reason` / `guards.reject_corrupt_frames`) now drops
  black/truncated inputs at the I/O boundary instead of stacking them.
- **Status**: registration coordinate-space fixes fixed; detection robustness partially improved;
  frame rejection is live today.

### 3.3 N2V denoise after background extraction → NaN regions

- **Problem**: Noise2Void denoising after background extraction produced NaN areas.
- **Root cause**: BE's low-frequency residuals break N2V's pixel-independence assumption.
- **Fix**: ordering rule in the interaction matrix (`ARCHITECTURE_MATSIX.md` §5): run N2V on the
  linear stack *before* BE. Related P2: `ai/onnx_denoise.py` used `Path` without importing it,
  silently killing the torch-DLL setup for the CUDA EP every run.
- **Status**: documented ordering rule + import fix.

### 3.4 Chroma rim / nebula desaturation (color pipeline audit, 2026-11-01)

Benchmarked against the user's Siril reference render of Helix (NGC 7293), stage by stage:

- **Problem**: AstroStack output grayed out the nebula; Ha rim red-excess disappeared; blue
  chroma speckles appeared after saturation boost.
- **Root causes** (ranked in the audit):
  1. star-WB was applied **twice** (auto-finish + render/export chain), desaturating the nebula —
     Siril's SPCC/PCC neutralizes the background while keeping nebula color;
  2. chroma noise untreated at 16–100 px scales (per-pixel wavelet denoise already handled −91%
     of speckle);
  3. CFA drizzle introduced ~10 ADU channel offset vs. natural channel imbalance;
  4. no photo-export module (the preview chain is an *analysis* render, not an aesthetic one).
- **Fix / plan**: wavelet chroma denoise (done), agent-selected CFA drizzle without absolute
  quality gate (done), `photo_export()` (no star-WB, sigma black point, asinh/GHS, parameterized
  saturation boost, mid-scale chroma flattening before boost) — P1 item of the audit; PCC to
  replace star-WB in auto-finish for broadband (P3); rim locator rewrite by ring structure (P4).
- **Status**: partial — denoise + agent selection landed; photo-export module and PCC swap were
  still open items at consolidation time.

Related color bugs fixed on the way: per-channel export stretch destroying sky color (A7, shared
luminance limits), RCD demosaic chroma parity swapped (A9, re-implemented Hamilton-Adams green +
directional chroma), quality saturation measured against `image.max()` (A12, native-scale
percentile ceiling), `celestial/pcc.py` never engaging the photometric fit (A15).

### 3.5 Gaia TAP 500s → hexagonal chunking → chunk-gap discovery

- **Problem**: Gaia TAP server returns HTTP 500 on wide+faint cone queries.
- **Fix (works)**: `query_gaia_field` retries then chunks the field hexagonally (7 cells of
  radius R/2); offline cache lookup picks the densest covering field (angular coverage + RA wrap).
- **Follow-up bug (bug investigation #9, P1)**: the 6 outer lenses leave gaps between cells —
  worst-case rim points are 0.619R from the nearest two cells, ~3.7% of the disk area has no
  stars — and the incomplete result was **cached under the full-radius name**, poisoning all
  later offline lookups. Correct geometry: ring at `(sqrt(3)/2)*R ≈ 0.866R` with cell radius R/2
  (worst case exactly 0.5R); plus cache versioning to invalidate the old files. Separate finding:
  `cosd = max(cos(dec), 0.2)` under-offsets fields at |dec| > 78°.
- **Status**: chunking + densest-covering cache live; ring fix and cache versioning were in the
  fix plan at consolidation time.

### 3.6 Memory / tiling constraints (the reason out-of-core exists)

- **Problem**: median of N frames classically needs an N x H x W float32 scratch; 475 4K frames
  cannot fit in 8 GB VRAM / system RAM; Windows holds a file handle per open FITS.
- **Solutions built**:
  - tile pipeline with `--tile-mb` / `--tile-rows`; full-width strips when the budget allows (to
    avoid re-reading inputs per horizontal tile); error before starting if one pixel cannot fit
    the budget instead of silently changing algorithm;
  - disk-backed float32 work image + atomic per-tile checkpoint, `--resume` validates
    paths/sizes/mtimes/settings; `--overwrite` discards;
  - median masters: staged single-pass read into a disk-backed scratch cube, space preflight on
    the output drive;
  - FD limiter `_OpenFitsLimiter` bounds concurrent `fits.open` calls (`ASTROSTACK_MAX_OPEN`,
    default 96);
  - CuPy pool capped at import (`min(90% VRAM, tile + 256 MiB)`); runtime OOM halves the row
    chunk up to 4 times, then falls back to `CpuBackend` (telemetry `oom_fallback` events);
  - winsorized-sigma buffers only one tile's frame samples; streaming sigma-clip re-reads frames
    once per refinement round (4 passes at 3 rounds).
- **Status**: live (verified in `fits_stack.py`, `backends.py`, `device.py`).

### 3.7 Python 3.15 wheel gaps

- **Problem**: PySide6, CuPy and onnxruntime ship no wheels for Python 3.15 (the machine's
  default interpreter), so GUI and GPU paths fail there.
- **Fix/working state**: run GUI/GPU on `py -3.10` (project floor `requires-python >= 3.10`);
  CLI-only CPU stacks work on newer interpreters. Windows encoding: `PYTHONUTF8=1` required for
  build/paths with Vietnamese characters; `torch.onnx.export` needs it too (`python -I` drops it).
- **Status**: documented in `ARCHITECTURE_MATSIX.md` §6; still true at consolidation.

### 3.8 Dead-on-arrival features shipped as working (P0s from the investigation)

- `postprocess.py` compared a str-Enum's `.name` to `"channels-last"` — always True →
  Background/CLAHE preview dead; in the GUI one click of "Preview Post-process" stuck `_post_cfg`
  on and froze preview rendering until restart. Fixed (enum compare + clear-on-failure).
- `finish_guided.py` à-trous kernel subsampled itself (total weight 0.25 instead of 1) →
  auto-finish output darkened by a fake −2.5σ and never denoised. Fixed (`kk[::step, ::step] = kern`).
- `stacking/pipeline.py` crashed on RGB 4D input for SIGMA_CLIP/WEIGHTED (only MEDIAN had a 4D
  branch) — the GUI's default color stack crashed. Fixed (per-channel split).
- `WEIGHTED_SIGMA_CLIP` ignored sigma rejection entirely (mask broadcast from the stacked image —
  a 100000-ADU cosmic ray survived at 20081.7 vs 102.4 under SIGMA_CLIP). Fixed (per-frame mask).
- `astrostack-adv spcc` wrote the input image unchanged, stamped "SPCC: APPLIED"
  (`hasattr(res, "calibrated_rgb")` always False; real field is `rgb`), losing WCS/provenance in
  the rewrite. Fixed.
- Drizzle dropped edge pixels of each drop (22–44% footprint loss; integer-dither clusters → 75%
  NaN output) and its phase canvas was offset 0.5 output-px from the warp convention; CFA drizzle
  returned per-pixel single-color planes (2/3 NaN FITS) with no mosaic-rebuild step. Fixed by the
  vectorized NaN-safe, surface-brightness-conserving rewrite (A6) + geometry fixes.
- `quality/psf.py`: Gaussian FWHM inflated sqrt(2)x (formula used 2.355σ on `exp(-(r/σ)²)` for
  which FWHM = 1.665σ), Moffat used the x axis for both coordinates and swapped cx/cy. Fixed.

### 3.9 Process lesson (recorded in the bug report)

333 tests were green while 18 P1 bugs existed, because tests pinned wrong behavior (e.g.
`dx == 1.0` for a 2 px shift), avoided the failing configuration (drizzle with `dx=0`,
`pixfrac=1.0`), or never covered the feature at all (`drizzle_cfa`, WINSORIZED, SPCC CLI).
Fix batches therefore required discriminating A/B tests with known ground truth — the audit's
method: synthetic scene → known truth → compare, each finding reproduced by a runnable probe.

## 4. Decision log

| Decision | Why |
|---|---|
| Out-of-core tiled processing as the core design | 475-frame 4K datasets must stack on 8 GB VRAM / consumer RAM; tiles bound working memory; disk-backed work image + per-tile checkpoint gives crash resume for free |
| Channels-first `(3, H, W)` for CLI FITS output; channels-last `(H, W, 3)` in the GUI pipeline | FITS convention stacks planes along axis 0; GUI/Qt tooling expects HxWxC; explicit adapters in `representation.py`; `postprocess` assumes channels-first (known asymmetry, guarded at entries) |
| Internal GRBG canonical mosaic (`convert_pattern_to_grbg`) with metadata-only detection | One debayer path for RGGB/GRBG/BGGR/GBRG; `detect_cfa_pattern` must only classify Bayer when `BAYERPAT`/`XBAYROFF`/`YBAYROFF` exist — mono frames default to None, never guessed from camera name |
| Guards layer (`guards.py`) + chaos-check protocol | The bug era showed silent corruption is the worst failure mode; every boundary checkpoint either degrades loudly (screening helpers never raise) or stops the line (`StackError` naming the location); a guard without a poison-fed chaos test counts as not wired |
| Dynamic hardware dispatcher (`device.py`) with probe → budget → fallback | Same code on laptop CPU / 8 GB RTX 5060 / bigger GPUs; `--device auto` falls back at startup, explicit `--device cuda` never silently does; runtime OOM always falls back (halve rows x4 → CPU) |
| Telemetry as best-effort JSONL (`<out>/.astrostack-telemetry.jsonl`) | Post-mortems of dispatch/OOM/rejections must never break a stack; append-only, one JSON object per decision (`dispatch`, `frames_rejected`, `oom_fallback`, `done`) |
| CuPy as the verified GPU path; native C++/CUDA extension optional | Python CuPy works today; the pybind11 extension requires a toolchain most users lack; `backend_status()` reports it separately and its absence never costs correctness |
| Mean as default combine; rejection opt-in | Aggressive thresholds reject legitimate faint signal or poorly registered structure; user must opt in (`sigma-clip`, `winsorized-sigma`), inspect results |
| NaN = missing data, propagated | A pixel with no valid samples stays NaN — never fabricated background; preserves honesty of the science path through to final uint8 render |
| Siril as read-only mathematical reference | GPLv3 vs non-GPLv3 AstroStack — formulas and file-by-file review only; parity claims limited to actually reviewed files (`match.c`, `3stars.c`, `sum.c`) |
| No generative AI in pixel math | Deterministic, reproducible science output; AI confined to workflow suggestion / denoise models trained self-supervised on the user's own data (N2V) |

## 5. Test suite history

| Date / milestone | Suite state |
|---|---|
| Phase 1 (10-26) | 67+ tests |
| Phase 2 complete (10-27) | ~150 tests, 99.3% pass |
| Siril-parity audit (11-01) | 219 → 245 passed, 1 skipped |
| Color pipeline integration (11-02) | 200 passed, 1 skipped |
| Bug investigation baseline (11-02) | 333 passed, 1 skipped — with 104 known findings |
| Consolidation (11-04) | 48 test files under `tests/`; run `python -m pytest -q` from repo root (pythonpath=src) |

Real-data smoke test (from `AGENTS.md`): 5 M45 frames through
`python -m astrostack.cli stack test5 test5_out.fits --register-grbg --registration-model
translation --overwrite --tile-mb 64`; verify balanced channel means and visible structure.
