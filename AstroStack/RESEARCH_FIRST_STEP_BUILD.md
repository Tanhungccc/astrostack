# RESEARCH — What does a scientist-developer build FIRST in an astrophotography stacker? And AstroStack's step-0 reset plan

- **Author:** AI 1 (Theorist/Researcher, triad)
- **Date:** 2026-11-06
- **Scope:** research synthesis only — no source changes. Companion to `docs/11_PIPELINE_STAGES.md`, `docs/12_TEST_PLAN.md`, `docs/08_PROGRESS.md`.

---

## 1. Evidence: what real projects built first (verified sources)

| Project | What was built FIRST (evidence) | Implied early order |
|---|---|---|
| **LSST/Rubin** (pipelines.lsst.io) | The **Butler data repository** is tutorial part 1 — the data model/middleware (datasets, registry, datastore, dimensions) is the foundation everything runs on. Then "calibrating single frames" (part 2), display (part 3), focal-plane calibration (part 4), coadd (part 5), source measurement (part 6), catalogs (part 7). `lsst.ip.isr` = "Apply common instrument signature correction algorithms to a raw frame" (bias, dark, flat, fringe, overscan, crosstalk…) — ISR is the literal first processing stage. | Data model/I-O → calibrate (ISR) → display → coadd → measure |
| **Pan-STARRS IPP** (arXiv:1612.05245, "Pan-STARRS Pixel Processing: Detrending, Warping, Stacking") | The pipeline is documented as exactly three foundation modules: **detrending (calibration) → warping (common sky grid = registration) → stacking**, on top of a shared utility library (psLib). No fancier machinery appears before these exist. | I-O/utilities → calibrate → warp/register → stack |
| **DES** (arXiv:1801.03177, "The Dark Energy Survey Image Processing Pipeline") | Nightly **evolving** pipeline: single-epoch processing → calibration → image-quality checks → reprocess bi-annually with a refined pipeline → **coadd**. Difference imaging/transients were added as separate time-domain products later. Iterate end-to-end first, refine later. | Single-epoch calibrate → coadd, iterated nightly |
| **Siril** (free-astro.org wiki; official site) | Spiritual successor of Iris ("sirI-L"). Core from very early = **FITS-centric I/O + pre-processing (bias/dark/flat/cosmetic) + registration (star alignment, DFT, PSF) + stacking with normalization and rejection**; scripting. v1.0 landed 2022-03 after ~10 years of development; early versions up to v0.8 by François Meyer. Advanced tools (deconvolution, photometric calibration, gradient removal) came after the core loop. | I/O → calibrate → register → stack → enhance |
| **ASTAP** (hnsky.org/astap.htm) | Heart of the program = **internal star alignment (quad/"kite" pattern match) + stacking with calibration frames** (dark/flat). Plate solving and the FITS viewer/analyzer grew around that core. | Alignment/registration → stack → solve/viewer |
| **DeepSkyStacker** (deepskystacker.free.fr, introduction/technical) | Marketed as "all the pre-processing steps": you feed **lights + darks + bias + flats** and the program does **register + stack** and saves TIFF/FITS ("you go to bed, next morning you see the result"). Registration is star-detection-first (Gaussian fit on detected stars, ≥8 common stars). | Calibrate+register+stack as one batch; post-processing later |

## 2. Synthesis — the "build-first" pattern

Across all six projects the same order appears:

1. **Data model + I/O envelope first** — array layout, FITS header provenance, NaN/empty semantics, file discovery. (Rubin Butler; Siril FITS-first; PS1 psLib/warp grid.)
2. **The vertical slice `raw → calibrated → registered → stacked → visible`** — not horizontal layers. Calibration (bias/dark/flat) is stage 1 everywhere, never optional sugar; registration/alignment precedes any science stacking (DSS star-detection-first, ASTAP quad-match, PS1 warp); combine is the payoff; rejection/normalization variants come later.
3. **Display/stretch is an early loop-closer, not a prerequisite** — Rubin inserts display right after calibrate; DSS's whole pitch is "hand in frames, see a result next morning". You must *see* the slice work, but you don't build renderers first.
4. **Testing strategy** — known-truth synthetic frames and stable reference outputs (golden masters), deterministic bit-identical reruns, and cross-tool parity (e.g., SEP validated against SExtractor; AstroStack already does Siril parity). Injection–recovery style metrics for faint-signal claims.

## 3. Mapping AstroStack's existing 14 stages against the evidence

AstroStack already implements all 14 stages (inspect/filter/weights/normalize/registration/setup → tile read-calibrate-cosmetic-debayer-remap-combine → rejection map/drizzle/checkpoint/FITS+header/postprocess/telemetry). Relative to the table above the project is **far past step 0** — the product exists, has 471+ passing tests, real-data acceptance (825 frames), and Siril benchmarks.

What is genuinely *missing* is not an algorithm: it is the **golden-master corridor** — a synthetic, byte-deterministic end-to-end fixture pinning the primitive slice (discover → inspect → calibrate → register → combine → FITS+header → preview) to reference outputs. Evidence it is needed: the registration clip bug (high-pass percentile clip returning (0,0) on 60 px drift → FWHM 41 px, star loss) survived for **five sessions** and was only caught by a canary test. That is the classic failure mode of building layers without a pinned foundation.

## 4. Recommended FIRST STEP — reset-to-step-0 plan

**Recommendation: do NOT re-implement the algorithm stack. Reset = cut and pin the validation corridor around the minimal existing slice.**

Define "step 0" as one fully synthetic, byte-deterministic end-to-end slice:

`discover → inspect → calibrate (bias/dark/flat if given; no-op otherwise) → register (translation) → combine (mean & median) → write FITS with provenance → render preview PNG`

Deliverables (new, small):

1. `tests/synth/frames.py` — synthetic frame factory: constant sky + pedestal + Gaussian stars at known positions/flux, known per-frame dx/dy (±1…60 px), known bias/dark/flat masters, both mono and GRBG mosaics.
2. `tests/test_firststep_golden_master.py` — generates golden `.fits` fixtures once; thereafter asserts the current pipeline reproduces them **byte-identically** and stamps a `GOLDEN` header card. Runs in seconds, gates every commit.
3. Wiring through *existing* modules only: `fits_io.discover_fits_files/inspect_inputs`, `backends.calibrate_frame` (or no-op path), `cfa.estimate_translation` (CPU), `TileStacker` mean/median, `stack_fits` header write, `export`/MTF preview.

Measurable gates (acceptance):

| Gate | Criteria |
|---|---|
| G1 registration truth | recovered shifts < 0.05 px over 30 synthetic frames (SNR ≥ 20); no catastrophic (0,0) on 60 px drift (regression for the clip bug) |
| G2 combine correctness | stacked synthetic box (flat sky + stars + Gaussian noise) matches analytic expectation within 2% RMS; channel means balanced after debayer (< 1 ADU cast) |
| G3 determinism | two identical runs → same sha256 of output FITS |
| G4 provenance | header contains `NSTACK/NFRAMES`, `BIASCOR/DARKCOR/FLATCOR` reflecting actual masters, per-frame `HISTORY/REG` entries; no cards from unrun stages |
| G5 commit-gate cost | slice < 30 s CPU on 8×512² synthetic frames |
| G6 no regression | existing registration / recovery / no-calibration suites keep passing (snapshot) |

**Deliberately NOT built yet:** GPU batch paths, auto-weight, IKSS normalize, sigma/winsorized/GESD/WSC combines beyond mean/median, drizzle, rejection maps, checkpoint/resume, star recovery/removal, palette, wavelet denoise, GUI wiring. These stay frozen; the corridor is the gate through which they later enter.

## 5. Honest assessment — what already satisfies the first step (do not redo)

- **I/O + inspect + invariants:** `fits_io.py` (discover/inspect), `tests/test_fits_open_guard.py`, `tests/test_no_calibration_flow.py` (calibrate no-op + cosmetic), `tests/test_fits_layout_cfa.py`.
- **Registration (CPU translation):** `cfa.estimate_translation` with the 2026-11-05 root-cause fix (no-clip highpass + cubic warp); `tests/test_registration.py`, `tests/test_cfa_translation.py`, `tests/test_registration_gpu_batch.py`, `tests/test_integration_registration.py`.
- **Combine mean/median:** `TileStacker`; `tests/test_combine_methods.py`, `tests/test_pipeline.py`, `tests/test_median_nan.py`.
- **Final FITS + provenance header:** `tests/test_fits_stack.py`, `tests/test_defensive_pipeline.py`.
- **Preview/stretch:** `tests/test_preview.py`, `tests/test_export_stretch.py`.
- **Determinism/parity ethos** already used (GPU/CPU parity ≤ 1e-6, bit-identical reruns in acceptance runs).

So the reset's actual cost is one fixture + one test file + wiring — not module rewrites.

## 6. Surprising findings

1. **None of the surveyed projects started with display, advanced rejection, or fancy combines.** All start with data+I/O → calibrate → register → stack; the rest accretes. AstroStack's "first step" should therefore not be any algorithm at all — it is the pinned corridor.
2. **Rubin's tutorial inserts display immediately after calibration** — "see early results" is part of the first slice, validating AstroStack's preview-in-the-loop instinct.
3. **Registration is the historic silent killer** — both our own history (clip bug → FWHM 41 px → star loss) and DSS's thresholding lore show alignment truth is the first thing that must be *testable*, hence G1 is registration truth on synthetic frames, not SNR or speed.
4. Siril's "~10 years to 1.0" and DES's "nightly evolving pipeline" both confirm the mainstream strategy: iterate a working end-to-end slice, never build the full horizontal stack before seeing output.
