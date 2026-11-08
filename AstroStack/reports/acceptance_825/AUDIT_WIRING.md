# AUDIT_WIRING — Completeness + wiring audit

Date: 2026-11-04 · Scope: read-only review of `src/astrostack/`, `tests/`,
`docs/`. All findings verified by static trace (import graph / call-site grep)
at the line numbers cited.

Suite baseline (docs/09_HANDOFF.md): 526 passed / 0 failed / 1 skipped;
docs/08_PROGRESS.md later reports 584 passed. Nothing in this audit modifies code.

---

## 1. Dead / orphan code (exists in source, not reachable from any entry point)

| # | Item | Evidence |
|---|---|---|
| O1 | `src/astrostack/detection/source_extraction.py` (≈1 KB, classic SExtractor-like routines) and the whole `detection/` package | No `from astrostack.detection ...` anywhere in `src/` or `tests/`; only self-reference in `detection/__init__.py:2`. Not wired into CLI/GUI/AI agent. |
| O2 | `src/astrostack/quality/eccentricity.py` (≈1 KB, `measure_eccentricity`) | Not imported anywhere; `quality/__init__.py` does not re-export it. `main_window.py:2678` only *prints* `mean_eccentricity` from „aberration.py` — unrelated. |
| O3 | `src/astrostack/celestial/catalogs/openngc_importer.py` (≈3 KB, CSV conversion tool with `__main__`) | Never imported (loader reads `openngc.csv` directly, `catalogs/loader.py:171-180`). Utility-only. |
| O4 | `src/astrostack/ai/model_manager.py` (≈9 KB, model discovery/download manager) | Imported only by `tests/test_ai_agent.py`; production `ai/agent.py` and `integration/pipeline.py` use `ai/onnx_denoise.py` directly. Dead in production. |
| O5 | `src/astrostack/calibration_library.py` (≈5 KB, calibration-frame discovery/matching) | Imported only by `tests/test_calibration_library.py`; CLI `master` uses `calibration.py` (`cli.py:706`), GUI uses its own `_discover_calibration` (`gui/main_window.py:421`). Duplicate + dead. |
| O6 | `celestial/pcc.py::photometric_color_calibrate` (pcc.py:32) | Exported via `celestial/__init__.py:20` but has zero call sites in src/tests. The live PCC is `photometric_calib.py::photometric_color_calibration`. |
| O7 | `celestial/storage.py` helpers (`save_catalog`, …) | Loaded only as a side effect of `celestial/__init__.py:21`; no call site outside the module. |
| O8 | `postprocess` `background_model="tiled"` branch (`postprocess.py:867-883` → `background.py::tiled_background`) | No CLI flag or GUI control can select it; only direct library calls. CLI postprocess accepts `--background-model`? No such flag exists — branch unreachable. |
| O9 | GUI handler `_check_tilt_aberration` (`gui/main_window.py:2662-2683`) | Defined, never connected — the tilt/aberration workflow buttons route to `_run_optics_map` instead (`main_window.py:2082-2090`). |
| O10 | Workflow-panel buttons "debayer", "align", "color", "denoise", "deconv" (`gui/workflow_panel.py:23-27`) | Created but never connected in `_connect_signals` (`main_window.py:2079-2094`). Decorative only. |

Not orphan (verified alive): `algorithms/statistics.py` (used by
`stacking/sigma_rejection.py:273`), `gpu/*` (backends/fits_stack/integration),
`stacking/*` (fits_stack/integration), `wavelets.py` (postprocess),
`cosmetic.py` (fits_stack/integration), `artifacts/deepghost.py` +
`artifacts/transient.py` (postprocess), `quality_eval/patch_mae.py` (ai/agent
+ quality/analyzer), `atomic_memmap.py` (fits_io/fits_stack),
`pipeline.py` root tile framework (fits_stack/postprocess).

---

## 2. Accepted-but-inert flags / controls (parsed, but no effect or silent no-op)

| # | Flag / control | Where accepted | What actually happens | Severity |
|---|---|---|---|---|
| F1 | GUI Registration combo **"dft"** (`gui/main_window.py:880`) | Maps to `RegistrationMethod.DFT` (`main_window.py:358`) | `integration/pipeline.py:840` raises `"DFT registration is disabled; use star-based registration."`; the `except` at `pipeline.py:848-858` catches it and returns `(0.0, 0.0), None` → frames are stacked with **no alignment**, silently. `cli_advanced.py:194` already removed DFT from the CLI choices for exactly this reason; the GUI combo still advertises it. | High (silent misregistration) |
| F2 | `astrostack-adv stack --stack-method winsorized` / `linear_fit` (`cli_advanced.py:569`) | Parser accepts them | `stack_map` (`cli_advanced.py:195-196`) has no entries → `.get(..., SIGMA_CLIP)` silently falls back to sigma-clip. | Medium |
| F3 | `astrostack-adv spcc` writes the **input unchanged** (`cli_advanced.py:544-550`) | `out_img = res.calibrated_rgb if hasattr(res, "calibrated_rgb") else rgb` | `PhotometricCalibrationResult` (photometric_calib.py:55-65) has no `calibrated_rgb` attribute → `hasattr` is False → `out_img = rgb`; the `SPCC=APPLIED` header card is still stamped. The calibration is computed and then discarded. | High (command is a silent no-op) |
| F4 | `spcc` dead import (`cli_advanced.py:538-541`) | `from astrostack.gui.main_window import AstroStackMainWindow` in try/except-pass | Dead code; does nothing. | Low |
| F5 | `stack --palette` validated **after** the full stack runs (`cli.py:658-664`) | `--palette` without `--cfa-split` raises `StackError` post-stack | The stack is computed and written before the error surfaces; wasted compute, but not silently ignored. | Low (UX) |

All other CLI flags trace to a real implementation (verified):

- `stack` (`cli.py:615-673`): `--device/--workers/--tile-mb/--tile-rows/--bias/--dark/--dark-bias-subtracted/--flat/--register-grbg/--cfa-pattern/--registration-model(validated fits_stack.py:2963-2967)/--combine(14 modes, all handled)/--quality-from/--weight/--weight-auto-clip/--rejection-map/--drizzle/--drizzle-scale/--drizzle-pixfrac/--sigma-low/high/--sigma-iterations/--reject-saturated/--warm-fraction/--cfa-split/--palette/--star-removal/--overwrite/--resume/--normalize/--filter-fwhm-min/max/--filter-round-min/max/--filter-bkg-min/max` — all reach `stack_fits` params (`fits_stack.py:2810-2856`) and are consumed (filters at `fits_stack.py:3269-3298`; normalize/weights at `3334-3341`; rejection-map at `363+`).
- `postprocess` (`cli.py:674-694`): `--tile-mb/--overwrite/--denoise/--denoise-mode/--ghost-mask/--transient-mask` all reach `process_background_and_noise` (`postprocess.py:775-791`) with validation (`807-811`); `--star-removal` runs as a second in-place pass.
- `master` (`cli.py:695-719`): all flags reach `create_master` (`calibration.py:144-173`).
- `preview` (`cli.py:720-730`): `--max-size/--stretch(linear/asinh/ghs)/--asinh-q/--overwrite` reach `create_preview` (`preview.py:374+`, ghs at `261-316`, `398-399`).
- `color-calibrate` (`cli.py:735-740`, `772-837`): `--method/--n-stars/--gaia-mag-limit/--match-radius/--no-fallback/--overwrite` all consumed in `_run_color_calibrate`.
- `optimize` (`cli.py:741-765`): `--crop-margin/--sigma/--no-deconv/--out-dir` all reach `auto_optimize` (`auto_optimize.py:420-434`).
- `astrostack-adv` (`cli_advanced.py`): `--fast/--best/--stack-method/--reg-method/--quality-threshold/--sigma/--drizzle/--drizzle-scale/--cfa-pattern/--color-cal/--no-auto-finish/--palette/--export/--saturation-boost/--no-gpu/--quiet/--deblend/--lucky/--lucky-fraction/--deconv-rl/--deconv-iters/--deconv-psf` → `ProcessingConfig` (`cli_advanced.py:218-244`), with deblend/lucky/RL consumed in `integration/pipeline.py:1189-1318`.

---

## 3. Duplication (same job in multiple code paths — divergence risk)

| # | Job | Implementations |
|---|---|---|
| D1 | Stack combination | (a) out-of-core `fits_stack.stack_fits` + `pipeline.py::TileStacker`/backends (12 modes); (b) in-memory GUI `integration/pipeline.py` own strategies `_stack_streaming`, `_stack_median_large`, `_stack_in_memory` (drizzle), `_stack_lucky` (pipeline.py:1356-1470); (c) legacy `stacking/pipeline.py` + `stacking/{median,weighted,sigma_rejection,winsorized,linear_fit_rejection}.py`. |
| D2 | Photometric colour calibration | `photometric_calib.py::photometric_color_calibration` (live) vs `celestial/pcc.py::photometric_color_calibrate` (orphan, O6). |
| D3 | Plate solving | `celestial/plate_solving.py` (offline, used by GUI/finish_guided), `celestial/astrometry_net.py` (online, GUI), `finish_guided.py::solve_stack_wcs` (catalog-assisted). |
| D4 | Quality scoring | `quality/analyzer.py` (CLI `quality` cmd), `quality/quality_score.py` + `gpu/quality_gpu.py` (integration/agent), `integration/pipeline.py::assess_image_quality`. |
| D5 | Calibration-master/` | `calibration.py::create_master` (CLI), `calibration_library.py` (dead, O5), `integration/pipeline.py::_discover_calibration` (GUI). |
| D6 | Denoise | `postprocess.py::nlmeans_denoise/epf_denoise` (CLI postprocess), `ai/onnx_denoise.py` N2V (finish chain), `denoise/lucky_imaging.py` (lucky combo). |
| D7 | Debayer | `cfa.debayer_grbg_bilinear`, `rcd.py`, `gpu/debayer_gpu.py`; pattern mapping `cfa.convert_pattern_to_grbg`. |
| D8 | Star detection | `quality/star_detection.py` (live), `registration/star_alignment.py::detect_stars` (live), `detection/source_extraction.py` (dead, O1). |

---

## 4. Still-open backlog (cross-checked against docs/08_PROGRESS.md, docs/09_HANDOFF.md)

Closed per docs (no action): mold-stack rejects map-as-FITS, star removal,
auto_optimize, GUI tweaks, kill-resume (P5 drill DONE), GPU drizzle/WSC,
auto-weight/IKSS parallel, rejection-map-as-FITS, GESD, min/max/sum,
normalize+matrix tests, benchmark-vs-Siril (paused).

Still open / newly found:

| # | Item | Evidence / note |
|---|---|---|
| B1 | **AtomicMemmap wiring at 3 `np.memmap` call-sites in fits_stack** | docs/08_PROGRESS.md has the row marked ⏳ OPEN; handoff P1.5 says "only if needed". Still unimplemented. |
| B2 | **Benchmark vs Siril on real data — paused** | docs/08_PROGRESS.md (benchmark row: measured parts done, pixel gate pending). |
| B3 | **Large-mosaic tiled star removal** | `star_removal.py::remove_stars` (`star_removal.py:203+`) is whole-image in-memory (no tiling); CLI `--star-removal` (cli.py:60-117) loads the entire FITS. Fine for single frames, risky for large stacks. |
| B4 | **GUI lacks ghost-mask / transient-mask / denoise-mode controls** | PostProcessPanel (`gui/main_window.py:737-843`) exposes only model/denoise σ/CLAHE/colour; `--ghost-mask`, `--transient-mask`, `--denoise-mode` are CLI-only. |
| B5 | **GUI lacks deblend / lucky / RL controls** | Only `astrostack-adv` CLI wires them via `ProcessingConfig` (`cli_advanced.py:240-243`); GUI ProcessWorker never passes them. |
| B6 | **No CLI/GUI selector for `background_model="tiled"`** | O8 — implemented but unreachable. |
| B7 | **Rejection-map benchmark** | Map output exists (FITS image sidecar + drizzle consumption); no dedicated benchmark vs Siril's rejection math. |

---

## 5. Wiring risks: post-process chain composition and shape/axis assumptions

Verified composition (CLI `postprocess`, `cli.py:674-694`):

1. `--ghost-mask` → `_compute_ghost_mask` (DeepGhostDetector ONNX if
   `ASTROSTACK_GHOST_MODEL` set, else analytic `ray_tracing_mask` fallback —
   `postprocess.py:658-680`).
2. `--transient-mask` → `_compute_transient_mask` (native-res probe,
   `postprocess.py:687-701`).
3. Both masks filled with robust local background before background fit and
   denoise (`postprocess.py:992-999`, `_fill_masked_with_local_background`).
4. Background fit → `--denoise` / `--denoise-mode {nlm,epf,wavelet}`
   (`postprocess.py:775-791`, validation at 807-811).
5. `--star-removal` runs as a *second* in-place pass after
   `process_background_and_noise` returns (`cli.py:686-693`).

Shape/axis audit:

- `process_background_and_noise` accepts **only channels-first `(3,H,W)`** and
  raises otherwise (`postprocess.py:806-809`). The CLI stack writes channels-first
  (`fits_stack` output `(3,H,W)`), and the GUI pipeline also transposes to
  channels-first before writing FITS (`integration/pipeline.py:259-262`), so
  today both flows are consistent — but any future channel-last writer would
  fail loudly (good) rather than corrupt (good, but worth a test).
- `_apply_star_removal_to_fits_file` explicitly normalizes `(H,W,3)` → `(3,H,W)`
  before `remove_stars` and back after (`cli.py:83-92`); star-map sidecar is
  channels-first (`cli.py:103-116`).
- `_apply_palette_to_fits_file` accepts both layouts (`cli.py:44-49`).
- `color-calibrate` normalizes to `(H,W,3)` internally and writes channels-first
  (`cli.py:795-835`).
- RL deconvolution (astrostack-adv) runs **before** deblending on internal
  channels-last data (`integration/pipeline.py:1189-1217`), both guarded to
  revert to the input on non-finite output. No axis bug found.

Top wiring risks:

| # | Risk | Evidence |
|---|---|---|
| W1 | **DFT registration silently no-ops in GUI** (see F1) — worst finding: user sees "registered" stack that is not aligned. | `gui/main_window.py:880`, `integration/pipeline.py:840,848-858` |
| W2 | **SPCC command silently writes input unchanged** (see F3). | `cli_advanced.py:544-550`, `photometric_calib.py:55-65` |
| W3 | `--stack-method winsorized/linear_fit` silently degrades to sigma-clip in astrostack-adv (see F2). | `cli_advanced.py:569,195-196` |
| W4 | `--palette` validation happens after full stack run (wasted compute on misuse). | `cli.py:658-664` |
| W5 | Postprocess rejects channels-last input — today safe, but the GUI prints `(H,W,3)` internally; a future save-path change would break GUI post-process. | `postprocess.py:806-809` vs `integration/pipeline.py` internal layout |

---

## 6. Method

- Static import graph over `src/`, `tests/`, `docs/`, `scripts/`, `bench_siril/`
  (AST-based, dotted-path aware) for orphan detection (section 1).
- CLI flag tracing: each argparse action → `main()` dispatch → callee signature →
  grep for consumption inside the callee (section 2).
- GUI surface: every `clicked`/`triggered` connection in `gui/main_window.py`
  enumerated; unconnected buttons/handlers flagged (O9/O10, F1).
- Composition/shape: read `process_background_and_noise` end-to-end plus the CLI
  wrapper order; cross-checked `_save_image` layout normalization.
