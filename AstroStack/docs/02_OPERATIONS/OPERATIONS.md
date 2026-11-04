# AstroStack — Operations Handbook

How AstroStack is operated day to day: the end-to-end pipeline, every CLI command, the GUI
quick-start, GPU controls, telemetry, and the module map. Flag lists reflect
`src/astrostack/cli.py` and `src/astrostack/cli_advanced.py` as of 2026-11-04.
Deep architecture (three-matrix model, dispatcher internals, guards, interaction matrix):
`docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md`. Siril algorithm-by-algorithm parity: `docs/03_PARITY/SIRIL_PARITY.md`.

## 1. End-to-end flow

```mermaid
flowchart TD
    RAW["RAW FITS frames<br/>(lights + bias/dark/flat)"] --> DISC["Discovery + CFA sniff<br/>fits_io.discover_fits_files / detect_cfa_pattern"]
    DISC --> REJ{"Corrupt/black frame?<br/>(<95% finite or zero-variance black)"}
    REJ -- reject --> TEL1["stderr + telemetry frames_rejected"]
    REJ -- keep --> MAST["Masters (optional, one-time)<br/>astrostack master bias/dark/flat<br/>median (default) or mean"]
    MAST --> CAL["Calibrate per tile<br/>bias/dark subtraction, flat normalize<br/>+ optional warm-pixel repair (--warm-fraction)"]
    CAL --> CFA{"Bayer mosaic?"}
    CFA -- yes --> DEB["Debayer to RGB<br/>(internal GRBG bilinear; or --cfa-split super-pixel planes)"]
    CFA -- mono --> REG0["Frames must already be registered"]
    DEB --> REG["Registration<br/>translation (phase corr.) or similarity (ECC)<br/>astrostack-adv: star RANSAC / dft / drizzle"]
    REG --> STACK["Stack (combine)<br/>mean / median / sigma-clip / winsorized-sigma / weighted / linear-fit<br/>Siril-exact: mad / median-sigma / percentile<br/>out-of-core tiles + checkpoint/resume"]
    STACK --> PP["Postprocess (optional)<br/>astrostack postprocess: background surface removal<br/>(+ --denoise soft shrink)"]
    PP --> COL["Color calibrate (optional)<br/>astrostack color-calibrate: Gaia PCC / star WB / gray-world"]
    COL --> EXP["Preview + Export<br/>astrostack preview PNG (ZScale + linear/asinh/ghs)<br/>export JPG/PNG with MTF stretch (GUI / astrostack-adv)"]
    STACK -.-> TEL2["telemetry .astrostack-telemetry.jsonl<br/>dispatch / oom_fallback / done"]
    TEL1 --> TEL2
```

Two frontends drive the same math:

- **`astrostack`** (`cli.py`) — the out-of-core, tile-based scientific stacker. FITS output is
  channels-first `(3, H, W)` float32 (mono `(H, W)`). Recommended for large datasets.
- **`astrostack-adv`** (`cli_advanced.py`) — the in-memory, AI-assisted pipeline
  (`integration/pipeline.py`, channels-last `(H, W, 3)`): quality gating, star registration,
  drizzle, auto-finish (BE + SCNR + denoise), palette mapping, preview export. `python -m
  astrostack.cli_advanced <cmd>`.
- **GUI** (`gui/main_window.py`) — wraps the in-memory pipeline with preview, quality table and
  post-process tab.

## 2. Command cookbook — `astrostack` (out-of-core CLI)

### `stack` — register and combine FITS frames

```
astrostack stack <input_dir> <output.fits> [flags]
```

| Flag | Purpose |
|---|---|
| `--device auto\|cpu\|cuda` | backend selection (default `auto`; explicit `cuda` never silently falls back at startup) |
| `--workers N` | CPU frame workers, 0 = safe default (cores − 1) |
| `--tile-mb` / `--tile-rows` | per-tile memory budget (MiB) / hard row cap; default auto from device probe |
| `--bias` / `--dark` / `--flat` | master paths (same dimensions required) |
| `--dark-bias-subtracted` | dark master has bias already removed (must match how the master was made) |
| `--register-grbg` | debayer CFA lights to RGB and register before stacking |
| `--cfa-pattern RGGB\|GRBG\|BGGR\|GBRG` | explicit override when FITS metadata is absent/wrong (never guessed) |
| `--registration-model translation\|similarity` | phase-correlation translation (default) or ECC bounded rotation/scale (±5°, scale 0.90–1.10) |
| `--combine mean\|median\|sigma-clip\|winsorized-sigma\|weighted\|linear-fit\|mad\|median-sigma\|percentile` | combination method (default `mean`; all except mean/sigma-clip/weighted buffer one tile's frames; `weighted` takes weights from `--quality-from` or `--weight auto`). `mad`/`median-sigma`/`percentile` are **Siril-exact** (`rejection_float.c`), small-stack friendly |
| `--quality-from <json>` | per-frame quality scores for `--combine weighted` (one number per frame, sorted discovery order) |
| `--weight uniform\|auto` | weight source for `--combine weighted`. `auto` runs a CPU pre-pass on a center crop of every kept frame, scores `nbstars × fwhm × snr` (`fits_stack._compute_auto_weights`), median-normalizes and ±5-MAD clamps, and **overrides** `--quality-from`; header records `WHTSRC=AUTO`. Siril's `-weight=wfwhm` equivalent |
| `--weight-auto-clip F` | percentile clip for `--weight auto` (default 5.0): frames below the `F`th percentile of the raw score are zero-weighted; `0` disables. Header records `WHCLIP` |
| `--sigma-low` / `--sigma-high` / `--sigma-iterations` | clipping thresholds (default 3/3) and refinement rounds (default 3). For `--combine percentile` these are **fractions of the per-pixel median in [0, 1]** (Siril defaults 0.2/0.1) |
| `--reject-saturated` | exclude pixels at the 8/16-bit integer ceiling |
| `--warm-fraction F` | warm-pixel repair pre-debayer (0 off; 0.3–0.5 typical) |
| `--cfa-split` | stack R/G/B super-pixel planes at half resolution (narrowband-safe) |
| `--palette none\|SHO\|HOO\|FORAXX` | false-color mapping after a `--cfa-split` stack |
| `--overwrite` / `--resume` | restart discarding checkpoint / continue a compatible interrupted stack |

Interrupted runs resume from the last committed tile; registration is re-estimated on resume.
Without `--register`, lights must already be aligned and same-size.

### `master` — build calibration masters

```
astrostack master <bias|dark|flat> <input_dir> <output.fits>
    [--combine median|mean] [--device cpu|cuda] [--tile-mb N] [--tile-rows N]
    [--dark-bias-subtracted] [--reject-saturated] [--overwrite]
```

Median default (rejects transients; uses a disk-backed scratch cube — keep ~4 bytes/input-pixel/
frame free on the output drive). Masters carry type/method/count/backend/dark-bias semantics in
the header; `stack` validates them, and master inputs fed back as raw frames are rejected.

### `postprocess` — background surface removal

```
astrostack postprocess <in.fits> <out.fits> [--tile-mb N] [--denoise] [--overwrite]
```

Robust channel-wise background samples → low-order (linear/quadratic) surface removal that
retains the image-center level; `--denoise` optionally shrinks low-amplitude detail outside star
masks (lossy, header-recorded). Expects channels-first data (the CLI stack layout).

### `preview` — display PNG, FITS untouched

```
astrostack preview <in.fits> <out.png> [--max-size 1600] [--stretch linear|asinh|ghs]
    [--asinh-q 8.0] [--overwrite]
```

Automatic ZScale limits then the chosen stretch; `ghs` (generalized hyperbolic) is best for faint
nebulae. RGB previews share one luminance stretch — never per-channel.

### `color-calibrate` — white balance

```
astrostack color-calibrate <in.fits> <out.fits>
    [--method auto|stars|gray-world|gaia] [--n-stars 200] [--gaia-mag-limit 18]
    [--match-radius 3.0] [--no-fallback] [--overwrite]
```

`auto` = Gaia DR3 photometry when WCS is present, else star aperture WB; `gaia` fails explicitly
without WCS/network; `--no-fallback` disables the gray-world fallback. Accepts both `(3,H,W)` and
`(H,W,3)` inputs; writes channels-first. Stamps `COLMETH`/`WBGAIN*`/`PCC*` header cards.
Gaia queries retry and chunk hexagonally on TAP 500s; results cache offline (densest covering
field wins).

### `quality` — sampled diagnostics (JSON)

```
astrostack quality <in.fits>
```

Reads at most nine 256x256 patches: robust background/noise, contrast, source count, median
stellar FWHM/ellipticity, and image-center RA/Dec only when valid WCS exists. Diagnostic only —
does not alter data.

## 3. Command cookbook — `astrostack-adv` (in-memory, AI-assisted)

| Command | Purpose / key flags |
|---|---|
| `stack` | Quality filter + registration + stacking in one shot. Inputs: files or dirs; `-o` output. `--fast`/`--best` presets; `--stack-method average\|median\|sigma_clip\|weighted\|winsorized\|linear_fit`; `--reg-method auto\|star` (triangle+RANSAC; unalignable frames are rejected; DFT was removed 2026-11-04); `--quality-threshold` (default: AI agent keeps ~80%); `--sigma 4.0`; `--drizzle` (+ `--drizzle-scale 2.0`); `--cfa-pattern`; `--color-cal` star WB; `--no-auto-finish` disables BE+SCNR+denoise; `--palette auto\|SHO\|HOO\|FORAXX\|none`; `--export none\|jpg\|png\|both` (+ `--saturation-boost 1.15`); `--no-auto-config` disables the pre-stack AI analysis; `--no-gpu`; `-q` |
| `quality` / `quality-dir` | Score one FITS / every FITS in a directory (score, FWHM, SNR, stars) |
| `register` | Register images to a reference frame |
| `calibrate` | Create master bias/dark/flat from a directory |
| `agent` | Local AI agent: analyze dataset → plan → execute workflow |
| `spcc` | Spectrophotometric color calibration |
| `info` | System/GPU information (backend status, VRAM) |
| `combine` | Merge per-filter mono stacks into a palette RGB: `SHO/FORAXX: <SII> <Ha> <OIII>`, `HOO: <Ha> <OIII>`; `--palette`, `-o`, `--overwrite` |

## 4. Recommended recipes

### Deep-sky recipe (Bayer lights, verified on M45 sample — from AGENTS.md)

```bash
# masters first if you have bias/dark/flat sets:
astrostack master bias  bias_frames/  master_bias.fits  --device cuda
astrostack master dark  dark_frames/  master_dark.fits  --device cuda   # exposure-matched
astrostack master flat  flat_frames/  master_flat.fits  --device cuda

# the stack:
PYTHONPATH=src python -m astrostack.cli stack <lights_dir> stacked.fits \
  --register-grbg --registration-model translation \
  --bias master_bias.fits --dark master_dark.fits --flat master_flat.fits \
  --combine winsorized-sigma --sigma-low 3 --sigma-high 3 \
  --warm-fraction 0.4 --reject-saturated \
  --device cuda --tile-mb 64 --overwrite
```

Then `postprocess` → `color-calibrate` → `preview` (see §1). For small quick tests the canonical
smoke command is `--register-grbg --registration-model translation --overwrite --tile-mb 64`;
verify channel means are balanced (no color cast) and the preview shows structure.

### GUI quick-start (from HUONG_DAN_SU_DUNG / AstroStack.bat)

1. Launch: `AstroStack.bat` (sets `PYTHONPATH=src`, runs `python -m astrostack.gui.main_window`).
2. **Open folder** (or drag & drop) — filter frame types with the Lights/Bias/Dark/Flat checkboxes.
3. **Assess quality** — per-frame score, FWHM, SNR, star count; hover the Status column for errors.
4. Configure: Mode `fast`/`balanced`/`best`; Stacking `sigma_clip` (recommended); Registration
   `auto`/`star`/`dft`; Quality threshold slider (0 default; 20–50 sensible; lower for faint DSOs);
   GPU checkbox; optional **AI workflow suggestion** (~3–4 s dataset analysis before the save dialog).
5. **Process** — default output `<input folder>/astrostack_output/stacked.fits`; progress in the
   Log panel; result appears in the preview (asinh stretch). Stop button cancels the worker.
6. Post-process tab: background model, CLAHE, colour calibration; annotation/plate-solving panel
   available on solved images.

Rule-of-thumb settings (HUONG_DAN_SU_DUNG): small sets (<50) fast/average threshold ~20;
medium (50–200) balanced + sigma_clip + star reg, ~30; large (>200) balanced + sigma_clip/weighted
+ auto reg + GPU, ~40; planetary: threshold ~60 + weighted + fast mode.

## 5. GPU and environment variables

### Python runtimes (policy of 2026-11-04)

| Interpreter | GPU (CuPy) | GUI (PySide6) | Suite | Role |
|---|---|---|---|---|
| **`py -3.13`** | ✅ cupy-cuda12x 14.2 | ✅ 6.12 + pytest-qt | **448 passed / 0 failed / 0 errors** | **Primary — use for everything** |
| `py -3.15` | ❌ no wheels yet | ❌ | 441 passed / 2 GUI errors | CPU-only bench for future-interpreter drift |
| `py -3.10` | ✅ | ✅ | 448 passed | Legacy GPU runtime (pre-switch) |
| bare `python` | — | — | — | **Never** (dep-less 3.13) |

| Variable | Values | Effect |
|---|---|---|
| `ASTROSTACK_GPU` | `auto` (default) / `0` / `1` | CuPy lazy-import gating. `auto`: use CUDA when available, else CPU. `0`: force CPU. `1`: require CUDA — unavailable GPU becomes a hard error |
| `ASTROSTACK_MAX_OPEN` | integer (default 96) | Capacity of the bounded semaphore limiting concurrent readonly `fits.open` calls (Windows file-handle discipline for large frame lists) |
| `ASTROSTACK_DENOISE_MODEL` | path | ONNX denoise model location (N2V/Noise2Astro path) |

Also useful: `PYTHONUTF8=1` (required on Windows for non-ASCII paths and `torch.onnx.export`;
`python -I` drops it), and the thread env vars (`OMP_NUM_THREADS` etc.) which the CLI presets to
cores − 1. Tile/worker budgets auto-derive from the device probe (`device.adaptive_config`):
CUDA tile = 25% of free VRAM (clamp 32–1024 MiB), CPU tile = RAM/16 (clamp 64–512 MiB),
workers = cores − 1. Runtime CUDA OOM halves row chunks up to 4 times, then finishes the run on
CPU (`STACKDEV=CPU` in the header). Install extras: `pip install -e ".[dev,gpu,gui]"` with a
compatible NVIDIA driver; the native `astrostack_native` extension is optional and never required.

## 6. Telemetry

Each out-of-core stack appends one JSON object per decision to
`<output_dir>/.astrostack-telemetry.jsonl` (best-effort, never fails a run): `dispatch`
(device/tile/workers/vram), `frames_rejected` (count + first 20 file:reason), `oom_fallback`
(attempt/tile/device), `done` (elapsed_s). Post-mortem recipes: see `docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md`
§4 (grep dispatch for what actually ran; escalating oom_fallback attempts mean VRAM was tight;
`device: "cpu"` on the last one means a mid-run CPU finish).

## 7. Module map

```
src/astrostack/
├── cli.py                 # `astrostack` CLI: stack/master/postprocess/preview/color-calibrate/quality
├── cli_advanced.py        # `astrostack-adv` CLI: AI-config stack, quality[-dir], register, calibrate, agent, spcc, info, combine
├── fits_io.py             # FITS discovery, inspect, detect_cfa_pattern (metadata-only), tiled reads
├── fits_stack.py          # out-of-core tile stacker: checkpoint/resume, frame rejection, FD limiter
├── backends.py            # CpuBackend/CudaBackend accumulator protocol (calibrate, moments, combine)
├── device.py              # hardware probe + adaptive_config (tile/workers budgets)
├── guards.py              # boundary guards: assert_no_nans, clamp_float32, reject_corrupt_frames, ...
├── gpu/                   # CuPy lazy import + DLL discovery + memory cap; debayer/registration/stacking/quality kernels
├── cfa.py                 # pattern normalize-to-GRBG, bilinear debayer, translation/similarity estimation
├── rcd.py                 # RCD demosaic (Hamilton-Adams green + directional chroma)
├── cosmetic.py            # hot/warm pixel repair on the raw mosaic (pre-debayer)
├── calibration.py         # master creation + validation (bias/dark/flat semantics)
├── pipeline.py            # named tile-operation contract (TileRegion in/out)
├── stacking/              # in-memory methods: sigma_rejection, median, weighted, winsorized, linear_fit_rejection, drizzle, pipeline
├── registration/          # star triangle+RANSAC alignment, distortion (Brown-Conrady), unified pipeline
├── integration/pipeline.py# GUI in-memory pipeline (channels-last), AI auto-config, auto-finish, drizzle-CFA
├── quality/               # psf, star_detection, fwhm, quality_score, analyzer, optics_qa (tilt/aberration/eccentricity)
├── postprocess.py         # background surface removal + soft denoise (channels-first)
├── finish_guided.py       # one-button auto-finish chain (BE → WB → SCNR → denoise)
├── background.py          # tiled background estimation
├── color_calib.py         # background neutralization + star white balance
├── photometric_calib.py   # Gaia DR3 PCC (hex-chunked TAP query + offline cache)
├── narrowband.py          # SHO / HOO / FORAXX plane mapping
├── chroma_clean.py        # mid-scale chroma flattening
├── wavelets.py            # wavelet (chroma) denoise
├── stretch.py / preview.py / export.py  # GHS/asinh/MTF stretch, PNG preview, JPG/PNG export (shared luminance)
├── annotation.py          # object annotation overlay
├── celestial/             # plate solving (triangle/RANSAC TAN-WCS), catalogs, astrometry.net, PCC, photometry, storage
├── ai/                    # agent (dataset analysis + workflow plan), model_manager, n2v, onnx_denoise
├── artifacts/             # satellite/transient + DeepGhost artifact masking
├── detection/ deblending/ deconvolution/ denoise/ quality_eval/  # experimental: source extraction, PAIS, RL deconv, lucky imaging, patch-MAE
├── representation.py      # layout adapters: mono (H,W), RGB (3,H,W) <-> (H,W,3)
├── algorithms/statistics.py # MAD/BWMV/IKSS wrappers (native fallback)
├── errors.py, models/     # StackError et al.; data models
└── gui/                   # main_window.py (preview, panels, workers), post_worker.py, settings_dialog.py, workflow_panel.py
```

Tests: `python -m pytest -q` from the repo root (pythonpath=src via pyproject.toml). Real-data
smoke test and gotchas live in `AGENTS.md` (repo root of the workspace).

## 8. Where to read next

- `docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md` — the three-matrix pipeline model, hardware dispatcher, guards +
  chaos checks, telemetry schema, stage interaction matrix, known limitations.
- `docs/03_PARITY/SIRIL_PARITY.md` — algorithm-by-algorithm parity status against the vendored Siril source.
- `docs/04_HISTORY/PROJECT_HISTORY.md` — build timeline, solved battles, decision log.

## 9. Development environment / native build (condensed)

For native build details (C++/pybind11/CMake, CUDA kernel build), see the
archived `docs/archive/PHASE2_FINAL_REPORT.md` document; the optional
`astrostack_native` extension is NOT required — all kernels fall back to
CuPy or pure-NumPy automatically (`gpu.backend_status()` reports native vs
CuPy). Quick checks: cl.exe + cmake from the VS x64 Native Tools prompt;
pybind11 found under site-packages\pybind11\share\cmake.

