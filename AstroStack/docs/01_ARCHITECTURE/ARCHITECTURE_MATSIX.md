# Architecture — Multi-Matrix Pipeline + Dynamic Hardware Dispatcher

Design status: implemented by Wave 1. Sources of truth (read code before
trusting this file): `src/astrostack/device.py`, `src/astrostack/backends.py`,
`src/astrostack/gpu/__init__.py`, `src/astrostack/guards.py`,
`src/astrostack/fits_stack.py`, `src/astrostack/cli.py`,
`src/astrostack/stacking/pipeline.py`.

## 1. The Three Matrices

AstroStack's processing is modeled as three matrices with guarded boundaries
between them. Data crosses a boundary only through a checkpoint; a failure
caught at a boundary is cheap and actionable, the same failure caught
downstream is a black image, a color cast, or a crash inside numpy.

### 1.1 I/O & Data matrix

Everything between "a file on disk" and "a clean float frame in memory".

* **FITS discovery and inspection** — `fits_io.inspect_inputs` resolves the
  common shape/header; `detect_cfa_pattern` classifies Bayer only when
  `BAYERPAT`/`XBAYROFF`/`YBAYROFF` metadata is present (mono frames default
  to `None`).
* **Tiled reads** — frames are never loaded whole; `_read_tile` slices
  row bands. The output stack is an `np.memmap` written band by band and
  flushed per tile (crash-resumable via checkpoint files).
* **FD limiter `_OpenFitsLimiter`** — `fits_stack.py` bounds concurrent
  readonly `fits.open` calls with a `BoundedSemaphore` (capacity from
  `ASTROSTACK_MAX_OPEN`, default 96). On Windows each open FITS holds a file
  handle; large frame lists must not hold unbounded handles. The output
  memmap is deliberately not wrapped.
* **Black/corrupt frame rejection** — `_frame_rejection_reason` (out-of-core
  path) rejects a frame when < 95% of its samples are finite, or when a
  strided sample has zero variance AND zero MAD AND the constant value is
  black. Legit low-noise bias frames keep read-noise variance; only
  truncated/dead inputs are garbage. Frames smaller than 32x32 are exempt.
  Rejections are announced on stderr and recorded as a `frames_rejected`
  telemetry event (Section 4). The shared-API equivalent for in-memory
  stacks is `guards.reject_corrupt_frames` (Section 3).

### 1.2 Compute matrix

Everything between "a clean frame" and "a stacked float image".

* **Registration** — phase-correlation translation or ECC similarity
  (bounded rotation/scale). Warm-pixel cosmetic repair (`warm_fraction`)
  runs pre-debayer on CFA tiles so a defect never blooms into an RGB blob.
* **Backends** — `CpuBackend` and `CudaBackend` (`backends.py`) implement
  the same accumulator protocol (create/add/finish, moment accumulators for
  sigma clipping, calibration, median, winsorized sigma). CUDA paths are
  the same math on CuPy arrays with one H2D/D2H round trip per operation;
  every CUDA entry point translates `(MemoryError, RuntimeError)` into
  `BackendError` / `CudaOutOfMemoryError` (Section 2.3).
* **Stacking methods** — `TileStacker` runs mean, streaming sigma-clip, or
  winsorized-sigma over the tiled frames; the in-memory
  `stacking.pipeline.StackingPipeline` additionally has median, weighted,
  weighted sigma-clip, and linear-fit (see Section 6 for wiring status).
* **Output layout** — CLI out-of-core stack emits channels-first
  `(3, H, W)`; the GUI in-memory pipeline emits channels-last `(H, W, 3)`.
  `postprocess` assumes channels-first.

### 1.3 Render & Catalog matrix

Everything between "a stacked float image" and "a deliverable".

* **Postprocess** — background surface extraction + optional denoise
  (`postprocess.py`).
* **Color** — star-based white balance / channel equalization
  (`color_calib.py`), Gaia PCC photometric calibration
  (`photometric_calib.py`).
* **Preview/export** — shared luminance stretch for RGB (per-channel
  stretch causes color casts — see Section 5), MTF stretch JPG/PNG export
  (`preview.py`, `export.py`, `stretch.py`).
* **Catalog** — plate solving, Gaia queries (with hexagonal-chunk retry),
  annotation overlay (`celestial/*`, `annotation.py`).

### 1.4 Flow diagram

```mermaid
flowchart TD
    subgraph M1["Matrix 1 - I/O and Data"]
        A["FITS discovery / CFA sniff<br/>(fits_io)"] --> B["Tiled reads + memmap output<br/>(_read_tile, _OpenFitsLimiter)"]
        B --> C{"Corrupt-frame checkpoint<br/>(_frame_rejection_reason)"}
        C -- "reject + telemetry" --> X["frames_rejected event"]
        C -- "keep" --> D["Calibration (bias/dark/flat)<br/>+ cosmetic repair"]
    end
    subgraph M2["Matrix 2 - Compute"]
        D --> E["Registration<br/>(translation / similarity)"]
        E --> F{"Backend dispatch<br/>(CpuBackend / CudaBackend)"}
        F -- "CUDA OOM" --> G["Halve chunk rows (x4 max)<br/>then CpuBackend fallback"]
        F --> H["TileStacker<br/>mean / sigma-clip / winsorized-sigma"]
        G --> H
    end
    subgraph M3["Matrix 3 - Render and Catalog"]
        H --> I["Postprocess<br/>(background + denoise)"]
        I --> J["Color: star WB / Gaia PCC"]
        J --> K["Preview / export<br/>(shared luminance + MTF stretch)"]
        J --> L["Plate solve / annotate<br/>(celestial)"]
    end
    G -. "NaN/range guards" .-> H
```

## 2. Dynamic Hardware Dispatcher

Three stages: probe the hardware, prioritize budgets from the probe, fall
back gracefully when reality disagrees with the probe.

### 2.1 Probe — `device.detect_device()`

Returns a capability dict: `device` (`cpu`/`cuda`), `gpu_name`,
`vram_mb`, `vram_free_mb`, `ram_mb` (psutil, best-effort), `cores`
(`multiprocessing.cpu_count`), and best-effort `igpu` (Windows `wmic
win32_VideoController`, Linux `lspci` — only probed when no CUDA device
was found). The CUDA probe goes through `astrostack.gpu` (CuPy lazy
import honoring `ASTROSTACK_GPU=auto|0|1`), with a direct-CuPy fallback,
and degrades to `cpu` on any failure. `ASTROSTACK_GPU=1` makes an
unavailable GPU a hard error instead.

### 2.2 Prioritize — `device.adaptive_config()`

| Budget | Rule | Clamp / fallback |
| --- | --- | --- |
| `recommended_tile_mb` (CUDA) | fresh `free_memory_mb()` query, else `vram_free_mb` from the probe, else 60% of total VRAM; tile = 25% of free pool (`free // 4`) | clamp 32..1024 MiB |
| `recommended_tile_mb` (CPU) | `ram_mb // 16` | clamp 64..512 MiB |
| `threads` / workers | logical cores − 1 (`optimal_threads`); one core reserved for I/O and the OS | min 1 |

Additional runtime VRAM discipline:

* The CuPy default memory pool is capped at import time at
  `min(90% of total VRAM, tile estimate + 256 MiB headroom)`
  (`gpu.estimate_memory_cap_bytes`); `CudaBackend.set_memory_limit()` can
  re-tune the cap once free VRAM is measured (floor 512 MiB, cap 90% of
  total VRAM).
* `_stack_tile_shape` / `_tile_height` further clamp the CUDA tile budget
  to half of `backend.available_memory()`, and the stacker warns when an
  explicit `--tile-mb` exceeds half of free VRAM.

### 2.3 Graceful fallback

CLI selection is `--device auto|cpu|cuda` (default `auto`):

1. **Import/init failure** (`create_backend` raises `BackendError`): with
   `--device auto` the run prints a notice and continues on CPU. With an
   explicit `--device cuda` the error is re-raised — an explicitly
   requested CUDA backend never silently falls back at startup. This
   matches the master-build CLI, whose `--device cuda` help states "CUDA
   is explicit and never silently falls back".
2. **Runtime OOM** (`CudaOutOfMemoryError` or any `MemoryError` /
   "out of memory" failure during tile stacking): the CuPy pool is drained
   (`free_all_blocks`) when the exception is raised, the band's row chunk
   is halved, and the tile is retried — up to 4 halvings
   (`_OOM_MAX_HALVINGS`). Each retry emits an `oom_fallback` telemetry
   event.
3. **Backend fallback**: once halvings are exhausted on a CUDA run, the
   stack re-creates the accumulator on `CpuBackend`, sets workers to
   `optimal_threads()` (cores − 1), writes `STACKDEV = CPU` into the FITS
   header, and continues. This applies to explicit `--device cuda` too —
   only startup unavailability is exclusive; runtime OOM always falls
   back. A CPU run that still OOMs after 4 halvings re-raises.
   Each stage is recorded as an `oom_fallback` telemetry event (Section 4).

## 3. Defensive Engineering Layer

`guards.py` is the shared "matrix boundary checkpoint" toolkit. Screening
helpers never raise (best-effort, degrade to keep-all + warning); the hard
gate raises `astrostack.errors.StackError`.

| Guard | Purpose | Where it runs today |
| --- | --- | --- |
| `nan_fraction(arr)` | Fraction of NaN/Inf elements; the screening gate. Never raises; uncastable values count as non-finite (conservative). | Internal engine of `assert_no_nans`; exported for boundary screening. |
| `assert_no_nans(arr, where)` | Hard "stop the line" gate; raises `StackError("NaN/Inf poisoning at {where}...")`. | `CudaBackend.finish` (`cuda-tile-finalize`, finite region only — edge no-sample NaNs are legitimate) and `CudaBackend.finish_moments` (`cuda-sigma-clip-finalize`). Runs *outside* the CUDA error-translation `try` so `StackError` is not misreported as a CUDA failure. |
| `clamp_float32(arr, lo, hi)` | Returns a new float32 array clamped to `[lo, hi]`; NaNs pass untouched (range sanitizer, not a NaN gate). | `CudaBackend._clamp_nonnegative` (host arrays; device arrays use in-place CuPy max to avoid D2H round trips), tile finalize (`lo=0`) and sigma-clip spread (`lo=0`). |
| `reject_corrupt_frames(frames, max_nan_frac=0.05)` | Boolean keep-mask over `(N,H,W)` / `(N,C,H,W)` stacks; corrupt = below finite fraction, or zero variance AND zero MAD. Never raises; malformed input keeps all + warning. | Shared API for in-memory stacks. The out-of-core CLI path uses its on-disk equivalent `_frame_rejection_reason` (same criteria, plus a black-constant requirement and a 32x32 exemption). |
| `precheck_stack_method(n_frames, method)` | Demotes statistically meaningless methods (`sigma_clip`, `winsorized`, `winsorized_sigma`, `linear_fit`, `weighted_sigma_clip`) to `median` below 3 frames, with a logged warning. | Exported guard. The CLI `stack` command enforces the same >= 3-frame rule explicitly (hard `StackError` instead of silent demotion). |
| `outlier_safe_weights(scores, weight_power)` | Quality scores to weights: non-finite or negative -> 0; all-zero -> uniform 1s so weighted sums never divide by zero. | Exported guard for the weighted stacking paths (in-memory pipeline; Section 6 for CLI wiring status). |

### [Chaos Check] protocol

Every guard is paired with a chaos check: instead of trusting that a guard
"looks correct", the pipeline is deliberately fed the exact poison class the
guard exists to stop, and the *documented* failure mode — not silent
corruption — is verified:

* an all-black/truncated frame at the I/O boundary must produce a
  `frames_rejected` telemetry event and a shorter stack, never a black
  output;
* NaN-poisoned tiles at the Compute/Render boundary must produce a
  `StackError` naming the location (`cuda-tile-finalize`,
  `cuda-sigma-clip-finalize`), never a silently written NaN tile;
* a VRAM-exhausting tile must produce `oom_fallback` telemetry and a
  completed stack on the fallback backend;
* a degenerate method/weight set (2 frames + sigma-clip, all-negative
  scores) must demote or sanitize, never divide by zero.

A run that fails its chaos check blocks the guard's integration; a guard
whose fault class is not covered by a check is treated as not wired. When
extending the pipeline, add the chaos check together with the guard.

## 4. Telemetry

The out-of-core stack appends one JSON object per decision to
`<output_dir>/.astrostack-telemetry.jsonl` (best-effort: telemetry must
never fail a stack). Every record carries a UTC ISO `ts`.

| Event | Fields | Meaning |
| --- | --- | --- |
| `dispatch` | `device`, `tile_mb`, `workers`, `vram_free_mb` | The dispatcher's final choice after probe + prioritize. |
| `frames_rejected` | `count`, `reasons` (first 20 as `"file: reason"`) | Black/corrupt frames dropped at the I/O checkpoint. |
| `oom_fallback` | `attempt`, `tile_mb`, optional `device` | Row-chunk halving retry; `device: "cpu"` marks the final backend switch. |
| `done` | `elapsed_s` | Stack finalized successfully. |

Example line:

```json
{"ts": "2026-11-04T12:31:07.412318+00:00", "event": "dispatch", "device": "cuda", "tile_mb": 512, "workers": 7, "vram_free_mb": 2048}
```

Reading a run post-mortem:

* `grep '"event": "dispatch"' .astrostack-telemetry.jsonl` — confirm which
  device/tile/workers actually ran (the FITS header `STACKDEV` records the
  same device, including a mid-run CPU fallback).
* Multiple `oom_fallback` events with escalating `attempt` and shrinking
  `tile_mb` mean VRAM was tight; `device: "cpu"` on the last one means the
  run finished on CPU — expect slower elapsed time in the following `done`.
* `frames_rejected` names the dropped files; combine with the stderr
  summary line (`N frames rejected (black/corrupt)`) when auditing inputs.
* The log is append-only across runs in the same output directory; order
  by `ts` to reconstruct a single run.

## 5. Interaction Matrix

Known complement (✅) and cancel (❌) interactions between pipeline stages.
Use it to predict why a combination underperforms before blaming a bug.

| Interaction | Outcome | Verdict |
| --- | --- | --- |
| Local normalization before sigma-clip | Per-frame scaling removes brightness gradients first, so sigma statistics reject real outliers instead of bright/dim frames. | ✅ helps |
| Mean combination with warm pixels | Mean preserves the fixed warm-pixel pattern; use `warm_fraction` cosmetic repair or a rejecting combiner. | ❌ cancels |
| Noise2Void (N2V) denoise after background extraction (BE) | BE's low-frequency residuals break N2V's pixel-independence assumption and yield NaN regions. Run N2V on the linear stack before BE. | ❌ cancels (NaN) |
| Per-channel stretch on RGB preview | Independent channel histograms destroy the color balance; the shared luminance stretch exists precisely to prevent this (AGENTS.md gotcha). | ❌ cancels (color cast) |
| Drizzle on undithered frames | Without sub-pixel dither the drizzle kernel re-uses the same pixel grid, amplifying aliasing and hot pixels as noise. | ❌ cancels (noise) |
| Tight sigma-clip thresholds on narrowband data | Faint extended nebulosity sits within a few sigma of sky; aggressive rejection erodes it. Loosen thresholds or use winsorized-sigma. | ❌ cancels (eats nebulosity) |
| White balance with a star-only mask | Star colors are the only trustworthy reference; sky background and nebula bias the fit. WB is complemented by masking everything but stars. | ✅ requires star-only mask |

## 6. Known Limitations

* **Stack-method wiring (DONE 2026-11-04)** — the out-of-core CLI
  `stack --combine` now accepts **nine** methods: `mean`, `median`,
  `sigma-clip`, `winsorized-sigma`, `weighted` (`--quality-from`),
  `linear-fit`, plus the Siril-exact `mad`, `median-sigma`, `percentile`
  (`_SirilRejectionTileCombiner`, faithful transcription of
  siril-master `stacking/rejection_float.c` with per-line citations;
  percentile thresholds are fractions of the median in [0, 1], Siril
  defaults 0.2/0.1). Only `weighted_sigma_clip` remains in-memory
  (GUI pipeline only): it needs a per-frame whole-image background
  baseline a tile stream cannot reproduce.
* **Python 3.15 runtime gap** — PySide6, CuPy, and onnxruntime do not ship
  wheels for Python 3.15 yet, so the GUI and the GPU/native-accelerated
  runtime currently run on `py -3.10` (project floor is `requires-python
  >= 3.10`). CLI-only, CPU-only stacks work on newer interpreters.
* **C++/native extension is optional** — `astrostack_native` (see
  `docs/07_ALGORITHMS/cpp_backend_pseudocode.md`) is never required: `gpu.backend_status()`
  reports it separately from the CuPy path and the selected backend is
  `cupy` when available, CPU otherwise. Its absence only costs the native
  kernels, never correctness.
