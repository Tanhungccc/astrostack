# Perf Research — RTX 5060 Laptop: decision matrix, fallback architecture, roadmap

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), 15.3 GB usable RAM, NVIDIA RTX 5060 Laptop 8 GB VRAM, Windows 10 26300 x64.
Scope: fastest implementation strategy per operation on THIS machine; compute-abstraction/fallback architecture for other machines (no GPU / low VRAM / more-less RAM) without rewriting.
Sources: repo code + reports (all claims are local measurements unless noted "vendor/theory"), verified web docs (CuPy, Numba, OpenBLAS FAQ, NVIDIA RTX 5060, CUDA best practices cited in `RESEARCH_CPU_GPU_OPTIMIZATION.md`).

---

## 1. Platform facts (measured)

| Quantity | Value | Note |
|---|---|---|
| CPU | Ryzen 9 8940HX, 16C/32T | physical cores = 16 |
| Host RAM | 15.3 GB, **1× DDR5-5200 DIMM → single-channel ≈ 41.6 GB/s** | hidden constraint: ~9× below VRAM BW, ~3× above PCIe |
| GPU | RTX 5060 Laptop: Blackwell GB206, 3 328 CUDA cores, 8 GB GDDR7 (8 151 MiB), 128-bit | vendor 448 GB/s nominal; local mem clock 12001 MHz ⇒ ≈384 GB/s effective |
| PCIe | Gen4 ×8 (slot width), ≈15 GB/s per direction | Gen5 capable chip, link limited |
| Driver mode | WDDM only (GeForce laptop, no TCC) | command submission serializes more; overlap gains must be gated empirically |
| CUDA | driver UMD 13.4; cupy-cuda12x 14.2 + torch 2.11+cu128 both run | Blackwell works on cu12x; NVRTC needs `--std=c++17` (already patched) |
| BLAS | OpenBLAS; `OPENBLAS_NUM_THREADS` unset by default in fresh env; CLI currently sets 31 | see §3.1 oversubscription |
| Disk | NVMe (source FITS land in OS page cache; tile reads ≈1 ms/frame) | prefetch ceiling measured 0.66–0.73 s for 24 tiles × 30 frames |

### Current measured state of the pipeline (steady-state, 2026-11-06)

- Registration CPU: per-frame cost was cosmetic hot-pixel pass **1.59 s/frame = 96 % of registration**. Numba median kernel cut it to 0.54–0.62 s/frame; GPU hierarchical registration = **0.157–0.172 s/frame (5.7–6.5× faster than CPU)**. Phase-correlation FFT itself is 0.034 s (non-issue).
- Cosmetic per frame: numpy sort 1.955 s → Numba kernel 0.537 s (3.64×) → GPU mosaic-device 0.0565 s (34.6×). The "~150 ms/frame cosmetic" figure is outdated (pre-Numba CPU was 1.96 s; today CPU 0.54 s / GPU 0.057 s).
- Combine CPU: ~89 s / 50 frames; dominated by per-tile-per-frame **cubic remap** (`cv2.INTER_CUBIC`, 24 tiles × 50 frames × 8.3 MP × 3 ch ≈ 1 200 remaps @ ~0.07 s).
- Canary 30-frame CLI wall: GPU 25.7–26.1 s vs CPU 38.0–38.5 s (≈1.5×). GPU tile-loop combine ≈ 18.5 s.
- Historical large runs (pre-GPU-batch code): 412-frame weighted-sigma-clip CUDA wall 1 029.6 s (registration 898.4 s, normalize+weight 297.7 s, combine remainder); 825-frame sigma-clip no-register CUDA 426.25 s (tile loop ≈395 s).
- "In-pipeline registration ~30× slower than direct call": **NOT reproducible today.** Worst measured 3.6× (4K synthetic, workers=1: pipeline 10.08 vs direct 2.80 s/frame); steady-state pipeline is +7–20 % over direct. The 16.4 s/frame CPU number (11-05, N=10) was real but environment-dependent; current CPU CLI is ~0.9–1.95 s/frame.
- Known parity/contract issues that gate GPU defaults: fused `fused_grbg_batch` warp uses **bilinear (order=1)** while CPU reference uses cubic (order=3) — documented ~7 % peak-flux loss at subpixel dither (`backends.py:844-846`, risk H2-1). Phase-5 hierarchical GPU estimator now matches CPU to 0.0001 px, so estimator divergence is resolved; the interpolation contract is the remaining default-safety item.

---

## 2. Web research digest (verified)

- **CuPy memory pool**: default pool caches freed blocks (nvidia-smi shows retained memory — expected). Hard limit via `pool.set_limit()` / env `CUPY_GPU_MEMORY_LIMIT`; `free_all_blocks()` returns to OS. Pinned memory comes from a pinned pool (`cupyx.empty_pinned` etc.); budget pinning to staging slabs — over-pinning hurts system performance. FFT plan caches consume VRAM (shrink if tight).
- **CuPy streams**: `Stream(non_blocking=True)` does not synchronize with the null stream → enables overlap with default-stream work; lower priority number = higher priority; cross-stream deps via `Event.record` + `wait_event`; CUDA graph capture via `begin_capture/end_capture` on a non-blocking stream (replays fixed kernel sequences). WDDM may reduce actual overlap — the repo already gated overlap (Phase 3: one-batch read-ahead = 0 % wall change → STOP, stack is compute-bound, not I/O-bound).
- **CuPy custom kernels**: `ElementwiseKernel` (broadcast, fused elementwise), `ReductionKernel` (axis-0 reducible), `RawKernel/RawModule` (NVRTC JIT, manual grid/block; needs the C++17 patch; `RawKernel` ignores views — handle strides manually), `cupyx.jit.rawkernel` (AST-based, compiled-kernel cache). `cupy.fuse()` fuses **elementwise/reduction only** — cannot fuse stencil/median/remap/gather. Robust per-pixel median/MAD over K frames is best done with the existing sort-with-NaN→inf device median (already implemented in `backends.py`, `cosmetic.py`) — it is a column sort, not a reduction, so a ReductionKernel is not the right tool.
- **Numba**: `parallel=True` plus `prange` fuses loops, static scheduling by default (`numba.set_parallel_chunksize()` for dynamic); race conditions are NOT auto-detected; nested `prange` serializes (outermost only); `guvectorize` is manual and does not use the auto-parallel machinery; thread count via `NUMBA_NUM_THREADS`. The repo's `fast_kernels.py` already follows all these rules.
- **OpenBLAS on Windows**: FAQ warns that when the app is already multithreaded, BLAS threading conflicts — set `OPENBLAS_NUM_THREADS=1` **before numpy import** (or `openblas_set_num_threads(1)` at runtime); `threadpoolctl` can also set it at runtime. Measured locally: workers=4 + OB=1 = 2.25 s/frame vs 2.81 unset; **workers=16 unset = 8.01 s/frame (3.5× oversubscription regression)**. CLI currently sets OB=31 (n−1) — wrong direction.
- **RTX 5060 Laptop**: Blackwell (GB206), 3 328 CUDA cores, boost 1.455–2.497 GHz, 8 GB GDDR7, 128-bit bus, TGP 45–100 W, PCIe Gen5 system interface, CUDA 12.8+ → **cupy-cuda12x / torch cu128 are correct wheels for this card**. Laptop = WDDM, power-limited; sustained kernel clocks lower than desktop; keep kernels lean rather than relying on raw throughput.

---

## 3. Deliverable A — decision matrix: operation → fastest implementation on THIS machine

Legend: naive = original pure-Python/pandas-style per-pixel work; speedup classes are vs that naive baseline (numpy ufunc ≈ 50–200×; Numba ≈ 300–600×; GPU ≈ 1 000–5 000×). "BW-bound" means single-channel RAM (41.6 GB/s) is the ceiling.

| Operation | CPU numpy | Numba CPU | CuPy GPU | Winner on this machine | Expected speedup vs naive | Budget / streaming notes |
|---|---|---|---|---|---|---|
| FITS tiled read (16.6 MB/frame) | parallel `_read_tile` + LRU + page cache | — | — | CPU (parallel read; GPU gains nothing — transfer-bound) | 4–8× | prefetch double-buffer ALREADY gated: measured 0 % wall change, stack is compute-bound; keep LRU ≤1 GB |
| Bayer→GRBG convert / reorder | `np.take`/reshape | trivial | elementwise permute | GPU when data already resident; else numpy | 5–15× | cheap either way; avoid H2D just for this |
| Cosmetic hot-pixel repair (median of same-color neighbours) | old sort median 1.96 s/frame | `fast_nanmedian_axis0` (K≤16) 0.537 s | device median (sort w/ inf sentinel) 0.0565 s | **GPU** (34.6× vs old CPU; 9.5× vs Numba) | 500–2 000× | CPU fallback = Numba kernel, not numpy sort; GPU path stays on device inside registration prep (`_cosmetic_mosaic_device`) |
| Green superpixel prep (registration) | 0.004 s/frame | — | trivial | GPU (part of fused prep) | — | do not move off device once there |
| Hierarchical FFT phase correlation | 0.034 s/frame (FFT) | numba? (FFT doesn't release GIL — avoid) | batched cuFFT (total GPU reg 0.157 s/frame includes read+prep) | **GPU** | 100–500× (whole register step ~6× total) | per-frame batch; batch size adapts to free VRAM; CPU fallback cap 4 workers |
| Calibration (bias/dark/flat) | ufunc subtract/divide (BW-bound) | — | batched elementwise | GPU when batched; else CPU ufunc | 100–300× (batched) | single-channel RAM caps CPU at ~42 GB/s; do not ping-pong frames individually |
| Debayer + normalize | numpy stencil | — | fused expression graph (already in `fused_grbg_batch`) | **GPU** | 200–1 000× | combine with calibrate+cosmetic (one upload / one download per batch) |
| Warp / remap (cubic) | `cv2.INTER_CUBIC` ≈0.07 s per tile-frame (SIMD) | — | `map_coordinates(order=3)` exists (`remap_rgb`) but fused path uses order=1 (parity bug H2-1) | **GPU order=3 if fused with combine; CPU cubic otherwise** | 200–1 000× (fused, saves per-frame D2H/H2D) | decision needed: move fused warp to order=3 or document bilinear trade (see §5.2) |
| Combine accumulation (mean / sigma-clip / winsorized / weighted / median / opt_wmean) | float64 accumulators (BW-bound) | `fused_rejection_stats` (1 fused pass) | batched moment accumulators, device-resident, float64 kept on device | **GPU** (3–6× over CPU numpy given single-channel RAM) | 500–2 000× | tile 1024–2048 px rows + batch ≤8 fits 8 GB VRAM (sigma pass-1 accum ≈20 B/px); median = sort-based device median |
| Weighted normalize / quality scoring | per-frame robust stats | — | `quality_gpu.py` (fwhm/eccentricity/score) exists | GPU for batch; **measure first** (historical 297.7 s/412 frames) | 100–500× | add phase timers before optimizing (PSF-FDR "40 min/150 frames" is UNVERIFIED) |
| Drizzle | float64 out buffers × scale² | — | scatter kernel (atomics) | GPU (2–4×) | 200–1 000× | tile budget ×16 for scale=2 (already in stage weights) |
| RL deconv / wavelets / postprocess | `fast_atrous_decompose` (Numba) | atrous separable B3 | cupyx FFT + separable conv | GPU (2–5×); keep Numba CPU path | 200–1 000× | pyFFTW is the CPU-FFT alternative — only useful with no GPU (cuFFT via cupyx already present) |
| AI denoise | onnxruntime CPU EP | — | onnxruntime CUDA EP (already wired) | GPU | 3–10× (EP switch only) | cuBLAS/cuDNN DLLs resolved via torch lib dir |
| Output write / checkpoint | memmap flush + `os.replace` | — | — | CPU, main thread only | — | never async (P1 durability hazard; run-on-resume consistency) |

### Memory budget notes (8 GB VRAM / 15.3 GB single-channel RAM)

- VRAM: pool cap = min(free VRAM, 90 % total) ≈ 6.5 GiB usable. Per-tile VRAM = batch × tile_px×3×4 B + accumulator (float64 sum/sumsq/count ≈ 20 B/px for sigma pass-1, 12 B/px pass-2) + FFT/registration staging. Tile 1024–2048 px rows with batch 8 ≈ 120–500 MB — fits; 4096² tiles still fit (≈2 GB) — GPU can afford much larger tiles than CPU.
- Streaming: never cache prepared full-frame bands in host RAM (N × band × 3 × 4 B blows 15.3 GB at N=825). CPU tiles sized for working-set-in-cache (512–1024 px rows) — CPU is bandwidth-bound, not FLOPS-bound.
- Pinned staging: ≤3 slabs × batch × tile×3×4 B (≈300 MB max) — budgeted, not the whole dataset.
- OOM discipline already exists: halve `chunk_rows` up to 4×, drain pool, optionally CUDA→CPU mid-run with precomputed fallback grid (keep; never let overlap change it).

---

## 4. Deliverable B — fallback architecture recommendation

### 4.1 Design principles
1. **Probe once, cache, decide cheaply** (cuDNN-heuristics/oneDNN-dispatch pattern). Never per-call autotuning; never mid-run flips.
2. **Explicit selection rules**, never magic. A decision log + JSON diagnostics per run.
3. **No silent fallback.** A backend is chosen deliberately; if a forced backend is unavailable → raise `BackendError` with the reason (pattern already exists in `CudaBackend`/`gpu_unavailable_reason`). Fallback only at the *policy* level, logged.
4. **Reuse existing code** — combiners already take `xp` (`_winsorized_sigma_stack(xp, ...)`); backends already expose parallel CPU/CUDA classes; `adaptive_backend()` static 4M crossover stays as the pre-probe fallback policy kernel (note: it has no callers in `src/` today — the new scheduler supersedes it, keeping its env knobs `ASTROSTACK_ADAPTIVE` / `ASTROSTACK_BACKEND_CROSSOVER` / `ASTROSTACK_GPU` semantics unchanged).

### 4.2 Module layout (new `src/astrostack/perf/` package; ~5 small modules)

```
perf/
  capability.py   # hardware fingerprint probe (one call, fully guarded)
  microbench.py   # per-op-class micro-benchmarks, min-of-3 + warmup, fits, JSON cache
  registry.py     # per-op implementation registry + selection rules
  planner.py      # memory-budget planner (tile/batch/workers/pinned) per device mode
  policy.py       # tiered device-mode resolver + decision/fallback audit
```

Existing `device.py` (device detect, tile sizing, stage weights) and `gpu/__init__.py` (lazy CuPy import, NVRTC patch, compile probe, `adaptive_backend`, `backend_status`, pool guards) are kept as the foundational layer; `perf/` layers **on top** and never duplicates backend classes.

### 4.3 Capability probe (`capability.py`) — fingerprint
- CPU: model, logical/physical cores, numa.
- RAM: total + DIMM count/speed (WMI `Win32_PhysicalMemory`) → **single vs dual channel estimate** (this is the dominant CPU perf variable on this machine).
- Disk: device type + sequential-read MB/s probe (cheap, cached).
- GPU: name, driver, compute capability, total/free VRAM, `gpu_available()` result + reason; CUDA toolkit flavor (cu12x vs 13x) via `get_device_info`.
- Libraries: numpy + OpenBLAS thread env, numba availability/version, cupy availability/version, onnxruntime providers.
- Key includes the env fingerprint (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `ASTROSTACK_GPU`, `ASTROSTACK_CUDA_BATCH`) so cache entries don't leak across configs.

### 4.4 Micro-benchmark cache (`microbench.py`)
- Op classes: `elementwise`, `reduction/moments`, `stencil/median`, `fft_phase`, `interp_warp`, `combine_accum` — each at 2–3 sizes spanning [tile_min, tile_max].
- Protocol: warmup 1 run, GC off, min-of-3 (lower bound, not mean), outputs discarded. Fit `t_cpu(n)`, `t_gpu(n)+transfer(n)` (linear/quadratic).
- Budget: ≤2 s total at startup, on a background thread; skipped entirely when device is forced (`--device cuda|cpu`).
- Cache: JSON keyed by full fingerprint (persisted under the telemetry dir, TTL ~7 days, invalidated on fingerprint change or env change). Store last-valid fit; re-probe only between runs.

### 4.5 Per-op registry (`registry.py`)
- Entry: `op_id` → ordered impl list + rule. Rules (precedence):
  1. explicit env/CLI override (`ASTROSTACK_*`) — always wins, 2. per-op override, 3. probed model: choose GPU iff `t_gpu(n)+transfer < t_cpu(n)/1.2` (≥20 % margin for probe error), 4. static heuristic fallback (existing 4M-element crossover), 5. default (CPU numpy).
- Hysteresis: only re-evaluate between runs; require the other backend to win by >1.2× twice before switching.
- Small ops (<4M elements): never route to GPU from policy (excluded; existing crossover).
- Numerics rule: backend choice never changes batch partition mid-run (`ASTROSTACK_CUDA_BATCH` pinning stays the reproducibility contract).

### 4.6 Memory-budget planner (`planner.py`) — extends `calculate_optimal_tile_size`
- Inputs: device mode, frame shape, N frames, pipeline stages, probed free VRAM/RAM.
- Outputs (all precomputed at run start, grid frozen): `tile_mb` (per-device), `batch`, worker count, pinned slab budget, and **both GPU and CPU fallback grids** (checkpoint stores the fallback grid so a mid-run device switch keeps tile ownership — risk H4-1).
- Constraint: never switch buffer or tile sizing mid-run; OOM halving only (existing loop).

### 4.7 Tiered device modes (`policy.py`)
| Mode | Selection | Allowed backends / caps |
|---|---|---|
| `GPU-full` | probe passed, free VRAM ≥6 GB | cupy for all matrix-GPU ops; batch ≤8; tile 1024–2048 |
| `GPU-lowmem` | VRAM <4 GB or ≥2 OOM halvings | cupy only for resident/batched ops (cosmetic/reg/combine) with batch ≤4, smaller tiles; elementwise small ops to CPU |
| `CPU-multi` | ≥8 physical cores, no GPU | Numba kernels + workers = min(8, cores−1) + `OPENBLAS_NUM_THREADS=1`; fused Numba rejection stats |
| `CPU-small` | ≤4 cores or RAM <8 GB | numpy ufuncs + Numba only if compile cache warm; workers = cores; tile smaller (64–256 MiB) |

- `GPU-lowmem`/`CPU-*` are *derived from the probe*, never guessed; modes print the selected config and reasons (no-silent-fallback diagnostics).
- WDDM-specific: overlap code paths ship but default OFF unless a gated benchmark shows >10 % (Phase-3 precedent already stopped read-prefetch).

---

## 5. Deliverable C — priority-ordered optimization roadmap (expected multipliers)

Baselines: (B1) 412-frame registering CUDA wall 1 029.6 s (registration 898 s, old code); (B2) 825-frame no-register CUDA 426 s (tile loop ≈395 s); (B3) canary-30: GPU wall 25.7–26.1 s, reg 4.7 s, combine ≈18.5 s.

| # | Work | Expected multiplier vs current | Gate |
|---|---|---|---|
| 0 | **Thread/BLAS hygiene**: `OPENBLAS_NUM_THREADS=1` set before any BLAS use inside workers; registration worker cap 4–8 (16 measured = 3.5× regression); persistent worker pool | CPU registration fallback 2–3× (0.9 → ≈0.3–0.45 s/frame); prevents accidental 3.5× regressions | keep `tests/test_parallel_prepass.py`; workers×OB matrix guard |
| 1 | (already landed) Hierarchical GPU registration parity (0.0001 px) — GPU reg path is now correct; 0.157 s/frame | total register phase 5.7× vs CPU (done) | existing gates |
| 2 | **Decide warp-interpolation contract** (H2-1): either move fused warp to order=3 (measure cost) or document bilinear + header/telemetry | unblocks GPU default for registered stacks (today `auto` is safe-CPU by design) | new `tests/test_fused_warp_parity.py` |
| 3 | **Fused GPU warp-combine** (mean first, then WSC/streaming sigma): combine accumulator kernel gathers per output pixel across frames on device; removes per-frame D2H/H2D of warped tiles entirely | tile-loop/combine phase 2–4× (B2 395 s → 130–200 s; canary combine 18.5 s → 5–9 s) — the next 10×-class structural step | NaN/oob/rejection parity identical; fallback path stays; pin batch |
| 4 | Fuse calibrate+cosmetic+debayer+normalize into fewer device passes (RawKernel only if measured >30 % gain over expression graph); optional CUDA-graph replay of the fixed per-tile sequence | prep 1.3–2×; launch overhead → ~0 | 1-ULP write; JIT-compile all kernels in CI |
| 5 | **Adaptive per-op scheduler** (§4) built on probe cache + registry + planner | routing only (no numerics change); ≥90 % decisions match forced-best backend; startup ≤2 s | decision telemetry; env-override precedence tests |
| 6 | CPU-small tier hardening (numpy/Numba path quality on ≤4-core boxes, thread caps, tile auto-shrink) | portability, not speed on this machine | small-RAM CI profile |

**What gives 10× next (in order):** (a) fixed registration + GPU hierarchical is already ~6× per-frame and ~2× wall — done; (b) item 3 (fused device-side combine) is the single biggest remaining lever for large runs — expected 3–4× on the combine-dominated wall, i.e. an 825-frame run going ≈426 s → ≈150 s; (c) item 5 makes all of this correct on any machine cheaply. Combined with 0/2/4, an end-to-end 412-frame registering run would go from 1 029 s → roughly 250–350 s (**≈3–4× total**) on this laptop, and the CPU-only tier would comfortably stack 4K frames on 8–16 GB machines.

### Key correctness constraints (carry-over from audits)
- Never overlap the `.work.dat` memmap flush / checkpoint with GPU work (P1 durability hazard) — writes stay on the main thread.
- Freeze the tile grid at start; precompute the CPU-fallback grid for mid-run device switches (H4-1); on switch, tear down GPU batch buffers before allocating CPU buffers (H4-2).
- Batching changes float64 summation order — pin `ASTROSTACK_CUDA_BATCH` in all parity tests; same-device bitwise reproducibility promise is preserved.
- `detect_cfa_pattern` classification rules, GRBG convert mappings, and shared-luminance preview stretch are untouched by backend selection (orthogonal).

## 6. Sources
- Repo: `src/astrostack/backends.py`, `device.py`, `gpu/__init__.py`, `gpu/registration_gpu.py`, `gpu/stacking_gpu.py`, `gpu/quality_gpu.py`, `gpu/debayer_gpu.py`, `algorithms/fast_kernels.py`, `cosmetic.py`, `fits_stack.py`, `integration/pipeline.py`, `ai/onnx_denoise.py`.
- Reports: `reports/perf_cpu_gpu/BASELINE_2026-11-06.md`, `PHASE1..5_RESULTS.md`, `PROFILE_REGISTRATION.md`, `SIGMA_DIVERGENCE.md`, `canary30_results.json`; `reports/reg_bottleneck/bench_results.json`; `docs/19_GPU_DEFAULTS_VALIDATION.md`; root `RESEARCH_CPU_GPU_OPTIMIZATION.md`, `RISK_AUDIT_CPU_GPU.md`.
- Web: CuPy user guide (memory, kernel, Stream), Numba parallel docs, OpenBLAS FAQ, NVIDIA RTX 5060 Laptop page, CUDA best-practices (via prior verified citations).
