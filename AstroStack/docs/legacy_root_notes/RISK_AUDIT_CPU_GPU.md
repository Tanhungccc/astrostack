# RISK_AUDIT_CPU_GPU.md — Red-team audit of the CPU+GPU optimization plan

*AI 3 (adversarial review), 2026-11-06. Read-only audit of the five hypotheses
(H1 overlap, H2 fusion, H3 adaptive scheduler, H4 per-device tile sizing, H5
registration/psf_fdr) **before any implementation**. Every line reference was
verified against the working tree (`py -3.13` runtime, Windows 10.0.26300,
RTX 5060 Laptop 8 GB, Ryzen 9 8940HX 16C/32T, 15.3 GB RAM).*

> Note: `RESEARCH_ARCHITECTURE_PERF.md` does not exist in the repo. The
> performance/architecture references actually present are
> `docs/11_PIPELINE_STAGES.md`, `reports/OPS_BASELINE_2026-11-06.md`, and
> `reports/reg_bottleneck/bench_results.json`.

---

## 0. Verified code facts the plan must build on

| Fact | Location | Consequence |
|---|---|---|
| The CUDA tile fast path already exists: `fused_grbg_batch` (calibrate + cosmetic + Bayer convert + debayer + warp) with one upload / one download per batch | `backends.py:886-1091`, called from `fits_stack.py:5354` | H2 is "fuse further", not "introduce fusion"; the current kernel is already a large device expression tree (no RawKernel/RawModule yet). |
| **The fused warp uses bilinear (`order=1`) while the CPU and non-fused GPU paths use cubic (`order=3`)** | `backends.py:1069,1076` (fused) vs `backends.py:866,873` (`remap_rgb`), CPU `cv2.INTER_CUBIC` | The plan's H2 requirement "fused kernel must reproduce EXACT float path" is **already violated today** for warp. Comment at `backends.py:844-846` documents ~7% peak-flux loss for bilinear at subpixel registration. This is a pre-existing semantic gap, not a hypothetical. |
| `adaptive_backend()` and the 4M-element crossover have **zero production call sites** — library-only + tests | `gpu/__init__.py:389-429`; grep: no caller in `src/` outside the module | H3 is not "replace the static crossover" — the crossover is currently dead code. The plan must first decide whether/where to wire per-op dispatch in, and keep `ASTROSTACK_ADAPTIVE`/`ASTROSTACK_BACKEND_CROSSOVER` semantics (`cli.py:869-875`). |
| Tile grid dims (`rows_per_tile`, `columns_per_tile`) are part of the checkpoint hash | `fits_stack.py:3314-3315` (`_checkpoint_config`); resume validates hash + work size only (`3382-3423`) | Any H4 change to tile sizing MUST be stable across processes or resume breaks. Free-VRAM-dependent sizing already makes the grid machine/state-dependent (see C-1). |
| Per-band `result_map.flush()` on the memmap work file, then per-tile checkpoint with `os.replace` | `fits_stack.py:5779` (flush), `5877-5882` (checkpoint). Resume skips tiles with index ≤ completed_tiles | H1 overlap must not reorder/flush out of band order: theoretical accumulator flush (memmap dirty pages) is the only durability barrier before the checkpoint file is replaced. |
| OOM handling halves `chunk_rows` (bands) up to 4x, then switches backend CUDA→CPU mid-run, rebuilding the combiner | `fits_stack.py:5782-5869` | Overlap/streaming must not change this; per-device tile sizing (H4) makes the fallback grid change dangerous unless precomputed. |
| `recommended_batch_size` depends on free VRAM at call time (default cap 8; `ASTROSTACK_CUDA_BATCH` pins it) | `backends.py:627-656` | Batch grouping changes float64 summation order run-to-run. Parity tests must pin. |
| GPU memory pool cap = `min(free, 90% total)` VRAM; `pool_guard` telemetry emits used MiB per tile | `backends.py:560-577`, `gpu/__init__.py:538+` | The plan's pinned-memory budget must be added to the same accounting (see C-2). |
| Registration cost measurements (CPU-only bench): warm per-frame at real Seestar resolution 2160×3840 — workers=4: **2.81 s** (OpenBLAS unset), **2.25 s** (OPENBLAS_NUM_THREADS=1); workers=16: **8.01 s** (oversubscription collapse) | `reports/reg_bottleneck/bench_results.json` | H5's "~30x penalty" is real vs a hypothetical GPU path (898 s/412 frames ≈ 2.2 s/frame in telemetry), and the **CPU-side thread-count + OpenBLAS interaction is the dominant measured risk**, not the algorithm itself. |
| Registration GPU fast path already exists and is exercised: `phase_translation_batch` + `prepare_registration_luminance`, batch size VRAM-aware | `fits_stack.py:2369-2434`, `gpu/registration_gpu.py:95-175,317+`; test `tests/test_registration_gpu_batch.py` | H5 must first re-measure the current tree — the bench numbers above predate/do not cover the GPU path. Do not rebuild what already exists. |
| `StreamingStack` (GUI) has documented, intentionally-divergent sigma-clip semantics (symmetric sigma, no count gate, drops weights) | `gpu/stacking_gpu.py:33-166` | Fused kernels must NOT be reused across the CLI/GUI estimators; parity claims are CLI-only. |
| Host tile-read LRU cache cap 1 GB, global lock | `fits_stack.py:79-98` | Prefetch/overlap must interact with this cache (already thread-safe, but cache hits are shared across workers; 1 GB is a hard ceiling). |

### C-1. Grid determinism (cross-hypothesis, P1)

`_tile_height`/`_stack_tile_shape` (`fits_stack.py:3015-3088`) and
`device.py:97-147` size the tile from **free VRAM at run start**. Free VRAM
varies with desktop state. Consequences:

- Same command, same files, different day → different tile grid → different
  `rows_per_tile` → different `config_hash` → `--resume` refused, even though
  nothing about the data or flags changed.
- The plan's H4 "separate tile sizing per device" multiplies this: choosing
  per-device sizes must be **stable per config**, and the fallback path
  (CUDA→CPU) must keep the grid that the config hash promised — or restart
  with a new hash and a clear message.
- Mitigation: freeze the resolved grid at the start of `stack_fits`, record
  it in the checkpoint state (not only in the hash that derives from free
  VRAM), and let `--tile-mb auto` be overridden by a deterministic env var
  (`ASTROSTACK_TILE_MB` style) for CI/parity runs. `calculate_optimal_tile_size`
  (`device.py:217-265`) already has a deterministic stage-weight model — use
  it, not raw `free//4`.

### C-2. Pinned memory budget (H1, P1)

Host budget on this machine: 15.3 GB total, measured 5.8 GB free at idle
(OPS_BASELINE). The plan proposes pinned host buffers for overlap. Risks:

- **No pinned pool exists today.** `cp.asarray` from numpy uses pageable
  memory; CuPy stages internally. Introducing `alloc_pinned_memory` adds a
  new allocator that must be capped (<2 GB), released, and accounted in
  `pool_guard` telemetry. On Windows/WDDM, pinned allocation is expensive
  (lock+zero) and can fail with commit charge exhaustion if RAM is tight —
  the OOM fallback path must handle BOTH `CudaOutOfMemoryError` and a host
  pinned-allocation failure.
- 1 GB `_READ_TILE_CACHE` already holds raw tiles; N×(tile) batches and
  circle memmap page cache compete. A second 1-2 GB pinned arena plus page
  cache can push this laptop into paging — the exact failure mode the
  out-of-core design exists to avoid.

---

## 1. H1 — Overlap: double-buffered CPU prep / GPU warp-combine + async streams + pinned memory

### P1 (must fix before ship)

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H1-1 | **Stream/checkpoint ordering hazard.** `result_map.flush()` + `_write_checkpoint` (`fits_stack.py:5779,5877-5882`) assume every band's accumulator bytes are on disk before the checkpoint records the tile. If overlap streams write bands out of order (or a D2H copy is consumed before the stream event), the memmap can contain band k+1 data while the checkpoint claims only k completed. On `--resume`, the run skips "completed" tiles and **silently publishes mixed-band data** (FITS is written from work.dat). | **P1** | Constraint: overlap may only pipeline **reads and prep of band k+1** (host side) and the combine of band k — never the `result_map` write/flush or the checkpoint. Keep the write/flush strictly on the main thread, joined after all GPU work. If async writes are ever added, they must be fenced by a stream event before `flush()`. | `tests/test_fits_stack.py`: kill-and-resume simulation with a monkeypatched combiner that delays band 3; assert final output bitwise-equal to an uninterrupted run. Plus a deterministic "async write must not surface before sync" assertion with `cp.cuda.Stream` events. |
| H1-2 | **Pinned pool exhaustion / commit charge.** 8 GB VRAM pool (90% cap) + 2 GB pinned + 1 GB LRU + memmap page cache + pageable staging — on 15.3 GB RAM this can page. The OOM fallback currently only catches GPU-side errors (`_is_out_of_memory`, `fits_stack.py:2012`); a host pinned OOM would surface as an unhandled `MemoryError`. | **P1** | Cap the pinned arena (suggest ≤2 GB), make it a dedicated object with explicit `free_blocks`-style release, and route its allocation failure to the same OOM/halving path. Account it in `pool_guard` telemetry. | New `tests/test_pinned_pool.py`: allocate pinned blocks up to the cap, assert second allocation fails cleanly (BackendError, not crash); force host OOM via `ASTROSTACK_PINNED_MB` override and assert CPU fallback engages. |
| H1-3 | **Memory-bandwidth contention can make overlap *slower* on this laptop.** PCIe Gen4 ~16 GB/s per direction; H2D/D2H of a 33 MB float32 tile is ~2 ms each, kernel ~10-50 ms, NVMe read ~11 ms/frame. CPU numpy/OpenBLAS work concurrently pulls DDR5 bandwidth (dual-channel ~90 GB/s theoretical). If the CPU prep (e.g. `np.stack`, sat masks, `_normalize_aligned_tiles`) is memory-bound, overlapping it with transfers can saturate the memory controller and add latency, not hide it. | **P1** | Measure before building: perform a 3-way experiment on the real 825-frame recipe — (a) serial baseline, (b) read-prefetch only (keep GPU ops on the default stream), (c) full async-stream overlap. Gate the design on (b) vs (c) showing >10% wall improvement, 3 runs each. The cheap, low-risk phase-1 is **read prefetch only** (next batch's `_read_tile` while current batch runs), which captures most of the win without stream machinery. | `benchmarks/` script comparing (a)/(b)/(c) on the real data; hard fail if (c) < (b) on median wall. |
| H1-4 | **OpenBLAS_NUM_THREADS=1 vs worker threads interaction.** Measured on real resolution: workers=4 + OB unset = 2.81 s/frame, workers=4 + OB=1 = 2.25 s/frame, workers=16 + OB unset = 8.01 s/frame (oversubscription) — `reports/reg_bottleneck/bench_results.json`. `cli.py:847-854` currently sets `OPENBLAS_NUM_THREADS=31` (n−1) by default and is called after module imports. ThreadPoolExecutor worker counts (≤24, `fits_stack.py:1966`, `235-236`) then multiply with OpenBLAS's own threads. The benchmark, NOT the optimizer, is the source of truth here. | **P1** | Make the default `OPENBLAS_NUM_THREADS` decision data-driven: run the worker×OB matrix once on the real data and pick the combination that minimizes per-frame time; then set env in `cli.main` BEFORE first BLAS use (it already is — but verify with `np.__config__`/`threadpoolctl` that the effective thread count matches). Document that `--workers N` + default OpenBLAS can regress 3x and that tests must pin both. | `tests/test_parallel_prepass.py` / `tests/test_registration_gpu_batch.py`: assert the chosen env combination is applied in-process; benchmark matrix script in `benchmarks/` with a regression guard on the winner. |
| H1-5 | **Determinism of combined outputs under overlap.** Overlap must not change batch partition (float64 sum grouping) or the order frames are fed to `TileStacker.run`. Batched sums are tree-reductions — deterministic for a fixed batch size — but any "tune batch while overlapping" logic re-introduces run-to-run LSB differences and breaks the documented same-device bitwise-reproducibility promise (S4-1 in RISK_AUDIT_SENTINEL). | **P1** | Overlap code paths must consume exactly the same batches as the serial path (`recommended_batch_size` decision taken before the loop, unchanged per run). Pin with `ASTROSTACK_CUDA_BATCH` in every overlap test. | Run each overlap test twice with pinned batch → assert `np.array_equal` bitwise; run unpinned → assert within 1 ULP. |

### P2 (should fix)

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H1-6 | `_READ_TILE_CACHE` (1 GB) plus prefetch can double the read working set; on a registered run the same source region is read repeatedly and the cache is populated by workers — prefetch can thrash the LRU (pop the rows the current band needs). | P2 | Prefetch only the *next band's* region; keep the LRU eviction policy; add a telemetry counter for cache-hit rate per tile. | `tests/test_drizzle.py` / smart-routing: assert cache-hit ratio does not drop below the serial baseline with prefetch enabled. |
| H1-7 | ThreadPoolExecutor created per batch (`fits_stack.py:5306-5317`, `5384-5394`, `5496-5508`) has startup cost; a persistent worker pool shared across bands would be faster but changes concurrency semantics (and interacts with `_READ_TILE_CACHE` lock contention). | P2 | If a persistent pool is added, keep `workers` semantics identical and measure lock contention; document the single-threaded `workers==1` path stays untouched. | Existing `test_parallel_prepass.py` + a micro-benchmark on thread-pool creation overhead. |

---

## 2. H2 — Fusion: fuse calibration+debayer+normalize+warp into fewer kernels

### P1

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H2-1 | **Warp interpolation parity is already broken (bilinear vs cubic).** `fused_grbg_batch` uses `map_coordinates(order=1)` (`backends.py:1069,1076`); the CPU reference (`cv2.INTER_CUBIC`) and the non-fused GPU `remap_rgb` use `order=3`. Any "fused" rewrite that keeps `order=1` bakes in ~7% peak-flux loss at subpixel dither (documented in the same file). If the plan promises exact-float parity, it must either (a) switch the fused warp to `order=3` and pay the cost, or (b) consciously document the divergence as an accepted trade — but it cannot claim parity while it exists. | **P1** | Decide and write down BEFORE coding (amendment 1 below). Preferred: move the fused warp to `order=3` (matches CPU); measure the cost; if it is prohibitive on this laptop, keep bilinear and add a header card + telemetry so a user can tell. Add a parity test that pins the chosen interpolation. | New `tests/test_fused_warp_parity.py` (skipif no cupy): same synthetic GRBG scene with 0.5 px subpixel shift, fused path vs CPU path — assert peak-flux ratio within the *documented* bound (e.g. ≥0.97 for bilinear, allclose 1e-4 for cubic), and pin the interpolation constant so it cannot silently flip. |
| H2-2 | **Order-of-operations changes in a fused kernel.** The current fused kernel performs calibrate (subtract bias/dark, divide flat) → cosmetic repair → Bayer reorder → debayer → warp as separate cupy expression stages on one device array graph. Fusing normalize (`_apply_frame_normalization` is currently applied on the host AFTER aligned tiles are yielded — `fits_stack.py:5673-5686`) into the device kernel changes when `addscale` (x−loc)·(scl0/scl_i)+loc0 is applied relative to NaN masking; any float32 rounding difference is acceptable only within the documented S4 tolerance. | **P1** | Keep normalize OUT of the fused preparation kernel (it is a stream transform over already-aligned tiles — same dtype, different semantics), or if fused, apply it exactly in the post-debayer, pre-accumulation position with the identical formula and verify 1-ULP parity. | `tests/test_p111_normalize.py` extended: fused-normalize path vs current host-normalize path, assert `np.allclose(atol=1e-5)` and same NaN placement. |
| H2-3 | **Masking/NaN semantics drift.** Calibration applies per-frame constants (bias/dark/flat keep NaN where invalid — `backends.py:920-925`); cosmetic repair must not repair NaN pixels; debayer must propagate NaN to all channels; warp must keep NaN for out-of-frame. The current fused code does this via `cp.where(valid, ..., nan)`, but a fused RawKernel must reproduce the exact guard order: finite→calibrate→suspect→repair→bayer→debayer→warp→out-of-frame. A subtle change (e.g. NaN from flat division collapsing a whole star) is a silent image defect. | **P1** | Keep the expression-graph style (current) rather than a hand-written RawKernel over all stages; add a NaN-sweep parity test over the fused path that injects NaN rows, all-NaN frames and saturated frames and compares NaN placement exactly to the CPU path. | `tests/test_smart_routing.py` extended (already covers all-NaN frame in batch): add per-pixel NaN placement equality vs CPU, not just "stays finite". |
| H2-4 | **VRAM register/transient pressure of a merged mega-kernel.** The fused path already materializes ~20 device temporaries (8-neighbour stack, medians, gates, class MADs — `backends.py:929-1009`); `registration_gpu._cosmetic_mosaic_device` notes ~34× frame bytes in flight for the prep. Merging warp into the same kernel raises peak allocation; with `recommended_batch_size` computed from *free* VRAM at call time, a transient drop can OOM with the halving loop (`fits_stack.py:5796-5817`) as the only safety net. | **P1** | Size batches using the FUSED kernel's peak (measure, then encode a multiplier constant like the cfa-split batch's 12× at `fits_stack.py:5491-5495`); add a forced-OOM test that the halving loop still converges with the fused kernel. | `tests/test_fallback_g_hardening.py`: force `CudaOutOfMemoryError` at batch 2 with the fused kernel, assert halving (not CPU fallback) recovers and output matches non-OOM run within tolerance. |

### P2

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H2-5 | **Maintainability/review cost of NVRTC RawKernel code.** The current fused kernel is cupy expressions — readable, differentiable, covered by tests. A hand-fused RawKernel that JIT-compiles under the CUDA 13.x C++17 patch (`gpu/__init__.py:123-164`) adds compile-time fragility (each new kernel pays NVRTC + cache surface) and review burden. | P2 | Prefer expression-graph fusion; use RawKernel only for the single hottest loop with an explicit perf measurement proving >30% gain; keep every new kernel behind `_probe_cupy_kernel`-style compile probe. | Existing `test_ai_autocfg.py`/CI must JIT-compile all new kernels once at collection time. |
| H2-6 | **Pattern conversion parity** (RGGB=[2,0,3,1], BGGR=[1,3,0,2], GBRG=[0,2,1,3]) is already mirrored in two places (`backends.py:1017-1021`, `registration_gpu.py:123-149`); a third fused copy increases drift risk. | P2 | Single shared conversion helper used by both kernels; assert identical mapping tables by inspection test. | Extend `test_registration_gpu_batch.py` with all four patterns through the fused kernel vs CPU per pattern. |

---

## 3. H3 — Adaptive scheduler with per-op startup probes

### P1

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H3-1 | **The existing policy is dead code; wiring it wrong silently changes device choice.** `adaptive_backend` has no callers in `src/`; the CLI `--adaptive/--backend-crossover` only set env vars consumed by that library function. A new per-op scheduler must either (a) route every existing GPU kernel through the policy — a big behavior change — or (b) be introduced for new ops only. Either way the existing `ASTROSTACK_ADAPTIVE`/`ASTROSTACK_BACKEND_CROSSOVER` knobs and `ASTROSTACK_GPU` override precedence (`gpu/__init__.py:398-429`) must keep meaning. | **P1** | Amendment 3 (below): decide the wiring surface BEFORE coding — recommend introducing the probe policy as a new `device.pick_backend(op, shape, probe_result)` used by the batch generators, with `adaptive_backend` retained as the fallback policy kernel. Parity/compat tests keep `ASTROSTACK_CUDA_BATCH` pinned so probe-driven choices can't change float64 grouping mid-parity-run. | `tests/test_backend_policy.py` extended: assert the new scheduler respects forced `cpu`/`cupy`, env overrides, and pinned batch; assert an op with equal times does not flop between runs (hysteresis). |
| H3-2 | **Probe cost vs benefit on tiny tiles.** A per-op startup probe (compile+run+copy) on a 58-row × 6000-col tile (≈1M elements) can cost more than the op itself; at 825 frames × 6 tiles the probe would run on every band. The existing `_probe_cupy_kernel` (compile only, `gpu/__init__.py:167-238`) is already paid once per process. | **P1** | Probe **per process, per (op, shape-class)**, cached with an LRU, never per band; exclude ops below a size floor (use the existing 4M-element default as the floor unless measured otherwise) and skip probing entirely on `--device cuda`/`--device cpu` (only `auto` probes). Persist probe results across runs in a small JSON cache under the telemetry dir, keyed by device + driver + op. | `tests/test_backend_policy.py`: assert probe cache is hit on the 2nd call (instrument via monkeypatched timer); assert no probe occurs for small ops. |
| H3-3 | **Decision instability / thrash** when CPU and GPU times are close (common on this laptop, where compute is fast but transfers dominate). Without hysteresis, per-op choices flip run-to-run and the output float64 sum grouping changes → bitwise reproducibility breaks. | **P1** | Add a hysteresis band (e.g. only switch if estimated time differs >15%), and keep the choice fixed for the whole run once made (decide per phase, not per tile). Deterministic tie-break: prefer CPU (predictable). | New `tests/test_backend_policy.py::test_no_thrash_on_close_times`: mock timings 5% apart, assert stable choice across 20 calls; assert pinned-batch runs stay bitwise-equal across two full runs. |
| H3-4 | **Probe cache invalidation when GPU state changes** (thermal throttling, other processes, driver updates). A cached "GPU wins" from a cool idle GPU may be wrong when the GPU is hot or another app is rendering; conversely a cached "CPU wins" from a busy desktop short-changes the GPU later. | **P1** | Probe cache entries carry a validity window (e.g. 10 min) and a device-state fingerprint (`nvidia-smi`-style: free VRAM, clocks, temperature bucket); on mismatch, re-probe once. On probe failure (driver hiccup), fall back to the current safe behavior (CPU) and log — never raise. | `tests/test_backend_policy.py`: mutate the cached fingerprint (monkeypatch), assert re-probe happens; force probe exception, assert CPU fallback output identical to forced-CPU run. |
| H3-5 | **Interaction with `--tile-mb auto` and `--backend-crossover` flags.** The CLI already resolves `--tile-mb auto` via `calculate_optimal_tile_size` (`cli.py:840-844`), and `--backend-crossover` only sets env. A probe-based scheduler that changes effective batch sizes after `plan` would invalidate the tile-budget math and the checkpoint hash (C-1). | **P1** | The scheduler must be read-only over the tile grid: it may choose device per op within the fixed grid, never re-derive `rows_per_tile`/`columns_per_tile` mid-run. | `tests/test_tile_auto.py`: run with `--adaptive` and `--backend-crossover 1000000`; assert tile grid and config hash identical to non-adaptive run on the same inputs. |

### P2

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H3-6 | Probe warmup itself perturbs the measurement (first call pays JIT, page faults, caches). A naive "time the first call" probe is systematically wrong. | P2 | Probe with 2 runs, take the min; exclude warmup; record sample count in the cache. | Unit test on a fake backend asserting the probe uses min-of-2. |
| H3-7 | Hidden dependency: CPU-side numpy op selection can change with `OPENBLAS_NUM_THREADS`, making CPU timing probes non-portable across machines. | P2 | Store the env fingerprint (OB/OMP/MKL settings) in the probe cache key. | Assert cache key includes `OPENBLAS_NUM_THREADS`. |

---

## 4. H4 — Separate tile sizing per device (GPU big, CPU medium)

### P1

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H4-1 | **Checkpoint tile grid changing mid-run / across runs.** The tile grid participates in `config_hash` (`fits_stack.py:3314-3315`). Free-VRAM-based sizing (`device.py:97-147`) makes it state-dependent; per-device sizing multiplies the dimensions. If a CUDA→CPU fallback (or a later resume with less VRAM free) uses a different grid, `--resume` is refused or — if the fallback path silently re-derives rows — `_assert_tile_ownership` (`fits_stack.py:334`) blocks. | **P1** | Freeze the grid at the start of `stack_fits`; compute BOTH grids (GPU and CPU fallback) up front and store the fallback grid in the checkpoint state so a mid-run device switch keeps tile ownership intact; add `ASTROSTACK_TILE_MB`/deterministic override for parity runs. Document that `--tile-mb auto` resolution is a per-run snapshot. | `tests/test_fits_stack.py`: kill at tile 2 on GPU, resume with less free VRAM (monkeypatched `mem_info`) → either clean resume with identical grid or an explicit clear error, never a mixed grid. `tests/test_fallback_g_hardening.py`: forced GPU→CPU fallback mid-run produces the same total grid indexing as a from-scratch CPU run (same tile count + band boundaries). |
| H4-2 | **Memory spikes on device switch.** GPU tiles are sized by VRAM (up to 1024 MiB), CPU tiles by RAM/16 (64-512 MiB). On fallback, switching chunk heights without re-accounting can transiently hold a GPU-sized batch + a CPU-sized buffer → host OOM, which the current fallback does not catch (it only catches CUDA OOM — `fits_stack.py:5782-5869`). | **P1** | On device switch, tear down the GPU batch buffers (release pin pool, `free_all_blocks`) before allocating CPU buffers; size the first CPU band from `_free_ram_mb` and halve on host MemoryError too. | `tests/test_fallback_g_hardening.py`: simulate near-host-OOM at the switch point (monkeypatched `np.empty` raising MemoryError once) → assert halving engages (not a crash). |
| H4-3 | **Launch-amortization assumption unverified.** "GPU big tiles amortize launch" is plausible but unmeasured; GPU kernel launch is ~5-20 µs, so amortization matters only for very small kernels. The real win would be fewer file opens (larger bands) — which the CPU medium tiles already trade off. | **P1** | Benchmark band-size sweeps (58-row vs 116-row vs full-tile bands at fixed memory budget) per device before committing to the sizing policy; encode the winner as the default (see methodology §7). | `benchmarks/stack_backend_benchmark.py` extended with a band-size sweep; add a regression guard only after a winner exists. |

### P2

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H4-4 | `_stack_tile_shape` robust methods use `bytes_per_sample=8` (CUDA) vs `6` (CPU) (`fits_stack.py:3075`) while streaming uses a 64-byte-per-pixel row heuristic (`fits_stack.py:3032`) — the two formulas already disagree on the "right" tile; per-device splitting compounds ambiguity and makes the `--tile-mb` intent unclear to users. | P2 | Unify the two sizing formulas behind one documented model (accumulator + transients), keep `--tile-mb` as the budget knob, and print the effective grid in the `dispatch` telemetry event. | `tests/test_tile_auto.py` asserts the unified formula for both streaming and robust methods on fixed budgets. |

---

## 5. H5 — Registration in-pipeline ~30x penalty + CuPy-ize psf_fdr

### P1

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H5-1 | **The GPU registration fast path already exists — re-measure before "fixing".** `_estimate_registrations` uses `phase_translation_batch` when translation + ≥2 MP + CUDA (`fits_stack.py:2369-2434`). The 898 s/412-frame number in docs/11 was measured on the pre-GPU-batch code path (telemetry 2026-11-04). The plan must not spend effort re-designing what is likely 80-90% fixed; it must benchmark the CURRENT tree (GPU path active) and only then target the remainder (batches I/O, reference-prep reuse, CPU fallback path). | **P1** | Amendment 5 (below): gate any registration rewrite on a fresh measurement of the current tree. If the current GPU path already reaches ~0.1-0.2 s/frame, the remaining win is in `read_mosaic` parallel I/O and reference handling, not the correlation. | Run `reports/reg_bottleneck/bench_registration.py` (CPU-only, already exists) and a new GPU-path variant; require the GPU path to beat the CPU fallback by ≥5x on the real resolution before claim "30x". |
| H5-2 | **CPU fallback thread oversubscription is a measured regression.** workers=16 → 8.01 s/frame vs workers=4 → 2.81 s/frame (bench_results.json). The CPU fallback uses `ThreadPoolExecutor(min(workers, ...))` (`fits_stack.py:2446-2449`) with `workers` default = cores−1 = 31; each worker runs `read_green` (cosmetic = `np.nanmedian` over 8 neighbors — BLAS-light but memory-heavy). Both are oversubscribed on this 16C/32T box. "Fixing" registration by simply raising workers makes it worse. | **P1** | Cap the registration CPU pool at 4 (measured winner) or make it adaptive per the H1-4 matrix; set `OPENBLAS_NUM_THREADS` consistently. Document that `--workers` >4 on this machine regresses registration. | `tests/test_registration_gpu_batch.py` + `reports/reg_bottleneck/bench_results.json` regression assertion on the tested matrix (add a guard test on the 4-vs-16 result if feasible). |
| H5-3 | **`read_green` NaN/saturation handling differs from the GPU prep.** CPU path applies `saturation_limits` mask to the green superpixel (`fits_stack.py:2317-2320`); `prepare_registration_luminance` must match exactly (it takes `saturation_limits` — `fits_stack.py:2386-2389`). A silent mismatch (e.g. masking order vs cosmetic-first) shifts estimates and is invisible to the final stack during registration. | **P1** | Guard with the existing parity test at the prep level (already in `test_registration_gpu_batch.py`) and extend it to NaN-frame + saturation-limit cases. | Extend `test_registration_gpu_batch.py`: assert `prepare_registration_luminance` output == CPU `read_green` on (a) NaN rows, (b) saturated stars, (c) flat sky. |
| H5-4 | **psf_fdr CuPy port risks.** `_detect_star_candidates_psf_fdr` (`star_recovery.py:490-548`) uses `ndimage.maximum_filter`, `np.nonzero`, per-candidate Python loops (`_select_candidates`, `_decimate_candidates`), and FDR thresholds. A CuPy port changes: (a) gather/scatter per star (GPU atomics or `take_along_axis`), (b) `maximum_filter` boundary mode, (c) candidate ordering (affects the BH step-up), (d) memory (~3 × 8MP float32 planes ≈ 100 MB — fine). Numerical parity is needed per candidate, not just per-count. | **P1** (only if psf_fdr is in the plan's critical path; otherwise P2) | Keep the decision logic (decimation, FDR, gates) in host Python; port only the heavy filters/statistics to cupy; verify candidate sets are identical (same ordered list) on synthetic star fields; fall back to CPU if any GPU result differs. | `tests/test_faint_detection.py` extended: same candidates (identical ordered list of (y,x)), same `stats["detect_mode"]`, and same rejected-star count, GPU vs CPU. |

### P2

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| H5-5 | **Registration `reference_cache` is CPU-only.** The GPU path prepares the reference per batch (`fits_stack.py:2401-2403`); the CPU path caches it (`2322-2329`). A "fix" that lifts the reference to the device once is fine, but repeated prep of the reference per batch (it only happens once today — `prep_luminance([paths[0]], ...)` before the loop) must not regress. | P2 | Keep the reference-preparation out of the batch loop; assert it is called exactly once in a test with multiple batches. | Instrument `prep_luminance` call count in `test_registration_gpu_batch.py`. |
| H5-6 | **Telemetry gap:** registration phase timing exists (`phase_registration_s`) but tile-phase timing does not (docs/11 §6.4 suggests `phase_tiles_s`). Without it, before/after overlap/fusion wins cannot be attributed. | P2 | Add `phase_tiles_s` to the `phases` telemetry event (wraps the tile loop). | `tests/test_telemetry_phase_timing.py` updated to assert the new field. |

---

## 6. Cross-file impact map for the top-3 recommended changes

Recommendation (red-team): implement **change A (H2 warp/NaN parity contract)**, **change B (H1 read-prefetch phase 1)**, **change C (H3/H4 frozen-grid + scheduler wiring)** — in that order.

| Change | File:lines | What | Risks to existing behavior |
|---|---|---|
| A. H2 contract: by the fused warp interpolation + NaN guard order and add parity tests | `src/astrostack/backends.py:886-1091` (`fused_grbg_batch`), `834-884` (`remap_rgb`) | Decide cubic vs bilinear; if cubic, switch `order=1`→`order=3` at 1069/1076 and re-benchmark; add `_ACCEPTED_INTERP` constant read by tests. Add NaN-sweep parity test. | Changes existing GPU stack numerics (image quality, likely for the better); must re-run `test_smart_routing.py`, `test_cfa_translation.py`, `test_fits_layout_cfa.py`, `test_registration_geometry.py`. |
| B. H1 phase 1: read-prefetch (double-buffered `_read_tile` inside `aligned_frame_tiles`) | `src/astrostack/fits_stack.py:5201-5564` (generator), `79-98` (`_READ_TILE_CACHE`), `src/astrostack/backends.py:627-656` (`recommended_batch_size`) | Prefetch batch k+1 reads (ThreadPoolExecutor) while batch k's GPU op runs; no stream changes; keep main-thread flush/checkpoint order; keep batch partition identical. | Must not change frame order/yield order; must not populate LRU with next-band regions that evict current-band data; affects `test_fits_stack.py`, `test_drizzle.py`, `test_fallback_g_hardening.py`. |
| C. H3/H4: frozen-grid + scheduler wiring | `src/astrostack/device.py` (`calculate_optimal_tile_size`, `adaptive_config`), `src/astrostack/fits_stack.py:3273-3423` (`_checkpoint_config`/`_load_checkpoint`, grid freeze), `src/astrostack/gpu/__init__.py:389-429` (`adaptive_backend`), `src/astrostack/cli.py:840-875` (flags/env) | Freeze resolved grid at run start; record fallback grid; per-process probe cache with hysteresis; route new ops through policy (read-only over grid). | Touches the resume contract (hash + state) — the highest-blast-radius change; must not break the 750-test suite's resume tests. |

## 6.1 Exact test files needing updates

| Test file | Action |
|---|---|
| `tests/test_fits_stack.py` | Add kill/resume with changed-free-VRAM, overlap determinism (bitwise with pinned batch), grid-freeze assertions. |
| `tests/test_backend_policy.py` | Add scheduler wiring, hysteresis, probe-cache, fingerprint invalidation, env-precedence tests; keep existing policy tests. |
| `tests/test_tile_auto.py` | Add frozen-grid, unified-sizing, `--adaptive` + `--backend-crossover` interaction, deterministic override tests. |
| `tests/test_fallback_g_hardening.py` | Add host-OOM at device-switch, halving-on-host-OOM, two-pass-aware fakes, fallback grid identity. |
| `tests/test_sigma_clip_global_parity.py` | Add fused-warp parity case (interpolation), NaN-placement equality, pinned-batch bitwise reproducibility. |
| `tests/test_registration_gpu_batch.py` | Add CPU-fallback oversubscription guard (workers 4 vs 16), prep-parity NaN/saturation cases, reference-prep call-count. |
| `tests/test_smart_routing.py` | Extend with per-pixel NaN placement equality for fused batch kernels. |
| `tests/test_p111_normalize.py` | Add fused-normalize positional parity if normalize is ever moved into the device path. |
| `tests/test_pinned_pool.py` | NEW — pinned allocation cap, clean failure, release, telemetry accounting. |
| `tests/test_fused_warp_parity.py` | NEW — interpolation contract + peak-flux bound. |
| `tests/test_faint_detection.py` | Extend with psf_fdr GPU-vs-CPU candidate-set equality (if ported). |
| `tests/test_telemetry_phase_timing.py` | Add `phase_tiles_s` assertion if implemented. |

---

## 7. Benchmark-methodology critique (before/after numbers that can be trusted)

1. **Use `py -3.13` only** (AGENTS.md policy) and a fresh console; record the exact CUDA driver/UMD versions (baseline has 617.42 / 13.4).
2. **Warmup + repeated runs.** Run each configuration ≥3 times, discard the first (page cache + kernel cache warm), report the **median** (not min/max). The current `bench_results.json` already reports cold+war; keep that pattern.
3. **Pin the variables that change results**: `ASTROSTACK_CUDA_BATCH` (batch grouping), `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`MKL_NUM_THREADS`, `ASTROSTACK_MAX_OPEN` (handle budget), and the tile grid (record it). Without pinning, run-to-run differences are noise, not signal.
4. **Isolate the GPU state**: record `nvidia-smi` (free VRAM, clocks, temp, power) immediately before and after each run; skip runs with >50% free-VRAM delta or a concurrent compute process (baseline rule, OPS_BASELINE §3). Laptop GPUs throttle — compare within the same temp bucket.
5. **Isolate background CPU load** (Windows Search/Defender/OneDrive sync are the usual culprits): run with the data folder excluded from Defender scanning, no browser, no cloud sync; check task load before/after (5.8 GB free RAM in the baseline is thin — close other apps).
6. **Use the existing telemetry events** (`phases`, `dispatch`, `gpu_pool`, `oom_fallback`, `done` — `fits_stack.py:1994-2012`, docs/11 §14) as the source of truth for phase attribution; add `phase_tiles_s` (H5-6) before claiming tile-loop wins.
7. **Real-data tier + synthetic tier.** Real: the 5-frame AGENTS.md recipe and the 825-frame acceptance run (reports/acceptance_825). Synthetic: the reg_bottleneck generator (already builds 4K GRBG scenes). Never gate CI on wall-clock; keep benchmark scripts (`benchmarks/stack_backend_benchmark.py`, `reports/reg_bottleneck/bench_registration.py`) as collection tools with optional guard tests.
8. **Attribute wins to the change.** Serial vs prefetch vs full-stream overlap must be run on the SAME data, SAME batch pin, SAME grid (H1-3). A 10% improvement threshold is suggested for adopting overlap, given complexity.
9. **Checkpoint after every experiment** (the suite itself dirties `reports/acceptance_825/.astrostack-telemetry.jsonl` — move/ignore it per OPS_BASELINE §2).

---

## 8. Top-5 risks (ranked) and required pre-coding amendments

1. **H2-1 — the fused warp already diverges from the CPU reference (bilinear vs cubic).** The plan's "exact float path" claim is false today for registered stacks on CUDA. Decide the interpolation contract first; every fusion parity claim depends on it.
2. **H1-1/H1-2 — overlap touches the checkpoint/durability boundary and the host memory floor.** The `.work.dat` memmap flush + per-tile `os.replace` checkpoint is the only guarantee that resume publishes consistent data. Overlap must be read-prep-only at first (phase 1), pinned memory capped and accounted, and band write/flush stays on the main thread.
3. **H5-2 — the registration "30x penalty" is partly a measured thread/OpenBLAS oversubscription bug (workers=16 → 8.0 s/frame vs workers=4 → 2.8 s/frame), and the GPU fast path already exists.** Re-measure the current tree before designing; cap CPU fallback workers at the measured winner and pin OpenBLAS.
4. **H4-1/C-1 — tile-grid state dependence (free VRAM) already breaks `--resume` across runs and would break mid-run device fallback under per-device sizing.** Freeze the grid and store it in the checkpoint; compute the fallback grid up front.
5. **H3-1 — `adaptive_backend`/4M crossover is dead code; wiring a probe scheduler touches device-selection semantics and, if it changes batch grouping, bitwise reproducibility.** Define the wiring surface, hysteresis, probe cache and invalidation before implementing; keep batch pinning.

**Amendments required BEFORE coding:**

1. (H2) Pick and encode the warp interpolation contract (recommended: cubic to match CPU) and the NaN guard order; add the parity test first.
2. (H2) Keep normalize outside the fused kernel unless positional parity is proven; never fuse across estimator boundaries (StreamingStack vs TileStacker semantics differ).
3. (H3) Wire the probe scheduler deliberately: per-process cache, min-of-2 probe, hysteresis band, CPU tie-break, forced-device bypass, env precedence preserved, read-only over the tile grid.
4. (H4) Freeze the grid at run start, record both GPU and fallback CPU grids in the checkpoint state, add a deterministic tile override for parity/CI.
5. (H5) Benchmark the current GPU registration path first (it exists); target only the measured remainder; cap CPU fallback workers (≤4 measured on this machine); pin OpenBLAS; only then consider psf_fdr porting with candidate-set equality tests.
6. (H1) Phase 1 = read-prefetch only; full async streams/pinned memory only after the phase-1 benchmark shows >10% gain; keep the flush/checkpoint order on the main thread; pin batch size in all overlap tests.

---

*Sources: `src/astrostack/backends.py`, `src/astrostack/pipeline.py`, `src/astrostack/fits_stack.py`, `src/astrostack/device.py`, `src/astrostack/gpu/__init__.py`, `src/astrostack/gpu/registration_gpu.py`, `src/astrostack/gpu/stacking_gpu.py`, `src/astrostack/star_recovery.py`, `src/astrostack/cli.py`, `reports/OPS_BASELINE_2026-11-06.md`, `reports/reg_bottleneck/bench_results.json`, `docs/11_PIPELINE_STAGES.md`, `RISK_AUDIT_SENTINEL.md`.*
