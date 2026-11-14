# 33 — Research Card: Adaptive Scheduler (R5) — per-op cost model + probe cache + zero-overhead decisions

- Date: 2026-11-07 · Status: draft (for team review) · Role: AI3 research (READ-ONLY + web)
- Target phase: P7 perf / plan v5 §3 item 9 ("Adaptive scheduler (`perf/` microbench cache)") — `BUILD_PLAN_FROM_SCRATCH.md:133`
- Primary digests: `05_perf_rtx5060.md` §3–§4 (decision matrix 14 ops, fallback architecture, tiers); `40_p0_harness_perf_spec.md` §2 (perf/ skeleton frozen spec); `R8_perf_gpu_risks.md` (risk audit, baseline numbers); `21_auto_tune_spec.md` (parameter autotune — SEPARATE concern, not this scheduler)

---

## 1. Goal

Replace the static 4M-element crossover with a **probed, cached, per-op cost model** that chooses CPU/GPU (and tile/batch/workers) per pipeline phase — with **zero added overhead in hot loops** (probe once per size class, cache, O(1) decision lookup), **no silent fallback**, and frozen per-run decisions so determinism/resume contracts are untouched. Targets: 412f 1029s→250–350s; 825f 426s→~150s (`BUILD_PLAN_FROM_SCRATCH.md:78`).

Scope boundary: quality-parameter auto-tune (card 21) is a different layer (scenario→preset→subsample refinement). This scheduler only routes **compute**, never changes parameters.

## 2. Current state (verified, read-only)

| Mechanism | Location | Status |
|---|---|---|
| `adaptive_backend(shape, mode)` — element-count crossover (4M default), env knobs `ASTROSTACK_ADAPTIVE`/`BACKEND_CROSSOVER`/`GPU` | `src/astrostack/gpu/__init__.py:351-437` | **No production callers** in `src/` (grep-verified; only `tests/test_backend_policy.py`). Digest 05 §4.1 already records this: "it has no callers in src/ today — the new scheduler supersedes it, keeping its env knobs semantics unchanged". |
| `perf/` package (P0 skeleton): `capability.py` (Fingerprint + `fingerprint_key` sha256), `microbench.py` (6 OP_CLASSES × 2 SIZES, min-of-3, TTL 7 d, budget 2 s), `registry.py` (`select_impl` precedence env>override>probe (t_gpu+transfer < t_cpu/1.2)>crossover>default + hysteresis 2 wins), `planner.py` (`plan()` log-only), `policy.py` (tiers gpu-full/gpu-lowmem/cpu-multi/cpu-small, `perf_dir()`, `log_decision`) | `src/astrostack/perf/*.py` | Skeleton complete **but auto-routing OFF by default** (`ASTROSTACK_PERF_AUTO=1` gates rules 3–4) and **no production call site** for `select_impl`/`plan` — only cli.py logs `perf_tier` (cli.py:1044-1057); `perf_dir()` used by warp_kernels for `CUPY_CACHE_DIR`. State observed live: `%LOCALAPPDATA%\astrostack\perf\decisions.jsonl` (~98 KB, tier gpu-full), `cupy_cache/`. |
| Thread/BLAS hygiene (R0) | `cli.py:17` + `gui/main_window.py:26` + `cli_advanced.py:18` + `tests/conftest.py:11` `OPENBLAS_NUM_THREADS=1` before numpy import; `_optimize_threads()` (cli.py:1004-1019) sets OMP=1, NUMBA cap min(8, cores−1), MKL/VECLIB/NUMEXPR setdefault; `recommend_threads()` physical cores (gpu/__init__.py:440-480); registration CPU pool capped 4 (`fits_stack.py:248`) | Kept as-is; scheduler must never change these. |
| GPU side | `CudaBackend.__init__` pool re-tune to min(free, 90% total) (`backends.py:582-591`); `recommended_batch_size` free-VRAM-dependent (`backends.py:643-672`); `quality_gpu.assess_images_gpu` exists but normalize phase runs CPU (`fits_stack.py:4436-4454`); fused warp gate `warp_eligible` (`fits_stack.py:5621`); OOM halving + loud CPU fallback (`fits_stack.py:6721-6808`) | Pool/batch variance = reproducibility risk (R8 §R1.2-1). |

Measured anchors (R8 §6): 825f sigma-clip combine+write = 426.3 s (reg cache hit) → combine is the primary target; 412f normalize 297–318 s (CPU, not GPU-ized) → ~20–30% of target; 50f GPU clean = reg 7.6–7.8 s (0.151/frame) + combine ~36 s.

## 3. Principles (research distilled)

(a) **Per-op cost model** — estimate t(n) per op per backend from few measured points, then O(1) predict at actual n. Sources: cuDNN/oneDNN dispatch heuristics (digest 05 §4.1), Triton autotune (`key=['M','N','K']` → tune per shape, not per call — triton-lang.org tutorial), TVM AutoTVM (search+measure, records keyed by target+task).
(b) **Probe cache** — measure once per machine fingerprint, persist, TTL; never measure again until invalidated. Sources: PyTorch Inductor (kernels cached on disk keyed by shape/arch; benchmark runs in a **subprocess** to isolate sticky CUDA errors; timed-out choices are dropped with `float("inf")` — never crash; candidate benchmarking parallelized; idle subprocess pool reaped after 600 s), CuPy (persistent kernel cache `${HOME}/.cupy/kernel_cache`; one-time context init "may take several seconds"; warmup before timing — `cupyx.profiler.benchmark()`).
(c) **Thread/BLAS hygiene** — OB=1 pinned before numpy import (OpenBLAS FAQ: multithreaded app + BLAS threading conflict; measured 3.5× regression at workers=16/OB unset, digest 05 §2). Numba: `NUMBA_NUM_THREADS` must be set **before import**; oversubscription example 4×8 threads on 8 cores; `set_num_threads()` can only lower. All four pins must stay.
(d) **Fallback policy** — no silent fallback; forced-but-unavailable → `PolicyError`/`BackendError` with reason (pattern exists). Fallback only at policy level, logged. ONNX Runtime's ordered-provider model (`['CUDAExecutionProvider','CPUExecutionProvider']` = try CUDA, else CPU) is the reference semantic.
(e) **Runtime-switching safety** — mid-run backend flips are UNSAFE here: (1) checkpoint hash contains `rows_per_tile/columns_per_tile/backend.name` (`fits_stack.py:3558-3560`) → a flip invalidates `--resume`; (2) batch partition is the reproducibility contract (`ASTROSTACK_CUDA_BATCH`); (3) pool state/OOM ladder is existing loud machinery. **Conclusion: scheduler decides once per run (phase-level), never per-call/per-tile.** The only mid-run changes allowed remain the existing OOM-halving ladder (loud, logged).

## 4. Proposed architecture

### 4.1 Decision pipeline (run lifecycle)

```
[preflight, <5 ms]  fp = collect_fingerprint()          # exists, capability.py:222
                     tier = resolve_tier(fp)             # exists, policy.py:40
                     bench = load_cache(fp)              # exists, microbench.py:192 (TTL 7d)
                     if bench is None and auto_enabled():
                         bench = run_all(fp, budget_s=2.0)   # FIRST RUN ONLY; also on TTL expiry
                     plan = plan(frame_shape, n_frames, stages, fp, bench)  # becomes ENFORCED (below)
[per-phase, O(1)]   dec = resolve(op_id, n_elements | phase_shape, fp, bench)
                     # resolve = in-process memoized dict lookup (op_id, size_class) → Decision
                     # miss ⇒ select_impl(...) once ⇒ memoize ⇒ log ONE line (not per call)
[run]                each phase consumes dec.impl / plan fields; frozen for the run
[post]               record_run_result(op_id, backend, seconds)  # exists, registry.py:155 → hysteresis
```

### 4.2 Cost model (extends registry `_pick_timing`)

Current `_pick_timing` (registry.py:100-122) uses "smallest recorded size ≥ n" — coarse (only 2 sizes, picks a raw sample, no fit). Upgrade:

- Fit per op per device: `t(n) = max(t0, m·n)` (linear, elementwise/combine/FFT) or `t0 + m·n + k·n²` (quadratic reserve for stencil/interp — decide by which fits better from the 2–3 measured sizes; 2 points ⇒ linear only, 3rd optional size 1024²=1,048,576 can be added at probing time for free inside existing budget).
- Predict at actual n. Transfer model unchanged: `transfer(n)=n·4B·2/10GB/s` (conservative PCIe 3.0 x16, registry.py:44-45).
- Rule 3 stays: GPU iff `t_gpu(n)+transfer(n) < t_cpu(n)/1.2` (margin absorbs probe error; hysteresis already demands >1.2× two consecutive wins before switching away from recorded current — registry.py:185-190).
- Size classes for memoization: bucket `n` by `size_class = 2^ceil(log2(n))` clamped to [2^18, 2^24] — decisions repeat across tiles of equal class; a bucketed hit = zero math on the hot path.

### 4.3 Enforced planner (promote plan() from log-only)

`fits_stack` currently resolves `adaptive_config` itself (fits_stack.py:4321-4339, 4710-4726). Change: at run start, `plan()` (already computes `device_mode, tile_mb, batch, workers, grid, cpu_fallback_grid`) becomes the source of these values when `ASTROSTACK_PERF_AUTO=1`; explicit `--device`/`--tile-mb`/`--workers` args still win (user override precedence, rule 1). `cpu_fallback_grid` stays precomputed for the (unchanged) loud OOM fallback path — resume keeps tile ownership (R8 §3.2/R13).

### 4.4 Op registry → phase hook points (op_ids = digest 05 decision-matrix rows)

| op_id | Decision point (file:line) | What the scheduler decides |
|---|---|---|
| `registration_phase` | fits_stack.py:2464-2538 (GPU batched vs CPU pool ≤4) | GPU iff probed win; else CPU 4 workers |
| `combine_accum` (+ per-combiner) | backend selection fits_stack.py:4710; tile loop 5799/6033/6307 | device_mode from plan (frozen); batch from plan, not live free-VRAM (`recommended_batch_size` free-VRAM drift is R8 §R1.2-1 — planner pins it) |
| `normalize_quality` | fits_stack.py:4436-4454 (CPU today; `quality_gpu.assess_images_gpu` exists) | **R8 §R6-4 target**: route to GPU on gpu-full tier when probed win |
| `warp_remap` | fits_stack.py:5621-5763 (fused GPU vs host cv2) | existing `warp_eligible` gate stays; scheduler only adds the probed GPU-vs-CPU decision for the eligible case |
| `cosmetic_repair` | registration prep (`_cosmetic_mosaic_device` vs CPU sorting/Numba) | GPU when resident (no H2D) — else CPU |
| `elementwise`/`reduction`/`fft_phase`/`stencil_median` | generic (quality/prep helpers) | via `select_impl` memoized lookup |

Every decision logs one `impl_decision` line (registry.py:248-250) and mirrors into run telemetry on first resolution per (op_id, size_class) per run.

### 4.5 Zero-overhead guarantees (explicit)

1. Probe runs **between runs**, never mid-stack; first-run cost bounded by `budget_s=2.0` (existing) and may run on a background thread while FITS discovery/header scan proceeds (probe result consumed only at phase gates, which happen after discovery).
2. Hot path = pure dict lookup `(op_id, size_class)` → `Decision`; no I/O, no JSON, no fingerprint recompute (fp cached at preflight).
3. `log_decision` called once per unique (op_id, size_class) per run, not per tile.
4. Guard test asserts 0 additional `log_decision` calls on the 2nd tile of a same-class batch.

### 4.6 Critical cache-key fix (found in audit)

`Fingerprint.gpu` embeds `_device_info` which includes **`free_mb`** (gpu/__init__.py:279-286 — captured at import). Because `fingerprint_key` hashes the whole dataclass (capability.py:246-251), **free-VRAM changes (e.g. any other GPU app, or a prior pool init) change the key → guaranteed microbench cache misses**. Fix: exclude volatile fields (`free_mb`) from the keyed payload (keep them in the stored record for display); key on stable identity (`total_mb`, CC, cupy_version, driver/name). Same treatment for `gpu_unavailable_reason` (string may embed runtime error text).

## 5. File map

- `src/astrostack/perf/cost_model.py` — NEW (~150 LOC): linear/quadratic fit + size_class bucketing; pure, no I/O.
- `src/astrostack/perf/registry.py` — extend: use cost_model in `_pick_timing`/`_proposed_by_probe`; add in-process memo dict + per-run decision cache + once-per-(op,class) logging.
- `src/astrostack/perf/planner.py` — enforce plan() under `PERF_AUTO`; keep env-arg overrides winning.
- `src/astrostack/perf/capability.py` — stabilize `fingerprint_key` (exclude volatile fields, §4.6).
- `src/astrostack/perf/microbench.py` — optional 3rd size 1024² (within existing budget); unchanged protocol.
- `src/astrostack/fits_stack.py` — consume plan/registry at the 6 hook points (§4.4); no behavior change when `PERF_AUTO` off.
- `src/astrostack/gpu/__init__.py` — `adaptive_backend` untouched (rule 4 fallback kernel); `recommend_threads` untouched.

## 6. Interfaces

```python
# cost_model.py (pure)
def fit_linear(samples: dict[int, float]) -> tuple[float, float]   # (t0, slope) seconds
def size_class(n_elements: int) -> int                              # 2^ceil(log2 n), clamped
def predict(t0: float, m: float, n: int) -> float                   # max(t0, m*n)

# registry.py additions
def resolve(op_id: str, n_elements: int, fp: Fingerprint,
            bench: dict | None) -> Decision    # memoized select_impl; logs once per (op,class)
```

## 7. Params & defaults

| Param | Default | Source |
|---|---|---|
| `_PROBE_WIN_MARGIN` | 1.2 | exists, registry.py:46 (digest 05 §4.5) |
| `_HYSTERESIS_WINS_REQUIRED` | 2 | exists, registry.py:47 |
| `_DEFAULT_CROSSOVER` | 4_000_000 | exists, registry.py:48 (gpu defaults) |
| probe `budget_s` | 2.0 | exists, microbench.py:233 |
| cache TTL | 7 d | exists, microbench.py:50 |
| size-class clamp | [2^18, 2^24] | this card §4.2 (covers 512²…2048² tile span, microbench.py:49) |
| fit order | linear; quadratic only if 3 samples and better fit | this card §4.2 |

## 8. Edge cases

- **First run on machine** (no cache): probe runs ≤2 s at preflight; if budget exceeded, ops stay None → rule 4 static crossover applies (same as today) — no behavior regression.
- **Env override set** (`ASTROSTACK_GPU=0/1`, `ASTROSTACK_IMPL_<OP>`): always wins; probe skip is allowed (forced device ⇒ skip probe entirely, digest 05 §4.4).
- **GPU forced but unavailable**: `PolicyError` (existing) — never silent.
- **Free VRAM shifted between runs**: fingerprint key now stable (§4.6); planner still uses fresh `free_mb` read at run start for sizing (memory safety), but key no longer churns.
- **Shape changes mid-run** (variable tile rows): size_class bucketing absorbs it; batch/tile remain frozen by plan.
- **Decision flapping**: hysteresis (registry) + per-run freeze ⇒ at most one switch per pair of runs.
- **Probe OOM** (bench on GPU while pool tiny): `bench_op` returns None (existing); falls back to crossover.

## 9. Test plan

- `tests/test_cost_model.py`: fit from synthetic samples (exact slope/intercept); size_class bucketing boundaries; predict monotonic.
- `tests/test_registry_memo.py`: `resolve` returns same Decision on 2nd call with **0 extra `log_decision` calls** (monkeypatch counter); env override precedence intact; hysteresis gate intact (extend existing `test_backend_policy.py`).
- `tests/test_fingerprint_key_stable.py`: monkeypatch `gpu` dict `free_mb` 1 GB vs 7 GB → same key; `total_mb` change → different key (extends `test_perf_capability.py`).
- `tests/test_planner_enforced.py`: with `PERF_AUTO=1`, `stack_fits` consumes plan values (tile/batch/workers match plan); with `--device cpu` explicit, plan ignored.
- `tests/test_bench_canary.py` (existing): unchanged thresholds; add assertion that GPU run contains `impl_decision` events with rule in {env, probe, crossover, default}.
- Parity: decision determinism — identical `(fp, bench, n)` ⇒ identical Decision across runs (no RNG).

## 10. Perf budget

- Preflight overhead: fingerprint+cache load <5 ms (already today); probe ≤2 s only on cold cache (first run / TTL expiry).
- Per-phase decision: one dict lookup (µs); log one JSONL line per (op, class) per run.
- Hot tile loop: zero added time (decisions resolved at phase gates, not per tile).
- Expected end-to-end effect (targets, R8 §6): 412f 1029s→250–350s; 825f 426s→~150s — the scheduler itself delivers the combine device choice + GPU normalize; the remaining budget comes from PR1 fused warp (existing card 39) and the planner pinning batch.

## 11. Fallback policy

Unchanged doctrine: forced-but-unavailable → raise (`PolicyError`/`BackendError`) with reason; policy-level downgrades only (probe says CPU → CPU), always logged to `decisions.jsonl` + run telemetry; OOM mid-run ladder stays (halve → drain → loud CPU fallback with precomputed grid, `fits_stack.py:6721-6808`).

## 12. Open questions

1. **Background probe timing**: probe concurrently with FITS discovery, or block before phase 1? (Blocks none if discovery is the first I/O — needs one prefetch ordering decision; gate: P7.)
2. **3rd probe size**: add 1024² (1M elements) to SIZES? It sits inside the 4M crossover band and would sharpen predictions around the decision boundary — costs ~0.5 s of probe budget. (Gate: microbench budget review.)
3. **free_mb refresh**: planner reads fresh free VRAM at run start (safety), but should `perf_tier` also refresh? Currently fingerprint snapshot at import — tier could lag a GPU-heavy session. (Gate: P7.)
4. **GUI pipeline (integration/pipeline.py)**: same registry hooks or GUI-only policy? GUL pipeline currently falls back with `logger.warning` (R8 §1.1) — scheduler must decide whether to apply the same machinery there (recommend: yes, phase-level, same rules).

---

## References

- In-repo: `05_perf_rtx5060.md` §3–§4 (decision matrix, fallback architecture, tiers); `40_p0_harness_perf_spec.md` §2 (perf/ spec); `R8_perf_gpu_risks.md` §6 (baselines/risks); `BUILD_PLAN_FROM_SCRATCH.md:78,133` (targets, R5 item); `fits_stack.py:4321-4339,4436-4454,4710,5621,6721-6808`; `gpu/__init__.py:351-437,440-480`; `perf/registry.py:100-251`, `perf/microbench.py`, `perf/capability.py:222-251`.
- Web: Triton autotune (`@triton.autotune`, key=['M','N','K'] → per-shape tuning) — triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html; PyTorch Inductor autotune (subprocess isolation for sticky CUDA errors, per-device TuningProcessPool, timeout→`float("inf")` choice drop, 600s idle reap) — github.com/pytorch/pytorch/blob/main/torch/_inductor/autotune_process.py; CuPy performance guide (persistent kernel cache, warmup before timing, CUB `CUPY_ACCELERATORS` ≈100× reduction) — docs.cupy.dev/en/stable/user_guide/performance.html; Numba threading layer (env vars locked at import, oversubscription, `set_num_threads` only lowers) — numba.readthedocs.io/en/stable/user/threading-layer.html; ONNX Runtime execution providers (ordered priority, CPU fallback) — onnxruntime.ai/docs/execution-providers/.
