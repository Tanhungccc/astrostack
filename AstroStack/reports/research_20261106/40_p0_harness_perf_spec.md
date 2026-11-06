# 40 — P0 Frozen Spec: bench harness + `perf/` skeleton + R0 BLAS hygiene

Date: 2026-11-07 · Role: Prep-B · Runtime: `py -3.13` only. Inputs: digests 05 (§4 layout, §4.5 rules, §5-0 R0), 37 (§2 item 1, §3 gaps 1+3), 32 (T2 cache/prewarm), 22 (§0 severities, §2.3 anti-gaming), 18 (R01/R07/R13/R16/R28/R29/R30). All file anchors re-verified today on this repo.

**Frozen decisions (TL;DR):** harness = `scripts/bench_canary.py`, subprocess CLI, telemetry-parsed, run-twice sha256 determinism, GPU wall ≤45 s interim; `perf/` = 5 modules ≤400 LOC each, **auto-routing OFF by default** (`ASTROSTACK_PERF_AUTO=1` to enable; decisions always logged); R0 = existing `OPENBLAS_NUM_THREADS=1` pins stay (cli.py:17, gui:26, cli_advanced:18, conftest), registration CPU pool stays capped at 4, plus one new pin (`NUMBA_NUM_THREADS`) and one new telemetry phase (`phase_combine_s`); the workers×OB matrix guard is a unit assert on env resolution + a marked-slow timing test, never a wall-clock CI gate.

---

## 1. Bench harness — `scripts/bench_canary.py`

### 1.1 Contract
- Plain script, **CLI-independent invocation**: `py -3.13 scripts/bench_canary.py [--device both|cpu|cuda] [--runs 2] [--skip-parity] [--out PATH] [--frames-dir DIR]`. It sets `sys.path` to `<repo>/src` itself (pattern of `reports/perf_cpu_gpu/probe_f50_parity.py:20-22`). Never `py -3.13 -m astrostack.cli` as the *host* process.
- **Subprocess model (probe-mirrors-production, R30):** every measured run is a fresh subprocess of the real CLI (exact `bench_phase4_gpu_reg.py:78-85` shape): `py -3.13 -m astrostack.cli stack <frames> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64 --device <dev>` with `PYTHONPATH=<repo>/src`, `cwd=<repo>`. Wall = `time.perf_counter()` around the subprocess (never `done.elapsed_s`, which starts *after* registration — `fits_stack.py:4974`, confirmed by BASELINE_2026-11-06 §2 note).
- **Env pins before each subprocess:** `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=<min(8,cores-1)>`, `OMP_NUM_THREADS=1`, `ASTROSTACK_CUDA_BATCH=8` (pinned batch = R07 determinism contract; production default is already ≤8, `backends.py:651-653`, so this pins the ceiling), `CUPY_CACHE_DIR` stable per machine (§5). All pins recorded in the JSON.
- **GPU idle gate (R16):** reuse `bench_phase4_gpu_reg.py:34-59` `gpu_idle()` verbatim (no foreign compute pids, util < 5 %); GPU runs strictly sequential; busy ⇒ exit 2, no partial verdict.
- **Fixture (path constant, staged):** `CANARY_FRAMES = <repo>/reports/acceptance_825/canary_work/frames30` (30 real NGC 7293 frames — exists today). `--frames-dir` overrides; missing fixture ⇒ exit 2 with message, never synthesize silently for the real canary.
- Fresh output dir per run tag (`canary30_p0/<device>_r<N>/`) so no registration-cache hits.

### 1.2 Metrics
- Parse the output dir's `.astrostack-telemetry.jsonl` (parser = `bench_phase4_gpu_reg.py:62-71` `telemetry()` promoted into the script). Events consumed: `phases` (`fits_stack.py:4457-4465`: `phase_inspect_s, phase_filter_s, phase_weights_s, phase_normalize_s, phase_registration_s, phase_setup_s`), `dispatch` (`:4467-4473`: device/tile_mb/workers/vram_free_mb), `done` (`:6306-6310`), and **every fallback event** (`method_fallback :4257`, `oom_fallback :5842`, `gpu_fallback`, `sentinel_budget_skip`).
- **Registration/cosmetic/combine/normalize phase timings:** registration = `phase_registration_s`; normalize = `phase_normalize_s`; cosmetic is inside registration today (recorded indirectly via `phase_registration_s` + per-frame s/frame; no separate timer in v1 — noted as known limitation); **combine is NOT currently timed** ⇒ new `phase_combine_s` (see §3.4). Until that lands, harness also records `combine_write_s = done.elapsed_s` (whole post-registration bucket) so PR1 has a baseline either way.
- **Peak RAM:** monitor thread, 0.5 s sampling, psutil 7.2.2 (present): sum of `Process(child).memory_info().rss` over the subprocess tree.
- **Peak VRAM:** monitor thread sampling `nvidia-smi --query-gpu=memory.used` during GPU runs; record delta over pre-run baseline + `dispatch.vram_free_mb`.
- **Parity checksum:** after CPU+GPU outputs exist: load both stacks (channels-first `(3,H,W)` — do not modify pixels, AGENTS gotcha), downsample to ≤1024² float32, compute `max|Δ|/max|ref|` on finite values + sha256 of the downsampled CPU reference. Record; v1 it is **informational** (documented Keys-a=−0.75-vs-B-spline divergence, digest 37 B3 warp row; hard parity gate comes with PR1's `test_fused_warp_parity.py`).
- **Determinism (run-twice):** per device, 2 runs; compare sha256 of the float32 data array (not whole file — `STACKDEV`/path provenance make cross-device file hashes differ; per-device data hash must be bitwise identical with `ASTROSTACK_CUDA_BATCH=8` pinned, R07). Mismatch ⇒ verdict FAIL.

### 1.3 JSON schema + storage + thresholds
Written to `reports/perf_cpu_gpu/canary30_results.json` (canonical). **Rotation:** before overwrite, existing file is moved to `canary30_results_<YYYYMMDD_HHMM>.json`; keep the 5 newest archives.

```json
{
  "schema": 2, "run_date": "...", "host_fingerprint_key": "sha256:...",
  "env": {"OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "8",
          "ASTROSTACK_CUDA_BATCH": "8", "CUPY_CACHE_DIR": "..."},
  "fixture": {"dir": "...", "n_frames": 30, "shape": [2160, 3840], "pattern": "GRBG"},
  "thresholds": {"gpu_wall_s_max": 45.0, "gpu_registration_s_max": 8.0,
                 "determinism": "bitwise", "fallback_events_max": 0},
  "runs": [{"device": "cuda|cpu", "tag": "r1", "wall_s": 0.0,
            "phases": {"phase_registration_s": 0.0, "phase_combine_s": 0.0,
                       "phase_normalize_s": 0.0, "...": 0.0},
            "combine_write_s": 0.0, "dispatch": {"tile_mb": 64, "workers": 0},
            "peak_ram_mb": 0.0, "peak_vram_mb": 0.0,
            "fallback_events": [], "checksum_sha256": "...", "ok": true}],
  "parity": {"max_rel_diff": 0.0, "cpu_checksum_sha256": "..."},
  "determinism": {"cuda_match": true, "cpu_match": true},
  "verdict": "PASS|FAIL|SKIP(GPU busy)"
}
```

**Thresholds:** GPU wall ≤45 s (interim; measured 39.6 s in `canary30_results.json` after-kernel row, 44.2 s pre-kernel — tightened to ≤26 s after PR1); GPU registration ≤8 s (measured 5.17–7.8); CPU run = record-only (baseline 83.3 s); zero fallback events (R01: gate runs assert none); determinism bitwise-match mandatory. Verdict severity: FAIL = exit 1 (`block`), GPU-busy = exit 2 skip, all-metrics-present-but-off-threshold = FAIL (warns are for telemetry, not for the harness verdict — digest 22 §0).

### 1.4 Reconcile existing probes (keep / migrate / deprecate)
| Script | Action |
|---|---|
| `bench_phase4_gpu_reg.py` | **Migrate** its `gpu_idle()` + `telemetry()` into `scripts/bench_canary.py`; deprecate (delete after one release; results archived) |
| `probe_f50_parity.py` | **Keep** — P2 CI parity gate (digest 22 §4) |
| `probe_sigma_e2e_canary.py`, `probe_phase4_parity.py`, `probe_phase5_parity.py`, `parity_cosmetic.py` | **Keep** — rejection/cosmetic/registration parity gates |
| `probe_phase3_read_cost.py` | **Keep** — read-amplification evidence (R20) |
| `micro_prep.py`, `micro_cosmetic_hot.py` | **Migrate into `perf/microbench.py` op classes** (`interp_warp`/`stencil_median`); deprecate |
| `wait_gpu_then_probe.py` | **Deprecate** — superseded by harness idle gate |
| `phase0_*`, `probe_cosmetic*`, `probe_registration.py`, `profile_*` | **Archive** (historical evidence, referenced by PHASE*_RESULTS.md; move under `reports/perf_cpu_gpu/archive/` or leave untouched with a README note) |
| `scripts/telemetry_monitor.py` | **Keep** — rt consumer of the same telemetry stream |

## 2. `src/astrostack/perf/` package skeleton (v1; each file ≤400 LOC)

Foundational rule (digest 05 §4.2): `perf/` layers on `device.py` + `gpu/__init__.py`, never duplicates backend classes. **What does NOT exist in v1: auto-routing OFF by default** — no caller consults `registry.select_impl` unless `ASTROSTACK_PERF_AUTO=1`; no mid-run re-planning; no per-call autotune; no changes to `adaptive_backend()` behavior (its env knobs `ASTROSTACK_ADAPTIVE`/`ASTROSTACK_BACKEND_CROSSOVER` keep semantics, cli.py:889-897).

### 2.1 `capability.py` (~180 LOC)
```python
@dataclass(frozen=True)
class Fingerprint:
    cpu_model: str; cores_physical: int; cores_logical: int
    ram_total_mb: int; dimm_count: int | None; dimm_speed_mts: int | None
    channel_estimate: str            # "single" | "dual" | "unknown"
    gpu: dict | None                 # get_device_info() payload, None when CPU
    gpu_unavailable_reason: str | None
    libs: dict                       # numpy/numba/cupy/onnxruntime versions+providers
    env: dict                        # OPENBLAS/OMP/MKL/NUMBA_NUM_THREADS,
                                     # ASTROSTACK_{GPU,CUDA_BATCH,ADAPTIVE,BACKEND_CROSSOVER,PERF_*}

def collect_fingerprint() -> Fingerprint      # fully guarded, every probe try/except
def fingerprint_key(fp: Fingerprint) -> str   # sha256 of canonical JSON (cache key)
def disk_kind() -> str                        # "ssd"|"unknown", cached
```
Reuse: `device.detect_device()` (RAM/GPU), `gpu.get_device_info/gpu_unavailable_reason`, `gpu.recommend_threads` physical-core trick (`gpu/__init__.py:440-480`). DIMM probe order (measured today): psutil has no DIMM info; **`wmi` module NOT installed; `wmic` removed on this OS (build 26300) — PowerShell `Get-CimInstance Win32_PhysicalMemory` works (returned 1 DIMM)**. So: try `wmi` pkg → PowerShell subprocess → `unknown`. Never crash on any probe.

### 2.2 `microbench.py` (~200 LOC)
```python
OP_CLASSES = ("elementwise", "reduction", "stencil_median", "fft_phase", "interp_warp", "combine_accum")
SIZES = (512*512, 2048*2048)                  # spans [tile_min, tile_max] elements

def bench_op(op: str, size: int, device: str) -> float | None   # seconds or None (skipped)
def run_all(fp: Fingerprint, budget_s: float = 2.0) -> dict     # {op: {size: {"cpu_s": x, "gpu_s": y}}}
def cache_path() -> Path; def load_cache(fp) -> dict | None     # TTL 7 days, keyed fingerprint_key
def save_cache(fp, results: dict) -> None
```
Protocol per digest 05 §4.4: warmup 1, GC off, **min-of-3**, outputs discarded, hard `budget_s` deadline checked between ops (over-budget ops return None, never block startup). GPU side guarded by `gpu_available()` + CudaBackend-init pool retune (`probe_f50_parity.py:43-51` lesson: import-time ~512 MiB cap starves batches → mirror production init before measuring). Cache location: `perf_cache/microbench.json` under the perf dir (§5). Migrates the measurement logic of `micro_prep.py` (cuPy-event timing) and `micro_cosmetic_hot.py`.

### 2.3 `registry.py` (~170 LOC)
```python
@dataclass(frozen=True)
class Decision:
    op_id: str; impl: str; backend: str; rule: str    # rule = env|override|probe|crossover|default
    reason: str

def select_impl(op_id: str, n_elements: int, fp: Fingerprint,
                bench: dict | None) -> Decision
```
Rules per digest 05 §4.5, precedence frozen: 1) explicit env override (`ASTROSTACK_GPU`, plus per-op `ASTROSTACK_IMPL_<OP>`) — always wins; 2) per-op registry override; 3) probed model: GPU iff `t_gpu(n)+transfer < t_cpu(n)/1.2`; 4) static 4M-element crossover (existing `adaptive_backend` default, `gpu/__init__.py:352`); 5) CPU numpy. Small ops (<4M elements) never routed to GPU from policy. **Hysteresis:** re-evaluation only between runs; a switch requires the other backend to win >1.2× in two consecutive measured runs (persisted in the cache file). Numerics: backend choice never changes batch partition mid-run (`ASTROSTACK_CUDA_BATCH` stays the reproducibility contract).

### 2.4 `planner.py` (~200 LOC)
```python
@dataclass(frozen=True)
class Plan:
    device_mode: str; tile_mb: int; batch: int; workers: int
    pinned_slab_bytes: int
    grid: tuple[int, int]              # (rows_per_tile, cols_per_tile) — frozen
    cpu_fallback_grid: tuple[int, int] # precomputed for mid-run switch (R13/H4-1)

def plan(frame_shape: tuple[int, int], n_frames: int, stages: tuple[str, ...],
         fp: Fingerprint, bench: dict | None = None) -> Plan
```
Extends `device.calculate_optimal_tile_size` (calls it for the base tile, then applies tier adjustments from digest 05 §4.7: GPU-full tile 1024–2048 px rows / batch ≤8; GPU-lowmem batch ≤4 smaller tiles; CPU-multi workers=min(8, phys−1) + OB=1; CPU-small tile 64–256 MiB, workers=cores). Grid frozen at run start; the CPU fallback grid is stored with the checkpoint so `--resume` across device switches keeps tile ownership (R13). **v1: `plan()` output is logged, not enforced** — `stack_fits` keeps its `adaptive_config` resolution (fits_stack.py:4321-4339) until the P1–P7 scheduler item (digest 37 item 9).

### 2.5 `policy.py` (~170 LOC)
```python
class PolicyError(RuntimeError): ...            # forced backend unavailable — no silent fallback
def resolve_tier(fp: Fingerprint) -> str         # "gpu-full"|"gpu-lowmem"|"cpu-multi"|"cpu-small"
def log_decision(event: dict, decision_dir: Path | None = None) -> None  # JSONL, one line per decision
```
Tier thresholds frozen from digest 05 §4.7 (GPU-full: probe passed + free VRAM ≥6 GB; GPU-lowmem: VRAM <4 GB or ≥2 OOM halvings; CPU-multi: ≥8 physical cores, no GPU; CPU-small: ≤4 cores or RAM <8 GB). Forced-but-unavailable backend ⇒ `PolicyError` with reason (mirrors `ASTROSTACK_GPU=1` behavior, `gpu/__init__.py:310-311`). Decision log = `<perf_dir>/decisions.jsonl`, events also mirrored into run telemetry (no-silent-fallback rule, digest 18 R01/R30).

**Integration points:** (a) `cli.py` `stack` branch: after arg parse, `fp = collect_fingerprint()`, `tier = resolve_tier(fp)`, `log_decision(...)` — 3 lines, log-only; (b) `scripts/bench_canary.py` records fingerprint key + tier in the JSON header; (c) `stack_fits` untouched in v1. Env overrides always win over any perf-module suggestion.

## 3. R0 hygiene — exact touch points

**Current verified state (commits 8ffda6d + b1de136, re-checked today):**
- `src/astrostack/cli.py:17` — module-top `os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")` **before** `from astrostack.backends import ...` (line 19). Correct and load-bearing: OpenBLAS reads the var at library load; later `setdefault` cannot raise it back. The digest-05 "CLI sets OB=31" statement is **stale** — post-b1de136 the effective value is 1.
- `src/astrostack/gui/main_window.py:26`, `src/astrostack/cli_advanced.py:18`, `tests/conftest.py:11` — same pin. Keep all four.
- `cli.py:870-877 _optimize_threads()` (called from `main()`, :881) and `cli_advanced.py:499-506` set `OMP/MKL/OPENBLAS/VECLIB/NUMEXPR_NUM_THREADS` to `cores−1` (=31 here) via `setdefault` — harmless for OB (already 1) but **leaves OMP=31 and never pins Numba**.
- Worker caps (no regression allowed): `_REGISTRATION_CPU_MAX_WORKERS = 4` (fits_stack.py:247, applied :2475); `_cpu_worker_count()` = `min(24, ceil(0.8·32)) = 24` (fits_stack.py:235-237 — pre-pass readers only); GPU batch reader cap `min(registration_workers, 8)` (fits_stack.py:4423); auto workers = `optimal_threads()` = cores−1 (device.py:268-279 → fits_stack.py:4331-4339); numba default `NUMBA_NUM_THREADS` = 32, nothing calls `set_num_threads` (grep-verified).

### Changes in P0
1. **`NUMBA_NUM_THREADS` pin** — add to `_optimize_threads()` (cli.py:877 area) and conftest.py: `os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) - 1))))`. Rationale: 4 registration workers × 32-thread prange regions (`fast_kernels.py:118,157,197,267` `parallel=True`) = latent 4× oversubscription; cap at 8 matches the CPU-multi tier. Same edit in `cli_advanced.py:503` loop list.
2. **`OMP_NUM_THREADS` set to 1** (not 31) in `_optimize_threads` — OMP=31 fights the 4-worker pool; nothing in-repo needs OpenMP. Guard = matrix test below.
3. **New `phase_combine_s`** — `_phases` dict at fits_stack.py:3914-3922 gains `"phase_combine_s": 0.0`; timer starts immediately before the tile loop (`for tile_index ...` at fits_stack.py:5206) and is assigned before sentinel/write teardown (before the `if combine == "weighted_sigma_clip"` block at :5931). This is the PR1 baseline metric ("combine ≥2×" gate, digest 37 PR1). Sentinel/write remain separate (`sentinel_analysis.wall_s`, `done.elapsed_s`).
4. **Bench script env** (§1.1) and harness subprocess pins as above.
5. Nothing else touches caps: 4/8/24/31 constants stay exactly as measured.

### Workers×OB matrix guard test — `tests/test_perf_thread_matrix.py`
- **Unit part (fast, always runs):** in a fresh subprocess (`py -3.13 -I -c`), import `astrostack.cli` then assert `os.environ["OPENBLAS_NUM_THREADS"] == "1"` and `NUMBA_NUM_THREADS == "8"`; plus a direct assert that `fits_stack._REGISTRATION_CPU_MAX_WORKERS == 4` and the GPU reader cap expression `min(w, 8)` for w in {1,4,16,31} never exceeds 8. Severity `block` (R28 early-warning).
- **Matrix part (cost gate, `@pytest.mark.slow`, skipped in default CI):** synthetic 12-frame 1024² mono set, `_estimate_registrations` at (workers, OB) ∈ {4,16}×{1,31}; assert shipped config (4,1) is not slower than (16, unset) by >2× on the regression direction — i.e., the historical 3.5× regression (workers=16 unset = 8.01 s/frame, digest 05 §3.1) can never be the default again. Wall-clock only in this marked-slow tier (digest 22 §0 exception for cost gates).

## 4. Tests (new files, all synthetic, CI-safe)

- **`tests/test_perf_capability.py`** — probe determinism: two `collect_fingerprint()` calls produce equal `fingerprint_key`s; fingerprint changes when env (`ASTROSTACK_CUDA_BATCH`) is monkeypatched; every probe guarded (simulate missing psutil/wmi via monkeypatch → `"unknown"`, no exception); GPU fields None-safe on CPU-only; channel_estimate returns one of the 3 literals.
- **`tests/test_microbench_cache.py`** — cache miss→run→save→hit with identical fingerprint (monkeypatch `bench_op` to count invocations, assert 0 on second `run_all` when cache fresh); TTL expiry (write mtime 8 days back → re-probe); fingerprint change → miss; corrupt JSON cache → treated as miss, never crash; `budget_s` respected (op list truncated, None entries).
- **`tests/test_planner.py`** — 4 synthetic tiers (fabricated Fingerprint: 8GB-free-VRAM GPU → tile/batch caps of GPU-full; 3 GB → GPU-lowmem batch ≤4; 16-core CPU → CPU-multi workers ≤8 + OB=1 expected; 4-core/6 GB → CPU-small tile clamp 64–256 MiB); grid frozen (two calls, same inputs → identical grid); `cpu_fallback_grid` differs from GPU grid on VRAM-driven tile and is present on every tier; stages weights influence tile via `calculate_optimal_tile_size`.
- **`tests/test_bench_canary.py`** — schema + thresholds on a **tiny synthetic 5-frame fixture** (32×32 mono FITS written in tmp_path — the `test_parallel_prepass.py:23-25` pattern): run the harness module's `run_single(device, frames, out)` helper with `--frames-dir` override; assert result dict has all schema keys, telemetry parse yields phases, `wall_s > 0`, determinism check passes on two runs of the same device (CPU; GPU leg `pytest.importorskip("cupy")` + busy-skip), and a deliberately broken threshold produces verdict FAIL. No real FITS needed; runs in <60 s.

## 5. Caveats (measured today unless noted)

- **WMI deps:** `wmi` PyPI module **not installed**; `wmic.exe` **removed** on this OS (26300 — `FileNotFoundError`); PowerShell CIM works. capability.py order: `wmi` pkg → `powershell -NoProfile Get-CimInstance` → `unknown`. Do not add hard deps; psutil 7.2.2 already present. No threadpoolctl — runtime OB verification must be env-assert based (§3 matrix test), not threadpool introspection, unless threadpoolctl is added as a dev-dep later.
- **Cache dir placement:** `<perf_dir>` = `ASTROSTACK_PERF_DIR` env, default `~/.astrostack/perf/` (win: `%LOCALAPPDATA%\astrostack\perf`). Microbench cache + decision log live there; **run telemetry stays beside the output** (`.astrostack-telemetry.jsonl` convention, fits_stack.py:2035) — do not relocate it in P0 (`telemetry_monitor.py` and bench_phase4 depend on it).
- **CUPY_CACHE_DIR / prewarm:** ADR 32 requires a persistent NVRTC cache + startup prewarm. Harness sets `CUPY_CACHE_DIR=<perf_dir>/cupy_cache` when unset; prewarm already exists as `gpu._probe_cupy_kernel` at import (gpu/__init__.py:271) — the harness additionally performs one throwaway `CudaBackend()` init before timed runs (the probe_f50_parity.py:43-51 pool-retune lesson) and counts its time as warmup, not measurement.
- **Do-not-break env semantics (digest 05 §4.1):** `ASTROSTACK_GPU`, `ASTROSTACK_ADAPTIVE`, `ASTROSTACK_BACKEND_CROSSOVER`, `ASTROSTACK_CUDA_BATCH`, `ASTROSTACK_THREADS`, `ASTROSTACK_MAX_OPEN`, `ASTROSTACK_FFT`, `ASTROSTACK_DENOISE_MODEL`, `ASTROSTACK_GHOST_MODEL` — unchanged. New knobs namespaced `ASTROSTACK_PERF_*` (`PERF_AUTO`, `PERF_DIR`, `IMPL_<OP>`), all default-off.
- **Determinism hygiene:** pin batch in the harness; hash data arrays not files; never compare CPU-vs-GPU file hashes (`STACKDEV` header differs by design); GPU tests never concurrent with GPU runs (R16).
- **Layout:** CLI canary output is channels-first `(3,H,W)`; parity code must not mutate pixels and must not feed stacks through per-channel stretch paths.
- **Known limitation recorded:** cosmetic has no standalone phase timer in v1 (it lives inside registration on both devices); PR1's `phase_combine_s` is the only new timer P0 adds.
