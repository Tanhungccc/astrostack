# Fallback / Robustness Audit — A8 (acceptance_825)

Date: 2026-11-04. Read-only audit of `src/astrostack/` + `tests/`; three
ephemeral probes run under `py -3.13` (scratch in
`C:\Users\LENOVO\AppData\Local\Temp\auditfb\`).

Goal: verify the app "always adapts" — every external/exceptional condition
degrades to a working path, and no small silent error corrupts the whole
output.

---

## 1. Fallback inventory (trigger → fallback path → where → tested?)

| # | Trigger | Fallback path | Location | Tested? |
|---|---------|---------------|----------|----------|
| 1 | CuPy import / kernel-probe failure (GPU unavailable) | `gpu_available()` → False; `device="auto"` resolves to CPU | `gpu/__init__.py::_try_import`, `device.py::detect_device`, `fits_stack.py:3475-3479` | indirect (GPU-less CI) |
| 2 | `create_backend("cuda")` raises `BackendError` while device was auto | print note, rebuild with `CpuBackend` | `fits_stack.py:3480-3492` | **NO test** (probe 1 confirmed CPU path runs) |
| 3 | CUDA OOM (`CudaOutOfMemoryError`/`MemoryError`) inside tile stacking | halve `chunk_rows` (≤4 halvings), retry the **same band from a fresh accumulator** | `fits_stack.py:4609-4634` | `test_defensive_pipeline.py::TestOomRetriedWithHalvedChunks` + probe 2a |
| 4 | CUDA OOM after max halvings | CPU backend fallback mid-run (rebuild stacker, full chunk, reset halvings; STACKDEV=CPU) | `fits_stack.py:4635-4672` | **NO test** (probe 2b verified: output == CPU baseline) |
| 5 | Per-frame auto-weight scoring failure | frame weight → 0 (never aborts) | `fits_stack.py::_compute_auto_weights` (1780) | no direct test |
| 6 | All weights zero / non-finite / negative | uniform weight 1s (weighted sums never divide by 0) | `guards.py::outlier_safe_weights` (322) | `test_guards.py` (5 cases) |
| 7 | Normalization reference stats degenerate (all frames NaN) | fall back to per-tile normalize (`_normalize_aligned_tiles`) | `fits_stack.py:4587-4599` | `test_p111_normalize.py` (partial) |
| 8 | Flat master with no finite positive pixels after bias | clear `StackError` **before** any output | `fits_stack.py:3648-3651` | `test_fits_stack.py::test_flat_without_valid_positive_pixels_fails_before_output` |
| 9 | Cosmetic GPU (CuPy) failure | per-window CPU path (`cosmetic_correction` falls through) | `cosmetic.py:369-375`; `fits_stack::_cosmetic_tile` | `test_cosmetic.py` (CPU authority), GPU-failure branch not directly forced |
| 10 | Drizzle NVRTC kernel compile failure | kernel=None → CPU `bincount` loop | `stacking/drizzle.py::_get_drizzle_kernel` (141), `DrizzleResampler.__init__` (199) | `test_gpu_drizzle_wsc.py` (GPU≡CPU), compile-fail branch not directly forced |
| 11 | Drizzle per-frame GPU scatter failure | `_drizzle_frame_gpu` returns False → CPU loop for that frame | `stacking/drizzle.py:646, 686-698` | same suite |
| 12 | RL deconv exception / NaN / >5% NaN / Inf | discard result, keep previous stretch (AIOPE5="fallback") | `auto_optimize.py::_deconv_step` (395-413) | `test_auto_optimize.py` + probe 3 |
| 13 | ABE surface fit degenerate / non-finite / out of range | global per-channel median subtraction | `auto_optimize.py:287-294, 459-464` | `test_auto_optimize.py` |
| 14 | Color calibration failure / mono master | graceful skip with CALIBFAIL header note | `auto_optimize.py:469-481` | `test_auto_optimize.py` |
| 15 | Stretch percentiles degenerate (hi ≤ lo) | fallback to min/max; +1 floor | `auto_optimize.py:350-355` | `test_auto_optimize.py` |
| 16 | Sigma-family methods with <3 frames | demote to median (logged) | `guards.py::precheck_stack_method` | `test_guards.py` |
| 17 | Corrupt frames (all-black / NaN-sick) | rejected via strided finite/variance/MAD gates | `guards.py::reject_corrupt_frames`, `fits_stack.py::_frame_rejection_reason` | `test_guards.py`, `test_defensive_pipeline.py` |
| 18 | NaN/inf pixels inside mean/sigma accumulation | finite masks; all-NaN pixels → NaN output (never 0 or garbage) | `backends.py::CpuBackend.add_frame/add_moment_frame`, `pipeline.py::TileStacker` | `test_median_nan.py`, `test_fits_stack.py` |
| 19 | Star removal on starless field / all-NaN / degenerate PSF fit | bit-identical copy / unchanged / Gaussian-from-moments fallback | `star_removal.py` (269, 250, 162) | `test_star_removal.py` |
| 20 | Per-frame registration failure (GUI pipeline) | frame rejected (is_valid=False); zero valid frames → clear error | `integration/pipeline.py:1038-1055, 1070` | `test_pipeline.py` |
| 21 | Quality threshold keeps 0 frames | fail-soft retry with threshold disabled, then stack all valid | `integration/pipeline.py:1075-1095` | `test_pipeline.py` (partial) |
| 22 | GPU quality assessment failure | CPU quality path | `integration/pipeline.py:296-302, 350-361` | no direct test |
| 23 | Drizzle requested with dither span <1 px / >60 frames (GUI) | skip drizzle → sigma-clip, warning + fallback_reasons | `integration/pipeline.py:1459-1492` | partial |
| 24 | Mosaic cache disk-space / setup failure | run without cache (recompute per pass) | `integration/pipeline.py::_setup_mosaic_cache` (588-603) | no direct test |
| 25 | Color calib gains invalid (NaN / <0.25 / >4× collapse) | keep neutralized stack | `integration/pipeline.py:1150-1179` | `test_color_calib.py` (partial) |
| 26 | Auto-finish (BE/WB/SCNR/denoise) failure | warning only; stacked output already saved | `integration/pipeline.py:1288-1296` | no direct test |
| 27 | All frames removed by `--filter-*` | clear `StackError` | `fits_stack.py:3314` | no direct test |
| 28 | Preview on all-NaN / flat data | black uint8, never raises | `preview.py::_fits_to_display_array` (551, 560-564) | `test_preview.py` |
| 29 | Telemetry write failure | swallowed (best-effort) | `fits_stack.py::_telemetry` (1832) | n/a |
| 30 | Registration GPU phase batch (`phase_translation_batch`) — **no fallback** | — (see gaps G2) | `fits_stack.py:2034-2068` | **NO** |
| 31 | Drizzle GPU OOM at tile level — **no fallback** | — (see gaps G1) | `fits_stack.py:4686-4712` | **NO** |
| 32 | Non-OOM GPU error inside tile band (compile error etc.) — **no fallback** | — (see gaps G3) | `fits_stack.py:4610-4611` | **NO** |

Inventory count: 32 entries (29 working fallbacks/defensive paths, 3 gap
rows). 566 `except`-level grep hits across `src/astrostack/` feed these.

---

## 2. Probe results (ephemeral, `py -3.13`)

- **Probe 1 (GPU=0)**: `ASTROSTACK_GPU=0` → `gpu_available()=False`;
  `stack_fits(device="auto")` completes on CPU, output finite, mean correct.
  Note: explicit `device="cuda"` **still used the GPU** (CudaBackend does
  not consult `_mode()`) — see gap G5.
- **Probe 2a (single MemoryError)**: one simulated allocator OOM → halve+
  retry; final output **identical** to baseline (no double-count, no lost
  accumulator, no partial band pollution).
- **Probe 2b (persistent CUDA OOM)**: after 4 halvings the run fell back to
  CPU mid-tile (`STACKDEV=CPU`), output **identical** to CPU baseline.
- **Probe 3 (NaN deconv)**: monkeypatched `apply_rl_deconvolution` →
  NaN; `AIOPE5="fallback"`, output finite (1.0), stretch result kept.

---

## 3. Gaps, ranked by severity

- **G1 (high) — drizzle tile OOM has no halve/CPU-retry**:
  `_drizzle_tile` runs *outside* the OOM try/except (`fits_stack.py:4686-4712`).
  A CUDA OOM during drizzle aborts the whole run with a raw
  `CudaOutOfMemoryError`; no halving, no CPU fallback, no hint.
- **G2 (high) — registration GPU phase batch has no fallback**:
  `_estimate_registrations` calls `phase_translation_batch` without
  try/except (`fits_stack.py:2034-2068`). Any GPU failure (OOM or compile)
  there aborts before a single tile is stacked, despite the CPU path existing.
- **G3 (medium) — non-OOM GPU errors inside a band abort instead of
  falling back to CPU**: `fits_stack.py:4610-4611` re-raises anything that
  is not memory-related. A kernel compile failure (e.g. CUDA 13.x header
  issue in `fused_grbg_batch`, `_cosmetic_gpu_batch`, `remap_rgb`) or a
  transient device error kills the run even though a working CPU path
  exists. The import-time kernel probe mitigates but cannot cover every
  kernel variant.
- **G4 (medium) — `auto_optimize` raises on near-empty/all-NaN masters**:
  `smart_stretch` raises `ValueError` when <64 finite pixels exist
  (`auto_optimize.py:347-348`); the whole pipeline (incl. GUI worker)
  surfaces the raw error rather than writing a stubbed result or a clear
  "input is empty" StackError with a defined output. Steps 1-3 degrade
  fine, then step 4 aborts.
- **G5 (low) — explicit `device="cuda"` ignores `ASTROSTACK_GPU=0`**:
  `CudaBackend.__init__` (`backends.py:496+`) never consults `_mode()`;
  the env override only affects auto-detection. Inconsistent with the
  documented "0 = force CPU execution" semantics for explicit requests.
- **G6 (low) — `create_master` (calibration) has no auto GPU→CPU
  fallback**: `calibration.py:197` calls `create_backend(device)` without
  the `BackendError`→CPU fallback `stack_fits` has; a `--device cuda`
  request on a GPU-less box fails instead of degrading.
- **G7 (low) — checkpoint persistence failure aborts the run**:
  `_write_checkpoint` raises `StackError` (`fits_stack.py:2757-2758`);
  a transient I/O error mid-stack discards all progress. Output is still
  clean (staged), but the run is lost.
- **G8 (info) — NaN slip-through audit**: the only uncovered NaN paths are
  (a) all-output-NaN when every frame is rejected while `--filter-*` is
  off (output is written all-NaN; preview renders black, no warning), and
  (b) `_fill_empty_weight` in drizzle leaves uncovered pixels NaN by
  design (documented). No other NaN poisons a median/combine: mean/moment
  accumulators use finite masks; combiners use nan-medians with a
  ≥2-valid-sample floor; pie guards hit render boundaries.

Partial-write safety: verified clean — `stack_fits` writes to a staged
file and `os.replace`/`os.link`s at the end (`fits_stack.py:4758-4811`);
`create_master` same pattern with full cleanup in `finally`
(`calibration.py:457-470`); rejection-map FITS written after primary
publish, failure → StackError (previous output intact). `_READ_TILE_CACHE`
is lock-guarded (`fits_stack.py:66-83`); cached arrays are not mutated by
any caller found (all consumers copy or read-only use). One nit: the cache
is never cleared between runs in one process, so a changed file with the
same (path, region) would serve stale tiles; keys include only path+region.

---

## 4. Hardening suggestions (ranked)

1. **Wrap `_drizzle_tile` in the existing OOM orchestration (G1 / G2 / G3)**:
   move the per-band `try/except` in `fits_stack.py` to cover the drizzle
   call too, and (or) add a `_is_out_of_memory` guard around
   `phase_translation_batch` with a fallback to the CPU translation path.
   Extend the OOM branch to distinguish "non-OOM GPU error" and fall back
   to CPU once (mirroring the CPU-fallback path already present).
2. **Add tests for the two untested central fallbacks**: a
   `test_fits_stack.py` case for `create_backend` BackendError→CPU
   (monkeypatch `create_backend` to raise), and a case for the mid-run
   CUDA→CPU fallback (monkeypatch `TileStacker.run` to raise
   `CudaOutOfMemoryError` while `device="cuda"` — assert STACKDEV=CPU,
   output equals CPU baseline; the probe shows this is achievable with a
   fresh `CpuBackend`-aware flaky stacker).
3. **Make `smart_stretch`/`auto_optimize` fail-soft on degenerate input
   (G4)**: when <64 finite pixels, return a max/NaN-preserving identity or
   raise a `StackError` with a clear message and still write the crop-only
   output (AIOPE4="fallback") instead of aborting the chain.
4. **Honor `ASTROSTACK_GPU=0` in `CudaBackend.__init__` (G5)**: consult
   `gpu._mode()` first and raise `BackendError("disabled by ASTROSTACK_GPU")`
   so explicit `--device cuda` cannot silently contradict the switch; keep
   the auto path unchanged. Optionally add the same auto-fallback to
   `create_master` (G6).
5. **Degrade checkpoint write failure to a warning** (G7): wrap
   `_write_checkpoint` failures as non-fatal (telemetry note) so a
   transient disk error cannot destroy a completed stack; final assemb
   still verifies staged output.
