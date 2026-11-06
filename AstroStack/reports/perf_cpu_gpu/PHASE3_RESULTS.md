# Phase 3 — Tile-loop read-ahead prefetch (Implementation Agent C)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB (0 % util / ~7.9 GB free at each run start; strictly sequential GPU runs, no concurrent GPU processes).
Data: real Seestar frames — `reports/acceptance_825/canary_work/frames30` (canary 30), the same fixed command as PHASE2_RESULTS.md:
`astrostack stack <frames30> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cuda|cpu`

## 1. What was implemented (+LOC)

The tile loop (`src/astrostack/fits_stack.py`, `stack_fits` → `aligned_frame_tiles`) already reads each output tile's raw frames in parallel (`ThreadPoolExecutor`, `registration_workers` threads), but the batch loop was serialized: read batch k (blocking join) → GPU `fused_grbg_batch` batch k → read batch k+1 → … No I/O overlapped with compute.

Minimal, correctness-preserving change: a one-batch read-ahead double-buffer inside the fused CUDA GRBG branch only (the canary path). While batch k computes on the GPU, batch k+1's raw tiles are read concurrently by the same bounded executor (one batch in flight → bounded memory, ≤ ~11 MB at batch 8). Reads are the identical `_read_tile(path, source_y_start, source_y_end, source_x_start, source_x_end)` calls in the same job order, so frames are bit-identical. ~+15 net LOC (comment + helper + loop restructure) in `fits_stack.py`; no CLI flags, defaults, backends, or CPU-path code touched. CPU path structurally unchanged (its generic `executor.map(prepare, jobs)` already pipelines reads with combination).

Pre-implementation read-cost probe (`reports/perf_cpu_gpu/probe_phase3_read_cost.py`): 24 tiles × 30 frames tile read total = **0.66–0.73 s** (≈ 30 ms/tile, ≈ 1 ms/frame, warm or cold) — the absolute ceiling for hiding reads.

## 2. Results (2 clean runs each; no fallbacks, no registration-cache hits)

| run | registration s | setup s | stack s | wall s |
|---|---:|---:|---:|---:|
| CPU before r1 | 27.562 | 2.292 | 8.789 | 38.644 |
| CPU before r2 | 27.287 | 2.256 | 8.945 | 38.488 |
| CPU after r1 | 31.728 | 2.317 | 5.753 | 39.798 |
| CPU after r2 | 27.775 | 4.056 | 8.155 | 39.986 |
| GPU before r1 | 4.779 | 2.472 | 18.937 | 26.187 |
| GPU before r2 | 4.696 | 2.511 | 18.495 | 25.703 |
| GPU after r1 | 5.499 | 3.268 | 17.370 | 26.137 |
| GPU after r2 | 4.737 | 1.973 | 19.156 | 25.865 |

- GPU wall: before 26.187 / 25.703 → after 26.137 / 25.865 (**−0.2 % / +0.6 %**, avg 25.945 → 26.001, +0.2 %). GPU stack phase avg 18.716 → 18.263 (−2.4 %), within noise.
- CPU wall: before 38.644 / 38.488 → after 39.798 / 39.986 (+3.4 % avg). The CPU code path is untouched by this change; the delta is machine drift (registration phase alone varies 27.3–31.7 s run-to-run). No CPU regression from the patch.

## 3. Parity proof (bit-identical output)

`np.array_equal(data_a, data_b, equal_nan=True)` on the full data arrays — all pairs max |Δ| = 0.0:

- CPU phase2 r1 == CPU phase3 r1; CPU phase2 r2 == CPU phase3 r2
- GPU phase2 r1 == GPU phase3 r1; GPU phase2 r2 == GPU phase3 r2
- GPU phase3 r1 == GPU phase3 r2; CPU phase3 r1 == CPU phase3 r2

(Byte-level sha256 of the FITS files differs only in `CHECKSUM`/`HISTORY` header cards, which are nondeterministic across runs of the unmodified baseline too; the pixel data is exact. GPU baselines themselves are bit-identical in data across runs despite CUDA batch partitioning that can vary run-to-run.)

## 4. Gate decision: FAIL (< 10 %) → STOP

- **Measured wall change: ≈ 0 % (GPU), +3.4 % noise (CPU).** The ≥ 10 % gate is not crossed by an order of magnitude.
- Why: reads are already parallel and cheap — 0.66–0.73 s total across all 24 tiles (≈ 2.7 % of GPU wall) is the theoretical maximum a perfect prefetch could hide; a one-batch double-buffer hides a fraction of that. The stack phase is compute-bound (GPU kernels, host map/meshgrid prep, H2D/D2H), not I/O-bound, and the 2160×3840 uint16 source FITS are small (≈ 16.6 MB) and land in the OS page cache after registration, so there is almost no real I/O wait to overlap. Registration/setup phase variance (±0.5–1.5 s) swamps the ≤ 0.7 s opportunity.
- Per plan: no further async work is attempted.

## 5. Files

- `src/astrostack/fits_stack.py` — fused CUDA GRBG batch loop: one-batch read-ahead double-buffer (~+15 LOC).
- `reports/perf_cpu_gpu/probe_phase3_read_cost.py` — read-cost ceiling measurement (0.66–0.73 s total).
- `reports/perf_cpu_gpu/phase3_bench/run_canary.py` — bench driver (same fixed command), outputs in `phase3_bench/{cpu_out,cpu_out2,gpu_out,gpu_out2}/tmp.fits` + `.astrostack-telemetry.jsonl`.
- This file.
