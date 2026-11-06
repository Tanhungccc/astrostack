# Phase 2 — Cosmetic-on-GPU + end-to-end GPU registration (Implementation Agent C)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB (0 % util / ~7.9 GB free at each run start, strictly sequential GPU runs, no concurrent GPU processes).
Data: real Seestar frames — `reports/acceptance_825/frames50` (first 5) for cosmetic per-frame numbers, `reports/acceptance_825/canary_work/frames30` (canary 30) for the CLI end-to-end runs.

## 1. Task 1 — CuPy median path (verified + routing hardening)

`cosmetic._gpu_nanmedian_axis0` (CuPy sort-with-+inf median, host round-trip) already existed and is wired into `_nanmedian_axis0` for stacks ≥ 16 MB with the Numba kernel (K ≤ 16) and the numpy sort path as fallbacks. Two changes this phase:

- `_nanmedian_axis0` now routes to the CuPy path only when `astrostack.gpu.gpu_available()` is true (`_gpu_path_available()`), i.e. the device is actually cuda AND `ASTROSTACK_GPU` policy has not forced CPU. Before, the gate was size-only, so the GPU path could fire even in CPU-forced runs (silently different reduction order).
- Fixed a pool-cap ordering footgun discovered while benchmarking: `astrostack.gpu._try_import()` (first lazy `gpu_available()`/`get_cupy()` call) applied a 512 MiB import-time cap that **overwrote** a larger cap already configured by `CudaBackend` (which imports cupy directly, before the lazy init). The first GPU touch in a stack run (registration prep) could therefore OOM at 512 MiB and silently fall back to CPU. `_try_import()` now only applies its default cap when the pool is unlimited or smaller (behaviour unchanged when nothing else configured: no-backend default is still 512 MiB). This is internal routing only — no flags, no defaults, no fits_stack/cli changes.

Parity (bit-exact, `np.array_equal`, no tolerances; see `probe_phase2_gpu_cosmetic.json`):
- `_gpu_nanmedian_axis0` == numpy sort reference == Numba kernel on the real neighbour stack (8×2160×2160), cross stack (4×2160×2160) and colour-class subgrid (1166400×1) from frame 0.
- Full `_cosmetic_mosaic_device` (the registration-path device cosmetic) vs CPU `cosmetic_correction(sigma=8)` on all 5 frames: replaced values AND untouched pixels bit-identical; 42/52/54/47/61 repaired pixels per frame (same counts as Phase 1).
- `_cosmetic_gpu_batch` vs CPU on the same 5 frames: 0 differing pixels, max |Δ| = 0.0 (bit-identical in practice even though its docstring only promises logic parity).

## 2. Task 2 — GPU-resident green-prep (verified, already on device)

Read-only check of the GPU registration path (`fits_stack.py` `_estimate_registrations` → `astrostack.gpu.registration_gpu.prepare_registration_luminance` → `_cosmetic_mosaic_device` → `phase_translation_batch`): pattern conversion, cosmetic repair (sigma 8) and green-superpixel averaging all run on device before phase correlation; only the quarter-sample luminance comes to host. No host-side cosmetic remains in the GPU registration path. No implementation work needed — the fix in §1 makes this path reliably stay on device instead of silently falling back.

## 3. Cosmetic per-frame times (5 real frames, warm, sequential)

| path | s/frame | vs old (1.9553) | vs CPU Numba today |
|---|---:|---:|---:|
| CPU cosmetic, old numpy sort (Phase 1 before) | 1.9553 | 1× | — |
| CPU cosmetic, Numba kernel (Phase 1 after, cProfile) | 0.7115 | 2.75× | — |
| CPU cosmetic, Numba kernel (today, no cProfile) | 0.5366 | 3.64× | 1× |
| GPU cosmetic, `_cosmetic_gpu_batch` (5-frame batch) | 0.2273 | 8.6× | 2.4× |
| **GPU cosmetic, registration-path `_cosmetic_mosaic_device`** | **0.0565** | **34.6×** | **9.5×** |
| GPU full green-prep (convert+cosmetic+superpixel), per frame | 0.0754 | 26.2× | 7.1× |
| GPU full green-prep, batched (5 frames) | 0.0679 | 28.8× | 7.9× |

## 4. End-to-end canary 30-frame CLI (registration phase + wall)

Command: `astrostack stack <frames30> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cuda|cpu`. Registration phase from `.astrostack-telemetry.jsonl` `phase_registration_s`; wall from `done.elapsed_s`. Two clean runs each (no fallbacks; fresh output dirs per run, no registration-cache hits).

| device | registration s (run 1 / 2) | s/frame | stack wall s (run 1 / 2) |
|---|---:|---:|---:|
| **GPU (cuda)** | **4.78 / 4.70** | **0.159 / 0.157** | **26.19 / 25.70** |
| CPU | 27.56 / 27.29 | 0.919 / 0.910 | 38.64 / 38.49 |

Baselines (Phase 1, same canary): before Numba kernel — GPU reg 7.82 s / wall 44.2 s; CPU reg 97.36 s / wall 188.4 s. After Numba kernel — GPU reg 5.17 s / wall 39.57 s; CPU reg 31.86 s / wall 83.3 s.

- GPU registration phase (incl. cosmetic-on-GPU prep): 5.17 → 4.70–4.78 s (**~1.1×**), 0.157–0.159 s/frame.
- GPU vs CPU registration today: 0.159 vs 0.919 s/frame = **5.8×** (Phase 1: 6.2×).
- End-to-end wall: GPU 25.7–26.2 s vs baseline 39.6–44.2 s (**1.5–1.7× faster**); CPU 38.5–38.6 s vs 83.3 s (ambient variance; same code path as Phase 1).
- Note: earlier "CPU wall 83.3 s" was recorded on a busier machine; today's CPU repeat is stable at ~38.5 s, so the CPU wall comparison is not a reliable speedup claim — the registration-phase and per-frame numbers are the apples-to-apples metrics.

## 5. Files

- `src/astrostack/cosmetic.py` — `_gpu_path_available()` device/policy gate for the CuPy median route (~20 LOC).
- `src/astrostack/gpu/__init__.py` — lazy-init pool cap no longer shrinks a configured larger cap (~8 LOC).
- `reports/perf_cpu_gpu/probe_phase2_gpu_cosmetic.py` + `probe_phase2_gpu_cosmetic.json` — parity + per-frame timing evidence.
- `reports/perf_cpu_gpu/phase2_bench/{gpu,gpu_out2,cpu,cpu_out2}_out/` + `*_run*.log` — canary 30 runs + telemetry.
- This file.
