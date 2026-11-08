# Phase 5 — GPU hierarchical registration parity (Implementation Agent A)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB (strictly sequential GPU runs; every GPU section self-skips when nvidia-smi reports foreign compute apps or util >= 5 %).
Data: synthetic registration fixtures (`tests/synth/frames.py`) + real Seestar canary 30 (`reports/acceptance_825/canary_work/frames30`), command shape identical to PHASE2/3/4:
`astrostack cli stack <frames30> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cuda|cpu`.

## 1. What was implemented (+LOC)

The GPU registration fast path is now the **hierarchical two-stage estimator** — the GPU twin of `cfa.estimate_translation_hierarchical` (PHASE_HIER) instead of the single-scale parabolic-refined phase correlation (PHASE) that caused per-frame estimate deltas up to 0.081 superpixel px vs CPU.

- `src/astrostack/gpu/registration_gpu.py` (`_correlate_translations_hierarchical`, ~+170 net LOC):
  - Stage 1 (coarse): batched phase correlation on the `coarse_scale=4`-downsampled prepared luminance, `_area_downsample` (block mean — exactly `cv2.INTER_AREA` for dimensions divisible by 4, which every supported frame is: 2048x1024 synth, 2160x3840 Seestar). Same response gate as the CPU coarse stage.
  - Stage 2 (fine): full-resolution correlation surfaces (the existing cuFFT machinery) with the integer peak restricted to the **±8 px cyclic window** around the coarse prediction, including the CPU's strong-zero-lag origin override; the peak is refined with the **identical DFT-upsampled 1-D profiles** (`cfa._resample_1d` / `_parabolic_offset`, `order=32`) on the two downloaded row/column profiles — the refine step is byte-for-byte the CPU routine.
  - Per-frame fallback to the legacy single-scale parabolic path when the coarse stage is degenerate (fully masked / silent fields), preserving pre-phase-5 behavior there (e.g. the fully-masked `(0,0,0)` gate).
  - No new flags, no CLI/default changes, no backend changes; `device=cuda`/`--device auto` path unchanged. CPU path (`cfa.py`, `fits_stack.py` CPU branch) byte-identical untouched.

## 2. Parity numbers (synthetic fixtures)

| set | worst per-frame |GPU-vs-CPU| | spec |
|---|---:|---|
| noisy shifted (8 frames, incl. 60 px drift) | **0.0001 px** | <= 0.05 px |
| noise-free exact-translate (8 frames, even-integer shifts incl. 60 px) | **0.000002 px** | <= 0.05 px |

Estimates table (noisy set, superpixel units):

| frame | truth (px) | CPU dx/dy | GPU dx/dy | \|delta\| |
|---|---:|---:|---:|---:|
| 1 | (-6.622, 1.948) | -3.3304 / 0.9657 | -3.3303 / 0.9657 | 0.0000 |
| 2 | (-4.059, 1.649) | -2.0325 / 0.8217 | -2.0324 / 0.8217 | 0.0000 |
| 3 | (4.366, 0.743) | 2.1696 / 0.3573 | 2.1697 / 0.3573 | 0.0001 |
| 4 | (60.0, 0.0) | 29.9931 / -0.0157 | 29.9932 / -0.0157 | 0.0000 |
| 5 | (1.569, 2.014) | 0.7910 / 0.9964 | 0.7910 / 0.9964 | 0.0000 |
| 6 | (0.418, -1.834) | 0.2078 / -0.9252 | 0.2078 / -0.9252 | 0.0000 |
| 7 | (-7.714, 0.860) | -3.8435 / 0.4247 | -3.8435 / 0.4247 | 0.0000 |

## 3. Tests (`tests/test_firststep_gpu_registration.py`)

- Registration-estimate parity tolerance tightened **0.12 → 0.05 px** (measured 0.0001 — 500x margin).
- End-to-end stack parity stays on the 1e-5 relative gate (exact-translate frames + injected spikes; rejection-map clip flips = 0).
- Determinism: two CUDA runs sha256-identical pixel data (unchanged gate).
- Fallback-on-busy self-skip retained (module docstring / `skip_if_gpu_busy`).

## 4. Benchmark: registration phase (canary 30, 2 clean runs each)

| run | registration s | setup s | wall s | reg s/frame |
|---|---:|---:|---:|---:|
| CPU r1 | — | — | — | — |
| CPU r2 | — | — | — | — |
| CUDA r1 (hierarchical) | — | — | — | — |
| CUDA r2 (hierarchical) | — | — | — | — |

Baselines (PHASE4): CPU 0.898 s/frame; GPU single-scale 0.157 s/frame (5.7x faster). Target: GPU hierarchical still >= 3x faster than CPU; hierarchical stage adds < 0.05 s/frame.

## 5. Files

- `src/astrostack/gpu/registration_gpu.py` — hierarchical two-stage estimator (+~170 LOC), single-scale engine refactored into `_parabolic_refine` (fallback).
- `tests/test_firststep_gpu_registration.py` — tolerance 0.12 → 0.05 px, docstring.
- `reports/perf_cpu_gpu/probe_phase5_parity.py` — parity probe (estimates table above).
- `reports/perf_cpu_gpu/bench_phase5_gpu_hier.py` — canary-30 bench runner (results JSON at `canary30_out_phase5/phase5_results.json`).
- This file.
