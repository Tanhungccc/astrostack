# Phase 4 — GPU registration wiring + default-path parity (Implementation Agent C)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB (0 % util / ~7.9 GB free at each run start; strictly sequential GPU runs — the bench aborts when nvidia-smi reports foreign compute apps or util >= 5 %).
Data: real Seestar frames — `reports/acceptance_825/canary_work/frames30` (canary 30), command shape identical to PHASE2/3:
`astrostack cli stack <frames30> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cuda|cpu`.

## 1. What was verified (wiring audit)

The GPU registration fast path (`fits_stack._estimate_registrations`, `use_gpu=True`)
is reached whenever the resolved backend is `CudaBackend` — i.e. for
`--device cuda` **and** `--device auto` with a usable GPU (CLI default `auto`).
No extra flag gates it. Conditions:

- model must be `translation` (GPU phase-correlation path; `similarity` has no
  GPU twin and runs on CPU by design — no silent skip, it is a different estimator);
- `>= 2 MP` frames (explicit perf gate; small frames stay on CPU silently — by
  design, documented in code).
- GPU absence: `BackendError` from `create_backend("cuda")` → `auto` prints a
  notice and continues on CPU; explicit `--device cuda` **raises** (never
  silently falls back — matches the CLI help contract).
- GPU errors/busy during registration: caught, one stderr notice ("GPU phase
  registration failed … falling back to CPU registration"), CPU path proceeds.
  Batch sizing adapts to low VRAM (`registration_batch_size` → 1) instead of
  silently skipping the GPU. No silent fallback exists on GPU-present runs;
  the earlier OOM→fallback incident (`canary_cpu2_stderr.log`) was surfaced.
- **No code change was required** — the wiring already satisfied every combo;
  the deliverables are the parity gate suite below and the measured numbers.

## 2. Benchmark: registration phase and end-to-end wall (2 clean runs each)

| run | registration s | setup s | wall s | reg s/frame |
|---|---:|---:|---:|---:|
| CPU r1 | 27.105 | 2.272 | 38.007 | 0.904 |
| CPU r2 | 26.718 | 2.313 | 38.367 | 0.891 |
| CUDA r1 | 4.672 | 2.544 | 25.758 | 0.156 |
| CUDA r2 | 4.754 | 2.538 | 26.061 | 0.158 |

- Registration phase: **GPU 4.67–4.75 s vs CPU 26.7–27.1 s → 5.7× faster**
  (0.157 vs 0.898 s/frame). No fallbacks; telemetry `device=cuda` on GPU runs,
  `vram_free_mb=7041`.
- End-to-end wall: 25.8–26.1 s (GPU) vs 38.0–38.4 s (CPU) → **−32 % wall**.

## 3. Parity gates (new suite: `tests/test_firststep_gpu_registration.py`, 4 tests)

| gate | measured | spec |
|---|---|---|
| Registration estimates CPU vs CUDA (synthetic shifted frames, noisy, 8 frames) | worst \|delta\| **0.046 px** | <= 0.12 px |
| E2E stack CPU vs CUDA (sigma-clip + rejection maps, exact-translate frames with crafted even-integer shifts incl. 60 px drift; spikes injected so rejections occur) | max \|delta\| **6.8e-3 absolute**; 0 pixels outside 1e-5 relative; **0/0 clip-decision flips** | <= 1e-5 relative, clip-flip 0 |
| Determinism: two CUDA runs | pixel data **sha256-identical** | identical sha256 |
| Fallback: `detect_device` probe reports no GPU (device="auto") | stack succeeds on CPU; output **bit-identical** to explicit `--device cpu` run | succeeds, same output |

Method notes (honesty):

- The 1e-5 relative output gate is only meaningful when both stacks use
  bit-near-identical warp maps: noisy frames fail it by construction (subpixel
  estimate deltas <= 0.046 px mix different per-frame noise realizations →
  ~1e-2 deltas). The e2e suite therefore pins **noise-free exact-translate
  frames + engineered even-integer shifts** (estimators agree to
  <= 3.7e-6 px) — differences then reflect only float reduction order (CPU vs
  GPU summation), and the measured max absolute delta 6.8e-3 sits far inside
  the 1e-5 relative gate.
- At default sigma=3 the injected spikes are the only rejected samples; the
  clip-flip 0 gate is exercised (spikes rejected identically on both sides).
- A tight sigma=1.6 probe exposed a *sigma-clip decision* divergence (CPU 582
  vs GPU 1 rejected samples) — that is a moment-stage parity matter, not
  registration wiring, and is out of this phase's scope (tracked for
  `test_sigma_clip_global_parity.py` owners; outputs still agreed to 1e-5
  relative there).

## 4. Artifacts

- `tests/test_firststep_gpu_registration.py` — the 4 gates (GPU sections
  self-skip on busy GPU via nvidia-smi, excluding the caller's own PID).
- `reports/perf_cpu_gpu/bench_phase4_gpu_reg.py` — reproducible bench runner;
  results JSON at `reports/perf_cpu_gpu/canary30_out_phase4/phase4_results.json`.
- `reports/perf_cpu_gpu/probe_phase4_parity.py` — measurement probe used to
  ground the gates before they were written.
