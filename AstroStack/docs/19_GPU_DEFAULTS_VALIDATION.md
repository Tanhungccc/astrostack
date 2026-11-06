# 19 — GPU Defaults Validation (Slice 7)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB (0 % util / ~7.9 GB free at GPU-run start; strictly sequential GPU runs, no concurrent GPU processes).
Data: real Seestar 4K frames — `reports/acceptance_825/canary_work/frames30` (30 × `Light_NGC 7293_...fit`, 3840×2160 uint16, BAYERPAT=GRBG). Same canary set as `reports/perf_cpu_gpu/PHASE2_RESULTS.md`.

## 1. What `--device auto` currently selects

- CLI default for `stack` is `--device auto` (`src/astrostack/cli.py`), passed verbatim to `fits_stack.stack_fits`.
- `auto` resolves in `stack_fits` via `astrostack.device.detect_device()` (`src/astrostack/fits_stack.py`): `cuda` when `astrostack.gpu.gpu_available()` is true (CuPy import + kernel probe pass), else `cpu`. On this machine `auto` → `cuda` (RTX 5060, ~7.0 GB free).
- Fallback: only when the *explicit* device was `auto` and `create_backend("cuda")` raises `BackendError`, the stack continues on CPU with a notice. `--device cuda` never silently falls back.
- Pool-cap interplay: `gpu._try_import()` applies its 512 MiB default cap only when the pool is unlimited or smaller, so the `CudaBackend`-tuned larger cap survives the first late GPU touch (Phase 2 fix). Adaptive policy (`adaptive_backend`) only routes individual small ops (<4M elements) to CPU; with 4K frames the registration/stack paths stay on the chosen device.

## 2. Commands (exact)

```bash
# CPU
PYTHONPATH=src py -3.13 -m astrostack.cli stack "reports/acceptance_825/canary_work/frames30" \
  "reports/acceptance_825/validation_slice7/cpu_out/master.fits" \
  --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cpu
# GPU
PYTHONPATH=src py -3.13 -m astrostack.cli stack "reports/acceptance_825/canary_work/frames30" \
  "reports/acceptance_825/validation_slice7/gpu_out/master.fits" \
  --register-grbg --registration-model translation --overwrite --tile-mb 64 --device cuda
# Render (both masters, identical params)
PYTHONPATH=src py -3.13 -I scripts/render_master.py <master.fits> <out.png> --stretch mtf --subtract-bg 100
```

Sequential order: CPU run first, then GPU run; `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv` confirmed `0 %, 0 MiB` immediately before the GPU run. No registration-cache hits (`--overwrite`, fresh output dirs). No GPU fallback occurred (`phase` telemetry device=`cuda`, no "falling back" lines).

## 3. Wall times

| device | registration phase s | s/frame | stack wall s (dispatch→done) | total wall s (process) |
|---|---:|---:|---:|---:|
| CPU | 31.29 | 1.043 | 49.98 | 87.6 |
| GPU (cuda) | 4.83 | 0.161 | 27.95 | 39.9 |
| Speedup | 6.5× | — | 1.79× | 2.2× |

Registration phase from `phase_registration_s` in `<out_dir>/.astrostack-telemetry.jsonl`; stack wall from `done.elapsed_s`; total wall = process real time (bash `time`). GPU registration matches the Phase 2 fix envelope (4.70–4.78 s); CPU registration is a bit slower than the Phase 2 CPU repeats (27.3–27.6 s) but consistent with the same code path under ambient load.

## 4. Parity — CPU vs GPU masters

Metrics on float32 stacks `(3, 3840, 2160)` (both `NSTACK=30`, `STACKMTH=MEAN`):

- max |Δ| = **1949.7** ADU (at a bright star-core edge, channel 1); mean |Δ| = 3.58 ADU.
- 98.1 % of pixels differ by >0.1 ADU, 81.3 % by >1 ADU; background-corner mean |Δ| = 4.76 ADU.
- No NaNs in either output. Per-channel means agree to ~0.09 ADU (1190.89/1202.22/1211.93 CPU vs 1190.80/1202.12/1211.83 GPU).

This is **not** float32-rounding parity: the difference is systematic and driven by the registration estimator.

### Registration determinants differ
- CPU path: `estimate_translation_hierarchical` (`cfa.py`) — coarse 1/4-scale guide + full-resolution surface with windowed peak (±8 px) + DFT-upsampled refinement (order 32). Method `PHASE_HIER`.
- GPU fast path: `phase_translation_batch` (`gpu/registration_gpu.py`) — single-scale phase correlation on the (identical) green-superpixel luminance with **parabolic** peak refinement. Method `PHASE`.
- Per-frame estimates differ by up to 0.0808 superpixel px (≈0.16 full-res px); mean |Δdx|=|Δdy|=0.036 px. All 30 frames agree in direction/magnitude (max |Δ| on a 50 px drift ≈ 0.07 px), so the GPU result is *valid*, but not identical: the subpixel warp differences propagate through resampling into every pixel of the stacked master.

Each stack is individually sound (aligned, no NaNs, near-identical channel balance). The GPU single-scale+parabolic estimator is simply coarser than the CPU hierarchical DFT-upsampled one, and the difference is visible in pixel comparison.

## 5. Decision

**No default-device change.** Per the plan's rule — *if any parity concern exists, do NOT change defaults* — `--device auto` remains the default and the code is untouched. Findings:

- The default already is GPU-when-correct-path: `auto` selects `cuda` whenever a usable GPU is present and falls back to CPU only on backend-init failure, which matches the intended behavior ("GPU default when present").
- Parity tolerance is not met (max|Δ| ≈ 1950 ADU vs float32 rounding, registration determinants differ), so flipping the documented default to a hard `cuda` is not warranted and would also lose the safe fallback semantics.
- Recommendation (documented, not implemented here): to make GPU output meet CPU parity, port the hierarchical+w windowed DFT-upsampled peak refinement to the GPU path (`gpu/registration_gpu.py` `_correlate_translations`), i.e. reuse the coarse-guide + full-res surface + refined peak on device, keeping the batched cuFFT cost. Until then, GPU defaulting remains a speed/approximation tradeoff the user can opt into explicitly with `--device cuda`.

## 6. Artifacts

- `reports/acceptance_825/validation_slice7/cpu_out/master.fits`, `gpu_out/master.fits` (masters)
- `reports/acceptance_825/validation_slice7/cpu_master_render.png`, `gpu_master_render.png` (MTF + sRGB renders, `--subtract-bg 100`)
- `reports/acceptance_825/validation_slice7/contact_sheet_cpu_vs_gpu.png` (one-page side-by-side, CPU left / GPU right, for the eye gate)
- `reports/acceptance_825/validation_slice7/{cpu,gpu}_run.log`, `{cpu,gpu}_time.log`, per-output `.astrostack-telemetry.jsonl` + `.registration.json` caches
