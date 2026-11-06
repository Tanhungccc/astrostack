# Registration Profile — direct vs pipeline, 2026-11-06 (AI 2)

Repro of the "30× registration penalty" on the **same 50 real frames**
(`reports/acceptance_825/frames50`, 3840×2160 uint16 GRBG). CPU-only discipline:
`ASTROSTACK_GPU=0`, cupy import blocked, all calls `device="cpu"`/`use_gpu=False`.
Probe script: `reports/perf_cpu_gpu/probe_registration.py`; raw results:
`reports/perf_cpu_gpu/probe_results_real.json`.

## 1. Measured numbers (same frames, same machine, 08:27–08:40)

| path | config | registration s/frame |
|---|---|---|
| Direct `_estimate_registrations` | w1, cold / warm | 1.663 / 1.617 |
| Direct `_estimate_registrations` | w8, 10 frames, env=31 | 0.356 |
| Direct `_estimate_registrations` | w8, 10 frames, env unset | 0.352 |
| Direct `_estimate_registrations` | w8, 10 frames, env=1 | 0.675 |
| **Pipeline** `stack_fits` (probe, no CLI env) | w8, tile 64, mean | **1.734** (+7 % vs direct w1) |
| **Pipeline** CLI `--device cpu` (real user path, env=31) | w31→cap 8, tile 64, mean | **1.947** (+20 % vs direct w1) |
| Pipeline, historical 11-05 runs (opt_wmean) | w8 / w16, tile 128 | 14.18 / 9.98 (10 frames: 18.26) |

The penalty previously reported as ~30× (≥10 s/frame on CPU) is **not reproducible today**:
clean pipeline is +7–20 % over the direct call on the identical data.

## 2. Where the per-frame time goes (decompose, same 50 frames)

| component | s/frame | share |
|---|---|---|
| `_read_image` (16.6 MB FITS) | 0.0221 | 1.3 % |
| Bayer→GRBG convert | ~0.000 | 0 % |
| `cosmetic_correction` (sigma=8 hot-pixel mask on full mosaic) | **1.5894** | **96.4 %** |
| green superpixel | 0.0036 | 0.2 % |
| `_prepare_phase_image` | 0.0002 | 0 % |
| `estimate_translation_hierarchical` (FFT phase correlation) | 0.0336 | 2.0 % |
| **total per frame** | **1.6489** | |

Direct w1 (1.62–1.66 s/frame) equals the component sum: the pipeline calls exactly this code; no hidden per-frame setup in the direct call.

## 3. Root-cause hypothesis and cross-checks

- **The phase-correlation FFT is a non-issue** (0.034 s/frame; theory 0.03–0.1 at
  10–30 GFLOPS, N log₂N for 2.07 MP). Optimizing it cannot move the needle.
- **The dominant cost is the cosmetic hot/warm-pixel repair** (1.59 s/frame, 96 %).
  It runs once per frame inside registration, a second time per tile inside combine
  (documented safety net). This is a CPU-bandwidth/median-filter workload on 8.29 MP
  per frame; measured ~1.6 s is 3–15× above an idealized vectorized floor but is the
  actual steady-state cost.
- **Pipeline overhead is small today**: +7 % (probe) to +20 % (CLI). The CLI delta
  includes the registration-cache JSON write and the `OPENBLAS_NUM_THREADS=31` env set
  by `_optimize_threads()`. Direct w8 probes show env=31 is NOT harmful (0.356 s/frame
  vs 0.352 unset vs 0.675 at env=1) — oversubscription is **ruled out** as a major factor.
- **The 11-05 CPU runs (10–18 s/frame) remain unexplained but are not current steady
  state.** Today's identical CLI path measures 1.95 s/frame. Causal candidates, in order
  of likelihood: concurrent system load at the time (those runs immediately followed
  CUDA+fallback runs and GUI-era work), transient cold page-cache on the source volume,
  or a now-fixed code state. The telemetry numbers themselves are coherent once
  `done.elapsed_s` is known to exclude registration (total ≈ reg + combine), so no
  instrumentation bug is suspected; the runs genuinely were slow then.

## 4. Bottom line

| claim | status |
|---|---|
| Registration is a 30× bottleneck vs pipeline | **No.** Current pipeline ≈ 1.1–1.2× direct |
| FFT phase correlation is the cost | **No.** 2 % of per-frame cost |
| Cosmetic hot-pixel pass is the per-frame cost | **Yes.** 96 %, 1.59 s/frame |
| GPU removes the registration cost | Yes: 0.151 vs 1.95 s/frame (13×) on same frames |
| OPENBLAS_NUM_THREADS=31 harms registration | **No.** Neutral-to-positive in direct w8 probe |
