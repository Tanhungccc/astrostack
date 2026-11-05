# Sentinel Probe — sigma-clip batch-local clipping (CUDA vs CPU reference)

Date: 2026-11-06 · Probe: `probe_batch_clip.py` (this dir) · Raw data: `probe_results.json`
Runtime: `PYTHONPATH=src py -3.13` · GPU: RTX 5060 Laptop (idle, verified before run)

## 1. Suspected bug under test

`CudaBackend.add_robust_batch` (`src/astrostack/backends.py:673-707`), reached via
`TileStacker.run` for `--combine sigma-clip` on CUDA (`src/astrostack/pipeline.py:255-290`),
clips each ≤8-frame batch against **batch-local** per-pixel median/MAD in a **single pass**.
The CPU reference (`backends.py:324-363` + `pipeline.py:292-314`) re-streams **all** frames
per pass against **global** per-pixel moments (mean/std), `sigma_iterations+1` passes.
This is the DEFAULT CUDA sigma-clip path (`record_rejection=False`, cli.py defaults
`sigma-low=3.0, sigma-high=3.0, sigma-iterations=3`).

Setup: 64 frames, 256×256 float32, sky μ=1000 ADU, σ=20 ADU, seed 42.
Trail: 100 px × 2 px = 200 px, amplitude A, injected into frame 7 (first batch).
σ_final = σ/√64 = 2.5 ADU. CUDA `recommended_batch_size` = 8 (measured).

## 2. Results (measured; CUDA row = actual CudaBackend, verified bit-identical to the numpy batch emulation, max|Δ|=0.0)

### 2.1 Residual trail amplitude at trail pixels, in σ_final units (0 = perfect rejection)

| Case   | full-leak theory (A/8σ_final) | CPU global-moment | CUDA batch (batch=8) | CUDA leak vs clean baseline | CPU leak vs clean baseline |
|--------|------------------------------:|------------------:|---------------------:|----------------------------:|---------------------------:|
| clean  | —                             | 0.079             | 0.100                | —                           | —                          |
| A=4σ   | 0.500                         | 0.127             | 0.238                | **+0.138**                  | +0.048                     |
| A=6σ   | 0.750                         | 0.063             | 0.135                | **+0.034**                  | ≈0 (−0.016)                |
| A=20σ  | 2.500                         | 0.061             | 0.087                | ≈0 (−0.014)                 | ≈0 (−0.018)                |
| A=100σ | 12.500                        | 0.061             | 0.087                | ≈0 (−0.014)                 | ≈0 (−0.018)                |

Implied outlier keep-rate at trail pixels (from baseline-corrected leak, ±~0.20 due to
200-px residual noise): CUDA A=4σ ≈ 0.28, A=6σ ≈ 0.05, A≥20σ = 0.
CPU: A=4σ ≈ 0.10, others 0.

### 2.2 Rejection statistics on clean pixels

| Metric                          | CPU global-moment | CUDA batch (=emul8) | Gaussian known-moments ±3σ |
|---------------------------------|------------------:|--------------------:|---------------------------:|
| false-rejection per sample      | 0.2245 %          | **3.4215 %**        | 0.26998 %                  |
| clean pixels losing ≥1 sample   | 12.9 %            | **83.8 %**          | —                          |
| mean accepted of 64             | 63.85             | 61.92               | 63.83                      |

### 2.3 Cross-path agreement

- max|Δstack| CUDA vs CPU reference: **5.12 ADU = 2.05 σ_final** (all cases; noise-level per-pixel disagreement from different clip decisions, not trail leakage).
- max|Δstack| CUDA vs numpy batch emulation: **0.0 exactly** (CuPy math matches the emulation bit-for-bit → the emulation is a faithful proxy).
- Probe replication of `TileStacker.run` CPU branch vs direct primitive calls: 0.0.

### 2.4 Batch-size degeneracy (edge case, CPU-emulated — same math as CUDA)

`recommended_batch_size` = `max(1, min(8, min(free/6, 192 MB)/frame_bytes))` can hit ≤2 for
large tiles / low free VRAM. At **batch=2**: median = mean of the two samples,
window = ±2.22·|x1−x2| vs max deviation 0.5·|x1−x2| → **nothing can ever be rejected**.
Measured: A=100σ case → zero rejections, full leak **31.18 ADU = 12.5 σ_final**
(theory 31.25 ADU, 0.2% agreement). batch=1 degenerates to a plain mean.

## 3. Theory cross-check

| # | Theory item | Prediction | Measured | Verdict |
|---|-------------|-----------:|---------:|---------|
| T1 | Full-leak residual A/(8σ) σ_final | 0.5 / 0.75 / 2.5 / 12.5 | observed only via batch=2 degeneracy: 12.48 σ_final for A=100σ | PASS (0.2%) |
| T2 | MAD inflation, 8-sample batch with one A-outlier, *independence* approx (order-stat integral, E[(X⁽⁴⁾+X⁽⁵⁾)/2] of 7 half-normals = 0.818σ → scale 1.213σ) | 1.213σ | exact-procedure MC (4M draws): **1.071σ** | **FLAG >20%** — independence approximation breaks because deviations are measured from the *sample* median (dependent order stats). Integral validated itself against MC for the independent case (0.7021 vs 0.7019) |
| T3 | Exact-procedure MAD/scale, clean batch=8 (MC) | 0.887σ ± 0.366σ | used below | reference |
| T4 | Batch-path false rejection (MC: P(\|x−median₈\| > 3·1.4826·MAD₈)) | **3.424 %** | **3.4215 %** | PASS (0.1%) — vs *ideal* ±3σ theory it is **12.7× higher** (FLAG): the noisy 8-sample MAD (SD 37%) puts many pixels at effective thresholds ≪3σ |
| T5 | CPU global-path false rejection vs known-moments ±3σ | 0.26998 % | 0.2245 % | PASS (17% low, within 20%: window re-estimated from clipped samples deflates it) |
| T6 | Outlier keep-rate A=4σ (MC) | 0.347 | 0.28 ± 0.20 (200 px) | consistent within sampling error |
| T7 | Outlier keep-rate A=6σ (MC) | 0.072 | 0.05 ± 0.10 | consistent |
| T8 | Outlier keep-rate A≥20σ (MC) | 0 | 0 | PASS |

## 4. Verdict — is the batch-clip bug material?

**Partially confirmed; severity is configuration-dependent, not outright P0 at defaults:**

1. **Trail rejection at batch=8 works for A ≥ 6σ** (leak ≤ 0.03 σ_final, i.e. ≤ 0.08 ADU on a
   2.5 ADU noise floor). A 4σ trail leaks ~28–35% of its pixels → residual ~0.14 σ_final
   (~3× the CPU path's 0.05) — measurable in principle, sub-noise per pixel in practice.
2. **The material, always-on divergence is false-rejection inflation**: the CUDA path rejects
   3.42% of good samples (12.7× the Gaussian expectation), 84% of pixels lose ≥1 sample,
   and outputs diverge from the CPU path by up to 5.1 ADU (2.05 σ_final) per pixel. Cost:
   ~1.7% SNR vs optimal mean, and **CPU and CUDA sigma-clip outputs are not interchangeable**.
3. **Real P0-candidate at small batches**: if VRAM pressure forces batch ≤ 2 (large mosaics,
   low free VRAM — `recommended_batch_size` line backends.py:626-634), sigma-clipping on CUDA
   silently disables rejection entirely; a 100σ satellite trail passes through at 12.5 σ_final.
4. Mismatch flags (>20%): T2 (independence approximation vs exact procedure — analysis-tool
   caveat, not a code bug) and T4-vs-ideal (batch FR is 12.7× the textbook expectation —
   inherent to estimating MAD from 8 samples).

Probe scripts: `probe_batch_clip.py`, `debug_one_pixel.py`, `check_unused_imports.py` (this dir).
GPU was verified idle (nvidia-smi, no compute processes) before the CUDA run; no other GPU
work ran concurrently.

## 5. Post-fix re-measurement (Step 1 P0 fix applied, 2026-11-06)

Fix: `CudaBackend.add_robust_batch` (batch-local median/MAD, single pass,
ignored `--sigma-iterations`) DELETED together with the `TileStacker.run`
CUDA shortcut. CUDA sigma-clip now runs the CPU reference iterative
global-moment loop (`add_moment_batch` + `finish_moments`,
`sigma_iterations+1` passes) — see `tests/test_sigma_clip_global_parity.py`.
Raw numbers: `probe_results.json` (before: `probe_results_before_fix.json`).

| Metric (64 frames, batch=8) | CPU ref | CUDA before | CUDA after |
|---|---:|---:|---:|
| False rejection, clean samples | 0.2245 % | 3.4215 % (12.7x theory) | **0.2245 % (= CPU)** |
| Trail leak vs clean baseline, A=4σ | +0.048 σ_final | +0.138 | **+0.048 (= CPU)** |
| Trail leak, A=6σ | −0.016 | +0.034 | **−0.016 (= CPU)** |
| Trail leak, A≥20σ | ≈0 | ≈0 | **≈0 (= CPU)** |
| max\|Δstack\| vs CPU | — | 5.12 ADU (2.05 σ_final) | **0.0 ADU (this scenario)** |
| batch=2 degeneracy (100σ leak) | — | 12.5 σ_final | **gone** (path deleted) |

Parity tolerance (honest, S4-1): this scenario measured bit-identical; in
general pinned-batch runs are bitwise run-to-run on one device, CPU-vs-CUDA
≥ 99.999 % of pixels within ±1e-5 relative, clip flips < 1e-5 (encoded in
`test_sigma_clip_global_parity.py`; `ASTROSTACK_CUDA_BATCH` pins the batch).
Full suite after fix: 764 passed / 2 skipped / 0 failed.
