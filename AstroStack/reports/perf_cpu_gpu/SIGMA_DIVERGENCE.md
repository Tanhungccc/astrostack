# Sigma-clip clip-decision divergence — CPU vs CUDA (P0 follow-up)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · GPU: RTX 5060 Laptop
(strictly sequential; CUDA stages self-skip while the GPU is foreign-busy).

## 1. Reported anomaly

Phase 4 (`PHASE4_GPU_REG_DEFAULT.md`) flagged a sigma-clip *decision*
divergence on noisy end-to-end frames at a tight `sigma=1.6`: CPU ~582
rejected samples vs CUDA ~1. The P0 fix already made CUDA run the exact CPU
reference iterative global-moment loop (`add_moment_batch` +
`finish_moments`), so the residual divergence was hypothesised to come from
the moment aggregation (float64 deterministic vs reduction order), an
asymmetric-window/σ definition difference, a per-batch `count>=3` gate, or
a genuine GPU moment-path bug.

## 2. What the moment-stage probe shows (minimal synthetic, spike-injected)

`probe_sigma_divergence.py` stage 1 runs the production `TileStacker`
sigma-clip loop on both backends over 12×32×32 Gaussian frames (sky 1000,
noise 20, seeded) with injected trails / hot pixels / moderate outliers, at
σ ∈ {1.0, 1.6, 3.0}, `sigma_iterations=3`, batch pinned to 8.

| σ | CPU rejected | CUDA rejected | flip pixels | pass-wise rejected (CPU = CUDA) |
|---:|---:|---:|---:|---|
| 1.0 | 9146 | 9146 | 0 | [3816, 7124, 9146] |
| 1.6 | 3095 | 3095 | 0 | [1362, 2411, 3095] |
| 3.0 | 99 | 99 | 0 | [99, 99, 99] |

- Per-pass center/spread max |delta| CPU vs CUDA = 0.0 (exact) on every
  pass; final stacks bitwise identical (max|delta| = 0.0).
- First divergent pixel: none. Conclusion: **the streaming moment loop and
  the clip-decision rule are bit-exact between the backends** on noisy
  spike-injected frames — the 3-order-of-magnitude divergence is not a
  moment-loop defect. The hypotheses (1) aggregation order, (2) window/σ
  definition, (3) count-gate application, (4) per-batch bug all test
  negative; the ring `count>=3` gate applies to global per-pixel counts on
  both paths.
- Exact-math audit (backends.py): CPU `add_moment_frame` vs CUDA
  `add_moment_batch` agree on finite-only accumulation, the asymmetric
  `center ± sigma_low/sigma_high*spread` window, `~can_clip` keep rule,
  float64 sums of the float32 values, population-variance spread
  (`E[x²]−E[x]²`, sqrt, clamped ≥0), `count>=3` NaN gate, and float32
  narrowing of center/spread between passes. The only asymmetry is the CUDA
  `_clamp_nonnegative` on totals (a non-negativity guard; it does not fire
  on sky-dominated frames and cannot flip decisions at these scales).

## 3. Real 30-frame canary (σ=1.6 vs σ=3.0)

`probe_sigma_e2e_canary.py` runs the full CLI stack command on the real
Seestar canary (`reports/acceptance_825/canary_work/frames30`, 30 ×
3840×2160, translation registration, GRBG) on both devices at σ=1.6 and
σ=3.0, with `--rejection-map` so per-sample decisions are recorded raw.

### CPU (measured; CUDA column TBD when GPU is idle)

| σ | CPU rejected samples | per-frame range | CUDA rejected | clip flips |
|---:|---:|---:|---:|---|
| 1.6 | 154 326 039 (62.0 %) | 4.79–5.53 M | TBD | TBD |
| 3.0 | 2 040 742 (0.82 %) | 27.1–130.1 k | TBD | TBD |

The loose-window regime (σ=1.6) rejects the majority of samples — the
reported "582" cannot be a full-frame count and must have come from a
tile/aggregate of a different measurement; the full-frame flip count is the
ground truth reported here.

## 4. Root cause

**(fill after CUDA run: flip locations, border vs interior, NaN share)**

## 5. Parity verdict and regression

- Regression test added: `test_sigma_clip_global_parity.py::test_tight_sigma_spike_injected_clip_decisions_match_cpu_cuda`
  (parametrized σ=1.0/1.6/3.0, spike-injected fixture incl. NaN/inf)
  asserts per-pixel clip decisions are identical (0 flips) on CPU and CUDA
  and the stacks agree within the honest tolerance; GPU-busy self-skip.
- Probe set (stage 1): 0 flip difference at σ ∈ {1.0, 1.6, 3.0}.
- Real canary at σ=1.6: flip count TBD (measured, not assumed).

## 6. Remaining risks

- Real-data flips driven by upstream device-specific input deltas
  (registration phase-correlation ≤0.046 px + GPU `map_coordinates` cubic
  vs CPU `cv2.INTER_CUBIC`) cannot be fixed inside the moment loop; they
  affect only marginal samples at tight σ (output parity held at 1e-5
  relative during phase 4).
- `_clamp_nonnegative` asymmetry remains (CUDA-only); harmless today.
