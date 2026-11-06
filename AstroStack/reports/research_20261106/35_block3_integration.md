# 35 — Block 3: Robust Integration & Rejection — implementable core spec, fused kernel design, simplification

Date: 2026-11-07 · Scope: the combine/reject stage of AstroStack (the decisive block).
Reads: digests `11_stacking_theory.md`, `02_siril_algorithms.md` §3, `06_dss_algorithms.md`, `05_perf_rtx5060.md`, `29_cuda_cpp_research.md` (T2), `18_risk_predictions.md`; sources cited `file:line` at time of reading.
Claim provenance: **[L]** = repo code/measurement, **[D]** = research digest, **[T]** = derived arithmetic here.

---

## 1. Verdict summary

1. The rejection core is already Siril-exact on the host (`fits_stack.py`) and moment-streaming on both backends (`backends.py`). The missing 10×-class lever is **fusing the per-tile-per-frame cubic warp with the reject+accumulate step on device** (digest 29 candidate (iii), digest 05 R3): today every warped tile round-trips device↔host and the combine re-reads it (`backends.py:882` `cp.asnumpy`, `fits_stack.py:2728-2786` CPU `cv2.remap`).
2. **Keep float64 accumulation in both passes.** float32+Kahan pass-1 is numerically tolerable but systematically breaks the mask-identical parity gate (§4.4 quantifies ~1e-5 mask-flip fraction); float64 costs only ~0.2 ms/frame-tile at the RTX 5060's 1/64 DP rate — overlappable with the memory-bound gather.
3. **Simplification**: 3 defaults for Seestar N=30..825 (winsorized σ3/3, GESD N≥50, linear-fit), all 10 modes stay selectable; per-pixel medians/scales for N≤16 become fixed sorting networks (LÕI-exact), histogram order statistics are allowed only for threshold-setting statistics (GHÉP) at large N with tiered parity (§5).

---

## 2. Current-state map (grounded)

| Component | Where | Semantics |
|---|---|---|
| Two-pass streaming sigma-clip | `backends.py:325-345` (`add_moment_frame`), `backends.py:695-751` (`add_moment_batch`), `backends.py:1139-1170` (`finish_moments`), orchestrator `fits_stack.py:1310-1420` (`_SigmaClipRejectionTileCombiner`) | pass-1 moments (no clip) → mean/spread float64 → pass-2 clip vs **global** per-pixel center/spread (asymmetric σlo/σhi), count≥3 gate, moments narrowed to float32 between passes |
| Winsorized sigma (Siril WINSORIZED) | `backends.py:99-162` (`_winsorized_sigma_stack`, xp-agnostic), buffered host mirror `fits_stack.py:1423-1500+` | exact Siril iterate (§3.2), WITMAX=1000 cap, remaining≥5 guard, count≥3 final |
| Siril exact rejection family | `fits_stack.py:628+` (MAD/sigma), `:718-772` (median-sigma, replace-not-discard, cap 1000), `:775-820` (percentile, fractions of median, validated to [0,1]), `:823-943` (GESD, per-column loop) | per-tile buffered cube `(N, P)`, NaN plays Siril's zero-sample role; MAD applies **no** 1.4826 in the stacking path (`fits_stack.py:650-653`) |
| Linear-fit rejection | `fits_stack.py:481-540` (`_linear_fit_rejection_with_mask`), combiner `:543-598` | per-pixel OLS vs frame index, σ = **RMS** residual (Siril uses mean-abs residual — documented divergence, keep) |
| opt_wmean (PCD-weighted winsorized) | `fits_stack.py:1167-1307` (`_OptWMeanTileCombiner`), Numba fused `algorithms/fast_kernels.py:293-359` (`_fused_rejection_stats_kernel`) | median + 1.4826·MAD scale, kappa-clip (winsorize), σ² = rn² + gain·max(level+bias,0), w = 1/σ², weighted mean float64 |
| Weighted sigma-clip | `backends.py:185-292` (CPU ref + GPU sort-with-inf), combiner `fits_stack.py:1067-1164` | median + 1.4826·MAD acceptance, weighted survivor mean, zero-weight fallback |
| GPU device median | `backends.py:252-258` (weighted_sigma_clip GPU), `backends.py:1259-1265` (median) | NaN→+inf sentinel, in-place axis-0 sort, gather `(c-1)//2` and `c//2` order statistics |
| Warp stage (the fusion target) | CPU `fits_stack.py:2698-2786` (`cv2.remap` INTER_CUBIC, numerator/finite-weight two-pass for saturation), GPU `backends.py:840-884` (`remap_rgb`: 12 `map_coordinates(order=3)` launches, **downloads the warped batch** at `:882`), fused prep `backends.py:886-1091` (`fused_grbg_batch`) | H2-1: fused prep path is order=1 bilinear (digest 05 §1); `remap_rgb` is order=3 |
| Determinism knobs | `backends.py:627-656` (`recommended_batch_size`, `ASTROSTACK_CUDA_BATCH` pin), grid freeze + batch pin contracts in digest 05 §4.5/§5, R07/R13 | batch = float64 summation grouping; unpinned = ~1e-13 rel drift |

---

## 3. Sub-algorithm stack with exact math

### 3.1 Per-pixel accumulation strategies — choose (a) + (b), reject (c)

**(a) Two-pass moments (streaming default).** Per pixel: `S=Σv`, `Q=Σv²`, `C=Σ1` (finite only); `mean=S/C`, `var=max(Q/C−mean²,0)`, `spread=√var`, gate `C≥3` (`backends.py:347-364`). Pass-2 clips `v∈[mean−klo·spread, mean+khi·spread]` and re-accumulates. O(N) streaming, out-of-core friendly, works on any N; non-robust σ (one CR inflates SD → hence robust variants). Cancellation in `Q−mean²` is harmless at float64 for our regime: relative var error ≈ 1e-16·(μ/σ)² ≤ 1e-8 for σ/μ ≥ 1e-4 (sky/ADU data) **[T]**.

**(b) Sort-based exact (robust statistics).** NaN→+inf sentinel column sort per tile (`backends.py:252-258`); median = mean of order stats `(c−1)//2`, `c//2` (even-N convention, same as DSS `MBP_MEDIAN` digest 06 §2). Exact, device-resident, proven (cosmetic GPU 0.0565 s/frame digest 05 §1). Cost O(N log N)/pixel — the price of robustness; fine for N≤~64 tiles; for N=825 use histogram/radix select (GHÉP, §5).

**(c) Streaming Welford — rejected.** `δ=v−mean; mean+=δ/n; M2+=δ(v−mean)` is order-dependent, incompatible with the existing `(sum, sumsq, count)` accumulator contract shared by CPU/GPU/host combiners (R08 requires one estimator spec across devices), and buys nothing at float64 (cancellation already negligible). Digest 11 §6 prescribes float64 + compensated/chunk-fixed sums, not Welford.

### 3.2 Winsorized iterate (exact; Siril WINSORIZED, `rejection_float.c:241-277`)

Implemented verbatim in `backends.py:99-162`:

```
center      = nanmedian(stack)                          # per pixel, recomputed each outer pass
sigma       = nanstd(stack, ddof=1, dtype=float64)
repeat ≤1000 times, until |σ_new − σ| ≤ 5e-4·σ:          # WITMAX=1000, conv 5e-4
    winsorized = clip(stack_copy, center − 1.5σ, center + 1.5σ)
    σ_new      = 1.134 · nanstd(winsorized, ddof=1, dtype=float64)
outer reject loop (while changed && N>3):
    reject finite v outside center ± (k_lo, k_hi)·σ, guard remaining_kept ≥ 5
combined = nansum(float64) / count, valid where count ≥ 3
```

**The 1.134 constant is not magic — it is the exact Gaussian winsorized-variance correction at clip level z=1.5** **[T]**: for a standard normal winsorized at ±z, `E[Xw²] = (2Φ(z)−1) − 2zφ(z) + 2z²(1−Φ(z))`; at z=1.5: `0.86638 − 0.38855 + 0.30064 = 0.77847` → factor `1/0.77847 = 1.2846`, `√1.2846 = 1.1334 ≈ 1.134`. The trimmed-mean derivation in digest 11 §4.3 (`1/(1−2p−2p·z_p²)`, p=Φ(−2), z_p=2 → 1.294, √→1.138) lands on the same ≈1.134. **Keep the constant** (it matches Siril bit-for-bit); replace it with `1/√E[Xw²]` only if the internal 1.5 clip level ever changes. The digest-11 "exact winsorized variance" alternative is therefore already satisfied by 1.134 at z=1.5.

Guards: `enough_samples = count ≥ 3` (`backends.py:109`), `remaining ≥ 5` (Siril "N−r ≤ 4 stop rejecting", digest 02 §3), outer-loop bound = frame count + 1 with an explicit `BackendError` on non-stabilization (`backends.py:139-156`). Never remove these — they are the parity contract with `_WinsorizedBufferedCombiner` (`fits_stack.py:1423+`).

### 3.3 GESD (Rosner 1983 / Siril GESDT)

Critical value, Siril form (`fits_stack.py:826-837`, = Rosner form in digest 11 §4.1 with `size = n−i+1`):

```
λ_j = (size − 1) · t / (√size · √(size − 2 + t²)),  t = t_inv(1 − α/(2·size), size − 2)
```

(`scipy.stats.t.ppf` ≡ GSL `gsl_cdf_tdist_Pinv`). Iteration (`fits_stack.py:873-943`): compact NaN/zero samples; `max_outliers = floor(N·σlo)`; per step Grubbs stat `G = max|dev|/SD(sample, ddof=1)` on the remaining **sorted** active window, remove the extreme sample, record candidate while `G > λ`; `confirm_outliers` rejects candidates 1..k* (largest k* that passed); survivors → plain mean; all-kept-rejected falls back to the original-sample median. Params: `α = σhi` (default 0.05), outlier fraction = `σlo` (Siril 0.1; digest 11 recommends `min(⌈0.05N⌉, N//2)`). NIST accuracy n≥15 (normal approx n≥25) → **N≥50 gate is comfortably safe; N≥15 acceptable**. The current implementation is a per-column Python loop (`fits_stack.py:876`) — a GPU/vectorized variant must reproduce the sorted-window semantics (§5).

Small-N rule (digest 11 §4.2): N≤10 → GESD/any test has low power; use the noise model or winsorize rather than drop; N≤4 → the `N−r>4` guard blocks all rejection ⇒ plain mean (≈ median at tiny N).

### 3.4 Linear-fit rejection (AstroStack exact, `fits_stack.py:481-540`)

`x = arange(N)` centered (`x_c = x − mean(x)`); per pixel, iterative ≤5 (until mask stable, `np.array_equal`):
`ȳ = Σ_inl y/cnt`, `x̄ = Σ_inl x/cnt`, `slope = Σ(x_c·(y−ȳ)·inl)/max(Σ(x_c²·inl), 1e-12)`, `intercept = ȳ − slope·x̄`;
`sd = √(Σ_inl resid²/cnt) + 1e-12`; `inl &= |resid| < σ·sd`; `cnt≥2` per pixel to fit. Output = inlier mean; mask = finite non-inliers. Use case: dithered/normalized series where a pixel's value drifts monotonically with frame index (satellite trails, flexure). Divergence to document: Siril uses `σ = mean|resid|` (digest 02 §3, `rejection_float.c:278-318`); AstroStack uses RMS — keep RMS (established outputs), note in docs.

### 3.5 Weights

- **IVW** `w_i = 1/σ_i²` (BLUE; digest 11 §2.1) — per-pixel variance maps `w(x) = 1/σ²(x)`.
- **PCD model** (digest 11 §3): `σ²(x) = max(y_e, 0) + r²` in electrons; ADU: `σ² = max(y_e,0)/q² + (r/q)²`. opt_wmean uses `σ² = rn² + gain·max(level+bias, 0)` with `level` = the pixel's **winsorized median** — constant across frames so the weight is decoupled from the noise realization (`fits_stack.py:1284-1295`, identical arithmetic in `fast_kernels.py:342-352`). Floor `max(rn², gain·1e-6)`; `gain==0 && rn==0` → uniform weights.
- **MLE matched** for heterogeneous exposures: `w ∝ t_i/(b·t_i + r²)` (digest 11 §2.2 scheme 2; pure pixel-variance weighting *hurts* −12.5% in the mixed-exposure worked example §7.2). Sky-limited ⇒ equal weights anyway.
- Weight estimation is insensitive to σ errors: `eff ≈ 1 − τ²(1−1/N)` — τ=0.20, N=8 → 3.5% loss (digest 11 §7.1). This licenses approximate GHÉP σ_pred for weighting (but not for thresholds, §5).

### 3.6 DSS extras (formulas for adoption, digest 06)

- **Entropy average**: per 21×21 square (window 10), 16-bit histogram, `H = −1/(N·ln2)·Σ_v n_v·ln(n_v/N)` bits/px; per-pixel entropy = inverse-distance blend with 1–2 neighbors; accumulate `out += color·H`, `coverage += H`; final `out/coverage`. Sky = high entropy ⇒ frames with real detail dominate. ~150 LOC; `stacking/entropy.py`.
- **Stetson auto-adaptive** (DSS `MBP_AUTOADAPTIVE`, Stetson 1989): iterate 5×: `σ² = Σ(x−μ)²/N`, `w_i = 1/(1+((x_i−μ)/σ)²)`, `μ ← Σw·x/Σw`; escape to plain mean if first σ ≤ 5 (0..255 scale). 30 LOC; low priority vs opt_wmean (same niche, better noise model).
- **Median kappa-sigma**: per iteration out-of-band values **replaced by the median**, then averaged — subsumed by winsorized (which winsorizes against a converged robust σ); keep as mode, not default.

### 3.7 Min / max / median modes

Median = exact order statistic (even-N two-middle mean); min = per-pixel minimum (satellite-free dark-sky composites), max = per-pixel maximum (star-trail composites). All trivial reductions; median at N=825 is the only expensive one → sort-with-inf (exact) or radix/histogram select (GHÉP). Degenerate-N ladder already enforced by `_THREE_FRAME_COMBINE_METHODS` fallback to median at N<3 (`fits_stack.py:3952-3976`).

---

## 4. THE KERNEL DESIGN — fused warp + reject + accumulate (key deliverable)

### 4.1 Two-pass data flow (per output tile)

```
Pre-pass (frozen at run start): tile grid, batch B (ASTROSTACK_CUDA_BATCH pin), per-frame
affine source maps (6 coeffs each), calibration masters, σ-relevant metadata.

PHASE 1 (σ_pred — GHÉP quality, LÕI determinism):
  for each batch of B frames:
    H2D: calibrated CFA frames (uint16→float32 staged, ≤3 pinned slabs)
    device: fused prep (calibrate+cosmetic+debayer) — already exists (fused_grbg_batch)
    K1  fused warp (RawModule, FP32): cubic Keys a=−0.5 gather, 16 taps in registers,
        finite-weight numerator/denominator inline (collapses the two-pass map_coordinates
        trick, backends.py:860-880) → warped tile batch in VRAM, never leaves device
    K2  moment reduction (axis-0 float64, chunk-fixed tree): S, Q, C
  finalize pass 1: mean = S/C, spread = √max(Q/C−mean², 0), gate C≥3  (finish_moments
  semantics, backends.py:1139-1170); moments stay float64 on device; narrow to float32
  only for the K3 clip-test operands (same as CPU path).

PHASE 2 (reject + accumulate — LÕI exact):
  re-stream the SAME batches in the SAME order:
    K3  fused warp+reject+accumulate (RawModule): recompute gather per (pixel, frame)
        OR read the cached warped batch from PHASE 1 if retained (§4.7 decides);
        clip test vs global center/spread (asymmetric klo/khi; can_clip =
        isfinite(center)&isfinite(spread); non-finite moments ⇒ keep, backends.py:723-729);
        survivors accumulate per-thread in registers: (sum, comp) Neumaier pair + sumsq
        + count, frame-serial order 0..B−1, then one DP store per pixel-batch.
  finalize: mean = (S2)/(C2); σ_map = √max(Q2/C2 − mean², 0) → output + variance map;
  rejection-map sidecar = finite ∧ out-of-band, accumulated across passes.
```

Cross-batch accumulation: global `(sum, comp, sumsq, count)` arrays persist across batches (digest 11 §6 "persistent (sum, comp) Neumaier state pair — associative: appending chunks is exact up to rounding"). Global batching preserves the R08 rule (clip against **global** moments, never batch-local).

### 4.2 RawModule sketch (route (a): CuPy RawModule + NVRTC, digest 29 §2)

```cuda
// fused_warp_reject_accum — one thread owns one output pixel × one channel;
// thread loops frames serially (determinism: frame order == batch order).
// Launch: grid = ceil(Wo/16)×ceil(Ho/16); block = 16×16.
extern "C" __global__ void warp_reject_accum(
    const float* __restrict__ src,        // [B, Hs, Ws] calibrated frame plane (per ch)
    const float* __restrict__ acoef,      // [B, 6] affine: sx = a0*x + a1*y + a2
    const float* __restrict__ center,     // [Ho, Wo] pass-1 mean  (NULL in pass 1)
    const float* __restrict__ spread,     // [Ho, Wo] pass-1 sigma (NULL in pass 1)
    const float klo, const float khi,
    double* __restrict__ sum,             // [Ho, Wo] persistent accumulators
    double* __restrict__ comp,            // Neumaier compensation (pass 2; zeros pass 1)
    double* __restrict__ sumsq,
    unsigned int* __restrict__ count,
    const int B, const int Ws, const int Hs, const int Wo, const int Ho)
{
    const int x = blockIdx.x*blockDim.x + threadIdx.x;
    const int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const size_t p = (size_t)y*Wo + x;
    double s = sum[p], cc = comp[p], q = sumsq[p];
    unsigned int c = count[p];
    for (int f = 0; f < B; ++f) {
        const float* A = acoef + 6*f;
        const float sx = A[0]*x + A[1]*y + A[2];
        const float sy = A[3]*x + A[4]*y + A[5];
        if (!(sx >= 0.f && sx <= Ws-1 && sy >= 0.f && sy <= Hs-1)) continue; // oob → hole
        // Keys a=-0.5 cubic weights (matches cv2.INTER_CUBIC / map_coordinates order=3)
        const float fx = floorf(sx), fy = floorf(sy);
        const int   ix = (int)fx - 1,  iy = (int)fy - 1;
        float wx[4], wy[4]; cubic_weights4(sx - fx, wx); cubic_weights4(sy - fy, wy);
        float num = 0.f, den = 0.f;                    // finite-weight numerator/denominator
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float rn = 0.f, rd = 0.f;
            const int yy = clamp_i(iy + r, 0, Hs-1);   // BORDER_CONSTANT semantics:
            #pragma unroll                             // out-of-source taps contribute 0
            for (int t = 0; t < 4; ++t) {              // to den, not clamped
                const int xx = ix + t;
                const bool in = (xx >= 0) & (xx < Ws) & (iy + r >= 0) & (iy + r < Hs);
                const int xxn = clamp_i(xx, 0, Ws-1);
                const float v = src[((size_t)f*Hs + yy)*Ws + xxn];
                const float w = wy[r]*wx[t];
                const float fin = in && isfinite(v) ? 1.f : 0.f;
                rn += w * (fin ? v : 0.f);
                rd += w * fin;
            }
            num += rn; den += rd;
        }
        if (den <= 0.f) continue;                      // hole → NaN sample, no count
        const float v = num / den;                     // == cv2.remap(INTER_CUBIC) value
        if (center != 0) {                             // pass 2 reject test
            const float m = center[p], sgm = spread[p];
            if (isfinite(m) && isfinite(sgm) &&
                (v < m - klo*sgm || v > m + khi*sgm)) continue;   // weight 0
        }
        neumaier_add(s, cc, (double)v);                // s += v; comp updated
        q += (double)v * (double)v;
        c += 1u;
    }
    sum[p] = s; comp[p] = cc; sumsq[p] = q; count[p] = c;
}
```

Notes: `neumaier_add` is the digest 11 §6 formulation (`t = s+x; comp += (|s|≥|x|) ? (s−t)+x : (x−t)+s; s = t`). Per-channel planes (3 launches or a channel loop) avoid strided `[...,3]` gathers. The saturated-pixel numerator/finite-weight path (`fits_stack.py:2723-2750`) maps to `src` pre-zeroed at non-finite + the `fin` factor — same math, one pass. Per-frame affine coefficients kill the `meshgrid` map arrays entirely (6 floats/frame vs `[Ho,Wo]` maps ×2×B) **[T]**.

### 4.3 Register pressure & occupancy

Per thread: 4 wx + 4 wy weights, fx/fy/ix/iy + sx/sy ≈ 12; per-frame loop live: num, den, rn, rd ≈ 4; accumulators: sum/comp/sumsq as 3 doubles = 6 regs, count 1; loop/mask/misc ≈ 8. **Total ≈ 32–40 registers/thread** → 65536 regs/SM ÷ (256 threads × 40) ≈ 6 blocks/SM = 1536 threads = 48 warps ≈ 75% occupancy **[T]**. Do NOT hold all B frames' 16-tap windows in registers (B×16 = 128 regs blows occupancy); the frame-serial loop keeps live state flat. Shared memory: only the B×6 coefficient array (≤192 B) — no smem tiles needed at 16-tap gather (L2 reuse across overlapping 4×4 windows suffices; a 18×18 smem halo tile is the v2 option if profiling shows tap re-reads dominate).

### 4.4 float64 vs float32+Kahan — the decisive call

RTX 5060 Laptop (GB206): ~3.3k CUDA cores ≈ 10 TFLOP/s FP32; consumer DP rate = **1/64** ⇒ ≈ 0.16 TFLOP/s FP64 **[D: digest 29 G5/G6, Blackwell sm_120 float64 atomics OK]**.

- DP cost of pass accumulation: 2 DP adds (or 3 with comp) per pixel-frame = 8.3 Mpx × 3 ≈ 25 M DP ops = 50 MFLOP → **≈ 0.3 ms/frame-tile** **[T]**.
- FP32 gather+reject arithmetic ≈ 8.3 Mpx × ~60 FLOP → ≈ 0.05 ms; DRAM gather traffic ≈ 40 B/px effective (16 taps × 2 B with L2 reuse) → 332 MB @ 384 GB/s ≈ **0.87 ms** (memory-bound).
- ⇒ float64 accumulation adds ≲ 30% on a memory-bound kernel and overlaps with the gather; it does NOT force a re-architecture. It is acceptable.

**float32+Kahan for pass-1 is rejected on parity grounds, not perf**: Kahan-float32 σ relative error ≈ 1e-7·(μ/σ)²/2 (variance cancellation) ≈ 1e-4 for typical sky (μ/σ ≈ 50) → clip thresholds shift by 3σ·1e-4 → pixels within that band flip masks at ~1e-5 fraction **[T]**. The parity gate is "mask identical" (§6); a systematic 1e-5 flip fraction fails it. float64 (different tree order CPU vs GPU) shifts values at 1e-15 → zero practical flips. Digest 11 §6 prescribes exactly this: "Accumulate in float64 regardless of image dtype … fix chunk shapes so the reduction tree is identical across runs; keep a persistent (sum, comp) Neumaier pair across batches".

### 4.5 batch × tile VRAM budget (8 GB, ≈6.5 GiB usable after pool cap, digest 05 §3)

| Buffer | Size | @ tile 2 Mpx, B=8, CH=3 |
|---|---|---|
| warped tile batch (if cached for pass 2) | B·tile·CH·4 B | 192 MB |
| pass-1 accumulators S,Q (DP) + C (u32) | 20 B/px·CH | 120 MB |
| center/spread (float32) | 8 B/px·CH | 48 MB |
| pass-2 accumulators sum,comp,sumsq (DP) + count | 28 B/px·CH | 168 MB |
| rejection mask (optional, per batch) | B·tile·1 B | 16 MB |
| pinned H2D staging slabs | ≤3 slabs (digest 05) | ≤300 MB host |
| **device total** | | **≈ 544 MB** |

Tile 4.6 Mpx (2048 rows × full width) with B=8 → ≈ 1.1 GB — still comfortable; the fusion also deletes the B×9×H×W cosmetic intermediates (digest 29 §3 (i)) so batch ≥8 at 2048-px rows holds with margin. OOM discipline unchanged (halve chunk_rows ×4, drain pool).

### 4.6 Determinism contract (R07/R13, digest 11 §6)

1. `ASTROSTACK_CUDA_BATCH` pinned in every parity/golden run (`backends.py:627-656`); unpinned runs documented as ~1e-13 rel drift only.
2. Tile grid frozen at run start; CPU-fallback grid precomputed (H4-1); never resize mid-run.
3. Reduction order fully determined: frame-serial accumulation inside threads (0..B−1), batch-serial accumulation across batches, chunk-fixed axis-0 tree reductions with fixed (B, tile) shapes.
4. Same-device pinned-batch ⇒ **bitwise reproducible**; cross-device ⇒ tolerance tiers (§6): mask identical, counts equal, values ≤1e-5 relative.
5. Neumaier pairs make cross-batch appending associative up to rounding (digest 11 §6) — batch size changes never reorder frame-level adds within a thread.

### 4.7 Fallback variant + decision rule

**Semi-fused variant** (lower risk, ship first): K1 fused warp writes the warped batch to VRAM once; moments and masked accumulate via CuPy `sum(axis=0, dtype=float64)` over the cached batch (BW-bound: 192 MB read ≈ 0.5 ms/batch ≈ 0.06 ms/frame; masked variant = fused FP32 mask kernel + 3 masked reductions). Extra cost vs fully-fused ≈ one 192 MB write + reads per batch (~0.3 ms/frame) — same order as the in-kernel DP cost (§4.4), and it removes re-gather in pass 2 plus NVRTC DP-kernel risk. The full RawModule is the target once the gate shows the extra DRAM traffic is the bottleneck. Both variants share the parity gates; the semi-fused variant also serves the CPU-fallback path (same math in `add_moment_batch`).

---

## 5. SIMPLIFICATION ANALYSIS — what actually matters for Seestar N=30..825

### 5.1 Defaults (3), everything else selectable

| Default | When | Why it wins |
|---|---|---|
| **winsorized σ3/3** | N≥3, the main workhorse | Siril's own default (digest 02 §3 settings.c:233-235); robust σ from converged winsorized iterate; winsorize>clip at small N (digest 11 §4.3/§4.4) |
| **GESD** (α=0.05, frac 0.1) | **N≥50** (soft gate N≥15) | joint multi-outlier detection without mean-shift masking (digest 11 §4.1); per-column loop cost only acceptable vectorized; CR clusters caught that 3σ single-pass misses |
| **linear-fit** | N≥3 with drift/normalization trends | per-pixel OLS vs frame index catches monotonic trails/flexure that symmetric σ windows cannot |

All 10 modes stay selectable (they are already implemented, host-vectorized, and parity-tested — deletion saves nothing and breaks comparisons with Siril/DSS); median/min/max remain the tiny-N and special-composite tools (dark/flat masters default median, DSS parity digest 06 §2). Subsumed-by-design pairs to de-emphasize in docs: `sigma-clip` ⊂ winsorized; `mad` ≈ weighted_sigma_clip estimator; `median-sigma` ⊂ winsorized; `percentile` is brittle near zero background (fraction-of-median).

### 5.2 Safe approximations (ranked)

1. **Median via sorting network for N≤16**: fixed bitonic/insertion network (60 compare-exchanges for K=16), branch-free, register-only, fully unrollable — **LÕI-exact** (identical result to a sort: order statistics are order-canonical). Digest 29 G4 already plans this for cosmetic median-of-9; reuse for per-pixel stacks (winsorized seed, GESD window, small-N median mode).
2. **Median/quantile via tile histogram for N>~64** (825-wide column sorts are the cost): uint16-domain histogram per tile (radix select on float32 keys for the exact path). Quantile error bounded by bin width → σ_pred error ≲0.5% → threshold-setting only (**GHÉP**) — fine because a 3σ threshold at ±0.5% moves ~φ(3)·3·0.005 ≈ 0.7% of the 0.27% tail mass; the cross-device parity gate for these paths must be the tiered one (mask agreement ≥99.9%, false-rej ≤0.30%), not bitwise.
3. **Percentile statistics on tiles** (rejection telemetry, auto-clip): histogram CDF — same GHÉP license.
4. **NOT safe**: approximating the winsorized iterate itself (converged σ feeds the mask), GESD critical values (exact t-quantiles, cheap table), linear-fit residuals (mask-defining).

### 5.3 LÕI vs GHÉP split (determinism contract)

- **LÕI (exact, bit-reproducible, parity-gated)**: per-pixel reject decisions and the mask; the winsorized iterate; GESD candidates/confirmations; linear-fit inliers; counts; final survivor means. Everything a `--rejection-map` sidecar records must be LÕI.
- **GHÉP (approximate allowed — it only sets thresholds)**: σ_pred / center / scale estimation strategy (sorting network vs column sort vs histogram), as long as (i) deterministic given pinned batch+grid, (ii) cross-device mask agreement stays within the tiered gate, (iii) the weighting use of σ tolerates τ≈0.2 (§3.5: 3.5% SNR loss bound).
- Rule: **any change to a LÕI statistic requires a new parity gate run; GHÉP swaps only re-run the quality gates (E2/E4/E7) + false-rej ≤0.30%.**

---

## 6. Perf targets + parity gates + hooks

Targets (digest 05 R3 / BUILD_PLAN §3.1): canary-30 combine **18.5 s → 5–9 s**; 825-frame tile-loop **≈395 s → 130–200 s** (E17: 825f wall ≤ 200 s, `22_validation_standards.md:223`).

| Gate | Definition | Threshold |
|---|---|---|
| G-det (R07) | run-twice, same device, pinned batch + frozen grid | bitwise identical output + mask |
| G-warp (H2-1, digest 29 gate) | vs `cv2.remap(INTER_CUBIC)` reference on synthetic subpixel dither grid | values ≤1e-5 relative; NaN/out-of-bounds map **identical**; resolves the order=1 fused-path divergence by construction |
| G-mask (R08 class) | GPU vs CPU reference rejection masks on spike-injected + clean synthetic stacks | **mask identical, counts equal** (float64 chain; only reduction-order noise differs); where a GHÉP estimator is active: mask agreement ≥99.9% and false-rej ≤0.30%, CR residual ≤4σ (BUILD_PLAN §7) |
| G-value | survivor means GPU vs CPU | max\|Δ\| ≤ 1e-5 relative (tolerance tier, `18_risk_predictions.md` §3 parity honesty) |
| G-snr (E7) | weighted SNR vs single-frame baseline curve | ±2% |
| G-perf | canary-30 combine ≤9 s; 825 tile-loop ≤200 s | measured min-of-3, GPU idle, probe mirrors production init (R30) |
| E-hooks | E2 synthetic-truth stack, E4 combine gates (P3, `22_validation_standards.md:218`), E13 GPU parity across all steps (`:215`), E17 825f wall (`:223`) | mapped per phase in §4 of digest 22 |

Standing directives: dedicated GPU slot / `skip_if_gpu_busy` nvidia-smi check before every GPU gate (`tests/test_firststep_registration.py:280-308`, R16); `ASTROSTACK_CUDA_BATCH` pinned in all parity tests (R07); no silent fallback — every device fallback writes `gpu_fallback` telemetry and fails gate runs that assert zero fallbacks (R01); warp-interpolation contract recorded in header/telemetry (R06).

---

## 7. Sources

Repo (line refs at read time): `src/astrostack/backends.py` (99-162 winsorized; 185-292 weighted; 325-364/695-751/1104-1170 moments; 627-656 batch pin; 840-884 remap_rgb; 886-1091 fused prep), `src/astrostack/fits_stack.py` (481-598 linear-fit; 628-943 Siril rejection family; 946-1064 combiner; 1167-1307 opt_wmean; 1310-1420 sigma-clip mirror; 2698-2786 tile warp; 3952-3976 N-fallback), `src/astrostack/stacking/winsorized.py`, `src/astrostack/algorithms/fast_kernels.py:293-359`, `tests/test_firststep_registration.py:280-308`.
Digests: `11_stacking_theory.md` (§2.3 winsorized variance, §3 PCD, §4.1 GESD, §4.2-4.4 small-N/clip-vs-winsorize/1.134, §6 float64/Kahan/Neumaier/chunk-fixed), `02_siril_algorithms.md` §3 (rejection recipes, defaults), `06_dss_algorithms.md` §2 (entropy, Stetson, median k-sigma), `05_perf_rtx5060.md` (§1 baselines, §3 budgets, §5 R3), `29_cuda_cpp_research.md` (§2 route (a), §3 candidate (iii), G1-G8), `18_risk_predictions.md` (R01/R06/R07/R08/R13/R16/R30 + parity honesty), `22_validation_standards.md` §4 (E-gate mapping), `BUILD_PLAN_FROM_SCRATCH.md` §3.1/§7 (T2 tier order, quality bar).
External math: Rosner 1983 via NIST Handbook 1.3.5.17; Keys 1981 cubic convolution; Kahan 1965 / Neumaier 1974 / Higham 1993 (digest 11 reference list).
