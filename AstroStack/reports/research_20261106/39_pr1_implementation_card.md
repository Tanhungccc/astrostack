# 39 — PR1 Implementation Card: Fused warp+combine (semi-fused, ship-first) + Keys a=−0.75 warp-contract unification

- Date: 2026-11-07 · Status: draft for team review · Template: card 28 Part 1
- Target: PR1 (build item 4+5, digest 37 §2/§4) · Phase P2/P3 · Tier **T2** per ADR 32
  (gate: **≥2× measured canary op + parity ≤1e-5 + loud CPU fallback**)
- Primary digests: `34` (§0 contracts, §2 kernel), `35` (§4 design, §4.7 semi-fused, §6 gates),
  `36` (§2 row 4), `37` (§3 gap 2, §4 PR1), `29` (route (a), NVRTC), `32` (T2 ladder), `05` (baselines).
- Card provenance: **[M]** = measured on this machine today (`py -3.13 -I`, cv2 **5.0.0**,
  numpy 2.5.4, scipy 1.18.1 — probe script + results in §1); **[L]** = repo code verified today;
  **[T]** = derived. Repo read-only except this file.

---

## 0. Goal (one line)

Replace the 12-`map_coordinates(order=3)`-per-frame warp + full D2H download (`backends.py:1052-1089`,
`cp.asnumpy` at `:1089`) with one NVRTC device warp kernel that emits Keys-a=−0.75-warped,
finite-mask-normalized tiles **that never leave the device**, feeding the existing device combiners
unchanged — and freeze exactly one warp contract (Keys cubic a=−0.75 ≡ `cv2.INTER_CUBIC`) across the
stacking pipeline, resolving H2-1/R06 by construction.

---

## 1. CONTRACT FREEZE — Keys cubic, a = −0.75 (cv2-compatible)

### 1.1 The frozen contract (master warp contract for the stacking pipeline)

`value(u) = Σ_{j=0..3} W(t + 1 − j) · v[⌊u⌋ − 1 + j]`, `t = u − ⌊u⌋`, with the even **Keys cubic
convolution kernel a = −0.75**:

```
W(x) = 1.25|x|³ − 2.25|x|² + 1          |x| ≤ 1
     = −0.75|x|³ + 3.75|x|² − 6|x| + 3  1 < |x| < 2
     = 0                                otherwise
```

Frozen constants (golden taps, **[M] probe §1.2, exact to every printed digit**):

| t | taps [W(1+t), W(t), W(1−t), W(2−t)] | sum |
|---|---|---|
| 0.00 | 0, 1, 0, 0 (exact identity) | 1.0 |
| 0.25 | −0.10546875, 0.87890625, 0.26171875, −0.03515625 | 1.0 |
| **0.50** | **−3/32 = −0.09375, 19/32 = 0.59375, 19/32, −3/32** | 1.0 |
| 0.75 | −0.03515625, 0.26171875, 0.87890625, −0.10546875 | 1.0 |
| 0.37 | −0.11013971, 0.75529033, 0.41953486, −0.06468546 (cv2 fp32) vs formula …975/…125/…375/…525 — agrees to ≤1e-6 | 1.0 |

Tap indexing note (freezes digest 34 §1.7's `W(k+1−t)` wording): the weight of the tap at integer
`i` is `W(u − i)`; in `j`-offset form (`i = ⌊u⌋ − 1 + j`) it is `W(t + 1 − j)`. Digest 34's
"{−3/32, 19/32, 19/32, −3/32} at t=0.5" is confirmed verbatim.

### 1.2 The probe (run once, 2026-11-07, this machine — copy into `tests/test_warp_contract.py`)

Unit-delta probe: `img[C,C]=1.0` on 48×48 zeros; `map_x[y,x] = x − t`; `cv2.remap(img, map_x, map_y,
interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)`; read output row
`C`. Measured (cv2 **5.0.0**):

- §1.1 table above — cv2.INTER_CUBIC **is Keys a=−0.75** at every probed t; tap sums are exactly 1.0
  (flux-conserving, licenses the dithered-subpixel accuracy claim in §5.8).
- **Border semantics [M, decisive for the kernel]**: all-ones source, center in-bounds at `u=0.5`
  (one tap out-of-image) → cv2 returns **1.09375 = W(1.5)+W(0.5)+W(0.5)** — i.e. **per-tap
  BORDER_CONSTANT** (out-of-image taps read `borderValue=0`, contribute 0 to numerator *and*
  denominator weights), **not** whole-pixel short-circuit. Center out-of-bounds at `u=−0.5` →
  **0.5 = W(0.5) + W(1.5)** — also per-tap (the pipeline's NaN rule for center-oob comes from the
  explicit `valid` mask, `fits_stack.py:2775-2785`, not from cv2). The kernel's inline `in`-mask +
  contribute-0 semantics is therefore bit-equivalent to the two-remap trick everywhere.
- Discriminants: `INTER_LANCZOS4` = 8 taps (−0.0126 … 0.6189 … −0.0126) — display-only;
  scipy `map_coordinates(order=3, prefilter=True)` core value **0.600481 ≠ 0.59375** (B-spline,
  digest 34 §0 C2/C4 measured tail ±7 px) — different kernel, out of contract.
- Integer shift `t=0` → taps {0,1,0,0} → **exact identity** (licenses §5.4 fast-path notes).
- **Non-dyadic guard**: t=0.37 matches the exact formula at ≤1e-6 → cv2 5.0.0 evaluates cubic
  weights in fp32 **without** 1/32 fixed-point subpixel quantization. Keep the 0.37 case in the
  parity test as a **cv2-version guard** (older 4.x generic paths quantize t to 1/32 — a cv2
  upgrade/downgrade must re-run this probe; pin `cv2.__version__` in the test).

### 1.3 What is in / out of the frozen contract

| Path | Status under PR1 |
|---|---|
| Fused CUDA branch (warp kernel, this PR) | **Contract owner** — inline Keys a=−0.75 |
| CPU reference (`cv2.remap INTER_CUBIC`, `fits_stack.py:2698-2786, 3023-3040`) | **Stays** — it *is* the parity definition + loud fallback |
| GPU `remap_rgb` (`backends.py:834-884`, cupyx `map_coordinates order=3` B-spline = C4) | **Retired from warp duty in PR1**: its callers route to the new kernel (§3). H2-1 kernel mismatch disappears. |
| GUI in-memory fallback (`registration/pipeline.py:426-431, 484-491`, scipy `map_coordinates order=3` B-spline = C2) | **GUI fallback only, documented out of master contract** (core weight 0.6005 ≠ 0.59375). Not touched by PR1. |
| GUI display `INTER_LANCZOS4` (`pipeline.py:405-417, 466-479` = C1) | **Display-only**, unchanged (34 §1.7 verdict). |

Telemetry/header records `warp_contract = "keys-cubic-a=-0.75"` on every stack (R06).

---

## 2. SEMI-FUSED ARCHITECTURE (SHIP-FIRST — frozen)

### 2.1 What PR1 ships (and explicitly does NOT)

**In PR1** (= digest 35 §4.7 variant, chosen over §4.2 full fusion):
1. `fused_grbg_batch` splits into `fused_grbg_prep_batch` (calibrate+cosmetic+debayer, **device
   output**, no warp, no download) + warp step. Prep math bit-identical to today.
2. **New NVRTC RawModule warp kernel** (§2.3): per frame, affine backward map from **6-float
   coefficients** (replaces per-frame `[Ho,Wo]` maps_x/maps_y meshgrid + their 8 B/px·B H2D),
   Keys taps inline, finite-mask numerator/denominator inline (replaces the two-`map_coordinates`
   trick, `backends.py:1062-1083`), per-tap border handling (§1.2-confirmed), center-oob → NaN,
   **output stays on device** `(B,Ho,Wo,3)` fp32.
3. Existing device combiners consume the device batch **unchanged**:
   - streaming moment combiners (sigma-clip/winsorized-σ/weighted family via `add_moment_batch`,
     `backends.py:695-751`): new thin `add_moment_batch_device` = same ops minus H2D
     (`cp.asarray` on a device array is already a no-op passthrough; the only host-only code is
     the `np.asarray` guard) → accumulators 20 B/px·(3ch) stay on device. **Bit-identical math.**
   - buffered `opt_wmean` (`backends.py:1316-1398`): device-aware entry `opt_wmean_combine_device`
     — remove the `np.asarray` host-forcing guard (`:1340`) when input is a `cp.ndarray`; keep
     everything else (NaN→inf sort, winsorize, PCD weights, float64 sums) byte-for-byte. Requires
     an `(N,Ho,Wo,3)` device N-buffer (§3.3 gate). Rejection-mask sidecar requests stay on the
     host path in PR1 (loud reason).
4. `remap_rgb` (C4) retired: its caller (`fits_stack.py:2752-2763`) routes to the new kernel.
5. Loud fallbacks + telemetry (§3.5), OOM-halving integration (§3.4), parity+bench (§4).

**NOT in PR1 (deferred to PR1b, per mission):** two-phase reject-in-kernel (Phase A/B with inline
clip-vs-global-moments), winsorized-in-kernel, Neumaier-in-kernel accumulation, median gather in
kernel, `reject_saturated` absorption (Q34-1). PR1 keeps the moment/reject arithmetic exactly
where it is today — only the warp transport changes.

### 2.2 Data flow (per output tile, canary-30 example)

```
tile loop (fits_stack fused branch, :5244-5399)
  build acoeffs (B,6) fp32 + per-tile (x_start, y_start, off_x, off_y)   # replaces meshgrid maps
  per batch:
    H2D raw tiles (pinned slabs, unchanged)
    K0 fused_grbg_prep_batch          → device rgb (B,Hs,Ws,3) fp32      # unchanged math
    K1 warp_rgb_batch_device (1 launch/batch, frame loop inside)          # NEW
                                      → device warped (B,Ho,Wo,3) fp32
    streaming: add_moment_batch_device(acc, warped)                      # 20 B/px accum, device
    buffered:  acc_n[n0:n0+B] = warped  (device N-buffer)                # opt_wmean/winsorized
  finalize: existing finish_moments / opt_wmean_combine_device           # unchanged math
```

Determinism: frame order 0..B−1 serial inside the kernel AND across batches; `ASTROSTACK_CUDA_BATCH`
pin flows through `recommended_batch_size` (`backends.py:627-656`) unchanged. Bonus: opt_wmean
sorts per pixel (order-canonical), so the buffered device path is bitwise-stable under batch
repartition — the pin remains mandatory for the moment-family paths (R07/R13).

### 2.3 Kernel draft (frozen shape; CUDA C++, NVRTC via `cp.RawModule`)

```cuda
// fused_warp_rgb — one thread per output pixel; serial frame loop 0..B-1.
// src  : (B, Hs, Ws, 3) fp32 interleaved (fused-prep output, device-resident)
// acoef: (B, 6) fp32 rows [a0 a1 a2; a3 a4 a5] — backward map, GLOBAL output coords:
//        u = a0*xg + a1*yg + a2 - off_x ;  v = a3*xg + a4*yg + a5 - off_y
//        (xg = x + x_start, yg = y + y_start; off_* = source tile origin, per-tile scalars)
// out  : (B, Ho, Wo, 3) fp32; NaN where (u,v) outside [0,Ws-1]x[0,Hs-1].
// Contract: Keys cubic a=-0.75 == cv2.INTER_CUBIC (card 39 §1); per-tap BORDER_CONSTANT;
//           finite-mask numerator/denominator; den<=0 -> NaN.
__device__ __forceinline__ float keys_w(float x) {
    const float ax = fabsf(x);
    if (ax <= 1.0f) {                       // 1.25x^3 - 2.25x^2 + 1
        const float x2 = ax * ax, x3 = x2 * ax;
        return __fmaf_rn(1.25f, x3, __fmaf_rn(-2.25f, x2, 1.0f));
    }
    if (ax < 2.0f) {                        // -0.75x^3 + 3.75x^2 - 6x + 3
        const float x2 = ax * ax, x3 = x2 * ax;
        return __fmaf_rn(-0.75f, x3, __fmaf_rn(3.75f, x2, __fmaf_rn(-6.0f, ax, 3.0f)));
    }
    return 0.0f;
}

extern "C" __global__ void fused_warp_rgb(
    const float* __restrict__ src, const float* __restrict__ acoef,
    float* __restrict__ out,
    const int B, const int Hs, const int Ws, const int Ho, const int Wo,
    const int x_start, const int y_start, const float off_x, const float off_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const float xg = (float)(x + x_start), yg = (float)(y + y_start);
    const float wsm1 = (float)(Ws - 1), hsm1 = (float)(Hs - 1);
    size_t obase = ((size_t)y * (size_t)Wo + (size_t)x) * 3;

    for (int f = 0; f < B; ++f, obase += (size_t)Ho * Wo * 3) {
        const float* A = acoef + 6 * f;
        // round-to-nearest chain, NO FMA — bit-matches the host fp32 map math
        // ((a*xg + b*yg) + a2) - off_x  (numpy elementwise order)
        float u = __fadd_rn(__fadd_rn(__fmul_rn(A[0], xg), __fmul_rn(A[1], yg)), A[2]);
        float v = __fadd_rn(__fadd_rn(__fmul_rn(A[3], xg), __fmul_rn(A[4], yg)), A[5]);
        u = __fsub_rn(u, off_x);  v = __fsub_rn(v, off_y);
        float* o = out + obase;
        if (!(u >= 0.0f && u <= wsm1 && v >= 0.0f && v <= hsm1)) {   // pipeline 'valid' rule
            o[0] = o[1] = o[2] = nanf("");  continue;
        }
        const float fu = floorf(u), fv = floorf(v);
        const float tu = u - fu,      tv = v - fv;
        const int   iu = (int)fu,     iv = (int)fv;
        float wu[4], wv[4];
        wu[0] = keys_w(tu + 1.0f); wu[1] = keys_w(tu);
        wu[2] = keys_w(1.0f - tu); wu[3] = keys_w(2.0f - tu);   // W even
        wv[0] = keys_w(tv + 1.0f); wv[1] = keys_w(tv);
        wv[2] = keys_w(1.0f - tv); wv[3] = keys_w(2.0f - tv);

        float3 num = make_float3(0.f, 0.f, 0.f);
        float3 den = make_float3(0.f, 0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int yy = iv - 1 + r;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int xx = iu - 1 + c;
                if (xx < 0 || xx >= Ws || yy < 0 || yy >= Hs) continue;  // per-tap border
                const float w = wv[r] * wu[c];
                const float3* p = (const float3*)(src +
                    (((size_t)f * Hs + yy) * Ws + xx) * 3);
                const float3 s = *p;                    // 12B interleaved load
                if (isfinite(s.x)) { num.x += w * s.x; den.x += w; }
                if (isfinite(s.y)) { num.y += w * s.y; den.y += w; }
                if (isfinite(s.z)) { num.z += w * s.z; den.z += w; }
            }
        }
        o[0] = den.x > 0.f ? num.x / den.x : nanf("");   // replicate weights>0 test exactly
        o[1] = den.y > 0.f ? num.y / den.y : nanf("");
        o[2] = den.z > 0.f ? num.z / den.z : nanf("");
    }
}
```

- Launch: `grid = (⌈Wo/32⌉, ⌈Ho/8⌉)`, `block = (32, 8)` (256 threads); **one launch per (tile,
  batch)** with the frame loop inside (WDDM rationale §5.6). Consecutive-x threads → consecutive
  `u` → 4-tap windows overlap 3/4 → ≈1× source bytes effective DRAM traffic (34 §2.2 coalescing).
- Register budget **[T]**: 8 weights + u/v/floor/t/int ≈ 10 + float3 num/den = 6 + loop/mask/ptr ≈ 8
  + ids 4 ⇒ **≈ 28–36 regs/thread** (lighter than 35 §4.3's 32–40: no DP accumulators in PR1) →
  65536 regs/SM ÷ (256×32) = 8 blocks/SM = 2048 threads = 64 warps ≈ full occupancy on sm_120.
  Compile must be checked for spills; mitigation §5.7.
- Shared memory: none required. Coefficient staging: plain kernel-param pointer (6·B ≤ 192 B,
  L1/L2-resident); `__shared__` staging is an optional micro-opt, `__constant__` deliberately
  avoided (§5.3).

---

## 3. API + FILE MAP

### 3.1 New file `src/astrostack/gpu/warp_kernels.py` (NEW, ≤ ~200 LOC)

```python
_FUSED_WARP_CUDA: str           # §2.3 source, diffable string (drizzle.py:38 precedent)
def get_warp_module(cp):        # memoized _get_warp_module._module; calls
    ...                         # _patch_nvrtc_cxx17(cp) first (drizzle.py:135-137 pattern);
                                # cp.RawModule(code=_FUSED_WARP_CUDA); None on compile failure
def warp_rgb_batch_device(cp, src_dev, acoeffs, *, out_shape, x_start, y_start,
                          off_x, off_y) -> cp.ndarray   # 1 launch; raises on NVRTC failure
```

### 3.2 `src/astrostack/backends.py` (edit, net +≤120 LOC)

| Change | Where |
|---|---|
| `fused_grbg_prep_batch(...)` — fused_grbg_batch minus warp/download, returns device `rgb` | extract from `:886-1050`; keep old `fused_grbg_batch` as a thin wrapper (prep + host maps + warp + `cp.asnumpy`) so the host fallback is one code path |
| `warp_rgb_batch_device(rgb_dev, acoeffs, *, out_shape, x_start, y_start, off_x, off_y)` → device `(B,Ho,Wo,3)` | new CudaBackend method; builds acoeffs device copy; calls `warp_kernels.warp_rgb_batch_device`; wraps CUDA errors via `_cuda_operation_error` |
| `add_moment_batch_device(accumulator, frames_device, ...)` | new; identical body to `add_moment_batch` (`:695-751`) minus the host `np.asarray`/H2D (guard `isinstance(frames, cp.ndarray)`); **bit-identical ops** |
| `opt_wmean_combine_device(frames_device, ...)` | new; identical body to `opt_wmean_combine` (`:1316-1398`) minus the `np.asarray` host-forcing guard (`:1340`) and minus `cp.asnumpy` on the return; rejection-mask sidecar unsupported here (raise `BackendError`, loud) |
| retire `remap_rgb` | keep one release as deprecated shim routing to `warp_rgb_batch_device` (per-frame acoeffs from the affine), then delete in PR2 |

### 3.3 `src/astrostack/fits_stack.py` (edit, fused branch `:5244-5399`, net +≤100 LOC)

- Build `acoeffs (B,6)` from `source_map` (already fp32 at `:5253`) + per-tile
  `x_start/y_start/off_x/off_y`; **delete** the `output_x/output_y` meshgrid and `maps_x/maps_y`
  stacks (`:5289-5310`) — also removes their 8 B/px·B H2D. Virtual dither (`:5362-5384`) becomes
  `a2 += fdx; a5 += fdy` per frame (same clamp rule).
- New device branch inside the batch loop: prep → warp → accumulate:
  streaming combiners → `add_moment_batch_device`; buffered combiners (opt_wmean/winsorized) →
  device N-buffer `cp.empty((N, Ho, Wo, 3), float32)` filled per batch, then
  `opt_wmean_combine_device`. Device N-buffer gate: `N·Ho·Wo·3·4 + workspace(§3.3 math)` ≤
  available VRAM minus prep/batch budget ⇒ else **loud host fallback** (telemetry reason
  `warp_device_buffer_overflow`), never silent. `rejected_samples/total_samples` counters and
  `rejection_mask` sidecars: sidecar ⇒ host path.
- The old route (host maps + `fused_grbg_batch` wrapper) stays verbatim as the fallback branch —
  selected by an explicit `use_device_warp` predicate, never by exception silence.

### 3.4 VRAM budget (8 GB, ≤6.5 GiB usable after pool cap — digest 05 §3) **[T]**

Per (tile 2 Mpx, B=8, N=30, 3 ch):

| Buffer | Size | @ example |
|---|---|---|
| raw H2D batch (fp32 cast) | 4 B/px·B | 64 MB |
| fused-prep intermediates (existing, dominated by B×9×H×W neighbor stack ≈36 B/px·B) | ~36 B/px·B | ≈ 600 MB (−130 MB/batch after T2 #2) |
| warped batch (K1 out) | 12 B/px·B | 192 MB |
| streaming accum (sum,sumsq f64 + count u32) | 20 B/px·3ch = 60 B/px | 120 MB |
| buffered device N-buffer (opt_wmean/winsorized only) | 12 B/px·N | 720 MB |
| opt_wmean workspace (sort/dev/clip temporaries ≈4–5× N-buffer, existing profile) | transient | ≈ 3.0 GB |
| **streaming-mode peak** | | **≈ 0.98 GB** ✓ |
| **buffered-mode peak** | | **≈ 4.7 GB** ✓ (≤6.5 GiB; today's host path has the same device opt_wmean profile — 08_PROGRESS 2026-11-06 "bit-identical GPU, 3.7×") |

2048-row full-width tiles (4.6 Mpx): buffered-mode ≈ 10.7 GB ⇒ **pre-gate halves `chunk_rows` once**
(new trigger in the §3.3 predicate: projected peak > 0.8×available ⇒ chunk_rows //= 2 before first
batch) or falls back loud. OOM halving interaction: all new allocations live inside the existing
tile `try/except` (`fits_stack.py:5813-5848`): `MemoryError` ⇒ `halvings += 1; chunk_rows //= 2`
(up to `_OOM_MAX_HALVINGS`) with `oom_fallback` telemetry — no new OOM code path needed; exhausted
halvings degrade to the CPU backend via the existing `fallback_event` block (`:5851-5876`).

### 3.5 Loud fallback + telemetry (R01/R02)

Fallback triggers → explicit reason string, never silence: NVRTC compile failure (kernel factory
returns None, `warp_kernels.py`), `BackendError` from any new device method, device N-buffer gate
trip, `rejection_mask` sidecar requested, OOM-after-halvings (existing). Telemetry event:

```json
{"event": "gpu_warp_kernel", "mode": "rawmodule" | "cpu_cv2_fallback",
 "reason": null | "<trigger>", "batch": B, "frames": n, "identity_frames": n_id,
 "compile_ms": t, "launches": k, "warp_contract": "keys-cubic-a=-0.75"}
```

plus existing `gpu_fallback`/`oom_fallback` events unchanged; gate runs asserting zero fallbacks
keep working (R01).

---

## 4. PARITY + BENCH HARNESS

### 4.1 Parity spec (`tests/test_fused_warp_parity.py`, NEW)

Fixtures: 96×64×3 synthetic gradient + a few Gaussian stars; NaN block (calibration-style);
shifts = dither grid {0, 0.25, 0.5, 0.75}² × 3 ch + **0.37 px non-dyadic** (cv2-version guard);
reference = host maps built exactly as today (`:5289-5303`) + `cv2.remap(INTER_CUBIC,
BORDER_CONSTANT, 0)` + two-remap finite-mask composition (the C3 reference implementation).
GPU tests skip gracefully without GPU + idle-GPU nvidia-smi guard (R16,
`tests/test_firststep_registration.py:280-308` pattern); `ASTROSTACK_CUDA_BATCH` pinned (R07).

| Test | Gate |
|---|---|
| `test_warp_contract_keys_golden_taps` (CPU) | §1.1 golden taps from cv2 5.0.0; taps sum = 1.0; t=0 identity; pins `cv2.__version__` |
| `test_warp_kernel_matches_cv2_subpixel_grid` (GPU) | per-frame values rel ≤ **1e-5**; NaN/oob map **bit-identical** (rn-chain makes u,v bit-equal to host maps) |
| `test_warp_kernel_nan_block_and_border_parity` (GPU) | finite-mask num/den values ≤1e-5; `den>0` pattern **identical** (mask gate, R08-class) |
| `test_warp_kernel_run_twice_bitwise_pinned_batch` (GPU) | bitwise-identical device output across two runs |
| `test_warp_kernel_identity_integer_shift` (GPU) | exact `array_equal` vs source (§5.4) |
| `test_streaming_moment_batch_device_parity` (GPU) | `add_moment_batch_device` ≡ `add_moment_batch` bitwise on same host data |
| `test_opt_wmean_device_combine_parity` (GPU) | combined ≤1e-5 rel vs host combiner; `rejected`/`finite_total` **equal**; values bit-stable run-twice |
| `test_fused_tile_end_to_end_parity_vs_cpu_path` (GPU) | 5-frame synthetic mini-stack through the fused branch vs CPU `cv2.remap`+host combiner: stack ≤1e-5 rel, rejection counts equal |
| `test_warp_fallback_is_loud` | forced NVRTC failure (monkeypatched factory) → host path + reason telemetry field set |

### 4.2 Bench (canary-30; temporary probe until the `perf/` harness exists — gap 37 §3-1)

`scripts/probe_pr1_combine_phase.py` (temporary, migrates into `perf/` later): min-of-3, warmup
run excluded, `ASTROSTACK_CUDA_BATCH=8` pinned, frozen tile grid, GPU-idle check (nvidia-smi) +
probe-mirrors-production init (R30); timers around **combine phase only** (warp+accumulate, the
18.5 s baseline) and E2E wall (25.7–26.1 s baseline, digest 05 §1). ADR 32 T2 entry gate:
**combine ≥2× (≤9.25 s) AND E2E not slower**; stretch target 5–9 s (34 §2.3). Emit JSON next to
`reports/perf_cpu_gpu/`. Falsification rule (36 §3.1): no acceptance without BOTH numbers.

---

## 5. CAVEATS / BREAKTHROUGHS (research-hard)

1. **NVRTC/C++17 interplay [L]**: all RawModule compiles pass through the injected
   `--std=c++17` + `-DCUB_DISABLE_FP{4,6,8}_SUPPORT` wrapper (`gpu/__init__.py:123-164`) — plain-C
   kernel unaffected, but the factory must still call `_patch_nvrtc_cxx17(cp)` before first
   compile (drizzle.py:135-137 precedent) in case backends import before gpu init. No device-lib
   linking; no host `<std>` headers. Plain `extern "C"` `RawModule` suffices (no templates → no
   `name_expressions`).
2. **Compile cache + prewarm [V:29 §2]**: 0.1–2 s first compile per process, then per-device +
   on-disk `CUPY_CACHE_DIR`. Prewarm the kernel in the startup probe (extend
   `_probe_cupy_kernel` or a sibling `_prewarm_warp_kernels`); for the exe, set `CUPY_CACHE_DIR`
   to an app-data dir (never temp) so version bumps don't recompile; never compile inside the
   tile loop.
3. **`__constant__` avoided [T]**: 64 KB limit is trivially fine (192 B) but CuPy RawModule
   symbol-copy friction (`moduleGetGlobal` + `memcpyToSymbol`) buys nothing over a kernel-param
   pointer that L1-caches; use param + optional 192 B `__shared__` staging. Also dodge
   `float4`-style alignment traps: `float3` = 12 B, 4B-aligned, compiles to 3×LDG.E.32 — warp
   covers 384 contiguous B = 3 full transactions, **zero waste**; planar per-channel buffers
   (35 §4.2 note) are the v2 vectorization option, not a PR1 need (prep already emits
   interleaved `(H,W,3)`).
4. **Identity fast-path [M]**: t=0 taps {0,1,0,0} ⇒ kernel exact at integer shifts (probe §1.2;
   tested). An in-kernel per-axis `if (tu == 0.f)` skip is allowed but optional in PR1; the
   host-level "skip warp entirely" aliasing fast-path is deferred — tile/source geometry (−2 px
   pad, even-alignment adjustments `:5268-5284`) makes the crop non-trivial. Virtual-dither
   frames must never take any identity path (they exist to mix FPN).
5. **cv2 border semantics [M, breakthrough]**: BORDER_CONSTANT is **per-tap** (out-of-image taps
   = 0 contribute to neither numerator nor denominator), including center-out-of-range samples
   (u=−0.5 → 0.5 = W(0.5)+W(1.5), measured) — so the kernel needs no center short-circuit and is
   bit-equivalent to the two-remap trick; the center-oob → NaN rule is the pipeline's explicit
   `valid` mask (`:2775-2785`), replicated in-kernel. Documented degenerate case: an isolated
   valid pixel between NaNs can make `den ≤ 0` via negative lobes (e.g. mask {1,0,0,1} at t=0.5 →
   −0.1875) — the `den > 0` test (not `≠ 0`) replicates the CPU `weights > 0` behavior exactly.
6. **WDDM launch batching [V:29 §4.1]**: one launch per (tile,batch) with the frame loop inside —
   replaces 12 `map_coordinates` launches/frame (~48 launches per tile×8 frames today) with 1;
   per-frame launches would re-expose WDDM submission jitter. CUDA-graph replay stays post-fusion
   (29 G7). Streams stay OFF (measured 0%, 29 G8).
7. **Register pressure fallback [T]**: expect ≈28–36 regs (no spills at 255-reg cap); if the
   bench shows occupancy collapse, first drop the outer-frame `#pragma unroll` (keep the 16-tap
   unroll), then fall back to 4-tap fp32 recompute-per-row; fp64 appears nowhere in PR1's kernel
   (accumulation stays in the existing CuPy float64 reductions — §4.4-of-35 rationale preserved).
8. **Dithered-subpixel accuracy [M/34 §2.4]**: the finite-mask num/den must preserve
   flux-conservation: Keys taps sum to exactly 1.0 at every t (probe), `den` renormalizes partial
   windows (edge pixels neither darken nor saturate), and the historical order=1 bilinear loss
   (~7% peak flux, H2-1/R06) is structurally impossible — the kernel *is* the contract. The
   non-dyadic 0.37 px case + pinned cv2 version guards weight-evaluation rounding (cv2 5.0.0 is
   fp32-exact per-tap; 4.x fixed-point paths would fail the test loudly rather than silently).
9. **Bit-exactness scope (parity honesty, 18 §3)**: bitwise claims only for same-device pinned
   runs; kernel-vs-cv2 is a 1e-5-relative tier (fp32 weight-eval rounding); the rn-chain makes
   only the u,v map (hence the NaN/oob mask) bit-identical.

---

## 6. TEST LIST, LOC BUDGET, TELEMETRY

**New/edited tests** (§4.1 table = the full list; plus): extend
`tests/test_registration_geometry.py` with a Keys-vs-cv2 golden-tap vector (contract regression
guard independent of GPU); CI probe compiles the module headlessly (R16/NVRTC-in-CI, 34 G1).

**LOC budgets** (doctrine 26 caps: one algorithm one implementation, small functions; per-file
diff caps from the clean-code doctrine):

| File | Budget |
|---|---|
| `gpu/warp_kernels.py` (NEW) | ≤ 200 LOC (kernel string ≈ 95, wrappers ≈ 80) |
| `backends.py` | net +≤ 120 (new methods; `fused_grbg_batch` refactor must be net-negative where code moves) |
| `fits_stack.py` fused branch | net +≤ 100 (meshgrid deletion offsets) |
| `tests/test_fused_warp_parity.py` (NEW) | ≤ 350 |
| `scripts/probe_pr1_combine_phase.py` (NEW, temporary) | ≤ 120, migrates into `perf/` |
| deleted | `remap_rgb` body (≈ 50) + maps meshgrid block (≈ 22) after parity lands |

**Telemetry fields** (this PR): `gpu_warp_kernel{mode, reason, batch, frames, identity_frames,
compile_ms, launches, warp_contract}`; reuse `oom_fallback`/`gpu_fallback`; new reasons:
`warp_device_buffer_overflow`, `nvrtc_compile_failed`, `rejection_mask_sidecar_host_path`. Stack
header records `warp_contract = "keys-cubic-a=-0.75"` (R06).

---

## 7. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q39-1 | Does the fused kernel absorb `reject_saturated` (excluded from the fused branch, `:5248`)? | saturation-mask arg + parity on M45-like frames | PR1b |
| Q39-2 | Buffered device N-buffer for N ≫ 30 (winsorized-buffered, 825-frame)? | gate math on F50 + N-buffer OOM telemetry rate | §3.3 default |
| Q39-3 | Planar channel layout + LDG.128 (v2) worth it after T2 #2 removes prep intermediates? | bench K1 alone at B=8, 2048-row tiles | v2 |
| Q39-4 | GUI pipeline unify to Keys (retire Lanczos-4/scipy there too)? | A/B FWHM on F50 (34 Q34-2) | separate card |

## 8. Sources

Probe (§1.2, this machine 2026-11-07, cv2 5.0.0/numpy 2.5.4/scipy 1.18.1). Repo: `backends.py`
(627-656 batch pin, 695-751 add_moment_batch, 834-884 remap_rgb, 886-1091 fused_grbg_batch,
1104-1170 moments, 1316-1398 opt_wmean_combine), `fits_stack.py` (1167-1307 _OptWMeanTileCombiner,
2698-2794 CPU warp, 3023-3040 planes warp, 5244-5399 fused branch, 5813-5876 OOM/fallback),
`gpu/__init__.py` (123-238 NVRTC patch + probe), `gpu/registration_gpu.py` (190-233 _SORT8/4
networks, batch sizing), `stacking/drizzle.py` (38-142 RawKernel precedent). Digests 34, 35, 36,
37, 29, 32, 28 (template), 05, 18, 26.
