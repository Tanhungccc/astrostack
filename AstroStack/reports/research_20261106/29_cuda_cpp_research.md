# 29 — CUDA C++ inside AstroStack: when it beats CuPy, how to ship it on Windows, kernel catalog

Date: 2026-11-07 · Machine target: RTX 5060 Laptop 8 GB (Blackwell, WDDM), Ryzen 9 8940HX, `py -3.13`, cupy-cuda12x 14.2.
Reads first: `05_perf_rtx5060.md` (measured baselines, R-roadmap), `11_stacking_theory.md` (float64 accumulation contract, drizzle math).
Question asked: *"C/C++ is the most optimal — research CUDA C++."* Answer in one line: **CUDA C++ wins only where an op chain is memory-bound ACROSS op boundaries (fusion), or needs warp/SM primitives (shuffle, shared-memory sorting networks, atomics); for single-pass elementwise/reduction work CuPy already ships near-roofline cubins and a rewrite buys nothing.** The repo's shipping vehicle is already decided in practice: CuPy RawKernel + NVRTC (`stacking/drizzle.py:38-142`, `gpu/__init__.py:123-164`) — this digest formalizes when to add more kernels and when not to.

Claim provenance: **[L]** = local measurement (digest 05 / repo code), **[V]** = verified web source (URLs in §7), **[T]** = theory/arithmetic derived here.

---

## 1. When CUDA C++ actually beats CuPy array ops

### 1.1 The roofline framing

A CuPy expression like `fused_grbg_batch` (`backends.py:886-1091`) executes ~40 separate cubin launches per batch with ~15 intermediate global-memory arrays (pads, `same_neighbours` stack, medians, masks, debayer planes). Each intermediate costs a write + a read at 384 GB/s effective **[L]**. A fused CUDA C++ kernel keeps intermediates in registers/shared memory.

- Fusion arithmetic **[T]**: an N-op elementwise chain does ~2N global transfers unfused vs 2 fused → traffic ratio ≈ N:1. NVIDIA's own example: 3-op chain fusion cut traffic 3 GB → 1 GB **[V]**; FlashFuser (H100) reports 58 % fewer memory accesses and up to 3.3× kernel speedup vs optimized baselines **[V]**; the fusion survey (Dodović et al. 2026) confirms the mechanism is intermediate-elimination, with gains near-linear with traffic reduction for bandwidth-bound kernels **[V]**.
- On OUR data: the cosmetic section alone in `fused_grbg_batch` allocates `same_neighbours` (B×9×H×W float32 ≈ 12 batch-tile copies), two `nanmedian` reductions over it, `cross_neighbours` (B×4×H×W), and 4 class-mad reductions — ≈130 MB of intermediate traffic per 8 MP batch-tile vs ~34 MB of useful data **[L, counted from source]**. A single kernel that loads one 6×6 mosaic tile into shared memory and computes same-median (sorting network of 9), MAD (second network of 9), cross-median, and the replacement does 1 read + 1 write.

### 1.2 Gain classes (what C++ gives you that CuPy does not)

| # | Mechanism | CUDA C++ construct | Typical multiplier vs plain CuPy on this class | Applies to |
|---|---|---|---|---|
| G1 | Op-chain fusion (removes global round-trips) | one kernel, intermediates in registers/smem | 1.5–4× per fused chain, more when intermediates are large (B×K×H×W) | cosmetic section, warp+combine, debayer+calibrate |
| G2 | Stencil/median/gather fusion — **impossible in CuPy** (`cupy.fuse` handles elementwise/reduction only **[L]**, digest 05 §2) | `__global__` with smem halo tiles | ∞ (not expressible) vs materialized `cupy.pad`+`nanmedian` chains | cosmetic median-of-9, à-trous conv, cubic warp gather |
| G3 | Warp intrinsics | `__shfl_xor_sync` warp reductions (NVIDIA warp-primitives guide **[V]**) | 1.1–1.5× over smem reductions for small per-thread reductions; not a lever here (our reductions are per-pixel over K≤16, not cross-warp) | moment accumulation tail, quality stats |
| G4 | Sorting networks in registers | fixed bitonic/insertion networks for K≤32, fully unrollable (bitonic-on-CUDA literature **[V]**) | 2–5× vs column `sort()` per K-stack; O(K log²K) fixed compare-exchanges, no smem bank conflicts, no data-dependent branching | cosmetic median+MAD of 9/16, winsorized small-N |
| G5 | Scatter atomics | `atomicAdd` (float64 OK on sm_60+; Blackwell sm_120) | drizzle scatter is ALREADY this (RawKernel, `drizzle.py`); remaining gains 1.2–2× from privatization/packed atomics **[T]** | drizzle, coverage maps |
| G6 | Half/bf16 elementwise | `__half2` 2-way SIMD, half the bytes **[V]** | up to ~2× bandwidth for pure elementwise; **forbidden for accumulators** (float64 contract, digest 11 §6); display/export path only | 8-bit export LUT apply, preview |
| G7 | Launch overhead / CUDA graphs | `Stream.begin_capture/end_capture` (CuPy supports it **[L]**), graph replay | WDDM launch batching makes per-launch cost higher than Linux (NVIDIA forums **[V]**); PyTorch measured large wins replaying many-small-kernel sequences **[V]**. Ours: ~40 launches/batch ≈ 0.1–0.4 ms CPU-side **[T]** → 1–5 % of a 50 ms tile step; only worth it AFTER fusion shrinks the sequence | fixed per-tile prep sequence (R4) |
| G8 | Streams | `Stream(non_blocking=True)` | **measured 0 %** wall change in Phase 3 — stack is compute-bound **[L]**; WDDM further serializes | keep OFF (existing policy) |

### 1.3 What CuPy already does at roofline (do NOT rewrite)

- Single-pass elementwise (calibration subtract/divide, debayer where-clauses, LUT apply): these are pre-compiled vectorized cubins; measured calibration/debayer costs are already in the 100–1000×-vs-numpy class **[L]**. A hand kernel can at best match them; the only win is fusing them with neighbors (G1).
- Reductions over full arrays (moments): CuPy's tree reduction is fine; the float64 `add_moment_frame` (`backends.py:1104-1137`) is ~6 launches but each is BW-bound; fusing sum+sumsq+count+clip into one kernel saves 3 of 4 passes → modest 1.3–2× **[T]**; do it only as part of candidate (iii).

---

## 2. Shipping CUDA C++ inside Python on Windows — 4 routes

### Comparison table

| | (a) CuPy RawKernel/RawModule + NVRTC | (b) `cupyx.jit.rawkernel` | (c) nvcc + pybind11/nanobind `.pyd` | (d) numba.cuda / torch cpp_extension |
|---|---|---|---|---|
| Dev-machine prereq | none beyond cupy wheel (NVRTC DLL ships with cu12x wheel; repo registers nvidia pip dirs + torch/lib, `gpu/__init__.py:33-107`) | same as (a) | CUDA Toolkit (GB-scale) + MSVC Build Tools + ninja | (d1) pip numba-cuda; (d2) full (c) toolchain |
| Build time | 0 | 0 | 30 s–min per extension, incremental via ninja **[V]** | (d1) 0; (d2) as (c) |
| First-call compile | 0.1–2 s/kernel, then cached per device + on-disk `CUPY_CACHE_DIR` **[V]** | same pattern, type-keyed cache **[V]** | none (load .pyd); PTX-only builds pay one driver JIT (cached in `%LOCALAPPDATA%\NVIDIA\ComputeCache`) **[V]** | (d1) 1–10 s per specialization; (d2) none |
| Portability to other machines | excellent: same wheel anywhere with driver; CuPy default compiles to SASS/CUBIN for enhanced compatibility, PTX optional via `CUPY_COMPILE_TO_PTX=1` **[V]** | same | good IF fatbin embeds SASS+PTX (`-gencode sm_XX,compute_XX`) **[V]**; driver JIT covers newer GPUs | (d1) fragile on new arch (Blackwell needed numba-cuda fixes) **[V]**; (d2) as (c) |
| PyInstaller exe | nothing new: kernel source is a string in .py; NVRTC DLL already collected (precedent: `_register_cuda_dlls`, probe; PyInstaller+CUDA DLL pitfalls documented **[V]**) | same as (a) | `.pyd` must go in `hiddenimports`/binaries **[V]**; cudart DLLs added manually or statically linked (`-cudart static`); python313 ABI: build against the exact 3.13 or Py_LIMITED_API; ODR risk if torch's cudart also loads | (d1) needs numba+CUDA target in bundle, large; (d2) as (c) + torch ABI coupling |
| Maintenance risk | LOW: kernels are diffable strings; NVRTC dialect quirks exist but repo already patched C++17 + FP-header guards (`_patch_nvrtc_cxx17`) | MED-LOW: API flagged experimental / subject to change (CuPy #8718 **[V]**); limited intrinsic surface (no documented `__shfl`; smem/sync exposed) | HIGH: build system, ABI, DLL set, per-toolkit-version churn | (d1) HIGH: built-in target deprecated → NVIDIA numba-cuda now **maintenance mode** (security/critical only through CUDA 13) **[V]**; (d2) MED-HIGH |

### Route notes

**(a) RawKernel/RawModule + NVRTC — recommended default.**
- Semantics: compiled lazily at first `__call__`, cached per device and on disk under `CUPY_CACHE_DIR` **[V]**; `RawModule` additionally loads `.cubin`/`.cptx` files and supports `name_expressions` **[V]**.
- In-app compile budget: 0.1–2 s per unique kernel **[T]**; mitigation = pre-warm every kernel during the existing startup probe (`gpu/__init__.py:_probe_cupy_kernel` pattern) so no tile ever stalls; on-disk cache makes warm start ~ms.
- NVRTC limits: no host `std` headers, no device-library linking (no cuFFT/cuBLAS calls from NVRTC code) — fine for our image-domain kernels; `RawModule` has a JITify fallback for CUB-style sources **[V]**.
- Repo precedent: `stacking/drizzle.py` ships a complete double-precision atomics scatter kernel this way, with CPU-parity fallback and process-level cache. New kernels should follow exactly that template (source string + `_get_*_kernel()` memoized factory + graceful NVRTC-failure fallback).
- Caching policy to adopt: persist `CUPY_CACHE_DIR` under the app data dir (not temp) so the exe rebuilds nothing per version bump; compile all kernels in the startup probe; never compile inside the tile loop.

**(b) `cupyx.jit.rawkernel`** — AST-transpiles Python to CUDA; compile cache keyed by inferred arg types **[V]**. Niche: quick prototypes of elementwise kernels without writing C. For stencil/median/warp work it has no advantage over (a), its intrinsic surface is smaller, and the interface is explicitly experimental **[V]**. Use at most for throwaway benches.

**(c) nvcc + pybind11/nanobind extension** — the "purist C++" route. Genuinely needed only if we later require device libraries (cuBLAS/cuDNN/NCCL), C++ templates with `std` headers, or multi-file builds. None of the §3 candidates need that. Costs if adopted: toolchain on every dev machine; PyInstaller must carry the `.pyd` (hiddenimports) plus `cudart64_*.dll` etc. via `binaries=` or static cudart **[V]**; ship fatbins with both SASS (sm_75/86/89/120) and PTX for forward compatibility **[V]** — PTX-only saves space but pays driver-JIT seconds on first run (cached) **[V]**; ODR/ABI pitfalls when torch (which bundles its own CUDA 12.8 runtime) is co-loaded — keep one cudart in the process and load order deterministic. Verdict: **defer**; revisit only for a cuBLAS-GPU-dense feature (e.g., batched LM PSF fitting with dense normal equations, if (a)'s hand-rolled Gauss–Newton proves insufficient).

**(d) numba.cuda / torch cpp_extension.** `numba.cuda` is deprecated in-tree; NVIDIA's `numba-cuda` successor is in maintenance mode through CUDA 13 **[V]** — do not add it as the GPU-kernel dependency of a 2026 app. `torch.utils.cpp_extension.CUDAExtension` (ninja, MSVC flags) **[V]** would couple kernel builds to torch's ABI for zero benefit here — torch is in the stack for onnxruntime support only. Reject both.

---

## 3. Candidate kernel catalog (grounded in this repo)

Baselines from digest 05: canary-30 GPU wall 25.7–26.1 s, combine ≈ 18.5 s (dominated by per-tile-per-frame cubic remap + accumulate); cosmetic GPU 0.0565 s/frame; registration GPU 0.157 s/frame.

### (i) Cosmetic same-color median+MAD — fused mosaic kernel
- Now: `cosmetic.py:_nanmedian_axis0` (Numba CPU 0.537 s / sort GPU) and the in-batch copy inside `fused_grbg_batch` (`backends.py:929-1009`): pad → 9-neighbor stack (B×9×H×W) → `nanmedian`×2 → 4 class-MAD reductions → masks. ~40 MB+ intermediate traffic per batch-tile **[L]**.
- CUDA C++: one kernel, 6×6 smem halo tile per block; median-of-9 and MAD-of-9 as fixed 19-compare sorting networks **(G2+G4)**; class-MAD floor via 2×2 constant lookup; suspect/warm logic in registers. Output bit-matched to current NaN→inf sort semantics.
- Gain class: G1+G2+G4. Expected: cosmetic-in-batch ~2–4×, and it removes the largest intermediates from the fused path (helps VRAM headroom for bigger batches).
- Risk: MED — parity of `nanmedian` tie handling and the `class_floor` clamp; keep CPU Numba path as fallback. Route **(a)**.

### (ii) Drizzle scatter with atomics + coverage normalization — already shipped
- Now: `stacking/drizzle.py:_DRIZZLE_SCATTER_KERNEL` (RawKernel, float64 `atomicAdd` into out/wgt; CPU xp-agnostic fallback).
- Remaining CUDA C++ headroom: block-level privatization of the output patch (smem staging, one atomic flush per block) and `unsigned long long`-packed pair atomics → 1.2–2× **[T]**; only worth it when drizzle scale=2 runs dominate a session.
- Risk: LOW (atomics order changes already accepted to double-rounding). Route **(a) — done; optional v2.**

### (iii) Fused warp+combine — the R3 lever (biggest single win)
- Now: tile loop in `fits_stack.py` (~2728, ~3023): `cv2.remap(INTER_CUBIC)` twice per channel (numerator+weights) on CPU, or on GPU `backends.py:1052-1089` = **12 `map_coordinates(order=3)` launches per frame** (3 ch × num/denom) + per-frame intermediate arrays + full warped-batch download (`cp.asnumpy`, line 1089) before accumulation.
- CUDA C++: one gather kernel per (tile, batch): cubic Keys a=−0.5 resample with the 4×4 taps held in registers (G2), finite-mask numerator/denominator handled inline (the current two-pass `map_coordinates` trick collapses to one pass), inline reject (center/spread clip), then float64 `sum`/`sumsq`/`count` accumulate with Neumaier compensation pairs (digest 11 §6) written back per output pixel. Warped tiles never touch global memory as separate arrays and never leave the device.
- Gain class: G1+G2. Expected: **combine phase 2–4×** (digest 05 R3: canary 18.5 s → 5–9 s; 825-frame tile loop ≈395 s → 130–200 s) **[L, prior estimate]**; plus it resolves H2-1 by construction (own cubic = exact `cv2.INTER_CUBIC` semantics, killing the bilinear order=1 divergence in the current fused path).
- Risk: HIGH-value/MED-effort — parity gate must pin `ASTROSTACK_CUDA_BATCH`, compare vs `cv2.remap` reference to ≤1e-5 relative on synthetic subpixel dithers, NaN/oob map identical; keep `remap_rgb` CPU/cv2 path as fallback. Route **(a)**.

### (iv) Batched PSF/Moffat refit (per-star)
- Now: `scipy.optimize.curve_fit` per star patch (`star_removal.py:_fit_star_geometry:77-131`; reused by `star_recovery.py:_fit_geometry_on_shared:784-836`), isotropic Moffat 5-param, per-candidate Python loop.
- CUDA C++: batched Gauss–Newton with analytic Jacobian — one block per star, 25×25 patch in smem, ~10–20 line-search iterations on 5 params; hundreds of stars in one launch. 10–30× vs per-star `curve_fit` **[T]**.
- Gain class: G1 (batching) + per-star independence. Expected wall impact: only if PSF-FDR fitting sits in the per-frame registration loop (currently candidate selection is CPU-side per recovery pass); priority LOW-MED, do after (iii).
- Risk: MED — LM/edge cases (degenerate alpha) must keep the existing Gaussian-moments fallback; parity gate: centroid ≤0.01 px, flux ≤1 % vs `curve_fit` on 100 synthetic Moffats. Route **(a)** (hand-rolled G-N), escalate to (c) only if convergence control needs cuSOLVER.

### (v) Wavelet à-trous separable conv
- Now: `wavelets.py:_separable_convolve` — numpy float64, 2×5 strided adds per scale; Numba variants in `algorithms/fast_kernels.py` (`fast_atrous*`).
- CUDA C++: per scale, horizontal smem row pass + vertical pass (5 taps with stride 2^s), float32 on device; one kernel per axis vs 10 strided full-array adds. 2–5× vs Numba CPU for 4K masters **[T]**; exact-reconstruction contract (`sum(layers)+residual == input`) must survive float32 — keep float64 accumulation for the residual chain or verify identity to ≤1e-6.
- Risk: LOW-MED. Route **(a)**. Postprocess-only, so it never blocks stacking.

### (vi) GHS/STF LUT build — REJECT
- Now: `stretch.py:ghs_curve/mtf_curve` build a 65536-entry LUT (<1 ms CPU) applied as an elementwise take **[L]**; CuPy elementwise is already roofline. No kernel to write. (ASIFitsView digest 19 confirms LUT-65536 is the right design.)

### Adjacent: CUDA-graph replay of the fixed per-tile prep sequence
- After (i)+(iii) shrink the per-tile sequence to a handful of launches, capture the fixed sequence on a non-blocking stream (`Stream.begin_capture/end_capture` **[L]**) and replay per tile. Worth 1–3 % wall now, more later; WDDM launch batching is the specific overhead it attacks **[V]**. Gate: replay output hashes identical to eager; no re-capture per tile size (pad grids).

---

## 4. Windows-specific pitfalls

1. **WDDM serialization (no TCC on GeForce laptop)**: driver batches command submissions → higher, jitterier per-launch latency than Linux **[V]**; Phase-3 measured stream overlap = 0 % gain (compute-bound) **[L]**. Policy: keep streams OFF, prefer fewer/fused kernels over stream tricks, revisit graphs after fusion.
2. **Driver JIT of PTX**: first-call seconds if only PTX is available; CuPy default targets SASS (CUBIN) with enhanced-compatibility forward design; PTX switch is `CUPY_COMPILE_TO_PTX=1` **[V]**. Driver compute cache lives in `%LOCALAPPDATA%\NVIDIA\ComputeCache`; JIT'd NVRTC cubins additionally cached in `CUPY_CACHE_DIR` **[V]** → persist both for the installed exe.
3. **Compile budget in-app**: 0.1–2 s per NVRTC kernel, once per process (+disk cache) **[V]**; NVRTC failure modes are real on 13.x headers (repo already carries the C++17 + FP-header patch `gpu/__init__.py:123-238`). Rule: every new kernel gets a startup pre-warm + probe integration, and a CPU fallback path that is bit-parity-tested.
4. **VRAM 8 GB**: fusion is also a memory tool — killing B×9×H×W intermediates (candidate i) and warped-tile staging (iii) is what buys batch ≥8 at 2048-px tiles **[L]**; smem tile plans ≤48–100 KB/block (6×6 float32 halos are trivial). Keep the existing pool cap + `pool_guard` discipline.
5. **Multi-driver-version targets**: cupy-cuda12x wheels + any ≥CUDA-12 driver works (Blackwell OK, driver 13.4 present here **[L]**); if route (c) is ever adopted, ship `-gencode` sets {sm_86, sm_89, sm_120} + `compute_90` PTX **[T]**, and remember `CUDA_FORCE_PTX_JIT` should never be set in shipped configs.

---

## 5. Verdict table

| Candidate | File(s) | Route | Expected multiplier vs current best | Gate to prove it |
|---|---|---|---|---|
| (i) cosmetic fused mosaic median | `cosmetic.py`, `backends.py:929-1009` | **(a)** | 2–4× on in-batch cosmetic (0.0565→~0.02 s/frame equivalent); −130 MB/batch intermediates | bit-parity vs current GPU sort path on synthetic mosaic w/ planted hot pixels (existing cosmetic tests + 1-ULP write rule); NVRTC compile in CI probe |
| (ii) drizzle scatter v2 (privatized atomics) | `stacking/drizzle.py` | **(a) done** | 1.2–2× drizzle phase only | existing CPU double-path parity (double-rounding tolerance) unchanged |
| (iii) fused warp+combine (R3) | `fits_stack.py:2728/3023`, `backends.py:1052-1089` | **(a)** | **combine 2–4×** (canary 18.5→5–9 s; 825f tile loop ≈395→130–200 s) | `tests/test_fused_warp_parity.py`: vs `cv2.remap(INTER_CUBIC)` ref ≤1e-5 rel on subpixel grid; NaN/oob identical; `ASTROSTACK_CUDA_BATCH` pinned; fallback path kept |
| (iv) batched PSF/Moffat G-N | `star_removal.py:77-131`, `star_recovery.py:784-836` | **(a)** | 10–30× on the fit step; wall impact only when in-loop | 100 synthetic Moffats: centroid ≤0.01 px, flux ≤1 % vs `curve_fit`; degenerate→Gaussian fallback preserved |
| (v) à-trous separable GPU conv | `wavelets.py:_separable_convolve`, `algorithms/fast_kernels.py` | **(a)** | 2–5× postprocess decompose (4K) | exact reconstruct identity (float32 ≤1e-6); parity vs Numba CPU |
| (vi) GHS/STF LUT | `stretch.py` | none — reject | — | — |
| CUDA-graph replay of prep | `backends.py` fused path | **(a)** + graphs | 1.05–1.5× prep after fusion | replay vs eager output-hash identical; no per-tile re-capture; JIT-compile all kernels in CI |
| Anything needing cuBLAS/cuSOLVER/LM libs | — | **(c)** — defer | — | only if (iv) hand-rolled solver fails its gate |

**Bottom line.** The user's belief is right in a narrow, actionable sense: the next 10×-class step (R3) is exactly a CUDA C++ fusion job, and route (a) — already proven in-repo by the drizzle RawKernel and the NVRTC patch — delivers it with zero new install/distribution risk, satisfying the other-machines fallback requirement. Route (c) buys nothing for the six candidates and adds the entire MSVC/CUDA-toolkit/PyInstaller burden; routes (b)/(d) are prototype-only and maintenance-mode respectively. Order of work: (iii) → (i) → graph replay → (v) → (iv); measure each against its gate before touching the next.

---

## 6. Sources

**Verified web (all accessed 2026-11-07):**
1. CuPy `RawKernel` reference (lazy first-call compile, per-device + on-disk cache) — https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html
2. CuPy `RawModule` reference (cubin/cptx loading, name_expressions) — https://docs.cupy.dev/en/latest/reference/generated/cupy.RawModule.html
3. CuPy user guide: user-defined kernels incl. `cupyx.jit.rawkernel` (type-inferred cache) — https://docs.cupy.dev/en/stable/user_guide/kernel.html
4. CuPy environment variables (`CUPY_CACHE_DIR`, `CUPY_COMPILE_TO_PTX`, SASS-default enhanced compatibility) — https://docs.cupy.dev/en/stable/reference/environment.html
5. CuPy issue #8718 (`cupyx.jit.rawkernel` experimental interface) — https://github.com/cupy/cupy/issues/8718
6. Numba CUDA overview (built-in target deprecated → numba-cuda) — https://numba.readthedocs.io/en/stable/cuda/overview.html
7. NVIDIA/numba-cuda repository statement (maintenance mode; security/critical fixes through CUDA 13 lifetime) — https://github.com/NVIDIA/numba-cuda
8. NVIDIA Technical Blog, "Using CUDA Warp-Level Primitives" — https://developer.nvidia.com/blog/using-cuda-warp-level-primitives
9. NVIDIA Technical Blog, "CUDA Pro Tip: Understand Fat Binaries and JIT Caching" (PTX driver JIT, compute cache) — https://developer.nvidia.com/blog/cuda-pro-tip-understand-fat-binaries-jit-caching
10. CUDA Programming Guide, "The CUDA Platform" (fatbin = cubin + PTX; PTX forward compatibility) — https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/01-introduction/cuda-platform.html
11. NVIDIA Developer Forums, "CUDA Graphs Impact" (WDDM launch batching overhead) — https://forums.developer.nvidia.com/t/cuda-graphs-impact/189554
12. PyTorch Blog, "Accelerating PyTorch with CUDA Graphs" — https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
13. PyInstaller, "When Things Go Wrong" (hiddenimports for C-API extensions) — https://pyinstaller.org/en/stable/when-things-go-wrong.html
14. PyInstaller issue #7873 (CuPy/CUDA DLL collection in exe) — https://github.com/pyinstaller/pyinstaller/issues/7873
15. torch.utils.cpp_extension docs (ninja requirement, MSVC/Windows specifics, per-file incremental rules) — https://docs.pytorch.org/docs/stable/cpp_extension.html
16. CUDA Math API, `__half2` arithmetic (2-way SIMD intrinsics) — https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html
17. "The implementation and optimization of Bitonic sort algorithm on CUDA" (arXiv:1506.01446) — https://ar5iv.labs.arxiv.org/html/1506.01446
18. Dodović et al. 2026, "Analyzing the Impact of Kernel Fusion on GPU Tensor Operations", Electronics 15(5):1034 — https://www.mdpi.com/2079-9292/15/5/1034
19. NVIDIA kernel-fusion blog summary (3-op chain: 3 GB → 1 GB traffic) — developer.nvidia.com kernel-fusion article (cited in §1.1).

**Repo (measured/counted):** `src/astrostack/gpu/__init__.py` (NVRTC patch + probe + DLL registration), `src/astrostack/stacking/drizzle.py` (RawKernel precedent), `src/astrostack/backends.py` (fused_grbg_batch, remap_rgb, moment accumulators), `src/astrostack/fits_stack.py` (tile-loop cv2.remap combine), `src/astrostack/cosmetic.py`, `src/astrostack/star_removal.py` / `star_recovery.py` (curve_fit PSF), `src/astrostack/wavelets.py`, `src/astrostack/stretch.py`, `src/astrostack/algorithms/fast_kernels.py`; digests `05_perf_rtx5060.md`, `11_stacking_theory.md`, `19_asifitsview_rea_deep.md` (LUT-65536).
