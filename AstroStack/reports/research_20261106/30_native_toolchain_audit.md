# 30 — Native toolchain audit + 2026-11-05 "naive C −10x" re-explanation (AI2, 2026-11-07)

Machine: Ryzen 9 8940HX (16C), RTX 5060 Laptop 8 GB (CC 12.0), Windows 10.0.26300, `py -3.13`. Read-only probes; NVRTC probe run once (tiny elementwise, no pytest/stacks).

## 1. Toolchain reality (measured this session)

| Component | Status | Detail |
|---|---|---|
| nvcc | **INSTALLED** | CUDA **13.4, V13.4.92** at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe`; `CUDA_PATH` set (machine+user) to the same |
| MSVC (cl.exe) | **INSTALLED** | VS 2022 **BuildTools**, toolset **14.44.35207**; `cl.exe` present at `...\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe` (vswhere `-requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64` resolves) |
| CUDA driver | 617.42 | `nvcuda.dll` FileVersion `32.0.16.1742` ("NVIDIA CUDA Driver, Version 617.42"); supports CUDA 13 toolkit |
| cupy-cuda12x 14.2.0 runtime DLLs | pip, not bundled | the cupy wheel ships **no** cudart/nvrtc DLLs; NVRTC comes from pip `nvidia-cuda-nvrtc-cu12 12.9.86` (`nvrtc64_120_0.dll`, + alt/builtins), cudart from `nvidia-cuda-runtime-cu12 12.9.79` (`cudart64_12.dll`), plus `nvidia-cuda-nvcc-cu12 12.9.86`; torch/lib (CUDA 12.x) registered as fallback by `_register_cuda_dlls` (`src/astrostack/gpu/__init__.py:33-107`). Nothing in `C:\Windows\System32`. Note: bare `import cupy` warns "CUDA path could not be detected" but works once astrostack's registration runs |
| NVRTC compile probe | **PASS** | `gpu_available()=True`, reason `None`, device "RTX 5060 Laptop GPU (8123 MB, CC 12.0, CuPy 14.2.0)"; `_probe_cupy_kernel` returns None. C++17 patch (`_patch_nvrtc_cxx17`, lines 123-164) + FP-header guard active |

**Bottom line: a FULL C/C++/CUDA build toolchain (nvcc 13.4 + cl 14.44) exists on this machine today.** The 2026-11-05 failure was not a permanently missing compiler; per the archived record the extension was "never importable/verified" — the build/verify step itself failed or was never completed (CMake/MSVC/CUDA setup churn, `docs/archive/STATUS.md:155`), and the decision was made on a standalone naive-C benchmark instead.

## 2. Re-explaining the 2026-11-05 "naive C −10x vs NumPy"

On-record evidence (3 places, no bench log kept):
- `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md:17`: "Local measurements (AstroStack): **native C (naive) robust MAD is ~10x SLOWER** than NumPy; CuPy gaussian 38x vs CPU; median-filter 51 12.3x vs CPU." and :11 "naive scalar C can be <20% of achievable"; :87 "Do NOT port to C just because it is C (measured trap: naive C −10x)."
- Commit `3795e7c` (2026-11-05) message: "the C extension was never importable/verified (**benchmarked naive C 10x slower than NumPy**)."
- `docs/08_PROGRESS.md:47`: "không build/không dùng (benchmark naive C −10× vs Numpy)" (did not build/did not use it).

**Workload**: robust **MAD** (median absolute deviation), ported from Siril (`src/native/src/statistics.c`, retrievable at `git show 3795e7c~1:AstroStack/src/native/src/statistics.c`). The exact reason it lost is visible in that file:

```c
static float quickselect_median(float *data, size_t n) {
    ...
    /* Use qsort for simplicity (can optimize later with nth_element) */
    qsort(data, n, sizeof(float), compare_float);
    return median_from_sorted(data, n);
}
```

MAD needs two medians (median(x), then median(|x−m|)); the naive C did two full **`qsort` passes with a function-pointer comparator** — O(n log n), one indirect call per compare, no SIMD, no parallelism. NumPy's `np.median`/`np.partition` uses **introselect, O(n)**, no comparator callbacks, plus vectorized `np.abs`. So the measured statement is more precise than "C is slower": **naive qsort-based scalar C lost to NumPy's algorithmically-better, callback-free tuned C library on a selection op.** Strictly, median is selection-bound (not a pure bandwidth op) — the loss is algorithmic (O(n log n) + indirect-call overhead vs O(n) introselect), not merely "scalar vs SIMD". The digest's own framing (:14 "Python+NumPy ... the speed IS C/Fortran") supports this. Conclusion stands: not an indictment of C, of *that* C.

## 3. Headroom inventory

JIT kernel usage today (exhaustive grep): `src/astrostack/stacking/drizzle.py:138` — the only production `cp.RawKernel` (drizzle_scatter, float64 atomicAdd); `src/astrostack/gpu/__init__.py:187` probe kernel + `_patch_nvrtc_cxx17`; `src/astrostack/backends.py:515` flag comment only. **No RawModule/ElementwiseKernel/ReductionKernel**; cosmetic GPU path uses built-in pad/sort/nanmedian, not custom kernels.

| Op | State file:line | Measured now | Theoretical headroom | Verdict (reports/perf_cpu_gpu + digest 29) |
|---|---|---|---|---|
| Fused warp+combine (cubic gather + accumulate on device) | `fits_stack.py:2728/3023`, `backends.py:1052-1089` | combine ≈18.5 s canary-30 | **2–4×** (18.5→5–9 s) | **≥2x headroom — top lever (R3)** |
| Cosmetic fused mosaic (6×6 smem tile, median-of-9 + MAD sorting networks) | `backends.py:929-1009`, `cosmetic.py` | 0.0565 s/frame GPU (34.6× vs old, 9.5× vs Numba) | **2–4×** in-batch; −130 MB intermediates/batch-tile | **≥2x headroom** |
| À-trous separable conv on GPU | `wavelets.py:_separable_convolve`, `algorithms/fast_kernels.py` | Numba 0.62 s/plane | **2–5×** (4K) | **≥2x headroom** (postprocess-only) |
| Batched PSF/Moffat Gauss-Newton | `star_removal.py:77-131`, `star_recovery.py:784-836` | per-star `curve_fit` loop | 10–30× on fit step | ≥2x step-level, LOW-MED wall priority |
| Drizzle scatter v2 (privatized atomics) | `stacking/drizzle.py:138` | RawKernel already | 1.2–2× | borderline, only if drizzle dominates |
| Moment accumulation fusion | `backends.py:1104-1137` | 6 BW-bound launches | 1.3–2× | borderline, fold into (iii) |
| CUDA-graph replay of per-tile prep | `backends.py` fused path | ~40 launches/batch | 1.05–1.5× | only AFTER fusion |
| Calibration/debayer/LUT elementwise, full-array reductions | `backends.py`, `stretch.py` | pre-compiled CuPy cubins, 100–1000× vs numpy | ~1× | **at bandwidth roof — do NOT rewrite** (GHS/STF LUT explicitly REJECT, digest 29 §3.vi) |
| Streams | Phase 3 | 0 % wall change | 0 | at roof (compute-bound), keep OFF |
| Tile read/prefetch | `PHASE3_RESULTS.md:13,44` | 0.66–0.73 s ≈ 2.7 % GPU wall | nothing to hide | at roof |
| GPU registration | `PHASE4:38`, `PROFILE_REGISTRATION:66` | 0.151 s/frame, 13× vs CPU (5.7× phase) | — | healthy |

## 4. What the full nvcc route (c) would need

Today nothing — every §3 candidate is NVRTC-class. If ever adopted (only for cuBLAS/cuSOLVER-heavy features, e.g. batched LM PSF fitting if hand-rolled Gauss-Newton fails its gate), this machine already has nvcc 13.4 + cl 14.44; you would add ninja + pybind11/nanobind, build a `.pyd` against exact python 3.13 (or Py_LIMITED_API), ship fatbins with `-gencode` SASS {sm_86, sm_89, sm_120} + `compute_90` PTX for other machines, put the `.pyd` in PyInstaller `hiddenimports`/`binaries=` with cudart (`-cudart static` or explicit DLLs), keep exactly one cudart in the process to avoid ODR conflicts with torch's bundled CUDA runtime, and carry a build system + per-toolkit-version maintenance burden (digest 29 §2 verdict: **defer, HIGH maintenance risk**). Route (a) RawKernel/NVRTC — already proven in-repo by drizzle and the C++17 patch — delivers all six candidates with zero new install/distribution risk; order of work: (iii) fused warp+combine → (i) cosmetic mosaic → graph replay → (v) à-trous → (iv) batched PSF, each gated by parity tests.

## Probe transcript (evidence)

```
nvcc: release 13.4, V13.4.92 (C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe)
vswhere → C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools (MSVC 14.44.35207, cl.exe verified)
nvcuda.dll → 32.0.16.1742 / "NVIDIA CUDA Driver, Version 617.42"
cupy 14.2.0 dir: no cudart*/nvrtc* DLLs; pip nvidia-cuda-{nvrtc,runtime,nvcc}-cu12 12.9.x provide them
NVRTC probe: gpu_available=True, reason=None, RTX 5060 Laptop 8123 MB CC 12.0
```
