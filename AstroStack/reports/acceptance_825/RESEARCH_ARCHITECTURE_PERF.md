# Architecture & performance decision digest (2026-11-05)

Three parallel research agents (verified sources, 30+ URLs) + local benchmarks
on this machine (RTX 5060; py 3.13). Decision support for: keep Python
backbone vs move algorithms to C/C++; CPU-only strategy.

## 1. Language/runtime reality (evidence)

| Runtime | Typical speed (tuned C = 1.0x) | Caveat |
|---|---|---|
| C/C++ tuned | 1.0x | only with OpenMP/SIMD/tiling; naive scalar C can be <20% of achievable |
| Rust | ~1.04x C | safety, not speed |
| Julia | ~0.7–2.1x C | JIT warm-up |
| Python+NumPy (vectorized) | ~1.2–3x C | the speed IS C/Fortran (OpenBLAS/MKL, introselect O(n) median, introsort) |
| CuPy/CUDA | 6–100x+ on large arrays | kernel launch ~3–10µs: thousands of small kernels LOSE to CPU |

Local measurements (AstroStack): native C (naive) robust MAD is ~10x SLOWER
than NumPy; CuPy gaussian 38x vs CPU; median-filter 51 12.3x vs CPU.

Core conclusion: **languages don't ship math — libraries do.** "C is always
fastest" is false; *tuned* C is fastest, and NumPy already contains tuned
C/Fortran.

## 2. CPU-only optimization plan (agent 1)

Priority-ordered:
- Stage 0 thread hygiene: OPENBLAS_NUM_THREADS / OMP_NUM_THREADS = physical
  cores; threadpoolctl limits in workers → 1.5–3x on BLAS stages.
- Stage 1 data plumbing: float32 contiguous C-order; out=/views; NumExpr for
  multi-term per-pixel expressions → 1.3–2x.
- Stage 2 replace hot kernels with Numba (cache=True, parallel=True):
  median O(1) histogram (Huang/Perreault) 164s→~1–2s; a-trous separable;
  fused rejection maps; PSF fit guvectorize → 5–20x overall.
- Stage 3 coarse parallelism: Numba native threads preferred over ProcessPool
  on Windows (no fork; 100MB pickling).
- Recommendation: **Numba** (pure-Python dependency, py3.13/numpy2 ok);
  Cython/pybind11 only if Numba hits limits.

## 3. CPU-only astro pipeline budget (agent 3)

| Frames | Registration (FFT parallel) | Stacking (tiled parallel) | Total (mid-range CPU) |
|---|---:|---:|---:|
| 50 | ~0.5–1 min | ~0.5–1.5 min | ~1–3 min |
| 150 | ~1.5–3 min | ~1.5–4 min | ~3–7 min |
| 825 | ~8–15 min | ~8–20 min | ~15–35 min |

After applying 1–4: expected ~2–4x better (150 ≈ 1–2 min; 825 ≈ 10–20 min),
i.e., within ~2–4x of Siril/DSS class.

Highest-leverage changes:
1. pyFFTW (threaded FFTW — exactly what Siril uses) → 2–3x on registration.
2. ProcessPool for registration (numpy FFT does not release GIL) → 4–8x.
3. Two-stage hierarchical registration (coarse 1/4 → fine) → ~2x + robust to
   the measured 60px Seestar shifts.
4. Precompute/warp map once per frame pair (shared R/G/B).
5. FITS memmap; cache registration outputs (DSS-style).

## 4. Hybrid architecture patterns (agent 2)

- Evidence: SciPy ~33% native (Cython/meson), OpenCV ~93% (C++ headers),
  PyTorch ~22% (pybind11), astropy ~30% (Cython over ERFA/wcslib),
  scikit-image ~12% (Cython), SEP ~84% (Cython over C), astroalign 0%
  (pure vectorized NumPy!).
- Every mature project keeps the **Python shell** (orchestration/I-O/tests)
  and only hot kernels are native.
- Binding: pybind11 best for existing C++ code (our src/native is already
  pybind11+CMake+CUDA). Cython when writing kernels fresh in Python syntax.
- Methodology (sklearn): profile first; port one kernel at a time; keep
  NumPy as gold-standard oracle; benchmark gate before accepting native.
- Packaging: scikit-build-core (CMake/PEP517) natural next step; ship CPU-only
  wheels; CUDA extras opt-in (cupy pattern).
- Backend dispatch: extend create_backend to "native" with resolution order
  user flag > env > probe(extension, cupy, numpy). CuPy remains the
  performance reference; native only wins when it beats it on the gate.

## 5. Unified recommendation

1. **Keep Python shell + NumPy/CuPy backbone** (matches original intent at the
   GUI level; performance is already C/Fortran/CUDA underneath).
2. **Add Numba kernels** first for CPU-only hot loops (median, a-trous,
   rejection maps, PSF) — no build step, big wins (5–20x).
3. **pyFFTW + ProcessPool registration** — the single largest CPU-only win
   (2–4x end-to-end).
4. **Native C++ (src/native, pybind11)** only for kernels that beat NumPy on
   the benchmark gate (e.g., fused sigma-clip/winsorized when warranted), with
   parity oracle tests — incremental, not full rewrite.
5. Do NOT port to C just because it is C (measured trap: naive C −10x).

## 6. Adaptive CPU/GPU policy digest (agent R)

- Per-op backend by cost model: `t_gpu ≈ launch(6µs) + n*bytes/420GB/s` + transfers
  if not resident; GPU wins FFT/conv/median at stack sizes (10-30x) ONLY when
  data stays resident. Elementwise 4K (~8.3M) near crossover; keep arrays on GPU.
- Threads = physical cores (psutil logical=False, fallback cpu_count//2); GUI keeps
  1 core free. **Windows: OPENBLAS_NUM_THREADS=1 before `import numpy`** (race
  crash, numpy#27989); OMP_NUM_THREADS=physical.
- Tile_mb from free RAM/VRAM (50-60% budget, 4 buffers).
- Threshold probes cached to JSON keyed by hardware fingerprint; clpeak-style probe.
- FFTW: plan once + wisdom persist; never replan per frame.
