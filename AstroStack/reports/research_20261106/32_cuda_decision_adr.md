# ADR 2026-11-07 — CUDA C++ & C/C++ tier policy (wave 7 TRIAD)

Inputs: `29_cuda_cpp_research.md` (AI1), `30_native_toolchain_audit.md` (AI2), `31_red_team_premise.md` (AI3).

## Verdict trên tiền đề "C/C++ đang là tối ưu nhất"

1. **CPU C/C++ vs NumPy: FALSE như stated** — bằng chứng: benchmark 2026-11-05 (robust MAD, `src/native/src/statistics.c` cũ) thua ~10× vì dùng `qsort` O(n log n) + comparator indirect-call vs NumPy O(n) introselect SIMD — **thua thuật toán, không thua ngôn ngữ**. NumPy/Numba/CuPy *chính là* tuned C/C++. C CPU chỉ có thể thắng trên branchy/gather/small-N-sorting với `-O3 -march=native` — nhưng Numba đã là compiler đó trên máy này (median kernel 3.64×). **Falsification gate:** C MAD flag đúng ≥2× vs cả NumPy & Numba mới mở lại.
2. **CUDA C++ vs CuPy: PARTIALLY TRUE** — thắng chỉ ở 2 lớp: (G1) op-chain fusion (bỏ global-memory round-trips) và (G2) stencil/median/gather mà `cupy.fuse` không biểu diễn được. Elementwise/reduction đơn đã ở roofline — rewrite mua được 0.

## Toolchain reality (AI2 probe)
- **nvcc 13.4 (V13.4.92)** tại `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe` — **đã cài** (đảo ngược ghi chú cũ "build failed toolchain" — toolchain giờ đầy đủ).
- **MSVC 2022 BuildTools 14.44.35207** (`cl.exe` verified); driver 617.42; NVRTC/cudart từ pip cu12 wheels; **NVRTC compile probe PASS** (RTX 5060 CC 12.0).
- → Route T3 (nvcc+pybind11) *khả thi vật lý*, nhưng **deferred** (GB-scale toolchain, PyInstaller distribution, python313 ABI; không candidate nào cần device libraries).

## Tier ladder (adopted)
| Tier | Route | Gate vào |
|---|---|---|
| T0 | NumPy / Numba CPU | default cho mọi op nhỏ/bandwidth-bound |
| T1 | CuPy expressions / cupy.fuse | elementwise/reduction đơn |
| **T2** | **CuPy RawKernel/RawModule + NVRTC in-source CUDA C++** (không cần SDK; C++17 patch có sẵn `gpu/__init__.py:123-226`; cache `CUPY_CACHE_DIR` + prewarm startup) | **≥2× trên canary op thật + parity ≤1e-6 + fallback CPU loud** |
| T3 | nvcc + pybind11/nanobind extension | chỉ nếu T2 bị chặn (không candidate nào hiện nay) |

## Order of work (T2 candidates — theo 29/30)
1. **Fused warp+combine gather kernel** (cubic Keys taps in registers + inline reject + float64 Neumaier accumulate; tile không rời device) — combine 2–4×, **giải H2-1 by construction**; gate `test_fused_warp_parity.py` (≤1e-5 rel vs cv2.remap INTER_CUBIC, pin `ASTROSTACK_CUDA_BATCH`).
2. **Cosmetic fused sorting-network mosaic kernel** (6×6 smem halo, median/MAD-of-9 = 19-compare network, bỏ B×9×H×W neighbor stack ~130 MB intermediates) — 2–4×.
3. Graph replay (WDDM; 1.05–1.5×) — post-fusion.
4. À-trous separable smem conv — 2–5×.
5. Batched PSF Gauss–Newton — 10–30× step-level (low priority).
Rejected: GHS/STF LUT (đã optimal), CPU C cho stats (T0 đủ), numba.cuda (deprecated/maintenance).

## Precedent trong repo
`stacking/drizzle.py:138` — float64-atomics `cp.RawKernel` đã ship = route T2 đã được chứng minh trong codebase. Chỉ JIT kernel hiện có; chưa có RawModule/ElementwiseKernel nào khác.
