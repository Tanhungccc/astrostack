# Red Team — "C/C++ đang là tối ưu nhất" (premise adjudication)

Date: 2026-11-07 · Author: AI3 (red team) · Scope: strongest honest critique of the
premise, plus a gated tier ladder. Every claim cites a local measurement or repo fact.
Premise (user, translated): *"C/C++ is currently the most optimal"* → wants C/C++/CUDA research.

---

## 1. Decompose the premise into testable claims

The premise is not one claim. It is two, with opposite verdicts on this repo/machine.

### Claim (a): "C/C++ beats Python/NumPy for CPU numerics on THIS machine"

**Verdict: FALSE as stated — measured against us, on this machine, twice.**

- **2026-11-05 measurement** (`reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md` §1):
  > "Local measurements (AstroStack): native C (naive) robust MAD is ~10x SLOWER
  > than NumPy; CuPy gaussian 38x vs CPU; median-filter 51 12.3x vs CPU.
  > Core conclusion: **languages don't ship math — libraries do.** 'C is always
  > fastest' is false; *tuned* C is fastest, and NumPy already contains tuned
  > C/Fortran."
- That benchmark was the death of `src/native/`: commit `3795e7c` (2026-11-05 21:51)
  removed 28 C++17/CUDA/pybind11 files — *"the C extension was never importable/verified
  (benchmarked naive C 10x slower than NumPy)"*; user decision recorded: *"Python/NumPy/
  CuPy is the performance backbone and is consistent across GPU and CPU-only machines."*
  `docs/08_PROGRESS.md:47` logs it: "Gỡ native C/C++ … (benchmark naive C −10× vs Numpy)".
- **The hardware ceiling kills scalar C for the big ops.** This box is 1× DDR5-5200 DIMM =
  **single-channel ≈ 41.6 GB/s** (05_perf §1) — "~9× below VRAM BW". Calibrate/normalize/
  combine accumulation are bandwidth-bound: a scalar C loop streaming floats cannot beat
  ~41.6 GB/s, and NumPy ufuncs already issue AVX loads that approach it. On this machine
  *"CPU is bandwidth-bound, not FLOPS-bound"* (05_perf §3). There is no headroom for C to
  exploit on ufunc-shaped work: the same doc's language table puts tuned-NumPy at only
  **~1.2–3× from tuned C** — that is the *entire* theoretical prize, and NumPy already
  banks most of it.
- **What would make (a) true — be precise:** `-O3 -march=native` scalar C wins only where
  SIMD cannot vectorize: (1) **serial-dependency / branchy ops** (robust iteration loops,
  stateful filters); (2) **gather/scatter** with data-dependent indices (drizzle footprints,
  star-descent pixel walks); (3) **small-N per-pixel sorting networks** (median-of-8/16 in
  registers vs NumPy's materialized partition buffers); (4) **histogram-based O(1) median**
  (Huang/Perreault — the 11-05 doc's own Stage-2 idea, "164 s → ~1–2 s" class). Crucially:
  **Numba already is that compiler** — `fast_nanmedian_axis0` measured 1.955 s → 0.537 s
  (3.64×) (05_perf §1); `fast_kernels.py` follows all parallel-semantics rules (05_perf §2).
  So hand-written C competes against Numba, not NumPy, and Numba wins on deployability.
  Honest caveat: the "naive C 10× slower" datum is a *bad-C* baseline (no flags/SIMD); it
  proves casual C loses, not that expert C loses. The correct counter is the ceiling
  argument above: even perfect C tops out at ~1.2–3× on a minority of ops.

### Claim (b): "CUDA C++ beats CuPy for GPU ops"

**Verdict: PARTIALLY TRUE — and the repo already captures most of it via T2, not T3.**

- CuPy expression graphs already deliver: registration 5.7–6.5×/frame, cosmetic 34.6×,
  canary-30 wall 1.5× (05_perf §1). Rejecting CuPy for CUDA C++ wholesale would forfeit
  a working, verified path for marginal gain.
- **Where the remaining 2–10× actually lives** (fusional, not per-op rewrites):
  1. **Warp+combine fusion** — gather all frames' warped samples per output pixel inside
     one accumulator kernel; kills per-frame D2H/H2D of warped tiles. 05_perf §5 item 3:
     combine 18.5 s → 5–9 s (canary), 825-frame 395 s → 130–200 s. "The next 10×-class
     structural step."
  2. **Sorting networks in registers** — `fused_grbg_batch` (`backends.py:886`) builds an
     `(N,8,H,W)` padded neighbor stack and runs two `cp.nanmedian` sort passes plus four
     CFA-class medians — each materializes big intermediates and sorts in global memory.
     One RawKernel doing median-of-8 + MAD inline removes ~10 global round-trips.
  3. **Scatter atomics** — already proven inside the repo: `drizzle.py:138` ships
     `cp.RawKernel(_DRIZZLE_SCATTER_KERNEL, "drizzle_scatter")`. T2 is not hypothetical here.
- `cupy.fuse()` cannot fuse stencil/median/gather (05_perf §2) — these three candidates are
  exactly the class where source CUDA (via **NVRTC, no SDK**) is the right tool.
- **Caveats that cap the win:** WDDM-only driver (serialization; overlap gated OFF by
  Phase-3 precedent), 8 GB VRAM (pool ≈ 6.5 GiB usable), laptop TGP power limits ("keep
  kernels lean"), PTX-JIT recompile per driver/arch — CI must JIT-compile all kernels
  (05_perf §5 item 4 gate), and Blackwell sm_120 needs current toolchains for full nvcc
  (cupy-cuda12x 14.2 works; NVRTC C++17 patch already landed, `gpu/__init__.py:123-226`,
  including the CUDA 13.x header workaround).

---

## 2. Cost side the user must weigh (the half of the ledger the premise ignores)

1. **Toolchain fragility on Windows — demonstrated, not hypothetical.** The 2026-11-05 CUDA
   build FAILED in practice: the extension was "never importable/verified" (`3795e7c`);
   `BUILD_GPU.md` §troubleshooting documents the standing failure modes ("cmake: command
   not found" → VS x64 Native Tools prompt; "nvcc: command not found" → PATH;
   `CUDA_TOOLKIT_ROOT_DIR not found`; driver-version mismatch; "Native module didn't
   build"). nvcc+MSVC version pairing is a maintenance tax on every toolchain update.
2. **Distribution burden vs the user's explicit goal** (app must run on OTHER machines).
   `PROJECT_HISTORY.md:219`: *"the pybind11 extension requires a toolchain most users lack"*.
   A compiled `.pyd` pins MSVC runtime + CPU arch (+ CUDA arch if prebuilt PTX/cubins are
   omitted); PyInstaller must then carry cudart/nvrtc/cublas DLLs or the user builds
   locally — both regress the "pip install and it works" property that pip wheels
   (cupy-cuda12x, torch cu128) give today. PHASE2 docs already estimated 40–60 min of
   toolchain install for end users.
3. **Multi-AI concurrent development risk.** The dead extension was 924-line binding C++,
   1 171-line `registration.cu`, 960-line `quality_estimation.cu` — deleted in one commit
   precisely because nothing could verify it. A build broken by one agent blocks all
   lanes (BUILD_PLAN §9 production-team model; standing VRAM-contention discipline
   already exists for mere test runs).
4. **Doctrine is explicit.** AGENTS.md coding doctrine #8 **Measure-first**: "mọi refactor
   hiệu năng: benchmark gate, regression >5% = reject". BUILD_PLAN v5 §3 sets the GPU gate
   as *only* H2-1 warp parity — C/C++ rewrites are not on the roadmap for a reason.

---

## 3. DECISION FRAMEWORK — tier ladder with gates

| Tier | Tool | Entry gate (measured) | Exit criterion (measured) | Who maintains |
|---|---|---|---|---|
| **T0** | NumPy + Numba CPU | Default tier; always available | Op is BW-bound at 41.6 GB/s or Numba ≥ NumPy; keep `OPENBLAS_NUM_THREADS=1` in workers (measured 3.5× oversubscription regression otherwise) | All agents; pure-Python deps |
| **T1** | CuPy expressions / `cupy.fuse` | GPU probe passed, VRAM ≥6 GB free | Elementwise/reduction only (`cupy.fuse` cannot fuse stencil/median — escalate those) | All agents; wheel-borne |
| **T2** | **CuPy RawKernel/RawModule + NVRTC in-source CUDA C++ (no SDK install)** | Prototype beats T1 **≥2× on a REAL pipeline op on canary-30**, parity contract met (1-ULP / max\|d\| ≤ 1e-6 with `ASTROSTACK_CUDA_BATCH` pinned), CPU fallback exists | Kernel merged with CI JIT-compile probe + PTX portability check + no VRAM regression | Perf owner; C++17 NVRTC patch already in `gpu/__init__.py` |
| **T3** | Full nvcc + pybind11/CMake extension | **T2 proven insufficient** (measured wall-clock ceiling from launch overhead, not math) AND toolchain hardened AND distribution story solved AND fallback exists | Shipping wheel/binary verified on a non-dev machine | Dedicated owner; **currently REJECTED** (removed 2026-11-05, never importable) |

**Recommended default stance (adopt verbatim):**
- **CUDA C++ via NVRTC (T2) for the 3 named fusion candidates only**: (1) fused
  warp+combine accumulator; (2) fused calibrate+cosmetic+debayer (sorting-network
  median-of-8 + MAD); (3) extension of the proven drizzle-scatter kernel to
  inverse-variance weighted footprints. Nothing else.
- **Naive C for CPU: rejected** — unless a *specific* op, compiled `-O3 -march=native`
  with OpenMP, beats NumPy **≥2×** on this machine on a real tile size, which the
  bandwidth ceiling makes unlikely for every op the pipeline spends time in.

---

## 4. Three experiments that would falsify THIS position

Run all on canary-30 (or the 8.3 MP tile set); min-of-3, warmup, GC off (05_perf §4.4
protocol); parity via existing suite fixtures.

1. **CPU C vindication.** Properly flagged C (`-O3 -march=native /O2 /arch:AVX2`,
   OpenMP, histogram-median O(1)) for robust MAD over a 30-frame × 8.3 MP tile vs NumPy
   `nanmedian`-path AND vs Numba `fast_nanmedian_axis0`. **Success: ≥2× vs BOTH** →
   premise vindicated for CPU; else CPU verdict stands (expected: ≤1.5× vs NumPy, <1× vs Numba).
2. **T2 warp+combine fusion.** RawModule gather-accumulator combining per output pixel
   across frames on device vs current `fused_grbg_batch` + combiner loop
   (`backends.py:886`, `fits_stack.py:5385`). **Success: combine phase ≥2× (18.5 s →
   ≤9.25 s) with parity max|d| ≤ 1e-6 and no OOM at batch 8** → T2 promoted, 825-frame
   target ~426 s → ~150 s becomes fundable. Below 2× → T1 expression graph stays; premise
   overreach for GPU too.
3. **T2 cosmetic sorting-network.** Single per-pixel median-of-8 + MAD RawKernel vs the
   two-pass `cp.nanmedian` expression chain (materializes `(N,8,H,W)` intermediates).
   **Success: cosmetic+prep phase ≥2× AND whole register-prep ≥30 %** (the 05_perf §5
   item-4 gate). Failure here = CuPy's sort path is already good enough → strengthens T1
   default and further isolates T2 to candidate (1)/(3) only.

**Falsification summary of the user's premise:** if none of (1)–(3) clears its bar, the
honest conclusion is: *on this machine, the optimal implementation of this pipeline is
Python orchestrating NumPy/Numba/CuPy, with surgical NVRTC kernels at three named points —
and "C/C++ is most optimal" is true only in the sense that NumPy/Numba/CuPy ARE tuned C/C++.*
That is also the 2026-11-05 digest's own conclusion: "languages don't ship math — libraries do."

## Sources
- `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md` (2026-11-05) — native-C 10× datum, language table
- Commit `3795e7c` (2026-11-05) — native removal rationale, 28 files
- `docs/08_PROGRESS.md:47`; `docs/04_HISTORY/PROJECT_HISTORY.md:61,219`; `docs/02_OPERATIONS/OPERATIONS.md:205,269-274`
- `reports/research_20261106/05_perf_rtx5060.md` §1–§5 (41.6 GB/s, gates, roadmap); `11_stacking_theory.md` §6 (accumulation contracts)
- `BUILD_GPU.md` (toolchain troubleshooting); archive `PHASE2_FINAL_REPORT.md:310-312`
- `D:\tapcode\AGENTS.md` doctrine #8; `BUILD_PLAN_FROM_SCRATCH.md` v5 §3
- Code: `src/astrostack/backends.py:886`, `src/astrostack/stacking/drizzle.py:138`, `src/astrostack/gpu/__init__.py:123-226`
