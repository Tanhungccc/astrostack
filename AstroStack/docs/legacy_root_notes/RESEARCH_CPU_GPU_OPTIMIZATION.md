# RESEARCH_CPU_GPU_OPTIMIZATION.md — CPU+GPU optimization strategy (AI 1, Theorist)

Author: AI 1 (Theorist/Researcher), 2026-11-06. Read-only research; no source modified.
Scope: validate/refute the 5-point tentative CPU+GPU plan with evidence, then give a
recommended architecture, roadmap with measurable gates, and a source list.
Companions: `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md` (prior 3-agent digest),
`reports/OPS_BASELINE_2026-11-06.md` (environment + suite baseline), `RESEARCH_BATCH_REJECTION.md`
(verified industry memory models), `RISK_AUDIT_SENTINEL.md` (S1/S2 traps).

---

## 0. Measured platform facts (this machine, collected today)

| Quantity | Value | Source |
|---|---|---|
| GPU | RTX 5060 Laptop, 8151 MiB GDDR7, max mem clock **12001 MHz** | `nvidia-smi` (local) |
| GPU → device bandwidth (derived) | 128-bit bus × 24 Gbps effective ≈ **384 GB/s** theoretical. Vendor sheets often list 448 GB/s (28 Gbps) — **UNVERIFIED** which bin this unit is; local clock implies 384. | local + vendor (UNVERIFIED) |
| PCIe link (current / max) | **Gen4 x8** / Gen4 x16 (slot wires x8) → ≈ 14–16 GB/s per direction usable | `nvidia-smi -q -d PCI` (local) |
| CPU | Ryzen 9 8940HX, 16C/32T | baseline report |
| Host RAM | **ONE** 16 GB DDR5-5600 DIMM, configured at 5200 MT/s → **single-channel ≈ 41.6 GB/s theoretical** (NOT ~90 GB/s dual) | `Win32_PhysicalMemory` (local) |
| Driver mode | GeForce laptop → WDDM only (TCC unavailable) | CUDA install guide + product class |
| Suite baseline | 750 passed / 2 skipped / 0 failed in 251 s | OPS_BASELINE |
| Wall counter | 412-frame NGC7293 `weighted_sigma_clip` CUDA: registration 898.4 s, normalize+weight ≈ 297.7 s, tile+combine+final ≈ remainder of 1029.6 s | telemetry jsonl |
| Wall counter | 825-frame `sigma-clip` no-register CUDA: done 426.25 s, tile loop ≈ 395 s | telemetry jsonl |
| Registration decompose (4K synthetic, direct) | read 0.0012 s (256²) … hierarchical phase ~0.007 s at 256²; direct 4K ≈ 2.8 s/frame (w4) vs pipeline w8 stack wall 77–106 s | `reports/reg_bottleneck/bench_results.json` |

Key quantitative consequence: **host memory bandwidth (≈42 GB/s single-channel) is ~9× lower than device bandwidth (≈384 GB/s) and ~3× higher than PCIe (≈15 GB/s).** CPU-side tile preparation is therefore *memory-bound*, not FLOPS-bound, on this machine; GPU-side kernels are heavily compute-able but traffic-amplifying operations (big intermediate tensors) waste the ratio. Host↔device transfers are cheap relative to host work — overlap is attractive; but the shared memory controller means simultaneous CPU copy + GPU DMA + CPU compute all contend for ~42 GB/s. This shapes every recommendation below (single-channel RAM is the hidden constraint; a 2nd DIMM would be the cheapest "optimization" available).

---

## 1. Verdict table on the 5 tentative plan points

### P1. Overlap CPU-GPU via double-buffering + CuPy async streams + pinned memory (I/O overlap too)
**Verdict: ADOPT (amended).**

Evidence:
- CUDA Best Practices (verified): overlap requires **page-locked host memory** + `cudaMemcpyAsync` + non-default streams; with transfer time tT and kernel time tE the staged total ≈ `tE + tT/nStreams` (when comparable) vs `tE + tT` sequential; two copy engines allow simultaneous H2D + D2H. Formula is the design target.
- Pinned-memory caveat (verified): "Pinned memory should not be overused … excessive use can reduce overall system performance" — budget pinning to a few staging slabs, not the whole dataset. `cudaHostAllocMapped` zero-copy helps only on iGPU or single-touch data (not our case).
- CuPy supports the needed primitives (verified): `cupy.cuda.Stream` (context manager, priorities, `non_blocking`), `Event.record/wait_event/sync`, and **stream capture → CUDA graphs** (`begin_capture/end_capture`) for replaying the per-tile kernel sequence.
- Local measured: transfer of a 1024²×3 tile batch of 8 frames ≈ 100 MB → ≈7 ms H2D + ~1 ms D2H at ~15 GB/s; GPU kernel compute for the same tile ≈ a few ms. Transfer cost is the same order as compute ⇒ overlap is *worth roughly 1.2–1.5×* on the tile loop, not a 2× win.
- **Amendment 1 — WDDM reality:** this is a GeForce laptop (display device, WDDM; TCC unsupported per CUDA install guide). WDDM serializes/coalesces command submission more than TCC; kernel launch jitter is higher and true async copy overlap is less predictable. *Gate the overlap empirically* (see roadmap Phase 2): if measured speedup < 1.1×, keep the code path but disable by default.
- **Amendment 2 — single-channel RAM:** CPU-side prep threads and GPU DMA both ride the same ~42 GB/s memory controller; don't run 16 prep threads at full width — cap prep workers and interleave DMA with them. This also argues for keeping the *prepare* work minimal (float32 conversions already minimal) and pushing prep into GPU kernels where possible (see P2/P5).
- **Amendment 3 — I/O overlap:** I/O (FITS tile reads) should overlap with compute (NVMe read is async via threads already), and the *registration* pre-pass (see P5) should also be double-buffered: read batch k+1 while GPU phase-correlates batch k. This is the highest-value overlap because registration is currently 87 % of wall.

### P2. Kernel fusion (calibrate+debayer+normalize+warp into fewer kernels)
**Verdict: ADOPT (scoped). Launch overhead matters at small tiles, but fusion is not the #1 lever; the #1 lever is eliminating host-visible per-frame warped tiles (fused warp-combine).**

Evidence:
- Launch overhead: kernel launches are ≈3–10 µs each (prior local research; CuPy elementwise/raw kernels same order). At 256–1024 px tiles with 3–5 kernels per tile per batch, launch cost ≈ 15–50 µs/tile-batch — meaningful only when kernel times are sub-100 µs; a 1024² batch kernel is ~1–3 ms, so launch overhead is <5 % there. **Fusion matters mainly for (a) very small tiles / many tiles and (b) traffic reduction (fewer intermediate device arrays).**
- CuPy fusion tools (verified): `cupy.fuse()` fuses only elementwise/reduction — **cannot** fuse debayer (stencil), remap (gather), cosmetic median. Use **RawKernel / RawModule** (NVRTC JIT, compiled+kernel once, cached by dtype/shape; `jitify=True` for C++ headers). NVRTC compile happens at first call — warm it during setup/probe (see P3).
- Fused candidates (top, with why):
  1. **calibrate + cosmetic + debayer + normalize (addscale)** in one RawKernel: reads the mosaic once, writes RGB once → removes 2–3 full-array round trips per tile and 3 launches. Straightforward (pure elementwise/stencil), low risk.
  2. **Green-superpixel prep for registration** (convert GRBG + cosmetic + 2×2 green average) as 1–2 GPU kernels, replacing the CPU `read_green` hot path (this is the actual 898 s cost — see P5).
  3. **Fused warp-combine (gather)**: keep prepared RGB tiles on device and have the *combine accumulator* kernel gather with bilinear interpolation per output pixel across frames (mean/WSC/streaming moments). This eliminates per-frame D2H + H2D of warped tiles entirely — the biggest structural win (tile loop traffic cut by ~N×), but it is complex (NaN/oob/rejection paths, per-pixel frame loops) and must keep per-tile semantics. Prototype on `mean` first; keep the current path as fallback.
  4. CUDA Graphs to replay the fixed per-tile kernel sequence (verified CuPy supports graph capture) — complements (1)–(3), reduces launch overhead to ~zero for the repeated sequence. Only works if tile shape/dtype are stable per run; fall back to normal streams otherwise.

### P3. Adaptive per-op runtime cost-model scheduler (probe per op at startup) replacing static 4M crossover
**Verdict: ADOPT (amended). The static 4M element-count crossover is a good cheap default; upgrade to a probed per-op cost model, cached per hardware fingerprint, with hysteresis. Do not make decisions per-call.**

Evidence:
- Precedent (verified): cuDNN offers **heuristics mode (default) vs autotune** — autotune "executes different execution plans … and measures their relative performance under runtime conditions" and selects a winner after successful timed execution; results are cached per problem spec (PyTorch exposes it as `torch.backends.cudnn.benchmark = True`, recommended for fixed input sizes, "highly variable input sizes … better … disabled"). oneDNN ships **dispatch heuristics + primitive/kernel caches** (`ONEDNN_VERBOSE=dispatch` logs why a kernel was rejected — e.g. ISA unsupported). Both are exactly "probe/measure once, cache, decide cheaply" — never per-call autotuning in production.
- Probe noise (verified practice, timeit docs): use min-of-repeats (best-of-5), GC off, discard first (warmup) runs; lower bound matters, not mean — because interference inflates higher samples.
- Dangers: probe noise → thrashing (mitigate: hysteresis band, cache by (op, shape-class, device), decisions stable for the process lifetime); probe cost (mitigate: background/startup probe on a thread, budget ≤2 s, store JSON keyed by hardware fingerprint: gpu name+driver, cpu model, ram channels, numpy/openblas versions); variable GPU state (WDDM display jitter — re-probe only between runs, never mid-run).
- Design (recommended):
  - Keep `adaptive_backend` static crossover as the fast default; add a per-op model layer *in front* of it.
  - Probe protocol: for each op class (elementwise-ish, reduction/moments, stencil/median, FFT/phase-correlation, interpolation/remap), measure CPU and GPU cost (GPU with realistic transfer) on 2–3 sizes spanning [tile_min, tile_max]; store `t_cpu(n)`, `t_gpu(n)` fits (linear/quadratic) + measured transfer cost.
  - Decision rule: choose GPU iff `t_gpu(n) + transfer < t_cpu(n) / 1.2` (i.e. ≥20 % margin because probe error); if no probe yet or probe failed → static crossover; hysteresis: only re-evaluate when the *other* backend wins by >1.2× for two consecutive *run-level* evaluations (never within a run).
  - Env/CLI overrides (`ASTROSTACK_ADAPTIVE`, `ASTROSTACK_BACKEND_CROSSOVER`) keep precedence per existing contract.
  - Working-set persistence: once GPU is chosen for a tile loop, keep arrays resident on device across frames (reuse a pool) — avoid per-frame transfer decisions.

### P4. Separate tile-size tuning per device
**Verdict: ADOPT. GPU likes large tiles (fewer launches, more parallel work, better DRAM locality); CPU prefers medium tiles (cache + memory-controller behavior). On this machine the CPU side is single-channel-RAM bound, so CPU tile sizing must target *working-set-in-cache*, not throughput.**

Evidence:
- GPU: large tile amortizes launch + NVRTC/resident overhead; VRAM budget is the only cap (accumulator + batch). Existing `adaptive_config` already uses ~¼ free VRAM for CUDA tiles (documented) — sensible; keep with the budget formula below.
- CPU: per prior local digest, tile_mb from free RAM 50–60 % with ~4 buffers; but single-channel bandwidth means each tile pass streams ~tile×N×4 B through a ~42 GB/s pipe — CPU tile mid-size (e.g. 512–1024 px rows) balances cache fit vs per-tile file-open overhead (prior measured trap: 11 520 one-row tiles for 412 frames — never let tile count explode).
- Formulas (this machine):
  - Host per-tile data volume = `tile_px × C × 4 B × N`. For N=825, tile 512²×3: 512²×12×825 ≈ 2.6 GB streamed per pass — at 42 GB/s ≈ 62 ms just to stream through memory per tile pass; that sets the CPU floor. Dual-channel would halve it (recommend hardware note).
  - VRAM per-tile budget for CUDA: batch ≤ 8 frames × tile_px×3×4 B + accumulator (float64 sum+sumsq+count ≈ 20 B/px for sigma-clip pass 1; 12 B/px pass 2) + FFT/registration staging. For tile 1024²: batch 8×12.6 MB = 101 MB + accum ≈ 20 MB → ≈121 MB; fits easily in the 6.5 GiB pool cap. For 4096² tiles: batch 8×201 MB = 1.6 GB + accum ≈ 335 MB → ≈2 GB; still fits — so **GPU can afford much larger tiles than CPU** (e.g. 2048–4096 px rows) provided the OOM-halving loop still converges (it exists).
  - Warning (RISK_AUDIT S1-2): never cache prepared full-frame bands in host RAM — N×band_px×C×4 B blows 15.2 GB at N=825. Streaming tiles only.

### P5. Fix known open perf items
**Verdict: ADOPT (registration) / ADOPT-with-measure-first (psf_fdr). The "~30× slower (16.4 vs 0.53 s/frame)" figure as stated is NOT reproduced by stored evidence; the underlying problem (registration pre-pass dominating wall) is real and quantified.**

Evidence:
- Stored bench (`reports/reg_bottleneck/bench_results.json`): direct registration at 4K ≈ 2.8 s/frame (w4), ≈ 2.9–3.1 s (w16); pipeline stack wall at 4K ≈ 77–106 s for 8 frames. Telemetry: 412-frame run phase_registration_s = 898.4 s ≈ 2.2 s/frame (CUDA batch path on). N=10 CPU run telemetry: phase_registration_s = 164.3 s → **16.4 s/frame** — that is the origin of the "16.4 s" number (CPU path, N=10, includes per-frame full-mosaic read+cosmetic+superpixel on CPU). The "0.53 s" direct-call comparator does not appear in stored artifacts with a matching configuration — **UNVERIFIED** (likely a smaller fast-path benchmark). Verdict: the *claim* is not reproducible as 30×; the *direction* is correct — registration is the #1 bottleneck (87 % of a registering run), and the CPU fish cost (read_green: read + cosmetic + superpixel) is the dominant part at full res (cosmetic alone ≈ 0.027 s at 256², scaling with pixels).
- Recommended fixes (ordered):
  1. Thread/BLAS hygiene (cheap, big): run registration workers with `OPENBLAS_NUM_THREADS=1` set *before numpy import in each child* (Windows race is well known), use a ProcessPool (FFT does not release the GIL — prior research), cap workers to physical cores (16) not 31; avoid oversubscription that the 31-worker dispatch causes. Expected: 2–3× on registration wall.
  2. Prefetch + double-buffer read_green across batches (see P1): read raw mosaic for batch k+1 while GPU phase-correlates batch k.
  3. Push the prep into GPU kernels (see P2 candidate #2): convert+cosmetic+superpixel on device, upload raw mosaic once, download only green superpixel phase image. Expected: registration 898 s → ≤200 s for 412 frames (≈4–5×).
  4. pyFFTW plan reuse (prior research) for the hierarchical phase-correlation path.
- psf_fdr (`detect_mode="psf_fdr"`, star_recovery.py / faint_detection.py): SExtractor-style mesh background + PSF-matched significance + FDR gate. It is CPU loops over separable convolutions/percentiles — a good CuPy target (elementwise + separable convolution + sort). **The "~40 min/150 frames" figure is not in telemetry — UNVERIFIED; measure it first (add a phase timer), then port and gate on the same benchmark.** Do not port blind.

---

## 2. Recommended architecture

### 2.1 Overlap design (concrete)

Tile-loop execution model (per batch of B frames, K=3 stages):

```
HOST (threads)      DEVICE
[read+prep] k+1 ──► pinned slab[k+1 mod 3] ──H2D (copy stream)──► device buf
                     … 
[combine] k-1 ◄── D2H of finished warp tile (copy stream) ◄── kernel stream (prep+combine for k)
```

- Streams: **2 streams** — `S_copy` (H2D + D2H) and `S_kernel` (prep/combine kernels), synchronized with `Event.record/wait_event`. (Do not rely on simultaneous H2D+D2H unless `asyncEngineCount≥2` is verified for GB206 — **UNVERIFIED**; the pipeline doesn't need it simultaneously.)
- Buffers: **3 pinned staging slabs** (double buffer + 1 slack) per direction; total pinned ≤ 3×B×(tile_px×3×4 B). For B=8, tile 1024²: ≈ 300 MB pinned (<2 % RAM) — acceptable; do not pin more.
- VRAM budget (8 GiB, pool cap ≈ 6.5 GiB): `vram_per_tile = B × tile_px×3×4 + accum_bytes(20 B/px for sigma pass1) ≤ 1.5 GiB` ⇒ tile 1024–2048 px rows with B=8 fits; keep `recommended_batch_size` sizing (free-VRAM based) and the existing OOM-halving loop.
- Host budget (15.3 GB, single-channel): pinned 300 MB + page-cache I/O + combine host buffers ≤ ~4 GB; never cache prepared bands (S1-2 trap).
- I/O overlap: NVMe tile reads run on prep threads ahead of upload; registration pre-pass gets the same double-buffer.

### 2.2 Fusion (which ops, why, in what order)

| Fused kernel | Cuts | Risk | Phase |
|---|---|---|---|
| calibrate+cosmetic+debayer+normalize | 2–3 device round trips + 3 launches/tile-batch | low (elementwise/stencil, existing semantics) | 2 |
| green-superpixel prep (registration) | CPU cosmetic+superpixel ≈ per-frame full-image cost | low | 1 |
| warp-combine gather (mean → WSC/streaming) | removes N× per-frame D2H/H2D of warped tiles | high (NaN/oob/rejection parity) | 3 |
| CUDA Graph replay of per-tile sequence | launch overhead → ~0 | medium (requires stable shapes) | 2–3 |

### 2.3 Scheduler (probe protocol → decision rule → fallback)

- **Probe**: at startup (background thread, ≤2 s budget), per op class × 2–3 sizes: warmup 1 run, then min-of-3 (GC off, outputs discarded). Fit `t_cpu(n)`, `t_gpu(n)`. Cache JSON keyed by hardware fingerprint (gpu+driver, cpu, RAM channels, numpy/OpenBLAS versions). Store last-valid fit; re-probe only between runs.
- **Decision rule**: GPU iff `t_gpu(n)+transfer(n) < t_cpu(n)/1.2`. Static 4M crossover remains the pre-probe default and the fallback when probe fails. Decisions cached per (op, shape-class) for the run — no mid-run flips. Keep arrays resident once GPU chosen (pool reuse).
- **Fallback chain**: probe error / cupy missing / env override (existing precedence: explicit > env > adaptive) → static rule; any runtime CUDA failure → existing CPU fallback path (unchanged).

---

## 3. Prioritized roadmap with measurable gates

Baselines (stored): (B1) 412-frame registering CUDA run = 1029.6 s wall (registration 898.4 s); (B2) 825-frame no-register CUDA sigma-clip run = 426.25 s wall (tile loop ≈ 395 s); (B3) suite = 750 passed/0 failed in 251 s.

| Phase | Work | Gate (target vs baseline) | Parity constraint |
|---|---|---|---|
| 0 | Thread hygiene: OPENBLAS threads=1 in registration children, ProcessPool, physical-core cap; pyFFTW plan reuse | registration ≥2×: 898 → ≤450 s on (B1) config | same estimates within existing registration tolerance (≤0.25 px / integer superpixel units) |
| 1 | GPU green-prep kernels + batch double-buffering for registration | (B1) registration → ≤200 s (≥4.5×); wall → ≤350 s | phase-correlation result parity vs CPU path |
| 2 | Tile-loop overlap (pinned slabs, 2 streams, events); fused calibrate+cosmetic+debayer+normalize kernel; optional CUDA Graph replay | (B2) 426 → ≤320 s (≥1.3×); if measured speedup <1.1× on WDDM → keep code path but ship disabled | mean output = reference within S4 tier (ii) (≥1−1e-6 px bitwise, remainder ±1 ULP); sigma-clip under pinned batch |
| 3 | Fused warp-combine on GPU (mean first; then WSC/streaming sigma) | (B2) → ≤180 s (≥2.4×) | NaN placement identical; sigma-clip equality under pinned batch; fallback path stays and must pass seam test (S1-6) |
| 4 | Adaptive per-op scheduler (probe protocol + decision rule + cache) | decision telemetry: ≥90 % of ops match forced-best backend; startup probe overhead ≤2 s; no suite config regresses >5 % | scheduler changes route only, never numerics |

Sequence note: Phase 0 and 1 are prerequisites to everything (registration is 87 % of wall); Phase 3 is the highest-risk/highest-reward item and must land after S1 (global two-pass sigma-clip semantics from the sentinel roadmap) so the fused combiner builds on the final estimator contract — do not build it against the batch-local semantics that S1 will replace. Phase 4 is independent and can land any time.

---

## 4. Sources

Verified by direct fetch today (URLs):
1. NVIDIA CUDA C++ Best Practices Guide — pinned memory, overlap formula `tE + tT/nStreams`, concurrency conditions. https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
2. NVIDIA CUDA Installation Guide for Microsoft Windows — WDDM vs TCC (GeForce = WDDM only). https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html
3. CuPy User Guide — Kernel (RawKernel/RawModule/`fuse`/NVRTC caching). https://docs.cupy.dev/en/stable/user_guide/kernel.html
4. CuPy API — `cupy.cuda.Stream` (context manager, priorities, graph capture, events). https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html
5. PyTorch Performance Tuning Guide — cuDNN autotuner recommendation (fixed-size vs variable-size guidance). https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
6. cuDNN developer overview — heuristics vs autotune (timed selection, parallel plan building). https://docs.nvidia.com/deeplearning/cudnn/developer/overview.html
7. oneDNN verbose guide — dispatch heuristics, primitive/kernel caches, execution-time logging. https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html
8. Python `timeit` docs — best-of-5, min-of-repeats justification, GC control. https://docs.python.org/3/library/timeit.html

Inherited verified research (prior agent, source-verified, in `RESEARCH_BATCH_REJECTION.md` §2–5):
9. Siril row-block streaming over all frames + `setmem` free-RAM ratio (0.05–4; >1 pages to disk); src/stacking/median_and_mean.c; docs at siril.readthedocs.io. https://gitlab.com/free-astro/siril/-/tree/master/src/stacking ; https://siril.readthedocs.io/en/stable/preprocessing/stacking.html
10. DSS per-frame temp "part files" + scan-line combination (MultiBitmapProcess.cpp; file reading ≈7 % of time). http://deepskystacker.free.fr/english/technical.htm ; https://github.com/deepskystacker/DSS
11. PixInsight ImageIntegration per-image row read buffers (16 MiB default; minimum 0 = single row/image); archived reference doc. https://web.archive.org/web/2019/https://pixinsight.com/doc/tools/ImageIntegration/ImageIntegration.html
12. SWarp line multibuffers (`coaddbuf_size`), out-of-core one/few-line coadd across all frames. https://github.com/astromatic/swarp ; https://star.herts.ac.uk/~pwl/Lucas/rho_oph/swarp.pdf
13. LSST `AssembleCoaddTask`: patch/sky-map tiling + stack subregions (default 2000×2000), "make small enough that a full stack of images will fit into memory at once"; online mean non-default. https://pipelines.lsst.io/v/v23_0_0/modules/lsst.pipe.tasks/tasks/lsst.pipe.tasks.assembleCoadd.AssembleCoaddTask.html ; https://github.com/lsst/pipe_tasks
14. Prior local research digest (brief, 30+ URLs) — launch overhead 3–10 µs, hybrid architecture patterns, adaptive policy genesis. `reports/acceptance_825/RESEARCH_ARCHITECTURE_PERF.md`

Local measurements (today): `nvidia-smi` (VRAM 8151 MiB, mem clock 12001 MHz, PCIe Gen4 x8/f x16); `Win32_PhysicalMemory` (1×16 GB DDR5-5600@5200, single channel).

**UNVERIFIED items (explicit):**
- RTX 5060 Laptop vendor bandwidth 448 GB/s (local clock implies ≈384 GB/s; which bin this unit is).
- `asyncEngineCount ≥ 2` (simultaneous H2D+D2H) on GB206.
- Magnitude of WDDM command-serialization penalty on this laptop (qualitative; gate empirically).
- The "30× registration slowdown (16.4 vs 0.53 s/frame)" claim as stated — not reproducible from stored bench artifacts; the 16.4 s/frame (CPU, N=10) is real; the 0.53 s comparator config is not recorded.
- psf_fdr "~40 min/150 frames" — not in telemetry; measure before optimizing.
- Whether this machine's RAM is upgradeable to dual-channel (hardware, out of scope).
