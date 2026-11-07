# 42 — PR1b Implementation Card: cosmetic pass inside the device prep path (close the PR1 combine-gate gap)

- Date: 2026-11-07 · Status: draft for team review · Template: card 28 Part 1 · Tier **T2** (ADR 32)
- Target: PR1b (card 39 §2.1 deferral + Q39-1 context; digest 29 §(i) row; digest 05 cosmetic row)
- Provenance: **[M]** = measured this machine today (`py -3.13 -I`, cupy, GPU idle 0 %/0 MiB,
  probe scripts + JSON listed in §6); **[L]** = repo verified today; **[T]** = derived.

---

## 0. Goal (one line)

Replace the cosmetic section of `CudaBackend.fused_grbg_prep_batch`
(`backends.py:994-1076`, CuPy `nanmedian` expression graph) with the existing
Phase-2 sorting-network device cosmetic
(`registration_gpu._cosmetic_mosaic_batch_device`) — after a **mandatory 1-line
batch-order fix** — so the PR1 combine phase clears the ≥2× gate.

## 1. Measured baseline **[M]**

Probe: 3 canary frames (`frames30` fixture, 2160×3840 fp32), B=3 batch,
`CudaBackend()` default pool, warmup excluded, min-of-N (`pr1b_cosmetic_attribution.json`):

| stage | s/batch(B=3) | s/frame |
|---|---:|---:|
| H2D upload | 0.009 | 0.003 |
| `fused_grbg_prep_batch` full (no masters) | 0.599 | **0.200** |
| — cosmetic segment (verbatim `backends.py:994-1076`) | 0.578 | **0.193 (96.4 % of prep)** |
| — pattern remap + debayer (rest) | 0.021 | 0.007 |
| `_cosmetic_mosaic_batch_device` (Phase-2 twin, same input) | 0.184 | **0.0615** |
| CPU host twin `cosmetic_correction(sigma=8)` (numpy-sort route) | 0.69 | 0.23 |

- **Where the 18.1 s lives**: `CudaBackend.fused_grbg_prep_batch` (call site
  `fits_stack.py:5923`, fused tile loop), cosmetic section `backends.py:994-1076`.
- **Attribution correction**: the mission's "0.60 s/frame cosmetic" divided the
  measured prep total (18.1 s / 30 = 0.603 s/f) by frame count. Per frame the
  cosmetic segment **is** ~96 % of prep (isolated probe), but its isolated rate is
  **0.193 s/f, not 0.60** → production prep runs ≈3.0× the isolated probe rate.
  The extra ≈0.41 s/f is not visible in the isolated probe; leading hypothesis is
  memory-pool pressure of the cosmetic intermediates at production batch/tile
  shape (two `(B,8,H_t,W_t)` stacks ≈ 2.8 GB + `nanmedian` workspace at B=8,
  ≈1400-row tiles, inside a pool also holding the warp N-buffer/accumulators —
  pool churn/serialization). The A/B bench (§4) decides; the wiring below removes
  both the 2/3 of compute **and** the giant intermediates, so every hypothesis
  improves.

## 2. Scope decision + exact wiring

**Decision: (a) NOW — wire the existing verified GPU cosmetic kernel; (b) fused
sorting-network RawKernel = PR1c.** Rationale: the twin is already 3.1× vs the
prep segment (0.0615 vs 0.193 s/f) with no new kernel to write/verify; digest 29
(i)'s further 2–4× (0.0615 → ~0.02 s/f) is worth only ≈1.2 s on canary-30 —
noise against the gate, while (a) may release the ~12 s production inflation.

**Prerequisite bug fix (blocking, found by probe — do not wire without it).**
`_cosmetic_mosaic_batch_device` (`registration_gpu.py:303-322`) is **NOT
bit-identical to the host twin for B>1** as its docstring claims: on canary-3 it
differs on 13 suspect decisions (max Δ 1050.5 ADU). Root cause **[M, located
pixel-exact]**: `cp.stack([...4 class slices...]).reshape(4*batch, -1)` flattens
`(4, B)` **class-major, frame-minor** (rows `[c00f0, c00f1, c00f2, c01f0, …]`),
then `class_mad.reshape(batch, 4)` reads it **frame-major** → every frame's
colour-class MAD floor is a cross-frame/cross-class scramble (observed: frame 0
class (0,1) floor = frame 1 class 0 MAD, exactly). B=1 — the Phase-2-verified
per-frame `_cosmetic_mosaic_device` — is unaffected, which is why the Phase-2
bit-parity evidence and the chunk-independence tests passed (their fixtures
rarely bind the floor). **Fix (1 line, verified — probe §6 diag, 0 diffs
everywhere vs prep segment AND CPU twin)**:

```python
class_mads = cp.nan_to_num(class_mad.reshape(4, batch).T, nan=cp.float32(0.0))
```

Wiring in `fused_grbg_prep_batch` (`backends.py`), replacing `:994-1076`:

1. After calibration (ends `:992`), run cosmetic in VRAM-bounded sub-chunks:
   `chunk = min(B, _prep_chunk_size(cp, (H, W)))` (import lazily from
   `registration_gpu`; reuse, don't duplicate); loop
   `values[i:i+chunk] = _cosmetic_mosaic_batch_device(cp, values[i:i+chunk], warm_fraction)`.
   Chunking is required: the twin peaks ≈34× frame bytes/frame **[L, `_prep_chunk_size` doc]**
   → ≈5.9 GB at B=8/1400-row tiles vs ≈7.3 GB pool with N-buffer resident.
   Sub-chunking is bit-identical per frame **after the fix** (pinned by new test §3).
2. Delete the `nanmedian` segment (`-83 LOC`); keep `_cuda_operation_error`
   wrapping — any twin failure raises `BackendError` (loud), no in-prep
   fallback; the existing tile-loop ladder (`fits_stack.py:5813-5876`) handles
   OOM/fallback with existing telemetry. **Telemetry field**: extend the
   card-39 event with `{"event": "gpu_prep_cosmetic", "mode":
   "sortnet_device", "batch": B, "frames": n, "cosmetic_chunks": k, "reason":
   null}`; on failure the existing `gpu_fallback`/`oom_fallback` events fire
   (reason strings unchanged) — never silent (doctrine 5).
3. NaN rules preserved verbatim: NaN-pad neighbours, sentinel +inf medians,
   `den`-style gates identical (both recipes are the same formula set; probe
   shows bit-equality). Bonus parity repair: the old segment fed **raw**
   `values` (±inf would poison) into the class MAD; the twin feeds masked
   `centre` — after wiring, prep matches the CPU twin even with inf pixels.
4. Mixed patterns: the fused branch is single-pattern by construction
   (`fits_stack.py:5408` gates on `len({pattern}) == 1`); cosmetic itself is
   parity-based/pattern-agnostic and runs **before** the GRBG remap (`:1078`),
   unchanged placement. Mixed-pattern frames never enter this path.
5. VRAM note: net peak change ≈ 34 B/px·B (twin) vs ≈ 70-90 B/px·B transient
   (two `(B,8,H,W)` stacks + `nanmedian` internals) — reduction, plus the
   sub-chunk clamp; existing OOM-halving untouched. Batch boundaries: post-fix
   per-frame outputs are **batch-repartition-invariant** (class stats are
   per-frame), strengthening the R07 `ASTROSTACK_CUDA_BATCH` pin story.

**NOT in PR1b**: scope (b) fused 6×6-smem/19-compare RawKernel (PR1c),
reject_saturated absorption (Q39-1 stays open), two-phase reject-in-kernel.

## 3. Parity

Host twin (truth): `cosmetic_correction(sigma=8, warm_fraction)` CPU path —
probe-verified **bit-identical** (`array_equal`) to the prep segment on all 3
canary frames; after fix, the twin chain is bit-identical end-to-end (probe
evidence §6). Tests:

| Test | Status | Gate |
|---|---|---|
| `tests/test_registration_gpu_batch.py::test_prepare_batched_luminance_chunk_independent_*` | existing | keep |
| `tests/test_cosmetic.py` GPU batch / corner parity | existing | keep |
| **NEW** `test_cosmetic_mosaic_batch_bit_identity_across_batch_sizes` (reg. gpu batch) | **needed — fails today** | 3 frames w/ distinct per-class noise + floor-binding pixels + NaN + borders: `batched(B=3)[i] == batched(B=1)[i]` `array_equal` |
| **NEW** `test_fused_prep_cosmetic_matches_host_twin` | needed | `fused_grbg_prep_batch` (no masters, GRBG, warm 0 and 0.4) == `cosmetic_correction(sigma=8)` per frame, `array_equal`, GPU-skip guard |

## 4. Bench protocol

Reuse `reports/research_20261106/probe_pr1_combine_phase.py` unchanged (A/B:
`old` = `ASTROSTACK_WARP_DEVICE=0`, `new` = device warp + this wiring; fresh
subprocess per run, min-of-3 after warmup, `ASTROSTACK_CUDA_BATCH=8`, GPU-idle
gate; telemetry `phase_combine_s`). Acceptance = **combine ≥2× vs the recorded
27.98 s old-arm baseline (≤13.99 s) AND vs same-session old arm; E2E not
slower**. Expected: lower bound combine ≈ 19.8 − 3.9 ≈ **15.9 s** (1.76× — would
miss); expected if the production 3× inflation is intermediate-pool pressure:
prep → ~2-6 s, combine ≈ **4-12 s** (2.3-7×) → PASS. E2E 30.78 s → ≤ ~27 s.
Falsification rule: new combine ∈ [14.0, 16.5] ⇒ wiring landed, gate missed ⇒
open PR1c card from a fresh prep-vs-transport profile; do **not** re-litigate (a).

## 5. File map + LOC budget + caveats

| File | Change | Budget |
|---|---|---|
| `src/astrostack/gpu/registration_gpu.py` | reshape fix `:317-319` + docstring correction | ~±3 |
| `src/astrostack/backends.py` | delete `:994-1076`, add chunked twin call + lazy import + telemetry | net ≈ −70 |
| `tests/test_registration_gpu_batch.py` | +1 batch-identity test | +~35 |
| `tests/test_cosmetic.py` (or `test_fused_warp_parity.py`) | +1 host-twin wiring test | +~30 |

Caveats: (1) twin workspace ≈34× frame bytes/frame — sub-chunk clamp mandatory
(B>4 tiles); (2) `n_differing_pixels` in probe 1 counted NaN==NaN as diffs —
real diffs are the 13 suspect flips (diag §6 supersedes); (3) the
`_cosmetic_mosaic_device` symbol of Phase-2 docs no longer exists (renamed
`_cosmetic_mosaic_batch_device` in 985ec1d) — cite accordingly; (4) production
3× inflation unexplained until the A/B runs — §4 falsification rule covers it;
(5) probe scripts are one-shot evidence, delete or promote to `perf/` later.

## 6. Evidence

`reports/perf_cpu_gpu/pr1b_cosmetic_attribution.json` +
`probe_pr1b_cosmetic_attribution.py` (timing + bit-identity); 
`reports/perf_cpu_gpu/probe_pr1b_divergence_diag.py` (root cause + fix
verification; console transcript in session). Prior evidence:
`pr1_combine_phase.json` (old 27.98 / new 19.81 s, 1.412× FAIL),
`PHASE2_RESULTS.md` (0.0565 s/f, bit-identity at B=1), digests 05 (cosmetic
row), 29 §(i) (fused proposal, −130 MB/batch intermediates), card 39 §2.1/§3.

## 7. Sources

`backends.py:949-1120` (prep + segment), `registration_gpu.py:190-371`
(`_SORT8/_SORT4`, `_network_nanmedian`, `_prep_chunk_size`, twin),
`cosmetic.py:90-175, 382-532` (host twin), `fits_stack.py:5408, 5860-5990`
(gate + call site), `tests/test_cosmetic.py`, `tests/test_registration_gpu_batch.py:210-260`,
`probe_pr1_combine_phase.py`, git 985ec1d / b6e6a75 / 668936d.
