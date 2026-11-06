# 37 — BUILD ORDER & CORE-MAP (synthesis; read-everything pass)

**Date:** 2026-11-07 · **Role:** synthesis agent (runs last) · **Inputs:** BUILD_PLAN_FROM_SCRATCH.md v5 + §3.1 ADR, digests 05, 17, 21, 22, 28, 29, 31, 32, 34, 35, 38 (33 and 36 do **not** exist in `reports/research_20261106/`), docs/08_PROGRESS.md tail, repo source verified (`grep` line anchors re-checked 2026-11-07).
**Answer preview:** (1) build **perf/ + R0, sentinel fix, display slice, then PR1 fused warp+combine** first; (2) the LÕI/GHÉP map below is the authoritative per-algorithm split; (3) the optimization plan **đã có** (R0–R6, 14-op matrix, T0–T3, kernel catalog, simplification discipline) — **chưa có** exactly 3 infra pieces (§3).

---

## 1. LÕI vs GHÉP map (6 blocks + V spine, per digest 38 §2)

LÕI = correctness-critical math where approximation changes output (warp contract, reject decisions, σ model, centroid precision, calibration, determinism). GHÉP = orchestration/approximable (initial offsets, plumbing, mode selection, reporting, UI). State: ✅ verified / ⚠ partial / ❌ missing. All `file:line` re-verified today.

### B1 — Calibration + Cosmetic (LÕI for Seestar)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| Master bias/dark/flat creation, `cal=(light−bias−dark)/flat` | **LÕI** | `src/astrostack/calibration.py:144` (`create_master`); batch device calibrate in `backends.py` | ✅ G2 gates: sky ±2%, plane spread 0.55 ADU (digest 22 §1.1) | Keep; provenance headers already PASS |
| CFA GRBG detect/convert | **LÕI** | `src/astrostack/cfa.py:792` (`debayer_any_pattern`), `detect_cfa_pattern` | ✅ 100% match on Seestar (digest 16) | Frozen by AGENTS gotchas — do not touch |
| Cosmetic hot-pixel median-of-9 same-color + MAD | **LÕI** (median network) | `src/astrostack/cosmetic.py:382` (`cosmetic_correction`), GPU batch `:276`; in `fused_grbg_batch` `backends.py:886-1091` | ✅ bit-identical CPU/GPU; 0.0565 s/frame GPU | T2 #2 fused sorting-network kernel (item 11) |
| CR / streak cleaning (L.A.Cosmic, Hough, temporal) | **LÕI** (gates CR ≥97%, false-rej ≤0.30%) | hot-pixel only; full cleaning per `RESEARCH_CLEANING_PROTECTION.md` | ⚠ partial | Card-then-build; injection-recovery fixture first (digest 22 §1.2) |

### B2 — Detection & Centroiding (redefined: 3 consumers — registration matches, recovery evidence, rejection protection)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| Robust threshold + fixed-window 13×13 centroid | **LÕI** | `registration/star_alignment.py:119-172` (re-centring bias 0.17 px documented — do not "fix") | ✅ 20/20 ≤1 px (slice 5) | Keep exact |
| Triangle invariants + matching (blind case) | **LÕI** as ladder rung; **GHÉP** as per-frame default | `star_alignment.py:184-255`, `:258-311` (cap 200, 4×10⁴ comparisons) | ✅ verified | Demote per digest 34 §3: proximity matching after PC coarse (pending Q34-4 rotation bound) |
| RANSAC affine + plausibility gates | **LÕI** (outlier/inlier gating = the wrong-affine defense) | `star_alignment.py:314-474`; gates `registration/pipeline.py:236-335` | ✅ verified | Keep exact; closed-form 3-point solve inside loop = GHÉP speedup (<1 ms, digest 34 §1.5) |
| Star recovery (suppressed-star duty) | **LÕI** | `src/astrostack/star_recovery.py:930` (`recover_suppressed_stars`) | ✅ productionized v20 (STARNSRC=5104); flux fix A=max(A_lsq,F/V) 0.73→0.91 | Keep; plate-solve hook for Gaia arcsec check (08_PROGRESS 2026-11-06) |
| psf_fdr faint detection | **GHÉP** | `faint_detection.py:165,197` | ✅ measured no gain (wall +26 min, ring 0.936≈0.934) | Keep opt-in only; no investment |
| Detection → rejection protection masks | **LÕI** wiring | sentinel dynamic blob gate + registration-residual veto (08_PROGRESS 2026-11-06) | ⚠ self-protection bug fixed, integration WIP | Ride on sentinel redesign (item 2) |

### B3 — Registration

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| Hierarchical FFT PC estimator (translation ±60 px) | **LÕI** (default for EQ-mode data) | `cfa.py:368` (`estimate_translation_hierarchical`) + GPU twin `gpu/registration_gpu.py:96-132, 575+` | ✅ parity 0.0001 px F50; 0.157 s/frame GPU | Keep; feed coarse offsets to star path |
| Peak/secondary ratio gate (≥1.5) | **LÕI** | **MISSING** — only z-score gate exists (`cfa.py:178, 362-364`) | ❌ | Card 28 §2.4 — PR2 |
| Registration ladder (star → WCS → PC → reject-with-reason) | **GHÉP** orchestration, LÕI contracts inside | `registration/pipeline.py:112-113` **raises on DFT**; insertion points `:251-257`, `:332-335` | ❌ PC removed in-memory path | Card 28 (fully spec'd) — PR2 |
| WCS bootstrap (restricted plate-solve, ref once → propagate) | **LÕI enabler** (unlocks P4 color gates) | `celestial/plate_solving.py` (own triangle hash+RANSAC) exists, **not wired** to ladder | ⚠ | Separate card; gate residual <1″; before PCC/SPCC |
| Warp interpolation contract | **LÕI #1** | **4 contracts coexist [M, digest 34 §0]:** C1 Lanczos-4 `pipeline.py:466-479`, C2 scipy B-spline `:484-491`, C3 cv2 Keys **a=−0.75** `fits_stack.py:2728-2772`, C4 cupyx B-spline `backends.py:840-884` | ⚠ H2-1 half-fixed (order=3 landed `e2c4d2c`) but kernel mismatch Keys-vs-B-spline measured | Unify to Keys a=−0.75 via fused kernel (golden taps {−3/32, 19/32, 19/32, −3/32} at t=0.5) |
| Degrade ladder + reject reasons | **GHÉP** | `pipeline.py` logs+pins (0,0) today | ⚠ | Card 28 §10: reason strings, reject list, telemetry |

### B4 — Normalization + Quality Gate (GHÉP tag, adjudicated must-fix)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| IKSSlite add/mult/scale normalize | **GHÉP** (approximable; gates measured) | `fits_stack.py:100-157` (global IKSS 1/4-downsample) | ✅ sky −0.02%, flux ≤3.2% (slice 3) | Keep |
| **Auto-exclusion policy** (median >10× robust series median OR monotonic ramp; non-destructive, logged, user override; ref-frame excludes gated) | **LÕI-critical** (changes which frames exist; E25 warn-only = FAIL) | **MISSING** — no `auto_exclusion`/gate code in repo (grep-verified) | ❌ | PR3 + E25 gate; must run **before** ref-frame selection (adjudication hidden-risk #1) |

### B5 — Robust Integration (upgraded)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| Winsorized σ (Siril exact; 1.134 = exact z=1.5 winsorized-variance correction — keep, digest 35 §3.2) | **LÕI** | `backends.py:99-162`; host mirror `fits_stack.py:1423+` | ✅ opt_wmean ≡ winsorized 1e-4 | Keep verbatim incl. WITMAX=1000, remaining≥5, count≥3 guards |
| Two-pass streaming moments (S,Q,C), global-moment clip | **LÕI** | `backends.py:325-364, 695-751, 1104-1170`; combiner `fits_stack.py:1310` | ✅ bitwise batch 1/3/7/24 (accumulator) | Becomes Phase A/B of fused kernel |
| GESD (Rosner/Siril exact) | **LÕI** | `fits_stack.py:823-943` | ✅ | Vectorization = GHÉP swap (tiered parity) |
| Linear-fit rejection | **LÕI** | `fits_stack.py:481-540, 543-598` (RMS vs Siril mean-abs documented) | ✅ | Keep |
| opt_wmean (PCD σ²=rn²+gain·max(level+bias,0), IVW) | **LÕI** | `fits_stack.py:1167-1307`; Numba `algorithms/fast_kernels.py:293-359`; GPU port | ✅ bit-identical GPU, 3.7× (08_PROGRESS 2026-11-06) | Done; keep |
| Proper coadd (Zackay-Ofek) + data-driven switch FWHM CV >10% | **LÕI-adjacent** | **NOT implemented** (only referenced in `fits_stack.py`) | ❌ | E21 run first to settle default (item 12) |
| Kahan/Neumaier float64 accumulation, chunk-fixed | **LÕI** (determinism contract R07/R13) | `backends.py` accumulators; sentinel accumulator bitwise-proven | ✅ | Mandatory contract for fused kernel |
| Sentinel split-half observer | **LÕI** (the real guarantee) | `sentinel.py` (30 functions), CLI `cli.py:369-390` | ⚠ **1 WIP failing test**: offender P75 dilution on dilated mask; redesign needed on registered-CFA path | Item 2 — unblocks standing WIP commit |
| Drizzle scatter (float64 atomics RawKernel) | **LÕI** | `stacking/drizzle.py:38,138` | ✅ PSF 1.0116×, flux ±2.16% | Done (T2 precedent); v2 privatization optional |
| **Fused warp+combine gather kernel** | **LÕI** (the lever; resolves H2-1 by construction) | **NOT implemented** — today 12 `map_coordinates` launches + `cp.asnumpy` download `backends.py:1052-1089`; CPU `cv2.remap` `fits_stack.py:2698-2786` | ❌ design frozen (34 §2, 35 §4) | **PR1** (item 4) |

### B6 — Post: Background + Color + Display (GHÉP)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| ABE/gradient background (star-masked, kernel veto) | **GHÉP** | `background.py` + `auto_optimize.py` (ABE) | ✅ pedestal 1187→8 ADU; ring ≥0.927 | Keep; kernel-veto gate per digest 22 §1.8 |
| PCC/SPCC catalog color calibration | **GHÉP** | `color_calib.py:219` has star-WB + gray-world only; **no ΔE2000 catalog PCC/SPCC** | ❌ | After WCS bootstrap (item 10); gates ΔE2000 ≤2–3/≤5 |
| Robust-median anchor auto-stretch (LUT 65536, MTF −2.8σ) | **GHÉP** | `stretch.py:120,149`; `render_master.py`; formula verified digest 19 | ⚠ anchor still μ/σ-based → adjudication AMEND to median/MAD | Small PR in display slice (item 3) |
| sRGB encode + shared-luminance RGB | **GHÉP** | `export.py`, `preview.py` | ✅ sRGB fix landed (08_PROGRESS 2026-11-05) | Keep |
| Interactive viewer (histogram overlay, blink, LUT cache) | **GHÉP** | `gui/` (gaps G1-G12, digest 17 §3) | ⚠ partial | P5 wizard slice after display slice |

### V — Verification spine (LÕI, cross-cutting)

| Algorithm | LÕI/GHÉP | Current impl | State | Next action |
|---|---|---|---|---|
| Per-stage PASS/WARN/FAIL verdicts (digest 22 §3 table) | **LÕI** | `tests/test_firststep_*.py` (suite 863 pass), slices 1-7 gates | ✅ slices 1-7; ⚠ rest | Extend per block as built |
| Injection-recovery + anti-gaming validator validation | **LÕI** | `scripts/inject_recover_ring.py`, `qa_metrics.py` | ✅ | Keep; wire into CI (item 12) |
| Telemetry no-silent-fallback + probe-mirrors-production | **LÕI** | `gpu_fallback` events; `_raise_pool_cap_if_small` (985ec1d) | ✅ fake-parity class fixed | Keep |
| CI host | **LÕI** infra | `.github/workflows/` **absent** | ❌ | Item 12 |

---

## 2. BUILD ORDER (15 items, single list)

Rationale rule: dependency (B1→B2→B3→B4→B5→B6 with V observing every arrow, digest 38 §2) + measurable-win-first + risk-retirement. Every item ends in a canary image / gate.

| # | Item | Why this position | Effort | Proof gate | Phase |
|---|---|---|---|---|---|
| 1 | **P0 baseline + canary bench + `perf/` skeleton (capability/microbench cache) + R0 thread/BLAS hygiene** (`OPENBLAS_NUM_THREADS=1` in workers, cap 4–8; measured 3.5× oversubscription regression, digest 05 §3.1/§5-0) | Protects everything; no silent perf drift; closes gap 3 | M | workers×OB matrix guard tests; microbench JSON cache round-trip | P0 |
| 2 | **Sentinel offender redesign on registered-CFA path** (P75-dilution root cause measured; trail z_eff ~3–10) | V-spine integrity; unblocks the standing WIP commit (08_PROGRESS 2026-11-06); smallest risk-retiring item | M | `test_repair_with_registered_frames_removes_shifted_trail` green ×2 runs (de-flake) | V (P3-adjacent) |
| 3 | **Display slice: median/MAD anchor stretch + LUT cache + auto-stretch viewer default** (adjudication AMEND; ASIFitsView math verified digest 19; user eye-gates early) | Vertical shippable slice; user sees output; cheap | S | sky 0.25±0.05, clip ≤0.1%, canary eye-gate (digest 22 §1.11) | P5-pulled-early |
| 4 | **PR1: fused warp+combine (semi-fused first, then RawModule)** — design frozen in 34 §2.2 + 35 §4.2/§4.7; Keys a=−0.75; Neumaier float64; batch-pinned | Biggest lever: combine 18.5→5–9 s (2–4×), 825f 395→130–200 s; resolves H2-1 by construction; unblocks GPU default | L | `tests/test_fused_warp_parity.py` ≤1e-5 rel vs `cv2.remap(INTER_CUBIC)` on subpixel grid; NaN/oob + mask identical; combine ≥2× (T2 entry gate, ADR 32) | P2/P3 |
| 5 | **Warp-contract unification: retire C2/C4 B-spline warps, one Keys a=−0.75 contract; golden tap unit test** | 4 coexisting kernels measured (34 §0) = standing parity hazard; lands with PR1 | M | G2 golden taps {−3/32,19/32,19/32,−3/32} @ t=0.5; F50 warp checksum | P2 |
| 6 | **GPU default flip after H2-1+parity** (canary re-run, `--device auto`→cuda, telemetry zero-fallback assert) | The plan's only GPU gate; now cheap once 4–5 done | S | canary ≥99% survival; GPU parity ≤0.05 px; no `gpu_fallback` in gate run | P3 |
| 7 | **PR2: PC last-resort path + peak/secondary ratio gate** (card 28 complete: `registration/phase.py`, insertion `pipeline.py:251-257`/`:332-335`, Hann param, reason strings) | Ladder completion; star-suppressed frames get a correct path instead of hard raise | M | G1-PC <0.2 px; E13 ≤0.05 px; no silent (0,0); Q9 bias table (vector 5) | P2 |
| 8 | **PR3: E25 auto-exclusion quality gate** (B4; before ref-frame selection) | Adjudicated must-fix; warn-only = FAIL; ramp = 27× background spread poisons B5 statistics | M | E25 PASS on M45 38-frame ramp (no fake gradient, no star loss); digest 22 §1.4 last row | P3 (before B5 defaults freeze) |
| 9 | **`perf/` adaptive scheduler: registry + planner + policy (4 tiers GPU-full/GPU-lowmem/CPU-multi/CPU-small)** | Makes GPU default safe on *other* machines; routing only, no numerics | M-L | ≥90% decisions match forced-best; startup ≤2 s | P1→P7 |
| 10 | **WCS bootstrap wired into ladder** (restricted plate-solve ref-once → propagate) | Unlocks P4 color gates + Gaia arcsec cross-check (blocked since S5b) | M-L | residual <1″ on F50; SIP only on high residual | P2→P4 |
| 11 | **T2 #2: cosmetic fused sorting-network mosaic kernel** (6×6 smem halo, 19-compare networks, kills ~130 MB/batch intermediates) | Second named T2 candidate; frees VRAM for batch ≥8 | M | bit-parity vs current GPU sort; cosmetic-in-batch ≥2×; NVRTC compile in CI | P7 |
| 12 | **Data-driven combine switch: FWHM CV >10% → proper coadd; E21 early** | Adjudication #2; settle the default before P3 freeze | L | E21 PASS; weighted SNR ±2%; opt_wmean 1e-4 unchanged | P3 |
| 13 | **CI pipeline + validator validation wiring** (no `.github/workflows/` today; digest 22 §2/§4) | Guards all of the above against regression; anti-gaming 8 vectors | M | CI green incl. idle-GPU parity probes + ring-SNR baseline | infra, start P0 |
| 14 | **PCC/SPCC catalog color calibration** (ΔE2000 vs Gaia synthetic photometry) | Needs #10; E24 beauty gates | M-L | ΔE2000 median ≤2–3, p95 ≤5 | P4 |
| 15 | **Rebuild exe 3.13 + REA-verify + THIRD_PARTY_NOTICES + release** | exe stale 3.10 (REA-verified); release after display slice per v5 §5 | S-M | exe runs canary; suite ≥900; E1–E25 pass | P8 |

Sequence logic: 1–3 are S/M risk-retirement + first shippable slice; 4–6 are the perf/unlock core (vertical: ends with a faster canary stack + GPU default); 7–8 complete the corrected heart (B3 ladder + B4 gate) before B5 defaults freeze at 12; 9–14 are the scale-out tail; 15 ships.

---

## 3. Optimization plan status — "đã có chưa?"

**ĐÃ CÓ (design-complete, cite-don't-re-derive):**
1. **R0–R6 roadmap** with measured baselines and expected multipliers — digest 05 §5 (R0 thread/BLAS; R1 GPU hier registration done, 0.0001 px; R2 = H2-1; R3 fused warp-combine; R4 fused prep; R5 adaptive scheduler; R6 CPU-small; end-to-end 412f 1029 s → 250–350 s).
2. **14-op decision matrix** (op → CPU numpy / Numba / CuPy / winner / budget) — digest 05 §3.
3. **T0–T3 tier ladder with entry gates** — ADR 32 (T0 NumPy/Numba default; T1 CuPy; **T2 RawKernel/NVRTC: gate ≥2× real canary op + parity ≤1e-6 + loud CPU fallback**; T3 nvcc+pybind11 **deferred** — toolchain now installed but no candidate needs it; numba.cuda rejected). Falsification experiments digest 31 §4.
4. **Kernel catalog, order frozen** — digest 29 §3 + ADR 32: (iii) fused warp+combine → (i) cosmetic sorting network → graph replay → à-trous → batched PSF; GHS/STF LUT and CPU-C stats explicitly rejected. Precedent shipped: `stacking/drizzle.py:138`.
5. **Simplification discipline** — LÕI/GHÉP determinism contract (digest 35 §5.3: any LÕI statistic change requires a new parity gate run; GHÉP swaps re-run E2/E4/E7 + false-rej ≤0.30%); digest 34 §3; doctrine 26/27 + research-card process (28).
6. **Memory + determinism budgets** — VRAM tables (05 §3, 35 §4.5), batch-pin `ASTROSTACK_CUDA_BATCH`, frozen grid + CPU-fallback grid.

**CHƯA CÓ — 3 open gaps (the plan is ready; this infra is not):**
1. **Bench harness standardization** — protocol exists on paper (min-of-3, warmup, GC-off, GPU-idle slot R16, probe-mirrors-production) but probes are scattered (`probe_f50_parity.py`, per-phase scripts); no shared harness enforcing it.
2. **Fused kernel design freeze → PR** — fully specified (34 §2.2 RawModule sketch, register pressure ≈32–40 regs, §4.4 float64-vs-float32 verdict, §4.5 VRAM ≈544 MB @ B=8, §4.7 semi-fused fallback variant) but zero code exists; freeze = pick semi-fused-first + Keys a=−0.75, then PR1.
3. **Microbench cache implementation** — `src/astrostack/perf/` **does not exist** (verified); digest 05 §4.2–4.7 designed capability/microbench/registry/planner/policy; only R0 hygiene (item 1) has landed nothing yet.

---

## 4. First 3 PRs (codeable tomorrow)

**PR1 — `perf: fused warp+combine GPU kernel (semi-fused) + unify warp contract to Keys a=−0.75`**
Scope: new `CudaBackend.fused_warp_combine` called from the fused branch `fits_stack.py:5244-5399`; Phase 1 = K1 cubic-gather kernel writing warped batch to VRAM (never host) + CuPy float64 axis-0 moment reductions; Phase 2 = clip-vs-global-moments + Neumaier accumulate (re-gather); retire `map_coordinates(order=3)` from warp paths (`backends.py:1052-1089`); keep CPU `cv2.remap` fallback loud. New `tests/test_fused_warp_parity.py`.
Gate: ≤1e-5 rel vs `cv2.remap(INTER_CUBIC)` on subpixel dither grid (0, 0.25, 0.5, 0.75)²; NaN/oob map identical; reject masks identical; `ASTROSTACK_CUDA_BATCH` pinned; combine phase ≥2× (canary 18.5→≤9.25 s); NVRTC compile in CI probe. (Digests 34 §2, 35 §4; ADR 32 T2 #1.)

**PR2 — `registration: restore PC last-resort path + peak/secondary ratio gate (card 28)`**
Scope: new `registration/phase.py` (promote `cfa.py:205-480` privates; GS-1D refine first, Foroosh diagnostic; `peak_secondary_ratio` ≥1.5; Hann param default ON re-validated); `_register_phase` at `pipeline.py:251-257` + `:332-335`; `RegistrationMethod.DFT` reachable; typed `StackError` reasons (`pc_flat_field`/`pc_no_peak`/`pc_ratio_below_gate`/`pc_shift_out_of_bounds`); reject-with-reason telemetry; README/CLI honesty; new `tests/test_registration_phase.py` (10 golden vectors).
Gate: G1-PC <0.2 px; E13 GPU parity ≤0.05 px; zero silent (0,0); Q9 subpixel bias table on Seestar-sampled fixture. (Card 28.)

**PR3 — `normalize: E25 auto-exclusion quality gate (B4 must-fix)`**
Scope: policy module gating a frame when star-masked median >10× robust series median OR monotonic trend (ramp); non-destructive + logged + user override; reference-frame selection excludes gated frames (ordering: gate BEFORE ref selection); CLI/GUI warn surfacing; synthetic ramp fixture.
Gate: **E25 PASS** on M45 38-frame ramp (no fake gradient, no star loss) — warn-only counts as FAIL; normalize gates §1.4 unchanged (sky ±2%, flux ±5%). (Plan v5 §2.4; digest 22 §1.4.)

---

## 5. Sources
`BUILD_PLAN_FROM_SCRATCH.md` v5 (§2.3/§2.4/§3/§3.1/§5); digests 05, 17, 21, 22, 28, 29, 31, 32, 34, 35, 38; docs/08_PROGRESS.md (2026-11-04 → 2026-11-07 rows). Repo anchors re-verified: `backends.py` (99/325/834/886/1104), `fits_stack.py` (481/1167/1310/3457), `registration/star_alignment.py` (184/258/314), `star_recovery.py:930`, `cfa.py:368/792`, `sentinel.py`, `stacking/drizzle.py:38/138`, `calibration.py:144`, `color_calib.py:219`, `stretch.py:120/149`, `cosmetic.py:382`; `perf/` absent. Digests 33/36 absent from `reports/research_20261106/`.
