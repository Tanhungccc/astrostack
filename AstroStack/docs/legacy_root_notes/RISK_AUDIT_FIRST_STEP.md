# RISK AUDIT — Reset to Step 0 of the Stacking Pipeline

Date: 2026-11-06 · Author: AI 3 (Red Team) · Scope: pre-implementation adversarial audit of the
"clean repo → pick first slice → rebuild/extend" plan. Read-only over source. All claims are
grounded in measured history (PROGRESS, commits, acceptance reports) — flagged `[measured]`.

---

## 0. What the first slice is (recommended, argued in §5)

**Slice 1 (proposed):** `raw FITS → data model (CFA detect + layout) → calibration (bias/dark/flat
masters + apply) → trivial stack (mean, no sigma-clip, registration OFF) → preview via fixed display
contract`, with synthetic golden-master tests. **Slice 2:** registration (translation first, similarity
later). **Explicitly excluded from slice 1:** registration, star recovery (Seestar AI-suppression
path), sentinel WIP, drizzle, deconvolution, psf_fdr, auto-optimize.

---

## 1. Component trust map — what is "done" vs must be re-verified in-slice

The codebase is **not greenfield**: the reset is process-level, so every stage of the slice already
exists as complex, battle-scarred code. "Trivial" ≠ "fresh".

| Component | Trust verdict | Evidence / history | Must re-verify in slice 1? |
|---|---|---|---|
| `create_master` (bias/dark/flat, tiled median/mean) | **Trust as building block** | Exposure-match validation, disc-space guards, disk-backed float32 scratch; `test_calibration_consistency` pins apply semantics | Light — extend apply-order test to a full synthetic pipeline, not just `CpuBackend.calibrate_frame` |
| `detect_cfa_pattern` | Trust with gotcha | Mono frames must default `None` unless `BAYERPAT/XBAYROFF/YBAYROFF` present; real Seestar = `GRBG`, no offsets | Yes — synthetic frames without Bayer headers must not misroute; per-pattern matrix test |
| Debayer (`cfa.py`) | Trust | `convert_pattern_to_grbg` mappings pinned (RGGB=[2,0,3,1] …); CPU/GPU parity ~1e-6 `[measured]` | Light — one real-frame Bayer-grid residual check |
| Translation/PHASE registration | **DO NOT trust blindly** | Worst silent-failure history: highpass percentile clip made phase-correlation return (0,0) on real ±60px drift → FWHM 41→4px, canary survival 6–23%→60% `[measured]`; hierarchical + GPU batch added after | **Excluded from slice 1**; slice 2 owns it (shift-injection + canary-survival gates) |
| Sigma-clip | Trust current global two-pass | Batch-local clipping parity bug fixed: false-rej 12.7x→1.0x `[measured]` | Not in slice 1 (mean only) |
| Star recovery (S5) | Trust only with real-Seestar context | Per-frame AI star suppression is real (5/40 stars intact on stack) `[measured]`; chroma blobs 6810→217 after S5 `[measured]`; depends on temporal gates | Excluded; its absence is a *display* outcome, not a slice failure (stars absent = expected) |
| Sentinel (WIP) | **Not ready** | 1 stable fail (`test_repair_with_registered_frames_removes_shifted_trail`) + offender-scoring dilution + prior false-pass on missed mask `[measured]` | Excluded; land only after fix |
| Virtual dither | **Determinism trap** | Default `virtual_dither=True` remaps each frame by seeded ±0.75px (FPN mixing) → golden-master results will move with the seed | Pin explicitly in every golden test (document or disable) |
| Postprocess/stretch | Trust as pipeline stage | sRGB encoding mandatory (missing → gamma-2.2 midtone darkening, "biggest fix") `[measured]`; GHS default; MTF black=median−2.8σ, m adaptive → sky 0.25 | Display contract is *mandated* by the eye-gate (§4) |
| Layout contract | **Watch the divergence** | CLI stack = channels-first `(3,H,W)`; GUI pipeline = channels-last `(H,W,3)`; postprocess assumes channels-first | Slice must pin one contract end-to-end and add a layout assert |
| Perf phase-0 (OpenBLAS pins) | Land as-is | Env-only, already mirrored in `conftest.py` | No in-slice re-verification beyond full suite |

---

## 2. P1 risks (block the reset or corrupt its evidence)

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| P1-1 | **Silent inheritance of registration bugs**: slice 1 includes "trivial" registration (naive wiring) and inherits the smear/highpass/still-failing history; user sees no stars or smeared core and either falsely rejects the slice or falsely accepts a broken pipeline | High | Registration is slice 2, not slice 1; slice 2 gates = shift-injection (known ±2/±10/±60px recovery) + canary survival (≥60% of 16 faint stars tracked) | `test_canary_survival_gate` (reuse `canary_survival.py`); `test_registration_shift_injection` |
| P1-2 | **Golden-master float drift**: CPU vs CUDA accumulation drift; float32 mean vs median; or bitwise asserts on float paths that are only bit-identical on one backend | High | Two-tier golden: (a) exact integer-arithmetic synthetic scenes for logic; (b) real-proxy tolerance asserts (rel 1e-5) on any float path; run each golden on CPU **and** CUDA where device affects result | `test_golden_exact_int`; `test_golden_float_tol_cpu_cuda` (skip gracefully w/o GPU) |
| P1-3 | **Golden overfitting to noise-free synthetic**: slice passes on clean synthetic, fails on real Seestar (AI star-suppression, vignette, hot pixels, GRBG real noise); eye-gate then sees a wall of artifacts nobody instrumented | High | Synthetic scene **must** include Poisson-ish noise + hot pixels + vignette + Bayer mosaic; plus one real-frame behavioral test (not pixel-golden) per slice | `test_golden_noisy_synthetic`; `test_slice1_real_m45_behavioral` |
| P1-4 | **Calibration-order bug invisible in a mean stack**: bias/dark/flat ordering or flat-scaling error corrupts photometry but a mean stack of flat fields still "looks fine"; registration later amplifies it | High | Extend `test_calibration_consistency` to a full slice: known-value synthetic bias/dark/flat, assert exact math and header `CALTYPE`/`DBIASINC`; M45 subset has **no calibration frames**, so the slice's calibration gate is synthetic-only | `test_slice1_calibration_full_chain` |
| P1-5 | **Mirror-gate misleading due to display, not pipeline**: historic precedent — "46% ring" was a display artifact (Siril forensics) `[measured]`; sRGB omission darkened midtones; no stretch contract ⇒ user rejects a correct slice or accepts a broken one | High | §4 display contract is part of slice 1 deliverable, not a side note; paired renders (same stretch, same crop window), plus linear-histogram side-channel | `test_render_contract_stable` (byte-identical render for fixed input) |
| P1-6 | **WIP collision & tangled diff**: sentinel + perf phase-0 hunks sit in the same files as first-step work (`fits_stack.py`, `cli.py`, `main_window.py`, `cli_advanced.py`); a mixed commit would ship unstable sentinel or lose the OpenBLAS pins | High | Commit order in §6: cleanup → perf pins alone → slice 1 → slice 2 → sentinel last after fix; branch off master after pins; never stage first-step and sentinel changes in one commit | Code review checklist; `git diff` scope check per commit |
| P1-7 | **Premature full-825 rerun**: v21 (150-frame) validated, 825 not; a full re-run costs ~7–40 min GPU, risks VRAM contention with test suite, and violates the ≤150-frame standing bar | High | Gate ladder (§5.3): 5-frame M45 per-touch smoke → test150 per-slice → canary30 when registration/recovery touched → 825 only at a milestone in a dedicated GPU slot | CI-style script gate; telemetry `NSTACK` cap |

---

## 3. P2 risks (degrade velocity or confuse, don't block)

| # | Failure mode | Severity | Mitigation | Catching test |
|---|---|---|---|---|
| P2-1 | Real-seestar star suppression makes "stars in preview" a false acceptance criterion | Medium | Eye-gate criteria explicitly exclude star presence in slice 1 (expected: no recovery yet); document per-slice expected visual signature | Gate checklist in docs |
| P2-2 | CFA/color pattern variation not covered by golden (only GRBG) | Medium | Matrix test: generate RGGB/GRBG/BGGR/GBRG synthetic masters; assert debayer parity + correct `convert_pattern_to_grbg` mapping | `test_cfa_pattern_matrix_golden` |
| P2-3 | `virtual_dither=True` default (seeded) makes golden results seed-dependent and non-reproducible across runs | Medium | Golden configs pin `virtual_dither` explicitly; document that default changes output | `test_golden_determinism_same_seed` |
| P2-4 | Fixture mismatch: user expects a "50-frame canary"; repo has 30-frame `canary_work/frames30` (NGC7293) + `test150` (150 Seestar GRBG lights + `bench.ssf` + `siril.log`) | Medium | Rename/label precisely: 5-frame M45 smoke, 30-frame canary, 150-frame test150; state which set gates which slice | Fixture manifest checked into repo |
| P2-5 | Telemetry JSONL (`reports/acceptance_825/.astrostack-telemetry.jsonl`) already drifted +220 lines; it will bloat the reset diff | Low | Add to `.gitignore` or keep out of reset commits; commit only curated summaries | `git status` clean on telemetry |
| P2-6 | Repo root junk: `proto_blend.fits` (99.5 MB), `proto_blend/mean/p90.jpg` (~9–10 MB each), `open_3d_architecture.bat`, `dist/`, `.freebuff/`, `benchmarks/` | Low | Dedicated cleanup commit: delete/archive proto binaries; exclude `dist/`; keep docs (they encode hard-won findings — archive, don't delete) | `git status` after cleanup: only intended files |
| P2-7 | CPU-stack registration is ~30x slower than direct call (open perf item) — if slice 2 measures "progress" via wall-clock, claims are misattributed | Medium | Timing claims must use instrumented phases (`phase_registration_s`), not end-to-end wall clock; never claim speedup without A/B with identical config | Telemetry phase assert |
| P2-8 | `grouping_seed` mtime-sensitive sentinel test is flaky by design (self-generating frames) — would pollute a clean suite if landed | Medium | Sentinel tests only land with the sentinel fix, and self-generating fixtures use fixed seeds + frozen mtimes | `test_sentinel_seed_stable` |

---

## 4. The eye-gate — display/stretch contract (part of slice 1)

User judges by eye at nebula-core crops. The gate is only valid if display is decoupled from pipeline
correctness. Historic precedent: the "46% ring" was a display artifact; sRGB omission darkened
midtones. **Contract:**

1. **Fixed stretch, never per-channel**: shared-luminance stretch only (per-channel ⇒ color casts).
   Defaults already decided: GHS (`DEFAULT_STRETCH="ghs"`, `D` strength knob) or MTF with
   black=median−2.8σ, m adaptive → sky 0.25, midtones 0.12.
2. **sRGB encode always** on PNG/JPG output (gamma-2.2 correction).
3. **Same crop window** for input subset, output, and any reference (e.g. Helix core crop coords fixed;
   the (1491,1266)/(1495,1268) pair is documented as transient — pick stable window).
4. **Paired renders**: input-single-frame vs slice-output, identical stretch + crop; plus a
   linear-histogram side figure (pre-stretch) so the user can separate "pipeline" from "display".
5. **Expected visual per slice** documented: slice 1 = structure visible, no color cast, stars may be
   absent (no recovery yet), background flat (no vignette seam).

---

## 5. Sequencing and the "what do scientist-developers build first" challenge

### 5.1 Argued first closed loop: data model + calibration + trivial stack + preview
- **Calibration is upstream of registration**: registered intensities assume calibrated frames; a
  registration-first slice would debug transformations on top of uncalibrated data (BENCH_COMPARE
  showed the uncalibrated pedestal ~1185 ADU was itself a comparison blocker `[measured]`).
- **Registration has the deepest silent-failure history** and needs its own dedicated gates
  (injection + canary survival). Smuggling it into "trivial slice 1" spends its budget on debugging
  registration, not on establishing the pipeline skeleton.
- **Trivial stack (mean) exercises the combine/tile/backend machinery** while being easy to verify
  exactly (mean of constant+noise scene = closed form).
- **Preview closes the loop with the user's actual acceptance mechanism.** A slice that ends before
  preview cannot be eye-gated at all.
- **Hence slice 1 excludes registration (and sigma-clip, star recovery, sentinel, drizzle, deconv).**
  Registration = slice 2 (translation first; similarity later). Star recovery stays where it is
  (post-stack, gated on real Seestar data).

### 5.2 Slice 1 scope summary
| Include | Exclude |
|---|---|
| FITS data model (CFA detect, layout assert) | Registration (translation AND similarity) |
| Bias/dark/flat master creation + apply (synthetic validation; M45 = no-calibration flow) | Sigma-clip (mean only) |
| Trivial mean stack (tiled, backend-agnostic) | Star recovery / psf_fdr (AI suppression not in scope) |
| Preview via §4 display contract (GHS/MTF + sRGB + fixed crop) | Sentinel WIP, drizzle, deconv, auto-optimize |
| Synthetic golden-master tests (exact-int + noisy) | Full-825 rerun |
| 5-frame M45 behavioral smoke | Wall-clock performance claims |

### 5.3 Acceptance ladder (which fixture gates which step)
| Step | Fixture | When |
|---|---|---|
| Per-touch smoke | 5-frame M45 subset (lights only, GRBG) | every slice change, quick |
| Per-slice behavioral | `test150` (150 Seestar lights) — ≤150 rule | each slice landing |
| Registration/recovery-specific | canary30 (NGC7293, star-survival tracking) | slice 2 and any recovery touch |
| Milestone only | full 825 (v21 patch pending) | dedicated GPU slot, never concurrent with tests |

---

## 6. Recommended commit/sequence order for the reset

1. **C0 — Cleanup**: remove/archive root binaries (`proto_*`), `open_3d_architecture.bat`, stray
   artifacts; decide telemetry JSONL handling (gitignore); docs preserved (they are the encoded
   history). No code changes.
2. **C1 — Land perf phase-0 pins alone**: `cli.py`, `cli_advanced.py`, `main_window.py` OpenBLAS
   pins + `conftest.py` bootstrap + tests. Small, env-only, isolated; removes collision surface.
3. **C2 — Slice 1**: synthetic fixture generators (bias/dark/flat, noisy Bayer scene), golden-master
   tests, display-contract tooling (paired render + crop + histogram), minimal CLI path (mean, no
   registration, no recovery, no sentinel). Branch off master after C1.
4. **C3 — Slice 2**: registration (translation) with shift-injection + canary-survival gates;
   similarity later. Respect the GPU-batch check directive.
5. **C4 — Sentinel WIP (last, post-fix)**: fix the stable fail + offender-scoring dilution first;
   land separately; never inside C2/C3.

---

## 7. Top-5 risks (ranked)

1. **P1-1 Registration-history inheritance** — a "trivial" slice that wires existing registration
   silently re-opens the smear/highpass failure class; slice 1 must exclude registration, slice 2
   must gate it with injection + canary survival.
2. **P1-4 Calibration-order errors invisible to a flat mean stack** — ordering/scaling bugs hide
   until registration amplifies them; the calibration gate must be a full-chain synthetic
   golden test, not a backend unit test (M45 has no calibration frames — synthetic only).
3. **P1-5 Eye-gate display decoupling** — the user judges by eye; without the §4 stretch/sRGB/crop
   contract, the gate measures display artifacts (precedent: the "46% ring"), not the pipeline.
4. **P1-6 WIP collision** — sentinel + perf pins share files with first-step work; unsequenced
   commits could ship unstable sentinel or lose pins; follow §6 order.
5. **P1-7 Premature full-825 rerun** — violates the ≤150-frame rule and costs ~7–40 GPU-min; use
   the §5.3 ladder (M45 → test150 → canary30 → 825 milestone).

*Secondary watchlist:* P1-2/P1-3 golden drift + overfitting to noise-free synthetic; P2-3 virtual-
dither determinism; P2-8 flaky sentinel seed test.
