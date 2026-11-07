# Coverage verification — LEGACY report set vs BUILD_PLAN_FROM_SCRATCH.md (2026-11-07)

Scope: 20 legacy reports (7 root RESEARCH/RISK_AUDIT + 5 `acceptance_825/` + 8 `perf_cpu_gpu/`) checked
against `BUILD_PLAN_FROM_SCRATCH.md` v5 (§0 baseline, §2 blueprint, §3 perf, §7 quality bar, §8 risks,
§11 build order). Read-only audit; this file is the only artifact.

Severity: **none** = plan covers it (directly or via §11.1 execution log) · **minor** = covered
implicitly/partially; no action required · **material** = standing decision/risk that should appear in
plan §8/§11 and doesn't → see GAPS FOUND.

## Coverage table

| File | Key standing decision / risk (1 line) | Reflected in plan | GAP |
|---|---|---|---|
| `RESEARCH_BATCH_REJECTION.md` | Hierarchical/batch rejection breaks sigma-clip (N=2 zero power; trail dissolution); industry = full-visibility tile streaming; batch only last-resort w/ nbstack count weights; exact mergeable median/MAD impossible | §1 invariants (out-of-core tiled, freeze tile/batch) + §2.5 combine policy — implicit; no explicit "never reject hierarchically" prohibition | minor |
| `RESEARCH_CPU_GPU_OPTIMIZATION.md` | Single-channel RAM (~42 GB/s) is the hidden constraint; WDDM overlap gate ≥1.1× else ship-disabled; fused warp-combine = #1 structural win; probe-scheduler spec; 825f target ~150 s | §0 baselines (1029 s/426 s), §3 R0–R6 + targets, §3.1 tier ladder, §11 items 1/4/9 | none |
| `RESEARCH_FIRST_STEP_BUILD.md` | Step-0 = pin golden-master corridor (synthetic deterministic E2E), not re-implement; vertical slice; registration truth <0.05 px; sha256 determinism | §5 always-shippable slices + canary; §7 (<0.05 px, validator standards); `tests/synth/frames.py` exists (used by PHASE5) | none |
| `RESEARCH_NOVEL_REJECTION.md` | Technique A (split-half sentinel + cost-proportional repair) = partially novel, keep with honest framing (2× noisier, repeat-in-both-halves blind spot); Technique B "bit-exact hierarchy" REFUTED (3 independent reasons) | §2.13 B5 (Sentinel) + §3.1 T2 parity ≤1e-6 (honest-tolerance spirit) + §11 item 2; framing caveats live only in the audit file | minor |
| `RISK_AUDIT_CPU_GPU.md` | Decide warp interpolation contract before coding (H2-1); frozen tile grid C-1 (free-VRAM sizing breaks resume); batch pinning; benchmark methodology §7 | §2.13 B3 ("4 warp contracts = nội dung thật H2-1") + §0 (H2-1 CLOSED, 4→1 Keys −0.75); §1 "freeze tile/batch"; §11 item 9 (C33 free_mb cache-key); §11.1 | none |
| `RISK_AUDIT_FIRST_STEP.md` | ≤150-frame standing bar + fixture ladder (5 M45 → test150 → canary30 → 825 milestone-only); virtual-dither golden pin; display contract (shared-luminance stretch, sRGB always, paired renders); layout divergence watch | §0 canary-30; §2.9 (1 curve chung, sRGB); layout divergence + dither in AGENTS.md gotchas — **ladder + dither pin NOT in plan** | minor |
| `RISK_AUDIT_SENTINEL.md` | 9 pre-coding amendment contracts (σ_pred model-based, never per-pixel MAD; hash interleave; global Hough mandatory; flood cap→hard error; same-estimator strict recombination; 4-tier honest parity, no bit-exact; sidecar contract) | §11 item 2 (Sentinel redesign OPEN) + §2.13 B5 determinism (float64 in-kernel, flip mask 1e-5); the 9 contracts restated nowhere and the file is not cited by plan | minor (contracts intact in file; cite it when item 2 resumes) |
| `acceptance_825/AUDIT_DATAFLOW.md` | Telemetry phase gaps (A8); normalize full-read 16× waste (A1); serial pre-passes (A2); normalize-degenerate silent per-tile seam fallback | A8 fixed (commit ee29dbe pre-dispatch phases); A1 fixed (5207355 "true 1/4 global IKSS"); prep rework → §11.1 PR1b 4.26× | none (fixed in code) |
| `acceptance_825/AUDIT_FALLBACK.md` | 32-entry fallback inventory; G1 (drizzle OOM no fallback), G2 (reg GPU no fallback), G3 (non-OOM GPU abort), G4 (auto_optimize abort) high/medium; G5–G8 low | G1–G4 fixed in commit 5207355 (verified in commit message + F1/F3 in same commit); §1 "KHÔNG silent fallback" + doctrine #5 | none for G1–G4; G5–G8 low remain open-unverified (minor) |
| `acceptance_825/AUDIT_WIRING.md` | F1 DFT-GUI silent (0,0) + F3 SPCC no-op (high) — FIXED 5207355; **F2 `astrostack-adv --stack-method winsorized/linear_fit` silently degrades to sigma-clip — STILL OPEN** (verified: parser accepts at `cli_advanced.py:608`, `stack_map` lacks entries at `:206-207`); orphans O1–O10; 3 stacking engines (D1) | F1/F3 fixed; D1 mirrored in AGENTS.md doctrine #7; **F2 absent from plan §8/§11** | minor→**material candidate** (see GAPS FOUND) |
| `acceptance_825/BENCH_COMPARE.md` | Per-pixel comparison vs Siril collapses to noise floor; smoothed (σ≥16) agreement 0.97–0.99 is the only meaningful cross-tool metric | §7 quality bar (ring-SNR ≥0.90× Siril; smoothed-scale thresholds) | none |
| `acceptance_825/FLIGHT_RECORDER.md` | Canary baselines 1029.6 s / 426.3 s + OOM-halving telemetry evidence | §0 baselines, §3 targets | none |
| `perf_cpu_gpu/BASELINE_2026-11-06.md` | Clean canary 44.2 s GPU / 188 s CPU; **2 deterministic sentinel test failures recorded** (env rule permitted 1); `done.elapsed_s` excludes registration | §0 baseline + item 2 (Sentinel OPEN); §11.1 | none |
| `perf_cpu_gpu/PHASE1_RESULTS.md` | Cosmetic pass = 96 % of registration cost; Numba `fast_nanmedian_axis0` 2.75–3.2×, bit-exact | §11.1 PR1b; §3 R4; AGENTS.md "naive C" note | none |
| `perf_cpu_gpu/PHASE2_RESULTS.md` | GPU cosmetic 34.6×; pool-cap ordering footgun fixed; CuPy route gated on device+policy (no silent GPU path in CPU-forced runs) | §11.1; §3.1 T1/T2 + no-silent-fallback | none |
| `perf_cpu_gpu/PHASE3_RESULTS.md` | Read-ahead prefetch gate **FAIL (<10 %) → STOP** — reads already parallel (0.7 s ceiling ≈ 2.7 % of wall); standing measured dead-end for async overlap | §11 item 11 deprioritizes cosmetic kernel; prefetch dead-end not recorded in plan | minor |
| `perf_cpu_gpu/PHASE4_GPU_REG_DEFAULT.md` | GPU registration default verified; parity gates (0.046 px, 1e-5 rel, sha256 determinism, fallback bit-identical); flagged σ=1.6 clip-decision divergence | §11 item 6 DONE; §2.13 B5; divergence follow-up = SIGMA_DIVERGENCE | none |
| `perf_cpu_gpu/PHASE5_GPU_HIER_PARITY.md` | GPU hierarchical estimator parity 0.0001 px; degenerate-coarse per-frame fallback preserved | §11.1 parity discipline; §2.3 ladder | none |
| `perf_cpu_gpu/PROFILE_REGISTRATION.md` | "30× penalty" NOT reproducible (pipeline +7–20 % vs direct); cosmetic = 96 %; FFT 2 %; **OpenBLAS=31 neutral — supersedes RISK_AUDIT_CPU_GPU H1-4 "cap 4" claim** | §11.1 measured-first chain; R0 kept as hygiene (not perf lever) | none |
| `perf_cpu_gpu/SIGMA_DIVERGENCE.md` | Moment loop bit-exact on probe (0 flips at σ∈{1.0,1.6,3.0}); **§4 root cause UNFILLED; real-canary σ=1.6 flip ground truth TBD**; residual risk = upstream warp deltas (reduced by d167445 unification) | Regression test pinned (`test_sigma_clip_global_parity.py`); the open measurement is in no plan item | minor |

## GAPS FOUND (material only)

1. **F2 — `astrostack-adv --stack-method winsorized|linear_fit` silently degrades to sigma-clip.**
   `reports/acceptance_825/AUDIT_WIRING.md` §2-F2/§5-W3; still live in code (verified 2026-11-07:
   `src/astrostack/cli_advanced.py:608` accepts the choices, `stack_map` at `:206-207` has no entries →
   `.get(..., SIGMA_CLIP)` fallback). It survived the 5207355 no-op-fix wave (which fixed F1/F3 only) and
   directly violates plan §1 / doctrine #5 ("KHÔNG silent fallback"). Should be a one-line §11 item (or a
   5-line fix: either map the methods or reject the flag). Severity: medium; blast radius: `astrostack-adv`
   users only.

Nothing else material. Items below the material bar, recorded for completeness:
- ≤150-frame acceptance ladder + virtual-dither golden pin (RISK_AUDIT_FIRST_STEP P1-7/P2-3) not restated in plan (minor).
- Sentinel 9 pre-coding amendment contracts (RISK_AUDIT_SENTINEL §5) not cited by plan §2.13 B5 / item 2 (minor — cite the file when item 2 resumes).
- SIGMA_DIVERGENCE §4 root-cause fill + real-canary σ=1.6 flip ground truth open, unowned in §11 (minor).
- PHASE3 prefetch gate-FAIL dead-end not recorded in plan (minor).
- AUDIT_FALLBACK G5 (`ASTROSTACK_GPU=0` vs explicit `--device cuda`, low) / G7 (checkpoint write failure aborts, low) — not confirmed fixed; low severity.

## Verification notes (cheap code checks, 2026-11-07)

- **G1–G4 + F1 + F3 fixed** — confirmed via `git show 5207355` ("fix: silent no-op bugs F1/F3; fallback
  hardening G1–G4; normalize true 1/4 global IKSS"). Mission note said "G1–G8": strictly, only G1–G4 are in
  that commit; G5–G8 (all low/info) were not verified as fixed and G5 was not found in `backends.py`.
- **Sentinel WIP OPEN confirmed** — plan item 2 accurate: `src/astrostack/sentinel.py:151-153` still
  documents the measured dilution failure ("P75 ... offender set") motivating `offender_core_mask`; the
  2 deterministic sentinel test failures of BASELINE_2026-11-06 remain the standing WIP justification.
- **F1 DFT resolved beyond the original fix** — `integration/pipeline.py:769-797` now documents DFT as a
  supported method resolving to the registration ladder (star primary, PC last-resort), matching plan §2.3.
- Plan §0/§3 baseline numbers (1029.6 s, 426.3 s) trace exactly to FLIGHT_RECORDER runs 4/7.
