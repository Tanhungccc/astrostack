# 24 — Open Question Log (pre-build self-questioning)

Date: 2026-11-06. Inputs: `BUILD_PLAN_FROM_SCRATCH.md` v4, digests 01–20, REA evidence.
Every question states a falsifiable hypothesis and the evidence that would answer it.
Priority: high/med/low. Phase = the P0–P8 gate that must not pass before the question is answered.

Note: the task brief referenced "validation-standard thresholds in digest 22" — **no digest 22 exists** (reports/ contains 01–20). The thresholds live in plan §6 E24 and §7; Q32–Q34 cover them.

---

## A. Product / goal

### Q1. What does "more beautiful than Siril" mean quantitatively?
- Priority: high — Phase: P4/P8
- Hypothesis: A composite metric (FWHM ratio vs Siril, roundness, background smoothness, ΔE2000, preserved dynamic range) correlates with expert ranking at r ≥ 0.7.
- Evidence: paired outputs (identical inputs, both pipelines) run through a 10+ reviewer blind ranking; correlate ranks with each metric and with combinations. If no single metric reaches r ≥ 0.7, the gate must be a fixed rubric + human verdict, not a number.

### Q2. Who is the canonical user?
- Priority: high — Phase: P5
- Hypothesis: Primary user is a Seestar-class owner (one-click stack of 100–900 frames) — DSLR users are secondary. This decides where the wizard, defaults, and auto-stretch effort go.
- Evidence: user interviews/survey (n ≥ 20), usage telemetry from existing CLI/GUI, and comparing required steps for each persona. If DSLR is primary, the Bayer/DSLR paths (P2/P3) outrank Seestar-specific resilience.

### Q3. Which datasets are canonical for acceptance?
- Priority: high — Phase: P0/P3
- Hypothesis: M45 (221f, dawn ramp) + NGC7293 (825f, stable) are necessary but not sufficient as golden benchmarks; the suite needs (a) a synthetic challenge set with known ground truth (shift/PSF/noise), (b) at least one paired Siril-output cross-validation set, (c) one DSLR set.
- Evidence: audit what must be measured at each gate (registration error, rejection efficiency, color) and which dataset can measure it. Produce a dataset-requirements table before P3.

### Q4. Is "beat Siril" about the master or the final stretched image?
- Priority: med — Phase: P4
- Hypothesis: Users judge the stretched/processed image, not the linear master; therefore postprocess+display (P4/P5) are part of the "beauty" claim and cannot be deferred to release polish.
- Evidence: from Q1 ranking, ask reviewers whether the master or the stretch drove their verdict; if stretch dominates, P4/P5 gates must include the [19] auto-stretch as default.

### Q5. Scope: what counts as "exceeding Siril" for features we deliberately do not ship?
- Priority: med — Phase: P8
- Hypothesis: Not shipping StarNet-style star removal (license) and not bundling Siril GPL code is acceptable if alternative paths (independent implementation, external tool hook) cover the user journey.
- Evidence: user flow test — can a user complete "remove stars" via our toolchain; if the gap is large, either implement an independent model or document the hook as a feature.

### Q6. Does the CLI stay a first-class citizen?
- Priority: med — Phase: P6
- Hypothesis: YAML batch/CLI parity ("run config.yaml" gate) is used by real power users and is worth its cost.
- Evidence: telemetry on CLI vs GUI usage; if CLI usage is negligible, de-scope P6 batch to a thin wrapper and move effort to GUI.

---

## B. Scientific correctness

### Q7. Is winsorized σ × 1.134 the right rejection scale for our data?
- Priority: high — Phase: P3
- Hypothesis: 1.134 is a bias correction for an approximately 2σ-trimmed Gaussian (digest 11 §4.3); Seestar noise is non-Gaussian (fixed-pattern, hot pixels, quantization), so the empirical constant for our data differs (likely 1.15–1.30), and MAD/Sn/Qn with known consistency constants may beat it outright.
- Evidence: Monte Carlo with real M45/NGC7293 noise profiles — inject synthetic CRs at known rates, measure precision/recall of rejection vs k; compare k=1.134 vs calibrated k vs MAD-based scale. Publish the calibration curve; make the constant a data-driven default.

### Q8. Does proper coadd (Zackay–Ofek) actually win for Seestar PSFs?
- Priority: high — Phase: P3 (E21)
- Hypothesis: If per-frame PSF variation within a session is < 10% (stable tracking, no seeing drift), proper coadd reduces exactly to inverse-variance weighted mean (digest 11 §1) — the expensive frequency-space path buys nothing on Seestar data.
- Evidence: measure per-frame PSF (FWHM + centroid residual) across M45 and NGC7293; run E21 (proper coadd vs opt_wmean) on real frames; if PSF variation stays under 10%, demote proper coadd to a non-default option.

### Q9. Is PC subpixel shift unbiased under Seestar undersampling?
- Priority: high — Phase: P2
- Hypothesis: Seestar pixels (~2.9 µm at f/4.9) give PSF FWHM ≈ 2–2.5 px (marginal Nyquist); Foroosh and Guizar–Sicairos assume bandlimited data, so subpixel estimates carry a phase-dependent bias above the <0.2 px gate.
- Evidence: synthetic frames with the exact sampling, PSF, and noise of the Seestar; sweep true shifts over [0,1) px at SNR 10–100; measure bias vs shift. If bias > 0.05 px, switch the default subpixel path (e.g., DFT-upsample + parabolic/COM hybrid, or a calibrated debias table).

### Q10. Is the E25 dawn-ramp policy (robust normalize + warn) correct, or should ramp frames be dropped/downweighted?
- Priority: high — Phase: P3 (E25)
- Hypothesis: Per-frame median + robust normalize (IKSSlite) handles the 38-frame ramp (bg 1.3k→35k ADU) without artifacts, and detection is the sufficient response — dropping is unnecessary.
- Evidence: stack M45 with ramp frames (i) kept, (ii) flagged-only, (iii) dropped; measure residual background gradient, star retention, and noise in the ramp-affected region. If kept-frames produce a gradient or lose stars, the default must change to auto-drop with a user-visible report.

### Q11. Does 16-bit storage quantization (BZERO 32768 / BSCALE 1) bias statistics in low-signal regions?
- Priority: med — Phase: P3
- Hypothesis: At sky levels near the quantization step, sigma estimates (winsorize, MAD) and CR rejection are biased; the pipeline should account for integer rounding.
- Evidence: noise-floor analysis on dark/background regions of real frames vs a smooth model; test rejection false-positive rate on flat-field-like frames.

### Q12. Is GRBG conversion + pattern-aware debayer validated on real Seestar data (not just synthetic)?
- Priority: med — Phase: P0/P3
- Hypothesis: The 100% `detect_cfa_pattern` match (digest 16) plus `convert_pattern_to_grbg` mappings produce correct color and no pattern artifacts on real frames.
- Evidence: debayer M45/NGC7293 frames, check for residual Bayer grid (power spectrum at Nyquist) and channel balance; compare against Siril's output on the same frames.

### Q13. Do saturated pixels (65535, hundreds/frame in M45) corrupt nearby statistics and PSF fits?
- Priority: med — Phase: P2/P3
- Hypothesis: Excluding saturated pixels from star detection is insufficient — they also bias winsorize/MAD scale estimates and PSF fits in dense fields (M45).
- Evidence: mask saturated pixels and rerun rejection/PSF fits; measure bias in FWHM and background σ with/without masking.

### Q14. Is the float64 + Kahan accumulator requirement real for 825 frames?
- Priority: med — Phase: P3
- Hypothesis: float32 accumulation error is below visibility for 825 frames at our bit depth; Kahan/float64 cost is not justified on the GPU path.
- Evidence: compute worst-case accumulation error analytically and empirically (accumulate float32 vs float64 on real stacks; measure Δ). If float32 error < 1/4096 ADU, relax the invariant and spend the memory on tile size.

### Q15. Does field rotation / distortion invalidate the affine registration assumption for Seestar sessions?
- Priority: med — Phase: P2
- Hypothesis: Alt-az mount field rotation over a ~50 min session produces rotation > the affine-with-rotation model can absorb, or distortion requires SIP terms.
- Evidence: measure inter-frame transformation residuals from star matches on real M45/NGC7293; if residual > 0.2 px, promote SIP (order 2–4) in the decision tree and test the WCS bootstrap on those residuals.

### Q16. Do Seestar frames carry unknown pedestals/encoding that affect additive normalization?
- Priority: med — Phase: P0
- Hypothesis: Headers lack CALSTAT/known dark status; the 32768 offset and any hidden pedestal must be measured before additive normalization is trusted.
- Evidence: inspect header provenance on all three real sets; measure bias via overscan/closed-shutter frames if available; document the assumption in ADR.

---

## C. Engineering

### Q17. Can `perf/` routing reach ≥90% forced-best accuracy without silent fallback?
- Priority: high — Phase: P1
- Hypothesis: A probe-based registry + planner matches a forced-best backend for ≥90% of (op, size, device) combinations, given the 8GB VRAM / single-channel-RAM reality, and every non-match is loud.
- Evidence: build a golden matrix (ops × sizes × devices) with forced-best labels from measurement; run planner and compute agreement; inject failures (OOM, missing kernel) and assert no silent CPU fallback appears in gate runs (telemetry `gpu_fallback`).

### Q18. Is 8GB VRAM enough for the 825×4K tiled pipeline worst case?
- Priority: high — Phase: P1/P3
- Hypothesis: With pool cap ≈6.5 GiB and per-tile budgets (120–500 MB), FFT staging + combine accumulators + warp buffers fit — but the 825-frame case with registration+combine concurrent needs a worst-case spike measurement.
- Evidence: instrument peak VRAM on a real 825-frame run and on synthetic planner worst cases (min free VRAM, max tile); if peak > 6.5 GiB, planners must size down (or reduce batch) dynamically and record it.

### Q19. Is bitwise reproducibility achievable on the GPU path?
- Priority: high — Phase: P1
- Hypothesis: Same-device, pinned-batch runs are bitwise identical (R07/R13 contract); unpinned batch yields ≤1e-13 relative drift.
- Evidence: run-twice bitwise asserts over 20 runs with pinned `ASTROSTACK_CUDA_BATCH`; also test across process restarts (WDDM scheduling). If any bit flip appears, document a tolerance tier instead of claiming bitwise.

### Q20. Does every GPU kernel have a semantics-preserving CPU fallback?
- Priority: high — Phase: P1/P2
- Hypothesis: G1/G2/G3 gaps (tile OOM, registration batch failure, non-OOM GPU errors) are coverable without silent fallback and without parity drift.
- Evidence: fault-injection tests (forced OOM, compile failure) per kernel; verify each path either retries, falls back loudly, or aborts with a reason; run the F50 parity slice on both paths.

### Q21. Will tiled streaming sustain 825 frames on 15.3GB single-channel RAM without page-cache thrash?
- Priority: med — Phase: P7
- Hypothesis: The LRU ≤1GB + tile-read design keeps wall time near the compute bound (target 825f ≤200s).
- Evidence: full-run profiling with memory counters; if page-cache eviction or disk reads dominate, tune tile order/prefetch or staging.

---

## D. GUI / UX

### Q22. Does the 9-step wizard match the user's mental model?
- Priority: high — Phase: P5
- Hypothesis: Step order Open→Calibration→Cosmetic→Registration→Normalize→Stack→Recovery→Postprocess→Export matches how Seestar users think, but many expect a single "AutoStack" entry point; the 9 steps must be behind a progressive disclosure (presets/auto first).
- Evidence: usability test with 5 novices + 5 experts (task completion, error rate, time); log step abandonment in telemetry. If auto-path usage dominates, make wizard steps optional, not sequential.

### Q23. What does "eye-gate reproducibility" mean operationally?
- Priority: high — Phase: P4/P5/P8
- Hypothesis: A subjective "beauty" gate is not reproducible across reviewers/sessions unless it is a fixed crop pair + rubric + double-blind A/B with recorded verdicts.
- Evidence: run 3 reviewers × 3 sessions on identical outputs; compute intra/inter-rater agreement (Cohen's kappa). If kappa < 0.6, the gate must be metric-led with human veto, not human-led.

### Q24. Can display artifacts be cleanly separated from pipeline artifacts (R10)?
- Priority: med — Phase: P5
- Hypothesis: The auto-stretch [19] + sRGB + 100% zoom chain produces previews that faithfully represent the master; the "46% ring" and corner-darkening issues are display-only.
- Evidence: compare preview vs exported master on the same crop; if a visual defect appears in preview but not in export, confirm it is display-layer and quarantine it from pipeline gates.

---

## E. Data

### Q25. Do we need a DSLR and a narrowband golden set?
- Priority: med — Phase: P0/P3
- Hypothesis: M45/NGC7293 (Seestar, color) do not exercise the DSLR and narrowband paths; those paths will ship unvalidated without new canonical sets.
- Evidence: audit which gates touch DSLR-specific code (Bayer patterns, normalization, color) and whether any dataset exercises them; acquire or synthesize minimal sets before those phases.

### Q26. Is header provenance trustworthy enough to drive pipeline decisions?
- Priority: med — Phase: P0
- Hypothesis: Missing WCS/AI-stamp keywords and unknown dark/calibration status are acceptable if we document assumptions and keep a provenance manifest per master.
- Evidence: header audit across the three real sets; enumerate every keyword the pipeline would like but cannot rely on; produce an ADR listing assumptions (e.g., "no calibration applied" default).

### Q27. Do we have enough high-SNR stars for PCC/SPCC on every target?
- Priority: med — Phase: P4
- Hypothesis: M45 (bright cluster) satisfies SNR≥100/unsaturated star selection; NGC7293 (sparse) may not — color calibration must fall back gracefully (e.g., white-balance-only).
- Evidence: run star selection on both sets and count eligible stars; if NGC7293 yields <10, define the fallback and test it on E8/E9.

---

## F. Process

### Q28. Will multi-AI same-file collisions recur?
- Priority: high — Phase: P0
- Hypothesis: Per-session working dirs + file locks + ADR sign-off on shared files (e.g., `fits_stack.py`) prevent the historical collision.
- Evidence: run a deliberate parallel-edit drill (two agents editing the same module) and verify the guard rails hold; add a CI check that flags concurrent modification timestamps.

### Q29. Which CI gate catches silent fallback regressions?
- Priority: high — Phase: P1
- Hypothesis: Asserting `gpu_fallback` absent in gate runs + probe mirroring production init catches the R01-class regression before it reaches parity numbers.
- Evidence: introduce a seeded silent-fallback bug and confirm the gate turns red; keep the probe path identical to CLI/GUI init (no separate probe-only init).

### Q30. Are flaky/poisoned tests controlled?
- Priority: med — Phase: P0/P1
- Hypothesis: Deterministic fixtures + isolated GPU tests + a Sentinel seed keep the suite flake-free at ≥900 tests.
- Evidence: run suite 10×, count flakes; any flaky test must be quarantined with a reason, not disabled silently.

---

## G. Metrics / standards

### Q31. Are the E24 validation thresholds justified?
- Priority: high — Phase: P8
- Hypothesis: FWHM ≤1.8× scale, roundness 0.85–1.0, bg σ growth ≤15%, ΔE2000 ≤2–3, core sat ≤3–5% are defensible only if "scale" is defined for Seestar sampling and the numbers are derived from the data (not chosen post-hoc).
- Evidence: a derivation note (digest 22 does not exist yet — write it): compute the achievable distributions on the golden sets, then set thresholds at the 90th percentile of "good" stacks; document the definition of each quantity and its measurement path.

### Q32. Do the metrics survive anti-gaming?
- Priority: high — Phase: P8
- Hypothesis: Single-metric gates can be gamed (e.g., lower FWHM by blurring, lower ΔE by desaturating); the gate must require multiple independent metrics plus a human crop review.
- Evidence: attempt to "cheat" each metric alone and show the cheat is caught by the complementary metric or the human veto; freeze the metric implementation (same code in dev and gate) to prevent drift.

### Q33. Is PSNR/SSIM vs Siril (E12) meaningful given Siril output is not ground truth?
- Priority: med — Phase: P8
- Hypothesis: Comparing to Siril's default pipeline is a reference-point comparison, not a correctness measure; a full-Siril-pipeline comparison can be biased by Siril's own defaults.
- Evidence: document the E12 reference configuration; also compare against synthetic ground truth where available, and report both.

### Q34. What is the acceptance threshold for registration "parity" (max |Δ| ≤ 0.05 px)?
- Priority: med — Phase: P2
- Hypothesis: 0.05 px is achievable and meaningful on F50 real frames given the subpixel bias question (Q9).
- Evidence: run F50 parity after Q9 is answered; if the bias floor is above 0.05 px, revise the gate to the measured floor, not an aspirational number.

---

## TOP 5 questions (most plan-changing)

1. **Q9 — PC subpixel bias under undersampling.** Registration is the spine of P2; if the default subpixel path is biased, the whole decision tree and the 0.05 px parity gate change. Answers "what registration math do we actually build".
2. **Q8 — proper coadd vs IVW for Seestar PSFs.** Determines whether P3 builds an expensive frequency-space combine path or a weighted-mean path; digest 11 says it matters only if PSFs vary >10% — measure it first.
3. **Q17 — perf routing ≥90% forced-best.** The entire 5-layer architecture (compute abstraction, planner, policy) is a bet on this number; if it fails, fall back to a small static decision table and skip the registry/planner layers.
4. **Q1/Q3 — quantified "beauty" and canonical datasets.** The mission statement ("beat Siril") is unverifiable until the acceptance metric and datasets exist; every P8 gate depends on this.
5. **Q7 — winsorized 1.134 calibration.** The default rejection constant flows into every stack; a data-calibrated constant (or MAD/Sn) is a one-line change that alters all outputs and all subsequent gates.
