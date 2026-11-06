# 23b — Red Team Critique of Plan v4 default choices

**Date:** 2026-11-06. **Role:** adversarial critic (feed for adjudicator).
**Read:** `BUILD_PLAN_FROM_SCRATCH.md` v4; digests 02, 06, 07, 08, 11, 13, 14, 16, 17, 19; perf digest 05.
**Ground rule:** every claim is anchored to a digest line or measured repo fact; where the attack premise does not match the plan text, that is reported explicitly.

---

## Verdict table

| # | Plan default | Red verdict | Severity |
|---|---|---|---|
| 1 | Registration "phase-correlation-first" | Premise misfires (star match is already primary); real flaw is WCS bootstrap ordering + PC reintroduction ROI | must-fix (ordering) |
| 2 | Combine winsorized σ + opt_wmean | Magic-constant, PSF-homogeneity assumption unverified; default must be data-driven | must-fix |
| 3 | Normalization IKSS additive+scale | Wrong tool for M45 dawn ramp; warn-only is not a policy | must-fix |
| 4 | Display auto-stretch STF (ASIFitsView) | Single-vendor viewer trick, not a standard; but display-only, low blast radius | optional |
| 5 | GPU gated behind perf planner | Over-engineered; unblock by fixing H2-1, then GPU-default with telemetry | optional |
| 6 | Phases P0–P8 + E-matrix | Horizontal waterfall; reorder to vertical slices; user judges by eye | optional |

---

## Attack 1 — Registration: WCS bootstrap must come before phase correlation

**(a) Critique.** The stated premise "default phase-correlation-first" does not match the plan: digest 13 §0 shows star triangle+RANSAC affine is **already the primary solver** and the PC path was removed. The attackable residue is the ladder in §2.3 (and digest 13 §6): PC sits **before** restricted plate solve / WCS bootstrap. This ordering is wrong on three grounds:

1. **Data says PC's trigger case almost never fires.** Digest 16: every M45 frame has ~780–810 peaks >12σ (even with AI suppression) and NGC7293 has 50–110 — star matching will essentially never fall through to PC. The PC path is speculative work for a scenario the shipped dataset does not produce.
2. **PC is the weakest tool in the ladder.** Translation-only; cannot model rotation (M45/NGC7293 EQ-tracked, but the degrade ladder claims it as a general fallback). Digest 13 §4.3: bright objects near edges bias the shift by up to ~0.1 px (Hann/zero-pad leakage) — M45 is *star-dense at the edges*. Subpixel floor ≈0.02–0.05 px, no better than Gaussian-fit centroids (§1.2), and it yields no inlier count, no confidence anchor, no WCS — it cannot feed quality scoring or downstream Gaia color calibration.
3. **WCS bootstrap is strictly more valuable and should be earlier:** it produces an absolute anchor on the reference frame; propagates through the affine; enables the P4 PCC/SPCC gates (which *require* a solved WCS) and per-frame quality/alignment scoring; and it is the true fallback when stars are too few (restricted solve with prior WCS is cheaper and more robust than blind all-sky). It also gives the "plausibility" cross-check the plan already wants.

**(b) Alternative.** Reorder the ladder: (1) star match + RANSAC affine (primary, unchanged); (2) relaxed floors; (3) **restricted plate solve vs projected Gaia skim** (needs WCS on ref — solve ref once up front); (4) hierarchical PC only as last-resort translation bootstrap for degenerate fields (with peak/secondary ≥1.5 + sharpness gate + rotation check), (5) reject with reason. Make ref plate-solve a P2 gate item **before** the PC path, since it unblocks P4.

**(c) Trade-offs.** PC cost is negligible (0.034 s/frame FFT, perf digest 05) — the objection is not cost but ROI/risk; WCS bootstrap costs a Gaia H18-style skim + quad-hash (well-specified in digest 13 §5.3, ASTAP-verified) and adds ~30–60 s/session on a slow path, amortized over 221–825 frames. Downside: plate solve failure handling must be graceful (spiral search, Bayes gate).

**(d) Severity: must-fix** (ordering + scope). The PC-first framing also risks resurrecting removed code (regression surface, risk register #3).

---

## Attack 2 — Combine default: winsorized σ + opt_wmean is inherited, not derived

**(a) Critique.** The plan's winsorized σ default (±3σ, 1.134 factor) is copied from Siril's settings (digest 02 §3; digest 17 confirms Winsorized Sigma is Siril's default). Digest 11 §4.3 explicitly warns the 1.134 factor is a legacy HST approximation ("avoid the magic constant"; use MAD/Sn/Qn or the exact winsorized-variance correction). Meanwhile:
- **IVW (opt_wmean) is optimal only under homogeneous PSF + a good σ model** (digest 11 §2.1). Seestar evidence breaks both: FOCUSPOS varies 1225–1242 and CCD-TEMP 27–37 °C across the 825-frame set (digest 16) → PSF heterogeneity likely >10% → proper coadd territory (digest 11 §1: IVW degrades when PSFs vary; proper coadd is the ML estimate and OriginStack ships it ON by default — digest 8 §0).
- **The default is fixed at spec time**, but the plan's own E21 ("proper coadd vs opt_wmean") and E25 (dawn ramp) are the experiments that should *decide* the default. Specifying the winner before running them inverts the evidence flow.

**(b) Alternative.** Make combine selection **data-driven at run time**: from registration telemetry (FWHM/HFD spread, focus drift), compute per-frame PSF estimates at stack time; if FWHM coefficient of variation >10% → proper coadd (with eps regularization, float64), else IVW with PCD σ maps; always emit both + a comparison report for the first-run diagnostic. Replace the 1.134 factor with MAD/Qn-based variance correction (digest 11 §4.3) or keep winsorize only as a rejection pre-pass, never as the variance source.

**(c) Trade-offs.** Proper coadd = 2N real FFTs and per-frame PSF fitting (digest 11 §1 cost); on GPU this is affordable (cuFFT batched) but adds a P3 dependency and a PSF-fit failure mode on saturated M45 stars (must mask 65535 pixels before fitting). Payoff: correctness on the only dataset that distinguishes AstroStack from Siril/DSS (they do plain weighted means/sigma-clip).

**(d) Severity: must-fix** (default decision = gate output, not spec input).

---

## Attack 3 — Normalization: IKSS additive+scale cannot handle the M45 dawn ramp

**(a) Critique.** Digest 16 is unambiguous: 38/221 frames (17%) ramp monotonically 5k→35k ADU (median 28k); the tail frame is near-whole-frame saturated (min 21884). The plan's response (§2.4) is *warn when median exceeds ~10× series median*. A warning is not a policy:
- IKSS ±6·MAD clipping (digest 02) is contaminated on ramp frames: MAD is inflated by photon noise (√28k ≈ 167 ADU vs ~25 ADU on normal frames), so the robust location/scale estimates degrade precisely where they matter.
- Scalar additive+scale cannot correct any *spatial* gradient component of the dawn sky (low sun near horizon → gradient across the frame); if a gradient survives into stacking, the combine weights (PCD σ from pixel value) are wrong and E25's "no false gradient" gate will fail.
- Weighting (w ∝ t/(bt+r²), digest 11 §7.3) would naturally downweight the tail — but only if `b` is estimated per frame and the weights actually enter the combine (opt_wmean with PCD σ does, but only if σ is computed from the *calibrated* frame, not pre-normalization).
- The last 38 frames contribute almost nothing but noise; the correct default is **quality-gated exclusion**, not a toast message.

**(b) Alternative.** Two-stage data-driven normalization: (1) per-frame robust background estimate (median over star-masked tiles) → series-baseline ratio; if ratio > 10× series median → auto-exclude frame from stacking with a clear badge in the sequence table (user override allowed, Siril-style non-destructive exclusion); (2) for survivors, normalize via overlap-based additive+scale (Siril GSL-LU path, digest 02 §2) or, if residual spatial gradient > threshold, per-frame 2D polynomial background fit **before** combine (this is the only way to make PCD σ maps honest). Keep the warning as a secondary hint, not the mechanism.

**(c) Trade-offs.** Auto-exclusion throws away 17% of frames on M45 — but those frames are noise-dominated; the SNR math (digest 11 §7.3) shows exposure planning > weighting > including garbage. Overlap normalization adds a pairwise-stats pass (cheap, GSL LU) and requires ≥3 overlap pixels (always true here). Risk: a legitimate bright filter/flat change between sets would look like a ramp — gate must use *monotonic trend* detection, not just level.

**(d) Severity: must-fix** (E25 is the acceptance test; the default currently promises only a warning).

---

## Attack 4 — Display: STF from ASIFitsView is a viewer trick, not a stretch standard

**(a) Critique.** Digest 19 reverse-engineered a closed-source ZWO viewer; the "2.8σ / 15% gray" auto-stretch is a product decision, not validated perception science. Digest 14's verified evidence (asinh/GHS/MTF families, Stevens/Weber-Fechner/CIE L*) is the defensible basis, and **Siril's own auto-stretch uses MTF with −2.80σ shadows and target background 0.25** (digest 14 §2.2, verified) — i.e., the same σ anchor but a different, perceptual-class curve and a different anchor level. Specific risks:
- μ-anchored stats on M45 ramp frames: μ≈35k, σ≈12.5k → min = clamp(35k−2.8·12.5k) ≈ 0 → LUT collapses toward identity → the tail frames display as washed-out white. That is a *worse* first impression than a linear-raw view.
- On star-rich M45, μ is pulled up by hundreds of saturated stars; background lands below the 15% anchor → faint nebulosity hidden. The anchor should be computed on robust stats (median/MAD), not μ/σ.
- AWB-before-stretch on dawn-ramp frames: color balance shifts across the ramp; a single AWB from the ref frame may not hold — unvalidated.
- Positives: it is display-only (master untouched), an identity fast-path exists, and the plan keeps MTF/GHS/asinh/zscale/histeq as options — which is why this is *optional*, not fatal.

**(b) Alternative.** Make the default a **robust-stat anchored GHS/asinh hybrid** (digest 14 §2.1/2.3): b ≈ 2–5×σ_bg from MAD; midtone SP from median-based sky; linked-luminance application; keep STF as one preset. Add an explicit **linear-raw toggle on by default on first open** until the user hits "Auto-stretch", and gate the auto-stretch on robust stats (median/MAD) so ramp frames degrade gracefully.

**(c) Trade-offs.** GHS/asinh needs parameter autotuning (SP/D/B from histograms) — more math than STF's closed form, but it is reusable for export (the master-stretch path) whereas ASIFitsView's trick is viewer-only. Validation: eye-gate on the M45 tail frames + E24 beauty gates; color: ΔE2000 on the non-saturated core.

**(d) Severity: optional** (display-only; but recommend the robust-stats anchor as a must-fix if STF stays default).

---

## Attack 5 — GPU: gate on parity bug, not on planner ceremony

**(a) Critique.** Perf digest 05: policy tier 5 = CPU numpy; probed GPU only when ≥20% faster; small ops never GPU. Plan v4 gates "GPU default mở" behind P2, and the perf planner is a full microbench/registry/planner/policy subsystem. Two problems:
1. **The real blocker is not policy — it is H2-1:** the fused GPU warp uses bilinear (order=1) while CPU reference uses cubic (order=3), a documented ~7% peak-flux loss at subpixel dither (perf digest 05 §5.2; risk #3). Enabling GPU default *before* fixing that violates the parity doctrine; gating GPU behind a planner without fixing it doesn't make the flagship faster.
2. **The user story is speed ("đột phá lớn"), and 1.5× wall on 30-frame canary is not a demo.** The real win is 825f 426s→~150s (GPU combine, 3–6×). Deferring GPU-default to P2 means the first shippable builds run CPU and cede the moat to Siril/DSS (both CPU-only — beating them is exactly the pitch).

**(b) Alternative.** Fix H2-1 first (order=3 in the fused path or document/bind the contract — a small, testable change), **then default GPU from P1** with: mandatory telemetry (`gpu_fallback`, probe-mirror-production), forced-best parity tests per gate (≥90% match already in the P1 gate), and explicit `--backend cpu` escape hatch. Keep the planner but only for VRAM/tile/batch budgeting (where it genuinely matters), not as a device gate.

**(c) Trade-offs.** GPU-default risks silent divergence — mitigated by existing parity machinery (digest 05 §4 rule 3: no silent fallback). Effort shifts: H2-1 fix + telemetry instead of planner ceremony. Risk: WDDM serialization caps overlap gains (measured: read-ahead gave 0%) — the plan already gates on measurements; stay empirical.

**(d) Severity: optional** (schedule/priority), but flagged: if H2-1 is not fixed, *no* GPU default is safe — it is the true gating item.

---

## Attack 6 — Phases P0–P8: horizontal waterfall, not anti-fragile slices

**(a) Critique.** P0–P8 are layer-horizontal (compute → registration → stacking → postprocess → display → orchestration). No phase is independently shippable: the user cannot see or judge anything until P5 (display), and the first release-able target is P8. The E1–E25 matrix is theory-heavy; the stated judge is the user's eye (plan §7, E24 gates). This maximizes rework risk: e.g., a display/UX discovery at P5 can invalidate P0–P4 choices (color/shared-luminance, workflow order).

**(b) Alternative.** Reorder into **always-shippable vertical slices**, each ending in a viewable image + eye-gate:
1. Slice A (already exists): stack M45/NGC7293 CLI → FITS → stretched JPG (works today, 863 tests).
2. Slice B: GUI preview + auto-stretch + histogram (the thing the user sees first — pull display work from P5 into slice B).
3. Slice C: registration WCS bootstrap + ladder.
4. Slice D: rejection/combine data-driven defaults + E21/E25 gates.
5. Slice E: color (PCC/SPCC), postprocess, then orchestration/performance harden last.
Keep the E-matrix as *informational metrics per slice*, not gate criteria.

**(c) Trade-offs.** Vertical slicing front-loads display/UX work (user-visible early, good for morale and feedback) but postpones the perf hardening (P7) — which is fine because GPU work is already largely built (measured kernels exist); the remaining perf work is mostly integration. Risk: "perpetual beta" if slices are not released — mitigate with a release after slice B.

**(d) Severity: optional** (process), but recommended: the current ordering delays the only thing the user can evaluate.

---

## Hidden risks (not in the register)

1. **Reference-frame selection vs dawn ramp:** if the auto-reference picks a ramp tail frame (highest SNR by naive score), the whole normalization/weights system anchors to a near-saturated frame. Reference must exclude gated frames (ties to Attack 3).
2. **PC on saturated tail frames:** whole-frame-saturated fields have no correlation peak; if the ladder's PC step runs before the reject step, it may emit a spurious low-confidence translation that then poisons registration quality stats. The peak/secondary ≥1.5 gate must be strictly enforced and must feed the rejection path, not the stack.
3. **FOCUSPOS drift → PSF spread:** lends an empirical *mandate* to the data-driven combine rule; if ignored, E21 will show proper coadd winning on the 825-frame set and the spec default will be indefensible.
4. **STF identity fast-path misuse:** min==0 and mid ∈ {0.5, 1.0} triggers memcpy — on a dark frame whose μ−2.8σ<0 this silently returns linear, which may look like a bug ("auto-stretch does nothing"). At minimum, the UI must report what the auto-stretch decided.

---

## Ranked

**Three strongest attacks:**
1. **Normalization vs dawn ramp (Attack 3)** — data-backed (digest 16), must-fix, E25 is already the test; a warn-only default cannot pass it.
2. **Combine default decision order (Attack 2)** — correctness claim (proper coadd/IVW) contradicted by the plan's own experiment matrix; magic constant is indefensible against digest 11.
3. **Registration WCS-bootstrap ordering (Attack 1)** — the only *architectural* flaw; PC reintroduction is speculative on real data, WCS bootstrap unblocks P4 color gates and quality scoring.

**Two weakest (drop):**
1. **Attack 5 (GPU gating)** — partially moot: P2 already opens GPU default; the valid core (fix H2-1 first) is a single concrete work item, not a policy controversy.
2. **Attack 4 (display STF)** — display-only, master-invariant, and the plan already preserves linear-raw + alternatives; the robust-stats anchor is the only must-fix part.
