# Blue Team Position Paper — Plan v4 Defaults

**Date:** 2026-11-06 · **Author:** Blue Team (proposal advocate) · **Counterpart:** Red Team review
**Sources:** `BUILD_PLAN_FROM_SCRATCH.md` v4; digests 02, 05, 06, 07, 08, 11, 12, 13, 14, 16, 19 (`reports/research_20261106/`).

---

## 1. Registration: phase-correlation-first, star-match RANSAC affine fallback

**(a) Claim + evidence.** Seestar S30 Pro data is translation-dominated: `EQMODE=1` (mount-tracked), no field rotation, jitter ±60 px, and star fields that can be sparse (NGC7293: ~50–110 detected peaks/frame; M45: star-rich but hundreds of saturated 65535 pixels) — [16]. Hierarchical FFT PC with Hann window + Foroosh/parabolic subpixel + Guizar-Sicairos upsample is the cheap, star-count-independent estimator ([13] §4, §6), costs only ~0.034 s/frame for the FFT and 0.157–0.172 s/frame for the full GPU registration path ([05] §1). Star matching (triangle RANSAC affine, already implemented in the repo, [13] §0) stays as the primary model for rotation/scale; PC acts as coarse pre-bootstrap and as the fallback when stars are too few. This mirrors what the reference tools actually do: Siril ships a DFT phase-correlation registration method ([02] §5), OriginStack seeds star matching with a pyramid+FFT phase-correlation shift ([08] §7).

**(b) Why alternatives are worse/riskier.** Star-only registration fails exactly where our data is weakest: AI-denoised Seestar frames suppress faint stars, so detection cascades must relax thresholds ([13] §6), and with <8 mutual stars matching degenerates. Centroid error floors (0.02–0.05 px) are irrelevant for a ±60 px bulk shift. Pure PC cannot model rotation — hence the hybrid: PC never replaces star matching for rotated/scale-varying stacks ([13] §6: "if rotation > several degrees and only PC succeeded, do not stack").

**(c) Anticipated objection + rebuttal.** *"PC is fragile on astrophotos — edge leakage, gradients, and it measures bulk translation, not a model; star matching already covers this."* PC is never the only solver: it is gated by a peak-to-secondary ratio ≥1.5 ([13] §4.5), Hann-windowed to bound edge bias (~0.1 px worst case, [13] §4.3), and runs hierarchical (1/8 → full res) so coarse levels use box blur, not strided decimation ([13] §4.4). The decision tree ([13] §7) degrades deliberately: star+RANSAC → relaxed floors → PC → restricted plate solve → reject with reason. PC only wins when it is all that can win.

**(d) Caveats.** PC is translation-only; low-confidence frames are marked and can be rejected if rotation is present. Peak gate will fail on the M45 dawn-ramp tail (σ inflated, μ huge — [16]): that is correct behavior, not a bug — the frame should star the rejected path. Working subpixel floor is 0.02–0.05 px, not sub-0.01 ([13] §1.2).

---

## 2. Combine default: winsorized σ 3/3 + opt_wmean (inverse-variance); proper coadd only when PSFs heterogeneous

**(a) Claim + evidence.** Siril's own default is winsorized σ 3.0/3.0 ([02] §3, `settings.c:233-235`) — the industry's battle-tested CR rejection. Theory ([11] §4): winsorizing keeps sample size and bounded influence, which is explicitly better for small N (N≤10) than clipping; a 3σ clip removes <0.3% of good pixels and catches CRs. Inverse-variance weighting is the BLUE/Gaussian MLE combination ([11] §2.1) and is insensitive to variance-estimation error (τ=0.2, N=8 → 3.5% efficiency loss, [11] §7.1). Proper coadd (Zackay–Ofek 2017) reduces *exactly* to IVW when PSFs are identical ([11] §1) — so it is provably unnecessary as a default when PSFs are homogeneous, and it is 2N real FFTs of cost with per-frame PSF estimation ([11] §1, [08] §5).

**(b) Why alternatives are worse/riskier.** Plain mean is dominated by CRs (heavy tails reverse ARE, [11] §4.4); median alone loses Gaussian efficiency (ARE 0.637); GESD has low power for N≤10 ([11] §4.2). *Wrong* weighting (pure pixel-variance 1/σ² on signal) is measurably harmful: −12.5% SNR on heterogeneous exposures vs equal weights ([11] §7.2) — the plan's `opt_wmean` must therefore use MLE-matched weights (w∝t/(bt+r²)) when exposures differ. Defaulting to proper coadd would add FFT cost, PSF-estimation fragility, and Fourier-domain eps-regularization risk for zero gain on the homogeneous-PSF case — the Seestar case.

**(c) Anticipated objection + rebuttal.** *"You claim to beat Siril but copy Siril's default; IVW is just a weighted mean Siril also has."* The default is the safety floor, not the ceiling: the matrix additionally ships GESD, Stetson auto-adaptive, DSS entropy average, median-kappa-sigma, linear-fit, artifact masks, and rejection maps — items Siril verifiably lacks (entropy, auto-adaptive, rational background calibration: [06] §4). The *differentiator* is proper coadd, gated behind PSF-heterogeneity detection (FWHM variation >10%) and validated by E21 (proper coadd vs opt_wmean). *"Winsorized σ breaks on the dawn ramp."* Per-pixel rejection runs on *normalized* frames (IKSS, §3); E25 is a dedicated dawn-ramp gate with a frame-level median warning (>10× series median → warn/drop, [16] + v4 §2.4).

**(d) Caveats.** Winsorized σ is biased in heavy tails (documented; acceptable tradeoff, [11] §4.3). For N<8 use percentile/winsorize, not GESD ([11] §4.2). IVW requires per-frame background subtraction and a PCD σ map ([11] §3); if the proper-coadd path later wins E21 on real variable-seeing stacks, promoting it to default is a one-line decision (see §Concessions). The 1.134 factor is validated HST-era practice; we retain Siril's exact loop ([02] §3).

---

## 3. Normalization: IKSS additive+scale

**(a) Claim + evidence.** IKSSlite (clip ±6·MAD → median → bwmv·0.991 scale) is Siril's verified estimator ([02] §2); the additive+scale combination (`ADDITIVE_SCALING`) corrects both pedestal *and* dynamic-range differences. That is exactly what the M45 dawn ramp demands: the last 38/221 frames (17%) ramp to ~27× brighter backgrounds (median 1245 → 28k, [16]) — additive-only cannot fix a scale change, mean/std-based estimators are non-robust.

**(b) Why alternatives are worse/riskier.** Global mean/std normalization would be destroyed by the ramp tail; multiplicative-only leaves offset mismatch; DSS's histogram-median models are actually a more complex 3-point piecewise fit (offset/linear/rational, [06] §2.3), not simpler. IKSSlite is one pass, two sorts, negligible cost.

**(c) Anticipated objection + rebuttal.** *"Siril's own IKSS is enough; why add scale?"* Because the data says so: a 27× background scale change is the single largest measured failure mode in our real corpus ([16]), and Siril's own mode list includes additive+scale for this reason ([02] §2). Scale normalization is the cheapest robustness win; overlap-based GSL-LU refinement comes later for maximize-framing mode ([02] §2).

**(d) Caveats.** IKSS assumes symmetric contamination; extreme ramps still need the warning threshold to drop frames. Overlap solve needs ≥3 non-zero overlap pixels per pair — fall back to global when blank areas dominate ([02] §2).

---

## 4. Display/export stretch: verified auto-stretch (STF-style) as GUI default

**(a) Claim + evidence.** REA decompilation of ASIFitsView (ZWO's own FITS viewer) recovered the exact formula: `min=clamp(μ−2.8σ,0,1)`, `max=1`, `mid=min+0.85Δ/(0.7Δ+0.15)`, μ anchored to 15% gray; 65536-entry LUT; identity fast-path; AWB *before* stretch with one shared curve ([19] §Stretch algorithm). This matches the verified Siril MTF auto-stretch family (shadows −2.80σ, target background 0.25; [02] §8, [14] §2.4). Shared-luminance stretch is the color-preserving default ([14] §4.3, §5; repo gotcha: per-channel stretch → casts).

**(b) Why alternatives are worse/riskier.** The current MTF-fixed default is manual, not auto; per-channel auto-stretch is the classic cast source; asinh/GHS have parameter sets novices cannot set (β, SP/D/B/LP/HP) and belong as options. The verified default is exactly the baseline ZWO users already expect (their vendor's viewer), derived from measured binary behavior rather than folklore.

**(c) Anticipated objection + rebuttal.** *"Reverse-engineering ZWO's viewer proves nothing about quality; PixInsight STF is the real bar."* PixInsight's STF closed form is unpublished ([14]); Siril's MTF (same family) is verified from source, and the ASIFitsView math is verified from a decompiled binary. For a Seestar-targeting tool, aligning with the vendor's own display expectation is a UX feature, not an admission. The 2.8σ crop and 15% gray anchor are tunable constants, and the option set (MTF/GHS/asinh/zscale/histeq) remains.

**(d) Caveats.** Heuristic assumes well-behaved μ/σ; must mirror the anti-clipping guard (skip stretch when μ > 50000/16-bit, [19]) for blown fields; sRGB encode + dithering must come last ([12] §5.5, §6.1).

---

## 5. Performance: GPU only after parity gates; adaptive `perf/`; no-silent-fallback; safe-CPU default

**(a) Claim + evidence.** The fused GPU warp uses bilinear (order=1) while the CPU reference uses cubic (order=3) — a measured ~7% peak-flux loss at subpixel dither (parity issue H2-1, [05] §1, §5). Silent GPU fallback is the #1 ranked risk from measured history — including a *fake* 0.0000 px parity claim — with telemetry `gpu_fallback` and probe-mirror-production as the mitigation ([18] top-10, v4 §8). OpenBLAS oversubscription is measured: workers=16 unset → 8.01 s/frame (3.5× regression) ([05] §2). Canary-30 shows only ~1.5× GPU wall gain today (25.7 vs 38.0 s, [05] §1) — not worth shipping a known-defective warp.

**(b) Why alternatives are worse/riskier.** Shipping GPU-default before the warp contract is fixed means softer stars ship silently; the reputational cost of a "GPU makes it blurrier" report outweighs 1.5×. No-silent-fallback turns backend selection into an auditable decision (mode, reason) instead of a guess — the exact failure the risk register records.

**(c) Anticipated objection + rebuttal.** *"Competitors ship GPU acceleration; CPU-only-default forfeits the speed claim."* The gate is a one-line flip (`test_fused_warp_parity.py` + E13/5/6/7 tags; [05] §5, v4 §5) — the plan ships GPU *as soon as* it is correct; the default is safe-CPU *until then*. The 10×-class win (fused device-side combine, 3–4× on the combine-dominated wall, [05] §5) *requires* the warp contract to be right first.

**(d) Caveats.** Parity gates rest on synthetic + F50 real sets; WDDM laptop gains are modest, and I/O (FITS read) never goes GPU (transfer-bound, [05] §3). Startup probe budget ≤2 s ([05] §4.4).

---

## 6. Phased build P0–P8 with gates; validation standards per step (E1–E25 incl. new E25 dawn ramp)

**(a) Claim + evidence.** Every phase has numeric gate criteria (e.g., P2: synthetic reg <0.2 px, F50 real parity; P4: ΔE2000 <5, ring 99.6%; P7: 825f ≤200 s; E25 is new and targets the measured M45 ramp, v4 §5–6). The risk register is built from *measured* incidents — fake parity, 3.5× oversubscription, 16.4 s/frame env-dependent regression ([18]) — so gates are calibrated to real failure classes, not ceremony. Cross-validation against Siril (E12) provides external ground truth.

**(b) Why alternatives are worse/riskier.** Big-bang delivery compounds independent failure modes (GPU fallback, float nondeterminism, registration regression — the top risks) with no early-warning; phase gates give kill criteria before downstream phases inherit a broken layer.

**(c) Anticipated objection + rebuttal.** *"Gates slow velocity; red-team reviewing AI is theater."* Gates are cheap relative to the rework they prevent; red team is an independent role (AI3) with different incentives, and E12 cross-validation is external. The suite is green at 863 tests today; gates are pass/fail on numeric criteria, not vibes.

**(d) Caveats.** Beauty gates are partly subjective — mitigated by objective proxies (FWHM ≤1.8×, roundness, bg σ growth ≤15%, ΔE, core sat; [14] §6).

---

## 7. Company-style process (§9): roles, ADRs, red-team per gate, telemetry/flight recorder

**(a) Claim + evidence.** Trunk-based small commits, per-phase GATE sign-off, ADRs for architectural decisions (interpolation contract, combine default, viewer backend), JSONL telemetry + flight-recorder watchdog for long runs, release train, and license hygiene (no GPL bundling — Siril twin avoided; PySide6 LGPL dynamic + notice; [18][20]).

**(b) Why alternatives are worse/riskier.** Ad-hoc process is exactly how the recorded failures happened (parallel AI writes to `fits_stack.py`; stale 3.10 exe; over-subscribed BLAS). Roles map to the TRIAD with separate red-team — review cannot be self-review.

**(c) Anticipated objection + rebuttal.** *"Process overhead for a hobby-scale project."* The corpus is now 1,046 real frames on 15 GB RAM/8 GB VRAM; the failure modes measured are team-scale, not hobby-scale. Costs are small (ADRs are one page; telemetry is JSONL).

**(d) Caveats.** Red-team reviews add latency; mitigated by reviewing only at gates, not per commit.

---

## Verdict: most defensible decisions

1. **PC-first hybrid registration** — evidence-backed by the actual data profile ([16] translation-only ±60 px, sparse faint-star fields), cheap (0.034 s FFT), mirrors Siril/OriginStack practice, and degrades deliberately rather than failing.
2. **Verified auto-stretch (STF-style) as GUI default** — decompiled, manufacturer-aligned, color-safe shared curve; the strongest *measured* evidence in the plan.
3. **GPU only after parity gates, no-silent-fallback, safe-CPU default** — converts a measured past failure (fake parity, bilinear-vs-cubic) into a gate; the "default" is a one-line flip once correct.

## Concessions most likely under pressure

1. **Proper coadd: conditional → default.** OriginStack ships it default-on ([08] §5) and it is the scientific differentiator; if E21 shows it beats winsorize+IVW on real variable-seeing stacks, promote it. This is a default-ordering question, not an algorithm removal.
2. **Winsorized σ 3/3 vs PCD-σ-aware/GESD defaults.** For N≥15 deep stacks, GESD (or σ-map-flagged winsorize) may edge out SD-based winsorize; concede the *default* if E-series validation shows improvement, keeping winsorize for small N where it is provably better ([11] §4.2).
