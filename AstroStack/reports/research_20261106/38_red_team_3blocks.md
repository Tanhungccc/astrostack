# 38 — Red Team: the "3-Block Heart" Mental Model (Detect → Register → Integrate)

**Date:** 2026-11-07 · **Role:** red team · **Inputs:** user's proposed mental model (3 blocks: Star Detection & Centroiding; Registration triangle+RANSAC+affine warp; Robust Integration σ-clip+mean/median, drizzle optional).
**Evidence:** `BUILD_PLAN_FROM_SCRATCH.md` v5, digests 11/16/18/22/25, `docs/08_PROGRESS.md` (tail), repo modules `star_recovery.py`, `sentinel.py`, `registration/star_alignment.py`, `stacking/drizzle.py`. Digest 36 (simplification/speed) does not exist in `reports/research_20261106/` — noted, not a blocker.

---

## 0. Verdict (one paragraph)

The user's model is the correct **spine** and the correct **dependency order** — detect → register → integrate is genuinely the DAG backbone, and the sub-pixel/interpolation emphasis matches our measured gates. But as a description of *our* pipeline it is the skeleton without the organs that actually killed past stacks. Our own incident log shows the failures came from blocks **outside** the 3: uncalibrated pedestal (contrast 100× lower than Siril), Seestar AI star suppression (5/40 ≈ 13% intact → star-less v8/v14), the dawn ramp (17% of M45 frames, background mean 35k vs 1.3k ≈ 27× → garbage stack unless quality-gated), and display artifacts blamed on the pipeline. The model also silently upgrades two blocks ("reject >3σ then mean", "triangle+RANSAC per frame") into harder contracts than our data needs — one too naive, one too heavy. Corrected model: **6 blocks + 1 cross-cutting verification spine** (§5). Tags: **LÕI** = core transformation (the true heart), **GHÉP** = grafted block (absent from the classic model, decisive for Seestar).

---

## 1. Point-by-point adjudication

### 1.1 Missing blocks — AGREE, model must expand (→ 6 blocks)

Evidence that the missing blocks are as "heart" as the classic 3:

- **Calibration/Cosmetic.** Seestar data: `BZERO=32768`, in-camera bias `BIAS=1110` leaves pedestal ~500–900 ADU (digest 16); the Siril bench comparison (08_PROGRESS 2026-11-04) showed our output uncalibrated = pedestal ~1185 ADU, **contrast 100× lower** — pixel-correlation gates were meaningless until calibrated. CFA GRBG + flat correctness has a block gate: R/G/B plane spread ≤ 1 ADU (measured 0.55; validation §1.1). Cosmetic/CR: ≥97% removal, false-rej ≤0.30% (§1.2). These run *before* any star can be trusted.
- **Normalization + quality gate.** Adjudication #3 (digest 25) already ruled: M45 dawn ramp = 38 frames (17%), background median 1245→28311, mean up to 35k (**27×**); scalar add+scale cannot remove the spatial gradient; **auto-exclusion is a must-fix; warn-only is NOT accepted; E25 must PASS.** A stack that integrates ramp frames is garbage regardless of how good detect/register/integrate are. This block is not optional plumbing — it changes *which frames exist*.
- **Background/gradient.** Display-artifact history (R12): dark/concave corner from subtract-bg+gaussian-reflect+MTF anchors, the "46% ring" was a display artifact, rim fixed only by crop-before-bg. Gates: ring ≥0.90, kernel-veto (§1.8). Post-stack, but a gate-carrying block.
- **Color calibration.** ΔE2000 median ≤2–3 / p95 ≤5 (§1.9, E24); PCC/SPCC; unlocked by WCS bootstrap (adjudication #1: ref plate-solve "unblocks P4"). Separate block because its gates are catalog-based, not pixel-based.
- **Verification (cross-cutting).** Sentinel split-half exists (`sentinel.py`: σ_pred = per-group moments + block-median + model floor; Hough confirmation; offender repair re-combine). Validation standards (digest 22) assign PASS/WARN/FAIL verdict rules to *every* block. This is the spine that made "0.0000 px parity" fake-parity bugs (R01) detectable. The 3-block model has no place for it; it must be a first-class citizen.

So: **yes — 6 blocks + verification spine** (map in §5).

### 1.2 Detection block is NOT classic — AGREE (redefine, don't just add)

Digest 16 + R09: Seestar firmware AI denoiser suppresses stars **per-frame**: measured **5/40 intact ≈ 13%**; master max 1437 vs raw-frame max 33522. Consequences:

- The classic problem "distinguish star from noise" is upstream-corrupted, not upstream-solved: the firmware removed the signal we need, while M45 noise peaks (780–810 >12σ/frame) inflate naive detection.
- Detection must drive **RECOVERY**, which already exists and is productionized: `star_recovery.recover_suppressed_stars` (825f run: 118k pixels blended, STARNSRC=5104; cross-frame consistency ≥2 frames, temporal gates median-gap ≥2 kills satellite bursts, soft priors z4/compact0.40/elong0.30, blend A=max(A_lsq, F/V) fixing aperture flux 0.43→0.91).
- Detection also drives **rejection protection**: the v8 disaster was sigma-clip deleting the surviving bright samples of suppressed stars. One detector, three consumers: registration matches, recovery evidence, rejection/repair masks. The user's model wires detection only into registration — that wiring is what produced a star-less stack that "passed" numerically.

### 1.3 Registration — PARTIALLY AGREE (simplify the default, keep the ladder)

- Data reality: EQMODE=1, mount-tracked, no rotation, translation ±60 px, **no WCS** in headers (digest 16). Per-frame truth gate <0.05 px (measured 0.0287 max, 60-px frames included). For this contract, full triangle-similarity + RANSAC affine *every frame* on 780–810 peaks is overkill; hierarchical phase correlation is already 1.0 s/frame and parity-true.
- **No conflict with plan v5 §2.3 / adjudication #1**: the adjudicated ladder is star-match (primary, exists in `registration/star_alignment.py`) → restricted plate-solve/WCS bootstrap → hierarchical PC **last-resort** (peak/secondary ≥1.5, rotation check) → reject with reason. The user's star-first ordering *agrees* with the adjudication. The correction: frame the triangle+RANSAC path as the ladder rung it is (and the WCS-bootstrap unlocker for P4 color), not the mandatory per-frame core. Rotation/mosaic use-cases keep affine; that is why it stays implemented, not default.
- Hidden coupling the model misses: reference-frame selection and quality scoring consume registration telemetry, and registration must exclude quality-gated frames (adjudication hidden-risk #1).

### 1.4 Integration — AGREE: "reject >3σ then mean" is dangerous oversimplification

Four measured reasons the naive version fails here:

1. **σ must be modeled, not sampled.** Global 3σ on ramp frames: MAD inflated to √28k≈167 ADU → clip tolerates the garbage or rejects everything. Per-pixel PCD model σ²=max(y,0)+r² (digest 11 §3; gain 19.4183 e-/ADU, bias 1018.3 measured). False-rej floor 0.27% at 3σ — the ≤0.1% target is below the Gaussian floor (§1.5 explicitly warns this).
2. **Determinism is part of the contract.** Batch-local vs global divergence bug: CPU 582 vs GPU 1 rejects (12.7× false-rej inflation, R08); float64 Kahan/Neumaier accumulators + chunk-fixed bitwise (digest 11 §6; R07/R13). "Then mean" hides all of it.
3. **Sentinel is the safety net.** Split-half sentinel with σ_pred caught the diluted-offender bug (P75 < threshold on dilated masks) that would have shipped a satellite-trail stack (08_PROGRESS 2026-11-06 WIP). A naive clip has no observer.
4. **Data-driven combiner, not fixed one.** Adjudication #2: FWHM CV >10% → proper coadd; else opt_wmean + winsorized; drop the 1.134 magic constant for MAD/Sn/Qn (1.4826/1.1926/2.2219).

**Drizzle geometry contract:** with drizzle the block is no longer "warp, then integrate": each input pixel scatters its footprint (side pixfrac·p_in) onto the output grid with weight w_i·A_ij, output PSF = P_in ⊛ box(pixfrac·p_in), plus a variance map (digest 11 §5.3). `stacking/drizzle.py` implements exactly this (RawKernel precedent). Also the resample-**once** rule and resampling-induced noise correlation (Aniano) change rejection thresholds downstream — the model's clean stage boundary does not survive drizzle.

### 1.5 What the model gets RIGHT — keep

- **The DAG spine.** Detect → register → integrate is the true dependency order; every one of our phase gates (P2 before P3, §1.3→§1.5 validation table) matches it. Nothing in the corrected model reorders the spine.
- **Sub-pixel accuracy emphasis.** Our measured gates are exactly this: translation truth <0.05 px, GPU parity 0.0001–0.05 px, PC subpixel bias study (Q9). The model's instinct matches the hardest numbers we track.
- **Interpolation quality emphasis.** H2-1: fused bilinear vs cubic order=3 cost ~7% peak flux (R06, high prob); the fix (e2c4d2c) and the pinned order=3 contract were among the highest-value parity fixes. The user is right that interpolation is not a detail.
- **PSF fit inside detection** — matches our psf_fdr/Moffat investment and the A=max(A_lsq, F/V) flux fix.
- **Drizzle as optional** — correct; drizzle only pays when undersampled (Seestar FWHM ≈ 2–2.5 px is borderline; keep opt-in).

---

## 2. Corrected block model (final N-block map)

| # | Block | Tag | Content / evidence anchor | Gates (digest 22) |
|---|---|---|---|---|
| B1 | **Calibration + Cosmetic** | **LÕI** (for Seestar; missing from classic 3) | BZERO/pedestal, dark/flat, CFA GRBG, CR/hot-pixel; plan v5 §2.1–2.2 | sky ±2%, plane spread ≤1 ADU, CR ≥97%, star flux ≥99% |
| B2 | **Detection & Centroiding (redefined)** | **LÕI** | adaptive threshold + COM/PSF centroid (classic) **+ recovery duty** (star_recovery, consistency/temporal gates) **+ rejection protection**; satu 65535 excluded | 20/20 ≤1 px, phantom 0, flux ratio →1 |
| B3 | **Registration** | **LÕI** (simplified default) | translation-first ±60 px; triangle+RANSAC affine = ladder rung; WCS bootstrap (unlocks color); PC last-resort; bicubic order=3 warp (H2-1 pinned) | truth <0.05 px, canary ≥99%, parity ≤0.05 px |
| B4 | **Normalization + Quality Gate** | **GHÉP** (adjudicated must-fix) | IKSSlite add/scale + overlap; auto-exclusion (median >10× series OR monotonic trend); ref-frame excludes gated frames; E25 | sky ±2%, flux ±5%, ramp auto-exclusion PASS (warn-only = FAIL) |
| B5 | **Robust Integration** | **LÕI** (upgraded) | PCD σ_pred per-pixel; IVW/opt_wmean; data-driven proper-coadd switch (FWHM CV >10%); winsorized/GESD; Kahan/Neumaier float64 bitwise; Sentinel split-half observer; drizzle = scatter contract | false-rej ≤0.30%, SNR ±2%, bitwise, PSF ≤1.05× (drizzle) |
| B6 | **Post: Background + Color + Display** | **GHÉP** | ABE/gradient star-masked (kernel veto), PCC/SPCC, robust-median-anchor stretch, sRGB always | ring ≥0.90, ΔE2000 ≤2–3, clip ≤0.1%, sky 0.25±0.05 |
| V | **Verification spine (cross-cutting)** | **LÕI** (the real guarantee) | Sentinel, per-stage PASS/WARN/FAIL, telemetry no-silent-fallback, injection-recovery + anti-gaming validation of the validators | verdict rules table §3 digest 22 |

Dependency order: **B1 → B2 → B3 → B4 → B5 → B6**, with V observing every arrow and B4's gate feeding back into which frames reach B3/B5. The classic 3-block model = B2+B3+B5; it is the spine, but B1/B4/B6/V are where our measured history says stacks actually die.

---

## 3. Three traps when implementing the user's version

1. **Trap "detection finds stars."** Implementing classic threshold+centroid as a self-contained block re-creates the star-less v8/v14 stack: with 13% of stars intact per-frame and sigma-clip eating survivors, the stack passes numeric gates and fails the eye. Detection must be shared infrastructure (registration matches + recovery evidence + rejection masks) with cross-frame consistency gates from day one — `star_recovery.py` is the reference implementation, not an add-on.
2. **Trap "3σ then mean handles outliers."** Without (a) per-frame normalization + quality gate FIRST and (b) a modeled σ (PCD σ_pred) instead of sampled scatter, the dawn ramp poisons both the rejection statistics and the mean; the stack bakes a gradient and E25 fails. And a naive float32 mean breaks the bitwise-reproducibility contract (batch nondeterminism R07/R13) that all our parity tests rely on. Rejection is the last line of defense, not the garbage handler.
3. **Trap "register, then stack — two clean phases."** Building warp and integrate as independent stages without the pinned contracts reintroduces measured bug classes: interpolation-order flip (bilinear vs cubic = 7% flux, H2-1), phase-correlation clip-class (0,0) on real ±60 px drift → 41 px FWHM smear (R04), resample-twice/correlated-noise blindness, and drizzle's changed geometry (warp→scatter). Also: quality gating must run **before** reference-frame selection (adjudication hidden-risk #1), an ordering constraint invisible in the 3-block model.

---

## 4. Bottom line

Keep the user's 3 blocks as the **spine** — they got the order, the sub-pixel discipline, and the interpolation contract right. Graft B1/B4/B6 and the V spine (§2), redefine B2 around recovery (our data's defining property), downgrade B3's per-frame algorithm from "triangle+RANSAC always" to "translation-first ladder," and upgrade B5 from "reject >3σ then mean" to σ_pred + determinism + Sentinel + data-driven combiner. That is exactly plan v5 §2 expressed as a mental model.
