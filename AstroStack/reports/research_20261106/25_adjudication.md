# 25 — Adjudication Decision Record (PM/Architect)

**Date:** 2026-11-06 · **Inputs:** `23a_blue_position.md`, `23b_red_critique.md`, `BUILD_PLAN_FROM_SCRATCH.md` v4, digests 11/13/16/19/21/22/24.
**Status:** final defaults for plan v5.

---

## 1. Ruling table

| # | Disputed default | Blue | Red | Verdict |
|---|---|---|---|---|
| 1 | Registration ordering | PC-first hybrid (coarse pre-bootstrap + fallback) | Star-match already primary; WCS bootstrap must precede PC | **AMEND** — ladder reorder |
| 2 | Combine default | Winsorized σ 3/3 + opt_wmean (fixed), proper coadd if PSF heterogeneous | Default must be data-driven at run time; 1.134 magic constant indefensible | **AMEND** — data-driven selection |
| 3 | Normalization / ramp policy | IKSS add+scale; warn when median >10× series | Warn-only is not a policy; quality-gated auto-exclusion | **AMEND** — auto-exclusion policy |
| 4 | Display stretch anchor | STF-style (ASIFitsView), μ/σ-anchored | μ anchor collapses on ramp frames; robust-median anchor is must-fix | **AMEND** — robust-median anchor |
| 5 | GPU policy | GPU only after parity gates + planner; safe-CPU default | Real blocker is H2-1, not planner; fix, then GPU default | **CONFIRM** (H2-1 gate) + amend timing — not blocked by phases |
| 6 | Phase shape | P0–P8 horizontal, E-matrix gates | Always-shippable vertical slices; eye-gate per slice | **AMEND** — vertical slice mandate on top of P0–P8 |

---

## 2. Rulings

### 1. Registration ordering — AMEND
Red's premise misfire is conceded (star-match affine is already primary, digest 13 §0; PC removed). The actionable defect is the degrade ladder in §2.3/v4 and digest 13 §6: PC sits **before** restricted plate-solve. On shipped data (M45 780–810 peaks, NGC7293 50–110, digest 16) star matching almost never falls through, so PC is speculative; WCS bootstrap is strictly more valuable (absolute anchor, quality scoring, unblocks P4 PCC/SPCC gates, cheaper restricted solve than blind all-sky).
**New spec line (§2.3):** ladder = (1) star triangle+RANSAC affine primary (existing); (2) relaxed floors; (3) restricted plate-solve vs projected Gaia skim (ref solved once up front; tolerance 0.7% quads, ≥4 matches); (4) hierarchical PC as **last-resort** translation bootstrap for degenerate/very-faint fields or large-translation trigger (peak/secondary ≥1.5, sharpness gate, rotation check — PC never feeds the stack on rotation); (5) reject with reason. Ref plate-solve becomes a **P2 gate item before the PC path** (it unblocks P4). PC code stays out of the default path until the ladder reaches it. Hidden-risk #1 accepted: reference-frame selection must exclude quality-gated frames (see §3).

### 2. Combine default — AMEND (data-driven)
Blue's statistics are sound (IVW = BLUE; winsorized bounded influence for small N) but Red is right that the default is fixed at spec time while the plan's own E21/E25 should decide it. Seestar evidence breaks the homogeneous-PSF assumption *a priori* (FOCUSPOS 1225–1242, CCD-TEMP 27–37 °C across 825f; digest 16). Digest 11 §4.3 explicitly warns against the 1.134 HST constant.
**New spec line (§2.5):** combine selection is **data-driven at run time** — per-frame PSF estimates (FWHM/HFD spread from registration telemetry) at stack time; **FWHM CV >10% (or E21 evidence) → proper coadd** (eps regularization, float64); else opt_wmean + winsorized. GESD kept selectable for N≥15. Winsorize remains a rejection pre-pass, never the variance source; replace the 1.134 constant with MAD/Sn/Qn-based scale (consistency constants 1.4826/1.1926/2.2219) or the exact winsorized-variance correction. PCD σ maps computed from calibrated (normalized) frames.

### 3. Normalization / ramp policy — AMEND
Blue's IKSS add+scale is correct for scale changes, but warn-only fails E25 as specified ("correct warning" is not a gate). Red's data case is decisive: median 1245→28k, MAD inflated by √28k≈167 ADU noise; scalar add+scale cannot remove the spatial dawn-sky gradient.
**New spec line (§2.4):** **quality-gate auto-exclusion** — per-frame robust background (median over star-masked tiles) ratio > 10× robust series median → frame auto-excluded from stacking: non-destructive, badge in sequence table, user override allowed, logged to telemetry. Gate on **monotonic trend** detection, not level alone (avoids false positives on legitimate filter/flat changes). For surviving ramp-adjacent frames with residual spatial gradient > threshold, fit per-frame 2D polynomial background before combine (PCD σ honesty). **E25 must pass with auto-exclusion; warn-only is NOT acceptable.** Reference-frame selection excludes excluded frames.

### 4. Display stretch anchor — AMEND
Blue's STF curve is strong evidence (decompiled, matches Siril MTF family), but Red's μ-anchor failure mode is real and measurable: on ramp tails (μ≈35k, σ≈12.5k) min clamps to 0 → identity collapse → washed-out; on star-rich M45, μ pulled up by saturation hides background. Display-only blast radius keeps severity low, but the anchor fix is mandatory.
**New spec line (§2.9):** auto-stretch uses **robust-median stats** (median/MAD) for min/mid anchors, with clamp; keep the STF transfer formula (`min=clamp(med−k·σ,0,1)`, mid anchor at 15% gray, identity fast-path). Display-only, master-invariant; MTF/GHS/asinh/zscale/histeq remain options. Anti-clipping guard retained (skip above 50000/16-bit). UI/report states what auto-stretch decided (no silent identity). Keep linear-raw initial toggle until user hits "Auto-stretch". AWB before stretch, one shared curve.

### 5. GPU policy — CONFIRM with timing amend
Both sides agree H2-1 (bilinear-vs-cubic, ~7% peak-flux loss) is the true gate. Red's "planner ceremony" critique is accepted: the planner's job is VRAM/tile/batch **budgeting**, not device gating. Blue's no-silent-fallback and telemetry `gpu_fallback` are confirmed.
**New spec line (§3/§5):** GPU default is gated **only** on H2-1 warp parity (order=3 in fused path; forced-best parity per gate, ≥90% match), not on phase completion — once parity passes, default GPU with mandatory telemetry + no-silent-fallback + `--backend cpu` escape hatch; this may land before P2 if the fix lands. Startup probe budget ≤2 s. WDDM serialization caveat stands (stay empirical).

### 6. Phase shape — AMEND
Red's "user judges by eye" point is correct: nothing today is visible until P5. The E-matrix remains valuable as acceptance criteria, but delivery must not wait.
**New spec line (§5):** keep P0–P8 milestones and gates, but mandate **vertical shippable slices — "always-shippable"**: after each phase, a working CLI/GUI slice renders a canary image passing an eye-gate (P0→CLI stack→FITS→stretched JPG exists today; pull GUI preview + auto-stretch into an early slice; register WCS bootstrap; data-driven combine; color; then orchestration/perf). Release after the preview slice. E-matrix stays as acceptance metrics per phase, not a replacement for a shipping slice.

---

## 3. OPEN decisions — experiments (from digest 24) with owners

| Decision | Deciding experiment | Owner |
|---|---|---|
| Combine default (proper coadd vs IVW) | **E21** (Q8) — does proper coadd win on real PSFs? | Algorithm Lead + Data/QA |
| 1.134 replacement calibration | **Q7** — Monte Carlo on real M45/NGC7293 noise; publish k-calibration curve | Algorithm Lead |
| Registration subpixel path + 0.05 px parity gate | **Q9** — PC subpixel bias under Seestar undersampling (synthetic sweep) | Algorithm Lead |
| Ramp auto-exclusion threshold (10×) and trend gate | **E25** (Q10) — kept vs flagged vs dropped A/B | Data/QA |
| Reference-frame selection rule | Q10+hidden-risk #1 — must exclude gated frames | Algorithm Lead |
| Display stretch robust-anchor constants (k, 15%) | Q23 + eye-gate kappa study; Q4 (master vs stretch verdict) | GUI Lead + Data/QA |
| GPU default timing / VRAM worst case / bitwise | **Q17/Q18/Q19/Q20** — planner accuracy, 825f peak VRAM, bitwise, fault-injection | Compute/Perf Lead |
| Canonical dataset completeness (DSLR set) | **Q25/Q3** | Data/QA |
| "Beauty" metric evidence | Q1/Q31/Q32 — reviewer-blind ranking r≥0.7; anti-gaming | PM/Architect + Data/QA |

---

## 4. v5 delta — exact edits to BUILD_PLAN_FROM_SCRATCH.md

- **§2.3:** Reorder degrade ladder: star match+RANSAC affine → relaxed floors → restricted plate-solve/WCS bootstrap (ref solved once) → hierarchical PC last-resort (peak/secondary ≥1.5, rotation check; translation-only) → reject with reason. Ref plate-solve is a P2 gate item before the PC path.
- **§2.4:** Replace warn-only with **quality-gate auto-exclusion** (per-frame star-masked median >10× robust series median, monotonic-trend gate, non-destructive, badge + user override, logged). E25 must pass with auto-exclusion; warn-only not acceptable. Reference-frame selection excludes excluded frames.
- **§2.5:** Combine default **data-driven**: FWHM CV >10% (or E21) → proper coadd; else opt_wmean + winsorized. GESD selectable for N≥15. Drop 1.134 as variance source → MAD/Sn/Qn or exact winsorized-variance correction. PCD σ from calibrated frames.
- **§2.9:** Auto-stretch uses robust-median (median/MAD) anchors, clamp kept, STF curve kept; display-only; UI reports decision; linear-raw initial toggle.
- **§3/§5:** GPU default gated on H2-1 warp parity only (not phase completion); after pass → GPU default + telemetry + no-silent-fallback + `--backend cpu`; planner is budgeting-only.
- **§5:** Add always-shippable vertical slices (canary image + eye-gate per phase); preview/GUI work pulled earlier; release after preview slice.
- **§6:** E25 acceptance = auto-exclusion path, not warning.
