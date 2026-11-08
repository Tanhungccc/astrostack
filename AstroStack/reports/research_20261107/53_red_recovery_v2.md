# 53 — RED-team review: Star Recovery v2 draft (tiered)

Date: 2026-11-08. Author: A4 (RED), Star Recovery conference.
Input: Blue draft (DRAFT — Star Recovery v2 tiered: T0 config / T1 stack-native+Gaia /
T2 per-frame fixed / T3 Moffat wing-refill), digests 50/51/52, card 49.
Method: every attack point tested against code (`star_recovery.py`, `faint_detection.py`,
`cli.py`, `fits_stack.py`, `plate_solve.py`) and the digests. Verdicts: survives /
amended / killed.

---

## Attack 1 — Is Gaia G≤17 complete enough for T1? What fraction of suppressed stars are in Gaia?

**Verdict: SURVIVES, but the question is mis-aimed.** The recoverable set is bounded by
per-frame verification, not by Gaia: a star must reach z≥6 in ≥k frames to be verifiable
(`_PER_FRAME_Z_MIN=6`, star_recovery.py:207–232), i.e. G ≲ 16 on a Seestar 10-s sub.
Gaia DR3 is essentially complete G 12–17 (digest 50 §4) → coverage of the recoverable
set ≈ 100%. Stars fainter than the per-frame z≥6 floor are unreachable by ANY current
tier (they belong to proper coadd, card 39, not recovery). **The real T1 gap is not
completeness, it is photometry:** Gaia gives one band (G). "Deficit" per RGB plane needs
(a) a stack zeropoint fitted from ≥10 verified surviving stars and (b) a BP-RP → RGB
color transform — per-star flux error ±15–25% unless both are implemented. Plus Gaia
**variables**: deficit computed against mean G over/under-injects variables (I-1 below).
Amended spec: T1 requires zeropoint + color transform + vari veto as first-class
components, not "cross-match Gaia → deficit". Severity: MEDIUM (design gap, not fatal).

## Attack 2 — T2 on calibrated+registered frames: cost and remap fidelity

**Verdict: AMENDED, survives.** Cost: re-prep = one extra frame loop (load+calibrate+
register; no combine, no drizzle) ≈ the prep phase of a second stack — acceptable for a
post-stack op, but it must consume the **E25-filtered frame list**, which stack_fits
splices internally (fits_stack.py:4871–4876) and never returns → **one API change
required: stack_fits must return the kept-frame list** (also fixes D1-5/S6). Remap
fidelity: registration is Keys-cubic two-remap (fits_stack.py:2896–2921) — amplitude
preserved to ~1%, but the PSF is fattened ~0.3–0.5 px by the cubic kernel. Therefore:
refit **amplitude only** per registered frame (LSQ against the master-side shared
geometry — consistent because both went through the same warp); do NOT refit per-frame
Moffat shape on remapped planes. Amended spec: "T2 fits geometry once on the master
evidence field; per-registered-frame LSQ amplitude only; E25 list via returned frame
list." Severity: LOW-MEDIUM.

## Attack 3 — Post-blend residual gate: does it revert REAL recoveries?

**Verdict: KILLED as specified (digest 50 §2's "residual peak < 2–3σ").** In a 9×9
patch of pure noise, the max pixel ≈ 2.2–2.7σ routinely; the matched-filter z max over
m_eff ≈ 81/28 ≈ 3 resolution elements reaches ≈ 2.9σ. A 2–3σ threshold on the residual
**peak** false-reverts a large fraction of genuine recoveries whose residual is pure
noise. The gate must be on the **PSF-filtered residual z** (re-run
`psf_matched_significance` on the post-blend residual), threshold **≥ 3.5σ**
(above the measured 2.9σ noise floor), and **proportional**: revert only if
z_res > 3.5 AND the residual's fitted amplitude > 0.3× the blended amplitude (a
noise-level residual ripple must not revert a strong star; a misplaced phantom's
residual amplitude ≈ its own flux → reverts). Severity: HIGH if shipped unamended
(the gate that kills the cure).

## Attack 4 — Does T1's stack-native detection just re-find the 13% survivors?

**Verdict: KILLED for T1a as drafted; the real T1 is T1b.** Digest 50 §6 is
dispositive: sigma-clip coadds reject the intermittent survivors as outliers, master
residue ≈ 0 (measured 1437 vs 33522 ADU) — `faint_detection` on the master finds z≈0
at exactly the positions recovery exists for. Stack-native detection re-detects the 13%
already visible; **T1a adds nothing over no-recovery** (it re-detects survivors, and the
Gaia gate then blocks nothing new). The draft conflates two designs. T1b (catalog-first
forced photometry, digest 50 §4) is the real T1: for every Gaia star in frame, measure
deficit = expected(zeropoint, color) − measured(stack PSF flux) at the catalog position;
inject deficit-only; z_mf ≥ 1.5 becomes only a sanity veto, not an admission gate; honest
non-detections get nothing. T1b recovers the 87% class at position-exact coordinates
(phantom impossible by construction) — but its dependency chain is real (Attack 7).
Amended spec: delete "stack-native detection" from T1; T1 = catalog-first deficit
injection. Severity: HIGH (as drafted, T1 is a no-op wearing a Gaia costume).

## Attack 5 — Is the PCC-ordering guard enough?

**Verdict: AMENDED.** Header cards alone cannot implement exclusion: PCC needs the
**positions** (photometric_calib.py:556–560 matches on luminance), and the draft only
stamps counts (STARNSRC). Recovery must write a persistent sidecar (small FITS bintable
or text of blended positions), PCC excludes a 2×FWHM radius around each, background
extraction reuses the same sidecar (D2-4), and `--star-removal` in the same run warns
(D2-2). Without the sidecar the guard is unimplementable — the same sidecar also serves
as the audit artifact for S5 (zero-recovery no-trace). Severity: MEDIUM.

## Attack 6 — Interactions missing from digest 51

| ID | Interaction | Severity |
|---|---|---|
| I-1 | Gaia variables: deficit vs mean G over/under-injects; vari-flag veto or flux cap | MEDIUM |
| I-2 | Plate-solve failure silently empties T1 (S4 pattern again): must raise loud + fall back to T2 with telemetry (doctrine 5) | MEDIUM |
| I-3 | Partially-survived stars (deficit ∈ (0, full)): deficit-only tops up the measured part — correct by design, but needs a dedicated golden test | LOW |
| I-4 | Card 39 proper coadd changes the master the deficit is measured on — zeropoint re-fit per stack; synergy, no conflict | LOW |
| I-5 | T2 re-prep doubles I/O/RAM inside recovery (workers × frames × 3 planes float64) — perf budget row missing from the draft | MEDIUM |
| I-6 | E25 kept-list plumbing (stack_fits return signature) — single API change T1b AND T2 both need; do it once | HIGH (enabler) |
| I-7 | GUI pipeline (integration/pipeline.py) has no recovery — the phantom pain persists for GUI users; document or scope CLI-only | LOW |

## Attack 7 — Sequencing vs card 49 (sentinel)

**Verdict: NO conflict where the draft fears one; REAL conflict elsewhere.** Card 49
touches only `sentinel.py`'s analysis chain (its own file map: no `faint_detection.py`,
no `star_recovery.py`); sentinel observes pre-combine, recovery runs post-master (D2-7)
— they can land in parallel. The true sequencing risks are: **T1b requires card 34
plate-solve wired into the CLI** — verified `plate_solve.py` exists (110 lines,
`solve_field`) but `cli.py:1312–1325` passes neither `wcs` nor `gaia_catalog` to
recovery today, so the entire Gaia path is currently dead code from the CLI; and both
T1b/T2 need I-6. Order: T0+bugs+T2-core (zero new deps) → I-6 → card 34 → T1b.

## Attack 8 — Over-engineering: what to CUT for v2-minimal

- **T3 CUT.** Saturated-core repair is a different pain (already covered by card 30
  unclip research); it has nothing to do with phantoms/red stars. Do not bundle.
- **T1 CUT from v2** (both variants; revisit T1b after T2 proves and card 34 lands).
- **Binomial k-of-N formalization DEFER.** Digest 50 §6 itself ranks it a "clean-up";
  the order-statistics gates are tested and work — replacing them is churn without a
  failing test.
- **KEEP T2-core**, because both F50 phantom classes die from exactly two changes:
  (a) amplitude = bounded LSQ only (delete the `max(LSQ, F/V)` window-sum path,
  star_recovery.py:883–889 — the ×1108 mechanism) and (b) per-frame evidence on
  **calibrated + registered** planes (fixes D1-6 placement, D1-1/D1-2 frac≡1 no-ops by
  construction). Plus subpixel-centroid anchoring (the code already fits it in
  `_fit_geometry_on_shared`; the bug class was unregistered evidence, not integer cells).

---

## Verdict table

| Attack | Verdict | Severity |
|---|---|---|
| 1 Gaia completeness | survives, reframed (photometry is the gap, not completeness) | MEDIUM |
| 2 T2 calibrated+registered | amended (amplitude-only refit on warped frames; E25 list API) | LOW-MEDIUM |
| 3 Residual gate <2–3σ | killed → matched-filter z ≥3.5σ + proportional revert | HIGH |
| 4 T1 stack-native detection | killed (T1a no-op); T1b is the real design | HIGH |
| 5 PCC guard | amended (needs persistent sidecar, not header counts) | MEDIUM |
| 6 Missing interactions | 7 added; I-6 is the enabler | MEDIUM-HIGH |
| 7 Sequencing vs card 49 | no conflict; real deps are card 34 wiring + I-6 | LOW |
| 8 Over-engineering | T3 + T1 cut; T2-core kept; binomial deferred | — |

---

## RED v2-MINIMAL recommendation (what ships next)

1. **T0** — Seestar capture guidance: AI Enhance has no main-camera protocol switch
   (fw 3.3.1 runs `dnoise_1.rknn` unconditionally, digest 52); recommend
   `{"method":"set_stack_setting","params":{"save_discrete_ok_frame":true}}` and stack
   subs in AstroStack. Doc + optional CLI hint. Ships regardless.
2. **Bug fixes** — S1 (frac≡1), S3 (Gaia bypass), S4 (bare-except WCS), S5 (zero-
   recovery card), S8 (telemetry event + loud warning path). All small, all pinned.
3. **T2-core** — LSQ-only amplitude (delete max(LSQ, F/V)); per-frame evidence from
   calibrated+registered planes (re-prep accepted, perf budget I-5 recorded); geometry
   fitted on master side, per-frame amplitude-only refit; E25 kept-list plumbing (I-6);
   residual gate per amended Attack 3; keep existing order-stat consistency gates.
4. **PCC/star-removal/BEx guard** — recovery writes a position sidecar; PCC excludes
   2×FWHM; star-removal same-run warns.
5. Default OFF until the falsification gate passes; user eye-verdict S4 vs S5.

Cut: T1 (all), T3, binomial formalization. T1b returns as a researched follow-up behind
card 34 + I-6.

## The single falsification experiment

Re-run the F50 harness (`reports/f50_validation_20261108/f50_canary.py`, M45 set) with
20 synthetic stars injected (makemoffat parameterization, known position/flux) into
5-of-40 frames pre-stack, full pipeline, recovery ON (S5 config):

- (i) phantom class: **0** recovered positions >1.5 px from injected truth (today: 11/25
  offset-class up to ~30 px);
- (ii) flux class: median recovered/injected aperture-flux ratio ∈ [0.8, 1.2], **max
  ratio ≤ 3** (today: max 1108.693);
- (iii) regression guard: existing S5/S1 genuine-star canary band [0.85, 0.95]
  unchanged.

The one number to watch: **max_flux_ratio ≤ 3**. If any single recovered position
exceeds it, T2-core's amplitude story is wrong and the draft (not the code) must be
revisited.

*End of 53. Read-only research; only this file written.*
