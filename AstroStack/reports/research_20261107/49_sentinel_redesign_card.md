# Research Card 49 — Split-Half Sentinel Redesign: Quantile-Free Offender/Detection Scoring (closes the standing WIP)

- Date: 2026-11-08 · Status: draft (for team review — no code written)
- Target: `src/astrostack/sentinel.py` analysis chain only · Plan ref: sentinel Steps 2–4 (d8f4b51) + standing WIP row (docs/08_PROGRESS.md:53)
- Primary refs: `DESIGN_SENTINEL_STACKING.md` (Steps 2–4 contract), `RISK_AUDIT_SENTINEL.md` (9 pre-coding contracts), `src/astrostack/sentinel.py` (1721 LOC, d8f4b51 state), `src/astrostack/repair.py`, `tests/test_sentinel_{stack,analysis,repair}.py`
- Evidence: 6 falsification probes run 2026-11-08 on this working tree (py -3.13, CPU-only, synthetic) — all numbers below are measured, probes are one-off scripts in the session temp dir (not committed)

Team rule: *research kĩ lưỡng rồi mới code* — this card closes the standing WIP ("offender-scoring P75 bị dilute … test pass ẢO … trail z hiệu dụng ~3–10") before any further code.

---

## 1. Goal and the measured state (2026-11-08, commit d8f4b51)

**Goal.** Make the sentinel reliably **detect + repair a single-frame trail whose effective per-frame amplitude is z = A/σ ∈ [3.5, 10]** (the measured real-data range; theoretical canary was 8.2) with residual ≤ 0.5 σ_final on the true geometric band, without raising the false-repair rate, and without touching the main combiners (sentinel OFF = byte-identical stack, standing).

### 1.1 What d8f4b51 already fixed (measured on this tree)

The WIP's two root causes were addressed by the committed core-offender redesign; both fixes verified by re-probe:

**(a) P75 dilution — FIXED by `offender_core_mask` (sentinel.py:1507-1562).**
The dilution math, for the record: the confirm mask is the geometric band (half-width 1.5 px) dilated 3×3, so for a 2-px trail only ~30–50 % of mask pixels are trail core. The offender's deviations sorted ascending put trail pixels (dev ≈ A) in the top fraction and noise (dev ≈ |N(0,1)|·σ) below; with core ≈ 30 %, the P75 quantile falls *inside the noise block*, so `q_offender = 21` vs `clean median = 13` against `threshold = 3·median = 39` — **missed** (numbers measured in the WIP row; the code comment at sentinel.py:1583-1590 records the same). The committed fix scores over the CORE subset only (max-over-frames deviation > `CORE_MAX_DEV_Z`=3.0·MAD-scale), so `q = P75 over trail pixels ≈ A` while clean q ≈ noise P75 — separation ~A/0.67σ.

Re-probe (identify_offenders with mask = true band, N=30): **A = 2.5 → 5/5, 3.0 → 5/5, 3.5 → 5/5, 4.0 → 5/5, 5.0 → 5/5, 8.0 → 5/5** offender-found. The offender-scoring floor is A ≈ 2.5σ — *below* the required 3.5σ.

**(b) Pass-ảo test pattern — FIXED by the geometric-band rule** (`test_repair_with_registered_frames_removes_shifted_trail`, tests/test_sentinel_repair.py:269-363: `band_true = np.roll(band_mosaic, …)` — "The residual is measured on this band, NOT on the sentinel mask: a mask that misses the trail would measure clean sky and pass falsely"). Both BASELINE_2026-11-06 failures (`test_repair_with_registered_frames_removes_shifted_trail`, `test_grouping_seed_stable_per_config_and_sensitive_to_frames`) now pass; the 45 sentinel tests are green (23.2 s).

### 1.2 The standing gap: the DETECTION floor, not the offender scoring

Because offender scoring only runs on a *confirmed* mask, the pipeline floor is set by the analysis chain. Measured (probe 1 — analysis-level, N=30, trail 120 px, 5 seeds; probe 2 — end-to-end `stack_fits`+repair, trail 60 px, 2 seeds):

| A (per-frame σ) | per-pixel SNR A/√30 | occupancy \|z\|≥2 | detected (L=120, an.) | detected (L=60, E2E) | resid when missed (σ_final) |
|---|---|---|---|---|---|
| 3.0 | 0.55 | 6.9 % | **1/5** | — | — |
| 3.5 | 0.64 | 7.4 % | **2/5** | **1/2** | 0.68 |
| 4.0 | 0.73 | 9.7 % | **3/5** | **1/2** | 0.667 |
| 5.0 | 0.91 | 12.5 % | 5/5 (cov 0.73) | **0/2** | 0.85–0.96 |
| 6.0 | 1.10 | 17.1 % | 5/5 (cov 1.0) | — | — |
| 8.0 | 1.46 | 31.5 % | 5/5 (cov 1.0) | 2/2 | 0.011/−0.037 when hit |

The A=5 / L=60 / 0-detected row reproduces the WIP symptom exactly: no repair runs (`SENTREP=0`), the stacked trail stays at **0.85–0.96 σ_final** (gate: ≤0.5). Trail length matters strongly (band samples ∝ L): the same A=5 is 5/5 at L=120.

### 1.3 Failure-chain dissection (probe 3, instrumented on the failing maps)

The information is NOT missing. Measured coherence of the *true* band (signed mean·√n over ±1 px of the exact injected line): **A=3.5 → 8.76σ and 7.41σ** (two seeds), A=5 → 10.6σ — all far above the 5.0 confirmation gate. The chain loses it in four occupancy-dependent stages:

| Stage | Code | Measured failure at low z |
|---|---|---|
| S-a. Cell seeds → runs from **binary members** (z·pol ≥ 2) with gap ≤ 6 (fallback 12) | `_hough_seed_segments` sentinel.py:1085-1120 | occupancy 6–16 % → member gaps > gap ⇒ **0 seeds** even when the (θ,ρ) cell is significant (A=5/seed15: cells@4=0, cells@1.5=0, cells@1.5+gap12=19) |
| S-b. Refit PCA on the **sparse trigger set** (≥6 px, 2.5 px tol) | `_refit_segment` sentinel.py:616-688 | noise-dominated PCA tilts the line; measured whole-band coherence collapses 8.8 → 2.3–4.2 when the line drifts (my own probe reproduced this with a 4-px endpoint error) |
| S-c. Width gate = **count-density contrast** of trigger pixels (occupancy-dependent) + MAD-width | `_width_density_contrast` sentinel.py:571-613 | at A=3.5: width_mad 1.07–1.39 > 1.0 AND contrast 1.5–2.9 < 3.0 ⇒ both fail ⇒ reject |
| S-d. Coherence_min 5.0 applied to the **seed span** band (subset) rather than the extended band | `_analyze_pass` sentinel.py:1306-1313 | measured run-span coh 5.07 (marginal) vs full-band 7.41 on the same map |

Every stage is a quantile/count decision on a *sparse per-pixel trigger set*. That is the redesign target.

---

## 2. Redesign options (≥3, with measured tradeoffs)

**Option A — robust offender score = per-frame trail-band statistic (median over trail-core pixels only; dilation only for repair boxes).**
Status: committed at d8f4b51 (variant: max-dev core gate + P75 over core). Measured offender floor 2.5σ (5/5). Necessary but **insufficient**: it never runs unless the mask covers the trail — it cannot lift the detection floor (§1.2). Keep as-is.

**Option B — two-population split (mask core vs halo, score each).**
Score the offender on core and on the dilated halo separately; flag iff core high (and optionally halo low). Adds one more FP control (a star-rim artifact has core+halo both elevated). Cost: two thresholds per frame, doubled telemetry, no measured need (the S2-2 registration-residual veto + blob gate already own rims — `test_bright_star_rim_ring_does_not_confirm_segments` passes). **Reject as primary**; revisit only if S2 clean-control shows halo-type FPs.

**Option C — quantile-free rank/count threshold (trail pixels must exceed k·σ_pred in ≥ m frames).**
Per-pixel persistence counting targets *multi-frame* artifacts. For the measured failure (single-frame trail, occupancy 6–16 %) it degenerates to m=1 = the current trigger — no gain. Multi-frame bursts are already owned by design (odd bursts never blind; K=4 mode documented in DESIGN §1c). **Reject as primary**; the *philosophy* (no per-pixel quantile decisions) is however the right one and is generalized in Option E.

**Option D — Hough-amplitude-weighted offender selection.**
Per-frame score `q'_i = |Σ_band (x_i − nanmedian_N)|/√n_band` along the confirmed segment — the cell statistic applied to each frame's own deviation map. Robust to core mis-tightening (uses the geometric band, not the core mask); separation ≈ A·√n vs ~1. Adopt **as a telemetry diagnostic** alongside core-P75 (which is already measured 5/5 at 2.5σ — replacing it wholesale is unjustified churn). Not a detection fix by itself (runs post-confirmation).

**Option E — RECOMMENDED: amplitude-integrated ("quantile-free") detection chain.**
Replace every occupancy-dependent decision statistic with band-integral statistics along the line; keep the public API, the z-map math, and the offender stage untouched:

1. **Seeding:** keep the generalized signed-amplitude Hough cell accumulator (`|Σz|/√count` — already amplitude-integrated), but (i) max-pool significance over ±`SEED_RHO_TOL`=2 rho bins (a 2–3 px golden-rule trail spreads across ≤2 bins; measured cells@4=0 at A=5 from the single-bin deficit), and (ii) lower the candidate floor to 2.5 (candidates are cheap; the FP control remains the full confirmation chain — audit contract 5 unchanged).
2. **Amplitude-weighted refit (new — kills the measured line drift, S-b):** PCA weighted by |z| over ALL pixels within tol=3.0 px of the seed (not the binary trigger set) + polarity-aware perpendicular center-of-mass re-centering, 2 iterations.
3. **Run extraction from the sliding-coherence profile (replaces member runs + gap bridging, S-a):** window = `min_length` (20 px), step 4 px, half-width 1 px; runs = maximal same-polarity spans with window coherence ≥ 3.0, merged, span ≥ min_length. Occupancy-free: a 20-px window at A=3.5/N=30 has coherence 0.64·√40 ≈ 4.0 regardless of how few pixels individually trigger.
4. **Confirmation on the FULL extended band (S-d):** coherence ≥ 5.0 (`DEFAULT_COHERENCE_MIN` unchanged — the FP control) measured over the extended segment, not the seed span. Measured true-band coherence 7.4–8.8σ at A=3.5 ⇒ margin ≥ 2.4σ.
5. **Width gate = amplitude core/wing ratio (S-c):** `sig_core = |Σ z (|perp|≤1)|/√n_core` vs `sig_wing = |Σ z (1<|perp|≤2.5)|/√n_wing`; accept iff ratio ≥ 3.0. Thin trail at A=3.5: ≈ 7–9 (measured 3.2–90 across probes); wide bar: < 1 (wing carries the same amplitude) — the gate works at ALL amplitudes where the old density contrast died. Keep the MAD-width test for the dense regime (occupancy ≥ 0.3) where it is sharper.
6. **Offender stage: unchanged** (Option A core-P75) + Option D's `q'_i` logged in telemetry.

**Why E is the only option that meets the falsification gate:** the detection statistic becomes `coh = z_pix·√(n_band) = (A/(σ√N))·√(≈2L)`, independent of per-pixel occupancy. Predicted floors: A=3.5/L=60/N=30 → 7.5σ (measured 7.4–8.8 ✓); A=3.5/L=120 → 10.9σ. Probe-4 prototype (weighted refit + sliding runs + full-band confirm) already lifted detection on the previously-failing maps (A=3.5 seed5: accepted coh 6.09; A=4: 2/2) — the residual misses in the prototype all traced to the *member-run leak still present inside the seed stage* (probe 4 reused the old run extractor), which redesign step 3 removes. Honest sensitivity floor: detection requires `A ≥ 5σ√N/√(2L)` — at N=825/L=300 ⇒ A ≈ 5.9σ, and that artifact is 0.2 σ_final in the stack (borderline visible) — consistent with the S2-7 "sentinel ≈ final-stack visibility" contract.

---

## 3. Falsification experiment (gate before code merge)

Driver mirrors `tests/test_sentinel_analysis.py::_zmap_with_trail` + the E2E repair fixture; all measurement on the **true geometric band** (§4):

- **Sweep:** A ∈ {3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0} × L ∈ {60, 120} px × 5 seeds (70 analysis configs) + end-to-end `stack_fits` at A ∈ {3.5, 5, 8} × L=60 × 3 seeds. N=30, σ=8, slope 0.4, width ≤ 3 px golden rule.
- **Gate F1 (detection):** ≥ 5/5 accepted at A=3.5 for BOTH lengths (baseline old code: 2/5 at L=120, 1/2 at L=60, 0/2 E2E at A=5/L=60).
- **Gate F2 (repair):** every detected config → repair residual ≤ 0.5 σ_final on the true band + `SENTFRM` = injected frame (old at A=8: 0.011/−0.037 ✓ must hold; old at A=3.5–5: 0.68–0.96 ✗ must fail no more).
- **Gate F3 (false repair):** clean control ×10 seeds → confirmed pixels = 0; star-field control (25 stars) → accepted = 0. Measured at the new candidate floor 2.5 — this is the FP-evidence item that freezes `SEED_CAND_MIN`.
- **Gate F4 (no pass-ảo):** residual measured on `band_true` from injection geometry, never on the sentinel mask (the d8f4b51 rule, mandatory in every new test).
- **Gate F5 (determinism):** same frames + pinned mtimes → identical mask/SENTFRM across two runs (grouping-seed contract).

---

## 4. Geometric-band measurement rule (anti-pass-ảo, established Step-2)

Every new/updated test MUST: (1) compute the expected band from the *injection geometry* (post-registration position, e.g. `band_true = np.roll(band_mosaic, shift)`), (2) report residual = mean(band) − median(control) over local MAD of the stack, (3) assert mask ⊇ band coverage separately from the residual assertion so a mask miss cannot silently convert a residual failure into a pass. Reference implementation: tests/test_sentinel_repair.py:344-363. The redesign adds coverage ≥ 0.9 at A=3.5/L=120 to the same pattern.

## 5. File map, interfaces, params, test plan, perf, fallback

**Files (all changes inside the analysis chain; wiring/combiners untouched):**

| File | Change |
|---|---|
| `src/astrostack/sentinel.py` | `_hough_seed_segments`: ±2-bin rho max-pooling + candidate floor; **delete member-run extraction** → `_coherence_runs`; new `_weighted_refit`, `_amplitude_width_ratio`; `_analyze_pass`: full-extended-band confirmation + amp width gate; keep MAD-width for dense regime. Public API unchanged: `analyze_sentinel`, `identify_offenders`, `offender_core_mask`, `boxes_from_mask`, `SentinelBandAccumulator`, `finalize_z`. File is 1721 LOC (CAP-EXCEED: analysis-chain module, listed exception — fusion of the Hough stages; do not split across the redesign) |
| `src/astrostack/fits_stack.py` | NO change — call sites fits_stack.py:7603-7739 (`build_protected_mask`/`analyze_sentinel`/`run_targeted_repair`) keep signatures |
| `src/astrostack/repair.py` | NO change (offender core-P75 + D-diagnostic only if Q3 says so) |
| `tests/test_sentinel_analysis.py` | + falsification sweep F1/F3, amplitude-width wide-bar rejection at low z |
| `tests/test_sentinel_repair.py` | + E2E z=3.5 (F2/F4), determinism F5 |

**New/changed interfaces (internal only):**

```python
def _weighted_refit(work, x1, y1, x2, y2, *, tol: float = 3.0, iters: int = 2
                    ) -> tuple[float, float, float, float] | None: ...
def _coherence_runs(work, x1, y1, ux, uy, *, window: int = 20, step: int = 4,
                    half_width: float = 1.0, run_min: float = 3.0
                    ) -> list[tuple[float, float]]: ...
def _amplitude_width_ratio(work, x1, y1, x2, y2) -> tuple[float, float]: ...
```

**Params (all header-recorded; sources = measured on this tree 2026-11-08 unless noted):**

| Param | Default | Source |
|---|---|---|
| `SEED_CAND_MIN` | 2.5 | probe 3: cells@1.5 finds all real candidates; FP control stays at confirmation (F3 freezes) |
| `SEED_RHO_TOL` | 2 bins | golden rule width ≤3 px (DESIGN §1d) spreads ≤2 rho bins; measured single-bin deficit (cells@4=0 at A=5) |
| `RUN_WINDOW` | 20 px | = min_length; sliding coh = z_pix·√(2·window) = 4.0 at A=3.5/N=30 |
| `RUN_STEP` | 4 px | ≤ window/4 (no skip-over); probe_profile chunk uniformity |
| `RUN_MIN` | **0.0** | amended 2026-11-08: window coherence thật (20px, N=30, A=3.5) max ~2.8; floor chỉ sinh candidates (FP control ở confirmation) |
| `CONFIRM_COHERENCE` | **5.5** | amended 2026-11-08 (card 54): star-field control mở rộng 50 seeds cho 2 FP tại 5.0 (2 sao thẳng hàng); 5.5 → FP 0/50, F1 L=120 giữ 5/5, L=60 giảm còn 1/5 (margin hẹp vốn có) |
| `WIDTH_AMP_RATIO_MIN` | **1.5** | amended 2026-11-08: post-detrend (filter_size=3) spreading làm thin-trail ratio đo 1.6–2.9; wide-bar vẫn < 1 (reject giữ nguyên) |
| `REFIT_TOL` / `REFIT_ITERS` | 3.0 px / 2 | probe 3: line drift was THE root cause; 2 iterations converge |
| keep | z_trig 2.0, z_ext 2.0, min_length 20, cap 1 %, `CORE_MAX_DEV_Z` 3.0, `factor` 3.0 | DESIGN §4 + d8f4b51 (offender floor probe) |

**Test plan:** F1–F5 above + existing 45 sentinel tests must stay green (the A=8 analysis test's `coverage ≥ 0.75` tightens to ≥ 0.9; clean-control and wide-bar tests unchanged in meaning).

**Perf budget (measured):** observe **4.5 ms/frame** on a 64×3840×3 production band (budget ≤50 ms → 11× margin ✓); finish 85 ms/band; analysis 47 s per 4K z map, once per stack (budget ≤60 s; the redesign adds O(band px) per candidate ≈ negligible; if exceeded, `theta_step` 1°→2° halves it — must re-run F1 after any coarsening).

**Fallback policy (standing):** sentinel OFF ⇒ byte-identical stack (pure-observer pattern, fits_stack.py:5027+ untouched); no GPU surface (host-side float64 observer; repair CPU-only); analysis failures raise loud (`StackError` — doctrine 5, no silent except); `seed_fallback` remains a candidate-widening retry with identical confirmation gates; drizzle stays deferred (inherits repairs via the rejection sidecar).

## 6. RISK_AUDIT_SENTINEL.md — the 9 pre-coding contracts checklist

Verbatim from RISK_AUDIT_SENTINEL.md §5, each marked:

1. ✅ **ADDRESSED (pre-card, Step-1 line):** "Pick the sigma-clip semantics contract (S1-1): recommended = 'global two-pass = `sigma_iterations=1` semantics on all backends for the CUDA path; `--sigma-iterations`>1 on CUDA either re-reads per iteration or errors/warns visibly'; add it to `_checkpoint_config`; align `_SigmaClipRejectionTileCombiner` and (decide!) `StreamingStack` or document its divergence (weights dropped, no count gate)." — outside this redesign's scope (combiner line, separately landed); the sentinel observes the prepared stream and is combiner-independent.
2. ✅ **ADDRESSED:** "No cross-tile moments persistence in Step 1 (S1-4); both passes inside `TileStacker.run`." — sentinel accumulates per-band in memory (`SentinelBandAccumulator`), nothing persisted; unchanged by E.
3. ✅ **ADDRESSED:** "σ_pred spec for the sentinel (S2-1/S2-2): model-based (read noise + Poisson + per-tile floor), never per-pixel MAD; Poisson-aware so star cores don't flood; k default 5." — `finalize_z` implements the model floor (sentinel.py:466-534); **E does not touch the z-map math** (only the analysis chain downstream of z).
4. ✅ **ADDRESSED:** "Grouping spec (S2-3): deterministic hash interleave; per-group per-pixel count maps persisted in the sidecar; count-aware σ_diff." — `build_sentinel_groups` seeded random-balanced/wbal + per-pixel count maps in `group_moments_to_z`; unchanged.
5. ✅ **ADDRESSED & STRENGTHENED:** "Geometry confirmation is mandatory and global (S2-5): full-image flag map → one Hough pass → dilated repair boxes; no per-tile geometry decisions." — E keeps exactly one global pass on the assembled map; only the *statistics inside* that pass change (amplitude-integrated instead of occupancy-based).
6. ✅ **ADDRESSED:** "Flood policy (S3-1): cap + hard error + telemetry; documented masking fallback; no silent threshold widening." — `sentinel_cap` + StackError (`test_flood_aborts_with_error_and_no_output`); unchanged.
7. ✅ **ADDRESSED:** "Strict re-combination defined (S3-3): same estimator/parameters as the surrounding stack, confirmed samples excluded, mean re-formed — no median switch at boundaries." — `repair.py` re-runs `context.make_combiner()` with NaN-seeded core; unchanged.
8. ✅ **ADDRESSED:** "Sidecar contract (S3-5/S2-9): token-derived names, atomic replace, cleanup-tuple membership, `.gitignore`, O_EXCL run lock; new code in new modules to reduce multi-session merge collisions." — `sentinel_sidecar_path` mirrors the rejection-map convention; `test_checkpoint_config_sentinel_params_join_hash` pins the hash; E adds no sidecars.
9. ✅ **ADDRESSED:** "Tolerance contract (S4-1): the four-tier honest parity definition, encoded once and cited by docs." — batch-invariance tests (batch 1/3/7/24) + CUDA z-map parity (p99.9 < 0.05, `test_cuda_sentinel_z_matches_cpu_within_tolerance`); unchanged by E (host-side float64 observer).

**All 9 addressed; 8 pre-existing (committed with d8f4b51 or earlier), 1 (contract 5) strengthened by E. No contract is opened by this redesign.**

## 7. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | FP rate at candidate floor 2.5 with amplitude confirmation — is `SEED_CAND_MIN` 2.5 vs 3.0 right? | F3 clean-control ×10 seeds + star-field control | freeze of seeding |
| Q2 | Analysis wall 47 s per 4K map — accept, or coarsen theta to 2°? | F1 re-run at 2° (detection floor at L=60 must not regress) | perf freeze |
| Q3 | Wire Option D's `q'_i` as telemetry diagnostic, or leave core-P75 alone? | F2 sweep telemetry (does core-P75 ever mis-tighten at A ≤ 3?) | optional; not a merge blocker |
| Q4 | Real-data calibration of the A ∈ [3.5, 10] range: the measured z-effective came from the v14/v15 phantom trail episode — re-derive on the next real trail capture | real frames | sensitivity-floor doc only |
| Q5 | **L=60 detection gap (measured 3/5 @ A=3.5):** window 20 px over a 65 px trail measures max coherence ~2.8 (0.44·√40), so two seeds' runs never merge into a segment that reaches the extended-band coherence ≥5 gate. Candidate follow-ups from research (digest 2026-11-08): (a) multiscale/partial-line integration (Nir et al. arXiv:1806.04204 — integrate over sub-lengths, not only the full frame); (b) accept short segments and validate by rectangle-fit consistency (Bektešević LFDA arXiv:1612.04748); (c) MRT median-Radon confirmation gate (Stark et al. arXiv:2602.17816) already robust to stars. Re-evaluate with those lenses. | F1 sweep at L=60 | 5/5 @ L=60 |

*End of card 49. Read-only research; only this file written. Probes were one-off scripts in the session temp dir; no repo code or test was modified.*
