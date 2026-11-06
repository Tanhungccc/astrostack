# 36 — Algorithmic Simplification as a First-Class Speed Discipline

**Date:** 2026-11-07 · Scope: catalog + application + guardrails for the thesis
*"đơn giản hóa các thuật toán phức tạp có thể tăng tốc độ xử lý lên rất nhiều lần"*
(simplifying complex algorithms can speed processing many-fold).
Reads: digests `05` (perf/baselines), `11` (theory), `22` (validation gates), `29` (CUDA C++),
`30`/`32` (qsort-vs-introselect lesson, ADR tier ladder), `34` (registration), `35` (integration),
`38` (red team), `18` (risks/anti-gaming); `docs/08_PROGRESS.md` incident log.
Provenance: **[M]** measured on this machine / in repo, **[D]** digest, **[T]** derived.
All `file:line` refs verified against `src/astrostack/` on 2026-11-07.

**One-line verdict.** The thesis is TRUE here — but only in the disciplined form:
*complexity reduction with a bounded-error contract and a parity gate*, not "use a cheaper
statistic and hope". Our own incident log shows both directions: the algorithm-substitution
wins below are worth a combined **~5–10× wall** on top of the GPU baselines, while
undisciplined simplification ate signal at least four times (§2 risk column). Simplification
is therefore a first-class optimization **only when paired with the gate set of digest 22**.

---

## 1. Catalog of simplification levers (with verified refs)

### (a) Complexity reduction — change the algorithm's order class
1. **Hash bucketing / direct match vs brute triangle matching.** Today the in-memory path
   builds ≤200 triangles and brute-matches 200×200 = **4×10⁴** comparisons per frame pair
   (`registration/star_alignment.py:184-311`, cap at `:215`). Digest 34 §3 table: hash-bucketed
   ≈ **1.8×10³** (≈22×), direct-affine KD-tree ≈ **7×10²** at n=100 (≈57×) — and direct
   matching uses **all n stars** instead of the brightest 30, i.e. the simplification also
   *un-discards* faint stars (34 §3).
2. **introselect vs qsort (2026-11-05 lesson).** The native-C MAD experiment lost ~10× to
   NumPy because it used `qsort` O(n log n) with comparator indirect calls vs NumPy's
   O(n) introselect (`30_native_toolchain_audit.md:29-40`, ADR `32_cuda_decision_adr.md`:
   "thua thuật toán, không thua ngôn ngữ"). Falsification gate for any re-attempt: win ≥2×
   vs **both** NumPy and Numba. Complexity class, not language, is the lever.

### (b) Hierarchical coarse-to-fine (decimate → estimate → refine survivors)
3. `estimate_translation_hierarchical` (`src/astrostack/cfa.py:368`): phase correlation on
   green-superpixel decimation; GPU batch twin 0.157 s/frame incl. read+prep vs CPU
   0.9–1.95 s (digest 05 §1) — parity 0.0001 px after the Phase-5 fix.
4. 1/4-decimation IKSS normalize stats (`fits_stack.py:151-165`): sample every 4th pixel of
   the full frame → **16×** stats-compute cut while still capturing whole-frame sky gradient
   and transparency offsets (the docstring's own contract). Class: 4–16× for estimate-then-
   verify stages; full-res is spent only on survivors.

### (c) Subsampled robust statistics (error bounds vs speed)
5. Sentinel σ_pred = per-group moments + **block-median** robust map + model floor
   (`sentinel.py:324-413, 452-511`; block median on the moment map, artifact-safe per
   RISK_AUDIT S2-1 — "σ_pred must not see the artifact"). Bounded approximation at the
   *observer* level so the LÕI combiner stays exact.
6. Weight-σ tolerance licenses approximation: `eff ≈ 1 − τ²(1 − 1/N)`; τ=0.2, N=8 → **3.5%
   SNR loss** (digest 11 §7.1; 35 §3.5). Approximate σ is fine **for weighting**, never for
   clip thresholds (threshold statistics shift the rejection mask → LÕI).

### (d) Early-exit gates (O(1) decision before O(expensive))
7. Phase-correlation **peak/secondary ratio ≥ 1.5** (digest 22 §1.3 peak-gate row): a cheap
   ratio on the already-computed FFT map rejects the estimate before any downstream warp.
8. Adaptive RANSAC early stop: N = ln(1−p)/ln(1−w^s), p=0.99, s=3 → w=0.9 needs **6**
   iterations vs the fixed 500 (`star_alignment.py:411`; digest 34 §1.4); plausibility gates
   rot/scale/|t| ≤ 0.8·frame, conf ≥ 0.05 (`registration/pipeline.py:325-335`) exit early on
   implausible hypotheses.

### (e) Amortization (pay once, reuse many)
9. LUT build-once: 65 536-entry stretch LUT built in <1 ms and applied as an elementwise
   take (`stretch.py:120-149`; digest 29 §3-vi **rejects** a CUDA kernel for it — amortized
   cost ≈ 0, nothing to simplify).
10. NVRTC prewarm at startup probe (`gpu/__init__.py:_probe_cupy_kernel` pattern; digest 29
    §2: 0.1–2 s/kernel first call, disk-cached); registration estimate JSON cache
    (08_PROGRESS 2026-11-06 sentinel entry); **per-frame 6-float affine coefficients instead
    of [Ho,Wo] meshgrid maps ×2×B** (35 §4.2) — O(1) params replacing O(pixels) arrays.

### (f) Integral images for local stats
11. Mesh background (SExtractor-mode) + PSF-matched detection in `faint_detection.py`
    (08_PROGRESS 2026-11-06 entry B) runs on box-sum local statistics — the integral-image
    class: O(1) per-pixel local mean/variance after one O(N) prefix pass, replacing per-window
    re-computation. Same class applies to local-MAD tiles in sentinel/detection.

### (g) Approximate-but-bounded (accept a proven error, gate the consequence)
12. Histogram quantiles for N>~64 per-pixel medians (825-frame column sorts are the cost):
    uint16-domain histogram → quantile error bounded by bin width → σ_pred error ≲0.5% →
    moves ~0.7% of the 0.27% Gaussian tail mass. **Threshold-setting only (GHÉP)**, gated by
    the tiered contract **mask agreement ≥99.9% + false-rej ≤0.30%** (35 §5.2, §6 G-mask),
    never bitwise (35 §5.2-2).

### (h) Data layout (eliminate round-trips and transposes rather than flops)
13. Device residency: `fused_grbg_batch` (`backends.py:886-1091`) is one upload/download per
    batch; the anti-pattern still present is the **full warped-batch download**
    `backends.py:882/1089` (`cp.asnumpy`) feeding a combiner that re-uploads — digests 05/34/35
    all identify this as the combine bottleneck. Moments stay float64 **on device**
    (`backends.py:1104-1137`), narrowed to float32 only between passes (35 §2).
14. Coalesced gather: consecutive output x → overlapping 4-tap columns → effective DRAM
    traffic ≈ 1× source bytes (34 §2.2). Per-channel planes avoid strided `[...,3]` gathers
    (35 §4.2 note).

### (i) Algorithmic substitution (exact O(K) replaces O(K log K) or O(fit))
15. **Sorting-network median K≤16 — already in repo**: `_SORT8` (19 comparators) / `_SORT4`
    (5) with NaN→+inf sentinel, measured **~6× faster** than the axis-0 sort per 8 MP frame
    (`gpu/registration_gpu.py:190-233`, network comment `:190-195`). Order statistics are
    order-canonical ⇒ the network is **exactly** the sort (LÕI-exact by construction);
    digest 35 §5.2-1 and 29 G4 extend it to per-pixel stacks and cosmetic median-of-9.
16. **Windowed COM vs PSF LSQ**: fixed 13×13 flux centroid achieves σ_c = 0.05 px at SNR≈50
    (`star_alignment.py:147-172`; the re-centring fix is deliberate — do not "improve"),
    versus per-star `curve_fit` Moffat 5-param at 10–30× the cost
    (`star_removal.py:77-131`, digest 29 §3-iv). Substitution rule: windowed COM is the cheap
    default; PSF fit is spent only on recovery/refit candidates.

---

## 2. Applied to AstroStack — op → lever → multiplier → gate → risk

Tags: **LÕI** = core transformation, no simplification beyond bounded exact-equivalents;
**GHÉP** = grafted/heuristic, free to simplify within its gate. LÕI/GHÉP split per 35 §5.3.

| # | Op | Current impl (file:line) | Lever | Expected | Gate that must still pass | Risk: where simplification ATE SIGNAL |
|---|---|---|---|---|---|---|
| 1 | Frame-pair star matching (GUI/star path) | `star_alignment.py:184-311` (cap 200, 4×10⁴ comparisons) | (a) direct-affine after PC coarse, KD-tree proximity r=2–3 px | 20–60× per pair [D:34 §3] + all n stars kept | truth <0.05 px; min_inliers floor; unique-pair inlier gate (`pipeline.py:236-237, 261-335`); θ>0.5° falls back to triangles | Replacing *gating* with proximity was fine; replacing *gates* (RANSAC plausibility) is not — the aliased-field wrong-affine failure is the documented reason they exist (34 §3 LÕI-2). **GHÉP (guarded)** |
| 2 | RANSAC inner solve | `star_alignment.py:497-498` `np.linalg.lstsq` ×2 ×500 iters | (a)+(d) exact 3-pair closed form (≈40 flops) + adaptive early stop | 15–30 ms → <1 ms per frame [D:34 §1.4-1.5] | identical inlier/mask semantics; refinement keeps SVD lstsq (rank-safety) | Substituting the *refinement* lstsq with normal equations would risk collinear-triple blowups — center-on-centroid + keep SVD there. **GHÉP inner loop / LÕI refinement** |
| 3 | Cosmetic median+MAD in batch | `cosmetic.py:90-110`, in-batch copy `backends.py:929-1009` | (i)+(h) sorting-network-of-9 in one fused kernel | 2–4×; −130 MB/batch intermediates [D:29 §3-i] | bit-parity vs current NaN→inf sort; CR ≥97%, FP ≤0.30%, star flux ≥99% (22 §1.2) | Network is exact (same order statistics) ⇒ zero signal risk; the risk would be approximating the *class-MAD floor* — keep the 2×2 constant lookup. **LÕI-exact** |
| 4 | Warp + reject + accumulate | CPU `fits_stack.py:2728-2786, 3023-3040` (`cv2.remap` INTER_CUBIC ×2/ch); GPU `backends.py:1052-1089` (12 launches + `cp.asnumpy`:1089) | (h)+(e) fused gather kernel, 6-float params, Neumaier float64 | **combine 2–4×** (canary 18.5→5–9 s; 825f tile loop 395→130–200 s) [D:05 R3, 34 §2.3] | G-warp: vs `cv2.remap(INTER_CUBIC)` ≤1e-5 rel on subpixel grid, NaN/oob map identical; G-mask identical; `ASTROSTACK_CUDA_BATCH` pinned (35 §6) | **The canonical ate-signal case:** the fused path once used bilinear order=1 → ~7% peak-flux loss (H2-1, R06). Warp contract is LÕI: exactly one kernel (Keys a=−0.75, measured `34` §0 C3), never "a cheaper interp". **LÕI** |
| 5 | Per-pixel median N≤16 | sort-with-inf `backends.py:252-258` | (i) sorting network (like `_SORT8`) | 2–5× [D:29 G4] | exact order statistic — identity test suffices | None (exact by construction). **LÕI-exact** |
| 6 | Per-pixel median/quantile N>64 (825f) | column sort O(N log N) | (g) histogram/radix select | 5–20× [T] | **tiered**: mask agreement ≥99.9%, false-rej ≤0.30%, CR residual ≤4σ; deterministic under pinned batch | Winsorized iterate, GESD criticals, linear-fit residuals are mask-defining → NOT approximable (35 §5.2-4). Percentile mode is brittle near zero bg (35 §5.1). **GHÉP** |
| 7 | Normalize stats (IKSS) | `fits_stack.py:138-175` — already 1/4-decimated | (b) done; replicate pattern for any new full-frame stat | 16× (landed) | sky ±2%, flux ±5%, no CFA cast, E25 ramp auto-exclusion | The *unsimplified* per-tile variant this replaced missed whole-frame gradients; decimation works because sky stats are global. Keep the "global, never per-tile" contract. **GHÉP (landed, model example)** |
| 8 | Sentinel σ_pred | `sentinel.py:324-413, 452-511` | (c) block-median + model floor (bounded approx at the observer) | already the design; cost ~O(block median) | sentinel must not see the artifact (S2-1); offender P75 ≥ threshold on non-dilated mask (22 §1.5) | Block-median window too small = observer blind to trails (the 3/8 Hough-miss history); window is calibrated, do not shrink for speed. **LÕI observer / bounded approx allowed** |
| 9 | GESD per-column loop | `fits_stack.py:840-943` (`_siril_gesd_rejection`, per-column Python `:876` region) | (h) vectorize/Numba preserving sorted-window semantics | 10–50× stage [T] | candidates/confirmations identical vs reference; exact t-quantiles (table, cheap) | t-quantile tables are exact and must stay so (LÕI); only the loop structure simplifies. **LÕI results / GHÉP loop** |
| 10 | PSF/Moffat refit | `star_removal.py:77-131`, `star_recovery.py:784-836` (`curve_fit` per star) | (a)+(i) batched closed-form Gauss–Newton | 10–30× on the fit step [D:29 §3-iv] | 100 synthetic Moffats: centroid ≤0.01 px, flux ≤1% vs `curve_fit`; degenerate→Gaussian-moments fallback kept | The flux fix history (aperture 0.43→0.91 needed `A=max(A_lsq, F/V)`) shows refit shortcuts regress flux silently — gate on flux, not just centroid. **GHÉP** |
| 11 | Background extraction | sliding-median class kernels (22 §1.8) | (f) mesh/integral + star-masked model | design constraint, not a speed row | ring ≥0.90; **kernel veto: kernel < signal → banned for data bg** (kernel ≥256 = display-aid only) | **Ate signal:** small-kernel median bg eats the Helix ring (8–32 ADU soft edge) — this exact veto exists because of it; "46% ring" was separately a display artifact (08_PROGRESS 2026-11-05). **LÕI veto** |
| 12 | Stretch LUT | `stretch.py:120-149` | (e) already amortized | none needed (29 §3-vi reject) | sky 0.25±0.05, clip ≤0.1%, ΔE ≤3 | Nothing to simplify — the model of "don't optimize what is already O(1) amortized". **LÕI** |

**Simplification-ate-signal history (condensed — cite before any new simplification):**
median-kernel bg ate the Helix ring (22 §1.8 veto); strict shape priors z6/compact0.55/
elong0.4 regressed top-50 stars **50→14** (08_PROGRESS 2026-11-05; R11); registration
highpass-clip returned **(0,0)** on ±60 px drift → 41 px FWHM smear, canary survival 6–23%
(R04); sigma-clip deleted suppressed-star survivors → star-less v8 rejected by eye (R09);
batch-local moments diverged CPU 582 vs GPU 1 rejects (R08); fused bilinear warp −7% peak
flux (H2-1/R06); float32+Kahan pass-1 flips masks at ~1e-5 fraction → fails the
mask-identical gate, so float64 accumulation is the floor (35 §4.4); the qsort-C MAD
"simplification" of statistics was 10× slower than the algorithm it replaced (§1a-2).

---

## 3. Anti-simplification guardrails

1. **Definition of done (counts as optimization only if BOTH):** measured wall-time improves
   (min-of-3, warmup, pinned env/batch/grid, GPU-idle probe mirroring production — R30)
   **and** every gate of the touched stage passes (digest 22 verdict table). ADR 32's T2
   ladder states the numeric form: **≥2× measured canary + parity 1e-6 + loud fallback**.
   Clean-code doctrine 26 §B2.8 ("một thuật toán, một bản cài đặt") forbids a fast variant
   forking semantics — the simplified path must share the pure core with the reference.
2. **Re-run the validator pair after ANY simplification in a signal-bearing stage**
   (cosmetic, rejection, recovery, background, warp): injection–recovery
   (`scripts/inject_recover_ring.py`; 20×100σ specks, 40×3 trail, star tiers 5/10/20σ,
   ring 8/16/32 ADU — 22 §2.1) **plus eye-gate** crop PNG (core+ring+corner) human sign-off
   (22 §1.12). Injection-recovery exists precisely because synthetic parity passed while the
   stack failed the eye (v8).
3. **Tiered parity honesty** (18 §3): bitwise only for same-device pinned-batch; else values
   ≤1e-5 rel; GHÉP statistics get the tiered gate (mask agreement ≥99.9%, false-rej ≤0.30%).
   Never claim bit-exact beyond pinned-batch same-device.
4. **LÕI list is frozen** (35 §5.3): reject decisions/mask, winsorized iterate, GESD
   candidates/confirmations, linear-fit inliers, counts, survivor means, warp contract
   (Keys a=−0.75), float64 accumulation. Any change to a LÕI statistic = new parity gate run;
   GHÉP swaps re-run quality gates only.
5. **No-silent-fallback:** every simplified fast path keeps the exact path as explicit
   fallback with `gpu_fallback`-class telemetry (R01/R02; doctrine 26 §B2.4).
6. **Simplification-debt log** (append per accepted simplification):
   `date | op | lever (§1-x) | measured multiplier | gates run + results | residual risk |
   rollback commit`. Any later gate regression consults the log first — it names which
   simplification to revert. (Tracker file: `reports/research_20261106/SIMPLIFICATION_DEBT_LOG.md`, created on first entry.)

---

## 4. Top-10 simplification wins (ranked by multiplier × safety)

| # | Work item (one line) | Gate |
|---|---|---|
| 1 | **Fused warp+reject+accumulate gather kernel** (kill `cp.asnumpy` at `backends.py:882/1089`, 6-float params, Keys a=−0.75) — combine 2–4× | vs `cv2.remap` ≤1e-5 rel subpixel grid; NaN/oob identical; mask identical; batch pinned |
| 2 | **Direct-affine registration default after PC coarse** (KD-tree proximity, all-n stars) — 20–60× per pair + faint stars kept | truth <0.05 px; inlier gates unchanged; θ>0.5° → triangle ladder rung |
| 3 | **Closed-form 3-pair RANSAC solve + adaptive early stop** — 15–30× the hypothesis stage | identical inlier sets on F50/synth; refinement lstsq untouched |
| 4 | **Sorting-network medians N≤16** everywhere a small-N column sort remains — 2–6× (measured precedent `_SORT8`) | order-statistic identity test (exact) |
| 5 | **Histogram/radix quantiles for N>64 medians** (825-frame) — 5–20× | tiered: mask ≥99.9% agreement, false-rej ≤0.30%, CR ≤4σ |
| 6 | **Vectorized/Numba GESD** with exact sorted-window semantics — 10–50× | candidates/confirmations identical; exact t-quantile tables |
| 7 | **Batched Gauss–Newton PSF refit** replacing per-star `curve_fit` — 10–30× the fit step | 100 synthetic Moffats: centroid ≤0.01 px, flux ≤1%; degenerate fallback kept |
| 8 | **Replicate the 1/4-decimation global-stats pattern** (`fits_stack.py:151-165`) to any new full-frame statistic — 16× class | global-vs-per-tile contract; sky ±2% / flux ±5% / E25 |
| 9 | **Amortization trio**: NVRTC prewarm in startup probe + registration JSON cache + build-once LUTs — removes all first-call/first-frame stalls | compile-in-CI probe; cache hit telemetry; zero per-tile compiles |
| 10 | **Device-residency layout audit** (no full-batch D2H/H2D anywhere in the tile loop; float64 accumulators never leave device) — enabler for #1, ~free PCIe | phase timers before/after; parity unchanged; VRAM budget table re-measured (35 §4.5) |

Order of work follows digest 32 ADR: #1 → #4/#3 → #5/#6 → #7; #2 is the registration-ladder
amendment from 34 §3; #8–#10 are standing patterns, not projects.

---

## 5. Sources
- Repo: `src/astrostack/cfa.py:368`, `fits_stack.py:138-175, 2728-2786, 3023-3040`,
  `backends.py:252-258, 834-884, 886-1091, 1052-1089, 1104-1137`,
  `registration/star_alignment.py:184-311, 411, 497-498`, `registration/pipeline.py:236-337`,
  `cosmetic.py:90-110`, `sentinel.py:324-511`, `stretch.py:120-149`,
  `star_removal.py:77-131`, `star_recovery.py:784-836`, `gpu/registration_gpu.py:190-233`,
  `faint_detection.py`, `stacking/drizzle.py`.
- Digests: `05_perf_rtx5060.md` (baselines, R3), `11_stacking_theory.md` (§6-7), `22_validation_standards.md` (gates §1, validators §2, verdicts §3), `29_cuda_cpp_research.md` (§3 catalog, G-classes), `30_native_toolchain_audit.md` + `32_cuda_decision_adr.md` (qsort/introselect, T2 ladder), `34_block2_registration.md` (§0 contracts, §3 simplification table), `35_block3_integration.md` (§3.5, §4.4, §5-6), `38_red_team_3blocks.md` (B-table, traps), `18_risk_predictions.md` (R01/R04/R06/R08/R09/R11/R30, §3), `26_clean_code_doctrine.md` (§B2.4, §B2.8).
- History: `docs/08_PROGRESS.md` entries 2026-11-05 (strict-priors 50→14, ring artifact), 2026-11-06 (star-less v8, sentinel dilute-offender, Phase-3 negative result).
