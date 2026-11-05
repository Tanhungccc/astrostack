# DESIGN_SENTINEL_STACKING.md — Split-half sentinel + targeted raw-FITS repair

*AI 1 (Theorist/Researcher), 2026-11-06. Design only — no source modified. All file:line anchors verified against the working tree on 2026-11-06. Prior art: RESEARCH_BATCH_REJECTION.md (no production stacker rejects hierarchically; every out-of-core stacker streams tiles across ALL frames) and RESEARCH_NOVEL_REJECTION.md (split-half sentinel + pixel-targeted repair = partially novel; exact mergeable median/MAD impossible, Munro–Paterson 1978).*

**One-paragraph thesis.** One stacking pass keeps TWO per-group accumulators over a balanced frame split. The per-pixel difference of group means, `d = m_A − m_B`, cancels all reproducible sky by construction and retains non-repeating artifacts at *exactly* the artifact's final-stack SNR (§1.1 — verified). `z = d/σ_pred` is emitted as a float32 FITS sidecar (§2e); a geometry-gated Hough confirmation turns statistical triggers into a small confirmed mask `M` (§1.4); only `M`'s bounding boxes are re-opened from the raw FITS frames, re-aligned from *persisted* registration estimates, and re-combined with the main estimator (§3). Cost of the repair stage is proportional to anomaly pixels, not to 2× stacking. Nothing is flux-thresholded away from the science pixels (golden rule): repair *re-combines*, it never masks real signal, and star cores are excluded by a protected mask (§1b).

---

## 1. THEORY

### 1a. Split-half sentinel SNR — verification and extensions

**Model.** Frames `x_i = s + ε_i`, `ε_i` iid `N(0, σ²)` per pixel, `σ` = per-frame pixel noise at that pixel. Split N frames into groups A (n_A) and B (n_B), `n_A + n_B = N`. Group means `m_g = (1/n_g) Σ_{i∈g} x_i`.

**(i) Task formulas verified correct.**
- `Var(m_g) = σ²/n_g`, so `Var(d) = σ²(1/n_A + 1/n_B)`. Balanced (`n_A = n_B = N/2`): `std(d) = σ·√(4/N) = 2σ/√N`. ✔
- Single-frame artifact, amplitude `A`, one frame in A: `m_A` shifts by `A/n_A = 2A/N`; `m_B` unchanged; `d` shifts by `2A/N`.
  `SNR_sentinel = (2A/N) / (2σ/√N) = A/(σ√N)`.
- Final full-N mean: artifact contributes `A/N`, noise `σ/√N` → `SNR_final = A/(σ√N)`. ✔

**Verdict: the SNR-equality claim is EXACT under iid noise.** The sentinel map is 2× noisier per pixel (`2σ/√N` vs `σ/√N`) but the artifact's signature in `d` is also 2× larger — the two factors cancel identically. This *reverses one caveat in RESEARCH_NOVEL_REJECTION.md* ("the faintest artifacts visible in the final stack may be invisible in the sentinel", ~line 140): under iid noise there is no visibility gap at all; the honest gaps are the three enumerated below (correlations, split-blindness, weight imbalance). The research doc's "std 2σ/√n" line is consistent only if its `n` means the total N, not the group size — notation slip, conclusion unchanged.

**(ii) Artifact spanning m frames (bursts — the documented phantom: compact 3–4 px knots at 65535 ADU in 5-frame bursts, docs/08_PROGRESS.md:42-43).** With `m_A` affected frames in A and `m_B` in B:
`d` shifts by `A·(m_A/n_A − m_B/n_B) = (2A/N)(m_A − m_B)` (balanced), so
`SNR_sentinel = |m_A − m_B| · A/(σ√N)`, while `SNR_final = m·A/(σ√N)`. Ratio `= |m_A − m_B|/m ≤ 1`.
- **Temporally contiguous burst under alternating (parity) dealing:** any `m ≥ 1` consecutive frames split `⌈m/2⌉/⌊m/2⌋` → `|m_A − m_B| = 1` always → sentinel sees the artifact at single-frame visibility `A/(σ√N)`, never blind. (Sensitivity floor = the 1-frame visibility; a multi-frame artifact is more visible in the final stack, but the sentinel never drops below its 1-frame SNR.)
- **Worst case** `m_A = m_B = m/2`: blind *by design* — repeating-in-both-halves signal cancels. That is the intended division of labor (§1a(vi)).
- **Random grouping blindness for even bursts:** `P_blind(m) = C(m, m/2)/2^m` → 50% (m=2), 37.5% (m=4), 31% (m=6); odd m never blind. See §1c — this plus the virtual-dither aliasing decides the grouping choice.

**(iii) Unequal group sizes.** Single-frame artifact in A: `SNR_sentinel = SNR_final · √(n_B/n_A)`; in B: `·√(n_A/n_B)`. Balanced split is minimax-optimal. Odd N (n_A = ⌈N/2⌉): power asymmetry `√(n_B/n_A) ≈ 1 − 1/(2N)` — negligible; deal alternately from index 0, leftover lands in A.

**(iv) Weighted means.** With `m_g = Σ w_i x_i / W_g`, `W_g = Σ_{i∈g} w_i`: `std(d) = σ√(1/W_A + 1/W_B)`; artifact in frame j shifts `d` by `A·w_j/W_A`. Equality with `SNR_final = A·w_j/(σ√W)` (W = Σw_i) holds **iff W_A = W_B** — groups must be balanced in *total weight*, not count (§1c).

**(v) Non-iid case: registration residuals at star cores.** A star of peak `S` with per-frame sub-pixel residual `δ_i` has frame-to-frame deviation `ε_i ≈ S·δ_i/β` (β = FWHM in px; gradient factor O(1) at half maximum). With S ~ 1000σ and β ~ 2 px, 0.2 px jitter gives ~100σ deviations — heavy tails, temporally correlated (gusts/seeing last many frames). Consequences:
- Within-group correlation inflates `s²_g` (the empirical per-group variance) → `σ_pred` self-inflates at star cores → fewer false triggers. Good.
- Cross-group correlation (a gust hitting consecutive frames) splits ~evenly under interleaved dealing → residual bias in `d` ~ 1 frame-gap of the excursion — small, smooth, removed by detrending (§1b).
- Residual conclusion: σ_pred **must** be estimated empirically per group (§1b option i); a MAD-based or model-only σ would *underestimate* at star cores and cause exactly the false triggers the star-core gate exists to prevent.

**(vi) What cancels by design, and division of labor with existing gates.** `d` cancels: static sky/nebula/stars (post-registration), persistent sensor defects (hot pixels — repaired identically every frame by `cosmetic_correction` before accumulation), master residuals (bias/dark/flat identical per frame), FPN at fixed sensor coords. Deliberate blind spots and their owners:
| Artifact family | Sentinel (new) | Existing layer |
|---|---|---|
| Single-frame (satellite trail, CR, plane) | TRIGGER + repair (this design) | sigma-clip combiners (partially; extended artifacts contaminate per-pixel MAD) |
| Transient bursts, m frames (documented phantom knots) | guaranteed ≥ 1-frame SNR under parity; random grouping may miss even m | star-recovery temporal gates (spread + median gap, docs/08_PROGRESS.md:43) |
| Persistent (≥70% frames same sensor coords) | cancels — intentionally silent | cosmetic correction + hot-pixel temporal persistence gates (docs/09_HANDOFF.md:45) |
| Per-pixel random outliers | silent (below trigger) | sigma-clip / MAD / GESD combiners |
| FPN with virtual dither | appears as *noise* in d (each frame's FPN is remapped differently), absorbed into σ_pred | virtual dither itself (fits_stack.py:1993-2009) |

**Critical grouping constraint found during design:** `_virtual_dither_offset` (fits_stack.py:1993-2009) is *deterministic with period 16*: `x-offset = 0.75·((i%4)−1.5)`, `y-offset = 0.75·(((i//4)%4)−1.5)`. Offset j sits at index `i = jx + 4·jy (mod 16)`, and `i % 2 = jx % 2` — so under naive parity dealing, **every dither offset lands in exactly one group forever** (jx even → A, jx odd → B). The sentinel would then carry the *differential* virtual-dither FPN-residual pattern as a column-striped structured signal: mixing halves FPN (measured stacked local std 24.9 → 11.8 ADU, fits_stack.py:1996-2003), so the per-offset residual (~5–10 ADU scale) does NOT average out across groups — comparable to `2σ/√N` for N=50. Naive parity is therefore **rejected** as the default (see §1c).

### 1b. Sentinel statistic: normalization by σ_pred

`z(p) = (d(p) − detrend(p)) / σ_pred(p)`, computed per channel; sidecar stores per-channel z; analysis uses `max_c |z_c|` (satellite trails are achromatic).

**Options compared.**

| Option | Estimator | Extra cost | Behavior under heavy tails / correlation |
|---|---|---|---|
| (i) per-group sumsq moments | `s²_g/n_g` from per-group (Σ, ΣΣ, n) Welford-style accumulators | +2 float64 planes ×2 groups per tile stream; mergeable exactly (Chan–Golub–LeVeque) | Captures within-group covariance and heavy tails (inflates → conservative); artifact self-contamination is self-limiting (below) |
| (ii) per-pixel MAD (buffered combiners already compute it, fits_stack.py:1112-1113) | `1.4826·MAD` over all N | free on buffered paths only | Underestimates under cross-frame correlation and at star cores → excess false triggers exactly where they hurt; unavailable on streaming paths without an extra pass |
| (iii) calibrated noise model | `σ_model = √(gain·(x + bias))`, gain 19.4183 ADU/e⁻, bias 1018.3, read-noise 0 (docs/09_HANDOFF.md:58,72; same convention as `_OptWMeanTileCombiner`'s variance model, fits_stack.py:1159-1161) | zero | Ignores registration residual / sky drift excess → underestimates where false triggers matter |

**Recommendation: (i) everywhere, with (iii) as a floor.**
`σ_pred² = s²_A/n_A + s²_B/n_B` (ddof=1, n_g ≥ 3 required, else z := NaN — same ≥3-frame convention as `precheck_stack_method`, guards.py:270-291), floored by
`σ_pred ← max(σ_pred, √(1/n_A + 1/n_B)·σ_model(m_full), ε)` with `ε = 1e-6` ADU (dead-pixel 0/0 guard; all-zero pixels give d = 0 exactly, so the floor never manufactures triggers). Buffered combiner paths compute the *same* per-group sumsq from the already-buffered cube (zero extra I/O, one extra reduction over half the cube each).

**Artifact self-contamination of σ_pred (checked, benign):** a single-frame artifact `A` inflates `s²_A` by `≈ A²/n` (n = group size), so `SNR_sentinel → 2A/√(2σ²N + A²)` — for `A ≫ σ√N` it saturates at 2 instead of diverging. Detection still fires (threshold ≤ 2σ is enough given geometric confirmation); huge artifacts cannot destabilize the normalization.

**False-positive budget and the star-core gate.** The sentinel only *triggers*; per-pixel FA tolerance is high (at z ≥ 2, 4.6% two-sided → ~4·10⁵ pixels on 3000² — harmless because nothing happens without line-shaped confirmation, §1.4). What must not happen is repair inside star cores:
- **Protected mask** `P = dilate(star_mask, r=4) ∪ dilate(sat_mask, r=2) ∪ ~finite(coverage)`.
- `star_mask` from the repo's own FDR machinery on the stacked luminance: `psf_matched_significance` (faint_detection.py:165) + `fdr_threshold` (faint_detection.py:197) — zero new statistics, zero extra I/O (stack is in memory).
- `sat_mask`: pixels above 0.9× the per-path saturation limit (the `saturation_limits` machinery already flows through stack_fits, fits_stack.py:4041/5164) — saturated stars have the largest registration residuals.
- `P` is excluded from Hough votes (§1.4) **and** intersected out of the final repair mask `M` (golden rule: a repair decision is never applied to a protected science pixel; a trail crossing a star core is repaired everywhere else, and at the core the star dominates locally anyway).
- Background mesh detrend of `d` reuses `mesh_background(d, box=64, filter_size=3)` (faint_detection.py:110) — removes the smooth sky-drift/gradient remainder (the ~1 frame-gap linear-drift bias of any 2-split) so z is locally zero-mean.

### 1c. Grouping strategy

Frame order = discovery order = `sorted()` path order (fits_io.py:69, 258; `_load_quality_scores` documents "sorted file names" as discovery order, fits_stack.py:1730-1738) — for Seestar/SVBONY naming this is time order. The candidate schemes:

1. **Index parity (alternating deal).** Best drift/burst properties (§1a ii, linear drift bias = exactly one frame-gap, the information-theoretic minimum for a 2-split) — **but aliases perfectly with the period-16 deterministic virtual dither (§1a critical constraint) and with any even-period physical dither cycle.** Rejected as default.
2. **Dither-balanced.** Optimal in principle (balances FPN/flat residual per dither position exactly), but the pipeline parses no dither metadata (filenames carry none; virtual dither is per-index deterministic, fits_stack.py:1993-2009) — not implementable from available state.
3. **Seeded random-balanced deal (RECOMMENDED default).** Seeded permutation → alternate deal → exact `n_A = n_B` (or weight-balanced, below). Decorrelates *any* periodic structure (virtual-dither period 16, physical dither cycles, meridian flip) because group membership per offset becomes random; per-offset count imbalance ~ `√(N/32)` frames → differential-FPN leakage into d ~ `|r|/√(2N)` ≈ 1 ADU for N=50 (vs ~3–6 ADU *structured* under parity). Sky-drift imbalance is zero-mean with std ≈ 0.8 frame-gaps (finite-population variance of the split mean index: `Var(t̄_A − t̄_B) ≈ (N+1)/(3(N−1))·(1/2)·2 = (N+1)/(3(N−1))`... in frame-index units std ≈ 0.8 for N≫1) — same order as parity's deterministic 1 frame-gap, and the smooth part is removed by mesh detrending (§1b). Cost: even-length contiguous bursts can split blind with `P_blind = C(m,m/2)/2^m` (§1a ii); the documented 5-frame burst case is odd → never blind.
4. **K=4 groups (optional `--sentinel-groups 4`).** Deal 4 groups; sentinel = max over the three 2-vs-2 projections `(A+B|C+D, A+C|B+D, A+D|B+C)`. An m=2 burst landing in two different groups is caught by the projection that pairs them (SNR `√2·A/(σ√N)` — *above* final-stack visibility); m=4 blindness drops 37.5% → 9.4% (only the one-per-group deal). Cost: 2× sentinel accumulator memory, 3 d-maps. Default stays K=2; K=4 documented as the even-burst hardening option.

**Weight-balanced variant.** When per-frame weights are active (`weighted`, `weighted_sigma_clip`, `opt_wmean`; `auto_weight` / `quality_from` → `outlier_safe_weights`, guards.py:293-305), equality (§1a iv) requires `W_A = W_B`. Deal frames in time order **greedily to the group with lower current Σw** (tie → alternate): degenerates to exact parity for uniform weights... which would re-alias with the virtual dither; therefore apply the greedy weight deal **on top of the seeded random permutation** (shuffle → greedy weight-balanced deal). For uniform weights use plain random-alternating (not parity) for the aliasing reason. Assignment (mode, seed, per-frame group list) is recorded in the sentinel header (§2e) for reproducibility.

**Dropped frames.** Frames with `w_i = 0` (zero/non-finite quality score, `weight_auto_clip` zeroing) are excluded *before* assignment; groups are formed over surviving frames only; `n_g` recomputed from actual contributing counts (streaming accumulators count finite samples per group anyway). If `min(n_A, n_B) < 3` → sentinel disabled: sidecar written all-NaN, header `SENT=OFF`, no analysis, telemetry event `sentinel_off`.

### 1d. Hough confirmation and the tile-boundary problem

**Golden rule parameters:** trail = length ≥ 20 px, width ≤ 3 px (project convention). OpenCV is a core dependency (pyproject: `opencv-python-headless>=4.8`) → `cv2.HoughLinesP` available; same algorithm family Siril `detect_streaks` uses (RESEARCH_BATCH_REJECTION.md §2.3).

**Tile-boundary problem, solved by ordering, not stitching.** Spatial tiles are atomic and the sentinel z map is a *single global (H,W)-layout memmap* written band-by-band during the main pass (exactly the rejection-map sidecar pattern: alloc fits_stack.py:4564-4650, band write fits_stack.py:5247-5250). The stack (and hence the z map) is complete before analysis starts, so a trail crossing tile boundaries is contiguous in the assembled map — **Hough runs ONCE on the full map after the stack**, never per tile. Memory: float32 (H,W) = 36 MB @3000², 256 MB @8000² — trivial; for >50 MP fields a strip mode with 256 px overlap + collinear segment merging is specified but not default.

**Probabilistic-Hough pipeline (per channel-combined map `Z = max_c |z_c|`):**
1. `Z ← Z · ¬P` (protected pixels zeroed; they never vote and are never repaired).
2. Binarize `B = (Z ≥ z_trig)`, `z_trig = 2.0` (header `SENTK`). Per-pixel FA 4.6% — acceptable: only geometry promotes pixels to repair.
3. Morphological dilate `B` with 3×3 (bridges across-trail gaps; along-trail gaps handled by `maxLineGap`).
4. `cv2.HoughLinesP(B·255, rho=1, theta=π/720 (0.25°), threshold=15 votes, minLineLength=20, maxLineGap=6)`.
5. **Width test** per segment: perpendicular residuals of B-pixels within 2 px of the segment; accept iff std ≤ 1.0 px (⇒ width ≤ 3 px). Rejects round blobs (star cores that leaked through P, double-star misregistration knots).
6. **Endpoint extension:** march outward in 8-px steps; continue while the perpendicular 3px × 8px band mean of Z stays ≥ `z_ext = 1.2`. Band-integrated SNR per step = per-pixel SNR × √24 ≈ 4.6× per-pixel SNR — extension reaches far below per-pixel binarization. This is what saves the A=6σ gate case (§4): per-pixel SNR there is `6/√50 ≈ 0.85`, yet a 24-sample band step has SNR ≈ 4.2.
7. **Confirmed mask `M` = all pixels within perpendicular distance ≤ 1.5 px of an accepted (extended) segment, ∩ ¬P, ∩ sampled(σ_pred finite).** Deliberate design decision: **M is the geometric band, not a per-pixel threshold** — with per-pixel SNR 0.85 only ~30% of trail pixels clear z ≥ 1.5 individually, so thresholding M per pixel would leave 70% of the trail unrepaired (gate would fail at 0.6σ_final residual). Per-pixel z is used for *voting and extension only*; repair correctness at sub-threshold band pixels is guaranteed by the robust re-combination (§3) — a pixel with no artifact gets its main-estimator value back essentially unchanged.
8. **Budget gate:** `|M| ≤ SENTCAP = 1%·H·W`; above → warn + emit z map + mask candidate + telemetry `sentinel_budget_skip`, skip repair.
9. Polarity: run on Z = max|z| (both polarities covered: bright trails and negative artifacts).

**False-line math (order-of-magnitude, gate-verified empirically anyway):** per-pixel P(z>2) = 0.0228 one-sided; a false 20-px segment needs ≥15 of ~20+ dilated votes along one (ρ,θ) cell: P ≈ C(20,15)·0.0228¹⁵ ≈ 1.5·10⁻²⁰ per placement; ~10¹¹ placements/image → ≪1 false segment/image. The clean-control gate (§4 S2) measures the real rate including correlations.

---

## 2. DESIGN — accumulator layout per path

Group assignment is an `int8 (N,)` array `group_of_frame ∈ {0,1}` (+ 2 = excluded) built by §1c. Every path accumulates, per channel c and group g: `(Σ_g, ΣΣ_g, n_g)` (float64/float64/uint32) and finishes with `m_g = Σ_g/n_g`, `s²_g = (ΣΣ_g − n_g·m_g²)/(n_g − 1)`, `σ_pred² = s²_A/n_A + s²_B/n_B`, `d = m_A − m_B`, `z = d/σ_pred`. Sentinel accumulators see exactly what the combiner sees: the post-`frame_source` chain (calibration → cosmetic → debayer → normalize → align; fits_stack.py:5218-5231).

**(a) Streaming mean/weighted (`CpuBackend`, backends.py:298-312).** No duplication: for `method="mean"/"weighted"` the *main* accumulators become the two per-group pairs (the full-N mean is exactly `(n_A·m_A + n_B·m_B)/N` for uniform weights — the stack output is *derived* from the sentinel pair, zero extra accumulator memory). `TileStacker.run` (pipeline.py:181-221) gains `frame_groups: np.ndarray | None`; batches are split per group before `add_frame_batch` (two device/host passes per mixed batch, or one pass with a group-index segmented sum — implementation detail for Step 2, same H2D budget). Tile sizing: `_stack_tile_shape` (fits_stack.py:3040-3062 call sites 4117-4127) must count 4 float64 + 2 uint32 planes instead of 2+1 when sentinel is active on streaming paths — tile area shrinks ≈ ×0.55; measurable, part of the ≤5% overhead gate.

**(b) Buffered combiners (fits_stack.py, `_TILE_BUFFERING_COMBINE_METHODS` fits_stack.py:269-283: winsorized-sigma, median, weighted_sigma_clip, opt_wmean, linear-fit, mad, median-sigma, percentile, gesd).** The tile cube `(N, ·, ·, ·)` is already in memory (e.g. `_WeightedSigmaClipTileCombiner.run` buffers `frames` at fits_stack.py:1089-1109). Sentinel = pure post-slice arithmetic, zero extra I/O and no accumulator at all:
`m_g = nanmean/nanmedian(frames[idx_g], axis=0)`, `s²_g` from `np.nansum((slice − m_g)²)` over the group slice. Combiner `.run()` gains an optional `sentinel_out: np.ndarray | None` band argument (the (C, h, w) z slice to fill), mirroring the existing `rejection_mask` kwarg convention (fits_stack.py:5232-5235). Weighted variants use `m_g = Σw·x/Σw` within group and the weighted-variance approximation (weights are MAD-clamped near-uniform by `auto_weight`, so the approximation error is small; documented).

**(c) CUDA (`CudaBackend`).** Two changes:
- **P0 fix (Step 1, §5):** delete `add_robust_batch` (backends.py:673-707 — batch-local median/MAD over ≤8 frames, single pass, diverges from the CPU two-pass global-moment reference backends.py:314-363/pipeline.py:292-314 and from all-N buffered combiners) and delete the pipeline shortcut that routes CUDA sigma-clip into it (pipeline.py:255-290). Replace with `add_moment_batch(accumulator, frames, *, center, spread, sigma_low, sigma_high)` — the batched form of `add_moment_frame` (one H2D upload per ≤8-frame batch, segmented finite-mask sums, float64 accumulation) used inside the existing moment loop (pipeline.py:292-314). Correctness restored by construction: identical math to CPU reference. Performance risk: sigma-clip becomes (1+sigma_iterations) tile passes on CUDA as on CPU today; mitigated by `_READ_TILE_CACHE` (fits_stack.py:63-85, 1 GiB LRU) and batched H2D; **must be measured** (telemetry `phases`, fits_stack.py:4075-4085) — if the regression exceeds the overhead gate, reduce effective iterations for CUDA or raise the read-cache budget; never re-introduce batch-local clipping.
- **Sentinel (Step 2):** group-aware `add_frame_batch`/`add_moment_batch` with a device-side group mask; per-group sums via `cp.sum(cp.where(group_mask[:,None,None] & finite, values64, 0), axis=0)`. VRAM: batch frames (≤ `recommended_batch_size`=8, backends.py:626-634) + 4 float64 planes per channel-plane; unchanged tile sizing headroom on GPU (float64 planes are small vs frame batches; still re-probed).

**(d) Drizzle — verdict: DEFER, wire the inheritance path now.** Sentinel-native drizzle needs duplicated per-group value/weight accumulators. Memory formula (float64, per full-image equivalent): planes = (3 channels + 1 weight) × out_px, out_px = H·W·s², two groups:
- 3000×3000 @2×: out_px = 3.6·10⁷ → pair = 4·3.6·10⁷·8 B = **1.15 GB/group → 2.30 GB total (+1.15 GB over status quo's single pair)**.
- 3000×3000 @4×: out_px = 1.44·10⁸ → pair = **4.61 GB/group → 9.22 GB total** — beyond a 16 GB host's comfort and pointless to batch per-channel.
Per-tile implementation (the actual design, accumulators are per-tile blocks — fits_stack.py:1657-1658) avoids full residency but doubles drizzle-kernel work (two scatters per frame) and halves tile area (accumulator bytes ×2 under the fixed `drizzle_budget = tile_mb·2//5`, fits_stack.py:4103-4116), increasing per-tile read overhead (margin/tile ratio). **Reasons to defer:** (1) *zero sensitivity loss* — the drizzle pass always runs downstream of a rejection-generating combine pass (`--drizzle` generates the rejection sidecar first when missing, fits_stack.py:3361-3369 docstring) and NaNs rejected samples before the kernel (fits_stack.py:1692-1697); the repair stage (§3) updates that same sidecar, so drizzle inherits every confirmed repair; (2) any trail below combine-stage visibility is also below drizzle-stage visibility (per-frame drizzle weight ≤ 1, pixfrac dilution → final SNR ≤ combine SNR, monotone); (3) the cost lands on the most expensive path. Revisit only if a drizzle-without-combine mode is ever added.

**(e) Sentinel sidecar emission (mirrors the rejection-map infra).**
- `<stem>_sentinel.fits` — float32, channels-first `(3, H, W)` (register_grbg/cfa_split) or `(H, W)` (mono): z map, NaN = never sampled (count < 3 in either group). Written through the same AtomicMemmap + FITS-emission pattern as the rejection image (alloc: fits_stack.py:4564-4650; band writes: fits_stack.py:5247-5250; emission: `_write_rejection_map_fits` pattern fits_stack.py:1842-1861; path derivation mirroring `_rejection_map_fits_path` fits_stack.py:1789-1795; collision guard mirroring fits_stack.py:4570-4574).
- `<stem>_sentinel_mask.fits` — uint8 `(H, W)`: confirmed repair mask (1 = repaired); written when analysis ran (all zeros on a clean no-trigger run).
- Header cards (provenance, mirroring `REJMAP/REJN/REJPCT/MODE`): `SENTZ="1"`; `SENTN` (total frames); `SENTNA`, `SENTNB` (group counts); `SENTGRP` (grouping mode + seed, e.g. `"random/seed=123456"` or `"wbal/seed=..."`); `SENTNG` (K groups); `SENTK` (z_trig); `SENTEXT` (z_ext); `SENTW` (max width px); `SENTLEN` (min length px); `SENTCAP` (budget %); `SENTFLR` (floor model id); `SENTDET` (detrend box); plus per-frame assignment HISTORY cards `SGRP <i> A|B|X` following the `REGFILE/REG` card pattern (fits_stack.py:4448-4479). Main-stack header gains `SENT=1` + `SENTFILE`.
- Disk-space precheck extends by `sentinel_bytes = C·H·W·4` (pattern of fits_stack.py:4550-4551).

---

## 3. TARGETED REPAIR

**Inputs:** confirmed mask `M` (uint8 (H,W)), per-channel z map, sentinel group assignment, per-frame quality weights, main combine method/params.

**Step 1 — registration persistence (prerequisite; currently recomputed every run).** The pre-pass `_estimate_registrations` (fits_stack.py:2266-2461, call site fits_stack.py:4036-4062) writes a JSON sidecar `.astrostack-<token>.registration.json` beside the output, where `<token> = sha256(output_path)[:20]` reuses `_checkpoint_paths` (fits_stack.py:3065-3070). Content: `{"version": 1, "hash": <sha256>, "shape": [H,W], "reference": <fingerprint>, "estimates": [{dx, dy, response, method, source_map(2×3)} × N], "frames": [<fingerprint> × N], "masters": {...}}` where `<fingerprint>` is exactly `_file_fingerprint` (path/size/mtime_ns, fits_stack.py:3073-3082). The `hash` covers *registration-relevant inputs only* (model, registration_min_quality, warm_fraction, reject_saturated, saturation limits, master fingerprints, reference fingerprint, shape) — deliberately narrower than `_checkpoint_config` (fits_stack.py:3085-3156) so changing `--combine` does not invalidate the cache, but built with the same `json.dumps(sort_keys)+sha256` machinery (fits_stack.py:3155-3156). On load: verify version + hash + every frame fingerprint; any mismatch → recompute and rewrite. Repair then *reuses* the persisted estimates, guaranteeing pixel-identical alignment between the main pass and the repair pass.

**Step 2 — boxes.** Connected components on `dilate(M, disk(2))`; merge overlapping/adjacent boxes; pad by 16 px (≥ FWHM + registration jitter + cosmetic-correction 2-px neighborhood); clip to frame bounds. Per-frame source windows derive from the persisted `source_map` translation exactly as `_drizzle_tile` does (fits_stack.py:1666-1669), read via `_read_tile` (distinct regions — bypasses `_READ_TILE_CACHE` pressure mostly; cache cap 1 GiB is ample).

**Step 3 — I/O cost model.**
`I/O = B_raw · Σ_boxes N · (h_b·w_b)` (B_raw = 2 B for int16 FITS; aligned float32 intermediates live in RAM only). Worked example: 300×3 px trail → one box 332×35 = 11.6 kpx → N=50 → 50·11.6k·2 B ≈ **1.2 MB**. Budget cap `SENTCAP = 1%` of H·W: worst case Σ box area ≤ ~4·|M_dilated| (pad factor), N=150, 3000² → 4·9·10⁴·150·2 B ≈ **108 MB** — vs ~5.6 GB for a full 50-frame re-read. Above cap: skip repair (warn + report-only, §1d step 8).

**Step 4 — offender identification.** For each box: assemble the N aligned box tiles (N ≤ 150; box 332×35×4 B×150 ≈ 7 MB). Per frame score `q_i = median over (box ∩ M) pixels of |x_i − nanmedian_N|`; offender set `O = {i : q_i > max(3·median_j q_j, 3·median σ_pred in box)}` (frame-level statistic — a trail contaminates a large *fraction* of M in exactly one frame; bursts flag 2–3 frames). At `O`-frames' M∩box pixels, set values to NaN.

**Step 5 — re-combination.** Re-run the **main combiner** on the box's aligned tiles (same method, same σ parameters, same weights) — not a foreign estimator. Default estimator when the main method is not robust (`mean`/`weighted`): per-pixel `nanmedian` over N (no thresholds — golden-rule safe; SNR penalty ~1.25× at <1% of pixels is irrelevant). Optional `--sentinel-repair-estimator sigma-clip-k2`. Write back only `M ∩ box` pixels to `result_map` (all channels, channels-first layout fits_stack.py:5278-5283), flush.

**Step 6 — sidecar + provenance.** `mask_map[O, M] = 1` in the rejection sidecar (drizzle inherits — fits_stack.py:1692-1697); `REJN/REJPCT` recomputed; write `<stem>_sentinel_mask.fits`; stamp `SENTREP=1`, `SENTNPX`, `SENTFRM` (offender indices) on the main header; telemetry event `sentinel_repair {n_boxes, n_pixels, n_offender_frames, estimator, io_bytes, wall_s}`.

**Seam risk analysis.**
- *Estimator mismatch* (repaired pixels statistically different from neighbors) — eliminated by Step 5 (same combiner, same inputs minus offender NaNs confined to M).
- *Alignment mismatch* — eliminated by persisted estimates (Step 1).
- *Calibration/cosmetic context at box edges* — the 16-px pad gives cosmetic correction (2-px neighborhoods, backends.py fused path padding) full context inside the box; only M pixels are written back, so any context-edge discrepancy is discarded.
- *Residual* seam source: the offender-NaN changes survivor counts at M pixels → the combiner's per-pixel MAD/median shifts slightly vs the main pass. Bounded by dilate(M, 2) smoothing the boundary; gate S6 (§4) measures it: max |Δstack| across box edges must be ≤ 2×σ_final local (empirical seam metric).
- Repair runs on the CPU backend only (small boxes; no new CUDA methods → no new GPU parity surface for the repair stage itself).

---

## 4. THRESHOLDS + ACCEPTANCE GATES (injection-recovery convention)

Synthetic canary: 50 frames, 256×256, sky 100 ADU, per-frame Gaussian σ = 20 ADU, gain 19.4183/bias 1018.3 floor for σ_pred, 20 injected faint stars (final-stack SNR 3–10) + optional trail in ONE frame. All gates run with `py -3.13 -m pytest` (pythonpath=src, pyproject) or as `scripts/` acceptance drivers mirroring `scripts/inject_recover_ring.py`.

| # | Gate | Criterion |
|---|---|---|
| S1 | Trail recovery | Inject trail length ∈ {100, 400} px, width 2 px, A ∈ {6σ, 20σ, 100σ}, 3 seeds each → after stack+sentinel+repair: residual trail SNR ≤ **0.5 σ_final** (residual = mean over confirmed-band pixels of (stack − off-trail control) / local MAD of the stack). A=6σ passes only via geometric-band M + band-mean extension (§1d step 6-7) — the design must not threshold M per pixel. |
| S2 | False repair | Clean 50-frame control × 3 seeds: repaired pixels ≤ **0.01%** of H·W (expected: 0 — no trigger, no M). |
| S3 | Star preservation | ≥ **99%** of the 20 canary stars survive post-repair with flux ratio in [0.98, 1.02] (canary-star survival convention; repair never touches protected pixels). |
| S4 | Overhead | Clean-case wall time `--sentinel` vs without ≤ **1.05×** (median of 3; telemetry `phases` events). Includes grouping + accumulator + sidecar + analysis (analysis ≈ Hough on one 256² map — negligible). |
| S5 | Sentinel parity | CPU vs CUDA z maps on identical tiles: max relative Δ ≤ **1e-6** (both use float64 moments). |
| S6 | Seam | Post-repair |Δ| across dilated box edges ≤ **2 σ_final** local (95th percentile), vs matched control. |
| P0 | CUDA sigma-clip parity | vs CPU two-pass reference (backends.py:314-363 via pipeline.py:292-314) on synthetic frames: max\|Δstack\| ≤ **1e-6 relative**; rejection-decision agreement (sidecar uint8) ≥ **99.9%**; false-rejection rate on clean Gaussian ≤ **CPU × 1.1**. Must include a trail crossing the ≤8-frame batch boundary (the exact divergence case of backends.py:673-707) and N not divisible by batch size. |

Threshold defaults (all header-recorded, all tunable by CLI, all confirmed by S1/S2 sweeps): `z_trig=2.0`, `z_ext=1.2`, width ≤ 3 px, min length ≥ 20 px, Hough votes 15, `maxLineGap=6`, `SENTCAP=1%`, repair estimator = main combiner (fallback nanmedian).

---

## 5. STEPWISE IMPLEMENTATION PLAN

Mapped to the triad roadmap (assumption: Step 1 = P0 CUDA parity fix; Step 2 = sentinel accumulators + sidecar; Step 3 = sentinel analysis + emission; Step 4 = targeted repair + gates). Standing constraints throughout (AGENTS.md + docs/08_PROGRESS.md): `py -3.13 -m pytest -q`; pythonpath=src (pyproject); **GPU batch check after every new CUDA method** (CPU/GPU parity + device probe; NEVER run concurrently with a GPU stack run — VRAM contention); tests ≤ 150 frames; never commit FITS outputs (tmp_path only); every claim backed by measurement (telemetry + gate drivers).

**Step 1 — P0: CUDA sigma-clip parity.**
- `src/astrostack/backends.py`: delete `CudaBackend.add_robust_batch` (673-707); add `CudaBackend.add_moment_batch(accumulator, frames, *, center, spread, sigma_low, sigma_high)` (batched `add_moment_frame`, backends.py:1060-1093 semantics: one H2D per batch, finite-mask clip vs *global* center/spread, float64 sums, `_clamp_nonnegative`).
- `src/astrostack/pipeline.py`: delete the `robust_batch` shortcut (255-290); sigma-clip always runs the moment loop (292-314), batching frames via `recommended_batch_size` like the mean branch (202-218).
- Tests: `tests/test_cuda_sigma_parity.py` (skipif no cupy): P0 gate items incl. batch-boundary trail; `tests/test_pipeline.py`: fake CUDA backend asserting the two-pass call pattern and batch sizes.
- Gate: P0. Risk to measure: (1+iterations)× tile re-reads on CUDA — telemetry `phase_registration_s`/total; mitigations listed in §2c.

**Step 2 — sentinel accumulators + z-map sidecar.**
- `src/astrostack/backends.py`: `group` kwarg on `add_frame_batch`/`add_moment_batch`/`add_moment_frame`; per-group accumulator factory.
- `src/astrostack/pipeline.py`: `TileStacker.run(..., frame_groups=None)`; mean/weighted derive main output from the two group pairs; sigma-clip sentinel moments accumulate unclipped on pass 1 only.
- `src/astrostack/fits_stack.py`: `_build_sentinel_groups(weights, mode, seed)` (§1c); sentinel sidecar alloc/band-write/emission (§2e); buffered-combiner group-slice statistics + `sentinel_out` kwarg on buffered `.run()`s (§2b); `_stack_tile_shape` sentinel memory flag; `SENT*` header cards + disk-space extension; CLI flags `--sentinel`, `--sentinel-z-trig`, `--sentinel-groups {2,4}`, `--sentinel-grouping {random,wbal}`, `--sentinel-seed` in `src/astrostack/cli.py`.
- Tests: `tests/test_sentinel_stack.py`: group balance/odd-N/dropped-frames/seed reproducibility; σ_pred recovers known σ; d cancels static scene (z ≈ 0); single-frame spike detected at predicted z = A/(σ√N) ± tolerance; buffered vs streaming z parity ≤ 1e-6; sidecar shape/dtype/headers; S5.

**Step 3 — sentinel analysis (detrend → gate → Hough → confirm).**
- New `src/astrostack/sentinel.py` (pure-numpy + cv2; CPU only): `analyze(z, protected, params) -> (segments, M, stats)` implementing §1d; protected-mask builder reusing `faint_detection.psf_matched_significance`/`fdr_threshold`/`mesh_background` and saturation limits.
- Tests: `tests/test_sentinel_analysis.py`: Hough finds trails at each (A, L) bin of S1; rejects star-field-only scenes; width gate rejects a 5-px bar; budget-skip path; K=4 mode catches an m=2 burst that K=2 random grouping can miss.

**Step 4 — targeted repair + acceptance.**
- `src/astrostack/fits_stack.py`: registration JSON sidecar write/load (§3 step 1) around the pre-pass call site (4036-4062); post-stack repair orchestration (after stack completion, before FITS finalize and before the drizzle pass — drizzle reads the *updated* rejection sidecar).
- `src/astrostack/sentinel.py`: box merge, offender ID, re-combination, sidecar update, telemetry (§3).
- Tests: `tests/test_sentinel_repair.py`: registration-cache hit/invalidation (fingerprint mtime/size change, hash mismatch); repair removes injected trail (S1 residuals); offender identification picks the right frame; S2/S3/S6; drizzle inheritance (repaired sidecar feeds `--drizzle`).
- Acceptance driver: `scripts/inject_recover_trail.py` mirroring `scripts/inject_recover_ring.py` (writes frames to a temp dir, runs the CLI twice — clean vs injected — emits the gate table).

**Explicit non-goals (documented blind spots):** artifacts repeating identically in both halves (persistent defects — owned by cosmetic + persistence gates); even-length bursts under K=2 random grouping at `P_blind = C(m,m/2)/2^m` (mitigation: `--sentinel-groups 4`); drizzle-native sentinel (deferred, §2d); sub-1-frame-visibility artifacts (invisible in the final stack by definition — nothing to catch).

## 6. Assumptions
1. Roadmap step numbering as stated in §5 (triad coordination).
2. Sorted-path discovery order ≈ temporal order (fits_io.py:69,258; naming convention of the target cameras). If a user's set is not time-ordered, grouping statistics degrade gracefully (random deal is order-agnostic anyway; parity is not used by default).
3. σ = per-frame pixel noise at the pixel *after* calibration; the calibrated noise model constants (docs/09_HANDOFF.md:58) serve as floor only.
4. `auto_weight` weights are near-uniform (MAD-clamped), justifying the weighted-variance approximation (§2b).
5. Hough threshold constants (§1d) are starting points — the S1/S2 injection sweeps are the arbiter (repo convention: no unmeasured constants).
6. Sentinel covers the CLI out-of-core path (`stack_fits`); the GUI in-memory pipeline (`integration/pipeline.py`) is out of scope for steps 1–4 (different output layout, different combiners) — flagged for a later step.
