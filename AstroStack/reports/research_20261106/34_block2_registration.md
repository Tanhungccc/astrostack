# 34 — BLOCK 2 Deep-Dive: Image Registration & Alignment (triangle math, RANSAC, warp, fused warp+combine kernel)

Date: 2026-11-07 · Scope: implementable core spec + simplification analysis for the
registration/alignment block. Reads first: `13_registration_astrometry.md` (§1–§3, §6–§9 —
**this file EXTENDS it, it does not restate the detector cascade, PC math or plate solving**),
`28_research_card_p2_pc_path.md` (PC last-resort card, ladder), `06_dss_algorithms.md` §1.4
(corner-locked polynomial), `07_astap_algorithms.md` (quad+hash), `05_perf_rtx5060.md`
(baselines + R3), `29_cuda_cpp_research.md` (route (a), candidate (iii)).

Provenance: all `file:line` refs verified against `src/astrostack/` today. **[M]** = measured
on this machine 2026-11-07 (`py -3.13 -I`, cv2 + scipy + cupy-cuda12x). **[T]** = derived.

---

## 0. Code map — what actually runs today (two registration paths, four interpolation contracts)

| Path | Entry | Estimator | Warp | Used by |
|---|---|---|---|---|
| Out-of-core CLI stacker | `fits_stack.py:2370-2395` | green-superpixel **hierarchical FFT PC** (`estimate_translation_hierarchical`, superpixel units ×2, `fits_stack.py:2382-2390`); GPU batch twin `gpu/registration_gpu.py:96-132, 575+` | per-frame `source_map` into `fused_grbg_batch` (CUDA, `fits_stack.py:5244-5399`) or `resample_registered_rgb` (CPU `cv2.remap INTER_CUBIC` ×2/ch, `fits_stack.py:2698-2794`) | CLI stack, drizzle (`register_grbg`) |
| In-memory / GUI | `registration/pipeline.py:198-381` | **star triangles + RANSAC affine** (`star_alignment.py`) | `_apply_affine`/`_translate_image`: `cv2.warpAffine INTER_LANCZOS4` → fallback `scipy affine_transform order=3` (`pipeline.py:383-491`) | GUI pipeline, `register_image_list` |
| Plate solving | `celestial/plate_solving.py` | own triangle grid-hash + RANSAC (out of scope here, see 13 §5) | — | WCS bootstrap |

**Interpolation contracts coexisting today [M, decisive]:** probing a unit delta with a +0.5 px
shift gives the actual kernels:

| Contract | Where | Kernel measured | Taps at t=0.5 | Taps/axis |
|---|---|---|---|---|
| C1 | `pipeline.py:466-479, 405-417` (`INTER_LANCZOS4`) | Lanczos a=4 (cv2) | −0.0126, 0.0598, −0.166, **0.6189**, 0.6189, −0.166, 0.0598, −0.0126 | **8** (8×8=64) |
| C2 | `pipeline.py:484-491, 426-431` fallback (`map_coordinates order=3`) | cubic **B-spline, prefiltered** | 0.6005 core ±0.1274/0.0341/0.0091/…, tail reaches **±7 px** | effectively ~15 |
| C3 | `fits_stack.py:2728-2772, 3023-3040` (`INTER_CUBIC`) | **Keys cubic convolution a = −0.75** | −0.0938, **0.5938**, 0.5938, −0.0938 | **4** (4×4=16) |
| C4 | `backends.py:863-884 (remap_rgb), 1062-1083 (fused)` (`cupyx map_coordinates order=3`) | cubic B-spline — **identical to C2 to the printed digit [M]** | as C2 | ~15 |

Two consequences: (a) digest 29's "cubic Keys a=−0.5" is wrong for cv2 parity —
**cv2.INTER_CUBIC is Keys a=−0.75** [M]; the classic Keys/Paeth value −0.5 gives taps
−0.0625/0.5625 (also measured). (b) The GPU warp (C4) is **not** the same kernel as the CPU
reference (C3): core weights differ (0.6005 vs 0.5938) and the B-spline tail smears ±7 px
instead of ±2 px. This is the concrete content of risk **H2-1** ("interpolation contract");
digest 05's older "fused path uses order=1 bilinear" statement is superseded — the code now
uses order=3, but the *kernel mismatch* (B-spline vs Keys) remains. The fused kernel of §2
resolves all of it by construction.

---

## 1. Sub-algorithm stack with exact math (current code, anchored)

### 1.1 Detection/centroiding — see 13 §1 (not repeated). Anchors only:
GPU candidate path at ≥8 MB frames `star_alignment.py:83-108`; robust threshold
`med + 5.0·1.4826·MAD` `:119-123`; hot-pixel trap ≥4/9 neighbours > half peak `:136-145`;
**fixed-window** 13×13 flux centroid (re-centring caused a measured 0.17 px stuck bias —
do not "fix") `:147-172`; top-100 cap `:180-181`.

### 1.2 Triangle invariant construction (`build_triangle_patterns`, `star_alignment.py:184-255`)

From the brightest `min(n,30)` stars (`:210`), all C(30,3) = 4060 triplets, capped at
`max_triangles=200` (brightest-first fill `:212-216`). Per triplet:

- sides `d_ij = hypot(Δx, Δy)`; sorted ascending `s0 ≤ s1 ≤ s2`; **degenerate if s0 < 5 px** (`:228`).
- Invariants (rotation/scale/translation invariant): **r1 = s1/s0, r2 = s2/s0** (`:233-234`)
  and the largest angle via law of cosines on the two shortest sides,
  `cos C = (s0² + s1² − s2²) / (2·s0·s1)` clipped to [−1,1], `C = arccos` (`:237-240`).
- Centroid `(Σx/3, Σy/3)` stored for later scoring (`:243-244`).

**Tolerance math [T]:** a side of length d joins two centroids each with error σ_c →
relative side error ≈ √2·σ_c/d; a *ratio* of two sides compounds to ≈ **2σ_c/d**.
With the working centroid floor σ_c = 0.05 px (13 §1.2, SNR≈50 windowed COM):
d=60 px → dr ≈ 0.17%; d=20 px → dr ≈ 0.5%. Current `ratio_tolerance=0.02`,
`angle_tolerance=0.05 rad` (`:261-262`) carry 4–12× headroom — right for the coarse stage;
13 §8.2 recommends 0.01 for the full-res stage. Match score `1/(1+dr1+dr2+dangle)`
(`:305`), list sorted desc.

### 1.3 Matching cost and complexity table (`match_triangles`, `:258-311`)

Today: brute double loop over all triangle pairs, O(T_ref·T_mov) with T capped 200 →
**4×10⁴ constant-cost comparisons** per frame pair (Python ≈ 3–8 ms [T]). The cap makes the
cost n-independent but *discards the faint stars*. Hash bucketing (13 §2.3, `plate_solving.py`
already implements the 2-D grid-hash) is O(T·3²); direct-affine (§3) is O(n log n).

| n stars | uncapped triples n³/6 | built→kept (current: top-30, cap 200) | match comparisons | hash-bucketed | direct affine + KD-tree |
|---|---|---|---|---|---|
| 50 | 20 833 | 4 060 → 200 | 4.0×10⁴ | ~1.8×10³ (9 probes) | ~3×10² |
| 100 | 1.7×10⁵ | 4 060 → 200 | 4.0×10⁴ | ~1.8×10³ | ~7×10² |
| 200 | 1.3×10⁶ | 4 060 → 200 | 4.0×10⁴ | ~1.8×10³ | ~1.5×10³ |
| 400 | 1.07×10⁷ | 4 060 → 200 | 4.0×10⁴ | ~1.8×10³ | ~3.5×10³ |
| 800 | 8.5×10⁷ | 4 060 → 200 | 4.0×10⁴ | ~1.8×10³ | ~7.6×10³ |

Quads (ASTAP 07 §1.2–1.3) are the alternative for *blind* matching against catalogs — not
needed for same-instrument relative registration (13 §2.2 verdict).

### 1.4 RANSAC (`compute_affine_transform`, `:314-474`)

- Correspondences: top **20** matches (`:357`) × **6 vertex permutations** each (`:366`) →
  ≤360 points; **one permutation group = one rigid 3-pair hypothesis** (group slices of 3,
  `:388-394`) — the slice cursor bug this replaced is documented in-code.
- Sampler: deterministic `default_rng(12345)` (`:411`; global-state nondeterminism fixed
  in-code), `ransac_iterations=500`, threshold 2.0 px coarse / 1.0 px refine
  (`pipeline.py:215, 309`).
- Per iteration: exact 3-pair affine via `np.linalg.lstsq` twice (`:497-498`), then gates
  `|det| ≥ 0.5`, scale=√|det| ∈ [0.7, 1.3], |rot| ≤ 45° (`:427-434`); inliers = all 360
  points < threshold; **best model scored on raw point inliers, gate/confidence on UNIQUE
  (ref,mov) pairs** (`:442-453, 470-473`) — dedupe exists because triangles repeat pairs.
- Refinement: lstsq on all inlier points, duplicated-pair weighting kept deliberately
  (calibration anchor, `:457-468`); `min_inliers` floor 4 (8–11 common stars) else 6
  (`pipeline.py:236-237`); two-stage support tiebreak `sup_refine ≥ sup_coarse`
  (`pipeline.py:308-322`); plausibility gate rot/scale/|t|≤0.8·frame/conf ≥ 0.05
  (`pipeline.py:325-335`); catalog refine accepted iff median residual ≤ 1.5 px
  (`pipeline.py:337-348`, `refine_with_catalog star_alignment.py:522-578`).

**Iteration count** N = ln(1−p)/ln(1−w^s), p=0.99, s=3: table in 13 §3.1 (w=0.9→6 …
w=0.4→168 … w=0.3→460). 500 covers w ≥ 0.4 — fine because most candidate matches are
correct; adaptive early stop (13 §3.1) is a cheap win. **[T] cost note:** the Python loop
calls `lstsq` 2×/iter (~30–60 µs each) plus a 360-point norm — ≈15–30 ms/frame of pure
overhead; the exact 3-point closed form (§1.5) inside a Numba kernel cuts this to <1 ms
without changing semantics.

### 1.5 Affine least squares: closed form vs SVD

Model: `x' = a·x + b·y + tx; y' = c·x + d·y + ty`, design A = [x y 1] (N×3).

- **Normal equations (closed form):** M = AᵀA (3×3 symmetric; running sums Σx², Σy², Σxy,
  Σx, Σy, N), solve M θx = Aᵀx', M θy = Aᵀy' by Cholesky. O(9N) + O(27). **Center x,y on the
  centroid first** (x,y ≈ 2000 ⇒ κ(A)² ≈ 10¹³ uncentered). Fails only on collinear triples.
- **SVD (`lstsq`, current `:497-498`)**: rank-revealing, no collinearity surprise, ~10× the
  flops but N ≤ 360 so irrelevant — keep for the *refinement* step; use the closed form only
  inside the RANSAC inner loop.
- **Exact 3-point solve (RANSAC sample):** with v₁=p₁−p₀, v₂=p₂−p₀ (src) and w₁,w₂ (dst):
  L = [w₁ w₂]·[v₁ v₂]⁻¹ (2×2), t = w₀ − L·p₀. ~40 flops, no BLAS call.

### 1.6 DSS corner-locked polynomial upgrade (from 06 §1.4; extends 13 §3.3)

After affine refinement, if **≥25 unique pairs** AND affine max residual > 0.5 px, refit on
normalized coords (X,Y ∈ [0,1] over frame W,H): **bilinear** `x' = a0 + a1X + a2Y + a3XY`
(<25 pairs), **bisquared** 9 terms (25–39), **bicubic** 16 (≥40). Corners injected as
pseudo-pairs with vote 10⁷. Outlier loop: drop residual > 2σ, else > 1σ, else single worst;
accept iff max residual ≤ 3 px; then add unused pairs while ≤ 2 px; stop after 3 failures.
Normal-equations LSQ per fit (BSD-licensed source to port from `MatchingStars.cpp`).

### 1.7 Warp kernels — exact tap formulas and when each is justified

**Keys cubic convolution** (C3 contract): with a = **−0.75** for cv2 parity [M],

    W(t) = (a+2)|t|³ − (a+3)|t|² + 1            |t| ≤ 1
         = a|t|³ − 5a|t|² + 8a|t| − 4a          1 < |t| < 2
         = 0                                    otherwise

Source coordinate u, `i0 = ⌊u⌋ − 1`, `t = u − ⌊u⌋`, weights `w_k = W(k + 1 − t)`, k = 0..3
(taps at u−1, u, u+1, u+2). Separable: 4 row-mixes then 4 column-mixes = **16 taps, 16
loads, 24 FMA** per channel. C¹ continuous, compact ±2 px support, small negative lobes
(sharpening), flux-conserving for subpixel shifts → **the right default for stacking warps**.

**Lanczos** (C1 contract): `L_a(t) = sinc(t)·sinc(t/a)·𝟙{|t|<a}`, sinc(x)=sin(πx)/(πx).
a=4 → **8 taps/axis = 64 taps** (cv2.INTER_LANCZOS4, measured above); a=3 → 6×6=36. Narrower
main lobe + lower sidelobes than Keys → sharper MTF, better for large rotation/scale and
export resampling; ~4× the tap cost and ringing near saturated cores. **Verdict:** keep
Lanczos-4 for the GUI/preview/export resample; the stacking warp contract should be one
kernel — Keys a=−0.75 (§2). scipy/cupyx `order=3` (C2/C4, B-spline) should be retired from
warp paths entirely: prefiltered-spline semantics differ from both cv2 kernels and add a
hidden prefilter pass.

---

## 2. THE FUSION OPPORTUNITY — fused warp+combine gather kernel (research-card-ready)

### 2.1 What it replaces (measured traffic/launch inventory)

GPU tile path today, per (tile, batch of B): upload B raw tiles → `fused_grbg_batch`
(`backends.py:886-1091`: calibrate + cosmetic + debayer on device) → warp =
**6 `map_coordinates` launches per frame** (3 ch × numerator/denominator, `:1062-1083`) into
a B×H×W×3 intermediate → **`cp.asnumpy` full download** (`:1089`) → host yield
(`fits_stack.py:5397-5398`) → combiner re-upload → float64 accumulate. CPU tile path: 2
`cv2.remap(INTER_CUBIC)` per channel (numerator + finite-mask weights, `fits_stack.py:2728-2750`).
Baselines: combine ≈ 18.5 s of the 25.7–26.1 s canary-30 GPU wall; 825-frame tile loop
≈ 395 s (digest 05). Per output pixel per frame the fused kernel removes ≥36 B/px of
avoidable global + PCIe traffic (warped-tile write, read, re-upload) and ~48 launches per
(tile×8 frames).

### 2.2 Kernel design (route (a): RawKernel + NVRTC, drizzle.py template)

```
Phase A "gather+moments"  grid = (⌈Wout/32⌉, ⌈Hout/8⌉)   block = (32, 8)   (one thread per output px)
  regs: s, c, sq, cq (float64 Neumaier pairs), cnt (uint)
  for f in 0..B-1:                                  # batch resident in VRAM (B ≤ recommended_batch_size)
      u = a_f·x + b_f·y + tx_f ;  v = c_f·x + d_f·y + ty_f   # per-frame 6-param affine (backward map)
      # Keys a=−0.75 taps: i0=⌊u⌋−1, t=u−⌊u⌋, wu[0..3]; same for v → wv[0..3]
      for ch in 0..2:                               # source layout (Hs, Ws, 3) interleaved → float3 loads
          num = Σ_{j,i} wu_i·wv_j·(m_ij ? val_ij : 0) ;  den = Σ wu_i·wv_j·m_ij   # 16 taps, mask inline
          val = den > 0 ? num/den : NaN
      if isfinite(val) && inbounds(u,v): Neumaier-accumulate val; cnt++
  write (s, c, sq, cq, cnt) to the accumulator tile   # float64, never leaves device
Phase B "clip+final" (sigma-clip/winsorized/opt_wmean only): same grid; re-gather the SAME
  resident frames, winsorize/clip against Phase-A μ/σ per pixel, Neumaier-accumulate
  survivors, write mean + reject count. For `mean`: single phase. For `median`: gather B
  values into a per-thread smem column (16×16×32×4 B = 32 KB) + bitonic-32 (G4).
```

- **smem use:** per-frame affine params staged once per block (6×B floats ≈ 192 B, warp 0
  loads → smem or `__constant__`); per-thread 16-tap values reused across all 3 channels in
  registers. No output-tile smem staging needed — it is a pure gather.
- **Coalescing:** consecutive x in a warp → consecutive u → tap columns overlap by 3/4;
  each tap row reads ~35 consecutive floats — near-perfect L2/texture locality; the
  *effective* DRAM traffic per frame-tile collapses to ≈ 1× the source bytes (each texel
  read once, reused by ~4 neighbouring output pixels).
- **Inline reject:** Phase-A moments are exactly the current `_winsorized_sigma_stack`
  pass-1 (`backends.py:99-296`); Phase-B is pass-2 — same math, second gather instead of a
  second stored pass. Reject-check cost is absorbed into the gather (no separate reject map
  pass). `reject_saturated` can join later (fused branch currently excludes it,
  `fits_stack.py:5248`).
- **Precision:** float64 Neumaier compensation `t = s+x; c += (|s|≥|x|) ? (s−t)+x : (x−t)+s;
  s = t; final s+c` — the digest 11 §6 contract, float64 `atomicAdd` precedent in
  `stacking/drizzle.py`. Batch-pin `ASTROSTACK_CUDA_BATCH` for summation-order reproducibility.
- **Plumb-in:** new `CudaBackend.fused_warp_combine(...)` called from the fused branch
  `fits_stack.py:5244-5399` (replacing `fused_grbg_batch` + downstream TilePipeline for that
  branch); per-frame virtual dither (`fits_stack.py:5362-5384`) composes into tx,ty unchanged;
  CPU `cv2.remap` + combiner stays as the explicit fallback (no-silent-fallback rule).

### 2.3 Expected gain and why 2–4×

Traffic model: combine phase is bandwidth-bound at ~384 GB/s effective; removing
per-frame D2H+H2D of warped tiles and 6-12 interp launches leaves 1 gather pass (≈1× source
bytes) + tiny accumulator writes. Prior estimates (digest 05 R3, 29 §3-iii): canary combine
18.5 s → **5–9 s (2–4×)**; 825-frame tile loop ≈395 → **130–200 s**. It also frees VRAM (no
B×H×W×3 warped intermediate) → headroom for batch ≥8 at 2048 px tiles.

### 2.4 H2-1 resolved by construction

The kernel *is* the interpolation contract: explicit Keys a=−0.75 taps = cv2.INTER_CUBIC
semantics = the CPU reference (C3). The historical order=1 bilinear divergence and the
current B-spline-vs-Keys mismatch (C4, §0 [M]) both disappear — there is exactly one warp
kernel in the fused path, and parity is testable tap-by-tap.

---

## 3. SIMPLIFICATION ANALYSIS — Seestar (EQMODE=1, translation-dominated, ±60 px, no rotation)

Premise: EQ tracking ⇒ residual differential tracking error is translation ±60 px; no field
rotation; fixed optics ⇒ scale = 1 exactly; AI denoise suppresses faint stars (13 §6).
**The out-of-core CLI path already does not use triangles** — it is FFT-PC translation-only
(`fits_stack.py:2381-2395`). The triangle machinery lives in the in-memory/GUI path. So the
question is what the *unified* registration ladder needs:

**Recommended simplification — "PC coarse + direct-affine verification"** (replaces
per-frame triangle+RANSAC in the star path):

1. Coarse offset from the batched FFT PC path (exists, 0.034 s CPU / batched GPU, parity
   0.0001 px — `gpu/registration_gpu.py`).
2. Detect stars once per frame (existing `detect_stars`); match to reference stars by
   **KD-tree proximity within r = 2–3 px of predicted positions** (O(n log n)) instead of
   building/matching triangles. Validity: rotation θ displaces a star at radius ρ by ρ·θ;
   EQ-mode θ ≤ 0.1° keeps even corner stars (ρ ≈ 1100 px) within 2 px. Guard: if the failed
   star attempt or session metadata suggests θ > 0.5°, restrict matching to the central 50%
   radius or fall through to triangles (blind case = plate solving's job, which already has
   its own hash).
3. Robust fit on pairs: same RANSAC machinery, similarity (s=2) or affine (s=3) model,
   exact closed-form sample solve, unique-pair inlier gate, 2σ→1σ outlier loop — **unchanged,
   this is the trusted part**.
4. Triangle construction/matching is demoted to: (a) blind/no-prior frames, (b) plate solve.

**Complexity cut per frame pair [T]:**

| Stage | Full triangle+RANSAC (current) | Hash triangles (13 §9.2) | Direct affine after PC coarse |
|---|---|---|---|
| Build | C(30,3) = 4060, cap 200 | 4060 | — |
| Match | 200×200 = 4×10⁴ | O(200·9) ≈ 1.8×10³ | KD-tree queries ≈ n log n ≈ 7×10² (n=100) |
| Hypotheses | 500 iters × lstsq² ≈ 15–30 ms Python | same | 500 iters × 40-flop closed form < 1 ms (Numba) |
| Stars used | 30 | 30 | **all n (faint stars included)** |
| Total (Python) | ~20–40 ms | ~10–20 ms | **~1–3 ms** |

**LÕI (must remain exact):**
1. **Warp interpolation contract** — one kernel (Keys a=−0.75), tap-exact parity (§2.4);
   retire the 4-contract coexistence of §0.
2. **Outlier rejection + inlier gating** — unique-pair counting, min_inliers floor,
   support tiebreak, plausibility gates (`pipeline.py:236-237, 261-335`): these are the
   documented defense against the aliased-field wrong-affine failure (in-code notes,
   rotation-gate regression).
3. **Float64 accumulation** (digest 11 §6) and **sign conventions** — `source_map` is the
   backward output→input map, exactly one negation end-to-end (`pipeline.py:434-448`;
   superpixel ×2 scaling `fits_stack.py:2382-2390`; card 28 §7.9).

**GHÉP (safe to approximate):**
1. Initial offset — downsampled FFT coarse (already GHÉP, already measured).
2. Correspondence search — proximity instead of invariants (above, guarded by θ).
3. RANSAC budget — adaptive early stop vs fixed 500; closed-form sample solve.
4. Inlier heuristics — min_inliers floors (4/6) and confidence ≥ 0.3 band stay heuristics;
   calibrate on F50 only.
5. FWHM/eccentricity gates for star quality (13 §1.3) — heuristics, tune on real data.

---

## 4. GPU plan + parity gates

| Step | Content | Gate |
|---|---|---|
| G-done | Batched FFT coarse: `phase_translation_batch` + hierarchical correlate (`gpu/registration_gpu.py:96-132, 575+`), 0.157 s/frame incl. read+prep, CPU parity 0.0001 px (`PHASE5_GPU_HIER_PARITY.md`) | existing |
| G1 | **Fused warp+combine kernel** (§2): RawKernel/NVRTC, startup pre-warm in the probe (`gpu/__init__.py` pattern), CPU fallback kept | `tests/test_fused_warp_parity.py`: vs `cv2.remap(INTER_CUBIC)` ≤ 1e-5 relative on a subpixel dither grid (0, 0.25, 0.5, 0.75)²; NaN/oob map identical; reject decisions identical; `ASTROSTACK_CUDA_BATCH` pinned; NVRTC compile in CI |
| G2 | Kernel tap unit test: Keys a=−0.75 golden taps {−3/32, 19/32, 19/32, −3/32} at t=0.5 [M]; Lanczos-4 golden 8-tap row | exact constants in test |
| E3 | Synthetic truth: star path < 0.05 px, PC path < 0.2 px (`tests/test_firststep_registration.py::test_g1_registration_truth_under_005px`, fixture `tests/synth/frames.py` SHIFT_PAD=72 ≥ 60 px drift) | plan v5 §2.3 |
| E13 | GPU parity across steps ≤ 1e-5 (extend `tests/test_firststep_gpu_registration.py::test_gpu_registration_estimates_match_cpu_within_005px` to the fused path) | 22_validation_standards |
| F50 | Real parity: PC baseline 0.0001 px exists; add fused-vs-current warped-tile checksum + final-stack checksum on F50 | regression guard |
| Ladder | Degrade-ladder insertion at `registration/pipeline.py:251-257` (star fail → PC) and `:332-335` (plausibility fail → PC), per card 28 §10: star → WCS → PC-translation → reject-with-reason | card 28 tests |

---

## 5. Open questions

| # | Question | Evidence needed |
|---|---|---|
| Q34-1 | Does the fused kernel also absorb `reject_saturated` (currently excluded from the fused branch, `fits_stack.py:5248`)? | extend Phase-A/B with a saturation mask arg; parity on M45-like frames |
| Q34-2 | Keys a=−0.75 vs a=−0.5 for the *unified* contract: cv2 parity says −0.75, but the in-memory GUI path uses Lanczos-4 — unify GUI to Keys too, or keep two documented contracts? | A/B on F50 + canary (star elongation, FWHM of stacked stars) |
| Q34-3 | Median combiner in the fused kernel (smem 32 KB/block) vs keeping median on the existing device sort path | bench at B=8, 2048² tile |
| Q34-4 | Direct-affine proximity matching: confirm EQ-mode rotation bound from real Seestar sessions (max inter-frame θ) | measure θ distribution on F50/M45/NGC7293 star matches |

## 6. Sources

Repo: `src/astrostack/registration/star_alignment.py`, `registration/pipeline.py`,
`fits_stack.py` (warp paths 2698-2794, 3023-3040; fused batch 5244-5399; estimator 2370-2395),
`backends.py` (`remap_rgb` 834-884, `fused_grbg_batch` 886-1091),
`gpu/registration_gpu.py`, `stacking/drizzle.py`. Digests 13, 28, 06, 07, 05, 29.
Measurements [M]: interpolation tap probe (this machine, 2026-11-07, code inline in §0).
