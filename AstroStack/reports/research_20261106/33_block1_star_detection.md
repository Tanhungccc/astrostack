# 33 — BLOCK 1 Deep-Dive: Star Detection & Centroiding (redefined: one detector, three consumers)

Date: 2026-11-07 · Scope: implementable core spec + simplification ("đơn giản hóa tăng tốc")
analysis for the detection/centroiding block. Reads first: `13_registration_astrometry.md`
§1 (**extends, does not restate** — the cascade/centroid comparison tables live there),
`38_red_team_3blocks.md` §1.2/§3 trap 1 (**detection is redefined**: registration matches +
recovery + rejection-protection), `16_seestar_data_reality.md`, `22_validation_standards.md`
§1.3/§2.1, `04_methods_papers.md` §9, `06_dss_algorithms.md` §1.2, `07_astap_algorithms.md`
(HFD), `29_cuda_cpp_research.md` candidate (iv), `34_block2_registration.md` (sibling format).

Provenance: all `file:line` verified against `src/astrostack/` today. **[M]** = measured on
this repo/machine (cite), **[T]** = derived, **[D]** = digest-cited (external source verified
in the cited digest).

---

## 0. Verdict + code map

The block is **already three subsystems in three files**; the task is to make them one
shared infrastructure with one star-list type, then cheapen the hot path:

| Subsystem | Entry | Algorithm | Consumer |
|---|---|---|---|
| Registration detector | `registration/star_alignment.py:47-181` `detect_stars` | Gaussian σ=2 smooth → `med + k·1.4826·MAD` threshold → `maximum_filter(min_separation)` local max → hot-pixel trap → fixed 13×13 windowed COM | triangle matching (Block 2), GUI pipeline |
| Faint/recovery detector | `star_recovery.py:353-549` (`_select_candidates`, `_detect_star_candidates`, `_detect_star_candidates_psf_fdr`) + `faint_detection.py` (mesh bg, PSF-matched z, BH-FDR) | local-z or PSF-matched significance + compact/elong/transient gates + cross-frame consistency & temporal gates + shared-field Moffat fit | recovery (`recover_suppressed_stars`), rejection masks |
| QA detector (GHÉP) | `quality/star_detection.py:45` `detect_stars_log` | LoG `−∇²(G∗img)` + MAD-of-LoG threshold + connected-component COM | optics QA (FWHM/tilt), not in the hot path |
| Toy extractors (GHÉP, unused in prod) | `detection/source_extraction.py` | global σ threshold + `label`, noisechisel/max-tree variants | none in the pipeline today |

The GPU fast path exists only in `detect_stars` for ≥8 MB frames (`star_alignment.py:83-108`,
cupyx gaussian/maximum filters + robust median/MAD on device, coordinates back to host).
`gpu/registration_gpu.py` has no detection kernel — only batched PC prep (`:117-126`).

**Simplification verdict (§3 in full):** the LÕI core for Seestar is exactly the current
`detect_stars` recipe (MAD threshold + local max + fixed-window COM + hot/saturation guards)
run on a **2×-decimated pre-filtered image** for candidate short-listing, with full-res
centroiding only for survivors, plus the existing recovery gates. Mesh/SExtractor machinery, LoG,
connected components, DSS 8-direction, ASTAP cascade are all GHÉP — kept as opt-in, not
defaults.

---

## 1. Sub-algorithm stack with exact math

### 1.1 Adaptive thresholding

**Global robust (current default, LÕI).** Smooth first (σ=2 px, `star_alignment.py:113`,
GPU `:89`), then

```
thr = med(smoothed) + k · σ_rob,   σ_rob = 1.4826 · MAD(smoothed)   (:119-123)
```

MAD survives the star field itself: with ~800 peaks >12σ in an M45 frame [D16], mean/std is
inflated by the stars and noise peaks leak in — the comment at `:115-118` records exactly
this failure. Fall back to plain std when MAD = 0 (`:121-122`, same guard in
`quality/star_detection.py:79-81`). Seestar anchors [D16]: bg median 1141–1353 stable (LP
set std 68–113); k=5 → thr ≈ med + 340–565 ADU — well below the 33522–65535 intact-star
peaks, and above the ~1.5k noise peaks.

**Mesh MAD vs global z (SExtractor, GHÉP).** `faint_detection.mesh_background`
(`:110-162`): box×box cells → per-cell kappa-sigma clip (kappa 3.0, MAD-scaled, ≤10 iters,
`:55-64`) → SExtractor mode estimator `2.5·med − 1.5·mean` with skew fallback to median when
`|mean−med|/std ≥ 0.3` (`:34, :70-75`) → ≥8 survivors per cell (`:37`) → NaN-aware 3×3
median filter of the **mesh map** (`:79-94`) → nearest-fill → bicubic `map_coordinates`
(`:154-161`). Detection is then per-pixel `> bg + k·σ_local`. Use when gradients are real;
after B1 calibration + B4 ramp exclusion the Seestar field is flat enough that global MAD is
statistically equivalent for the bright consumer (see §3.2).

**ASTAP retry cascade** [D13 §1.1, D07]: pass k around `6·noise`, retries at 4, 30, per-tile
5.5/2.2, SNR gate 10→7, HFD ≤ 30, dedup disk 3·HFD. Port value: only when a frame's star
count collapses. With recovery already owning faintness, our ladder (13 §9.1: k → k/2 →
k/4 → max(2, k·0.16)) is sufficient and cheaper — retry only on the *count*, not the mesh.

### 1.2 Candidates: local maxima vs connected components

- **Local maxima + separation** (LÕI): `maximum_filter(size=int(min_separation)) ==
  smoothed` (`star_alignment.py:126`; recovery `_LOCAL_MAX_SIZE = 5`, `star_recovery.py:167`)
  then brightest-first greedy thinning to `min_sep = 6 px`, cap 2000/plane
  (`star_recovery.py:169-171`, `_select_candidates:383-400`). O(N) with the filter; one
  candidate per resolution element by construction.
- **Connected components** (`scipy.ndimage.label`): `quality/star_detection.py:87-110`
  (bincount-vectorized COM per label) and `detection/source_extraction.py:19-21`. Necessary
  only when a source spans many pixels at low contrast (nebula blobs) or for deblending
  (SExtractor watershed, `DEBLEND_NTHRESH ≈ 32` [D04 §9]). For point sources at Seestar
  sampling it is strictly more work for the same answer, plus a merge policy problem the
  local-max design doesn't have.

### 1.3 Centroiding

**Windowed COM (current, LÕI).** Fixed 13×13 window (radius 6 ≈ 1.5×FWHM at FWHM 4, and
≈ 2.5×FWHM at Seestar FWHM 2.4) around the **integer** peak, background-subtracted with the
global median, positive-clipped (`star_alignment.py:147-172`). Two measured contracts:

- **The window must stay fixed.** Re-centering it on the running estimate oscillates between
  two truncations → observed **0.17 px stuck bias** (`:148-156` docstring). Do not "fix".
- **Truncation bias** for a symmetric Gaussian falls off as exp(−r²/2σ²)·(r/σ): radius 6,
  σ_psf ≈ 1.0 (FWHM 2.4) → < 10⁻⁸ of the flux lost; even σ 2.6 (FWHM 6) loses < 0.3% of the
  positive-clipped weight → **< 0.01 px bias** (matches `:156`). Positive clipping (zeroing
  negative bg) is what keeps noise from biasing asymmetrically; it costs a small inward bias
  at very low SNR only.

**Parabolic / DFT-resampled peak polish (special case).** `cfa.py:238-268 _refine_peak`
resamples the row/column through a correlation peak by DFT at `order`=256 points/px
(`_resample_1d:270-276`) and polishes with a 3-point parabola on the fine grid — motivated
by finding A5: a 3-point parabola on the integer grid under-estimates a broad lobe shift by
**up to 35% of a pixel**. This is the PC-path centroid; do not use it for star centroids
(the lobe argument doesn't apply to a sampled PSF), but it is the reason Block 2's
translation truth gate (<0.05 px [D22 §1.3]) is reachable without stars.

**Gaussian centroid — closed form vs LSQ.** For a Gaussian PSF the ML centroid is the LSQ
fit of `A·exp(−((x−x0)²+(y−y0)²)/2σ²) + B` on 5×5–13×13 [D13 §1.2: 0.01–0.05 px at SNR 100].
Closed form from 3 samples on the row/column (log-parabola `δ = (ln f₋ − ln f₊) /
(2(ln f₋ − 2ln f₀ + ln f₊))`) degrades to 0.05–0.2 px under noise [D13]. Since our windowed
COM already reaches 0.02–0.1 px at SNR 50–20, the LSQ Gaussian is the **upgrade for the
top-N registration set only** (the ~30 stars that build triangles), not the default.

**Moffat fit (recovery path).** Isotropic Moffat `A·(1+r²/α²)^(−β)`, β init 2.5
(`star_recovery.py:178 _PSF_BETA`), fitted once on the shared excess field via
`_fit_star_geometry` (`star_removal.py` curve_fit) with Gaussian-from-moments fallback when
degenerate (`star_recovery.py:784-838`, incl. the pencil-fit guard at `:807-832`), width
clamped compact by solving `1 − (1+16/α²)^(1−β) ≥ _R4_FRACTION_MIN = 0.65` (`:250-274`,
`_ALPHA_FLOOR = 0.3`, `_SIGMA_RANGE = (0.3, 2.5)`). **FWHM formula:**
`FWHM = 2α·√(2^(1/β) − 1)` [D04 §9]; DSS uses the equivalent `FWHM = meanRadius × 2.35/1.5`
[D06 §1.2]. Recovery blend amplitude uses `A = max(A_lsq, F/V)` — the aperture-flux fix
0.43→0.91 [D38 §1.2].

**Sub-pixel limits at Seestar undersampling.** FWHM 2–2.5 px [D38 §1.5] → pixel-phase bias
is the floor: a windowed COM of an undersampled PSF oscillates with subpixel phase
~0.05–0.15 px [D13 §1.2], and LSQ fitting does not remove the phase response (it removes
model mismatch, not sampling). Photon limit `σ_c ≈ σ_psf/SNR_eff, SNR_eff = S/√(S+n·σ_bg²)`
[D13]: SNR 50 → ~0.03–0.06 px (fit), SNR 20 → 0.08–0.15 px. **Design number: 0.02–0.05 px
for the top-N registration set; accept ~0.05–0.10 px typical on Seestar frames** — which is
exactly what the Block 2 truth gate (<0.05 px, measured max 0.0287 [D22 §1.3]) was verified
against. Anything below 0.02 px on FWHM 2.4 px data is not achievable without ePSF + dither
[D04 §9], and Seestar has neither.

### 1.4 HFD with annulus-MAD background [D07]

`HFD = 2·Σ(v·r)/Σv` (Miyashita), clamp ≥ 0.8 px; background from a **14 px annulus (width
3)** MAD, not a global median — survives nebular gradient per-star; sub-pixel centroid
inside; gates `hfd ∈ [hfd_min, 30]`, `snr > snr_min`; dedup disk `3·HFD`; ASTAP zero-point
photometry additionally requires unsaturated 9-neighbour `< datamax − 1000` and
`flux_7 = 7·√π·median(HFD·σ_bg)` with aperture correction `1−exp(−0.5·(apert·2.3548)²)`.
Value here: HFD is the *robust FWHM estimator for our quality telemetry* (quality =
`nrstars/sqr(hfd·binning)` is the frame-weight knob [D07]) — cheap, ~20 lines, no fit.

### 1.5 DSS 8-direction peak test + circularity [D06 §1.2]

Exact rules, at every pixel ≥ threshold: (1) 8-direction test out to ±25 px: reject if any
neighbor is >5% brighter **or ≥2 neighbors just brighter** (plateau rejection);
(2) each direction must find 2 pixels darker than 25% of center-above-bg; 2nd-darker
distance = that direction's radius; max radius > 2 px; (3) hot-pixel trap: ≥7/8 neighbors
darker than center−bg and ≥4 much darker (<60%); (4) roundness: all 8 radii within
`deltaRadius ∈ {0..3}` (orthogonals and diagonals checked separately), diameter-ratio ≤ 1.5
when max radius ≤ 10; (5) dedup at distance < (r1+r2)·2.35/1.5. Derived metrics:
per-row/column COM; `circularity = (I−bg)/(0.1 + maxDeltaRadii)` (perfect circle → ×10
weight); FWHM from profile RMS. Port decision: the **circularity score** is the one piece
worth grafting (frame quality independent of star count, [D06 §3 item 1]); the 8-direction
walk is a CPU-era substitute for what `maximum_filter` + elongation already do
vectorized on GPU — reject the loop itself.

---

## 2. Seestar reality (one detector, three consumers)

**Firmware AI suppression** [D38 §1.2, D16]: a given star is intact in ~**13% of frames**
(5/40 measured; master max 1437 vs raw 33522). Detection therefore cannot be "find stars"
— it must serve:

| Consumer | Need | Owner today | Gate |
|---|---|---|---|
| 1. Registration matches | top ~30–100 bright, isolated, sub-0.1 px centroids | `detect_stars` | separation 10 px, top-100 cap (`star_alignment.py:52, 180-181`) |
| 2. Recovery evidence | transient excess candidates verified in ≥2 frames with temporal spread | `star_recovery.py` | consistency `cross_frame_min = 2` (`:210`), per-frame z ≥ 6 + elong ≥ 0.4 on 9×9 patch (`:207-209`, `_frame_patch_evidence:668-725`), spread ≥ 5% of frames + median gap ≥ 2 kills satellites (`:226-232`, `_filter_candidates_by_consistency:726-783`) |
| 3. Rejection protection | star masks the σ-clip must not eat (v8 disaster) | recovery candidates + blend patches | mask = dilated Moffat patches; sentinel observes [D38 §1.4] |

**Saturation exclusion (65535).** M45 has 212–667 clipped pixels/frame [D16];
`fits_stack.py` already carries exact `integer_saturation_limit` masks and **protects**
saturated pixels from rejection (`fits_stack.py:2217-2234`, `:2327-2348` — they are signal,
not defects). Detection must do the symmetric job: exclude saturated sources from the
*registration* list (flat-top centroids poison the affine — [D13 §6]); anchor: peak within
2×HFD of a 65535 pixel → drop (ASTAP uses datamax−1000 [D07]). Whole-frame ramp frames
(median 28311) degenerate detection by construction — they are B4's auto-exclusion problem,
not the detector's [D38 §1.1].

**Hot-pixel confusion rules.** Two regimes:
- *Registration path:* ≥4/9 neighbors above half peak (`star_alignment.py:136-145`) — a hot
  pixel is 1 px.
- *Recovery path:* transient-fraction gate is the real classifier — hot pixels are bright in
  ~every frame (`frac → 1.0 > max_frac = 0.7`), stars in ~0.13 (window `min_frac = 0.02 <
  frac < 0.7`, `:937-939, :1042-1050`); single-frame CR fails the diff0 z gate; satellite
  streaks fail per-frame elongation (median-gap gate kills consecutive clusters).

---

## 3. SIMPLIFICATION — "đơn giản hóa tăng tốc"

### 3.1 The cascade

```
full frame F (3840×2160, float32, calibrated, CFA GRBG)
1. prefilter:  2×2 box (mean) → G' (1920×1080)        [anti-alias, NOT strided decimation]
2. detect:     thr = med(G') + k·1.4826·MAD(G');  maximum_filter(size=sep/2) == G'
               hot trap (≥4/4 neighbors > half peak — 2×2 window); saturation exclude
3. survivors S (expect ~10², not 8.3×10⁶ pixels)
4. centroid:   for s ∈ S: windowed COM r=6 on FULL-RES luminance (fixed window rule §1.3)
5. shape:      HFD (§1.4) + elongation; keep FWHM ∈ [0.8, 30] px, roundness ≥ 0.4
6. top-N:      sort by flux, cap 100 (registration) / hand off all to recovery gates
```

Why safe at Seestar sampling: stars are FWHM 2–2.5 px **at full res** → FWHM 1–1.25 px after
2× box decimation; the box filter is the matched pre-filter (mean of the 4 CFA samples under
a super-pixel = exactly the `cfa-split` green/shared plane `star_recovery.py:88-116` already
builds). Matched-filter SNR gain scales as √(footprint): 2× decimation costs ~½ the SNR
gain (−~1.1σ_z factor on the PSF-matched significance, `faint_detection.py:176-182`), so
faint candidates at full-res SNR 10–20 detect at SNR 5–10 — irrelevant for consumer 1
(bright), covered for consumer 2 by the cross-frame consistency machinery (which is itself
the thing that makes faintness safe). **Centroid precision is untouched** because step 4
runs at full res; only *detection* tolerates the decimation.

### 3.2 Sufficiency: MAD + local-max + windowed COM vs full SExtractor mesh

- Gradients: post-B1/B4 the Seestar sky is flat (LP set medians 1135–1214 across 825 frames
  [D16]); the dawn ramp that would break a global MAD is **excluded upstream by B4**
  (auto-exclusion, adjudicated must-fix [D38 §1.1]) — so the mesh's main job disappears.
  Keep `mesh_background` for `psf_fdr` recovery mode only (opt-in, already shipped).
- Deblending: Seestar star density ~810 peaks/12σ on 8.3 Mpx → nearest-neighbor conflicts
  are rare at min_sep 6–10 px; the greedy thinning is the deblender. SExtractor watershed
  buys nothing at this density.
- FDR: BH-FDR (`faint_detection.py:197-235`) is for the *faint* family where multiplicity
  dominates; the bright consumer's k=5 MAD threshold has false-positive rate ~10⁻⁶/px by
  tail bounds, and any survivor that survives is verified by 3 consumers anyway.

### 3.3 Per-stage cost table (3840×2160 float32, per frame)

| Stage | Current full-res | Decimated cascade [T] | Note |
|---|---|---|---|
| Gaussian smooth σ=2 | scipy ≈ 0.3–0.6 s; cupyx ≈ 5–15 ms [M class: cosmetic 4K full-frame filter numpy 1.955 s → GPU 0.0565 s, D05] | 4× less: ≈ 0.08–0.15 s CPU; 1–4 ms GPU | box(2×2)+smaller frame |
| Global median+MAD | sort on 8.3 Mpx ≈ 0.1–0.2 s CPU [T] | 4× less; GPU nanmedian path exists (`gpu/registration_gpu.py:207-234`) | once, not per tile |
| maximum_filter | ≈ 0.1–0.3 s CPU, cupyx ≈ 5–10 ms [T] | 4× less | size 5–10 |
| Candidate thinning | O(peaks), peaks ≈ 8×10² [D16] | unchanged | trivial |
| Windowed COM ×100 | 13×13 × 100 = 1.7×10⁴ px ≈ < 1 ms [T] | unchanged (full-res, survivors only) | already cheap |
| HFD + elongation ×100 | annulus + 13×13 moments ≈ < 5 ms [T] | unchanged | new, cheap |
| **Total detection** | ≈ 0.5–1.1 s CPU / 15–30 ms GPU [T] | **≈ 0.2–0.4 s CPU / 4–10 ms GPU** | vs PC 1.0 s/frame [D38 §1.3] |

Context: current per-frame pipeline is dominated by I/O (~100 MB/frame prepared) and PC;
detection today is not the bottleneck, but the decimated cascade is what makes a **fused
GPU detect** pay off (§4) and what keeps the 825-frame recovery passes from re-paying
full-res filter costs per plane.

### 3.4 LÕI vs GHÉP

| Piece | Tag | Rationale |
|---|---|---|
| MAD threshold + local-max + separation thinning + fixed-window COM | **LÕI** | the transformation all three consumers consume; measured gates hang on it |
| Hot-pixel trap (≥4/9 half-peak), saturation 65535 exclusion, FWHM/roundness gates | **LÕI** | correctness guards (§2) |
| Cross-frame consistency ≥2 + temporal gates | **LÕI** (recovery) | productionized; the anti-star-less guarantee [D38 §3 trap 1] |
| 2× decimated detect → full-res centroid cascade | **LÕI** (new, §3.1) | the speedup itself |
| SExtractor mesh + PSF-matched z + BH-FDR | GHÉP | opt-in `psf_fdr` only |
| LoG detector, connected components, mtobjects/noisechisel | GHÉP (QA / unused) | keep out of hot path |
| ASTAP retry cascade, DSS 8-direction walk | GHÉP | ladder only on star-count collapse; circularity score may be grafted [D06 §3] |
| Batched GPU PSF Gauss-Newton | GHÉP | §4; only when PSF fitting enters the per-frame loop [D29] |

---

## 4. GPU plan

1. **Fused threshold+local-max RawKernel** (route (a) per [D29/D32]: NVRTC, drizzle
   precedent): one pass computes box-prefilter (or reads the pre-decimated plane), MAD needs
   a median — use the existing fixed sorting-network median (`gpu/registration_gpu.py:207-234`)
   on a strided subsample for the threshold, then a RawKernel emitting candidate (y,x) via
   atomicAppend to a compact list. Target: detect ≈ **1–3 ms/frame** vs 15–30 ms cupyx
   two-pass [T]. Gate: candidate set identical to the CPU decimated path (set-equality
   within the same floating-point threshold — bit-identical floats, so set must be exactly
   equal; ties broken by (y,x) order in both).
2. **Batched centroid**: gather N×13×13 patches (N ≤ 2000) into one buffer, COM as two
   weighted reductions on axis (−1,−2) — pure CuPy, no custom kernel. < 1 ms for N=1000 [T].
   Parity: COM vs numpy loop ≤ 1e-6 px.
3. **Batched PSF Gauss-Newton** [D29 (iv)]: one block per star, 17×17 (or 25×25) patch in
   smem, analytic Jacobian, 5 params (A, x0, y0, α, β), 10–20 line-search iters, hundreds of
   stars in one launch — **10–30× vs per-star `curve_fit`** [T, D29]. Keep the
   Gaussian-moments fallback and the compact clamp (`star_recovery.py:250-274`) as the
   degenerate exit. Parity gate (verbatim from D29): 100 synthetic Moffats — centroid
   ≤ 0.01 px, flux ≤ 1% vs `curve_fit`.
4. **Expected multipliers** [T]: detection stage 3–5× (fused+decimated vs today's cupyx
   path), ×4 of which comes from decimation; recovery second-pass fit 10–30× when in-loop.
   Wall-clock impact is honest only if detection/fitting sits inside the per-frame loop —
   today it does not [D29 (iv) priority LOW-MED]; do (1) when Block 2 makes per-frame star
   matching the default ladder rung.

---

## 5. Interfaces

### 5.1 Pure signatures (xp-compatible — arrays in, arrays out, no I/O)

```python
def detect_candidates(img: xp.ndarray, *, sigma_smooth: float = 1.0,  # post-decimation σ
                      k_mad: float = 5.0, min_separation: int = 5,
                      sat_level: float | None = None,      # 65535 for Seestar 16-bit
                      hot_trap: bool = True) -> xp.ndarray  # int32 (N,2) y,x, brightest-last
def centroid_windowed(img: xp.ndarray, cands: xp.ndarray, *, radius: int = 6,
                      bg: float | None = None) -> tuple[xp.ndarray, xp.ndarray, xp.ndarray]
    # (x, y, peak) full-res, FIXED windows, edge-clamped (skip + flag edge candidates)
def star_shape_metrics(img: xp.ndarray, xy: xp.ndarray) -> StarTable
    # hfd, fwhm_hfd, elong, roundness/circularity, flux (annulus-MAD background)
def fit_psf_batch(patches: xp.ndarray, init: dict) -> StarTable  # §4.3, GHÉP
```

### 5.2 Star-list dataclass (one type for all three consumers)

```python
@dataclass(frozen=True)
class StarRecord:
    x: float; y: float            # full-res pixels (WCS-free)
    flux: float                   # aperture/HFD flux, annulus-bg subtracted
    peak: float                   # smoothed peak above bg
    fwhm: float                   # from HFD (§1.4); NaN when unmeasurable
    roundness: float              # 1 − eccentricity, or DSS circularity
    quality: float                # SNR_eff or recovery transient frac
    saturated: bool               # within 2×HFD of sat_level
    hot_suspect: bool             # failed neighbor test but passed others
    frames_seen: int = 1          # recovery consistency count (consumer 2)
    frame_idx: tuple[int, ...] = ()  # verifying frames (temporal gates)

@dataclass(frozen=True)
class StarTable:
    records: tuple[StarRecord, ...]
    frame_meta: dict              # n_candidates, threshold, mad, sat_count, method
```

### 5.3 Test plan (golden synthetic + canary cross-check)

- **Golden synthetic** (extends [D22 §2.1] star tier fixture): inject stars at
  5/10/20/100σ × phases {0.0, 0.25, 0.5} px × FWHM {2.0, 2.4, 4.0} on calibrated-noise
  backgrounds; assert detection 20/20 ≤ 1 px from truth, **zero phantoms in clean fields**,
  flux ratio → 1.0 ± 5%; windowed-COM pixel-phase bias envelope measured and pinned (expect
  ≤ 0.10 px at FWHM 2.0, ≤ 0.05 px at 4.0) — the envelope *is* the regression gate.
- **Canary cross-check** ([D22 §1.3] canary 30-frame, measured mean flux 1.0113): detection
  counts and centroids on canary frames must be stable across the decimated cascade
  (candidate set ≥ 98% of full-res set; centroid diff ≤ 0.02 px per star — survivors are
  centroided at full res so only the *set* may differ).
- **Consumer hooks**: (a) registration — reuse E-gates [D22 §1.3] truth < 0.05 px, F50
  parity; (b) recovery — `tests/test_star_recovery.py`,
  `test_firststep_star_recovery.py`, temporal-gate fixtures (STAR_RECOVERY_TEMPORAL_GATES
  [D22 sources]); (c) rejection protection — the dilated-mask sentinel P75 non-dilution
  check [D22 §1.5].
- **E19 hook**: E19 is not enumerated in BUILD_PLAN v4 [D22 §5]; treat it as this block's
  gate slot — define it as the §5.3 golden fixture verdicts (detect/centroid/phantom) so
  P2's acceptance covers Block 1 explicitly.

## 6. Anchors (code, exact)

`star_alignment.py:47-181` (detector) · `:83-108` (GPU path) · `:119-123` (threshold) ·
`:126` (max filter) · `:136-145` (hot trap) · `:147-172` (fixed-window COM, 0.17 px bias
note) · `star_recovery.py:167-244` (gate constants) · `:250-274` (compact clamp) ·
`:286-301` (local noise ring-MAD 15×15) · `:301-352` (compactness/elongation) ·
`:353-404` (`_select_candidates`) · `:431-459` (`_zmf_planes`) · `:490+` (psf_fdr) ·
`:668-725` (`_frame_patch_evidence` vectorized 9×9) · `:726-783` (consistency+temporal) ·
`:784-838` (shared Moffat fit) · `:930+` (recover entry, floor med+8·MAD `:1042-1050`) ·
`faint_detection.py:110-162` (mesh) · `:165-194` (z_mf, σ√π gain) · `:197-235` (BH-FDR) ·
`cfa.py:238-276` (`_refine_peak`, A5 35% note) · `quality/star_detection.py:45-110` (LoG) ·
`gpu/registration_gpu.py:117-126, 207-234` (batched prep, sorting-network median) ·
`fits_stack.py:2217-2234, 2327-2348` (saturation protection) · `detection/source_extraction.py`
(toys). Constants: `_LOCAL_MAX_SIZE=5, _MIN_STAR_SEPARATION=6.0, _MAX_STARS_PER_PLANE=2000,
_PATCH_HALF=8, _PSF_BETA=2.5, _R4_FRACTION_MIN=0.65, _ALPHA_FLOOR=0.3, _SIGMA_RANGE=(0.3,2.5),
_CROSS_FRAME_MIN=2, _Z_MIN_DEFAULT=4.0, _COMPACT_MIN_DEFAULT=0.40, _ELONG_MIN_DEFAULT=0.30,
_MIN_SPREAD_FRAC=0.05, _MIN_MEDIAN_GAP=2, _FDR_Q_DEFAULT=0.05, _BG_BOX_DEFAULT=64,
_PATCH_HALF_CONSISTENCY=4, _PER_FRAME_Z_MIN=6.0, _PER_FRAME_ELONG_MIN=0.4`.
