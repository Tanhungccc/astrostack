# AstroStack — Registration & Astrometry Deep-Dive (digest 13)

Date: 2026-11-06. Scope: deep-research spec for the registration stage — star
detection/centroiding, triangle/quad matching, RANSAC/robust fitting, subpixel
phase correlation, plate solving & WCS, Seestar-specific degradation. Deliverable:
a concrete decision tree, parameter tables with defaults, and pseudo-code-ready math,
targeting "beat Siril" on deep-sky stacks (CLI + PySide6 GUI).

Reference format: **Name** — title — authors — year — venue vol(issue):pages —
URL. `[verified]` = metadata/content confirmed online today (2026-11-06);
`[n]` = well-known, not re-verified today. Cross-references to sibling digests:
`[06]` DSS algorithm mine (cloned source), `[07]` ASTAP algorithm mine (cloned
source), `[02]` Siril algorithm mine (cloned source), `[04]` methods & canonical
papers.

---

## 0. Current code state vs task premise (must-read first)

The task brief says "registration currently uses hierarchical phase-correlation; add
star-matching fallback + optional plate-solve bootstrap". **The repo is ahead of the
brief on one axis and behind on another**:

- `src/astrostack/registration/pipeline.py` and `star_alignment.py` **already
  implement star-based triangle matching + RANSAC affine** (and the DFT/phase
  correlation path was **removed** — `RegistrationMethod.DFT` raises ValueError).
  The star pipeline is two-stage: coarse at `downscale`, then full-resolution
  refinement with tight 1.0 px inlier gate; plus a catalog refine
  (`refine_with_catalog`, Gaia pixel projection already plumbed).
- **Phase correlation is gone entirely** — so the "Seestar jitter ±60 px / too-few-
  stars" graceful fallback does NOT exist today.
- Plate solving exists as a **deterministic local solver** (`celestial/plate_solving.py`):
  triangle signatures + grid-hash matching + RANSAC + affine TAN WCS. No SIP, no
  blind index, no Gaia skim format yet.

So this spec is written as: **keep star/RANSAC as the primary solver; reintroduce
hierarchical phase correlation as (a) coarse pre-bootstrap and (b) graceful fallback
when stars are too few; add SIP + WCS bootstrap to plate solving**. Every section
maps to concrete files/functions.

---

## 1. Star detection & centroiding precision

### 1.1 Detection cascade — options, compared

| Detector | How it works | Best for | Cost | Notes |
|---|---|---|---|---|
| Threshold + local maxima (current `detect_stars`) | Gaussian smooth (σ), robust threshold `median + k·MAD`, `maximum_filter` of size `min_separation`, hot-pixel trap (≥4/9 neighbors > half peak) | Fast, robust to gradients; Mono/CFA | cheap | k=5; MAD gives robust σ even with stars present. Single pass only |
| SExtractor-style mesh background | Background per mesh (e.g. 128 px) via iterative σ-clipped mean/median (`BACK_SIZE`, `BACK_FILTERSIZE`), detect `> BACK + k·σ` per pixel, deblend via watershed/multi-threshold | Crowded fields, gradients | medium | k≈1.5–3; mesh must be » stellar scale. Ref: Bertin & Arnouts 1996 [verified] |
| DAOStarFinder / DAOFIND | Convolve with Gaussian (≈PSF), find local maxima above `(mean + nσ)` with peak plateau check; fixed aperture + Gaussian-fit centroid refinement | Classic stellar photometry | medium | Ref: Stetson 1987 (DAOPHOT) [verified] |
| ASTAP (4 retry passes) | Pass 1 `detection_level=star_level`, around `6·noise`; pass 2 `4·noise`; pass 3 `30·noise`; pass 4 per-tile `5.5·noise` / around `2.2·noise`, SNR gate 10→7; keep HFD≤30, SNR>snr_min; dedup disk `3·HFD` | Plate solving / stacking; sparse Seestar fields | medium | The retry cascade is the single most useful idea to port for Seestar (AI-denoised frames have fewer stars → cascade lowers threshold automatically) — [07] |
| astrometry.net | Median-smoothed flatten; `>8σ` threshold; connect blobs; split via saddle points within 3σ (or 1% of larger peak); centroid = 3×3 Gaussian fit | Blind solving index ingestion | medium | Few hundred sources, brightest 50–300 used — Lang et al. 2010 [verified] |

**Recommendation:** keep the current detector as pass 1, add ASTAP-style retry
cascade (2–4 passes, factor≈2 lower threshold per pass, 1.5× lower at the last
pass). Prefer MAD-sigma over mean/std (already done). Port the hot-pixel trap. Add
an HFD gate (reject FWHM<0.8 px or >30 px) using a Moffat-ish radial profile (see
1.2). This costs ~50 lines and directly addresses Seestar.

### 1.2 Centroid algorithms — bias & precision

Let the star profile be roughly Gaussian with 1-D σ≈σ_psf (FWHM = 2.355σ_psf),
photon count **S** within the PSF, background σ_bg per pixel, aperture of **n**
pixels. Photon-limited matched-filter centroid error:

    σ_c ≈ σ_psf / SNR_eff,   SNR_eff ≈ S / sqrt(S + n·σ_bg²)

| Algorithm | Formula | Pixel-phase bias | Precision (typical) | Use |
|---|---|---|---|---|
| Center of mass (aperture) | `x_c = Σ x·I(x,y) / Σ I` over window, bg-subtracted | **Large** — centroid is attracted to the integer pixel center; amplitude oscillates with subpixel phase, ~0.05–0.15 px at FWHM 2–4 px, worse undersampled | ~σ_psf/SNR, floor set by bias | quick, never final for registration |
| Windowed COM (fixed window) | same, window **fixed** around integer peak, bg-subtracted, positive-only | Residual truncation bias <0.01 px when radius covers PSF core (current `detect_stars._subpixel_centroid`; radius 6; a re-centred sliding window caused an observed 0.17 px stuck bias — keep it fixed) | 0.02–0.1 px at SNR 50–20 | current default; good |
| Parabolic/log-parabolic peak fit | on smoothed image around integer peak: `δ = (ln f(x−1) − ln f(x+1)) / (2(ln f(x−1) − 2ln f(x) + ln f(x+1)))` | small for near-Gaussian; biased if noise | 0.05–0.2 px | cheap subpixel improvement |
| Gaussian LSQ fit | fit `A·exp(−((x−x0)²+(y−y0)²)/2σ²) + B` over 5×5–13×13, LSQ or Newton | small — the fit is the max-likelihood centroid for Gaussian PSF + white noise | 0.01–0.05 px at SNR 100 | best all-round default for registration stars |
| Moffat fit | `A·(1 + r²/α²)^(−β)` (β≈2.5–4.5, α=HWHM/√(2^(1/β)−1)) | same, handles wings better | 0.01–0.05 px | wide wings/seeing; more params, needs good init |
| 3×3 Gaussian (astrometry.net) | fit Gaussian to brightest 3×3 neighborhood | small | enough for hashing | plate-solving star lists — Lang et al. 2010 [verified] |

**Numbers you can design against** (typical ground-based, FWHM 2.5–4 px,
sky-limited):

- SNR ≈ 200 → σ_c ≈ 0.01 px (Gaussian fit), ≈0.02–0.05 px (windowed COM).
- SNR ≈ 50 → σ_c ≈ 0.03–0.06 px (fit), ≈0.05–0.1 px (windowed COM).
- SNR ≈ 20 → σ_c ≈ 0.08–0.15 px (fit), windowed COM bias-limited ≈0.1 px.
- **Undersampling**: FWHM < 2 px → centroid errors grow steeply and pixel-phase
  bias dominates (fit degrades too); register with cross-correlation or bake
  subpixel-bias corrections. Anderson & King 2000 [verified metadata; numbers well
  known] report ~0.01 px astrometry with PSF fitting on well-sampled HST frames —
  sub-0.01 px is achievable only with high SNR, well-sampled PSF, and an accurate
  PSF model. Plan for **0.02–0.05 px as the working floor** for registration stars.

### 1.3 Star selection for registration

| Criterion | Why | Default |
|---|---|---|
| Brightness window | too faint → centroid noise; brightest → saturated/bleed/diffraction | keep top N by S/N, drop anything above 95% of saturation (or within 2×HFD of a saturated pixel) |
| Isolation | no neighbor within `d_min` (else centroid biased / triangle ambiguity) | d_min = 2×HFD, or 10 px (current `min_separation`) — keep 10 px for registration, allow 6 px for plate solve |
| Roundness | reject streaks/trails/doubles | eccentricity < 0.6; or min/max profile radius within 1.5× (DSS `deltaRadius` style, [06]) |
| Not saturated | centroid of saturated star is stuck at the flat top | skip if peak within `sat_guard` of DATAMAX (e.g. 2000 ADU) |
| FWHM gate | reject hot pixels (0.8 px) and huge fuzzy blobs | 0.8 ≤ FWHM ≤ 30 px (ASTAP bounds, [07]) |
| Count cap | keep the field solvable | ≤100 for registration, ≤500 for plate solve ([07]) |

---

## 2. Triangle/quad matching math

### 2.1 Invariants

**Triangle** (3 stars, sorted side lengths `a ≤ b ≤ c`):

    signature = (b/a, c/a)          # 2 scale-invariant ratios
    alt       = (a/c, b/c)          # both in (0,1]
    angle check: cos C = (a² + b² − c²) / (2ab)   # optional 3rd invariant

Invariant under translation/rotation/**uniform scale**. Under *non-uniform* scale
(e.g. distortion between frames) ratios shift by the differential scale gradient.

**Quad** (4 stars — ASTAP/astrometry.net style): pick the two most separated stars
as basis A (origin), B (unit point); the other two C,D give 2-D coordinates in the
normalized frame:

    code = (xC, yC, xD, yD),  symmetry broken by xC ≤ xD and xC + xD ≤ 1

- ASTAP: 6 pairwise distances sorted descending d1≥…≥d6; hash code = ratios
  `(d2/d1, d3/d1, …, d6/d1)` — **5 ratios**; scale checked separately via median
  `d1_image/d1_catalog` ([07]). Uses 3 nearest neighbors per star for quads.
- astrometry.net: continuous 4-vector code, matching by nearest-neighbor in a
  kd-tree with tolerance ≈0.01 in code space ([verified] from paper).

### 2.2 Tolerance selection

Centroid noise σ_c propagates to a side s (length d) as ≈σ_c/d per endpoint, i.e.
relative distance error ≈ √2·σ_c/d. With σ_c = 0.05 px and d ≈ 60 px →
~0.12%; with d ≈ 20 px → ~0.35%. So:

| System | Tolerance | Effective meaning |
|---|---|---|
| Siril atpmatch | `AT_TRIANGLE_RADIUS 0.002` (0.2%) on (normalized) ratio pair; match radius 5 px; `AT_MATCH_NBRIGHT 20`; max dist 50 px; first attempt scale 0.9–1.1 ([02]) | Very tight — needs clean, sub-0.03 px centroids; rejects many false positives, risks missing matches when centroids are mediocre |
| ASTAP | `quad_tolerance 0.007` (0.7%) on the 5 ratios; hash bins of width = tolerance, ±1 neighbor bin ([07]) | Sweet spot for real data; 0.7% ≈ σ_c 0.1 px at d=20 px |
| DSS | distance-pair match within 2.0 px; triangle side-ratio filter <0.9; vote all consistent pairs ([06]) | Loose; relies on voting over many pairs rather than tight invariants — good for noisy/undersampled frames |
| astroalign | triangle invariants with internal tolerance + RANSAC [n] | Works with 10–20 stars; good when scale changes slightly; slower on huge lists |
| AstroStack current | `ratio_tolerance 0.02`, `angle_tolerance 0.05 rad`, min side 5 px, top 30 stars, 200 triangles | 2% is loose (≈8× the ASTAP tolerance) — fine for coarse stage; tighten to 0.01 for the full-res stage |

**When which**: for *relative* registration (both lists ~same size, similar scale,
both come from the same instrument) triangle matching with tolerance ≈0.007–0.02
is right — ASTAP's quad+hash machinery is overkill (its power is the O(1) hash
lookup against a huge catalog). For *plate solving* (image stars vs catalog stars,
catalog has 10³–10⁵ entries) you *must* hash: use the quad code + bins (ASTAP
5-ratio code or astrometry.net 4-D code with kd-tree). DSS-style voting shines when
centroids are poor (FWHM 1–2 px, high noise) — keep as a **third-tier fallback**.

### 2.3 Geometric hashing

    BIN = tolerance            # e.g. 0.007 (ASTAP) or 0.01 (astrometry.net)
    for each catalog signature s:  H[floor(s / BIN)].append(s)
    for each image signature t:
        probe H at floor(t / BIN) ± 1 along every dimension
        accept if max |t − s| / max(|s|, ε) ≤ tolerance

Complexity O(N_img · k) with k ≈ 3^d neighbor bins — vs O(N_img·N_cat) brute force.
The current `plate_solving.py` already implements this grid-hash for 2-D triangle
signatures (bin_size = tolerance, 3×3 neighborhood) — the same pattern extends to
the 5-ratio quad code (5-D bins, 3⁵=243 probes ≈ still cheap; or use a kd-tree on
the continuous code).

### 2.4 Degeneracy risks

- **Collinear / thin triangles**: ratio pair nearly (1, c/a) or (0,·) → reject
  `min_side` and `max_ratio` (e.g. area/thinness gate: b/a < 0.35 → reject; DSS
  uses ratio filter <0.9, [06]).
- **Repeated patterns** (regular star fields, e.g. Pleiades-ish or symmetric
  asterisms): many triangles share signatures → RANSAC + inlier support is the real
  disambiguator (current code already counts *unique* matched pairs, and clips
  matches to top 20 triangles for hypothesis generation).
- **Ambiguous vertex order**: a triangle match doesn't identify which vertex maps to
  which. Current code enumerates all 6 permutations per match (group slices of 3) —
  correct, but it inflates the point set 6×; dedupe counting (already present for
  the inlier gate) is essential.
- **Scale degeneracy** for ratio signature: if images differ by a *non-uniform*
  scale (SIP residual), ratios shift; add an affine-fit residual check after the
  match, and prefer nearest-star quads (ASTAP) in distorted fields.

---

## 3. RANSAC & robust model fitting

### 3.1 Iteration count

For sample size **s** (affine: 3 point pairs; homography: 4), inlier fraction
**w**, desired success probability **p = 0.99**:

    N = ln(1 − p) / ln(1 − w^s)

| w (inlier fraction) | s=3 (affine/similarity) | s=4 (homography) |
|---|---|---|
| 0.9 | 6 | 8 |
| 0.8 | 11 | 16 |
| 0.7 | 20 | 31 |
| 0.6 | 35 | 60 |
| 0.5 | 70 | 131 |
| 0.4 | 168 | 337 |
| 0.3 | 460 | 980 |
| 0.2 | 1576 | 3582 |

Current `ransac_iterations=500` covers w=0.4 for affine — fine for star matches
(most candidate matches are right). Implement **adaptive early termination**: stop
when `ln(1−p)/ln(1−(n_inliers/n_total)^3) < i` for the current best model (saves
10-100× when the match is clean). Keep the deterministic local RNG (already done —
global np.random made results flip run-to-run).

### 3.2 Distance threshold

- Too tight: rejects true correspondences with centroid noise; too loose: lets wrong
  models through with few inliers. `threshold ≈ 3·√2·σ_c` is a rule of thumb:
  σ_c 0.05 px → 0.21 px (too tight for real frames); σ_c 0.3 px → 1.3 px.
- Practical defaults: coarse stage 2.0 px (current), full-res refinement **1.0 px**
  (current). Siril uses match radius 5 px in the triangle space ([02]), DSS accepts
  max residual ≤3 px then refines to 2 px ([06]) — so 1–2 px is the industry band.

### 3.3 Model choice

| Model | DOF | Sample s | When |
|---|---|---|
| Translation | 2 | 1 pair | phase-correlation fallback / coarse bootstrap |
| Similarity (rotate+scale+translate) | 4 | 2 pairs | fixed optics, no distortion; use for Seestar |
| Affine | 6 | 3 pairs | **default** (handles slight plate-scale/anisotropy) |
| Homography | 8 | 4 pairs | mosaics / tilted focal plane; more DOF than needed for single-FOV stacks → risk of overfit (use only if residual pattern is projective) |
| Polynomial (bilinear/bisquared/bicubic) | 4/9/16 | fit on all inliers | DSS corner-locked fits: bilinear <25 pairs, bisquared 25–39, bicubic ≥40; corner pseudo-pairs with vote 10⁷ anchor the fit to frame corners; outlier loop 2σ→1σ→worst; accept iff max residual ≤3 px, then refine while max residual ≤2 px, stop after 3 failures ([06]) |
| SIP order-2 | +12 (6 per axis) | — | wide-field distortion; see §5 |

**Recommendation:** keep affine as the RANSAC model (already implemented), refine
on inliers (`_estimate_affine_from_points`), then **optionally** upgrade to a
corner-locked bilinear/bisquared fit (DSS recipe, [06]) when both (a) ≥25 unique
pairs and (b) affine residual max >0.5 px — this is the cheapest robustness gain and
mirrors Siril's "global matching" quality.

### 3.4 Outlier rejection loop (post-RANSAC refinement)

    repeat:
        fit model on current inliers (LSTSQ)
        residuals r_i = ||T(p_i) − q_i||
        σ_r = robust std of inlier residuals (MAD)
        if max(r_i) > 3 px:  drop worst pair, continue          # degenerate guard
        else drop pairs with r_i > 2σ_r; then 1σ_r; then worst single
        until no changes or fewer than min_inliers remain

Siril's atpmatch/global.c and DSS both do a version of this; the "2σ → 1σ → worst"
sequence is DSS's exact wording ([06]). Enforce `min_inliers` floor (current code:
4 pairs for 8–11 common stars, else 6 — keep; raise to 8 when >30 stars).

### 3.5 When to add quadratic/SIP distortion terms

Sign: residual map grows toward frame edges (radial) while center is fine. Fit a
2-D polynomial of order 2 (or SIP, §5) to the residuals of the affine solution; if
the order-2 fit removes ≥50% of max residual and max residual drops below the
1–2 px band, adopt it. For wide-field mosaics or fast optics (f/2–f/4) this is the
norm; for Seestar (fixed 200–250 mm f-mount) it is usually unnecessary — keep it
off by default, auto-enable on the residual test.

---

## 4. Subpixel phase correlation

### 4.1 Core math

Normalized cross-power spectrum (pure translation model):

    C(u,v) = F₁(u,v)·F₂*(u,v) / |F₁(u,v)·F₂*(u,v)|
    c(x,y) = IFFT(C)                      # peak at the shift

Integer shift = argmax c. **Aliasing caution**: the normalized spectrum is
white-ish at high frequencies; if the data is undersampled, high-frequency noise
piles up — multiply both images by a window before FFT and/or low-pass (Gaussian)
first.

### 4.2 Subpixel refinement — three levels

1. **Parabolic (log-domain) fit** on the 3×3 peak neighborhood (cheap, robust):
       x0 += (ln c(x0−1) − ln c(x0+1)) / (2(ln c(x0−1) − 2 ln c(x0) + ln c(x0+1)))
   (same for y; clamp to ±0.5 px).
2. **Foroosh closed form** (sinc/Dirichlet model): with the integer peak at x0,
   `r = c(x0+1)/c(x0)` gives
       δ = r / (1 + r)                    # 1-D; sign/axis-wise extensions obvious
   This is exact if the peak were a true sinc; in practice both 1 and 2 land within
   ~0.02–0.05 px of the truth on seeing-limited data — the canonical citation is
   Foroosh, Zerubia & Berthod 2002 [verified in 04].
3. **Fourier upsampling (Guizar-Sicairos)**: upsample the cross-correlation near
   the peak by matrix-multiply DFT (no full IFFT of a zero-padded array):
   `M = 10–100` × upsampling in a 1.5×1.5 px neighborhood → 0.01 px-level accuracy,
   fast. Ref: Guizar-Sicairos et al. 2008, Opt. Lett. 33:156 [verified]. **This is
   the recommended final refinement** if star matching fails and we must trust PC.

### 4.3 Windowing

- Apply a **Hann/Blackman** window to both images (before FFT) to suppress edge
  discontinuities; this is standard and cheap. Note: windowing correlates noise
  across the spectrum; it's fine for shift estimation.
- Alternative "no window + zero-pad" is simpler but leaks edge structure into the
  peak and biases the shift by up to ~0.1 px when the field has a bright object near
  an edge.

### 4.4 Hierarchical coarse-fine

    for factor in (8, 4, 2, 1):            # or fixed 1/8 then 1
        downsample both (median or box blur first, to avoid alias)
        c = phase_correlate(ds_ref, ds_mov, window=Hann)
        shift = argmax(c) + subpixel_refine(c)
        scale shift to full res; crop/apply before next level

Coarse levels must use a smoothing/box filter (not strided decimation) to avoid
Moiré. Only translation is recovered — rotation/scale must be pre-corrected (or
detected via log-polar transform when needed; Seestar jitter is translation-only).

### 4.5 Robustness metric

Peak-to-secondary ratio (`c_peak / c_second`) and the peak's "sharpness" (fit
residual) gate acceptance: ratio <1.5 → treat as failed (Mr. wrong peak).

---

## 5. Plate solving & WCS

### 5.1 Astrometry.net (what to copy conceptually)

- Source detection: flatten by median-smoothed subtraction, 8σ threshold, blob
  connection, saddle-point splitting (3σ / 1% of larger peak), 3×3 Gaussian
  centroid ([verified]).
- Quad code: 4-star basis as in §2.1; continuous code space; nearest-neighbor
  matching with tolerance ≈0.01; geometric hashing into an index built from
  USNO-B/2MASS/Gaia.
- Verification: **Bayesian decision test** — foreground model (true alignment:
  query stars cluster near predicted positions) vs background (uniform); accept iff
  Bayes factor K > 10⁹ (derived from prior ratio 10⁻⁶ and false-positive utility
  −1999).
- Performance claims [verified]: SDSS r-band >99.97% recognized within 10 s; HST
  100% of 191 images, average 0.3 s CPU (excluding extraction).

### 5.2 SIP distortion polynomial

SIP (Simple Imaging Polynomial) adds an order-limited 2-D polynomial per axis:

    u = x − CRPIX1,  v = y − CRPIX2        # pixel offsets from reference
    f(u,v) = Σ_{p,q: p+q ≤ A_ORDER} A_{p,q}·u^p·v^q
    g(u,v) = Σ_{p,q: p+q ≤ B_ORDER} B_{p,q}·u^p·v^q
    (ξ, η) = CD · (u + f(u,v), v + g(u,v))   # tangent-plane offsets, deg
    RA = CRVAL1 + ξ, DEC = CRVAL2 + η

Keywords: `CTYPE1/2 = 'RA---TAN-SIP'/'DEC--TAN-SIP'`, `CRPIX1/2`, `CRVAL1/2`,
`CD1_1 … CD2_2` (or `CDELT`+`CROTA2`), `A_ORDER`, `A_p_q`, `B_ORDER`, `B_p_q`.
Orders 2–4 are typical; SIP formally allows up to 9. Ref: Shupe et al. 2005, ASP
Conf. Ser. 347:491 [n; the follow-up, Shupe et al. 2012, SPIE 8451:84511M, is
verified]. Inverse (pixel ← sky): iterate Newton or solve numerically (fine for
registration use: we only need forward pixel→sky and the affine between frames).

**Current code gap**: `_make_wcs` produces affine TAN only. Add optional SIP-2 fit
(12 coefficients) after the affine solve; accept iff RMS improves and max residual
drops; typical: order 2 default, order 3 only if >60 matches and residual still
high. ASTAP adds a cubic (10 coeff/axis, all terms through order 3) in ~50 ms
([07]) — that's the speed bar.

### 5.3 Local Gaia catalog skim (ASTAP H18 pattern)

- Binary records, magnitude-sorted in 0.1 mag groups; magnitude marker record
  (`ra=$FFFFFF`) sets current mag; records 5-byte (RA 3B, DEC 2B; ~0.077″/0.039″
  resolution) or 6-byte with B−V.
- Field tiles (~9.53° / ~5.14° areas); read = linear skim with per-field skip via
  `ΔRA·cosδ` filtering; **block cache (122 880-byte tiles) shared across threads**
  ([07]).
- Port to Python with `np.memmap` over the binary file; a `functools.lru_cache` on
  tile blocks; fields sorted by magnitude so the first N hits are the brightest —
  guarantees the same visible set as the image. Build from Gaia DR3 using the
  target-mag cut (e.g. mag ≤ 18 for Seestar FOV) — the H18 conversion math is
  simple (RA/DEC → integer degrees scaled by 2^N, packed).

### 5.4 Using a solved WCS to bootstrap registration

1. Solve the reference frame once (local Gaia skim or pre-existing WCS).
2. For each other frame: run relative star-matching → affine A_mov→ref.
3. Cross-check: project the ref WCS through A_mov→ref; if the star list of the
   moving frame agrees with the projected catalog (`refine_with_catalog` already
   does exactly this), the WCS is propagated — absolute world coords for every
   frame without re-solving.
4. If star matching fails: **restricted solve** — the prior WCS + FOV gives a tiny
   search box (a few arcmin); match detected stars to catalog stars projected into
   the frame (tolerance ~0.7% quads); fits an affine; refines with the same RANSAC
   machinery as §3. This is much cheaper and more robust than blind all-sky solving,
   and it is exactly the "optional plate-solve bootstrap" the brief asks for.

---

## 6. Seestar-specific pitfalls

- **AI denoise suppresses faint stars** per frame → surviving list is smaller and
  noisier. Mitigations: (a) detection retry cascade lowering threshold (ASTAP
  pattern, §1.1); (b) allow `min_inliers` floor of 3–4 when the star count is low;
  (c) combine with low-frequency structure via phase correlation.
- **FOV jitter ±60 px** (translations) — a hierarchical phase-correlation coarse
  stage estimates this for free and is the natural pre-registration step (also
  gives a sanity bound for the star-derived translation).
- **Graceful degradation ladder** (concrete):
      1. star triangle + RANSAC affine, full-res refinement  → best
      2. same with relaxed floors (min_inliers 3–4, tol 2 px)
      3. phase correlation (hierarchical, Hann, Foroosh/parabola) → translation only
      4. restricted plate solve vs projected catalog → absolute + WCS
      5. mark frame rejected for stacking with reason string
- **Rotation**: Seestar alt-az over long sequences may rotate slightly; the affine
  solver absorbs it. If a frame shows rotation > several degrees vs ref and only PC
  succeeded, do not stack it (PC can't model rotation).
- **Saturation**: bright Moon/planets saturate; star selection must drop saturated
  sources before matching (else centroids sit at the flat top and poison the affine).

---

## 7. Decision tree (implementable)

    For each moving frame (reference = highest-quality / first solved frame):

    ┌─ Do we have a WCS for the reference?  (stored or from plate solve)
    │    no → optionally plate-solve ref (local Gaia skim) → WCS_ref
    │
    ├─ Detect stars (retry cascade; adaptive threshold)
    │    n_ref, n_mov
    │
    ├─ n_ref ≥ 8 and n_mov ≥ 8 (and nref/nmov within 3×)
    │    └→ triangle match (tol 0.01–0.02) → RANSAC affine → inlier gate
    │         (min_inliers 6, tol 1 px) → accept if confidence ≥ 0.3
    │         → ELSE fall through
    │
    ├─ 3 ≤ n < 8
    │    └→ same matching with relaxed floors (min_inliers 3–4, tol 2 px)
    │         → accept if confidence ≥ 0.3 and median residual ≤ 1 px
    │         → ELSE fall through
    │
    ├─ n < 3 or matching failed
    │    └→ hierarchical phase correlation (coarse 1/8 → full res)
    │         Hann window; peak/secondary ratio ≥ 1.5
    │         → TRANSLATION ONLY, mark low-confidence
    │         → if PC fails and WCS_ref exists → restricted plate solve
    │              (≥4 catalog matches) → affine + WCS
    │              → else reject frame (stacking skips it)
    │
    ├─ Every accepted frame: check plausibility
    │    |rot| ≤ 45°, scale ∈ [0.7, 1.3], |t| ≤ 0.8·frame — else reject
    │
    └─ Optional absolute bootstrap: acceptance WCS_ref ⊙ A_mov→ref
         (if WCS_ref exists) — done via refine_with_catalog.

**Quality metric** stored per frame: `(method, n_inliers, median_residual_px,
confidence, wcs?)` — used downstream for weight/quality (cf. ASTAP
`nrstars/sqr(hfd·binning)` [07]).

---

## 8. Parameter tables (defaults)

### 8.1 Detection / centroiding

| Parameter | Default | Anchor |
|---|---|---|
| sigma (smooth) | 2.0 px | current |
| threshold_factor (pass 1) | 5.0 (MAD-sigma) | current |
| retry cascade | ×0.5, ×0.5, ×0.33 of previous; min 2.0σ | new (ASTAP pattern, [07]) |
| min_separation | 10 px (registration), 6 px (plate solve) | current tweak |
| max_stars | 100 (registration), 500 (plate solve) | current / [07] |
| hot-pixel trap | ≥4/9 neighbors > half peak | current |
| FWHM gate | [0.8, 30] px | [07] |
| saturation guard | peak < DATAMAX − 2000 ADU | new |
| eccentricity limit | 0.6 | new (DSS-style, [06]) |
| centroid | windowed COM r=6 (fixed window) → optional Gaussian LSQ 7×7 | current / new |
| background | median + MAD (robust) | current |

### 8.2 Matching

| Parameter | Default | Anchor |
|---|---|---|
| match mode | triangle (relative), quad+hash (plate solve) | current / [07] |
| ratio tolerance (relative) | coarse 0.02 → refine 0.01 | current / tighten |
| angle tolerance | 0.05 rad | current |
| quad tolerance (plate solve) | 0.007 | [07] |
| min side / thinness | 5 px; b/a ≥ 0.35 | current / new |
| top stars for triangles | 30; max 200 triangles | current |
| triangle space radius (if Siril-style) | 0.002 (needs sub-0.03 px centroids) | [02] — not default |

### 8.3 RANSAC / fitting

| Parameter | Default | Anchor |
|---|---|---|
| model | affine (3-pt sample) | current |
| iterations | 500 cap; adaptive early stop | current / new |
| p (success prob) | 0.99 | new |
| distance threshold | coarse 2.0 px; refine 1.0 px | current |
| min_inliers | 4 (8≤n<12), else 6; relaxed floors 3–4 | current / new |
| refinement | all inliers LSTSQ; optional corner-locked bilinear/bisquared/bicubic (25/40 pairs) | current / [06] |
| outlier loop | 2σ → 1σ → worst; max residual ≤3 px accept, 2 px refine | [06] |
| plausibility | |rot|≤45°, det∈[0.5,1.7], t≤0.8·frame | current |

### 8.4 Phase correlation (restored fallback)

| Parameter | Default |
|---|---|
| coarse factors | 8 → 1 (box filter before decimation) |
| window | Hann |
| subpixel | parabolic log-fit → Foroosh ratio; final option Guizar-Sicairos upsample 20× |
| peak/secondary gate | ≥1.5 |
| max shift (Seestar) | 120 px at coarse level |

### 8.5 Plate solving / WCS

| Parameter | Default | Anchor |
|---|---|---|
| solver | local Gaia skim (H18-style), hash bins = tolerance | [07] |
| star cap | 500; bright-first | [07] |
| quad tolerance | 0.007 | [07] |
| min quads | 3 (solve), 6 (stack) | [07] |
| 2nd pass | re-seed + full-image refine | [07] |
| SIP | order 2 (10–12 coeff/axis); enable on residual test | [07] / new |
| search radius (if blind) | 20° spiral, step FOV² | [07] |
| Bayes gate (astrometry.net style) | K > 10⁹ | [verified] |

---

## 9. Pseudo-code (ready to adapt)

### 9.1 Detection cascade (Seestar-aware)

    def detect_stars_cascade(img, base_k=5.0, min_k=2.0):
        stars = []
        for k in [base_k, base_k*0.5, base_k*0.25, max(min_k, base_k*0.16)]:
            stars = detect_stars(img, threshold_factor=k, ...)  # current fn
            if len(stars) >= 12:   # enough for a robust match
                break
        return stars[:100]

### 9.2 Triangle match with hash (relative, both lists small)

    def match_triangles_hashed(ref_tris, mov_tris, tol=0.01):
        H = defaultdict(list)
        for t in mov_tris:
            b = int(t.r1/tol), int(t.r2/tol)
            H[b].append(t)
        matches = []
        for rt in ref_tris:
            bx, by = int(rt.r1/tol), int(rt.r2/tol)
            for dx in (-1,0,1):
              for dy in (-1,0,1):
                for mt in H.get((bx+dx, by+dy), ()):
                    if max(|rt.r1-mt.r1|/max(rt.r1,1e-9),
                           |rt.r2-mt.r2|/max(rt.r2,1e-9)) <= tol \
                       and |rt.angle - mt.angle| <= 0.05:
                        matches.append(rt, mt, score...)
        return sorted(matches, key=score)[:20]    # current cap

### 9.3 RANSAC affine with adaptive stop

    N_theory = log(1 - 0.99) / log(1 - w^3)     # w = current best inlier fraction
    for i in range(min(500, N_theory + 50)):    # plus adaptive break
        sample 3 consistent pairs from one triangle match (group slices)
        solve affine; validate det/rot/scale bounds
        count unique inlier pairs within threshold
        keep best; break when N_theory < i and best is stable

### 9.4 Subpixel phase correlation

    def phase_correlate(ref, mov, up=1):
        w = hann2d(ref.shape)
        F1, F2 = rfft2(ref*w), rfft2(mov*w)
        C = F1 * conj(F2); C /= |C| + 1e-12
        c = irfft2(C)                       # roll so peak detection is easy
        x0, y0 = argmax(c)
        # parabolic log-fit on 3x3 (fallback Foroosh ratio)
        δx = (ln c[x0-1,y0] − ln c[x0+1,y0]) / (2(ln c[x0-1,y0] − 2 ln c[x0,y0] + ln c[x0+1,y0]))
        δy = similarly
        if up > 1:  # optional exact refinement (Guizar-Sicairos)
            upsample 3x3 neighborhood of peak by 20× (matrix-multiply DFT)
        return (x0+δx, y0+δy), peak_ratio

### 9.5 SIP fit (after affine solve, on inlier pairs)

    def fit_sip(pixels, sky, affine, order=2):
        u = pixels[:,0] − CRPIX1; v = pixels[:,1] − CRPIX2
        # build design matrix of monomials u^p v^q, p+q ≤ order
        # f = lstsq(design, sky_px − CD@[u,v])  (per axis)
        # accept iff RMS improves >25% and max residual ≤ 2·old_max_residual

### 9.6 Restricted local solve (Seestar fallback)

    def solve_against_prior(mov_img, wcs_ref, fov_arcmin, margins=60):
        ra0, dec0 = wcs_ref.crval; scale = mean(|CD|)
        catalog = skim_gaia(ra0, dec0, fov_arcmin + margins, mag_limit=18)
        px = wcs_ref.wcs_world2pix(catalog[:, :2], 0)   # project prior
        quad-match mov stars ↔ projected catalog (tol 0.007)
        RANSAC affine with min_inliers 4 → WCS′ = wcs_ref ⊙ affine_inverse

---

## 10. References

1. **Foroosh et al.** — Extension of Phase Correlation to Subpixel Registration — 2002 — IEEE TIP 11(3):188–200 — DOI 10.1109/83.988953 [verified in 04].
2. **Guizar-Sicairos, Thurman & Fienup** — Efficient subpixel image registration algorithms — 2008 — Opt. Lett. 33(2):156–158 — DOI 10.1364/OL.33.000156 [verified].
3. **Groth** — A pattern-matching algorithm for two-dimensional coordinate lists — 1986 — AJ 91:1244 — DOI 10.1086/114099 [verified in 04].
4. **Fischler & Bolles** — Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography — 1981 — CACM 24(6):381–395 — DOI 10.1145/358669.358692 [verified in 04].
5. **Wolfson & Rigoutsos** — Geometric hashing: an overview — 1997 — IEEE Comput. Sci. Eng. 4(4):10–21 — DOI 10.1109/99.641604 [verified].
6. **Lang et al.** — Astrometry.net: Blind Astrometric Calibration of Arbitrary Astronomical Images — 2010 — AJ 139(5):1782–1800 — arXiv:0910.2233 [verified].
7. **Shupe et al.** — The SIP Convention for Representing Distortion in FITS Images — 2005 — ASP Conf. Ser. 347:491 [n]; follow-up: More flexibility in representing geometric distortion in astronomical images — 2012 — SPIE 8451:84511M [verified].
8. **Bertin & Arnouts** — SExtractor: Software for source extraction — 1996 — A&AS 117:393–404 — DOI 10.1051/aas:1996164 [verified].
9. **Stetson** — DAOPHOT: A computer program for crowded-field stellar photometry — 1987 — PASP 99:191 — DOI 10.1086/131977 [verified].
10. **Anderson & King** — Toward High-Precision Astrometry with WFPC2. I … — 2000 — PASP 112:1360–1382 — DOI 10.1086/316632 [verified metadata].
11. **Moffat** — A Theoretical Investigation of Focal Stellar Images — 1969 — A&A 3:455 [n].
12. **Siril atpmatch constants** — AT_TRIANGLE_RADIUS 0.002, AT_MATCH_RADIUS 5.0, AT_MATCH_NBRIGHT 20, AT_MATCH_MAXDIST 50, AT_MATCH_RATIO 0.9 [02, verified vs cloned source].
13. **DSS registration** — large-triangle voting (distance tol 2 px, ratio <0.9), corner-locked bilinear/bisquared/bicubic (25/40 pairs), outlier loop 2σ→1σ→worst, accept max residual ≤3 px [06, verified vs cloned source].
14. **ASTAP** — quad+hash, 5 ratios, tolerance 0.007, min 3 quads; H18 magnitude-sorted binary skim + block cache; spiral search; SIP cubic [07, verified vs cloned source].
15. **Moffat/PSF practice** — AstroStack `detect_stars`, `star_alignment.py`, `plate_solving.py` (current code anchors).
