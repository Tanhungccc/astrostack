# Card 61 — Research: how to solve the unclear-cause problems (two paths each)

Date: 2026-11-17 · Status: **research + measured discrimination; no code change**
Method: Tuyển chọn theo đo lường — trước khi chọn đường, đo để phân biệt giả thuyết.
Scope: the roadmap's genuinely *unclear-cause* items — **AP-19** (`n_stars`
−18…−20 % while FWHM is better), **S27** (tiled engine not tile-invariant,
max |Δ| 548 ADU, cause unknown), **`snr_per_sqrt_s` noise floor** (±5,7 %
between runs, no published standard error).  For each: **path 1 = find & fix a
bug**, **path 2 = literature / build something new**, with the discriminating
experiment that decides between them.

Diagnostic tool (scratch, kept): `.zzscratch/diag_ap19_faint_stars.py` —
same-field master pair (ours `reports/beauty_20261111/as_master_50.fits` vs
Siril `_siril50/stacked.fit`, 50 frames each), same-debayer rule (card 50
§2.4), intersection crop + integer alignment, all comparisons scale-free
(Siril scales its master to ~[0,1] — card 50 gotcha).

---

## 1. AP-19 — the `n_stars` deficit: what is actually measured

Measured facts (this diagnostic; direction reproduces the matrix's −18…−20 %):

| observation | number | says |
|---|---|---|
| detection sweep, count at same `sky + k·σ` | ours/siril = **0,56** at k=10, 0,54…0,65 for k=8…20 | the deficit is in **detection at fixed noise level**, not in the metric's filters |
| deficit share by brightness quartile | faint 3 quartiles **81–92 % missing**, brightest quartile **6,8 %** | the lost population is the **faint end** — bright stars are there |
| matched bright stars (n≈533) peak-SNR ratio | **0,54** (ours/siril, in each master's own σ) | even bright stars sit at HALF the peak-SNR of Siril's |
| matched flux (aperture r=7) ratio | normalised spread **0,990–1,005** | flux is conserved (caveat: faint apertures are sky-dominated, so this is a floor-level statement, not a proof for faint stars) |
| peak-ratio spread (bright, normalised) | 0,85…1,16 | peak amplitudes scatter ±16 % — no systematic peak loss |
| noise grain: lag-1 autocorrelation of sky | ours +0,55 / siril +0,66; 4σ local maxima **4,0× more** in ours | our noise is **grainier / less smoothed**; Siril's resampling smooths noise |
| FWHM (matrix §1C) | ours sharper (3,52 vs 3,66) | consistent with less smoothing on our side |

**Reading**: the deficit is a **peak-SNR deficit against grainier noise**, not
lost objects or lost flux.  Same stars, same flux, sharper PSF — but our
per-pixel σ is ~1,8× higher *relative to star signal*, so faint stars fall
below `sky + k·MAD` and the peak-based detector counts fewer of them.

### Path 1 — bug hunt: where does the extra noise come from?

Ranked hypotheses, each with a discriminating measurement (cheap → costly):

| # | hypothesis | discriminating experiment | if true |
|---|---|---|---|
| H1 | **warp/resample kernel difference**: Siril's `seqapplyreg` smoothing lowers per-pixel variance; ours preserves it (lag-1 0,55 vs 0,66 is only partial) | stack the SAME 4 frames twice through OUR engine with `combine=mean`, registration off (identity): measure σ on (a) direct mean of raw frames, (b) engine mean after warp-by-0, (c) engine mean after real shifts. σ(a)=σ(b)≠σ(c) ⇒ warp kernel is the amplifier | variance-preserving but SNR-losing warp → either accept + fix the metric (path 2) or add a variance-measured kernel choice |
| H2 | **normalization noise amplification**: `addscale` scale factors >1 inflate per-frame noise before averaging | log the per-frame scale factors (NORMALIZ path already reads `_frame_stats`); re-stack with `normalize=none` vs `addscale` and compare σ | normalisation policy (cap scale factors, or noise-weighted combine) |
| H3 | **per-frame debayer vs per-stack debayer**: our engine debayers each frame (tile path) and averages 50 debayered frames; Siril averages 50 mosaics and debayers ONCE — bilinear debayer noise covariance differs between the two orders | stack mosaics with `cfa_split=True` (no debayer) on both sides and compare σ on the green plane; or debayer-after-stack in our engine for one A/B | engine order (debayer after combine) — a real restructure, only if measured |
| H4 | **measurement-plane mismatch**: our plane vs Siril's plane after its bilinear debayer are not the same statistic | measure σ on the *green-mean CFA plane* for both (the harness keeps it as `green_mean_diagnostic`); if the ratio flips, the deficit is partly an artifact of comparing debayered planes | the metric needs the same-debayer condition it already claims — fix the harness |
| H5 | **equalize_cfa / channel gains** amplifying R/B noise (runs on newer masters than this pair) | A/B `equalize_cfa on/off` on the current engine, measure n_stars + σ per channel | gains policy (equalise after stack, not per frame) |

Order: H1 → H4 → H2 (all ≤ 1 h each), H3/H5 after.  The pair above is the
card-50-era master; re-run the diagnostic on a **fresh** §1C pair after each
fix (S29: never trust a cached artefact's inputs).

### Path 2 — literature / build new (if no bug is found)

* **Matched-filter detection instead of raw local maxima** (DAOPHOT/MO_PSF
  lineage: convolve with the measured PSF before peak finding).  A
  peak-based detector on grain-preserved noise is biased toward smoothed
  pipelines; a matched filter is the *statistically optimal* faint-star
  detector and would make `n_stars` fair to both resampling philosophies.
  Concretely: `beauty_metrics._candidate_peaks` gains a PSF-matched variant,
  the golden vectors re-baselined, both masters re-measured.  This is also a
  **publishable metric improvement** (the matrix's own `n_stars` definition
  would then cite the matched-filter basis).
* **Noise-weighted / variance-aware combine** (literature: optimal stacking,
  e.g. Zackay & Ofek proper coaddition — we already have `opt_wmean`!): if
  the warp is the amplifier, a variance-map-weighted combine recovers the
  faint SNR without smoothing.
* **Accept the trade and re-anchor the criterion**: sharper FWHM + grainier
  noise + conserved flux may be the *better* image (the stretch decides);
  then `n_stars` stops being a headline axis and is replaced by
  matched-filtered completeness (e.g. recovered-star fraction vs magnitude
  curve — the standard completeness metric from the literature).

**Recommendation**: run H1+H4 first (2 measurements decide "bug vs metric
bias"); only then pick the path-2 item.  Do NOT tune the detector before the
noise origin is known — that is curve-fitting, not measurement.

## 2. S27 — tile non-invariance (max |Δ| = 548 ADU, cause unknown)

Known clues (measured, S27 + card 54 lead): `virtual_dither=False` removes
43 % of differing pixels; `combine=mean` is worse (2386 px, max 817,6);
`equalize_cfa=on` collapses the 1-tile-vs-6-tile max |Δ| from **1973,6 →
1,85 ADU**; "addscale estimates its statistics per tile" was checked and is
**false** (`_frame_stats` reads whole-frame strided).

### Path 1 — bug hunt

| # | hypothesis | discriminating experiment |
|---|---|---|
| T1 | **Bayer phase at tile/warp boundaries**: `_prepare_aligned_tile` reads source windows offset by registration shifts — an ODD shift moves the Bayer grid; debayering a window that starts on the wrong parity interprets R/B swapped at tile seams | run the S27 fixture with `tile_rows` 96 vs 16 on an ODD-shifted synthetic session and diff only the seam rows; then force shifts even (pad) and re-diff — if the seams vanish, the phase hypothesis is proven |
| T2 | **combine accumulator order** (float64 sum/median over tiles of different heights → different reduction order) | `combine=mean`, tile_rows 96 vs 16, single frame (no registration): any diff is pure accumulator order |
| T3 | **equalize_cfa entanglement** (its gains collapse the diff — why?) | equalise computes per-frame gains ONCE — check whether the *normalization* reference interacts: run `normalize=none` × `equalize on/off` × tile_rows — a 2×2×2 bisect on the S27 fixture (the fixture + tripwire test already exist) |

T2 first (cheapest), then T1 (the most likely to be a real pixel-level bug),
then T3.  When the cause lands, the tripwire
`test_tile_geometry_changes_pixels_tripwire_for_S27` flips to `max |Δ| = 0`.

### Path 2 — build new

Tile-invariance **by construction**: pad every source window to a multiple of
the Bayer cell before debayer/warp and crop after (a 2-line invariant at the
window level), plus a seam-aware golden.  Even if T1 is not the cause, this
is the engineering form that makes tile size a RAM knob safely (C4's gate).

## 3. `snr_per_sqrt_s` noise floor (±5,7 % between runs, no SE)

### Path 1 — bug hunt
The metric's own SE is missing while `fwhm_se` exists.  Measure the run-to-run
variance source: same master re-measured (should be 0 — deterministic metric);
different master same config (engine nondeterminism? NaN borders? S27 family);
different machines.  If the master-to-master σ dominates, it is an *image*
variance, not a metric bug.

### Path 2 — literature / build new
Bootstrap SE over stars (we already have the per-star peaks: resample the
star list, recompute the median — 5 lines, publishable), and/or adopt the
Poisson+read-noise SNR definition from the photometry literature so
`snr_per_sqrt_s` has a cited form.  Until then, keep AGENTS' rule: single-run
differences below ~10 % are noise.

## 4. Priority

1. **AP-19 H1+H4** (≤ 2 h): decides bug vs metric bias — the gate of AP-7
   and the honest axis for the Siril matrix.
2. **S27 T2+T1** (≤ 2 h): makes tile size a safe RAM knob (unblocks C4/Đ1).
3. **snr_se bootstrap** (≤ 30 min) then re-read the matrix with SEs.
4. Only after 1: choose the AP-19 path-2 item (matched filter is the
   favourite — it is both the fair metric and the literature-standard one).

## 5. Results of the recommended measurements (2026-11-17 evening)

### AP-19 H1/H2/H4/H5 — measured verdict (`.zzscratch/diag_h1_noise_knobs.py`)

Same 4 real frames, ours V1→V4 (mean/none → +addscale → +equalize →
sigma-clip) vs **Siril headless** s1 (`stack r_ngc sum`, no rej, no norm) and
s2 (`rej 3 3 -norm=addscale`); scale-free σ_rel = robust sky σ / median
bright-star peak:

| config | σ_rel | rel. to ours-V1 | snr_bright | lag1 |
|---|---|---|---|---|
| ours V1 mean/none | 1,22e-2 | 1,000 | 82 | 0,554 |
| ours V2 +addscale | 1,21e-2 | 0,998 | 82 | 0,552 |
| ours V3 +equalize | 1,21e-2 | 0,998 | 82 | 0,552 |
| ours V4 sigma-clip | 1,21e-2 | 0,997 | 83 | — |
| siril s1 (vanilla) | 8,88e-3 | **0,730** | 113 | **0,758** |
| siril s2 (rej+addscale) | 8,74e-3 | **0,719** | 114 | 0,443 |

**H2/H5 REFUTED**: our knobs move σ_rel by < 0,3 % — no amplification
anywhere in normalize/equalize/combine.  **Siril's vanilla run already sits
at 0,73× our noise-vs-stars** with strongly smoothed grain (lag1 0,758 vs
0,554) — the difference is structural (resampling), not stacking knobs.

**Then H4 (plane condition) — the decisive follow-up**: compare both sides on
their **green planes at matched half sampling with NO interpolation** (our
`cfa_split=True` superpixel-G vs the harness's green-mean of Siril's mosaic):

| plane (no debayer anywhere) | σ_rel | n_peaks @ sky+10σ |
|---|---|---|
| ours superpixel-G | **1,18e-2** | **171** |
| siril s1 mosaic green-mean | 1,26e-2 | 158 |
| siril s2 mosaic green-mean | 1,21e-2 | 161 |

**~~At matched sampling the deficit VANISHES — ours is parity-to-better on
both noise-vs-stars and peak counts.~~  RETRACTED (round 3, same evening):
this probe's "green" plane averaged the (0,1)+(1,0) sites of the GRBG mosaic
— the R+B classes — while our side used true-G superpixels: an ASYMMETRIC
site comparison, the same disease as the card-50 first-run table (and the
third instance of the instrument being wrong: card 55 §7.5, S34, now this).
The corrected matched-G comparison is below.**

#### Corrected: matched TRUE-G planes (both sites pooled, no interpolation)

`.zzscratch/diag_matrix_green_plane.py` — ours = `cfa_split` superpixel-G
vs the green-mean of Siril's mosaic over the SAME input frames (the exact
copies inside the siril work dirs), N matched per pair:

| field | ours/siril n@10 | σ_rel ratio (ours/siril) | snr_bright ratio |
|---|---|---|---|
| m45 (20 f) | **0,919** | 1,023 | 0,977 |
| helix (50 f) | **0,886** | 1,227 | 0,815 |

**Corrected verdict**: the deficit does NOT vanish — it **shrinks from
−18…−20 % (debayered full-res plane) to −8…−11 % (fair green plane)**.
Two components: the comparison condition (the bilinear-debayered plane
amplifies the gap by ~+8 pp) **and a real residual** — a small peak-amplitude
deficit (2…18 %, larger on the big-dither 825-session field) with m45's
noise-vs-stars at parity and helix's at 1,23×.  The real residual correlates
with shift magnitude → the warp-kernel family (H1) is the live suspect for
what remains; the matrix must be re-run in BOTH conditions on all 3 fields.

Consequences: the honest `n_stars` reporting condition is the non-interpolated
matched-sampling plane (or the path-2 matched filter); our pipeline does not
lose faint stars.

### S27 T2 — accumulator order REFUTED (bisect on the tripwire fixture)

| case (tile_rows 96 vs 16) | n_diff | max \|Δ\| |
|---|---|---|
| 1 frame mono, mean, norm=none | **0** | 0 |
| 1 frame mono, mean, norm=addscale | **0** | 0 |
| 4 frames mono, mean, norm=none | **0** | 0 |
| 4 frames mono, mean, norm=addscale | **0** | 0 |
| 4 frames GRBG **registered**, mean, addscale | 18 | 1251,9 |

The combine/normalize accumulation is **perfectly tile-invariant**; the
defect appears **only on the registered warp/debayer path** — differing
pixels are star cores (max ~1252 ADU).  **T1 CONFIRMED as the mechanism
family (round 3)**: on the same fixture the differing pixels sit
**14/18 within ±1 row of a tile-16 seam** (rows 46–47, 64; uniform-spread
expectation ≈ 10 %) — the warp/debayer output depends on the source
window's seam context, which differs per tile geometry.  The Bayer-phase
variant is a special case of this.  Next: pad source windows to Bayer-cell
multiples (path 2) and check the tripwire flips to max |Δ| = 0.

### `snr_se` — DONE (round 3)

`BeautyMetrics.snr_se` landed: MAD-based SE of the median star S/N, the same
construction as ``fwhm_se`` (deterministic — no bootstrap RNG, golden stays
exact), same exposure contract as ``snr_per_sqrt_s``.  Golden JSON
regenerated via the documented `ASTROSTACK_WRITE_GOLDEN=1` procedure; pinned
by `test_snr_se_follows_the_fwhm_se_contract` (finiteness, NaN-without-
exposure, 1/√t scaling).  The matrix can now report `snr_per_sqrt_s ± se`.

## 6. Round 4 — S27 mechanism FOUND and FIXED (same night)

**Decisive experiment**: re-ran the 96-vs-16 bisect with `_cosmetic_tile`
monkeypatched to identity → **n_diff = 0, max |Δ| = 0**.  The tile
non-invariance was the **cosmetic repair running on tile source WINDOWS**:
at a window border its same-colour median (K=8 sites at ±2 mosaic px) saw
clamped neighbours instead of the real ones, so repair decisions — and the
repaired values at star cores — changed with tile geometry.  Not the warp
(the even Bayer snap and the cubic-tap margins were already correct), not
the accumulator (T2), not normalize.

**Fix (path 2 "by construction")**: `_COSMETIC_HALO = 2` context on every
registered source window (fits_stack), even-snapped afterwards so the Bayer
phase holds — the repair decision is now byte-identical to full-frame
processing at every pixel the warp can sample.

**Gates** (all held):
* 96-vs-16 = **0 px** at mean / median / sigma-clip / equalize-on;
* the S27 tripwire inverted to `max |Δ| = 0` per its own contract (test name
  kept — the docs reference it);
* C1b golden A–D **bit-unchanged** (single-tile sessions — only seam-context
  pixels were ever wrong);
* real-data A/B, 8 Helix LP frames: **2 px of 24 883 200 changed, max
  |Δ| = 1,8 ADU** — the fix's blast radius is the seam contexts and nothing
  else; wall 32,5 → 33,7 s (single runs, noise band);
* full suite green.

**Consequences**: S27 closes; C4's gate ("tile-invariance before tile size
becomes a RAM knob") is now held by the engine, so C3/C4 of AP-21 are
unblocked; `virtual_dither`'s old 43 % share of the diffs was collateral
(the dither shifted samples into the broken border context), not a second
mechanism.

## 6b. Round 5 — H1 decomposed (ground-truth synthetic + real A/B)

Fixture debts caught by sanity checks first (recorded because they produced
wrong answers first): `scipy.ndimage.fourier_shift` returns the shifted
**spectrum** — without the `ifft2` the "frames" were garbage (caught by
printing a block-max map); a uniform star grid ALIASES both engines' star
matchers (both failed to register); the Siril side of a synthetic needs
cross-correlation canvas alignment (its registered canvas does not share
the truth origin).  Side finding flagged for later: the 3-layer RGB input
route showed a constant (+4,+4) px canvas offset at ≥2 px shifts — verify
before trusting that route for measurements.

**Measured (our engine, truth-scored at known star centres):**

| condition | peak vs oracle | FWHM | σ_rel | FPN residual corr |
|---|---|---|---|---|
| warp at 2–6 px real shifts (dither off) | **0,987** | 9,6 | — | — |
| virtual dither, all-identity session | **0,864…0,896** | +6 % | 0,86× | −0,141 vs −0,014 |
| **real m45 A/B, dither ON vs OFF** | **−0,37 %** | — | — | — |

* **H1's "interpolation loses peaks" is REJECTED**: the warp preserves peaks
  to ~1 % at real sub-pixel shifts.
* **Virtual dither is a quantified trade, not the residual**: on an
  all-identity session it costs −8…−14 % peak + 6 % FWHM for −14 % σ_rel and
  FPN suppression (its documented purpose) — but on REAL m45 frames it fires
  rarely (only estimates < 0,25 px are identity) and measures **≤ 1 %**.
* **The residual is therefore metric amplification**: a small (≤ 2 %)
  interpolation-family peak deficit moves faint stars across the steep
  count-vs-threshold curve (in the dense m45 field a 2 % peak shift moves
  ~8 % of counts).  No bug class left to fix on this axis.

**Verdict for AP-19**: cause identified and quantified — close the
"chưa rõ nguyên nhân"; the improvement levers are path-2 only (matched-filter
detection, or a flux-conserving kernel à la drizzle/zephyr if the last 2 %
of peak matters).  Virtual-dither amplitude (0,75 px) is a regime knob for
**AP-20** (FPN-heavy cameras want it, peak-hungry science wants it down).

## 7. Reproduce (all rounds)

```
PYTHONUTF8=1 py -3.13 .zzscratch/diag_ap19_faint_stars.py
PYTHONUTF8=1 py -3.13 .zzscratch/diag_h1_noise_knobs.py
py -3.13 -m pytest tests/test_beauty_metrics.py -q   # golden vectors stay green
```
