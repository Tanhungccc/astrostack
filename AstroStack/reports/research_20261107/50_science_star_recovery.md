# 50 — Star recovery: what SCIENCE and other software actually do

Date: 2026-11-08. Author: A1 (SCIENCE), Star Recovery conference.
Scope: `star_recovery.py` re-detects per-frame Seestar remnants (firmware AI denoiser
kills ~87% of faint stars per frame), cross-frame-gates, fits Moffat, and GRAFTS
synthetic patches into the master. F50 (2026-11-08) exposed placement phantoms:
11/25 recovered positions offset, flux 33–1108x (`reports/f50_validation_20261108/
canary_main_vs_s1.json: max_flux_ratio 1108.693`; `F50_REPORT.md` §5). This report
surveys the canonical approaches and ranks them for our architecture.

---

## 1. DAOPHOT / ALLSTAR (Stetson 1987) — the canonical recovery machinery

**Essence.** FIND → PHOTOMETRY → PSF model from isolated stars → GROUP/NSTAR
simultaneous fits. ALLSTAR *subtracts* each fitted star from the frame, re-runs
detection on the residual at a *lower* threshold, re-fits the newly visible stars
against the residual, and finally **re-adds every star from its own fitted
parameters at its own fitted position** (iterative peel). "Recovery" is therefore
image-derived amplitude at a self-consistent position — never a synthetic graft
anchored on a detector cell.

**Why the loop kills phantoms (the math).**
1. *Position closure:* re-add happens at the same coordinates the subtraction
   used. A mis-placed model leaves a residual **dipole** (hole + lump), which the
   next FIND pass flags. A phantom is self-negating.
2. *Amplitude closure:* amplitude is the χ² least-squares PSF amplitude against
   actual image pixels with an annulus background pedestal — a bounded statistic.
   Not a window sum: any outlier inside a sum window inflates it without bound.
3. *Fit-failure discipline:* the fitter returns typed errors (Siril's port keeps
   them: `PSF_ERR_FLUX_RATIO`, `PSF_ERR_OUT_OF_WINDOW`, `PSF_ERR_DIVERGED` —
   `siril-master/src/algos/PSF.h:72–86`; GSL Moffat fit `psf_Moffat_f_ang`
   `PSF.c:431`). A star that cannot be fit is *not recovered*.

**Refs.** Stetson 1987, PASP 99, 191 (https://adsabs.harvard.edu/full/1987PASP...99..191S,
~7.3k citations); DAOPHOT II User's Manual
(https://www.ucolick.org/~bolte/AY257/HMWK3_2015/daophotii.pdf).

**Applicability to us.** Our graft (`_apply_blend`, `star_recovery.py:899–927`) has
no closure: after `np.add(region, addition, ...)` (`:926`) nothing re-checks the
evidence field. Worse, amplitude comes from a window sum — `_plane_blend_params`
(`:838–896`) computes `F = sum(patch − median)` and `amplitude_flux = F / V`
(`:883–889`), then `amplitude = max(LSQ, F/V)` (`:889`): one contaminated patch
(nearby star wing, remap-smear outlier) inflates F unboundedly — the ×1108
mechanism. The only cap is `3 × patch_peak` of the *evidence* field (`:918`), which
is itself the contaminated quantity. And geometry is fitted in a window *anchored
on the integer candidate cell* (`_fit_geometry_on_shared`, `:800–803`), so a cell
offset (virtual-dither remap) becomes an offset graft — the ~30px class.
**Verdict: adopting the DAOPHOT closure — (a) post-blend residual gate
(re-fit the blended patch against the evidence field; require residual peak <
2–3σ else revert), (b) amplitude strictly from the bounded robust LSQ fit
(`star_removal.py:_refit_amplitude:182`), never `max(LSQ, F/V)` — would have killed
both F50 phantom classes.**

## 2. Starless / recombine (PixInsight StarNet, Siril star-rec, GraXpert, APP)

**Essence.** Split the *master* into stars and starless layers (StarNet++/AI),
process starless, recombine: `max(starless, stars)` (preserves brightness),
screen `combine(a,b,op_screen())`, or `stars + starless − stars×starless`.
Placement error is impossible by construction: pixels are copied at their own
coordinates; there is no fit to mis-anchor.

**Refs.** PixInsight forum: "Re-insert stars in starless image"
(https://pixinsight.com/forum/index.php?threads/re-insert-stars-in-starless-image.13299),
"Recombine … PixelMath issue" (…/19650), CloudyNights "Starnet++ To Remove Stars +
PS To Add" (https://www.cloudynights.com/forums/topic/783404-starnet-to-remove-stars-ps-to-add);
GraXpert starless workflow (Vaonis guide,
https://vaonis.com/blogs/travel-journal/astro-image-processing-demo-a-beginner-friendly-workflow-with-siril-graxpert-affinity);
APP 2.0 starless/stars-only layers (https://www.astropixelprocessor.com/community/tutorials-workflows/app-starnet-v2-workflow-experiences).

**Applicability.** Our evidence field *is* a master-derived star layer: diff0 =
second_max − master (`star_recovery.py:15`), and legacy mode is exactly pixel-wise
recombine with gates. The psf_sharp path (`:25–39`) traded placement-safety for
color-coherence. Recommendation: keep pixel-wise `max` recombine as the documented
fallback; for the PSF path adopt Siril's unclip pattern below.

## 3. Siril synthstar.c — synthesis as *validation*, and unclip as *deficit-only* repair

(`siril-master/src/filters/synthstar.c`, not `algos/`.)

- `generate_synthstars` (`:339`) detects stars and re-renders each from its
  *measured* parameters (A, xpos, ypos, fwhm, beta) into a Luminance mask, keeping
  H/S from the image (`:475–541`); Moffat parameterization `alpha = 0.6667·fwhm`,
  profile `lum·(1+a x²+b y²+c xy)^(−β)` (`makemoffat :93–116`); PSF extent
  `5·max(fwhm)`, ≥1024 px rejected (`:510–517`). Output flagged "StarMask"
  (`:655`). It is a mask/synthesis tool — not production recovery.
- `reprofile_saturated_stars` ("unclip" op, `:49–56`, `:666`) repairs clipped star
  cores on the master itself: synthesizes a Gaussian from fitted params and adds
  **only the part above saturation** (`synthfactor` logic, `replace_sat_star_in_buffer
  :247–250`), then median-9 blurs the join (`:263–285`). It never adds flux where
  the image already has it.

**Applicability.** (a) Use a `makemoffat`-equivalent generator as injection-recovery
ground truth for golden tests (inject synthetic stars of known α,β,position,flux
into frames → run recovery → assert placement error < 0.5 px and flux ratio in a
band). (b) The *deficit-only additive* pattern (blend = excess above master + kσ,
never below) is a cheap phantom damper we can adopt in `_apply_blend`.

## 4. Gaia forced photometry on the stack

**Essence.** Plate-solve the master, then measure flux at *catalog* positions with
fixed apertures / PSF weights on the STACK. Position = catalog → zero phantom risk;
amplitude = measured; non-detections → no recovery. Forced photometry is standard
survey machinery (ZTF Forced Photometry Service — Masci et al. 2019, PASP 131,
016003; Pan-STARRS — Chambers et al. 2016, arXiv:1612.05560; Flewelling et al. 2020).

**Completeness.** Gaia DR3 is magnitude-limited to G ≈ 20.7 (ESA science
performance page, https://www.cosmos.esa.int/web/gaia/science-performance;
DR3 contents, https://www.cosmos.esa.int/web/gaia/dr3), essentially complete
G 12–17 (VizieR I/350 readme,
https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/I/350), with selection function
modeled by Cantat-Gaudin et al. 2023. On a Seestar S50 field (~1°×0.6°, 50 mm)
hundreds of G ≤ 16–19 stars fall in-frame; the *stack's own depth* (~13–17 mag
per sub → deeper coadded) is the real limit, which forced photometry measures
honestly by non-detection.

**Applicability.** We are already half-way: `_gaia_position_candidates`
(`star_recovery.py:619–665`) maps catalog RA/Dec through WCS to fixed pixels and
admits at `z_mf ≥ 1.5` (`_GAIA_Z_MF_MIN :247`) with **no trials penalty** (position
is a prior hypothesis — the statistically correct treatment). Gap: amplitudes still
flow through the same `_plane_blend_params` flux path; give Gaia candidates the
bounded LSQ amplitude and skip the local-max detector entirely for catalog stars.

## 5. Seestar root cause — the configuration fix

The suppression is on-device, per-frame, *before* FITS are written when
"Light Pollution Removal"/"AI Enhancement" is enabled (CloudyNights "ZWO Seestar
s50: fit files?" — subframe-level processing confirmed; official "Seestar AI
Enhance" guide, https://www.seestar.com/blogs/seestar-guide/seestar-ai-enhance;
user reports of clipped stars, e.g. S50 Pro 30-day review; CloudyNights S30
community workflow: stack raw FITS in Siril + GraXpert gradient removal).
Our own docstring is the quantitative fingerprint: 5/40 frames keep a given star;
master max 1437 ADU vs raw 33522 (`star_recovery.py:1–22`).
**Root-cause fix: disable AI Enhancement / Light-Pollution Removal in the app
(Settings → Astrophotography) for capture; do gradient removal in post
(GraXpert/Siril).** Recovery then degrades to a safety net. This is ranked #1:
configuration beats algorithm.

## 6. Detection theory — stack vs per-frame, and the k-of-N problem

**Why detection on the stack fails here.** Sigma-clip coadds *by design* reject
intermittent sources as outliers: Zackay & Ofek 2017 ("How to COAAD Images" I & II,
ApJ 2017; arXiv:1512.06879/06872 — "proper coaddition", optimal for any test)
state that classical clipped coaddition rejects transients/variables and *biases
the stack*; proper image subtraction builds on it (Zackay, Ofek & Gal-Yam 2016,
ApJ 830:27, arXiv:1601.02655). A star surviving k=5 of N=40 frames is, to the
clipper, an outlier — the master residue is ~0 (measured 1437 vs 33522 ADU). So
matched-filter detection on the master (`faint_detection.py:165
psf_matched_significance`, SExtractor-style `T = C⁻¹S/√(SᵀC⁻¹S)`) is blind to
fully-suppressed stars; per-frame evidence is required. Our machinery is already
correct here: candidates from the second-max field, PSF-matched z, BH-FDR with
m_eff = N_pix/psf_area (`faint_detection.py:197, 252`; `star_recovery.py:490–548`).

**The k-of-N math.** Per-frame detection statistic zᵢ at fixed position p. Null:
zᵢ ~ Φ. Star survives in k of N frames ⇒ P(X ≥ k) = 1 − BinomCDF(k−1; N, p₀) —
the binomial tail is the optimal (Neyman–Pearson) test when per-frame S/N is
uniform, and the general case is a mixture likelihood
zᵢ ~ w·N(μ,1) + (1−w)·N(0,1) (ML over w). This is exactly survey precedent: IRAS
source validation P(N,M) "N out of M HCONs" (IRAS Explanatory Supplement), WISE/
NEOWISE "n out of m" confirmation (Mainzer et al. 2011, ApJ 743, 156), and Masci's
ML stacking transient detector (IPAC poster,
https://web.ipac.caltech.edu/staff/fmasci/home/miscscience/Poster_Jan12AAS_small.pdf).

**Our implementation** (`_filter_candidates_by_consistency :726–781`,
`_frame_patch_evidence :668–723`, constants `:207–232`) approximates the binomial
test with order-statistics: min-frames, spread ≥ 5% of stack, median gap ≥ 2 —
which additionally rejects *consecutive-burst* satellites (the mixture's w is not
i.i.d. for trails). Clean-up: set k_min from the exact binomial inverse given the
measured p₀ (per-frame false-positive rate at `_PER_FRAME_Z_MIN = 6`), with the
family-wise budget via BH over candidates — replacing the two ad-hoc constants
with a documented parity contract.

---

## Ranked shortlist for AstroStack

1. **Root cause (config):** document turning OFF Seestar AI Enhancement / LP
   removal for capture (§5). Recovery becomes a safety net; nothing else removes
   the 87% loss at the source.
2. **DAOPHOT closure on the graft (kills F50 phantoms):** post-blend residual
   gate — re-fit the blended patch against the evidence field, revert unless
   residual < 2–3σ; amplitude strictly from bounded robust LSQ
   (`_refit_amplitude`), delete the `max(LSQ, F/V)` window-sum path
   (`star_recovery.py:883–889`); add a candidate-cell sanity gate (geometry
   centroid must stay within the patch, sub-pixel anchored).
3. **Gaia forced photometry on the stack** for all catalog stars: fixed-position
   candidates (already built, `:619–665`) + bounded LSQ amplitudes + per-frame
   verification; bypasses local-max detection, zero placement risk.
4. **Injection-recovery golden tests** using a synthstar-style generator
   (makemoffat parameterization, `synthstar.c:93`): placement-error and flux-ratio
   distributions become CI-gated parity tests.
5. **Deficit-only blending** (Siril unclip pattern): blend only above
   master + kσ, median-soften the join — belt-and-braces against phantom flux.
6. **Formalize k-of-N:** binomial-tail k_min(p₀, N, α) + mixture-LLR framing,
   replacing the ad-hoc spread/gap constants (keep them as the
   consecutive-burst veto).

## References (verified)

- Stetson 1987, PASP 99, 191 — https://adsabs.harvard.edu/full/1987PASP...99..191S
- DAOPHOT II manual — https://www.ucolick.org/~bolte/AY257/HMWK3_2015/daophotii.pdf
- PixInsight forums 13299, 19650; CloudyNights 783404 — recombine formulas
- GraXpert/APP workflows — vaonis.com guide; astropixelprocessor.com community
- Siril `src/filters/synthstar.c`, `src/algos/PSF.{c,h}` (local tree, siril-master)
- Gaia DR3 — https://www.cosmos.esa.int/web/gaia/dr3,
  https://www.cosmos.esa.int/web/gaia/science-performance, VizieR I/350 readme,
  Cantat-Gaudin et al. 2023 (selection function)
- Masci et al. 2019, PASP 131, 016003 (ZTF forced photometry); Chambers et al.
  2016, arXiv:1612.05560 (Pan-STARRS)
- Zackay & Ofek 2017 I/II (arXiv:1512.06879/06872); Zackay, Ofek & Gal-Yam 2016,
  ApJ 830:27 (arXiv:1601.02655) — clipped coadds reject intermittent sources
- IRAS Explanatory Supplement P(N,M); Mainzer et al. 2011 (NEOWISE n-of-m);
  Masci ML stacking poster (IPAC)
- Seestar: seestar.com/blogs/seestar-guide/seestar-ai-enhance; CloudyNights
  "ZWO Seestar s50: fit files?" (subframe-level on-device processing)
- Local: `reports/f50_validation_20261108/` (canary JSONs, F50_REPORT.md §5)
