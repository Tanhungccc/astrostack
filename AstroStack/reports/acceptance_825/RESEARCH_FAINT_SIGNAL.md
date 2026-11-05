# Research digest — preserving faint signals (Helix rim + faint stars)

Date: 2026-11-05 · Sources: 3 parallel research agents (web papers, verified
URLs). Scope: display stretch, faint-star detection, denoising/stacking.

## 1. Display / stretch (faint extended emission vs star flux)

Key sources: Lupton et al. 2004 (asinh, arXiv:astro-ph/0312483); GHS
(ghsastro.co.uk — SP/D/b/HP full math, Siril GHS tutorial); Siril docs
(asinh/MTF/AutoStretch, background extraction); PixInsight HistogramTransformation;
SExtractor background docs; Bertin & Arnouts 1996; photutils background guide;
Irwin 1985; Stetson 1987 (MMM); Reinhard et al. HDR imaging.

Validated algorithm forms:
- asinh (Lupton): `y = asinh(αx)/asinh(α)`; α small → linear low end.
- MTF: `y = (m-1)x/((2m-1)x - m)` through (0,0),(m,0.5),(1,1).
- GHS construction: piecewise hyperbolic about SP, linear tails below LP /
  above HP with C1-continuous slopes (highlight protection); SP placed at the
  sky→signal onset (sky + 2-3 σ_MAD); b initial 10-15, D 1-3, HP ~0.7-0.95.
- Background: sample grid on blank sky + sigma rejection + low-order poly
  (deg ≤3) or RBF with moderate smoothing — NOT sliding median of object scale.

Confirmed pitfall (matches our v3 measurement): background kernels/meshes
smaller than the object absorb extended flux (SExtractor docs; Golini et al.
2026; Borlaff et al. 2019 ABYSS — recovered previously erased LSB structure).

## 2. Faint-star detection (keep 1-3σ stars, reject noise)

Key sources: SExtractor (Bertin & Arnouts 1996; manual: mesh, mode estimator
2.5·med − 1.5·mean, κσ-clip, bicubic spline, median filter on mesh MAP);
SEP matched filter (`T = C⁻¹S/√(SᵀC⁻¹S)`); Benjamini–Hochberg FDR 1995,
Miller et al. 2001, Hopkins et al. 2002; Freeman et al. 2002 wavevdetect;
Fruchter & Hook 2002 (noise correlation at resample); Bosch et al. 2018 HSC
(forced photometry at catalog positions); astroquery Gaia; Stetson artificial-
star tests; Rieke et al. 2023 JADES (injection-recovery calibration).

Recommended faint-star gate:
1. Mesh background 64-128 px (SExtractor-mode), mask Gaia/bright sources.
2. Per-pixel significance on residual: local MAD σ.
3. PSF-matched significance `z_mf` (K from bright stars; normalize by noise
   through kernel) — real gain ~√π vs single-pixel.
4. FDR (BH, q=0.05; family size = effective independent resolution elements ≈
   N_pix/N_psf, not N_pix) — caps false positives.
5. Morphology: FWHM ∈ [0.6,1.6]×PSF, elongation < 1.8.
6. Cross-frame consistency ≥2 frames (we already have this).
7. Gaia forced photometry at catalog positions: threshold z_mf ≥ 1.5-2 at
   FIXED positions (no trials penalty) — recovery channel for AI-suppressed
   stars.

## 3. Denoising / stacking (faint extended emission)

Key sources: Starck & Murtagh 1994 (à trous), Starck et al. 2002/2003
(curvelets), Anscombe 1948 + Mäkitalo & Foi 2011 (exact inverse), Ellien et
al. 2021 (DAWIS, low-SB detection), Fischer & Kochanski 1994, Zackay & Ofek
2017 (proper coaddition), Fruchter & Hook 2002, Horne 1986 (inverse-variance),
deepCR (Zhang & Bloom 2019), Noise2Void (Krull et al. 2019), DIP (Ulyanov et
al. 2018), Beers et al. 1990 (robust stats).

Recommended pipeline order and risk ranking:
calibrate (per-frame variance map) → register (keep subpixel dither offsets)
→ combine (weighted mean 1/σ² + high-kappa ≥4σ winsorized rejection, NOT low
kappa sigma-clip) → FPN residual correction (master map) → background model
(low-order poly on masked samples) → wavelet denoise ON THE STACK (à trous,
threshold small scales k=3-5, keep large scales k=2-3) → display stretch
(shared luminance MTF/GHS-style).

Riskiest step: background subtraction (oversubtraction erases rim — Golini,
Borlaff), then aggressive sigma-clip during combination, then deep denoisers
(OOD on smooth nebulosity).

## 4. Validation plan (adopt for AstroStack)

- Injection–recovery: inject synthetic ring at 8/16/32 ADU into raw frames
  before stacking; target ≥90% amplitude through combine, ≥80% after
  background+denoise; 10 noise realizations.
- Ring SNR per stage via star-free control patch; monitor monotonic rise.
- Wavelet band-wise recovery matrix (truth vs output per scale).
- Noise-scaling law σ(N) ∝ N^(−β): if β < 0.5, correlated noise limits.
- Star injection–recovery across S/N 0.5–8: completeness curve C(S/N),
  S₉₀ ≤ 3σ, FPR ≤ 0.1/field; Gaia-union path recover 1-2σ catalog stars.
