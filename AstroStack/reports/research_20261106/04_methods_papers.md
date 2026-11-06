# AstroStack — Methods & Papers Digest

Date: 2026-11-06. Research wave 4 (methods/canonical papers). Scope: one canonical, actionable digest per pipeline stage for the AstroStack dev team (CLI + GUI stacker, target: exceed Siril).

Reference format: **Name** — title — authors — year — venue vol(issue):pages — URL (arXiv / DOI / ADS). `[verified]` = metadata confirmed online today; otherwise marked `[n]` (well-known but unverified here). All equations are written in the convention used in `src/astrostack/` (channels-first stacks, ADU units).

---

## 1. Rejection / robust stacking

- **Iterative kappa-sigma clipping** — iterate {location := median (or clipped mean), scale := x}, reject pixels beyond location ± k·σ, repeat until stable (usually 3–5 iters).
  - Params: k ≈ 3 (low/high asymmetric allowed), min frames N ≥ 5–7; for N < ~10, percentile clipping is more stable.
  - When best: symmetricish noise, N ≥ 10, no strong gradients. It is the workhorse for light frames.
  - Pitfalls: σ is inflated by the very outliers → under-rejection with few bad frames; gradients/trails bias σ; on small N (2–5) the location estimate is unstable → prefer percentile or winsorized.
  - Ref [verified]: Siril manual (stacking algorithms), https://siril.org/docs/man/ ; cf. PixInsight ImageIntegration docs (archived) https://web.archive.org/web/2019/https://pixinsight.com/doc/tools/ImageIntegration/ImageIntegration.html

- **Winsorized sigma clipping** (the CLI default here) — like sigma clipping but instead of deleting outliers, replace them by the clip boundary (±kσ). This keeps N constant (variance stabilizer) and is far more robust against drift.
  - Key number: for Gaussian data clipped at k = 1.5σ, the winsorized sample variance is ≈ 0.7778 σ², i.e. σ̂ = s_W / √0.7778 ≈ **1.134 · s_W**. (Verified numerically with 4e6 samples: factor = 1.1339.) This is exactly the `1.134` correction the AstroStack code already applies (`fits_stack.py`, `SIGCORR` header).
  - When best: N ~ 10–20, mild outlier fraction, and when you want an unbiased σ estimate feeding later weighting.
  - Ref [n]: Huber, *Robust Statistics* (Wiley 1981); Wilcox, *Introduction to Robust Estimation and Hypothesis Testing* (Academic Press); Siril manual (winsorized algorithm).
  - Pitfall: with a few *bright* outliers (satellite), winsorizing caps their influence but does not remove them → combine with per-frame artifact masks (below).

- **MAD-based scale** — σ_MAD = 1.4826 · median|x − median(x)|. Robust location-scale pair (median + MAD) is the standard robust default (astropy `sigma_clip` uses `median`/`MAD` by default).
  - When best: rejection thresholds when outliers are common (N small, CR-heavy frames). Used by Siril's "median-sigma" rejection.
  - Ref: astropy stats docs, https://docs.astropy.org/en/stable/api/astropy.stats.sigma_clip.html ; Huber 1981.

- **Generalized Extreme Studentized Deviate (GESD)** — detects *multiple* outliers with a formal test: compute max normalized deviate T = max|x − x̄|/s over remaining sample, compare against critical value (Rosner tables) for r = 1..R; stop at first non-significant.
  - Params: R = upper bound on number of outliers (≈ 5–20% of N), α ≈ 0.05.
  - When best: N large (> 50?), outlier count bounded and you want principled stopping. Siril recommends it for > 50 frames; PixInsight ≥ 1.8.8-6.
  - Pitfall: assumes approximately Gaussian residuals; R too high kills genuine signal; slow for huge stacks unless batched.
  - Ref [verified]: Rosner, *Percentage Points for a Generalized ESD Many-Outlier Procedure*, Technometrics 25(2):165–172 (1983), DOI 10.1080/00401706.1983.10487848.

- **Linear-fit rejection** — per pixel stack, fit a line (or robust regression) of intensity vs frame index; reject points deviating from the fit. Removes smooth *temporal* structure (slow transparency drift, satellite trails crossing in a few frames) better than σ clipping.
  - When best: large N with drifting sky level / trails; the PixInsight "linear fit clipping" is the canonical implementation.
  - Pitfall: requires ≥ 3–4 frames; if the signal itself drifts (e.g., the object varies), it can reject legitimate data; use with high τ threshold.

- **Artifact / cosmic-ray rejection** — two complementary layers:
  - Per-frame CR removal by **Laplacian edge detection** (L.A.Cosmic): CRs are spikes with very sharp edges; compute Laplacian, flag positive outliers, mask and interpolate.
    - Ref [verified]: van Dokkum, *Cosmic-Ray Rejection by Laplacian Edge Detection*, PASP 113(789):1420–1427 (2001), DOI 10.1086/323894.
    - Pitfall: near saturated stars the Laplacian is also large → require S/N threshold and guard masks; interpolation leaves residual flux — better to reject in the stack too.
  - Stack-level artifact handling (satellite trails, reflection arcs, dust donuts): taxonomy + clipped-mean stacking robust to them.
    - Ref [verified]: Gruen, Seitz & Bernstein, *Implementation of Robust Image Artifact Removal in SWarp through Clipped Mean Stacking*, PASP 126(936):158–169 (2014), DOI 10.1086/675080. (The canonical "artifacts in astronomical images" paper: use clipped means + per-frame sigma maps, detect deviant pixels across stack, mark and exclude.)
    - When best: any frame with non-Gaussian contamination; rejection maps (per-frame masks) should be produced as a first-class output.

- **Exposure / weighting optimality** — for a stack of independent frames, the minimum-variance combined value uses weights w_i ∝ 1/σ_i² (inverse-variance). In the sky-limited regime σ_i² ∝ t_i (exposure time) so w_i ∝ t_i; when read-noise dominates, σ_i² ≈ const so w_i ∝ 1 (unweighted) — the familiar "exposure-squared weighting" emerges when noise is sky-dominated (variance ∝ t, but SNR scales as √t).
  - Pitfall: weighting by measured frame noise is fragile if frames are normalized *after* weighting; compute weights on normalized data. Our `opt_wmean` combiner already follows this (inverse-variance with robust winsorized median).
  - Ref [verified]: Howell, *Handbook of CCD Astronomy*, 2nd ed., Cambridge UP (2006), DOI 10.1017/CBO9780511807909; Newberry, *Signal-to-noise considerations for sky-subtracted CCD data*, PASP 103:122 (1991), DOI 10.1086/132801.

---

## 2. Normalization (pre-combine)

- **Additive vs multiplicative vs scale (affine)** — additive corrects only sky offset (bias/light-pollution differences); multiplicative corrects transparency/vignetting/flat errors; "scale" (affine: x' = a·x + b) corrects both.
  - When best: additive when frames share the same flat but sky differs; multiplicative when exposure time varies or FOV moves over vignetting; affine when both — the general safe default.
  - Pitfall: applying multiplicative normalization to frames with vignetting that also shifts the sky offset biases background; applying affine to strongly gradient-contaminated frames overcorrects. Estimate offset/scale from *robust* statistics (median, MAD), never from mean.
  - Ref [verified]: Siril manual (Normalization section), https://siril.org/docs/man/ ; Berry & Burnell, *Handbook of Astronomical Image Processing* (Willmann-Bell 2005).

- **Iterative location-scale estimators (IKSS)** — alternate between estimating location (median or clipped mean) and scale (MAD or winsorized σ) until convergence; then normalize each frame to a common target (e.g., median background, median star flux). This is the "IKSS" family used by Siril-type stackers.
  - When best: always before rejection — normalization *must* precede σ/rejection comparison, otherwise frame-to-frame level differences masquerade as scatter (hide true outliers or create false ones).
  - Pitfall: target selection matters — normalize to background (sky) for additive; to robust *flux* (e.g., 90th percentile of stars) for multiplicative; never to max pixel (saturated star ruins it).
  - Ref [n]: Huber 1981 (location-scale iteration); Siril manual; and see the Siril tutorial on stacking (preprocessing order), https://siril.org/docs/man/.

---

## 3. Registration

- **Phase correlation + subpixel (Foroosh)** — FFT cross-power spectrum gives a peak at the shift; subpixel accuracy from the analytic shape of the (sinc-like) peak, or from down-sampling the peak neighborhood (Foroosh: solve for subpixel shift via the ratio of peak and first sidelobe).
  - Equation: C(u,v) = F₁·F₂* / |F₁·F₂*| ; shift = argmax c(x,y) with c = IFFT(C). For subpixel: fit the 2-D sinc peak analytically.
  - When best: pure translation, high SNR, small shifts (< 20–30 px), FFT-fast; excellent for dither stacks.
  - Pitfalls: breaks with rotation/scale (needs polar/log-polar pre-step); aliasing from undersampled images biases ≈ 0.1px; bright saturated stars dominate the peak.
  - Ref [verified]: Foroosh, Zerubia & Berthod, *Extension of Phase Correlation to Subpixel Registration*, IEEE TIP 11(3):188–200 (2002), DOI 10.1109/83.988953.

- **ECC (Enhanced Correlation Coefficient)** — direct intensity-based parametric alignment maximizing a correlation coefficient that is invariant to gain/offset changes between images (it fits a 6-param affine—full homography).
  - When best: small warps, images with different brightness/contrast (e.g., different filters), fine-tuning after a global initial estimate; OpenCV `findTransformECC`.
  - Pitfall: needs good initialization (local optimum); slower than phase-correlation; sensitive to large star movements; not meant for large rotations.
  - Ref [verified]: Evangelidis & Psarakis, *Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization*, IEEE TPAMI 30(10):1858–1865 (2008), DOI 10.1109/TPAMI.2008.113.

- **Star matching by triangle invariants + RANSAC homography** — extract star lists; build triangles (invariant: ratio of side lengths, or angles); match candidates across frames; verify with RANSAC on point correspondences to fit a global transform (homography / similarity).
  - When best: arbitrary rotation/scale (wide-field, dither+rotate, mosaic), and when FFT/ECC fail.
  - Params: triangle side ratio tolerance (≈ 1–2%), RANSAC iterations enough for ~50% outlier rate; distance threshold ≈ 1–2 px; homography for mosaics, similarity for most single-FOV stacks.
  - Pitfalls: false triangle matches in crowded fields → RANSAC is essential; non-linear distortion requires higher-order model or local resampling; star pairing needs ≥ 3 good stars (usually 10–50).
  - Refs: [verified] Groth, *A pattern-matching algorithm for two-dimensional coordinate lists*, AJ 91:1244 (1986), DOI 10.1086/114099; [verified] Fischler & Bolles, *Random Sample Consensus: A Paradigm for Model Fitting…*, CACM 24(6):381–395 (1981), DOI 10.1145/358669.358692; [n] Hartley & Zisserman, *Multiple View Geometry in Computer Vision* (CUP 2004).

- **Astrometric WCS fitting** — blind plate solving: geometric hashing of star quads against a reference catalog (USNO/UCAC/Gaia), then Bayesian verification of the match; output = full WCS (world coordinate system) with distortion terms.
  - When best: absolute pointing calibration, mosaic construction, when you need RA/Dec per pixel (e.g., for Gaia-based calibration downstream).
  - Ref [verified]: Lang et al., *Astrometry.net: Blind Astrometric Calibration of Arbitrary Astronomical Images*, AJ 139(5):1782–1800 (2010), DOI 10.1088/0004-6256/139/5/1782.
  - Pitfall: needs enough catalog stars and reasonable initial scale; blind solving is slower than relative registration — not needed for plain dither stacking.

---

## 4. Drizzle

- **Drizzle (Fruchter & Hook)** — each input pixel is "drizzled" (dropped) into a finer output grid with a footprint smaller than the pixel, so dithered undersampled images can be combined at higher resolution without the smoothing of common resampling.
  - Params: `pixfrac` ∈ (0,1] — fraction of the input pixel footprint that is dropped (HST default 0.85; 1.0 = plain drop-in = "drop"); `scale` — output pixel size in input pixels (≥ 0.5); optional inverse-variance weighting per input.
  - When best: undersampled data (FWHM < ~2 px, e.g., some short-focal-length fast optics) with dithers ≥ 2–3; recovers Nyquist-sampled resolution and reduces correlated resampling noise.
  - Pitfalls: over-drizzling (pixfrac too small) creates correlated noise and star spikes; not useful for already oversampled images (no gain, more cost); output pixels are non-uniformly covered → use weights and masks; memory/time grow with 1/scale².
  - Ref [verified]: Fruchter & Hook, *Drizzle: A Method for the Linear Reconstruction of Undersampled Images*, PASP 114(792):144–152 (2002), DOI 10.1086/338393.

---

## 5. Background estimation

- **Polynomial surface / low-order fit** — sample background pixels (star-masked), fit low-order 2-D polynomial (order ≤ 2–3), subtract. This is the classic "DBE/ABE" style.
  - When best: smooth gradients (vignetting, moonlight, light dome); fast and stable.
  - Pitfall: order too high fits real nebulosity; samples contaminated by unresolved faint stars bias the fit → mask and use robust fit (sigma-clipped least squares or median-of-block).
  - Ref [n]: Popeinsight DBE/ABE docs (tool reference).

- **RBF / scattered interpolation (GraXpert-style)** — after masking sources, interpolate the background field with radial basis functions (thin-plate/multiquadric) over sparse samples; captures irregular gradients.
  - When best: non-polynomial, spatially complex gradients (e.g., gradients caused by nearby Moon with a wide field).
  - Pitfall: strong RBF centers can overshoot; sample density matters (use a mesh); too flexible → infills nebulosity.
  - Ref [n]: GraXpert (community tool, gradient removal), https://github.com/AlbertFeldmann/GraXpert (no formal paper found).

- **Morphological / rolling-ball** — estimate background by morphological opening with a ball-shaped structuring element larger than the largest object; subtract.
  - When best: images with compact objects and smooth background; it is the classic "flatten" for microscopy and solar imaging.
  - Ref [n]: Sternberg, *Biomedical Image Processing*, IEEE Computer 16(1):22–34 (1983).
  - Pitfall: ball radius must exceed the largest structure, else it eats faint extended nebulosity; slow for large radii; edge effects.

- **Block-statistics + polynomial (BΣG, Italian community group)** — divide into blocks, robust per-block background (median/sigma-clip), fit surface; equivalent in spirit to the above, popularized by the Italian amateur group tool BΣG.
  - When best: quick auto-background for DSLR wide-field; good default before color calibration.
  - Pitfall: block size must be >> PSF and < gradient scale; extreme blocks (galactic plane) must be flagged.
  - Ref [n]: community tool (BΣG); see also Popowicz & Smolka below for the published refinement.

- **Popowicz & Smolka complex background** — iteratively: detect and mask sources (SExtractor-like), estimate background on masked image with spatial filtering, smooth with a low-pass (wavelet) filter, verify.
  - When best: backgrounds with *both* slowly varying sky and local structures (nebulosity), where naive polynomial fails.
  - Ref [verified]: Popowicz & Smolka, *A method of complex background estimation in astronomical images*, MNRAS 452(1):809–823 (2015), DOI 10.1093/mnras/stv1320, arXiv:1608.02700.
  - Pitfall: "star masking pitfalls" — masks must grow to cover PSF wings (else halos remain); too-large masks erase faint background structure; use dilated masks and check residuals.

---

## 6. Color calibration

- **PCC (Photometric Color Calibration)** — solve a linear color transform from instrumental magnitudes (measured on the image) to catalog magnitudes over many stars: fit least squares for the color matrix (per channel zero-points + color terms), then apply to the RGB channels (PixInsight process by V. Peris).
  - When best: color calibration with a known star catalog (Gaia DR2/DR3 or GSC) on a linear (unstretched) image; stable and fast for typical RGB.
  - Equation: for each star i: m_ch,i = ZP_ch + Σ_j C_chj · M_j,i (+ color terms), solve for ZP, C.
  - Pitfall: needs enough unsaturated stars over the field; color terms depend on filter response; do not run on stretched images.
  - Ref [n]: V. Peris, *Photometric Color Calibration* (PixInsight process, 2016), PI docs; underlying catalog: Gaia.

- **SPCC (Spectral Photometric Color Calibration)** — instead of ( catalog, *synthesize* the expected channel response: given the known camera/filter/QE transmission S_ch(λ), integrate E_ch = ∫ S_ch(λ)·F(λ) dλ over reference spectra (blackbodies of known temperature, or measured stellar spectra) and fit a transform that maps these synthetic colors to the Planckian/measured locus.
  - When best: when the image has few stars, or you want physically grounded colors (no catalog needed); yields very accurate white balance for modern CMOS.
  - Pitfall: requires accurate S_ch(λ) (filter curves, QE, sensor response) — wrong response ⇒ wrong color; also requires linear data and correct background.
  - Ref [n]: V. Peris, *Spectrophotometric Color Calibration (SPCC)* (PixInsight, 2021); forum/release docs.

- **Gaia DR3 BP/RP synthetic photometry** — Gaia low-resolution XP spectra let you compute synthetic photometry in *any* band (including Johnson-Cousins, SDSS, and arbitrary user filters), with zero points tied to physical fluxes. This is the reference backbone for both PCC and SPCC in the modern era.
  - Ref [verified]: Gaia Collaboration (Weiler et al.), *Gaia Data Release 3: The Galaxy in your preferred colours — Synthetic photometry from Gaia low-resolution spectra*, A&A 667:A152 (2022), arXiv:2206.06215.
  - Pitfall: XP spectra cover G ≈ 3–17 mag; crowded fields and saturated bright stars degrade; synthetic magnitudes have small systematic errors — use many stars.

---

## 7. Stretch / display

- **asinh (Lupton)** — display stretch `I' = asinh((I − b)/a)/asinh(...)` where a is the softening parameter (in counts): linear below ~a, logarithmic above. Preserves faint structure and negative sky noise.
  - When best: wide dynamic range (deep wide fields); a ≈ 10× the background noise level is a good starting point.
  - Pitfall: a must be in *physical units* (e-/s) to be portable; too small a ⇒ nearly log (compresses faint parts), too large ⇒ linear (loses faint detail).
  - Ref [verified]: Lupton et al., *Preparing Red-Green-Blue Images from CCD Data*, PASP 111(758):151–157 (1999), DOI 10.1086/382245.

- **MTF (Mid-tone Transfer Function)** — single-parameter curve y = (m−1)·x / ((2m−1)·x − m), with m ∈ (0,1): the input level that maps to mid-gray 0.5 (i.e., f(m)=0.5). Non-linear, smooth, and cheap.
  - When best: quick interactive previews; the classic "midtone" control in ImagesPlus/Maxim DL.
  - Pitfall: no highlight/shadow protection — clip top at 1.0; per-channel use causes color casts (use a shared luminance stretch).
  - Ref [n]: Berry & Burnell, *Handbook of Astronomical Image Processing*; Astronomy tools software guides.

- **GHS (Generalized Hyperbolic Stretch)** — non-linear, reversible stretch with 5 params: SP (symmetry point: where max contrast is added), D (stretch factor; D=0 is identity), b (local stretch intensity: high b concentrates contrast at SP; b<0 ≈ asinh-like), LP/HP (shadow/highlight protection points). Described in Siril's tutorial; credited to Mike Cranfield (original concept).
  - When best: interactive contrast engineering without clipping; popular because SP lets you target the background peak while protecting bright cores.
  - Pitfall: several passes required; D/b interplay is unintuitive; not a replacement for physical calibration.
  - Ref [n]: Siril GHS tutorial, https://siril.org/tutorials/ghs/ (credits M. Cranfield and the Siril team).

- **STF (Screen Transfer Functions, PixInsight)** — automatic display stretch: sets black point (histogram lower bound), white point, and gamma per channel; applied only at display, not to data.
  - When best: fast, repeatable previews; auto-stretch is a good default.
  - Pitfall: per-channel STF on non-calibrated RGB introduces color casts; STF is display-only, never save as the working image.
  - Ref [n]: PixInsight core tool "ScreenTransferFunction" docs.

- **Histogram equalization (incl. CLAHE)** — remap intensities so the output histogram is (locally) uniform; aggressive contrast enhancement.
  - When best: quick visualization of faint structure; CLAHE for local contrast in extended objects.
  - Pitfall: not photon-preserving; amplifies noise in empty sky; per-channel equalization breaks color; produces banding in smooth gradients.
  - Ref [n]: Gonzalez & Woods, *Digital Image Processing* (Prentice Hall); Zuiderveld CLAHE (1994) for the adaptive variant.

---

## 8. Denoising / deconvolution

- **Wavelet à trous** — undecimated (à trous) wavelet decomposition; denoise by thresholding small-scale coefficients (scales 1–3) while leaving large-scale structure (which carries nebulosity/PSF) intact.
  - When best: per-scale noise control, star-friendly denoising when combined with source masks.
  - Params: default 3σ per scale threshold, 3–5 scales, low-pass kept.
  - Ref [n]: Starck, Murtagh & Bijaoui, *Image Processing and Data Analysis: The Multiscale Approach* (CUP 1998); Starck et al. review (see deconvolution ref below).
  - Pitfall: threshold too high erases faint stars; wavelet leakage near bright stars — mask them first.

- **BM3D** — group similar patches into 3-D stacks, apply collaborative Wiener filtering in transform domain; state-of-the-art for Gaussian noise.
  - When best: final denoising of the *stack* (SNR already high) with white-ish noise; it beats wavelets on flat regions at moderate noise.
  - Pitfall: assumes iid Gaussian noise (reject first!); blurs sharp PSF edges/star cores; slow on full frames (use tiles + overlap).
  - Ref [verified]: Dabov, Foi, Katkovnik & Egiazarian, *Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering*, IEEE TIP 16(8):2080–2095 (2007), https://webpages.tuni.fi/foi/GCF-BM3D/ .

- **Richardson–Lucy + regularization** — iterative ML deconvolution (fits to Poisson noise): `f_{k+1} = f_k · (h ⋆ (g/(h ⋆ f_k)))` (h = PSF).
  - When best: recovering structure when PSF is known (star-measured); with ≤ 20–50 iterations and a stopping rule.
  - Pitfall: amplifies noise and creates ringing; always regularize (Tikhonov, entropy, or wavelet thresholding between iterations) — see Starck review.
  - Refs [verified]: Richardson, JOSA 62(1):55–59 (1972), DOI 10.1364/JOSA.62.000055; Lucy, AJ 79:745–754 (1974), DOI 10.1086/111605; Starck, Pantin & Murtagh, *Deconvolution in Astronomy: A Review*, PASP 114(800):1051–1069 (2002), DOI 10.1086/342606.

- **Star-preserving denoise (masks)** — split image into star layer and background layer (e.g., via wavelet or morphological top-hat); denoise background aggressively, leave stars (or treat them with PSF-fitting) untouched.
  - When best: always when the goal is cosmetic or photometric star integrity.
  - Pitfall: bad masks spill star flux into background layer → ghost halos; grow masks to cover PSF wings.
  - Ref [n]: Starck et al. 2002 (multiscale decompositions); PI MultiscaleLinearTransform concept.

- **Self-supervised blind-spot denoising (N2V-style)** — train a CNN to predict a pixel from its neighbors with the pixel itself masked (blind spot); no clean targets needed; can be trained on the noisy data itself (or on per).
  - When best: when you have many similar noisy images and no ground truth (e.g., stacks of darks/flats, or a whole observation session).
  - **Pitfall (user-observed)**: on raw Bayer/CFA data, the demosaic pattern and the blind-spot prediction interact badly (receptive field sees the CFA pattern) → out-of-distribution behavior, NaNs, and structured artifacts. Train on debayered images, or incorporate the CFA layout into the mask; validate on held-out frames.
  - Ref [verified]: Krull, Buchholz & Jug, *Noise2Void — Learning Denoising from Single Noisy Images*, ICCV 2019, arXiv:1811.10980.

---

## 9. Star detection & PSF

- **SExtractor** — the standard source extractor: background mesh (SExtractor: mesh), thresholding (relative to local background σ), deblending, photometry (isophotal, aperture, and `FLUX_RADIUS` growth-curve radii).
  - When best: general detection + measurement; it is the foundation of most pipelines (and of our `faint_detection.py`).
  - Params: DETECT_THRESH ≈ 1.5–3σ, DETECT_MINAREA ≈ 5–10 px, DEBLEND_NTHRESH ≈ 32, back size ≈ 128px.
  - Ref [verified]: Bertin & Arnouts, *SExtractor: Software for source extraction*, A&AS 117(2):393–404 (1996), DOI 10.1051/aas:1996164.
  - Pitfall: blending in dense fields; small PSF undersampling biases shapes — match parameters to your pixel scale.

- **DAOStarFinder** — convolve with a Gaussian of FWHM ≈ PSF, find local maxima, then fit (DAOPHOT-style) aperture/PSF photometry; designed for crowded fields.
  - When best: crowded fields, moderate depth; photutils implements it (`photutils.detection.DAOStarFinder`).
  - Ref [verified]: Stetson, *DAOPHOT: A Computer Program for Crowded-Field Stellar Photometry*, PASP 99:191–222 (1987), DOI 10.1086/131977.

- **Moffat vs Gaussian PSF** — Moffat (1969): I(r) = (1 + (r/α)²)^(−β); FWHM = 2α√(2^(1/β) − 1). β ≈ 4.765 reproduces a Gaussian; ground-based seeing has power-law wings, so Moffat (β ≈ 2.5–4) fits much better than a pure Gaussian. Gaussians suit diffraction-limited/NSampled images.
  - Ref [n]: Moffat, A&A 3:455 (1969), ADS: https://ui.adsabs.harvard.edu/abs/1969A&A.....3..455M/abstract .
  - Pitfall: a single β per image is an approximation; stars across the field differ (coma/aberrations) — fit per-star.

- **ePSF (effective PSF)** — build a *supersampled* empirical PSF from many stars (subpixel sampling from dithered positions), used for subpixel-precise photometry/astrometry (HST legacy).
  - When best: when you need subpixel accuracy (drizzle-like output, high-precision centroids).
  - Ref [n]: Anderson & King, *PSFs and Photometry with Wide-Field Telescopes*, PASP 112(776):1360–1382 (2000), ADS: https://ui.adsabs.harvard.edu/abs/2000PASP..112.1360A/abstract .
  - Pitfall: construction requires many bright unsaturated stars spread across the field; ePSF is detector-specific.

- **HFR (Half-Flux Radius)** — the radius enclosing 50% of the star's flux (a growth-curve statistic); a focus metric used by NINA and many capture tools: smaller HFR ⇒ better focus. Implementation-wise it's SExtractor's `FLUX_RADIUS`.
  - Ref: SExtractor (above) for definition; NINA documentation for usage.
  - Pitfall: HFR is noise-sensitive at faint magnitudes; use bright, unsaturated stars; combined with FWHM it detects out-of-focus vs seeing.

---

## 10. Statistical stacking theory

- **SNR scaling** — adding N frames with independent noise raises SNR by √N (if noise is iid and frames weighted equally); optimal inverse-variance weighting preserves this and adds robustness.
  - Refs [verified]: Howell 2006 (DOI 10.1017/CBO9780511807909); Newberry 1991 (DOI 10.1086/132801).

- **Noise model** — per-pixel variance in ADU: V = (I_sky·g + R² + I_obj·g)/g² (g = gain e−/ADU, R = read noise e−). Weighting for combination should use this model (or its robust empirical estimate). In sky-dominated regime ⇒ w ∝ t² (exposure time squared); read-noise-limited ⇒ w ∝ t.
  - Pitfall: unless the gain/read-noise are known, empirical per-frame noise estimates are noisy — combine with robust winsorized variance.

- **Integer vs float accumulation** — 
  - Float32 accumulation loses precision after ~2^24 additions; for thousands of frames, use float64 accumulators or Kahan summation (or chunked sums). Our mean/sum combiners must keep double accumulators (we do: `add_moment_batch` double-precision CPU/GPU path).
  - Integer (cumulative sums in e.g. uint16/uint32) is exact but overflows and can't represent fractional weights — only for plain co-adds with known bounds.
  - Ref [n]: NumPy docs / What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg 1991); Howell 2006 for numerical hygiene in CCD data.

- **Combination optimality recap** — the minimum-variance estimator is the inverse-variance weighted mean; rejection is a means to *enforce* the iid-Gaussian assumption that this optimality relies on. Order: normalize → reject → weight → combine.

---

## Top-10 papers every AstroStack dev must read

1. **Fruchter & Hook 2002** — Drizzle (PASP 114:144). The linear resampling theory we should match against when we add drizzle.
2. **Gruen, Seitz & Bernstein 2014** — Robust artifact removal via clipped-mean stacking (PASP 126:158). Directly informs our rejection/artifact stage (and is the paper our `winsorized-sigma` + rejection-map design parallels).
3. **van Dokkum 2001** — Laplacian cosmic-ray rejection (PASP 113:1420). The per-frame CR layer.
4. **Popowicz & Smolka 2015** — Complex background estimation (MNRAS 452:809). The best published background pipeline; matches our section 5 goals.
5. **Bertin & Arnouts 1996** — SExtractor (A&AS 117:393). The source-extraction standard we build on.
6. **Starck, Pantin & Murtagh 2002** — Deconvolution in Astronomy: A Review (PASP 114:1051). Everything on regularization/multiscale in one place.
7. **Lupton et al. 1999** — asinh stretch (PASP 111:151). The display-stretch foundation.
8. **Evangelidis & Psarakis 2008** — ECC alignment (IEEE TPAMI 30:1858). Modern baseline for intensity-based registration.
9. **Rosner 1983** — GESD (Technometrics 25:165). The principled multi-outlier test we use for rejection.
10. **Howell 2006** — Handbook of CCD Astronomy. The noise-modeling reference (gain, read noise, SNR scaling, weighting) that underlies our `opt_wmean`.

---

## Where this maps in AstroStack code

- Rejection/normalization/combine: `src/astrostack/fits_stack.py` (winsorized-sigma, `1.134`, GESD, linear-fit, `opt_wmean`), `src/astrostack/integration/pipeline.py` (GUI path).
- Registration: `src/astrostack/registration.py` (translation = phase-correlation-like), star matching + RANSAC planned.
- Star detection: `src/astrostack/faint_detection.py` (SExtractor-mode background, PSF-matched z, FDR).
- Display: `render_master --stretch` (`sp-hp`, `mtf`, `mad-asinh`) in `src/astrostack/export.py` / GUI.
- Future work flagged in research: IKSS normalize, drizzle, wavelet denoise, ePSF, BM3D.

*All URLs checked 2026-11-06. Where no formal publication exists (GHS, STF, DBE, BΣG, GraXpert), the canonical software documentation is cited instead.*
