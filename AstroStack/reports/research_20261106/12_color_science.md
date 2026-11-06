# 12. Color Science for Astrophoto Processing — Research Digest

- Date: 2026-11-06
- Scope: implementable math for photometric color calibration + display color management in AstroStack.
- Verified references (checked during this research; see §7 for citation notes):
  - Montegriffo et al. 2022, "Gaia Data Release 3: The Galaxy in your preferred colours. Synthetic photometry from Gaia low-resolution spectra", A&A 666, A158 (arXiv:2206.06215). Source of the synthetic-photometry equations quoted in §1.2.
  - Lupton et al. 2004, "Preparing Red-Green-Blue Images from CCD Data", PASP 116, 133 (DOI 10.1086/382245). asinh stretch.
  - Carrasco et al. 2023, "Photometric Catalogue for Space and Ground Night-Time Remote-Sensing Calibration: RGB Synthetic Photometry from Gaia DR3 Spectrophotometry", Remote Sensing 15, 1767 (arXiv:2303.14147). RGB synthetic photometry from Gaia XP coefficients.
  - PixInsight GHS script (mikec1485/GHS v2.2.8, source inspected): stretch engine = mtf(·) rational mid-tone function, §4.4.
  - Evans et al. 2018 (A&A 616, A4, Gaia DR2 photometry), Riello et al. 2021 (A&A 649, A3, EDR3 photometry), Bohlin 2014 (Vega SED), Siegel 1982 (repeated median), Theil 1950 / Sen 1968 (Theil-Sen), Young 1992 (CCD transformation equations), ITU-R BT.709, IEC 61966-2-1 (sRGB), CIE 15 (Lab/ΔE), Lindbloom color science (Bradford), Ohno 2013 (CCT).
  - **Citation correction**: "Weiler et al. 2022, A&A 666, A158" could not be verified: A&A 666 A158 is Koucky et al. (millimetre-wave spectroscopy), and no paper titled "Gaia Data Release 3: The first Gaia catalogue of synthetic photometry" exists in Crossref/OpenAlex (Oct 2022 A&A issue fully enumerated, 199 items; 2022 A&A sweep of 1000+ titles; arXiv author search). The formulas usually attributed to that citation are in practice the DPAC synthetic-photometry formalism (Montegriffo et al. 2022) — use that as the reference. Exact B/V/R/I polynomial coefficients should be pulled from the Gaia GSPC tables (VizieR J/A+A/666/A158 is NOT it; use the GSPC catalog tables published with Montegriffo et al. 2022, or compute at runtime with GaiaXPy passbands, see §1.3).

---

## 1. Photometric color calibration math

### 1.1 Instrumental magnitudes, zero points, color terms

For a star measured in filter X, instrumental magnitude (CCD, photon-counting):

```
m_X,inst = -2.5 log10(N_X)        # N_X = background-subtracted ADU count (after bias/dark/flat)
```

The relation to a standard system (e.g. Johnson-Cousins BVR) per field is, to first order:

```
B_std = B_inst + Z_B + c_B·(B - V)_std
V_std = V_inst + Z_V + c_V·(B - V)_std
R_std = R_inst + Z_R + c_R·(V - R)_std
I_std = I_inst + Z_I + c_I·(V - I)_std
```

with a per-observation zero point Z_X (includes exposure/optics/atmosphere) and per-band color term c_X (extinction + filter mismatch; ~0.05–0.3 typically for broadband filters). Solve jointly over calibration stars — see §1.4. (Young 1992 formalization; Siril/Siril PCC and NINA follow the same scheme.)

When only relative **color calibration** is needed (not absolute photometry), the constant offset Z_X cancels: only the *ratios* between bands matter, so it reduces to per-channel gain fitting (§2).

### 1.2 Gaia DR3 synthetic photometry — the DPAC formalism (verified equations)

For any passband with spectral response function S(λ) (photon- or photonic-response curve, **including QE of the detector**), the synthetic flux of a source with SED f(λ) (energy flux per wavelength, W m⁻² nm⁻¹) is (Montegriffo et al. 2022, Eq. 2):

```
<f> = ∫ f(λ)·S(λ) dλ  /  ∫ S(λ)·(c/λ) dλ        (2)
```

The (c/λ) factor in the denominator = photon weighting: this is the correct count for photon-counting detectors (CCDs/CMOS). For an energy-integrating detector drop the (c/λ) factor in the denominator.

Magnitude (Eq. 3):

```
mag = -2.5 log10 <f> + ZP                                    (3)
```

Zero points (Eqs. 4–5):

```
ZP_VEGAMAG = +2.5 log10 <f_ref> + V_ref      (V_ref = reference SED magnitude,  (4)
             e.g. A0V star with V=0.0 per Riello+2021, or Alpha Lyrae SED
             (Bohlin 2014) with V = 0.03)
ZP_AB      = -56.10                         (f in W m⁻² nm⁻¹, λ in nm)      (5)
```

Gaia XP spectra are stored as coefficient vectors; the continuous SED is (Eq. 6):

```
f_XP(λ) = Σ_{i=1}^N b_i·XP_i(λ)                                    (6)
```

(use `gaiaxpy` for this at runtime; BP/RP bases + covariance shipped by DPAC). RGB synthetic photometry for *display/calibration standards* can be produced directly from these coefficients with **sRGB-like passbands** (Carrasco et al. 2023; bands derived from 28 real cameras by Cardiel et al. 2021a). This is the recommended way for AstroStack: bypass hand-tuned polynomial conversions, compute band fluxes at runtime.

### 1.3 Practical path to B,V,R,I from Gaia, for Calibration stars

Three options, in order of preference:

1. **GaiaXPy synthetic photometry** (open source, GPL): reconstruct f_XP(λ) from XP coefficients and integrate against JKC passbands (Bessell 1990/2005 curves shipped with GaiaXPy) using Eqs. (2)–(4) with the JKC VEGAMAG zero point. Most accurate (few mmag).
2. **GSPC catalog magnitudes**: Gaia DR3 synthetic photometry table (available via Gaia archive TAP `gaiadr3.synthetic_photometry_gspc`) already contains B,V,R,I for 2.2×10⁸ sources — simply query star's synthetic B,V,R,I. (For bright calibration stars, uncertainty ~ few mmag; validated at 2.5 mmag vs Hipparcos Hp/BT/VT.)
3. **Polynomial color transforms** (the "Weiler-style" approach): fit m_X - G = P_X(GBP-GRP), degree n (usually n=3–5 for wide bands; residuals grow at the color extremes). Caveat: do NOT hardcode unverified coefficients; fit them at runtime from the in-field Gaia catalog if you implement this (a linear fit per field is anyway what the robust method needs, §1.4).

### 1.4 Robust estimation of zero points + color terms

**Model.** For each calibration star k and band X: `y_k = m_X,inst,k − m_X,cat,k = Z_X + c_X·(color)_k + e_k`.

**Robust regression (recommended): Theil-Sen.** For pairs of points (x_i,y_i),(x_j,y_j), slope s_ij = (y_j−y_i)/(x_j−x_i). Estimate:

```
c_X = median_{i<j} s_ij
Z_X = median_i ( y_i − c_X·x_i )
```

Iterate once with 3σ clipping on residuals to remove outliers. For a *repeated median* (Siegel 1982) — more robust to up to 50% contamination:

```
c_X = median_i ( median_j≠i  s_ij )
```

(Both are O(n²) naive; the Theil-Sen slope can be done in O(n log n) via a rotating-line algorithm; n≈100–500 stars is fine with O(n²) vectorized numpy for AstroStack.)

**Weighted least-squares alternative** (when outlier fraction is small): minimize Σ_k w_k (y_k − Z − c·x_k)² with w_k = 1/(σ_inst,k² + σ_cat,k²), σ_inst ≈ 1.0857/SNR_k; solve the 2×2 normal equations; then sigma-clip at 3σ and re-fit (2 iterations).

**Star selection criteria (defaults).** Apply **all** of these:
- Un-saturated: peak ADU < 0.6 × linearity limit (well depth × linearity fraction; if unknown use < 60% of 65 535 for 16-bit).
- SNR > 100 per band (photometric error < ~11 mmag); prefer SNR > 250.
- Not saturated in *any* of the used bands; reject stars within 3× FWHM of a brighter saturated star (halo contamination).
- Color window: e.g. 0.2 < (B−V) < 1.6 if B,V used (avoid both ultra-blue and very red stars where polynomial/linear color terms degrade); for RGB-only calibration use 0.2 < (G_BP−G_RP)_Gaia < 1.8.
- Non-variable: use `phot_variable_flag == "NOT_AVAILABLE"` or cross-check duplicates; reject stars with `duplicated_source == True` unless parallax consistent.
- Clean photometry flags: `phot_bp_rp_excess_factor` < 1.4 (avoid blended/duplicated photometry), `visibility_periods_used >= 8`.

**Error propagation.** Magnitude error:

```
σ_m ≈ (1.0857/SNR)   (shot noise + readout + sky in quadrature)
```

Zero-point uncertainty after fit over n stars with residual scatter s:

```
σ_Z ≈ s / sqrt(n),   σ_c ≈ s / sqrt(Σ (x_k − x̄)²)
```

Combine neural color-uncertainty into final per-channel gains: `σ_{gain i} ≈ √(σ_Z_i² + c_i²σ_color²)`; report the fitted residual RMS per band — it is the single best diagnostic of calibration quality (expect < 0.02 mag for good fields).

---

## 2. SPCC math (spectrophotometric color calibration)

**Idea** (Peris/PixInsight SPCC; same physics as §1.2): compute for each calibration star the *expected* electron count per channel from a known SED, then solve per-channel multiplicative gains g_R,g_G,g_B so observed counts match expectation across stars.

### 2.1 Synthetic channel response

For channel i (R, G, B) and star SED f(λ), the expected signal in the same exposure scale is:

```
E_i = K · ∫ f(λ)·R_i(λ)·(λ/hc) dλ      (photon counting; R_i = system response)
R_i(λ) = T_filter,i(λ)·QE(λ)·T_atm(λ)·T_optics(λ)
```

where K absorbs exposure time, aperture, gain (same for all channels → cancels in ratios). T_atm(λ) = exp(−τ(λ)·A) with A airmass and τ the optical-depth curve (see defaults below). Chromatic extinction across passbands changes the ratio by up to ~10% between B and I at A=1.5; **always model it**.

Available SEDs for calibrators (in order of preference):
1. Gaia XP spectra (reconstructed with Eq. 6) — best, per-star, no model dependence.
2. Synthetic stellar atmosphere grid (PHOENIX/Castelli-Kurucz) keyed by (Teff, log g, [Fe/H]) from Gaia (e.g. `Teff`, `logg`, `mh` in gaiadr3.astrophysical_parameters).
3. Blackbody at Teff (adequate for broad-band RGB; reddening must be corrected).

### 2.2 Gain fit

Let observed counts per star/channel be o_{ik}. Compute expected ratios r_{ik} = E_{ik}/E_{iG} normalized to the G channel. Then minimize:

```
min Σ_i Σ_k [ ln o_{ik} − ln g_i − ln E_{ik} ]²   →   g_i = exp( mean_k (ln o_{ik} − ln E_{ik}) )
```

i.e. the per-channel gain is the geometric mean of (observed/expected) over stars (equivalently a robust median — use median instead of mean to kill outlier stars). Final normalization: g_G ≡ 1, g_R, g_B relative; the calibrated linear image is `L_i = o_i / g_i`. For a G2V (solar-type) reference star this guarantees R=G=B by construction (§3.3); under the blackbody option the same follows for the chosen Teff.

### 2.3 Instrument response estimation (how to get QE·filter·optics)

- **Vendor data**: sensor QE curve from manufacturer (e.g. Sony/IMX plots; also free sources like ZWO/QHY published QE), filter transmission curves from filter vendor (or spectrometer measurement), optics transmission ~0.9–0.95 broadband, plus **sensor IR-cut filter** (often inside the camera housing; critical in R/I overlap).
- **Empirical estimate (no vendor curves)**: image the zenith sky or a solar-type star field, solve for QE(λ) as a smooth B-spline assuming a model atmosphere and a known solar-type SED; or use the classic "color-term regression": fit per-channel polynomial multipliers over a wide color range of stars — this is effectively what §1.4's color terms give you.
- **Atmosphere defaults**: for photometric night at airmass A: τ_B≈0.25, τ_V≈0.18, τ_R≈0.13, τ_I≈0.09 mag/airmass (standard values); with T_atm(λ) interpolated; for SPCC compute extinction per channel as -2.5log10(T_atm,i).

### 2.4 Typical accuracy

With Gaia XP SEDs and measured response curves: channel gains repeatable to ~1–3% across nights; residual star-to-star scatter in (G−V) after calibration ~5–20 mmag. Dominant errors: response-curve mismatch (purple/red bias), imperfect extinction model, and residual background gradients. If QE/filters are only rough, expect ±5% white-balance error (visually: a subtle tint, usually acceptable, but measurable by ΔE on stars).

---

## 3. Blackbody locus & white balance

### 3.1 Planckian locus in CIE chromaticity

Planck spectral radiance:

```
B_λ(T) = (2hc²/λ⁵) · 1/(exp(hc/λkT) − 1)
```

Chromaticity of a blackbody of temperature T:

```
X(T) = k∫ B_λ(T) x̄(λ) dλ,  Y(T) = k∫ B_λ(T) ȳ(λ) dλ,  Z(T) = k∫ B_λ(T) z̄(λ) dλ
x = X/(X+Y+Z), y = Y/(X+Y+Z)       (CIE 1931 2° CMFs; use 5 nm sampled tables)
```

In *camera RGB* space the locus is the set of (R,G,B) ratios produced by Planckian SEDs through your measured response R_i(λ) — compute directly with §2.1's integrals. For stars this is the **stellar locus** (curved; Teff→color monotonic only after correcting reddening).

### 3.2 Correlated color temperature (CCT)

McCamy (1992) cubic approximation from xy:

```
n = (x − 0.3320)/(0.1858 − y)
CCT ≈ −449n³ + 3525n² − 6823.3n + 5520.33   (K; good for daylight-ish 2000–10000 K, ±~10 K mid-range)
```

More accurate: Ohno (2013) — bisect the Planckian locus in u′v′ (CIE 1976 UCS) and interpolate between the two bracketing iso-temperature lines. For AstroStack a 1 nm-table of x,y vs T (3000–20000 K) precomputed at build time is the pragmatic choice; McCamy for quick estimates.

### 3.3 Chromatic adaptation (white-point transforms)

Goal: map camera RGB of an unknown illuminant → reference illuminant (e.g. D65) preserving perceived neutrals. Two standard methods operating on a cone space:

**Von Kries** (diagonal scaling in LMS):

```
[L;M;S] = M_vk · [X;Y;Z]
L' = L·(L_w,target/L_w,source),  M' = M·(M_w,target/M_w,source),  S' = S·(S_w,target/S_w,source)
[X';Y';Z'] = M_vk⁻¹ · [L';M';S']
```

**Bradford** (recommended; more accurate, standard in ICC workflows): same structure with M_Bradford:

```
M_Bradford = [0.8951, 0.2664, -0.1614;
             -0.7502, 1.7135,  0.0367;
              0.0389, -0.0685,  1.0296]

M_Bradford⁻¹ = [ 0.9869929, -0.1470543,  0.1599627;
                 0.4323053,  0.5183603,  0.0492912;
                -0.0085287,  0.0400428,  0.9684867]
```

White points (x,y): D65 = (0.3127, 0.3290) → XYZ (0.95047, 1, 1.08883); D50 = (0.3457, 0.3585) → (0.96422, 1, 0.82521); illuminant A = (0.44757, 0.40745).

In AstroStack, apply adaptation in *camera RGB* space (not XYZ) when the camera-to-XYZ matrix is unknown: adapt in LMS of the response space using the source white (the white point of the calibrated image = the G2V/blackbody reference that was set neutral in §2.2) and target white (D65).

### 3.4 White-point pitfalls

- **Do not balance to background sky** — it is not neutral (often blue H-α/gradient polluted) and will tint stars.
- Balancing to a G2V star is the safe default; a blackbody locus-based "daylight" white point (T≈5500–6500 K) is equivalent within ~1–2% and matches the human expectation.
- If you balance to D65 while the target is a *corrected stellar-color* image intended for scientific display, star colors shift (a K0 star is ~5000 K; forcing it to D65 is fine only for aesthetics).
- Reddening: interstellar extinction reddens stars; for photometric calibration perform the fit in a reddening-robust color, or restrict to high Galactic latitude field stars (|b|>20°), or correct E(B−V) per star from dust maps (e.g. `SFD`/`Bayestar` via `dustmaps` package).

---

## 4. Stretch color preservation

### 4.1 Problem

Any per-channel nonlinear stretch breaks the ratio R:G:B found at calibration → color casts, star-core desaturation (if the stretch clips highlights per channel), and hue shifts. All methods below preserve color ratios by construction.

### 4.2 asinh stretch (Lupton et al. 2004) — exact form

For pixel value x (in units where ~1 ≈ sky noise), softening a and black level b:

```
y = asinh(a·(x − b)) / a          (then rescale [min,max] → [0,1] for display)
```

Properties: linear for |a(x−b)|<<1 (slope 1), logarithmic at high end; a ≈ (1–2)/σ_bg puts background near the linear toe, keeping noise Gaussian-ish; a large (=3–10/σ_bg) pushes more into the asymptotic range (fainter nebula contrast). Recommended defaults: `a = 2/σ_bg`, `b = -2σ_bg` (black level below background), then linearly rescale the 0.1–99.9 percentile to 0–1.

**Ratio-preserving RGB application** (the correct way to keep calibrated colors):

```
L = 0.2126·R + 0.7152·G + 0.0722·B        (linear light)
L' = asinh(a·(L − b))/a
scale = L'/L   (with guard: if L < ε use scale = dL/dL at ε)
R' = R·scale, G' = G·scale, B' = B·scale
```

This maps luminance nonlinearly while *multiplying* all channels by the same factor → exact hue/chroma-ratio preservation (up to the ε guard), including at star cores: the asinh tail compresses but never clips (no desaturation from clipping). **Do not** apply per-channel asinh — it changes color balance as a function of brightness (esp. in the blue, already the weakest channel).

### 4.3 Shared-luminance vs per-channel — when per-channel is safe

- Shared-luminance ratio-preserving stretch (above): always safe; default.
- Per-channel stretch is safe only when (a) data are color-calibrated, (b) broadband continuum sources dominate, (c) the same stretch parameters are used and the target is *relative display* not quantitative color — and still it changes star colors with brightness; not recommended as default.
- For narrowband/emission-line images (H-α, O-III) per-channel (or per-filter) stretching is the norm because channels are independent signals — ratio preservation is meaningless there. AstroStack's narrowband path should branch per-filter.

### 4.4 GHS (Generalized Hyperbolic Stretch) — verified engine

PixInsight GHS (Peris/Murphy, v2.2.8) composes, per channel: black/white point clipping → linear rescale to [0,1] → mid-tone rational function `mtf(m, z)` → optional bias/symmetry → shadow/highlight protection. The core rational transfer (PixInsight built-in MTF):

```
mtf(m, z) = (m − 1)·z / ((2m − 1)·z − m),   m ∈ [0,1], m=0.5 ≡ identity
```

(m is the "midtones" gain: m<0.5 darkens, m>0.5 brightens; z = (x − c0)/(c1 − c0), c0/c1 = black/white cut points.) GHS applies the *same* curve to all channels (or to the working-space luminance + chroma rescaled proportionally) — that is what preserves color. Implementation recipe for AstroStack:

```
z = clip((x − BP)/(WP − BP), 0, 1)
y = (m − 1)·z/((2m − 1)·z − m)          # per-channel identical params
# optional: shadow protection = linear blend below z0; highlight protection = clamp chroma above z1
```

### 4.5 Highlight protection & star-core color

Two mechanisms, both cheap:

1. **Luminance-ratio method** (§4.2) already protects because the same multiplier applies at all levels — cores compress, never shift hue. Add an explicit **chroma limiter** for very high luminance: after the stretch, if Y > Y_knee, scale chroma (C = √(a*²+b*²) in CIELAB, or R−G, G−B excursions) toward Y_knee smoothly:
   ```
   C' = C · min(1, (Y_knee/Y)^p),  p ≈ 0.5–1
   ```
2. **Hue restoration**: store per-pixel hue H = atan2(b*, a*) before the stretch; after the stretch re-project (a*,b*) to the *same H* (magnitude from the stretch). This guarantees zero hue drift even for extreme stretches.

### 4.6 Purple fringing suppression

Purple fringing = lateral chromatic aberration (out-of-focus blue/violet halo, or Bayer crosstalk) producing a double edge in R vs B (hence purple = R+B). Practical suppression, in order of preference:
1. Prevent: focus on the H-α-blue range; remove UV/blue leaks with an IR/UV cut filter (many "L" filters already cut <400 nm).
2. Pre-deconvolve each channel with slightly different PSF widths before stacking (RGB alignment by PSF matching).
3. Post-hoc: build a mask where |∇R| and |∇B| are both large with opposite sign along the gradient; in the mask, replace the color gradient with a smooth interpolation (i.e. "desaturate with luminance-weighted chroma" inside the fringe band):
   ```
   fringe_mask = (|∇R| > tR) & (|∇B| > tB) & (sign(∇R) != sign(∇B))
   C' = C · (1 − mask·w)        # w ~ 0.5–0.8
   ```
4. Only as last resort: global desaturation of the blue-magenta corner (hurts legitimate stars/nebulae).

### 4.7 "Synthstar-style" — copy hue/saturation from the original stars

For recovered/reconstructed stars (e.g. after star removal/reinjection, or deconvolution artifacts), re-apply the original star's color profile:
- Before processing, extract from each bright star its radial profile: `H(r), S(r)` (hue, saturation vs radius, e.g. in HSV or Lab).
- After stretch/processing, for the same star position, write back `H_out(r) = H_orig(r)`, `S_out(r) = S_orig(r)`, and keep the new luminance Y_out(r) — this yields stars that "look like" the original (the synthstar aesthetic) while remaining fully processed.
- Implementation: save for each star a small (e.g. 64×64) stamp of (H,S) in linear space; apply on the stretched image with L preserved; feather edges at 2× FWHM.

---

## 5. Display color management

### 5.1 Pipeline order (correct)

```
linear float image (already color-calibrated, §2) 
  → remove background (flat/DBE) 
  → stretch (ratio-preserving, §4) 
  → optional colorspace conversion (linear RGB → XYZ → sRGB / P3 / Rec.2020) 
  → tone map (if not already done by the stretch) 
  → encode to display transfer (sRGB / PQ for HDR) 
  → quantize to 8/10-bit + dither
```

Key rule: **all color-grading math must happen in linear light** (or in a perceptually uniform space like OKLab/Lab for gamut-mapping only); the final EOTF encode is the last step. Never apply gamma first and then color-correct.

### 5.2 Linear → sRGB

Matrix (IEC 61966-2-1, D65; linear RGB with sRGB primaries):

```
[X]   [0.4124564, 0.3575761, 0.1804375] [R]
[Y] = [0.2126729, 0.7151522, 0.0721750] [G]
[Z]   [0.0193339, 0.1191920, 0.9503041] [B]
```

Inverse (XYZ → linear sRGB):

```
[R]   [ 3.2404542, -1.5371385, -0.4985314] [X]
[G] = [-0.9692660,  1.8760108,  0.0415560] [Y]
[B]   [ 0.0556434, -0.2040259,  1.0572252] [Z]
```

Transfer (linear → encoded, per channel, values 0..1):

```
c' = 12.92·c                 c ≤ 0.0031308
c' = 1.055·c^(1/2.4) − 0.055  c > 0.0031308
```

Decode (encoded → linear):

```
c = c'/12.92                  c' ≤ 0.04045
c = ((c' + 0.055)/1.055)^2.4  c' > 0.04045
```

### 5.3 Luminance weights & L*

Rec.709 / sRGB luminance:

```
Y = 0.2126·R + 0.7152·G + 0.0722·B     (linear light)
```

CIELAB lightness (CIE 15; Y_n = reference white Y):

```
f(t) = t^(1/3)                             t > (6/29)³ ≈ 0.008856
f(t) = (841/108)·t + 4/29                  otherwise
L* = 116·f(Y/Y_n) − 16
a* = 500·(f(X/X_n) − f(Y/Y_n))
b* = 200·(f(Y/Y_n) − f(Z/Z_n))
```

Use L* (or OKLab) for any perceptual tone-mapping/gamut decisions; use Y for physical luminance.

### 5.4 Wide gamut notes

- Display-P3: primaries = DCI-P3 x=0.680/0.265/0.150, y=0.320/0.690/0.060, D65 white; sRGB→P3 is a matrix multiply (linear).
- Rec.2020: primaries x=0.708/0.170/0.131, y=0.292/0.797/0.046 (linear).
- Gamut mapping: convert to OKLab (or Lab), soft-clip chroma; never clip in RGB (produces hue shifts).
- For AstroStack's current JPG/PNG path sRGB is the correct target; P3 for future HDR/10-bit output. Keep internal processing linear-float; do colorspace conversion only at export.

### 5.5 Quantization & dithering

- 8-bit banding is visible in smooth gradients (sky background). Dither before 8-bit export: ordered Bayer 4×4 (or error diffusion) adding ±0.5 LSB in the *encoded* domain.
- For 8-bit output, keep the darkest 1% scaled to ≥1 LSB (else loss of the faintest nebulosity steps).
- Minimum bit-depth rule of thumb: 12 bits in linear before encoding to 8-bit sRGB without visible banding after dithering; since AstroStack works in float, this only matters at export.

---

## 6. What makes astrophoto color "correct-looking"

### 6.1 Calibration order (hard rules)

1. Master bias/dark/flat FIRST (flat MUST be color-resistant: proper flat for each filter; flat fielding gradients before color work).
2. Background removal (gradient/DBE) BEFORE color calibration — a gradient is a spatially varying additive offset and will bias the per-channel gain fit.
3. Only linear data may enter color calibration (no stretch before gains are solved). If you must preview, preview with a temporary stretch; never fit on stretched data.
4. Vignetting/illumination residuals act as position-dependent multiplicative errors → they distort star colors near edges; verify a flat correction residual < 1% across the field for color work.
5. Solve gains on a *central* subfield first (where vignetting residual is smallest) and extrapolate.

### 6.2 Metrics for color error

- **Per-star ΔE**: pick 20–50 unsaturated stars with catalog (B,V,R,I) or Gaia XP synthetic RGB; compute the calibrated linear RGB → sRGB → CIELAB; compare to the catalog synthetic sRGB (same path) via CIEDE2000:

```
ΔE00 = sqrt( (ΔL′/S_L)² + (ΔC′/S_C)² + (ΔH′/S_H)² + R_T·(ΔC′/S_C)·(ΔH′/S_H) )
```

with (CIE 15:2004; see §5.3 terms plus):

```
L′ = L*; a′ = (1+G)·a*; C′ = √(a′²+b′²); h′ = atan2(b′, a′)
G = 0.5·(1 − √(C̄*⁷/(C̄*⁷+25⁷))),  C̄* = mean chroma of pair
T = 1 − 0.17·cos(h̄′−30°) + 0.24·cos(2h̄′) + 0.32·cos(3h̄′+6°) − 0.20·cos(4h̄′−63°)
S_L = 1 + 0.015·(L̄′−50)²/√(20+(L̄′−50)²)
S_C = 1 + 0.045·C̄′
S_H = 1 + 0.015·C̄′·T
R_T = −2·√(C̄′⁷/(C̄′⁷+25⁷))·sin(60°·exp(−((h̄′−275°)/25°)²))
```

Report median ΔE00 over the sample; target < 5 for "good" color, < 3 for excellent (1 = barely perceptible).
- **Neutral background check**: mean (a*,b*) over a background annulus should be within ~2 units of (0,0) after calibration; if not, a gradient or sky-pollution light remains.
- **Color-term residual**: RMS of the §1.4 fit per band (should be < 0.02 mag); if the color term is large (>0.2), your filters are far from JKC — consider refitting per-field rather than trusting a global curve.

---

## 7. Reference list (verified during this research)

- Montegriffo et al. 2022, A&A 666, A158 — Gaia DR3 synthetic photometry (arXiv:2206.06215). Equations (2)–(6) quoted above verified from the arXiv HTML (v2).
- Lupton et al. 2004, PASP 116, 133 (DOI 10.1086/382245) — asinh stretch.
- Carrasco et al. 2023, Remote Sensing 15(7), 1767 (arXiv:2303.14147) — RGB synthetic photometry from Gaia XP (sRGB-like passbands from Cardiel et al. 2021a).
- Evans et al. 2018, A&A 616, A4 — Gaia DR2 photometric content (G_BP/G_RP zero points/definitions).
- Riello et al. 2021, A&A 649, A3 — Gaia EDR3 photometry (VEGAMAG reference: unreddened A0V, V=0).
- Bohlin 2014, AJ 147, 127 — Vega SED (used as VEGAMAG reference in Montegriffo; V=0.03).
- Siegel 1982, Biometrika 69, 242 — repeated median.
- Theil 1950 / Sen 1968 — Theil-Sen slope estimator.
- Young 1992, PASP 104, 399 — CCD transformation equations (color terms).
- Ohno 2013, LEUKOS 10 — CCT calculation (u′v′ bisection).
- McCamy 1992, Color Research & Application 17 — cubic CCT approximation.
- CIE 15:2004 — CIELAB, ΔE76, ΔE00 (CIEDE2000), chromatic adaptation.
- IEC 61966-2-1 / W3C CSS Color 4 — sRGB matrix & transfer.
- ITU-R BT.709 — Rec.709 luminance weights.
- Lindbloom, "Color science" (brucelindbloom.com) — Bradford/Von Kries matrices (standard values; not re-verified online because the site was unreachable from this environment — cross-check against the CIE/ICC literature before shipping).
- PixInsight GHS v2.2.8 (github.com/mikec1485/GHS) — mtf() engine, §4.4 (verified from source).
- Peris 2019 (PixInsight forum) — SPCC concept (approach described in §2).

### Citation caveats

- The user-provided "Weiler et al. 2022, A&A 666, A158" (first Gaia catalogue of synthetic photometry) was NOT found: Crossref/OpenAlex sweeps (A&A Oct-2022 full issue, 199 items; 2022 A&A title sweep; exact-title searches) yield no such paper; A&A 666 A158 = Koucky et al. Use Montegriffo et al. 2022 for the synthetic-photometry formalism and pull any B/V/R/I polynomial coefficients from the Gaia GSPC tables (published with the Montegriffo paper) or compute via GaiaXPy.
- GHS "hyperbolic" naming: the implementation is the MTF rational function (verified); the docs call the family "Generalized Hyperbolic" (arcsinh-like in spirit). Implement with the mtf() equation above.

---

## Appendix A — Default constants for AstroStack

| Quantity | Value | Source |
|---|---|---|
| sRGB→XYZ matrix | see §5.2 | IEC 61966-2-1 |
| XYZ→sRGB matrix | see §5.2 | IEC 61966-2-1 |
| Rec.709 Y weights | 0.2126, 0.7152, 0.0722 | BT.709 |
| D65 white XYZ | (0.95047, 1, 1.08883) | CIE |
| D50 white XYZ | (0.96422, 1, 0.82521) | CIE |
| Bradford M / M⁻¹ | §3.3 | Lam 1985 standard |
| Von Kries cone matrix / inverse | §3.3 | standard |
| Extinction τ (mag/airmass) | B 0.25, V 0.18, R 0.13, I 0.09 | standard |
| asinh defaults | a = 2/σ_bg, b = −2σ_bg | Lupton 2004 |
| MTF mid-tone default | m = 0.5 (identity) | PI/GHS |
| Star selection | SNR≥100; peak <60% well; color window per §1.4 | this report |
| λE00 target | median < 5 | this report |

## Appendix B — Implementation notes

- Keep all internal images float32 linear (AstroStack already does). Apply gains multiplicatively in linear domain.
- Use `scipy.stats.theilslopes` as a reference implementation; vectorized own (n²) is fine for ≤2000 stars.
- Gaia TAP query for calibration stars (fields used): `phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, phot_bp_rp_excess_factor, visibility_periods_used, phot_variable_flag, duplicated_source, ra, dec` (and `teff, logg, mh` if blackbody/PHOENIX branch is used).
- For GSPC synthetic B,V,R,I: TAP table `gaiadr3.synthetic_photometry_gspc` (columns `phot_b_mean_mag, phot_v_mean_mag, phot_r_mean_mag, phot_i_mean_mag`; JKC).
- White-balance chain: fit gains (§2.2) → Bradford-adapt camera LMS (source = neutral reference star/blackbody 5778 K, target = D65) → sRGB encode.
