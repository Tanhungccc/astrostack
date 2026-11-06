# Modern Statistical Stacking Theory — Implementable Digest

**Date:** 2026-11-06
**Scope:** combine/rejection stages of AstroStack (out-of-core FITS stacking, GUI pipeline). Formulas are written to be copied into numpy/CuPy code. References verified against arXiv, Crossref, and the NIST Engineering Statistics Handbook.

---

## 0. Notation and data conventions

| Symbol | Meaning |
|---|---|
| `I_i(x)` | calibrated frame i (bias/dark/flat applied), background-subtracted, at pixel x |
| `P_i(x)` | PSF of frame i, normalized `sum(P_i)=1` |
| `sigma_i(x)` | per-pixel noise RMS of frame i |
| `w_i(x)` | weight map, `w_i = 1/sigma_i^2` |
| `N` | number of frames |
| `t_i` | exposure time of frame i |
| `s(x)` | true sky surface-brightness signal |
| `b` | sky background per pixel (e-/s) |
| `r` | read noise RMS (e-) |

Channels: all equations apply per channel; stack channels independently with the same weight maps unless stated.
Caution (repo gotcha): CLI stack output is channels-first `(3,H,W)`, GUI pipeline channels-last `(H,W,3)` — formulas below are channel-agnostic.

---

## 1. Proper coaddition (Zackay & Ofek 2017)

**Essence.** Classical stacking weights frames by scalars and then filters the result. Zackay & Ofek show this loses sensitivity when the per-frame PSF differs (seeing drift, guiding errors, field-dependent aberrations). The *proper coadd* applies a **matched filter per frame before summing**, so the output is the maximum-likelihood estimate of the sky signal itself (in the Gaussian-noise case), and any measurement possible on the inputs is possible on the coadd. Paper II additionally whitens the output: pixels of the coadd are **uncorrelated**, so standard analysis codes run unchanged. Companion Paper I shows a 5–25% survey-speed gain for deep ground-based surveys versus weighted coaddition.

**Key equations.** In Fourier space (rfft2-friendly):

```
Ihat_i = rfft2(I_i)          # background-subtracted frame
Phat_i = rfft2(P_i)          # PSF, normalized to unit sum
N2_i   = n * sigma_i^2       # noise power, n = number of pixels (white noise)
D(u)   = sum_i |Phat_i(u)|^2 / N2_i(u)          # "coadd PSF power"
Y(u)   = sum_i Phat_i(u).conj() * Ihat_i(u) / N2_i(u) / (D(u) + eps)
Y      = irfft2(Y(u))        # proper coadd
```

- For per-pixel variance maps, use the approximation: pre-whiten each frame `J_i = I_i / sigma_i(x)`, take `N2_i = 1`, and divide the match-filtered PSF accordingly (valid when the PSF is smooth compared to the sigma map).
- Regularization: `eps = 1e-3 * D(u).max()` guards division by tiny D at high spatial frequencies (where frames have no signal). Paper II's clean version assumes the background-dominated limit and known PSFs to infinite SNR; real data needs `eps`.
- Image-space equivalent (no FFTs, small kernels): `X = ( sum_i (P_i *rot180* I_i)/sigma_i^2 ) / ( sum_i (P_i *rot180* P_i)/sigma_i^2 )`, where `*rot180*` is cross-correlation (flip the PSF, convolve). This is the likelihood-ratio statistic map for a point source at each pixel (Paper I).
- Special case: if all PSFs are identical, the matched filters cancel and the proper coadd **reduces exactly to inverse-variance weighted mean** (Section 2). So proper coaddition only matters when PSFs vary.

**Params / when best.** Compute per-frame PSFs from bright isolated stars (fit Gaussian/Moffat + centroid). Use the full operator when: FWHM varies >10% across the stack, frames are taken at different airmass/seeing, or elliptical PSFs rotate (field rotation / non-circular pupil). Otherwise use Section 2's IVW mean and save the FFTs.

**Cost.** `2N` real FFTs (rfft2 + irfft2), O(N·M) memory (M = pixels). CuPy: `cupyx.scipy.fft.rfft2` — GPU-friendly. Pipelining with the out-of-core stack: process tiles (Section 5 budgets them).

**Pitfalls.**
- Backgrounds must be subtracted *per frame* before the operator (Section 2.2).
- Do not divide by `D(u)` where `D(u)+eps ≈ eps` — that band is pure noise; eps must scale with `max(D)`.
- The output is an estimate of `s` with a *sharper* PSF than any input — do not re-filter it blindly as if it had the input PSF.
- Use float64 accumulation (Section 6) — the weighted sums are cancellation-prone.

**References**
- Zackay, B., & Ofek, E. O. 2017a, ApJ, 836, 187, "How to coadd images? I. Optimal source detection and photometry using ensembles of images" (arXiv:1512.06872). DOI 10.3847/1538-4357/836/2/187.
- Zackay, B., & Ofek, E. O. 2017b, ApJ, 836, 188, "How to coadd images? II. A coaddition image that is optimal for any purpose in the background dominated noise limit" (arXiv:1512.06879). DOI 10.3847/1538-4357/836/2/188.
- Note: the paper pair is often cited as "Zackay & Ofek 2017, ApJ 836, 187/188"; earlier arXiv listings used 1512.06872/1512.06879 (submitted 2015). The ID 1702.06151 sometimes quoted for "proper coaddition" is **wrong** (that ID is an unrelated ML paper).

---

## 2. Bayesian / optimal combination (inverse-variance weighting)

### 2.1 Derivation and generality

**Essence.** For observations `x_i = s + n_i` with independent, zero-mean, known-variance noise, the minimum-variance unbiased linear estimator (BLUE; also Gaussian MLE) is the inverse-variance weighted mean:

```
w_i = (1/sigma_i^2) / sum_j (1/sigma_j^2)
s_hat = sum_i w_i x_i
Var(s_hat) = 1 / sum_i (1/sigma_i^2)
```

Weighted gain over equal weights (all `sigma_i = sigma`): `sqrt(N)`.

**Generality / when it fails:**
- *Different PSFs*: IVW is *not* optimal; use Section 1 (matched filtering first).
- *Different backgrounds*: subtract per-frame background first (robust median sky or 2D polynomial/mesh fit). For a joint treatment, model `I_i = s + b_i`, `b_i = sum_k c_{ik} B_k(x)` (basis backgrounds), and solve the block least-squares system `[G^T W G] c = G^T W y`; for star fields the per-frame constant/slope model suffices.
- *Correlated noise* (after resampling, Section 5): replace scalar weights by the generalized LS solution with the covariance matrix `C`: `w = C^{-1} 1 / (1^T C^{-1} 1)`. In practice, only neighbor correlations of resampled pixels matter; ignore beyond ~2 pixels.
- *Unknown variances*: see 2.3.

### 2.2 Weight models

Three distinct weighting schemes (do not mix):

1. **Pixel-variance weights** (minimize pixel noise): `w_i ∝ 1/sigma_i^2` with `sigma_i^2 = b t_i + r^2` (photon+read, per pixel). Good when you want the least-noisy image (e.g., for visual display).
2. **MLE flux weights** (maximize S/N of a source whose flux scales with `t`): `w_i ∝ s_i/sigma_i^2 ∝ t_i / (b t_i + r^2)`.
   - Sky-limited (`b t ≫ r^2`): `w_i = const` → **equal weights are optimal**.
   - Read-noise-limited: `w_i ∝ t_i` → longer frames deserve more weight.
3. **SNR² weights** (weight each frame like an independent "equivalent" observation): `w_i ∝ (S/N)_i^2 ∝ t_i^2 / (b t_i + r^2)`; sky-limited → `w ∝ t`, read-limited → `w ∝ t^2`.

Rule of thumb for deep stacks of equal exposures and similar sky: equal weights. Weighting only pays when exposures or noise levels are heterogeneous (Section 7 quantifies).

### 2.3 Estimating weights from data

- **Robust winsorized variance** (preferred over plain sample variance; rejects CRs/hot pixels before the variance estimate):

```
def winsorized_var(x, alpha=0.10):
    lo, hi = np.quantile(x, [alpha/2, 1-alpha/2])
    xw = np.clip(x, lo, hi)
    return np.mean((xw - np.mean(xw))**2)
```

  For Gaussian data the winsorized variance is a biased estimate of `sigma^2`; multiply by the exact finite-sample factor `1 / E[X_w^2]` for the winsorization quantiles (or calibrate by simulation once). Simpler scale estimator: `sigma = 1.4826 * median(|x - median(x)|)`.
- **Sky-limited model from metadata:** `sigma_i^2 = b t_i + r^2` with `b` from the calibrated sky (e-/s) and `r` read noise (e-). This is more stable than per-frame measured variance when fields are sparse. For exposure/read-noise regimes use the scheme-appropriate weights of 2.2.

---

## 3. Noise model for CMOS / Seestar-style data (Poisson+Gaussian)

**Essence.** CMOS pixels produce photon (Poisson) shot noise plus additive Gaussian read noise: the PCD model. The per-pixel variance is signal-dependent, so combination should use per-pixel variance maps, not a global scalar.

**Equations (in electrons; convert ADU with gain q in e-/ADU):**

```
y_e = (x_ADU - bias_ADU) * q          # electrons
sigma_e^2(x) = max(y_e(x), 0) + r^2   # Poisson + read, per pixel
w(x) = 1 / sigma_e^2(x)
```

In ADU directly: `sigma_ADU^2(x) = max(y_e,0)/q^2 + (r/q)^2`. The bias offset is subtracted first; a small positive floor (e.g., `max(y_e, 0)`) prevents negative-variance pixels.

**Variance-stabilizing transforms (VST).** A VST makes the noise approximately homoscedastic so that *integer* operations and simple averages become near-optimal:
- Anscombe (pure Poisson, unit gain): `y = 2*sqrt(x + 3/8)`.
- Poisson+Gaussian (unit gain, read sigma r): `y = 2*sqrt(max(x,0) + 3/8 + r^2)` (asymptotic stabilization). With gain q, work in electrons first, then apply the formula.
- Exact optimal transform/inversion: Generalized Anscombe (Makitalo & Foi 2013). Use it when you need the *inverse* VST back to photometric units (the naive inverse `(y/2)^2 - 3/8 - r^2` is biased at low counts).

**Feeding maps into combination.** Compute `sigma_i(x)` per frame from the calibrated image (this is cheap: one sqrt per pixel). Then:
- IVW combine (Section 2) with per-pixel `w_i(x)`;
- outlier rejection thresholds in units of `sigma_i(x)` (Section 4.3) instead of a global sigma;
- resampling with per-pixel weights (Section 5.4).

Pitfall: flat-fielding multiplies both signal and photon noise — after flat division, `sigma_e^2 = (y_e + r^2)/F(x)^2` if F is the normalized flat (photometric calibration only matters for absolute flux, not for weights, as long as the same F is used throughout).

**References**
- Foi, A., Trimeche, M., Katkovnik, V., & Egiazarian, K. 2008, IEEE Trans. Image Process., 17(10), 1737–1754, "Practical Poissonian-Gaussian Noise Modeling and Fitting for Single-Image Raw-Data". DOI 10.1109/TIP.2008.2001399.
- Anscombe, F. J. 1948, Biometrika, 35, 246–254, "The transformation of Poisson, binomial and negative-binomial data". DOI 10.1093/biomet/35.3-4.246.
- Makitalo, M., & Foi, A. 2013, IEEE Trans. Image Process., 22(1), 91–98, "Optimal Inversion of the Generalized Anscombe Transformation for Poisson-Gaussian Noise". DOI 10.1109/TIP.2012.2202675.
- (Photon-transfer gain calibration: Janesick, J. 2001, *Scientific Charge-Coupled Devices*, SPIE Press.)

---

## 4. Outlier statistics (GESD, clipping vs winsorizing, robust location/scale)

### 4.1 Generalized ESD (Rosner 1983)

**Essence.** Sequential Grubbs tests suffer *masking* (multiple outliers hide each other). GESD computes one test statistic per candidate outlier count and adjusts critical values for the number of outliers tested, so it detects several outliers jointly.

**Algorithm.** For a sample of n pixel values (per stack position), choose `r_max` (upper bound on outliers). For `i = 1..r_max`:

```
R_i = max_j |x_j - mean(x)| / std(x)         # on current sample
remove the observation achieving the max
lambda_i = (n - i) * t_{p, n-i-1} / sqrt((n - i - 1 + t_{p,n-i-1}^2) * (n - i + 1))
p = 1 - alpha / (2 * (n - i + 1))
```

Declare outliers `1..k*` where `k*` is the largest `i` with `R_i > lambda_i` (if none, no outliers). numpy: `scipy.stats.t.ppf(p, nu)`.

**Params.** `alpha = 0.05`; `r_max` = upper bound on suspected CR fraction: for amateur stacks `r_max = min(ceil(0.05*N), N//2)` is a sane default (CR hits rarely exceed ~5% of frames). NIST notes the approximation is accurate for n ≥ 15 and "reasonably accurate" for n ≥ 15... (the *normal-approximation* variant is for n ≥ 25; use the exact t form above for small n).

### 4.2 Small-N behavior (N = 3..10)

- With N ≤ 10, GESD (and any outlier test) has low power: only gross deviations are detected. The t critical value inflates as n shrinks, so a 5σ deviation in a 5-frame stack is often still "not an outlier" by the test.
- Practical consequence: for small N, rely on the **known noise model** (Section 3) rather than the sample's own scatter: flag pixels with `|x_i - median(x)| > k * sigma_i(x)` for `k = 4..5` (per-pixel sigma map) OR use GESD with `r_max` small.
- For N=3..5, treat any frame deviating >4σ as suspect and *winsorize* rather than drop (see 4.4): with N=3 the median is fully robust but the variance estimate is useless — use the model variance.

### 4.3 Clipping vs winsorizing, and the 1.134 factor

- **Clipping** rejects the pixel (weight 0). Costs information; leaves holes that later resampling must fill. Fine for genuine defects (CRs, satellites, tracking glitches) when N is large enough that the loss is negligible.
- **Winsorizing** replaces the outlier by the boundary value (e.g., `median ± k*sigma`). Keeps the sample size, keeps the stacked PSF smooth, and has bounded influence. Biased in heavy tails but usually the better choice for small N.
- **The 1.134 factor:** HST-era CR-rejection pipelines (STSDAS/IRAF-style sigclip) multiply sigma estimated from a clipped sample by ~1.134 to correct for the bias clipping introduces. This is the square root of the variance-inflation of the 2σ-trimmed Gaussian mean, `1/(1 - 2p - 2p z_p^2)` with `p = Phi(-2) = 0.02275`, `z_p = 2`: `1/(1 - 0.0455 - 0.182) = 1.294`, sqrt = 1.138 ≈ 1.134 (exact value depends on the trimming level, ~2.0–2.05σ). Modern recommendation: avoid the magic constant; use the exact winsorized-variance correction (Section 2.3) or MAD/`Sn`/`Qn` scale estimators, which come with known consistency constants (1.4826, 1.1926, 2.2219; finite-sample corrections for `Qn`).

### 4.4 Median vs clipped-mean efficiency (different outlier fractions)

Gaussian asymptotic relative efficiency (ARE) of location estimators: mean = 1.00; 10% trimmed mean ≈ 0.97; median = 0.637. But ARE reverses in heavy tails: with ≥5% contamination the median and trimmed mean are far better (Huber 1964; the classic breakdown-point argument; Wilcox 2017). Practical stacking guidance:

| contamination | best estimator |
|---|---|
| <1% (clean darks) | mean (or clipped mean at 5σ) |
| 1–5% (typical CRs) | clipped mean at 3–4σ, or winsorized mean |
| >5% (bad tracking/light leaks) | median, or 20–30% trimmed/winsorized mean |

Because CR-affected pixels are *not* Gaussian-tailed but dense localized events, a 3–4σ clip catches most of them while removing <0.3% of good pixels (Gaussian tail mass at 3σ is 0.27%; at 4σ, 6e-5).

**References**
- Rosner, B. 1983, Technometrics, 25(2), 165–172, "Percentage points for a generalized ESD many-outlier procedure". (Algorithm and critical values: NIST Engineering Statistics Handbook, Section 1.3.5.17, https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h3.htm.)
- Huber, P. J. 1964, Ann. Math. Statist., 35, 73–101, "Robust estimation of a location parameter".
- Tukey, J. W. 1977, *Exploratory Data Analysis*, Addison-Wesley.
- Wilcox, R. R. 2017, *Introduction to Robust Estimation and Hypothesis Testing*, 4th ed., Academic Press (trimmed/winsorized estimators, variance corrections, ARE tables).

---

## 5. Sampling / drizzle math

### 5.1 Resampling as a linear operator

Any resample writes output pixel j as `O_j = sum_k K_{jk} I_k`, with `K` a shift-invariant kernel (the same kernel placed at each output sample). Kernel catalog:

| kernel | support | notes |
|---|---|---|
| nearest | 0.5 px | blocky; strong aliasing; never for stacking |
| bilinear (triangle) | 1 px | MTF = sinc²(πf); strongest smoothing, zero at Nyquist |
| bicubic (Keys, a = −0.5) | 2 px | good balance; mild ringing; MTF ≈ sinc²×correction |
| Lanczos-2 / -3 | 2 / 3 px | close to ideal bandlimit; ringing overshoot ~9% (L-3) |
| Gaussian | ~3–4σ | smooth, no ringing, some resolution loss |

Legend: higher-order kernels preserve more high-frequency content but add ringing around point sources; bilinear is safest for noisy frames where ringing would be mistaken for structure. If the data are critically sampled (FWHM ≈ 2–2.5 px), Lanczos-3 or bicubic; if undersampled, drizzle (5.3) is the right tool.

**Reference:** Keys, R. 1981, IEEE Trans. Acoust. Speech Signal Process., 29(6), 1153–1160, "Cubic convolution interpolation for digital image processing". DOI 10.1109/TASSP.1981.1163711.

### 5.2 The resampling operator and correlated noise

Convolving with any kernel of support >1 px introduces **correlated noise** between neighboring output pixels: output covariance

```
Cov(O_j, O_l) = sum_k sigma_k^2 K_{jk} K_{lk}
```

(the input pixels are independent; the kernel spreads each noise realization). Consequences:
- The effective number of independent samples in the output is smaller than the pixel count: `N_eff = (sum_j Var_j)^2 / sum_{j,l} Cov_{jl}`.
- Later outlier rejection on resampled data must use wider thresholds or model this correlation (a 3σ single-pixel flag becomes a 3σ *neighborhood* flag).
- Photometric apertures on resampled data: the noise in the aperture is not the naive quadrature sum if pixels are correlated — see Aniano et al. for the standard treatment (they derive kernels for PSF matching and discuss the correlated-noise consequences).

**Reference:** Aniano, G., Draine, B. T., Gordon, K. D., & Sandstrom, K. 2011, ApJ, 741, 3, "Common-Resolution Convolution Kernels for Space- and Ground-Based Telescopes" (arXiv:1106.5065).

### 5.3 Drizzle (Fruchter & Hook 2002)

**Essence.** Each input pixel's flux is dropped onto the output grid as a shrunken square footprint of side `pixfrac × input_pixel`, centered at the (sub-pixel) registered position. Output pixel value = sum of overlapping flux / sum of overlapping area (weights optional). This is linear, flux-conserving, and — crucially — the *footprint* (not the interpolation kernel) determines the output point-spread function:

```
footprint kernel = box(pixfrac * p_in)     # in input-pixel units
output PSF ≈ P_in ⊛ box(pixfrac * p_in)
```

Smaller `pixfrac` → sharper, less-smoothed output but noisier (less flux per output pixel → larger relative pixelization noise). Classic HST rule: `pixfrac = 0.6–0.8` for undersampled data; for well-sampled amateur data, `pixfrac ≈ 1` with `scale` set by the sampling budget below.

**Weighted / inverse-variance drizzle:**

```
O_j = sum_i w_i A_{ij} I_i / sum_i w_i A_{ij}
```

with `A_{ij}` the overlap area of input pixel i's footprint and output pixel j, `w_i` the input weight (e.g., 1/σ_i²). This is the inverse-variance generalization: masked pixels get `w=0` and are naturally excluded; partial-coverage edges stay flux-correct because numerator and denominator carry the same A.

**Variance of output:** `Var(O_j) = sum_i (w_i A_{ij})^2 sigma_i^2 / (sum_i w_i A_{ij})^2` — compute it once per output pixel and carry it as a sigma map (this also feeds Section 3/4 downstream).

### 5.4 Inverse-variance resampling (general kernels)

For a general kernel g (e.g., Lanczos), weighted resample is the same idea:

```
O_j = sum_k g_{jk} (I_k / sigma_k^2) / sum_k g_{jk} / sigma_k^2
Var(O_j) = sum_k g_{jk}^2 sigma_k^2 / (sum_k g_{jk} / sigma_k^2)^2
```

Pure-python loops over outputs are slow; vectorize with `scipy.ndimage.map_coordinates` on `I/sigma^2` and on `1/sigma^2` (weights array), then divide. On GPU, implement as a gather (grid_sample-style) with the same two passes.

### 5.5 Sampling budget for a given FWHM

- **Nyquist/critical sampling:** `p_out ≈ FWHM / 2` to `FWHM / 2.5` (2–2.5 pixels across the FWHM). Coarser than FWHM/3 is undersampled (aliasing); finer than FWHM/2.5 buys no resolution, only correlated noise.
- **Drizzle scale:** if input pixel `p_in ≥ FWHM/2` (undersampled), choose scale `s` so `p_out = p_in / s` lands in the Nyquist window; `pixfrac ≤ s` (footprint must not exceed the input pixel size — else it smears).
- **Combined width estimate:** output FWHM² ≈ FWHM_in² + (pixfrac·p_in)² (quadrature; confirmed by the footprint form above).
- If you plan one resample per stack (recommended — never resample twice; each resample adds noise correlation and smoothing), register all frames to the final grid in one pass.

**Reference:** Fruchter, A. S., & Hook, R. N. 2002, PASP, 114, 144–152, "Drizzle: A Method for the Linear Reconstruction of Undersampled Images" (arXiv:astro-ph/9808087). DOI 10.1086/338393.

---

## 6. Floating-point accumulation

**Essence.** Naive sequential summation of n float32 values has worst-case relative error ~n·ε (ε ≈ 1.2e-7 for float32): summing 1e6 pixels can give up to ~12% error; 10e6 → worse. Real data is better behaved (random-walk error ~√n·ε), but stacking weighs *differences* of large numbers, so cancellation amplifies relative error. Use compensated summation and float64 accumulators.

**Kahan (compensated) summation:**

```
def kahan_sum(a):
    s = 0.0; c = 0.0
    for x in a:
        y = x - c
        t = s + y
        c = (t - s) - y
        s = t
    return s
```

Error bound: `|E_n| ≤ (2ε + O(nε²)) · sum|x_i|` — effectively independent of n.

**Neumaier variant** (handles large-|x| terms that break Kahan):

```
def neumaier_sum(a):
    s = 0.0; c = 0.0
    for x in a:
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    return s + c
```

Python's `math.fsum` implements this (use it for CPU lists).

**Pairwise chunking.** `numpy.sum` already uses pairwise summation (error ~log n). For CuPy, block reductions are tree-based (fine), but the *order* depends on block/thread counts → bitwise results differ when batch sizes change. For reproducibility:
- Accumulate in float64 regardless of image dtype (float32 images → float64 sums).
- Fix chunk shapes (e.g., always 16 MB tiles) so the reduction tree is identical across runs.
- If batching changes (more/less frames), accept ~1e-13 relative differences, or keep a persistent `(sum, comp)` Neumaier state pair across batches (associative: appending chunks is then exact up to rounding).

**Practical rule for AstroStack:** compute `sum_w`, `sum_wI` (and `sum_wI2` for variance) in float64 with pairwise summation; only convert to float32 at the end for display/export. The cost is negligible versus I/O. When writing out-of-core stacks, keep running `(sum, comp)` pairs per tile.

**References**
- Kahan, W. 1965, Commun. ACM, 8(1), 40, "Further remarks on reducing truncation errors". DOI 10.1145/363707.363723.
- Neumaier, A. 1974, Z. Angew. Math. Mech., 54(1), 39–51, "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen". DOI 10.1002/zamm.19740540106.
- Higham, N. J. 1993, SIAM J. Sci. Comput., 14(4), 783–799, "The accuracy of floating point summation". DOI 10.1137/0914050.

---

## 7. SNR analytics

### 7.1 Basic formulas

- Equal frames, independent noise: `SNR_N = sqrt(N) * SNR_1`.
- Weighted stack of N frames (signal `s_i`, variance `sigma_i^2`):

```
SNR_stack = sum_i w_i s_i / sqrt(sum_i w_i^2 sigma_i^2)
```

  Optimal weights: `w_i ∝ s_i / sigma_i^2` (the MLE matched weighting; Section 2.2 scheme 2).
- Rejection loss: if a fraction ρ of *frames* (or pixels) is discarded, of N over `sqrt((1-ρ)N)` if the discarded data are signal-free: loss factor `sqrt(1-ρ)` (~2.5% at ρ=0.05, ~5.1% at ρ=0.10). Sigma-clipping eliminates <0.3% of good pixels at 3σ, so its loss is <0.15%.
- Efficiency of estimated weights: let true weights be `a_i = 1/sigma_i^2` and estimated weights `w_i = a_i(1+δ_i)`, `E[δ_i²]=τ²` (τ = fractional variance error). Efficiency relative to ideal weights:

```
eff ≈ 1 - τ^2 (1 - sum_i a_i^2 / (sum_i a_i)^2)
```

  Equal frames (N of them): `eff ≈ 1 - τ²(1 - 1/N)`. With τ = 0.20 and N = 8: 3.5% loss. **Weighting is insensitive to variance-estimation errors** — this is why simple models (Section 2.3) are fine.

### 7.2 Worked example (mixed exposures, read-noise-limited CMOS)

Parameters: aperture 10 px, source flux F = 0.12 e-/s/px, sky b = 2 e-/s/px, read noise r = 5 e- RMS. Stack = 2 frames of 120 s + 12 frames of 30 s (600 s total). Per-frame aperture SNR: 120 s → 2.80; 30 s → 1.23.

| combination | weights | SNR | vs equal |
|---|---|---|---|
| equal | w = 1 | 5.78 | baseline |
| MLE matched | w ∝ t/(bt+r²) | 5.83 | +0.7% |
| pixel-variance (WRONG for signal) | w ∝ 1/(bt+r²) | 5.06 | −12.5% |
| single best (120 s) frame | — | 2.80 | — |

Takeaways:
- The wrong (pure pixel-variance) weighting *hurts* by ~12.5% when exposures differ — the weights must scale with signal, not just inverse variance.
- The matched weighting gains only ~0.7% over equal weights for this mix. Weighting matters little when exposure ratios are <4:1; it matters most in the read-noise-limited regime where the long frames are much better — e.g., compare 1×600 s + 20×30 s: matched vs equal gains several percent.
- Read-noise penalty is asymmetric: the same 600 s in 14 equal 60 s frames gives `sqrt(14) × 1.89 = 7.07` — **better than any weighting of the uneven split**. The first-order fix is exposure planning (fewer, longer subs), not weighting.
- Ideal/perfect knowledge vs practical: with σ errors τ=0.2 and N=14, eff ≈ 1 − 0.04·(1−1/14) ≈ 96.3% — measured/model weights are effectively ideal.

### 7.3 Practical guidance

1. Equal exposures, similar sky → equal weights (optimal, zero tuning).
2. Heterogeneous exposures → MLE matched weights `w ∝ t/(bt+r²)`; sky-limited ⇒ equal anyway.
3. Never weight by 1/σ² alone for signal combination (Section 7.2).
4. Use the PCD model (Section 3) for per-pixel sigma maps for masking/rejection; use scalar per-frame weights for the combination.

---

## 8. Recommended pipeline integration (AstroStack)

1. Calibrate per frame (bias/dark/flat); compute gain q and read noise r once (photon transfer or vendor spec).
2. Per frame: subtract background; build `sigma_i(x)` from the PCD model (Section 3); build weight map `w_i(x) = 1/sigma_i²(x)`.
3. Outlier rejection per stack position: GESD with `r_max = min(ceil(0.05N), N//2)` and α=0.05, or direct `k·sigma_i(x)` flags for small N; winsorize when N ≤ 10 (Section 4).
4. Combine: if PSFs homogeneous → IVW mean with float64 compensated accumulation (Sections 2, 6); if PSFs vary >10% → proper coadd (Section 1) — both produce `(sum_w, sum_wI)` accumulators for out-of-core use.
5. Resample once to the final grid (Section 5): drizzle with `pixfrac ∈ [0.6, 1.0]`, scale from the FWHM Nyquist budget; carry the output variance map.
6. Postprocess (stretch/export) on the final image; use the output sigma map for any later rejection.

---

## Reference list (consolidated)

1. Zackay & Ofek 2017a, ApJ 836:187 (arXiv:1512.06872) — proper coaddition I.
2. Zackay & Ofek 2017b, ApJ 836:188 (arXiv:1512.06879) — proper coaddition II.
3. Zackay, Ofek & Gal-Yam 2016, ApJ 830:27 (arXiv:1601.02655) — proper image subtraction (companion).
4. Fruchter & Hook 2002, PASP 114:144 (arXiv:astro-ph/9808087) — drizzle.
5. Rosner 1983, Technometrics 25(2):165–172 — GESD; NIST Handbook 1.3.5.17.
6. Huber 1964, Ann. Math. Statist. 35:73–101; Tukey 1977, EDA; Wilcox 2017, Robust Estimation (4th ed.) — robust location/scale.
7. Foi et al. 2008, IEEE TIP 17(10):1737–1754 — PCD noise model.
8. Anscombe 1948, Biometrika 35:246–254; Makitalo & Foi 2013, IEEE TIP 22(1):91–98 — VST/GAT.
9. Keys 1981, IEEE TASSP 29(6):1153–1160 — cubic convolution.
10. Aniano et al. 2011, ApJ 741:3 (arXiv:1106.5065) — kernels, PSF matching, correlated noise.
11. Kahan 1965, CACM 8(1):40; Neumaier 1974, ZAMM 54:39–51; Higham 1993, SIAM JSC 14(4):783–799 — summation accuracy.
