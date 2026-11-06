# Perception & Stretch — research digest for the AstroStack "beauty pipeline"

**Date:** 2026-11-06 · **Scope:** human luminance perception, astro tone-mapping math (asinh / MTF / GHS / auto-stretch), local contrast & detail, star aesthetics, full post-processing order, objective aesthetics metrics. **Deliverable:** formulas + concrete default-parameter table for the beauty pipeline.

## Source verification

| Claim | Verified against |
|---|---|
| asinh stretch formula + param semantics (stretch, Q) | astropy source `astropy/visualization/lupton_rgb.py` (LuptonAsinhStretch: `y = asinh(Q·x/stretch)·0.1/asinh(0.1·Q)`, defaults stretch=5, Q=8; `make_lupton_rgb` applies stretch to intensity and rescales per-band by `f(I)/I` — color-preserving; "reduces to linear stretch if Q==0") |
| GHS parameter math (SP/D/B/LP/HP/BP), piecewise curve, linked-luminance ratio application | vendored Siril source `siril-master/src/filters/ght.c` (GHTsetup/GHT/apply_linked_ght_to_fbuf_lum) |
| asinh implementation (β + black point, human-luminance weights) | Siril `src/filters/asinh.c` |
| MTF curve equation, midtone→0.5 property, lo/hi clip, auto-stretch defaults | Siril `src/filters/mtf.c`, `src/filters/mtf.h` (`AS_DEFAULT_SHADOWS_CLIPPING -2.80σ`, `AS_DEFAULT_TARGET_BACKGROUND 0.25`) |
| Stevens power law exponents (brightness 0.33 / 0.5, gray lightness 1.2); Weber–Fechner limitations | Wikipedia: Stevens' power law; Weber–Fechner law |
| CIE L* piecewise formula, ~0.43 effective power | Wikipedia: CIELAB color space |
| sRGB / BT.1886 EOTF constants | IEC 61966-2-1, Rec. ITU-R BT.1886 (knowledge; standard constants) |
| Weber fraction for luminance ~1–2% | psychophysics literature (classic; order of magnitude) |
| à trous B3-spline wavelet, CLAHE, RL deconvolution | Siril `src/filters/wavelets.c`/`Def_Wavelet.h` (B3 spline), Starck & Murtagh 2002; Zuiderveld 1994 (Graphics Gems IV); Hanisch et al. 1997 |

Note: PixInsight-internal STF/MTF closed forms are not published; we therefore specify our own robust-stat auto-stretch and use the verified Siril MTF equation (same family as PI's MTF semantics).

---

## 1. Human perception of luminance

**Weber–Fechner.** Weber's law: the just-noticeable difference scales with the stimulus, `ΔI / I = k`. For luminance discrimination `k ≈ 0.01–0.02` (1–2%) in the photopic mid-range. Fechner integrated this into logarithmic sensation: `S = k · ln(I/I₀)`. Both laws fail at very low (scotopic) and very high intensities; Weber holds only in the middle range.

**Stevens power law.** `ψ = k·(I − I₀)^β`. Exponents relevant here: perceived brightness of a 5° field, dark surround `β ≈ 0.33`; small/point source, brief flash `β ≈ 0.5`; lightness of gray papers `β ≈ 1.2` (relative context). Stevens' law supersedes Weber–Fechner for ratios over many decades; the cube-root exponent matches the CIE L* design.

**Gamma / encoding history.** CRT physics mandated ≈2.2–2.5 gamma; NTSC 2.2; sRGB encoder (IEC 61966-2-1) is piecewise: linear `C_srgb = 12.92·C_linear` for `C_linear ≤ 0.0031308`, else `1.055·C_linear^(1/2.4) − 0.055`. Display EOTF BT.1886: `L = a·max(V+b, 0)^2.4` (gamma 2.4, black lift). Encoder gamma ≈ inverse of perception: it compresses the same way the eye does, so "8-bit" matches vision roughly.

**CIE L\* (1976).** `L* = 116·f(Y/Yn) − 16`, with `f(t) = t^(1/3)` for `t > (6/29)^3 ≈ 0.008856`, else `f(t) = (841/108)·t + 4/29` (touch slope ≈ 7.787). Effective power ≈ 0.43; one L* unit ≈ one JND. This is the perceptual yardstick: equal L* steps ≈ equal perceived lightness steps.

**Practical implication for astro.** The eye maps luminance roughly logarithmically (Weber–Fechner) at moderate levels and cube-root-like at higher levels. Faint nebulosity sits in the bottom few percent of the linear histogram; bright stars in the top. A *natural* stretch must (a) be approximately linear near the sky background so faint flux ratios survive, (b) compress smoothly through a log/cube-root-like middle so nebula is lifted to comfortable mid-lightness, and (c) roll off highlights so stars saturate gracefully instead of hard-clipping — exactly the asinh / GHS / MTF family. Pure `x^(1/2.2)` gamma is too weak in the toe; pure log crushes the noise floor.

---

## 2. Tone-mapping math for astro

### 2.1 asinh (Lupton et al. 1999)

Original form (AJ 118, 1406):

```
z = asinh(α · I / b) / asinh(α · Q)
```

- `I` — linear intensity (physical units: e⁻, ADU above bias).
- `b` — **softening parameter, in intensity units**: the level below which the stretch is ~linear. This is the knob that protects the noise floor.
- `α` — dimensionless scaling chosen so `α·Q ≫ 1`.
- `Q` — output "top" scale (e.g., 2^bitdepth); sets the knee where log-like behavior begins.

As `I → 0`, `z ≈ (α/b)·I / asinh(αQ)` — linear, so faint signal is preserved proportionally. For `I ≫ b/α`, slope ≈ `1/I` — logarithmic, compressing bright stars. Both limits are exactly what astro wants.

**Practical parameter selection (physical units):** set `b` from the background noise: `b ≈ 2–5 × σ_bg` (expressed in the same units). Rule of thumb: `b` just above the noise floor means the first ~2–5σ of signal stays linear (faint nebula keeps true contrast), everything above compresses. If `b` is too small, noise is stretched and amplified visibly; if too large, the stretch degenerates toward linear and faint structure stays dark.

**Verified implementation form** (astropy `LuptonAsinhStretch`, inputs normalized to [0,1]):

```
y = asinh(Q · x / stretch) · 0.1 / asinh(0.1 · Q)
```

- `stretch` (default 5) = linear prescale, i.e. effectively `1/b` after normalization.
- `Q` (default 8) = softening; `Q → 0` → linear stretch. Larger Q = more log-like.
- Color preservation: the stretch is applied to the *intensity* `I = (R+G+B)/3` (or human-luminance weighted `0.2126R+0.7152G+0.0722B`), then each channel is multiplied by the factor `f(I)/I` (also the Siril asinh/GHS ratio method). Chromaticities preserve; no color cast from the stretch itself.

**Siril asinh (verified from src):** `y' = asinh(β·x')/asinh(β)`, `x' = (x − offset)/(1 − offset)`, applied as the factor `k = asinh(βx')/(x'·asinh β)`. Defaults in the dialog start at stretch ≈ 0–10, black-point offset ~0.0005–0.005 (we recommend deriving offset from robust stats, §2.4).

### 2.2 MTF (midtone transfer function)

Verified equation (Siril `mtf.c`; same semantics as PixInsight's MTF — a one-parameter curve that sends the chosen midtone to 0.5 and is monotonic):

```
xp = (x − lo) / (hi − lo)
y  = (m − 1)·xp / ((2m − 1)·xp − m)
```

- `lo`, `hi` — optional shadow/highlight clip points (output clamped to 0/1 outside).
- `m` — midtone level in [0,1]: `y(m) = 0.5` **always** (check: plug `xp = m` → `y = ½`). `m = 0.5` gives the identity `y = xp`; `m > 0.5` darkens midtones with respect to shadows (S-curve); `m < 0.5` brightens them.
- Inverse exists in closed form (pseudoinverse in the same file) — useful for reversible previews.

Practical use: drag the midtone so the nebula/background sits at the desired lightness; then adjust black/white points via lo/hi. The MTF is monotonic, cheap, and safe — but its curvature is fixed once `m` is set; that is precisely why GHS generalizes it.

### 2.3 GHS (Generalized Hyperbolic Stretch)

Verified against Siril's `ght.c` (identical parameter names to PixInsight's GHS). The curve is **piecewise in four segments** anchored at three control points `LP < SP < HP` on [0,1]:

```
x <  LP : linear tail (slope from D, SP−LP)
LP ≤ x < SP : hyperbolic rise (family depends on B)
SP ≤ x < HP : hyperbolic continuation, mirrored around SP
x ≥  HP : linear tail toward (1,1)
```

The "generalized hyperbolic" family interpolates three curvature families via `B`:

| `B` | segment shape |
|---|---|
| −1 | logarithmic (`ln(1 + D·(…))`) |
| 0 | exponential (`exp(∓D·(…))`) |
| >0 | power law (`(1 + D·B·(…))^(−1/B)`) |

Parameters (UI names):

- **SP (stretch point)** — the input level the user "pivots" on; the curve's inflection/anchoring point. Move it to where your target detail sits (e.g., the histogram peak of the nebula).
- **D (distortion)** — curvature/strength of the hyperbolic part. Larger D = more aggressive compression of the bright side and more lift of the dark side around SP; D = 0 → identity.
- **B (brightness)** — selects the curvature family and the overall bright/dark balance; `B < 0` softens shadows more, `B > 0` lifts them more.
- **LP (lower plateau)** — lift of the dark end; raises the background/black point (use with care: lifts noise).
- **HP (higher plateau)** — compression of highlights; protects stars from clipping.
- **BP (black point)** — pre-subtract offset before stretching (like asinh offset).

**Linked RGB application (verified):** build luminance `f̄ = w_R·R + w_G·G + w_B·B` with human weights `0.2126/0.7152/0.0722` (or even 1/3), stretch luminance to `s(f̄)`, then multiply each channel by `s(f̄)/f̄` — color-preserving. Clip modes: `CLIP` (clamp), `RGBBLEND` (blend stretched-vs-ratio versions with luminance preservation), `RESCALE` / `RESCALEGLOBAL` (per-pixel/global normalization of the brightest channel).

**Practical tuning map** (what to touch when):

| Goal | Change |
|---|---|
| Move overall brightness | SP (pivot) and B |
| More/less contrast near target | D (higher = stronger curve) |
| Background too dark / too bright | LP up / LP down |
| Stars clipping | HP down (compresses highlights) |
| Black point lifted / gradient floor | BP |
| Color cast from stretch | never use per-channel GHS on RGB; use linked |

Interactions: D and SP interact strongly — raising SP moves the curve's steep part up (brightens midtones); compensate with B. LP first, then HP, then re-check D: the plateau knobs are independent of curvature but shift the effective pivot because the segments are fitted to pass continuously through the anchors.

### 2.4 Histogram-based auto-stretch (robust stats)

Target: place black/white from robust statistics, applied **linked** (same LUT for all channels) to preserve color.

Recommended algorithm for AstroStack (STF-style):

```
q_lo = median(img) − k_lo · MAD(img)      # or percentile, e.g. 0.05%
q_hi = median(img) + k_hi · MAD(img)      # or percentile, e.g. 99.9%
black = max(0, q_lo);  white = q_hi
x' = (x − black) / (white − black)        # linear rescale
then apply asinh/MTF/GHS on x'
```

- Defaults: `k_lo = 2.5–3.0`, `k_hi = 5–8` (MAD-based), or symmetric percentile clipping `0.05% / 99.9%`. If background is Gaussian, `1.4826·MAD` ≈ σ; using σ directly is fine.
- Siril's verified auto-stretch defaults: shadows clipped at **−2.80σ from the histogram peak**, target background luminance **0.25** (after stretch) — a good starting target for "natural" brightness.
- **Linked vs per-channel:** always compute one LUT from luminance (or merged histogram) and apply to all channels, except when deliberately correcting per-channel gradients/color casts in linear phase (before stretch). Per-channel auto-stretch is the classic cause of color cast on faint RGB.

---

## 3. Local contrast & detail enhancement

**Unsharp masking.**

```
USM = x + amount · (x − blur(x)),   blur = Gaussian, σ ≈ 1.5–3 px
```

Default: `amount ≈ 0.3–0.5`, `σ ≈ 2 px`. Pitfalls: halos on bright edges (stars) — the classic "fried egg"; amplifies noise in smooth regions. Must be masked (star mask) on astro images.

**Wavelet multiscale contrast (à trous, B3-spline).** Decompose into scale layers with the B3 kernel `[1/16, 1/4, 3/8, 1/4, 1/16]` (verified B3 spline in Siril `Def_Wavelet.h`, `TO1_B3SPLINE`). Boost the detail layers and reconstruct:

```
x' = Σ_l w_l · layer_l,   w_l ≈ 1.15–1.4 for l in {2,3,4}, w_1 = 1
```

Layer 1 is mostly noise — do not boost it (or boost with the denoise threshold). Advantages: isotropic, no directional artifacts, natural for nebulosity. Use the same star mask to suppress boosts where stars dominate.

**CLAHE** (Zuiderveld 1994): tile-wise histogram equalization with a clip limit. Parameters: tile size ≈ 32–64 px, clip limit ≈ 1–3. Tradeoffs: blockiness at tile borders, noise amplification in the background, posterization and halos around stars. Recommended: not a default; use only as a masked, low-amount luminance effect, and never before denoise.

**Enhancing faint nebulosity without amplifying noise:** enhance only scales above the noise floor (wavelet layers 2+), denoise first, keep stars masked, and keep the boost gain < ~1.4 so the noise contribution stays below a JND. The gain budget is set by `sqrt(Σ w_l²·σ_l²) ≤ target_σ` after reconstruction.

---

## 4. Star aesthetics

**Star size/FWHM perception.** A star's perceived "bloat" is set by the visible size of its core/halo after stretch; FWHM below ~1.5–2× the image scale reads as "tight". Saturated cores read as bloated and lose color. Roundness (axis ratio) < ~0.85 (ellipticity > 0.15) reads as tracking/optics defects.

**Star reduction (make nebula visible).** Two robust approaches:
1. **Morphological + inpaint:** build a star mask (threshold on local contrast/PSF shape), erode the masked star pixels, then inpaint the removed area from surrounding background (diffusion). Parameters: mask threshold (e.g., 20–50 in 16-bit), erosion radius ~2–4 px, amount ~50% blend. This shrinks stars without moving nebula flux.
2. **Model-based removal/re-add (StarNet/StarXTerminator style):** separate star and nebula layers with a trained model, shrink the star layer, re-add. Simpler to gate, harder dependency.

Rule: apply star reduction *before* the final stretch when the goal is nebula prominence; keep the re-add scale ≥ 0.5 or stars start to look unnatural.

**Star color neutralization.** Measure median colors of unsaturated star pixels and compare to a reference (G2V white balance or catalog color). Correct the global tint by dividing out the star-color offset — in linear RGB, before stretch. Avoid boosting saturation into the cores; a slightly desaturated core with a colored halo is normal for refractor/OSC data.

**Avoiding bloated cores.** Do not push SP/β so far that star cores clip to pure white; use HP (GHS) or a highlight roll-off in the final curve. Keep deconvolution off the nebula (stars only).

**Deconvolution (Richardson–Lucy with regularization).** Iterative deconvolution:

```
x^{k+1} = x^k · ( (y / (x^k ⊛ p)) ⊛ p̃ ),   plus regularization (Tikhonov/wavelet damping)
```

- Defaults: 20–60 iterations, PSF estimated from stars (ePSF), regularization strength tuned so noise gain < ×2.
- Only on star-dominated regions (star mask); applying to nebula creates spurious detail and amplifies noise. Verify with a PSF-residual check (energy outside core).

---

## 5. The "beauty pipeline" order

1. **Background extraction** (linear): robust polynomial/spline fit to sigma-clipped background samples; subtract; floor at 0. Degree 2 default (3–4 only for strong vignetting/gradients). Mask nebulosity and stars from the sampler (avoid overfit to signal).
2. **Color calibration** (linear): white balance from G2V star(s) or catalog-based photometric calibration (PCC); targets: star colors match reference. Must be *after* background subtraction (offset biases color ratios) and *before* stretch.
3. **Denoise (star-preserving)** (linear): wavelet/multiscale median or edge-preserving (TGV) denoise; 4–5 layers, threshold 2–3σ; protect star profiles (mask). **Reason: any nonlinear stretch amplifies noise, so denoise must come first.**
4. **Star reduction (optional)**: morphological + inpaint or model-based; amount 0.3–0.6; do it here — before stretch — so the stretch doesn't re-emphasize star halos.
5. **Stretch core**: asinh (recommended default) or GHS/MTF:
   - asinh: `b ≈ 2–5×σ_bg` (or normalized β ≈ 5–20); black point from §2.4; target background ≈ 0.25; linked RGB.
   - Alternative GHS: SP = histogram peak of the features, D ≈ 1–3, LP ≈ 0–0.05, HP ≈ 0.9–0.99, B tuned last; linked RGB.
6. **Local contrast**: wavelet boost (layers 2–4, gain 1.2–1.4, star-masked) or masked USM (amount 0.3–0.5, σ ≈ 2).
7. **Final tone curve**: subtle S-curve on the stretched image; set final black level; don't re-stretch the toe.
8. **sRGB encode**: apply the sRGB (or BT.1886) EOTF to the linear workspace, convert to 8-bit with dithering; check for clipping in highlights.

**Interaction warnings:**

- Never stretch before denoise (noise amplification, §1/§3).
- Local contrast after clipping creates posterization/banding — keep the wave before final tone.
- Per-channel stretch ⇒ color cast; per-channel denoise/contrast is fine in L*/L component only.
- GHS/MTF after asinh is fine (compound curves); two *aggressive* stretches are not.
- sRGB encode must be last: applying gamma twice double-stretches.
- Deconvolution on nebula ⇒ artifacts; on stars only.

### Default-parameter table (the beauty pipeline)

| Step | Operation | Parameter | Default |
|---|---|---|---|
| 1 | Background extraction | polynomial degree / sampler cells | 2 / 32–64 per side, σ-clip 3σ |
| 2 | Color calibration | white balance method / tolerance | G2V match, ΔE ≤ 3 |
| 3 | Denoise (star-preserving) | wavelet layers / threshold | 4–5 layers, 2.5σ |
| 4 | Star reduction (optional) | mask threshold / erosion / amount | threshold 30 (16-bit), erosion 3 px, amount 0.5 |
| 5 | Stretch: asinh | β (normalized) / black point / target bg | β = 10; black = median−2.5·MAD; bg target 0.25 |
| 5' | Stretch: GHS (alternative) | SP / D / B / LP / HP | SP = hist peak; D = 2; B = 0 (exp); LP = 0.02; HP = 0.97 |
| 5'' | Stretch: MTF (fine) | m / lo / hi | m = 0.25–0.45; lo/hi = auto robust clips |
| 6 | Local contrast (wavelet) | layers boosted / gain | layers 2–4, gain 1.25, star-masked |
| 6' | Local contrast (USM) | amount / σ | 0.4 / 2.0 px, star-masked |
| 7 | Final tone curve | S-curve α / black lift | α ≈ 1.15, black lift ≈ 0 |
| 8 | sRGB encode | EOTF / dithering | sRGB, ordered dither 8-bit |

---

## 6. Objective aesthetics metrics (acceptance gates)

| Metric | Definition | Gate (suggested) |
|---|---|---|
| Star FWHM | mean/median FWHM of detected stars (PSF fit) | ≤ 1.8× image scale; no growth vs prerender |
| Star roundness | minor/major axis ratio | 0.85–1.00 (ellipticity ≤ 0.15) |
| Star core saturation | % of pixels at clip value within star cores | < 3–5% of star pixels (avoid bloated white cores) |
| Background noise | σ of sky patch (ADU or e⁻), post-denoise | ≤ pre-stretch σ × 1.15 |
| Color error | ΔE00 (CIEDE2000) vs reference star colors | ≤ 2–3 median, ≤ 5 p95 |
| Contrast (local SNR) | (signal − bg)/σ_bg inside nebula patch vs background | ≥ 3 (detectability) |
| Ringing | max negative-lobe amplitude around stars (after deconv/contrast) | < 5% of star peak |
| Artifacts | banding/blockiness detectors (row/column spectra, tile-boundary check) | no visible (manual confirm) |

**Worth automating:** FWHM, roundness, background σ, ΔE, saturation — cheap, stable, and they catch the failure modes that ruin the "beauty" claim (bloated stars, noise amplification, color cast, clipping). Ringing/local-SNR are useful but more expensive; run them as soft gates (report, do not fail).

---

## References

1. Lupton, R., Gunn, J.E., Szalay, A. (1999). *A Modification of the Hubble Deep Field to Bring It to the Observer's Eye.* AJ 118, 1406. (asinh stretch; `z = asinh(αI/b)/asinh(αQ)`.)
2. astropy — `make_lupton_rgb`, `LuptonAsinhStretch` (astropy.org docs; source `astropy/visualization/lupton_rgb.py`).
3. Siril (vendored at `siril-master/`) — `src/filters/ght.c` (GHS), `src/filters/asinh.c`, `src/filters/mtf.c`, `src/filters/mtf.h` (auto-stretch defaults), `src/algos/Def_Wavelet.h` (B3 spline).
4. Stevens, S.S. (1961). *To honor Fechner and repeal his law.* Science; Stevens' power law (Wikipedia).
5. Weber–Fechner law (Wikipedia; modern statement, scotopic failure).
6. CIE 1976 L*a*b* (CIELAB); lightness formula (Wikipedia; threshold (6/29)³).
7. IEC 61966-2-1 (sRGB); Rec. ITU-R BT.1886 (display EOTF).
8. Starck, J.-L., Murtagh, F. (2002). *Astronomical Image and Data Analysis* (à trous B3-spline wavelet; multiscale contrast).
9. Zuiderveld, K. (1994). *Contrast limited adaptive histogram equalization.* Graphics Gems IV (CLAHE).
10. Hanisch, R.J., White, R.L., Gilliland, R.L. (1997). *Deconvolution of Hubble Space Telescope Images and Spectra* (Richardson–Lucy with regularization).
11. PixInsight community GHS / STF / MTF workflow documentation (semantics cross-checked against Siril's implementation).
