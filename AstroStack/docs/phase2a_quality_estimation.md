# Phase 2a: Quality Estimation Module

## Overview

Complete quality estimation system for astrophotography images, based on algorithms from Siril quality.c (335 lines). Enables automated image quality assessment for stacking workflow.

## Modules Implemented

### 1. PSF Fitting (`src/astrostack/quality/psf.py`)

**Point Spread Function analysis with two profile types:**

- **Moffat Profile**: `PSF(r) = A / (1 + (r/α)²)^β + bg`
  - Better for atmospheric seeing with extended wings
  - Typical β = 2–4 for astronomical turbulence
  - FWHM = 2α√(2^(1/β) - 1)

- **Gaussian Profile**: `PSF(r) = A·exp(-(r/σ)²) + bg`
  - Simpler model for well-sampled stars
  - FWHM = 2.355σ

**Features:**
- `scipy.optimize.curve_fit` for non-linear fitting
- Robust fitting with sigma-clipping (outlier rejection)
- Automatic profile selection by R² comparison
- Returns fit parameters, goodness-of-fit, and FWHM

**API:**
```python
result = fit_psf_auto(star_data, center=(x, y), robust=True)
# Returns: PSFFitResult(type, parameters, r_squared, fwhm, success)
```

### 2. Star Detection (`src/astrostack/quality/star_detection.py`)

**Laplacian of Gaussian (LoG) blob detection:**

- Background estimation via median filtering
- LoG = -∇²G where G is Gaussian smoothing
- Threshold detection in units of background σ
- Minimum separation constraint
- Sub-pixel centroid refinement (2D Gaussian fit via scipy.optimize)

**Features:**
- Returns: (x, y, brightness, background, SNR)
- Handles crowded fields with min_separation
- Background-subtracted detection
- Star extraction with padding for edge cases

**API:**
```python
stars = detect_and_refine_stars(image, sigma=2.0, threshold=3.0, 
                                min_separation=10, max_stars=50)
```

### 3. FWHM Measurement (`src/astrostack/quality/fwhm.py`)

**Two measurement methods:**

1. **Radial Profile**: Direct measurement from azimuthally-averaged intensity
   - Computes radial bins around centroid
   - Finds half-maximum crossings with linear interpolation
   - Fast but less accurate

2. **PSF Fitting**: FWHM from best-fit profile
   - Uses `fit_psf_auto` for Moffat/Gaussian
   - More accurate, handles complex profiles
   - Automatic fallback to profile method

**Features:**
- `measure_image_fwhm`: Median FWHM from multiple stars
- Pixels ↔ arcseconds conversion with plate scale
- Seeing estimation with airmass correction: FWHM ∝ (airmass)^0.6

**API:**
```python
measurement = measure_image_fwhm(image, pixel_scale=1.5, 
                                 num_stars=50, method='psf')
# Returns: FWHMMeasurement(fwhm_pixels, fwhm_arcseconds, method)
```

### 4. Quality Scoring (`src/astrostack/quality/quality_score.py`)

**Overall quality metric (0–100 scale):**

```
quality = 100 × fwhm_score × snr_score × saturation_score
```

**Component scores:**

1. **FWHM Score**: `exp(-((FWHM - ideal_FWHM) / ideal_FWHM)²)`
   - Gaussian penalty from ideal seeing
   - Peak = 1.0 at ideal, decays for poor seeing

2. **SNR Score**: Sigmoid scaling [min_snr, max_snr] → [0, 1]
   - Default: SNR 10 → 0.1, SNR 100 → 0.9
   - Smooth transition for dynamic range

3. **Saturation Score**: Linear penalty above threshold
   - `1.0` if saturation < 1%
   - `0.0` if fully saturated

**Workflow automation:**
- `rank_images_by_quality(scores)` → sorted indices
- `filter_images_by_quality(scores, min_score=50)` → threshold filter
- `select_best_images(scores, fraction=0.5)` → top 50%

**API:**
```python
quality = compute_quality_score(image, ideal_fwhm=2.5, num_stars=50)
# Returns: QualityScore(score, metrics)
# metrics: FWHM, SNR, saturation, num_stars, component scores
```

## Test Coverage

**29 tests in `tests/test_quality_estimation.py`:**

### PSF Fitting (8 tests)
- ✓ Gaussian/Moffat profile formulas
- ✓ FWHM computation accuracy
- ✓ Fitting on synthetic stars (R² > 0.90)
- ✓ Automatic profile selection
- ✓ Robust fitting with outliers

### Star Detection (6 tests)
- ✓ Background estimation
- ✓ Single/multiple star detection
- ✓ Minimum separation constraint
- ✓ Sub-pixel centroid refinement
- ✓ Star image extraction

### FWHM Measurement (5 tests)
- ✓ Radial profile computation
- ✓ Profile-based FWHM (reasonable accuracy)
- ✓ PSF-based FWHM (±15% accuracy)
- ✓ Image-wide median FWHM
- ✓ Pixel/arcsecond conversion

### Quality Scoring (6 tests)
- ✓ FWHM score optimal/degraded cases
- ✓ SNR score scaling
- ✓ Saturation penalty
- ✓ Overall quality computation
- ✓ Image ranking/filtering

### Integration (3 tests)
- ✓ PSF fitting performance (<1s per star)
- ✓ Star detection performance (512×512 in <30s)
- ✓ Full quality scoring performance (<60s)

### Real Data (1 test)
- ⊘ Eagle Nebula processing (skipped, awaiting sample FITS)

**Result: 28 passed, 1 skipped, 0 failures**

## Usage Examples

### Basic Quality Assessment

```python
from astrostack.quality import compute_quality_score

# Load image
image = load_fits("M42_001.fits")

# Compute quality
quality = compute_quality_score(image, ideal_fwhm=2.5, num_stars=50)

print(f"Quality: {quality.score:.1f}/100")
print(f"FWHM: {quality.metrics.fwhm_pixels:.2f} pixels")
print(f"SNR: {quality.metrics.snr:.1f}")
print(f"Saturation: {quality.metrics.saturation*100:.1f}%")
print(f"Stars detected: {quality.metrics.num_stars}")
```

### Image Selection for Stacking

```python
from astrostack.quality import (
    compute_quality_score, select_best_images
)

# Assess all frames
scores = []
for frame in frames:
    quality = compute_quality_score(frame, ideal_fwhm=2.5)
    scores.append(quality)

# Select best 50% for stacking
best_indices = select_best_images(scores, fraction=0.5)
best_frames = [frames[i] for i in best_indices]

# Stack only high-quality frames
stacked = stack_images(best_frames)
```

### Detailed PSF Analysis

```python
from astrostack.quality import (
    detect_and_refine_stars, extract_star_image, fit_psf_auto
)

# Detect stars
stars = detect_and_refine_stars(image, max_stars=10)

# Analyze brightest star
star = stars[0]
star_img, center = extract_star_image(image, star.x, star.y, size=32)

# Fit PSF
result = fit_psf_auto(star_img, center, robust=True)

if result.success:
    print(f"Profile: {result.profile_type}")
    print(f"FWHM: {result.fwhm:.2f} pixels")
    print(f"R²: {result.r_squared:.4f}")
    print(f"Parameters: {result.parameters}")
```

## Algorithm Notes

### PSF Profile Selection

- **Moffat** better for real astronomical seeing (extended wings)
- **Gaussian** adequate for well-sampled, near-diffraction-limited stars
- Auto mode: fits both, returns higher R²

### Robust Fitting

Iterative sigma-clipping:
1. Fit PSF to all points
2. Compute residuals
3. Exclude points > 3σ from fit
4. Re-fit using inliers only
5. Repeat until convergence

Handles hot pixels, cosmic rays, neighboring stars.

### Star Detection Sensitivity

- `sigma=2.0`: Gaussian smoothing scale (match typical seeing)
- `threshold=3.0`: Detection threshold in background σ units
- Lower threshold → more stars but more false positives
- Higher threshold → fewer stars but higher purity

### Quality Score Interpretation

- **90–100**: Excellent (sharp, high SNR, no saturation)
- **70–89**: Good (acceptable for stacking)
- **50–69**: Marginal (usable but not ideal)
- **<50**: Poor (consider rejecting)

Adjust `ideal_fwhm` based on your optical system and sampling.

## Performance

Measured on 512×512 synthetic star field (30 stars):

- **PSF fitting**: ~50 ms per star
- **Star detection**: ~1.5 s for full frame
- **Full quality score**: ~10 s (includes detection + FWHM + SNR)

Real-world performance depends on:
- Image size
- Number of stars
- Star crowding
- Noise level

## Dependencies

- **NumPy**: Array operations
- **SciPy**: Optimization (curve_fit, minimize), filters (gaussian, laplace, median)
- **scikit-image**: (potential future use for advanced blob detection)

All requirements already in `pyproject.toml`.

## Future Enhancements

Potential additions for Phase 3+:
- Ellipticity measurement (elongation from tracking errors)
- Background gradient detection
- Focus metric (contrast-based)
- Cloud/transparency estimation
- Per-star quality map visualization
- GPU acceleration for large images

## References

- **Siril quality.c**: Reference implementation (335 lines)
- **Moffat (1969)**: "A Theoretical Investigation of Focal Stellar Images..."
- **Laplacian of Gaussian**: Marr & Hildreth blob detection (1980)
- **Atmospheric seeing**: Fried parameter, Kolmogorov turbulence theory
