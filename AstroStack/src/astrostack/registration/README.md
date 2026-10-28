# Registration Module

Image registration (alignment) algorithms for astronomical image stacking.

## Overview

The registration module provides multiple algorithms for aligning images before stacking:

1. **DFT Cross-Correlation** - Fast FFT-based translation detection with sub-pixel refinement
2. **Star-Based Alignment** - Rotation/scale-invariant triangle pattern matching
3. **Distortion Correction** - Barrel/pincushion distortion modeling and correction
4. **Auto-Selection Pipeline** - Intelligent method selection based on image characteristics

## Modules

### `dft_correlation.py`

FFT-based phase correlation for translation-only alignment.

**Key Functions:**
- `compute_dft_shift(ref, mov)` - Compute translation between images
- Returns: `DFTShiftResult` with integer and sub-pixel displacements

**Features:**
- Background plane removal to reduce low-frequency bias
- Hann window to suppress edge discontinuities
- Parabolic sub-pixel refinement
- RGB image support (automatic luminance conversion)

**Best for:** Small translations, uniform fields, fast alignment

### `star_alignment.py`

Triangle pattern matching for rotation/scale/shear invariant alignment.

**Key Functions:**
- `detect_stars(img)` - Find bright stars using local maxima
- `build_triangle_patterns(stars)` - Create geometric invariants
- `match_triangles(ref_tri, mov_tri)` - Match patterns between images
- `compute_affine_transform(ref_stars, mov_stars, matches)` - RANSAC-based transform

**Features:**
- Rotation and scale invariant triangle descriptors
- RANSAC for robust outlier rejection
- Supports full affine transformations (6 DOF)
- Handles complex transformations DFT cannot

**Best for:** Large shifts, rotated images, wide-field imagery

### `distortion.py`

Optical distortion modeling and correction.

**Key Functions:**
- `fit_distortion_model(ref_points, distorted_points)` - Fit Brown-Conrady model
- `apply_distortion_correction(img, model)` - Correct image distortion

**Features:**
- Radial distortion (k1, k2 coefficients)
- Tangential distortion (p1, p2 coefficients)
- High-quality interpolation with scipy.ndimage
- Handles both barrel and pincushion distortion

**Best for:** Wide-field telescopes, fish-eye lenses, correcting field curvature

### `pipeline.py`

Unified registration interface with automatic method selection.

**Key Functions:**
- `register_images(ref, mov, method='auto')` - Register images with selected method

**Supported Methods:**
- `RegistrationMethod.DFT` - Force DFT cross-correlation
- `RegistrationMethod.STAR_BASED` - Force star-based alignment
- `RegistrationMethod.HYBRID` - Try star-based, fallback to DFT
- `RegistrationMethod.AUTO` - Auto-select based on image complexity

**Returns:** `RegistrationResult` with:
- `registered_image` - Aligned image
- `translation` - (dx, dy) displacement
- `transform_matrix` - 3x3 affine matrix (optional)
- `correlation_peak` - Alignment quality metric
- `confidence` - Match confidence [0, 1]
- `method` - Method actually used

## Usage Examples

### Simple DFT Registration

```python
from astrostack.registration import compute_dft_shift

# Compute shift between images
result = compute_dft_shift(reference_img, moving_img)
print(f"Shift: dx={result.subpixel_dx:.2f}, dy={result.subpixel_dy:.2f}")
print(f"Correlation: {result.correlation_peak:.2f}")
```

### Star-Based Registration

```python
from astrostack.registration import detect_stars, register_images, RegistrationMethod

# Detect stars
ref_stars = detect_stars(reference_img, max_stars=50)
print(f"Found {len(ref_stars)} stars")

# Register with star-based method
result = register_images(
    reference_img, 
    moving_img, 
    method=RegistrationMethod.STAR_BASED,
    return_matrix=True
)
print(f"Transform matrix:\n{result.transform_matrix}")
```

### Auto-Select Pipeline

```python
from astrostack.registration import register_images

# Let the pipeline choose the best method
result = register_images(reference_img, moving_img, method='auto')
print(f"Used method: {result.method}")
print(f"Translation: {result.translation}")
print(f"Confidence: {result.confidence:.2f}")

# Use registered image
aligned_img = result.registered_image
```

### Distortion Correction

```python
from astrostack.registration import fit_distortion_model, apply_distortion_correction

# Fit distortion from matched point pairs
model = fit_distortion_model(ideal_points, distorted_points)
print(f"Radial: k1={model.k1:.6f}, k2={model.k2:.6f}")

# Correct image
corrected = apply_distortion_correction(distorted_img, model)
```

## Algorithm Details

### DFT Cross-Correlation

1. Convert images to grayscale (if RGB)
2. Remove background plane (optional)
3. Apply Hann window
4. Compute FFT of both images
5. Cross-correlation: `IFFT(conj(F_ref) * F_mov)`
6. Find correlation peak → integer shift
7. Parabolic fit around peak → sub-pixel refinement

**Complexity:** O(N log N) for N = width × height

### Star Triangle Matching

1. Detect bright stars (local maxima above threshold)
2. Build triangles from brightest star triplets
3. Compute geometric invariants:
   - Side length ratios (scale/rotation invariant)
   - Largest angle
4. Match triangles between images using invariants
5. RANSAC to find robust affine transform
6. Refine with all inliers

**Complexity:** O(N³) for triangle building, O(M²) for matching

### Distortion Model

Brown-Conrady radial + tangential model:

```
x' = x(1 + k1*r² + k2*r⁴) + 2*p1*xy + p2*(r² + 2x²)
y' = y(1 + k1*r² + k2*r⁴) + p1*(r² + 2y²) + 2*p2*xy
```

Where:
- `k1, k2` = radial distortion coefficients
- `p1, p2` = tangential distortion coefficients
- `r² = (x - cx)² + (y - cy)²`

## Performance

Typical benchmarks (Intel i7, 2.5 GHz):

| Method | 64×64 | 256×256 | 1024×1024 |
|--------|-------|---------|-----------|
| DFT    | 5 ms  | 25 ms   | 150 ms    |
| Star   | 20 ms | 80 ms   | 400 ms    |

Star-based timing depends on number of detected stars (typically 20-100).

## Accuracy

### DFT Translation
- Integer shift: ±0.5 pixels
- Sub-pixel refinement: ±0.1 pixels (for SNR > 10)

### Star-Based Affine
- Translation: ±0.5 pixels
- Rotation: ±0.1° (with >10 matched stars)
- Scale: ±1% (with >10 matched stars)

### Distortion Correction
- Residual error: <0.5 pixels (after 2nd-order polynomial fit)

## Limitations

- **DFT:** Translation only (no rotation/scale), requires overlap >50%, sensitive to brightness gradients
- **Star-based:** Needs ≥3 stars, fails with sparse fields, computationally expensive
- **Distortion:** Requires calibration targets or matched star pairs, polynomial may not fit complex optics

## References

Based on algorithms from:
- Siril's `registration.c` (GPL-3.0)
- Phase correlation: Kuglin & Hines (1975)
- Triangle matching: Groth (1986), astrometry.net
- Brown-Conrady model: Brown (1966)

## See Also

- `examples/registration_demo.py` - Complete usage examples
- `tests/test_registration.py` - Comprehensive test suite
