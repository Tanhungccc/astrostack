# Registration Module

Image registration (alignment) for astronomical image stacking.

## Overview

The package aligns frames either with the star/triangle matcher used by the
in-memory pipeline, or through the translation/similarity models in the
out-of-core stacker:

1. **Star-Based Alignment** - rotation/scale-invariant triangle matching + RANSAC affine
2. **Distortion Correction** - Brown-Conrady radial/tangential model
3. **Pipeline** - one entry point (`register_images`) with method selection

Registration ladder (plan v5 §2.3): (1) star triangle + RANSAC affine
(primary, `star_alignment.py`); (2) relaxed-floor retries; (3) WCS/restricted
plate-solve bootstrap (separate card, in progress); (4) **hierarchical phase
correlation, translation-only, last resort** (`phase.py`) — accepted only
when the peak/secondary ratio ≥ 1.5 and the response z-score > 0; metadata
flags `translation_only: True`, confidence capped < 0.5; skipped when the
failed star attempt shows rotation > 2°; (5) reject with a typed reason
(`pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`)
— a frame that fails every rung is never stacked. `--reg-method dft` forces
rung 4 directly. The former "do not reintroduce a DFT branch" note is
superseded by BUILD_PLAN v5 §2.3 (adjudication 25 ruling 1).

## Modules

### `star_alignment.py`

Triangle pattern matching for rotation/scale/shear-invariant alignment.

**Key Functions:**
- `detect_stars(img)` - Find bright stars using local maxima
- `build_triangle_patterns(stars)` - Create geometric invariants
- `match_triangles(ref_tri, mov_tri)` - Match patterns between images
- `compute_affine_transform(ref_stars, mov_stars, matches)` - RANSAC-based transform

**Features:**
- Rotation and scale invariant triangle descriptors
- RANSAC with per-unique-pair confidence (never count points twice)
- Full affine transform (6 DOF)

**Best for:** large shifts, rotated images, wide-field imagery

### `distortion.py`

Optical distortion modelling and correction.

**Key Functions:**
- `fit_distortion_model(ref_points, distorted_points)` - Fit Brown-Conrady model
- `apply_distortion_correction(img, model)` - Correct image distortion

**Features:**
- Radial distortion (`k1`, `k2`)
- Tangential distortion (`p1`, `p2`)
- Interpolation via `scipy.ndimage`

**Best for:** wide-field telescopes, fish-eye lenses, field curvature

### `pipeline.py`

Unified registration interface.

**Key Functions:**
- `register_images(ref, mov, method='auto', ...)` - Register with the selected method
- `register_image_list(images, ref_index=0, ...)` - Register a sequence

**Supported Methods:**
- `RegistrationMethod.STAR_BASED` - force star-based alignment
- `RegistrationMethod.AUTO` - full ladder: star primary, phase correlation as
  last resort (2° rotation veto applies)
- `RegistrationMethod.HYBRID` - same full ladder as AUTO
- `RegistrationMethod.DFT` - force the phase-correlation last-resort rung
  (translation-only, gated)

**Returns:** `RegistrationResult` with:
- `registered_image` - aligned image
- `translation` - `(dx, dy)` displacement
- `transform_matrix` - 3x3 affine matrix (optional)
- `correlation_peak` - star path: legacy `1.0`; PC path: the peak/secondary
  ratio of the accepted stage (gate >= 1.5)
- `confidence` - unique inlier-pair fraction `[0, 1]` (PC results capped < 0.5)
- `method` - method actually used

## Usage

### Star-Based Registration

```python
from astrostack.registration import (
    detect_stars, register_images, RegistrationMethod,
)

ref_stars = detect_stars(reference_img, max_stars=50)
print(f"Found {len(ref_stars)} stars")

result = register_images(
    reference_img,
    moving_img,
    method=RegistrationMethod.STAR_BASED,
    return_matrix=True,
)
print(result.transform_matrix)
aligned = result.registered_image
```

### Auto-Select Pipeline

```python
from astrostack.registration import register_images

result = register_images(reference_img, moving_img, method="auto")
print(result.method, result.translation, result.confidence)
aligned = result.registered_image
```

### Distortion Correction

```python
from astrostack.registration import fit_distortion_model, apply_distortion_correction

model = fit_distortion_model(ideal_points, distorted_points)
corrected = apply_distortion_correction(distorted_img, model)
```

## Algorithm Details

### Star Triangle Matching

1. Detect bright stars (local maxima above threshold)
2. Build triangles from the brightest star triplets
3. Compute geometric invariants (side ratios + largest angle)
4. Match triangles between images using the invariants
5. RANSAC over unique star pairs → affine transform
6. Refine with all inliers

**Complexity:** O(N³) for triangle building, O(M²) for matching

### Distortion Model

Brown-Conrady radial + tangential model:

```
x' = x(1 + k1*r² + k2*r⁴) + 2*p1*xy + p2*(r² + 2x²)
y' = y(1 + k1*r² + k2*r⁴) + p1*(r² + 2y²) + 2*p2*xy
```

`r² = (x - cx)² + (y - cy)²`.

## Accuracy

### Star-Based Affine
- Translation: ±0.5 px
- Rotation: ±0.1° (with >10 matched stars)
- Scale: ±1% (with >10 matched stars)

### Distortion Correction
- Residual error: <0.5 px (after 2nd-order polynomial fit)

## Limitations

- **Star-based:** needs enough stars; fails on sparse/suppressed fields, and
  the pipeline rejects a frame instead of stacking it unaligned
- **Distortion:** requires matched star pairs; a low-order polynomial may not
  fit complex optics
- **Phase correlation:** translation-only last resort, gated (peak/secondary
  ratio >= 1.5, z > 0); rotation/scale for the out-of-core stack come from
  `astrostack.cfa` / the ECC similarity path, not from this package's PC rung

## References

- Siril `src/registration/matching/match.c` and `3stars.c` (GPL-3.0, read as a
  mathematical reference only)
- Triangle matching: Groth (1986), astrometry.net
- Brown-Conrady model: Brown (1966)

## See Also

- `examples/registration_demo.py`
- `tests/test_registration.py`, `tests/test_registration_geometry.py`
