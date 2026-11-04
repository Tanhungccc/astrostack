# AstroStack C++ Backend — Pseudocode & Algorithm Notes

Source of truth for the algorithms studied from `siril-master/` (Siril).
Priority is given to what AstroStack currently lacks or implements incorrectly.

## 1. Architecture (Siril)
- Sequence-based: a `sequence` holds N frames, layers (RGB channels), registration data, distortion params.
- Processing is tile-based / streaming to bound RAM.
- Backends: CPU (OpenMP), GPU (CUDA/OpenCL) selectable.
- GUI (GTK4) ↔ core (headless-capable) via `gui_iface` callbacks.

## 2. Star Alignment (Registration)
Siril approach (multi-stage, robust):
1. Detect stars per frame (local maxima above bg + k*sigma, with FWHM).
2. For each moving frame vs reference:
   a. Build triangle descriptors from top-N stars (side lengths sorted) for matching.
   b. RANSAC over candidate correspondences to find an affine/homography model.
   c. Refine with sub-pixel least squares (ECC or star centroid residual).
3. Store transformation (translation/rotation/scale) per frame.
4. Apply via inverse warp (bicubic) with border handling.

AstroStack currently: phase correlation / ECC on green channel only. Missing: star matching + RANSAC + affine. Priority: implement star-based registration with RANSAC for robustness.

Pseudo-code:
```
function register(reference, moving):
    ref_stars = detect_stars(reference, N=200)
    mov_stars = detect_stars(moving, N=200)
    matches = triangle_match(ref_stars, mov_stars)   // geometric hashing
    model = RANSAC(matches, model=affine, iters=1000, thresh=2px)
    if model inliers < MIN_INLIERS: fallback to phase_correlation
    refine(model, mov_stars) via least_squares
    return model
```

## 3. Debayer (CFA)
Siril supports: bilinear, VNG, AHD, super-pixel, and proper CFA offset handling.
AstroStack: only bilinear (and convert_pattern_to_grbg). Priority: add VNG/AHD for quality; keep bilinear for speed in stacking.

Pseudo-code (VNG high level):
```
for each pixel:
    compute gradients in 4 directions
    interpolate along lowest-gradient directions
    average valid interpolated values
```

## 4. Stacking
Siril: mean/median/sigma-clip/Winsorized, with per-pixel weights, normalization by exposure, and drizzle. AstroStack has most; priority: exposure normalization and better outlier rejection (Winsorized already).

## 5. Display / Stretch
Siril uses MTF (midtones transfer) with auto black/white points and per-channel or luminance-based stretch. AstroStack now uses shared luminance stretch + MTF option.

Pseudo-code (MTF):
```
function stretch_mtf(image, midtones=0.12, shadows_pct=5):
    for each channel (or luminance-shared):
        lo = percentile(image, shadows_pct)
        hi = percentile(image, 99.9)
        norm = clip((image - lo)/(hi - lo), 0, 1)
        out = ((mid-1)*norm) / ((2*mid-1)*norm - mid)
        out = clip(out, 0, 1)
    return uint8(out*255)
```

## 6. Distortion / Astrometry
Siril supports distortion correction and astrometric registration. AstroStack: not implemented. Priority: low (future).

## 7. Integration priority for AstroStack
1. Robust star registration (RANSAC) — highest impact on alignment quality.
2. Better debayer (VNG/AHD) for final display/export.
3. Exposure normalization in stacking.
4. MTF display (done).
5. Distortion correction (future).
