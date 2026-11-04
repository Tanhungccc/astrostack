# AstroStack Phase 4: Celestial Database Integration

> Current implementation note: catalog loading/query and a bounded local
> triangle/RANSAC plate solver are available in `src/astrostack/celestial`.
> Remote Gaia photometry remains optional and network-dependent; blind
> all-sky solving, CUDA catalog acceleration, and annotation drawing are not
> verified deliverables.

## Overview

Phase 4 adds **Plate Solving** and **Photometric Color Calibration (PCC)** capabilities to AstroStack, enabling:

1. **Automatic coordinate recognition** (RA/Dec) from star patterns
2. **Scientific color calibration** using reference star catalogs
3. **Object annotation** (Messier, NGC, IC objects)
4. **Aperture photometry** for scientific measurements

**Reference**: Siril's implementation analyzed from `siril-master/` source code

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Celestial Database Module                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────┐  ┌──────────────────┐                │
│  │  Plate Solver   │  │  Star Catalogs   │                │
│  │                 │  │                  │                │
│  │ • Star pattern  │  │ • NOMAD/Gaia    │                │
│  │   matching      │  │ • Tycho-2       │                │
│  │ • Triangle hash │  │ • APASS         │                │
│  │ • WCS solution  │  │ • Local files   │                │
│  └────────┬────────┘  └────────┬─────────┘                │
│           │                    │                           │
│           └────────┬───────────┘                           │
│                    │                                       │
│  ┌─────────────────▼────────────────────────┐             │
│  │   Photometric Color Calibration (PCC)    │             │
│  │                                           │             │
│  │  • Extract reference stars from catalog  │             │
│  │  • Measure instrumental magnitudes       │             │
│  │  • Compute B-V color index              │             │
│  │  • Apply RGB scale factors              │             │
│  └─────────────────┬─────────────────────────┘             │
│                    │                                       │
│  ┌─────────────────▼────────────────────────┐             │
│  │        Object Annotation Module          │             │
│  │                                           │             │
│  │  • Query Messier/NGC/IC catalogs        │             │
│  │  • Draw labels on image                 │             │
│  │  • Export annotated FITS/TIFF           │             │
│  └───────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────┘
```

---

## 1. Celestial Database Structure

### 1.1 Available Catalogs (from Siril `data/`)

| File | Type | Count | Purpose |
|------|------|-------|---------|
| `stars.csv` | Bright stars | ~1000 | Plate solving, PCC reference |
| `messier.csv` | Deep sky | 110 | Object annotation |
| `ngc.csv` | NGC catalog | ~7000 | Object annotation |
| `ic.csv` | IC catalog | ~5000 | Object annotation |
| `constellations.csv` | Star patterns | - | Overlay drawing |

### 1.2 Star Catalog Schema

```csv
name,ra,dec,pmra,pmdec,mag,alias
CG And,0.18181,45.253335,17.745,0.607,6.347,
```

Fields:
- `ra`: Right Ascension (degrees, J2000)
- `dec`: Declination (degrees, J2000)
- `pmra`, `pmdec`: Proper motion (mas/year)
- `mag`: Visual magnitude
- `alias`: Alternative names

### 1.3 Deep Sky Object Schema

```csv
name,ra,dec,diameter,mag,alias
M1,83.63322,22.014467,6,8.4,Crab nebula/NGC1952/Sh2-244
```

Fields:
- `diameter`: Angular size (arcmin)
- `mag`: Integrated magnitude
- `alias`: Cross-references

---

## 2. Plate Solving Algorithm

### 2.1 Triangle Hashing Method

**Input**: Star positions extracted from image  
**Output**: WCS (World Coordinate System) solution

**Steps**:

1. **Star Detection**
   - Extract bright stars using PSF fitting
   - Select N brightest (typically 50-200)
   - Compute image coordinates (x, y)

2. **Triangle Construction**
   - Build all triplets (i, j, k) where i < j < k
   - For each triangle, compute:
     - Side ratios: `r1 = d_ij / d_ik`, `r2 = d_jk / d_ik`
     - Hash: `hash = (r1, r2, angle_ijk)`

3. **Catalog Matching**
   - Load star catalog for field of view estimate
   - Build reference triangles from catalog
   - Hash lookup to find matching candidates

4. **RANSAC Verification**
   - Sample 3-4 matching triangles
   - Fit affine/projective transform
   - Count inliers (tolerance: 1-2 pixels)
   - Iterate until convergence

5. **WCS Solution**
   - Fit final transform: image → celestial
   - Compute plate scale (arcsec/pixel)
   - Rotation angle
   - Center coordinates (RA, Dec)

**Reference**: `siril-master/src/algos/astrometry_solver.c` (2346 lines)

---

## 3. Photometric Color Calibration (PCC)

### 3.1 Algorithm Overview

**Goal**: Adjust RGB channel gains to match scientific star colors

**Input**:
- Stacked image (RGB or mono with filters)
- WCS solution from plate solver
- Star catalog with B-V color indices

**Output**:
- Calibrated RGB scale factors
- Color-corrected image

### 3.2 Mathematical Foundation

#### B-V Color Index
```
B-V = mag_B - mag_V
```
Where:
- `mag_B`: Blue magnitude (λ = 445 nm)
- `mag_V`: Visual magnitude (λ = 551 nm)

#### RGB Channel Scaling
```python
R_cal = R_raw × k_R
G_cal = G_raw × k_G  # typically k_G = 1.0 (reference)
B_cal = B_raw × k_B
```

Scale factors derived from:
```
k_R / k_G = f(B-V)  # Red/Green ratio from color temperature
k_B / k_G = g(B-V)  # Blue/Green ratio
```

### 3.3 Implementation Steps

1. **Extract Reference Stars**
   ```python
   for star in detected_stars:
       (ra, dec) = wcs.pixel_to_world(star.x, star.y)
       catalog_star = query_catalog(ra, dec, radius=5_arcsec)
       if catalog_star:
           reference_stars.append((star, catalog_star))
   ```

2. **Measure Instrumental Colors**
   ```python
   for (image_star, catalog_star) in reference_stars:
       aperture = CircularAperture(star.x, star.y, radius=10_px)
       flux_R = aperture_photometry(R_channel, aperture)
       flux_G = aperture_photometry(G_channel, aperture)
       flux_B = aperture_photometry(B_channel, aperture)
       
       instr_B_V = -2.5 * log10(flux_B / flux_G)  # Instrumental B-V
       catalog_B_V = catalog_star.B_V
   ```

3. **Linear Fit**
   ```python
   # Fit: instr_B_V = a + b × catalog_B_V
   a, b = linear_regression(catalog_B_V, instr_B_V)
   
   # Compute scale factors
   k_R = median([flux_R / flux_G for star in reference_stars])
   k_B = median([flux_B / flux_G for star in reference_stars])
   ```

4. **Apply Calibration**
   ```python
   R_calibrated = R_raw * k_R
   G_calibrated = G_raw * 1.0  # Reference channel
   B_calibrated = B_raw * k_B
   ```

**Reference**: `siril-master/src/algos/photometric_cc.c` (1185 lines)

---

## 4. Implementation Plan

### 4.1 Module Structure

```
src/astrostack/
└── celestial/
    ├── __init__.py
    ├── catalogs/
    │   ├── __init__.py
    │   ├── loader.py          # CSV catalog parser
    │   ├── query.py           # Spatial queries (k-d tree)
    │   └── download.py        # Online catalog access (SIMBAD, VizieR)
    ├── plate_solving/
    │   ├── __init__.py
    │   ├── triangle_hash.py   # Triangle matching algorithm
    │   ├── wcs_solver.py      # WCS fitting
    │   └── astap_wrapper.py   # Optional: ASTAP CLI wrapper
    ├── photometry/
    │   ├── __init__.py
    │   ├── pcc.py             # Photometric color calibration
    │   ├── aperture.py        # Aperture photometry
    │   └── magnitude.py       # Magnitude calculations
    └── annotation/
        ├── __init__.py
        ├── object_finder.py   # Query DSO catalogs
        └── drawer.py          # Draw labels on image
```

### 4.2 C/CUDA Acceleration

**Critical Performance Bottlenecks**:
1. Triangle hash computation: O(N³) for N stars → CUDA parallelization
2. k-d tree nearest neighbor: Already fast (scipy.spatial.cKDTree)
3. Aperture photometry: CUDA sum reduction

**New CUDA Kernels**:
```cpp
// src/native/src/cuda/plate_solving.cu
__global__ void build_triangle_hashes(
    const float* star_x, const float* star_y, int n_stars,
    float* hash_table, int* hash_indices
);

__global__ void ransac_affine_fit(
    const float* ref_x, const float* ref_y,
    const float* img_x, const float* img_y,
    int n_pairs, float tolerance,
    float* best_transform, int* inlier_count
);
```

### 4.3 Dependencies

**Python Packages**:
- `astropy`: WCS handling, FITS I/O, coordinate transforms
- `astroquery`: Online catalog queries (SIMBAD, VizieR, Gaia)
- `scipy`: k-d tree for spatial indexing
- `pandas`: CSV catalog parsing

**Optional External Tools**:
- `ASTAP`: Fast plate solver CLI (for comparison/fallback)
- `astrometry.net`: Alternative solver

**Install**:
```bash
pip install astropy astroquery scipy pandas
```

---

## 5. Usage Examples

### 5.1 Plate Solving

```python
from astrostack.celestial.plate_solving import WCSSolver
from astropy.io import fits

# Load image
data = fits.getdata("stacked_image.fits")

# Solve plate
solver = WCSSolver(
    catalog_path="data/stars.csv",
    fov_estimate=1.5,  # degrees
    pixel_scale_estimate=2.0  # arcsec/pixel
)

wcs = solver.solve(data)
print(f"Center: RA={wcs.ra_center:.4f}° Dec={wcs.dec_center:.4f}°")
print(f"Scale: {wcs.pixel_scale:.2f} arcsec/pixel")
print(f"Rotation: {wcs.rotation:.1f}°")
```

### 5.2 Photometric Color Calibration

```python
from astrostack.celestial.photometry import PhotometricCalibrator
from astropy.wcs import WCS

# Assume WCS already solved
wcs = WCS(fits.getheader("stacked_image.fits"))

# Load RGB channels
R, G, B = load_rgb_channels("stacked_image.fits")

# Calibrate
calibrator = PhotometricCalibrator(
    catalog="data/stars.csv",
    wcs=wcs
)

R_cal, G_cal, B_cal, scale_factors = calibrator.calibrate(R, G, B)
print(f"Scale factors: R={scale_factors['R']:.3f}, "
      f"G={scale_factors['G']:.3f}, B={scale_factors['B']:.3f}")
```

### 5.3 Object Annotation

```python
from astrostack.celestial.annotation import ObjectAnnotator

annotator = ObjectAnnotator(
    catalogs=["data/messier.csv", "data/ngc.csv"],
    wcs=wcs
)

# Find objects in field
objects = annotator.find_objects(
    fov_degrees=1.5,
    mag_limit=12.0
)

# Draw labels
annotated_img = annotator.draw_labels(
    image=rgb_image,
    objects=objects,
    font_size=12,
    color=(255, 255, 0)
)
```

---

## 6. Integration with Existing Pipeline

### 6.1 Extended Workflow

```python
from astrostack.integration.pipeline import StackingPipeline
from astrostack.celestial.plate_solving import WCSSolver
from astrostack.celestial.photometry import PhotometricCalibrator

# Step 1-3: Registration + Stacking (existing)
pipeline = StackingPipeline(use_gpu=True)
stacked = pipeline.stack_images(light_frames)

# Step 4: Plate Solving
solver = WCSSolver(catalog_path="data/stars.csv")
wcs = solver.solve(stacked)
stacked.header.update(wcs.to_header())  # Add WCS to FITS header

# Step 5: PCC
calibrator = PhotometricCalibrator(catalog="data/stars.csv", wcs=wcs)
R, G, B = split_rgb(stacked)
R_cal, G_cal, B_cal, _ = calibrator.calibrate(R, G, B)
stacked_cal = merge_rgb(R_cal, G_cal, B_cal)

# Step 6: Annotation (optional)
annotator = ObjectAnnotator(catalogs=["data/messier.csv"], wcs=wcs)
objects = annotator.find_objects(fov_degrees=2.0)
final = annotator.draw_labels(stacked_cal, objects)

# Save
fits.writeto("final_calibrated_annotated.fits", final, header=wcs.to_header())
```

### 6.2 CLI Integration

```bash
# Stack + solve + calibrate in one command
python -m astrostack.cli_advanced stack \
    "Eagle nebula/*.fits" \
    -o stacked.fits \
    --solve \
    --pcc \
    --annotate \
    --catalog data/stars.csv \
    --gpu
```

---

## 7. Performance Targets

| Operation | Input | CPU Time | GPU Target | Speedup |
|-----------|-------|----------|------------|---------|
| Triangle hashing | 100 stars | ~500 ms | ~50 ms | 10× |
| RANSAC fitting | 1000 triangles | ~2 s | ~200 ms | 10× |
| Aperture photometry | 100 stars | ~100 ms | ~10 ms | 10× |
| **Full plate solve** | 2048×2048 | **~5 s** | **~500 ms** | **10×** |
| **PCC** | 2048×2048 | **~3 s** | **~300 ms** | **10×** |

---

## 8. Testing & Validation

### 8.1 Unit Tests

```python
# tests/test_plate_solving.py
def test_triangle_hashing():
    stars = generate_synthetic_field(n=50, fov=1.0)
    hashes = build_triangle_hashes(stars)
    assert len(hashes) > 1000  # C(50,3) = 19600

def test_wcs_accuracy():
    wcs_true = load_reference_wcs()
    wcs_solved = solver.solve(image)
    assert angular_separation(wcs_true.center, wcs_solved.center) < 5_arcsec

def test_pcc_color_accuracy():
    R, G, B = load_calibrated_rgb()
    star_colors = measure_star_colors(R, G, B, wcs)
    catalog_colors = query_catalog_colors(stars, wcs)
    assert np.std(star_colors - catalog_colors) < 0.05  # B-V tolerance
```

### 8.2 Integration Test

**Dataset**: Eagle Nebula stacked image
- Known coordinates: RA=18h 18m, Dec=-13° 49'
- Expected B-V range: -0.3 to +1.5
- Field of view: ~1.5°

**Validation**:
1. Plate solve → compare with Siril/ASTAP results
2. PCC → visual comparison + B-V residual plot
3. Annotation → verify Messier 16 detected

---

## 9. Known Limitations

### 9.1 Current Constraints
1. **Catalog Coverage**: Only ~1000 bright stars in `stars.csv`
   - Solution: Add NOMAD/Gaia DR3 download capability
   
2. **FOV Range**: Triangle matching works best for 0.5° - 5° FOV
   - Wide fields (>10°): Need quad matching
   - Narrow fields (<0.1°): Few stars, low confidence

3. **Photometry Accuracy**: Requires good star separation
   - Crowded fields: Aperture overlap → use PSF photometry
   - Background gradients: Need local background subtraction

### 9.2 Future Enhancements
- Multi-catalog fallback (Gaia → NOMAD → Tycho-2)
- Online query integration (astroquery)
- Distortion correction (higher-order WCS)
- Spectrophotometric calibration (SPCC) for narrowband
- Variable star detection (time-series photometry)

---

## 10. Development Roadmap

### Phase 4a: Catalog Infrastructure (2-3 hours)
- [x] Analyze Siril CSV format
- [x] Implement `CatalogLoader` (pandas)
- [ ] k-d tree spatial indexing (scipy.spatial.cKDTree)
- [ ] Online catalog downloader (astroquery)

### Phase 4b: Plate Solving (4-5 hours)
- [ ] Triangle hashing (Python + CUDA kernel)
- [ ] RANSAC affine fitting (CUDA parallelization)
- [ ] WCS solution fitting (astropy.wcs)
- [ ] Unit tests vs Siril reference

### Phase 4c: Photometric Calibration (3-4 hours)
- [ ] Aperture photometry (CUDA kernel)
- [ ] B-V color measurement
- [ ] RGB scale factor computation
- [ ] PCC application + validation

### Phase 4d: Annotation & Integration (2-3 hours)
- [x] Object query from Messier/NGC/IC
- [ ] Label drawing on image
- [ ] CLI integration (`--solve`, `--pcc`, `--annotate`)
- [ ] End-to-end workflow test

**Total Estimated Time**: 11-15 hours

---

## 11. References

### Siril Source Files
- `src/algos/astrometry_solver.c` - Triangle matching, RANSAC
- `src/algos/photometric_cc.c` - PCC implementation
- `src/algos/spcc.c` - Spectrophotometric calibration
- `src/algos/siril_wcs.c` - WCS header management
- `data/*.csv` - Star and DSO catalogs

### External Resources
- [astrometry.net](http://astrometry.net/) - Open-source plate solver
- [ASTAP](https://www.hnsky.org/astap.htm) - Fast plate solver with local catalogs
- [Gaia DR3](https://gea.esac.esa.int/archive/) - 1.8 billion star catalog
- [VizieR](https://vizier.u-strasbg.fr/) - Astronomical catalog query service

### Papers
- Lang et al. (2010) "Astrometry.net: Blind Astrometric Calibration"
- Padmanabhan et al. (2008) "An Empirical Algorithm for Stellar Magnitudes"
- Berry & Burnell (2005) "CCD Photometry Handbook"

---

## 12. Success Criteria

- [ ] Plate solve 2K×2K image in <1 second (GPU)
- [ ] WCS accuracy: <5 arcsec RMS vs Siril
- [ ] PCC color residual: <0.05 mag (B-V)
- [ ] Detect >95% of Messier objects in field
- [ ] Full pipeline (stack+solve+PCC) <30 min for 950 frames
- [ ] CLI integration complete with flags
- [ ] GPU batch processing implemented
- [ ] Documentation + examples ready

---

**Next Action**: Begin Phase 4a - Catalog infrastructure implementation
