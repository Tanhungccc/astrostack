# Phase 2c: Advanced Stacking Methods - Implementation Complete

## Overview

Phase 2c implements advanced image stacking capabilities for AstroStack, providing intelligent rejection methods, weighting systems, and sub-pixel resampling. This builds directly on Phase 1's quality estimation infrastructure.

## Deliverables Completed

### 1. Sigma Rejection (`src/astrostack/stacking/sigma_rejection.py`)

**Per-pixel sigma-clipping rejection** with configurable thresholds.

**Features:**
- `SigmaRejection` class with configurable sigma threshold (3.0-6.0)
- Per-pixel outlier detection and frame rejection
- Vectorized implementation for high performance
- Tracks rejection statistics per pixel
- Handles NaN values gracefully

**Key Classes:**
- `SigmaRejection`: Main rejection engine
- `RejectionResult`: Output with stacked image, rejection map, and statistics

**Usage:**
```python
from astrostack.stacking import sigma_reject

result = sigma_reject(
    frames,              # Shape (N, H, W)
    sigma_threshold=4.0, # 4 sigma threshold
    axis=0,              # Stack along first axis
    use_vectorized=True  # Use fast numpy operations
)

stacked = result.stacked_image      # (H, W)
rejections = result.rejection_map   # (H, W) - count per pixel
stats = result.statistics           # Rejection stats
```

**Algorithm:**
1. Compute per-pixel median across frames
2. Calculate median absolute deviation (MAD)
3. Convert MAD to sigma: σ = MAD / 0.6745
4. Flag pixels deviating > N·σ from median
5. Average accepted frames, use median for all-rejected pixels

### 2. Median Stacking (`src/astrostack/stacking/median.py`)

**Robust per-pixel median stacking**, resistant to outliers without explicit rejection.

**Features:**
- Simple per-pixel median computation
- Optional validity mask support
- Efficient numpy implementation
- Handles NaN/invalid pixels

**Key Classes:**
- `MedianStacker`: Median stacking engine
- `MedianResult`: Output with stacked image and statistics

**Usage:**
```python
from astrostack.stacking import median_stack

result = median_stack(
    frames,          # Shape (N, H, W)
    axis=0,          # Stack axis
    mask=mask_array  # Optional validity mask
)

stacked = result.stacked_image
stats = result.statistics
```

**Why Median?**
- Automatically rejects extreme outliers
- More robust than mean to cosmic rays
- Single extreme value has minimal effect
- Better for dithered observations

### 3. Weighted Stacking (`src/astrostack/stacking/weighted.py`)

**Quality-based frame weighting** for improved SNR by emphasizing high-quality frames.

**Features:**
- Per-frame quality scores as weights
- Weight normalization and power-law transformation
- Two interfaces: raw weights or quality scores (0-100)
- Weighted averaging: `result = Σ(w[i] * frame[i]) / Σ(w[i])`

**Key Classes:**
- `WeightedStacker`: Weighted stacking engine with power-law transformation
- `WeightedResult`: Output with stacked image and weights used

**Usage:**
```python
from astrostack.stacking import weighted_stack

# Interface 1: Direct weights
result = weighted_stack(
    frames,
    weights=[1.0, 0.9, 0.8, 0.7, 0.6],
    weight_power=1.0
)

# Interface 2: Quality scores (0-100)
result = weighted_stack(
    frames,
    quality_scores=[95.0, 85.0, 75.0, 65.0, 55.0],
    weight_power=2.0  # Higher power emphasizes best frames
)

stacked = result.stacked_image
weights = result.weights_used  # Normalized weights applied
```

**Weight Transformation:**
- `w = score ^ power`
- `power=1.0`: Linear weighting
- `power=2.0`: Quadratic - emphasizes high-quality frames
- Useful when quality varies significantly

### 4. Drizzle Resampling (`src/astrostack/stacking/drizzle.py`)

**Sub-pixel dithering with fractional pixel redistribution** for improved resolution (Fruchter & Hook 2002).

**Features:**
- Configurable drop size (0.0-1.0) and output scale (1.0-N)
- Fractional pixel position handling
- Preserves high-frequency information
- Per-frame weighting support

**Key Classes:**
- `DrizzleResampler`: Drizzle engine
- `DrizzleResult`: Output with drizzled image, weight map, coverage map

**Usage:**
```python
from astrostack.stacking import drizzle

shifts = [
    (0.0, 0.0),      # Frame 1: no shift
    (0.25, 0.0),     # Frame 2: 0.25 px right
    (0.0, 0.25),     # Frame 3: 0.25 px down
    (-0.25, 0.25),   # Frame 4: fractional offset
]

result = drizzle(
    frames,
    shifts,
    pixfrac=0.9,     # Drop size: 90% of pixel
    scale=2.0,       # Output resolution: 2x input
    kernel='square', # Kernel type
    weights=scores   # Optional per-frame weights
)

output = result.drizzled_image    # (2H, 2W)
coverage = result.coverage_map    # Pixel coverage fraction
```

**Drizzle Algorithm:**
1. Each input pixel treated as extended (drop_size × pixel_width)
2. Pixel redistributed onto output grid based on shift
3. Overlap area computed between drop and output pixels
4. Weighted accumulation: `out[y,x] += weight × area × pixel_value`
5. Normalize by accumulated weight per output pixel

**Benefits:**
- Recovers sub-pixel details from dithered observations
- Each dithered frame contributes unique information
- Improves effective resolution without overfitting
- Preserves noise properties

### 5. Stacking Pipeline (`src/astrostack/stacking/pipeline.py`)

**Complete orchestration of the stacking workflow** with quality filtering and method selection.

**Workflow:**
1. Load FITS images from files
2. Compute/filter by quality scores
3. Reject low-quality frames
4. Stack with chosen method
5. Optional: Apply drizzle resampling

**Key Classes:**
- `StackingPipeline`: Main orchestrator
- `StackingConfig`: Configuration dataclass
- `StackMethod`: Enum (MEAN, MEDIAN, SIGMA_CLIP, WEIGHTED, WEIGHTED_SIGMA_CLIP)
- `StackingResult`: Complete result with metadata

**Stacking Methods:**
```python
class StackMethod(Enum):
    MEAN = "mean"                        # Simple arithmetic mean
    MEDIAN = "median"                    # Per-pixel median
    SIGMA_CLIP = "sigma_clip"           # Sigma rejection
    WEIGHTED = "weighted"                # Quality-weighted average
    WEIGHTED_SIGMA_CLIP = "weighted_sigma_clip"  # Combined
```

**Usage:**
```python
from astrostack.stacking import (
    StackingPipeline, 
    StackingConfig, 
    StackMethod
)

config = StackingConfig(
    method=StackMethod.SIGMA_CLIP,
    sigma_threshold=4.0,
    quality_threshold=30.0,
    use_drizzle=False,
    weight_power=1.5
)

pipeline = StackingPipeline(config)

result = pipeline.stack_arrays(
    frames,
    quality_scores=[95, 85, 75, 65, 55],
    shifts=[(0, 0), (0.25, 0), (0, 0.25), ...]
)

# Or from files:
result = pipeline.stack_files(
    file_paths,
    shifts=shifts,
    quality_scores=scores,
    progress_callback=my_callback
)
```

**Result Structure:**
```python
@dataclass
class StackingResult:
    stacked_image: np.ndarray         # (H, W) final stacked image
    method: StackMethod
    n_frames_input: int               # Total frames attempted
    n_frames_used: int                # Frames that passed filtering
    n_frames_rejected: int
    quality_scores: List[float]       # Per-frame quality
    frame_paths: List[Path]
    rejection_map: Optional[np.ndarray]    # From sigma rejection
    weight_map: Optional[np.ndarray]       # From weighting
    drizzle_coverage: Optional[np.ndarray] # Coverage from drizzle
    statistics: Dict                  # Method-specific stats
    processing_time: float
    warnings: List[str]
```

## Testing

### Test Suite: `tests/test_stacking.py`

**27 comprehensive tests** covering all stacking methods and pipeline:

**Sigma Rejection Tests:**
- Initialization validation
- Basic rejection (scalar and vectorized)
- Outlier effectiveness
- Axis handling
- NaN value handling

**Median Stacking Tests:**
- Basic stacking
- Robustness comparison with mean
- Validity mask support
- Convenience function

**Weighted Stacking Tests:**
- Basic weighting
- Weight normalization
- Quality score interface
- Weight power transformation

**Drizzle Tests:**
- Initialization and parameter validation
- Basic drizzle operation
- Upsampling (2x resolution)
- Per-frame weighting

**Pipeline Tests:**
- Pipeline configuration
- Array stacking with all methods
- Processing time tracking

**Integration Tests:**
- Combining rejection and weighting
- Method comparison on same data

**Test Results:**
```
======================= 27 passed in 1.00s =======================
```

All tests pass with proper handling of edge cases.

## Performance Characteristics

### Computational Complexity

| Method | Time | Memory | Best For |
|--------|------|--------|----------|
| Mean | O(N·H·W) | O(H·W) | Fast preview |
| Median | O(N·H·W·log(N)) | O(N·H·W) | General purpose |
| Sigma Reject | O(N·H·W) | O(N·H·W) | High-quality output |
| Weighted | O(N·H·W) | O(H·W) | Varying quality |
| Drizzle | O(N·H·W·A) | O(H_out·W_out) | Sub-pixel alignment |

### Memory Usage
- In-memory stacking: All N frames loaded simultaneously
- Per-frame: ~4 bytes/pixel × H × W
- For 5 frames @ 4k: ~480 MB

### Vectorization
- Sigma rejection: Fully vectorized with numpy
- Median: Vectorized via np.median
- Weighted: Vectorized accumulation
- Drizzle: Per-pixel loop (could be vectorized further with Numba)

## Integration with Phase 1

Builds directly on Phase 1 quality estimation:

1. **Quality Scoring**: Uses `compute_quality_score()` to rank frames
2. **Statistics**: Leverages IKSS and MAD computations
3. **Robustness**: Extends Phase 1's outlier detection to multi-frame context

## Code Quality

- **Documentation**: Comprehensive docstrings with examples
- **Type Hints**: Full type annotations throughout
- **Error Handling**: Validation of inputs with clear error messages
- **Edge Cases**: NaN handling, empty frames, invalid ranges
- **Testing**: 27 tests covering all paths and integration scenarios

## Future Enhancements

1. **GPU Acceleration**: CUDA/CuPy for large datasets
2. **Iterative Weighting**: Adaptive weights based on rejection statistics
3. **Cosmetic Correction**: Automatic detection and masking of cosmic rays
4. **Custom Kernels**: User-defined drizzle redistribution kernels
5. **Incremental Stacking**: Memory-efficient out-of-core stacking for very large sets

## Files Delivered

```
src/astrostack/stacking/
├── __init__.py              # Module exports
├── sigma_rejection.py       # Sigma-clipping rejection
├── median.py                # Median stacking
├── weighted.py              # Weighted averaging
├── drizzle.py               # Drizzle resampling
└── pipeline.py              # Complete pipeline orchestration

tests/
└── test_stacking.py         # Comprehensive test suite (27 tests)
```

## Quick Start

```python
from astrostack.stacking import StackingPipeline, StackingConfig, StackMethod
from pathlib import Path

# Configure
config = StackingConfig(
    method=StackMethod.SIGMA_CLIP,
    sigma_threshold=4.0,
    quality_threshold=30.0
)

# Create pipeline
pipeline = StackingPipeline(config)

# Stack from files
result = pipeline.stack_files(
    [Path("frame1.fits"), Path("frame2.fits"), ...],
    quality_scores=[95, 85, 75, 65, 55]
)

# Get results
stacked_image = result.stacked_image
print(f"Stacked {result.n_frames_used} of {result.n_frames_input} frames")
print(f"Rejection statistics: {result.statistics}")
```

## References

- **Sigma Rejection**: Iterative Kappa-Sigma clipping (Bootes & Sluiten 1993)
- **Drizzle**: Fruchter & Hook (2002) - "Drizzle: A Method for the Linear Reconstruction of Undersampled Images"
- **Weighted Stacking**: Standard error propagation in astrophysics
- **Median Absolute Deviation**: Robust scale estimation (Huber 1981)

---

**Phase 2c Status**: ✅ COMPLETE - All deliverables implemented and tested
