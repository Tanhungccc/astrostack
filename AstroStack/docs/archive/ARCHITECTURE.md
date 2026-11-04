# AstroStack — Software Architecture & Directory Structure

## Top-level layout

```
AstroStack/
├── src/astrostack/          # Python package (main app)
├── src/native/              # C++/CUDA native helpers (pybind11)
├── tests/                   # pytest suite
├── docs/                    # Pseudocode, architecture notes
├── examples/                # Usage examples
├── build_exe.py             # PyInstaller build script
├── pyproject.toml           # Package metadata, pytest config
├── astrostack.spec          # PyInstaller spec
└── siril-master/            # Reference: Siril source (read-only)
```

## src/astrostack/ — module map

```
astrostack/
├── __init__.py
├── __main__ / cli.py / cli_advanced.py   # CLI entry points
├── fits_io.py        # FITS discovery, tiled reads, detect_cfa_pattern
├── fits_stack.py     # Out-of-core stacking (channels-first (3,H,W))
├── cfa.py            # Bayer debayer (bilinear), star registration helpers
├── color_calib.py    # Background neutralization + star white balance
├── calibration.py    # Bias/dark/flat masters
├── preview.py        # PNG preview generation
├── export.py         # JPG/PNG export (MTF stretch)
├── pipeline.py       # Tile pipeline primitives
├── quality.py        # Quality scoring
├── postprocess.py    # Background surface removal
├── backends.py       # CPU/CUDA backend abstraction
├── errors.py
├── models/           # Data models
├── gpu/              # CUDA wrappers (CuPy)
│   ├── debayer_gpu.py
│   ├── registration_gpu.py
│   ├── stacking_gpu.py
│   ├── quality_gpu.py
│   └── ...
├── gui/              # PySide6 GUI
│   └── main_window.py  # Preview, file panel, processing panel
├── integration/      # GUI pipeline (channels-last (H,W,3))
│   └── pipeline.py
├── registration/     # Star/DFT registration
│   ├── pipeline.py
│   ├── star_alignment.py
│   ├── dft_correlation.py
│   └── distortion.py
├── stacking/         # In-memory stacking
│   ├── pipeline.py
│   ├── median.py
│   ├── weighted.py
│   ├── sigma_rejection.py
│   └── drizzle.py
├── quality/          # Quality metrics
├── celestial/        # Catalogs, plate solving, photometry
├── ai/               # AI agent integration
└── algorithms/       # Statistics
```

## src/native/ — C++ backend

```
native/
├── include/astrostack/   # Headers
├── src/core/             # Core C++ (stacking, registration)
├── src/cuda/             # CUDA kernels
├── src/bindings/         # pybind11 Python bindings
└── python_bindings/      # Python-side wrappers
```

## Data flow

```
Raw FITS (Bayer mosaic)
  → fits_io.detect_cfa_pattern (BAYERPAT/XBAYROFF)
  → cfa.debayer_any_pattern (→ RGB)
  → calibration (bias/dark/flat)
  → registration (DFT or star-based RANSAC)
  → stacking (mean/sigma-clip/Winsorized)
  → color_calib (background neutralize + star WB)
  → export (MTF stretch → JPG/PNG)
  → GUI preview (shared luminance stretch)
```

## Output layouts

- CLI stack (`fits_stack.py`): channels-first `(3, H, W)` in FITS.
- GUI pipeline (`integration/pipeline.py`): channels-last `(H, W, 3)`.
- Postprocess assumes channels-first.

## Testing

- `tests/` — pytest, `pythonpath = ["src"]`.
- Real-data smoke test: 5 frames from M45 subset (see AGENTS.md).
