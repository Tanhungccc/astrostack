# AstroStack — Agent Notes

Python astrophotography stacking app (CLI + PySide6 GUI). Source under `src/astrostack/`, tests in `tests/`.

## Runtime policy (2026-11-04)

- **Primary runtime: `py -3.13`** — full stack incl. GPU (cupy-cuda12x 14.2 → RTX 5060), PySide6, onnxruntime-gpu, torch 2.11+cu128, pytest-qt. Full suite: 471 passed / 0 failed / 0 errors (after 2026-11-04 acceptance fixes).
- `py -3.15` (newest) — CPU-only bench: no cupy/PySide6/onnxruntime wheels yet (441 passed, 2 GUI errors). Use only to preview future-interpreter drift.
- `py -3.10` — legacy GPU runtime, keep working but no longer primary.
- **Never use bare `python`** (resolves to a dep-less 3.13 install).

## Commands

- Run tests: `py -3.13 -m pytest -q` (pythonpath configured in pyproject.toml: `src`)
- Single test: `py -3.13 -m pytest tests/test_preview.py -q`
- Single test function: `py -3.13 -m pytest tests/test_preview.py::test_rgb_preview_is_bounded_and_does_not_modify_fits_pixels -q`
- CLI: `PYTHONPATH=src py -3.13 -m astrostack.cli <command>` (entry point `astrostack`)
- GUI: `PYTHONPATH=src py -3.13 -m astrostack.gui.main_window`
- Build exe: `PYTHONUTF8=1 py -3.13 build_exe.py` (cleans `dist/AstroStack` first if rebuild fails with "not empty")

## Structure

- `src/astrostack/fits_stack.py` — out-of-core FITS stacking (channels-first output `(3,H,W)`).
- `src/astrostack/integration/pipeline.py` — in-memory GUI pipeline (channels-last output `(H,W,3)`).
- `src/astrostack/cfa.py` — Bayer debayer (`debayer_any_pattern`, `convert_pattern_to_grbg`). Patterns: RGGB/GRBG/BGGR/GBRG.
- `src/astrostack/fits_io.py` — FITS discovery, `detect_cfa_pattern`, tiled reads.
- `src/astrostack/gui/main_window.py` — GUI, `_load_fits_preview`, `_fits_to_display_array`.
- `src/astrostack/export.py` — JPG/PNG export with MTF stretch.

## Gotchas

- `detect_cfa_pattern` must only classify as Bayer when `BAYERPAT`/`XBAYROFF`/`YBAYROFF` present; mono frames default to None.
- `convert_pattern_to_grbg` mappings: RGGB=[2,0,3,1], BGGR=[1,3,0,2], GBRG=[0,2,1,3]. Do not revert.
- GUI preview uses shared luminance stretch for RGB to preserve color; per-channel stretch causes color casts.
- `save_jpg_preview` saturation boost must run on uint8, not float 0–1.
- Output layout differs: CLI stack → channels-first `(3,H,W)`; GUI pipeline → channels-last `(H,W,3)`. Postprocess assumes channels-first.
- Tests use `pythonpath = ["src"]` from pyproject.toml; running pytest from repo root works.
- GPU (CuPy) optional; tests skip gracefully if unavailable.
- Build output dir must be empty before rebuild.
- `torch.onnx.export` prints "✅" — needs `PYTHONUTF8=1`; with `python -I` the env var is dropped → cp1252 UnicodeEncodeError.
- Gaia TAP 500s on wide+faint queries: `query_gaia_field` retries then chunks hexagonally (7 cells R/2); offline cache lookup picks the DENSEST covering field (angular coverage + RA wrap).

## Testing with real data

Test with 5 raw frames from `D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub`:
```
mkdir test5 && copy first 5 .fit files into test5
PYTHONPATH=src python -m astrostack.cli stack test5 test5_out.fits --register-grbg --registration-model translation --overwrite --tile-mb 64
```
Verify channel means are balanced (no color cast) and preview renders structure.
