# AstroStack — Software Architecture Map

> Generated from source scan. Layout: `src/astrostack/<module>.py` (+ `gui/`, `gpu/`, `celestial/`, `stacking/`, `registration/`, `quality/`). 59 Python files (excl. `__pycache__`/`.bak`).

## 1. Big picture (data flows top → bottom)

```
                    ┌─────────────────────────────┐
                    │  ENTRY POINTS               │
                    │  cli.py  ·  cli_advanced.py │
                    │  gui/main_window.py         │
                    └──────┬──────────┬───────────┘
                           │          │
              ┌────────────▼─┐   ┌────▼──────────────────┐
              │ fits_stack.py│   │ integration/pipeline │  ← IntegratedPipeline
              │ (out-of-core │   │ (streaming, GPU-     │
              │  tile stack) │   │  aware orchestration)│
              └──────┬───────┘   └────┬──────────────────┘
                     │                │
        ┌────────────┼────────────────┼───────────────┐
        │            │                │               │
   ┌────▼────┐  ┌────▼──────┐  ┌──────▼──────┐  ┌────▼──────┐
   │fits_io  │  │calibration│  │registration│  │ stacking/ │
   │discover │  │+masters   │  │DFT / star / │  │ mean·med │
   │read tile│  │bias/dark/ │  │ECC / affine │  │σ-clip·  │
   │CFA sniff│  │flat       │  │warp         │  │winsor·   │
   └────┬────┘  └────┬──────┘  │distortion   │  │weighted· │
        │            │         └──────┬──────┘  │drizzle    │
        │            │                │         └────┬──────┘
        │            └────────┬───────┘              │
        │                     ▼                      ▼
        │            ┌────────────────┐    ┌────────────────┐
        │            │ cfa.py · rcd.py│    │ cosmetic.py    │  ← pre-debayer
        │            │ debayer RGGB.. │    │ hot/warm pixel │
        │            └───────┬────────┘    └────────────────┘
        │                    ▼
        │            ┌────────────────┐
        │            │ color_calib.py │  ← neutralize + star WB
        │            │ photometric_   │  ← Gaia PCC fit
        │            │  calib.py      │
        │            └───────┬────────┘
        │                    ▼
        │            ┌────────────────┐
        └───────────▶│ postprocess.py │  ← BG surface + (opt) denoise
                     │ preview.py     │  ← display stretch (linear/
                     │ stretch.py     │     asinh/GHS/MTF, SCNR,
                     │ export.py      │     starless, black-pt)
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │ quality/*      │  ← score/FWHM/SNR/stars
                     │ celestial/*    │  ← plate-solve, PCC,
                     │ annotation.py  │     catalogs, overlay
                     └────────────────┘

   Sidecars (no pixels invented): backends.py (CPU/CUDA) · pipeline.py
   (TileOperation/TileRegion) · representation.py (layout) ·
   ai/agent.py + models/ (workflow suggest) · gpu/* (CuPy kernels)
```

## 2. Module catalogue (what lives where)

| Area | File(s) | Owns | Calls into |
|---|---|---|---|
| Entry | `cli.py`, `cli_advanced.py` | arg parsing, `stack/preview/postprocess/calibrate` verbs | `fits_stack`, `integration.pipeline`, `postprocess`, `preview`, `quality` |
| GUI | `gui/main_window.py` (~1600 lines) | Frames table, Preview+display sliders, Processing/PostProcess panels, Histogram, Log, Annotate toggle | `preview`, `gui/post_worker`, `integration.pipeline` (workers), `annotation` |
| GUI workers | `gui/post_worker.py` | `preview_postprocessed()` (BG-model + CLAHE preview, FITS untouched) | `postprocess.preview_background_only`, `preview.render_display_uint8` |
| Orchestration (disk) | `integration/pipeline.py` — `IntegratedPipeline` | quality→register→stack streaming, calibration masters, drizzle gate, colour-cal gate (0.25–4.0) | `fits_io`, `calibration`, `registration`, `stacking/*`, `color_calib`, `export` |
| Orchestration (tiles) | `fits_stack.py` — `stack_fits` | out-of-core tile loop, `TileOperation` chain, checkpoint/resume, header bookkeeping | `pipeline` (Tile*), `backends`, `cfa`, `cosmetic`, `color_calib` |
| Tile engine | `pipeline.py` | `TileOperation/TilePipeline/TileStacker/TileRegion` contracts | `backends` |
| Backends | `backends.py` | `calibrate_frame`, `_winsorized_sigma_stack`, CPU/CUDA accumulators | CuPy / NumPy |
| I/O + CFA sniff | `fits_io.py` | `find_fits_files`, `read_tile`, `detect_cfa_pattern`, saturation ceiling | astropy.io.fits |
| Calibration | `calibration.py`, `calibration_library.py`, `calibration_matcher.py` | master bias/dark/flat build + match by filter/exposure | `fits_io`, `backends` |
| Registration | `registration/pipeline.py` (`register_images`, `_register_dft/_register_stars`, `_translate_image`, `_apply_affine`) | DFT phase-correlation + star triangle/RANSAC + ECC similarity, warp | `registration/dft_correlation`, `registration/star_alignment`, `registration/distortion`, `gpu/registration_gpu` |
| Registration algos | `registration/dft_correlation.py`, `registration/star_alignment.py`, `registration/distortion.py` | sub-pixel shift, triangle match, affine fit, distortion model | scipy, cv2 |
| Debayer | `cfa.py` (`split_cfa_planes`, `hoo_combine`, `debayer_any_pattern`, `debayer_grbg_bilinear`, `convert_pattern_to_grbg`) · `rcd.py` · `gpu/debayer_gpu.py` | Bayer→RGB, narrowband plane split, HOO recombine | `cosmetic` (pre-debayer) |
| Cosmetic | `cosmetic.py` | hot/warm pixel repair on raw mosaic (sigma + `warm_fraction`), star-safe gates | NumPy |
| Colour science | `color_calib.py` (neutralize + star WB + gray fallback), `photometric_calib.py` (Gaia BP-RP→RGB fit), `celestial/pcc.py` (plate-solve→catalog colour→gain) | sky pedestal, WB gains, PCC | `quality/star_detection` (aperture flux), `celestial/plate_solving` |
| Background | `postprocess.py` (`process_background_and_noise`, `preview_background_only`, `_fit_background_surface`) | robust patch-median surface (plane/quad/auto) + opt-in star-masked denoise | cv2, `pipeline.TileRegion` |
| Display | `preview.py` (`prepare_display_image`, `render_display_uint8`, `create_preview`, `_attenuate_stars`, `_auto_sp`) | sky subtraction, black-point, SCNR blend, starless inpaint, GHS/asinh/MTF shared-luminance stretch | `stretch`, `cfa` |
| Stretch maths | `stretch.py` | `background_neutralization`, `ghs_curve`, `asinh_curve`, `mtf_curve`, `color_preserving_stretch` (`K=S(L)/L`), `stretch_to_8bit` | NumPy |
| Export | `export.py` | `save_jpg_preview`, `save_png_preview` (default GHS, sat-boost 1.0) | `stretch` |
| Quality | `quality/quality_score.py`, `quality/star_detection.py`, `quality/fwhm.py`, `quality/psf.py`, `quality/eccentricity.py`, `quality/analyzer.py`, `quality.py` | LoG star detect, FWHM/SNR/saturation, 0-100 score | scipy |
| Astronomy | `celestial/plate_solving.py` (triangle/RANSAC TAN WCS), `celestial/catalogs/{loader,query}.py`, `celestial/photometry/` (empty), `annotation.py` (`entries_for_view` — WCS-gated overlay, circles+names / names-only) | solve, catalog search, overlay entries | astropy.wcs, `siril-master/data/*.csv` |
| Stacking methods | `stacking/pipeline.py` (`StackMethod`, bg-normalised mean, real weighted σ-clip), `stacking/{sigma_rejection,median,weighted,drizzle}.py`, `gpu/stacking_gpu.py` (`StreamingStack`) | per-pixel combine + outlier rejection | NumPy/CuPy |
| Infra | `errors.py`, `representation.py` (channels-first/last), `algorithms/statistics.py` (MAD/IKS), `gpu/__init__.py`, `models/`, `ai/{agent,model_manager}.py` | error type, layout guards, robust stats, device pick, workflow suggest | — |

## 3. Runtime paths (which code runs when)

- **Preview a frame:** GUI `show_fits` → `_load_fits_preview` → `prepare_display_image` (CFA sniff + debayer) → downsample → `render_display_uint8` (sky-sub → black-pt → SCNR → starless → GHS/asinh). Histogram reads the *linear* array via `get_linear_array`, never the stretched uint8.
- **Quality assess:** `iter_assess_files` → `assess_image_quality` → `compute_quality_score` (stars/FWHM/SNR/saturation).
- **Stack (advanced):** `IntegratedPipeline.process` → `_load_calibrated` (bias/dark/flat) → `_estimate_shift` (star→DFT fallback) → `_load_warped` → `StreamingStack` / median-cache / drizzle → colour-cal gate → `_save_result` (+ jpg/png via `export`).
- **Stack (tiles):** `stack_fits` → per-tile `TileOperation` chain: calibrate → cosmetic → saturation mask → debayer → resample → accumulate → checkpoint.
- **Post-process:** GUI panel → `post_worker.preview_postprocessed` (= `preview_background_only` + CLAHE preview) for display; Run → `process_background_and_noise` for the FITS.
- **Annotate:** toggle → `_wcs_for_current` → `annotation.entries_for_view` (FOV cone search, ≤120 brightest, radius rule) → `ImageView.draw_annotations`.

## 4. Conventions that must not be broken

- **FITS on disk is sacred.** Display knobs (stretch/SCNR/starless/black-point/CLAHE/annotate) never write pixels; only Run writes a *new* FITS.
- **Colour is ratio-locked.** Stretch evaluates ONE curve on luminance, gain `K=S(L)/L` rescales R,G,B together. No per-channel limits anywhere in display/export.
- **Registration translation = correction** (negated measured shift, applied once). Helpers take the correction straight to `warpAffine`.
- **Debayer inputs are GRBG-normalised** (`convert_pattern_to_grbg`); narrowband split (`split_cfa_planes`) must precede any interpolation when band purity matters.
- **Background fit is additive pedestal removal** (plane/quadratic/auto) with rank check + 2.5σ inlier loop; denoise is opt-in and header-recorded.
- **NaN = missing data**, propagated (never zero-filled) until final uint8 quantisation.
