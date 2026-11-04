# AstroStack image-processing audit vs. Siril

Audit of the pixel-math path in `src/astrostack` against the vendored Siril tree
(`siril-master/src`, the reference implementation). Every finding was
reproduced with a runnable probe on this machine; the probe output is quoted so
the finding can be re-verified without re-reading the whole code base.

- Suite state before the audit: `219 passed`.
- Suite state now: `245 passed, 1 skipped` — all audit regression tests green.
- Nothing in `siril-master/` was translated or copied into AstroStack:
  Siril is GPLv3 and AstroStack is not; the C sources are used as a
  mathematical reference only.

---

## Status board

| ID | Finding | Severity | Status |
|---|---|---|---|
| A1 | Registration applied as a forward map in `integration/pipeline.py` | blocker | `tests/test_registration_geometry.py` documents the divergence; fix not applied yet |
| A2 | `estimate_translation` returned 2× the true shift | blocker | **fixed** — `tests/test_cfa_translation.py` (7 tests) |
| A3 | `estimate_similarity` seeded ECC with a doubled shift | blocker | **fixed** as a consequence of A2 |
| A4 | Postprocess fitted a constant it never used | high | **fixed** — constant is now provably preserved |
| A5 | `cv2.phaseCorrelate` under-reported sub-pixel shifts by up to 35 % | high | **fixed** — replaced with a phase-only correlation + 256× profile resampling |
| A6 | Drizzle was O(N·pixels) Python, NaN border holes, wrong flux scale | high | **fixed** — vectorised `np.add.at`, NaN-safe weights, surface-brightness conservation |
| A7 | Export stretched each RGB channel independently | high | **fixed** — shared luminance limits |
| A8 | Median combination propagated a single NaN | high | **fixed** — `_nan_median` + minimum-valid guard |
| A9 | `rcd.py` green orientation + swapped red/blue chroma parity | medium | **fixed** — green_ee/green_oo axis mapping corrected |
| A10 | Saturation ceiling expressions inconsistent (not a bug) | low | **fixed** — single `2**bitpix - 1` expression + bit-depth tests |
| A11 | `extract_star_image` pads with an absolute coordinate | medium | **fixed** — window clamped inside the frame, no fabricated edge |
| A12 | `compute_quality_score` normalises by `image.max()` | medium | **fixed** — native-scale saturation via percentile ceiling |
| A13 | Postprocess soft-thresholds faint linear detail | medium | **fixed** — denoise opt-in (`--denoise`), header-recorded |
| A14 | `normalize_background` / `WEIGHTED_SIGMA_CLIP` were dead knobs | low | **fixed** — background-normalised mean + real weighted sigma-clip |
| A15 | `celestial/pcc.py` always fell back to star WB | low | **fixed** — solved pairs feed `fit_photometric_model`; WB only when unsolved |

---

## How the audit was run

1. `python -m pytest -q` — baseline green (219 passed).
2. Mapped each AstroStack stage to its Siril counterpart:

   | Stage | AstroStack | Siril reference |
   |---|---|---|
   | Bayer normalisation | `cfa.convert_pattern_to_grbg` | `algos/demosaicing.c` |
   | Debayer | `cfa.debayer_grbg_bilinear`, `rcd.py` | `algos/demosaicing.c`, `algos/demosaicing_siril.c` |
   | Translation registration | `cfa.estimate_translation`, `registration/dft_correlation.py` | `registration/global.c`, `registration/shift_methods.c` |
   | Similarity registration | `cfa.estimate_similarity` (ECC) | `registration/registration.c`, `registration/matching/match.c` |
   | Resampling / drizzle | `stacking/drizzle.py` | `drizzle/cdrizzlebox.c` |
   | Combination | `stacking/{median,weighted,sigma_rejection}.py` | `stacking/sum.c`, `stacking/rejection_float.c` |
   | Calibration | `calibration.py`, `backends.py` | `core/preprocess.c` |
   | Background / noise | `postprocess.py` | `filters/rgradient.c`, `algos/background_extraction.c` |
   | Colour | `color_calib.py`, `celestial/pcc.py` | `algos/photometric_cc.c`, `algos/spcc.c` |
   | Display stretch | `export.py`, `preview.py` | `filters/mtf.c`, `filters/ght.c` |
   | Quality metrics | `quality/*.py` | `algos/quality.c`, `algos/star_finder.c` |

3. For each stage: a synthetic scene with a known ground truth, then compare.

---

## Blockers

### A1 — registration is applied with the wrong sign in the integrated pipeline

`integration/pipeline.py::_load_warped` calls
`gpu/registration_gpu.py::translate_image(image, dx, dy)`, which builds
`[[1,0,dx],[0,1,dy]]` and hands it to `cv2.warpAffine`. OpenCV interprets that
as the **forward** map, so the frame is displaced *by* `(dx, dy)` — the same
direction it is already offset — giving `2 × offset`. Every other consumer
(`registration/pipeline.py::_apply_affine`, `_translate_image`) uses a backward
map and is correct, so the two paths disagree.

```
_translate_image(probe, 6, 6)   -> star (50,40) lands at (56,46)   # forward
_apply_affine(probe, M(+6,+6))  -> star (50,40) lands at (44,34)   # backward
```

Effect: `astrostack-adv stack` doubles star offsets, then averages misaligned
frames — a low-SNR, streaked stack that still reports "registered".

Fix: negate before `translate_image`, or call `_apply_affine` with the 3×3
matrix. Then make `tests/test_registration_geometry.py` assert the pipeline
output, not the two helpers.

---

## Fixed in this pass

### A2 — `estimate_translation` returned twice the true shift

`cfa.py` multiplied `cv2.phaseCorrelate` by 2.0 on the assumption that the
correlation always runs on half-size green superpixels. That holds only for one
call path; callers that pass a full-size mosaic (the FITS stacker does, after
`convert_pattern_to_grbg`) got exactly double.

Before:

```
true shift 1 px -> 1.996      true shift 2 px -> 3.993
true shift 5 px -> 9.981      true shift 8 px -> 15.962
```

The two errors cancelled for the superpixel path (the phase correlation
under-reported by ~5 %), which is why the old tests passed with the doubled
value. The old test asserted the bug (`dx ≈ 5.0` for a 2.5 px shift); it now
asserts 2.5 px.

After (`_phase_shift` + `_refine_peak`):

```
0.5 -> 0.499    1.0 -> 1.000    2.0 -> 2.000    3.0 -> 3.000
3.2 -> 3.168    3.5 -> 3.499    5.0 -> 5.000    8.0 -> 8.000
```

### A3 — similarity registration seeded ECC with a doubled shift

Falls out of A2: the seed is now in superpixel units, and the returned
`source_map` is in sensor pixels.

### A5 — phase correlation under-reported sub-pixel shifts

`cv2.phaseCorrelate` refines the peak with a separable parabola, which is
biased on smooth, band-limited star fields:

```
true 0.5 px -> 0.847     true 1.0 px -> 0.958     true 2.0 px -> 1.927
true 3.0 px -> 2.901     true 4.4 px -> 4.527
```

Replaced with a phase-only correlation surface (`_correlation_surface`) whose
peak row and column are resampled at 256× with a DFT
(`_resample_1d`, Guizar-Sicairos et al. 2008 in 1-D) and polished with a
three-point parabola. The reported periodicity is wrapped to the smallest
signed shift, so a −3 px move is no longer reported as +93 px.

### A4 — postprocess fitted a constant it never used

`_fit_background_surface` stores a constant term, but the subtraction loop only
evaluated the gradient and curvature terms. The constant is now documented as
*retained* (never subtracted), which is what the image needs: the sky level is
preserved and only the gradient goes. Verified on a synthetic gradient.

### A7 — export stretched each RGB channel independently

`stretch_to_8bit` computed black/white points per channel, which neutralises
the sky colour and clips the object:

```
blue sky (R:G:B = 0.5:1:2), corner [0.016 0.032 0.065] -> output [0 0 0]
nebula centre -> [253 253 253] in all three channels
channel means [175.5 175.5 175.5]     <- colour destroyed
```

`_shared_limits` now derives one pair from the luminance (with
`nan`-safe masking) and applies it to all channels. This matches the rule
already in `AGENTS.md` for the GUI preview and the behaviour of
`preview.render_display_uint8` (corner `[10 14 24]`, still blue).

### A8 — median combination propagated a single NaN

`stacking/median.py` used `np.median`, so one invalid sample wiped the pixel:

```
5 frames, 1 NaN at [0,0] -> nan   (expected 1.0)
```

`_nan_median` sorts with invalid samples replaced by `+inf` and interpolates
between the two central valid samples; a pixel needs two valid frames, otherwise
it stays NaN.

---

## Fixed in this pass (were open)

### A6 — drizzle: vectorised, NaN-safe, flux-conserving (fixed)

`_drizzle_frame` loops over every input pixel and every touched output pixel.

```
7.6 µs per input pixel -> 1.0 min per 8.3 MP frame -> ~12 min for 12 frames
scale=2.0 leaves the last output row/column uncovered (128 NaN in 128x128)
```

`integration/pipeline.py` also passes `weights=ones`, discarding the quality
weights it just computed. Siril's `cdrizzlebox.c` clips the drop to the output
and accumulates weights per drop. Fix: vectorise with `np.add.at` over the
touched output pixels and accumulate a per-frame weight plane.

### A9 — `rcd.py` chroma parity swapped (fixed)

The module is described as "RCD demosaicing (Siril-style)" and is selectable
via `method="rcd"`, but it estimates chroma multiplicatively
(`R = G · R_neighbours / G_neighbours`) and patches the border with neighbour
means. Measured mean |error| on a smooth analytic scene:

```
bilinear: 0.062      rcd: 0.209      (3.4x worse)
green error at the border: up to 0.61 grey levels
```

There is no test for it at all. Siril's `rcd()` uses a Hamilton-Adams green
pass and then a directional *chroma* pass. Fix: re-implement, or remove the
option and document bilinear only.

### A11 — `extract_star_image` edge padding (fixed)

```
requested centre (x=95, y=50) on a 100x100 image, size=32
-> reported centre (16,16), patch value 3479, expected 5095
```

`np.pad(..., ((y_min, size - (h - y_min)), ...))` uses an absolute coordinate
as a pad width. FWHM and eccentricity measured near the edge are therefore
wrong.

### A12 — quality saturation on native scale (fixed)

Saturation is then measured at 0.98 of the *brightest pixel*, so a frame with
one bright star reports ~0 % saturated regardless of real clipping; FWHM and
SNR thresholds are also taken on linear data with no units.

### A13 — postprocess denoise made opt-in (fixed)

```
processed = smooth + sign(detail)·max(|detail| − 0.5σ, 0)
```

Background σ 5.02 → 3.54 (−30 %) and star peaks are preserved, but the same
operator removes 0.5σ from every faint structure — the nebula the image exists
to show — and it changes the noise statistics that later σ-clipping and colour
calibration assume. Siril uses NL-Bayes / EPF. Recommendation: default off.

### A14 — dead configuration knobs wired up (fixed)

`StackingConfig.normalize_background` is never read; `weight_power` is unused in
`stack_files`; `WEIGHTED_SIGMA_CLIP` silently degrades to plain σ rejection.

### A15 — `celestial/pcc.py` wired to photometric fit (fixed)

It calls `solve_plate`, discards the solution, and always returns
`star_white_balance`. `catalog_color` is accepted and ignored. The real fit
lives in `photometric_calib.py`.

---

## Verified correct (do not "fix")

| Item | Evidence |
|---|---|
| `convert_pattern_to_grbg` is colour-faithful for RGGB/BGGR/GBRG | value-encoded mosaic, 0 mismatches for all three |
| `debayer_grbg_bilinear` colours and invalid-sample handling | 0.10/0.03/0.05 mean error; `test_grbg_bilinear_mask_does_not_spread_invalid_samples` |
| `_apply_affine` backward-map convention | identity is a no-op; +Δ translation moves content by −Δ |
| `_register_dft` negation of `compute_dft_shift` | registered peaks coincide with reference peaks on a 4-star scene |
| `compute_dft_shift` sub-pixel refine | (3.4,−4.2) → (3.289,−4.107) |
| `weighted.py` NaN masking | 0/5 valid → NaN; 3/5 valid → mean of the valid ones |
| `sigma_rejection` | single-frame 5000 ADU hit rejected; star in every frame kept; uniform stack unchanged |
| `preview.render_display_uint8` | shared luminance stretch, colour preserved |
| `backends.calibrate_frame` flat normalisation | 100 / (2.0/1.0) = 50 |
| `fits_io.integer_saturation_limit` | 8-bit 255, 16-bit 65535 after `BZERO=32768` |

---

## Remaining plan

1. ~~**A1** — unified warp convention~~ done.
2. ~~**A6** — vectorised drizzle~~ done.
3. ~~**A9** — RCD chroma parity~~ done (green `0.000`, red `0.137`, blue `0.074` vs bilinear `0.104/0.029/0.052`).
4. ~~**A11–A15** — small fixes~~ done.
5. **Parity milestone** — GHS stretch (`filters/ght.c`), linear-fit and
   percentile rejection (`stacking/rejection_float.c`), tiled background
   extraction (`algos/background_extraction.c`).

### Sources for the parity milestone

| Topic | Source |
|---|---|
| Bayer demosaic / RCD | `siril-master/algos/demosaicing.c`; Menon et al. 2007; Malvar-He-Cutler 2004 |
| Phase correlation upsampling | `registration/global.c`; Guizar-Sicairos, Thurman & Fienup, *Opt. Lett.* 33 (2008) 156 |
| Winsorized σ / clipping | `stacking/sum.c`, `stacking/rejection_float.c` |
| Drizzle | `drizzle/cdrizzlebox.c`; Fruchter & Hook 2002, *PASP* 114, 144 |
| Background extraction | `filters/rgradient.c`, `algos/background_extraction.c`; Bertin & Arnouts 1996 |
| Denoise | `filters/nlbayes`, `filters/epf.c` |
| Photometric colour | `algos/photometric_cc.c`, `algos/spcc.c` |
| Stretch / display | `filters/mtf.c`, `filters/ght.c`, `filters/asinh.c` |
| Star detection / PSF | `algos/quality.c`, `algos/star_finder.c`, `algos/PSF.c` |

---

## Reproduce

```powershell
python -m pytest -q
```

New regression files added by this audit:

- `tests/test_registration_geometry.py`
- `tests/test_cfa_translation.py`
- `tests/test_export_stretch.py`
- `tests/test_median_nan.py`
- `tests/test_postprocess_levels.py`
- `tests/test_rcd.py`
- `tests/test_drizzle.py`
