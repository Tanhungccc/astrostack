# AstroStack

AstroStack is a Windows-first astronomical image-processing application. The
first development milestone is a testable, out-of-core FITS mean stacker. It
processes image tiles instead of loading an entire dataset into RAM and offers
an optional CuPy/CUDA backend.

## Current capabilities

- Reads scaled 2D primary-image HDUs from FITS files, including unsigned 16-bit
  FITS images such as Seestar frames.
- Creates a mean stack while ignoring non-finite pixels.
- Offers opt-in iterative, per-pixel sigma clipping to reject transient
  outliers without a frame-sized scratch cube.
- Offers exact median-centered Winsorized sigma rejection in memory-budgeted
  two-dimensional tiles, with CPU and CUDA backends.
- Provides conservative linear-background-gradient removal and mild,
  star-preserving noise reduction as a separate post-processing step.
- Builds bias, dark, and flat masters using tiled mean or robust median
  combination on CPU or CUDA.
- Applies optional master bias, dark, and flat calibration by tile.
- Supports opt-in Bayer CFA bilinear debayering for RGGB, GRBG, BGGR, and GBRG
  and subpixel translation
  registration to an RGB FITS stack, with optional bounded rotation/scale
  alignment.
- Optionally rejects samples at the representable ceiling of 8-bit and 16-bit
  integer FITS inputs before calibration and stacking.
- Uses bounded row/column tiles where required and a disk-backed temporary
  output.
- Supports CPU processing and an explicitly requested CUDA backend.
- Preserves the first input's non-structural FITS metadata and records stack
  details in the output header.
- Reports sampled background/noise, stellar PSF, contrast, and existing WCS
  metadata without modifying the FITS image.
- Uses explicit image-layout adapters in `src/astrostack/representation.py`;
  the canonical stack representation is mono `(H, W)` or RGB `(3, H, W)`.
- Provides a bounded local triangle/RANSAC plate solver in
  `astrostack.celestial.plate_solving`. It emits a TAN WCS only when enough
  local catalog matches pass residual checks; it is not a blind all-sky solver.

SER/RAW import, the PySide6 interface, and the command-driven astronomy
assistant are planned follow-on milestones. No AI model creates or edits image
pixels.

## Mathematical processing foundation

The stack path is composed from named tile operations. Each operation receives
a floating-point 2D or 3D NumPy tile plus its `TileRegion`, and returns another
floating-point tile with the same spatial bounds. Invalid samples remain
explicitly non-finite (`NaN`/`Inf`) so later operations can exclude them; the
pipeline checks array type, dtype, and tile geometry at every stage. Channel
expansion is allowed, for example from a 2D CFA mosaic to an H×W×3 RGB tile.
This contract lives in `src/astrostack/pipeline.py` and is used by the FITS
stacker for calibration, saturation masking, and GRBG debayering.

The scientific stack for each frame is:

1. Calibration in sensor coordinates. For a bias-inclusive dark master,
   `Cᵢ = Lᵢ − D`; otherwise `Cᵢ = Lᵢ − B − D` (or `Lᵢ − B` without a dark).
2. If supplied, bias-correct the flat and normalize it by the global mean of
   finite positive flat pixels, `Fₙ = (F − B) / mean(F − B)`. Then
   `Cᵢ ← Cᵢ / Fₙ`, excluding invalid/non-positive flat samples.
3. For Bayer data, normalize the declared CFA pattern to the internal GRBG
   layout, debayer calibrated sensor pixels into RGB, then sample the
   registered output coordinates from the source image.
4. Combine each output pixel using a finite-sample mean:
   `S(p) = Σᵢ validᵢ(p) / count(validᵢ(p))`. A pixel with no valid samples is
   `NaN`, not a fabricated background value.

Mean is the default. To reject transient high/low outliers, use three rounds of
streaming 3σ clipping:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\sigma-stack.fits" `
  --register --combine sigma-clip --sigma-low 3 --sigma-high 3 `
  --sigma-iterations 3 --device cuda
```

The existing `sigma-clip` mode first measures per-pixel mean and population
standard deviation, then makes one source pass per refinement round and keeps
samples within the configured bounds. It requires at least three input frames,
preserves invalid samples as invalid, and records the method and thresholds in
the FITS header. It creates no frame-cube scratch file, but re-reads and
reprocesses every frame once per round (four total passes at the default).

For median-centered, Siril-inspired rejection, select `winsorized-sigma`:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\winsor-stack.fits" `
  --register --combine winsorized-sigma --sigma-low 3 --sigma-high 3 `
  --tile-mb 2048 --device cuda
```

This mode computes the exact median of each pixel's finite frame samples,
estimates sample standard deviation (`N-1`) from samples Winsorized at
`median ± 1.5σ`, and applies the `1.134` correction until the relative change
is at most `0.0005` of the preceding sigma estimate, with a 1,000-refinement
safety limit. It repeats asymmetric
low/high rejection until stable, but does not reject a pixel if doing so would
leave fewer than five samples. Fewer than three finite samples produce `NaN`.
Unlike the legacy streaming
mode, it buffers the frame samples for one tile in RAM/VRAM; the tile is split
in both image dimensions only when the memory budget cannot hold a full-width
strip. When possible, it uses full-width strips to avoid rescanning every input
frame for multiple horizontal tiles. Tile geometry is sized using the frame
count and configured memory budget. It creates no full-dataset frame-cube
scratch file. The budget is a
working-set estimate; leave additional memory for the OS, FITS decoding, and
other GPU work. If one pixel cannot fit the selected budget, AstroStack errors
before starting instead of silently changing algorithms.

This is an independent implementation of the documented statistical method,
not a copy of Siril code. Its zero-valued pixels remain valid AstroStack
samples; only non-finite values are excluded. Clipping is opt-in because an
aggressive threshold can reject legitimate faint signal or poorly registered
structure; inspect results before relying on it for scientific interpretation.

## Background and noise post-processing

After stacking, preserve the original FITS and create a separate conservative
processed version:

```powershell
astrostack postprocess "D:\Astro\stack.fits" "D:\Astro\stack-processed.fits" `
  --tile-mb 128
```

AstroStack estimates robust channel-wise background samples, then removes a
fitted linear or quadratic low-order surface while retaining the image-center
level. Small images or channels with too few valid samples fall back to a
linear model. It then gently shrinks low-amplitude high-frequency detail
outside detected star masks. This is a deterministic, non-generative
operation; it does not synthesize image structure. Background fitting can
still remove very broad nebular emission, and noise shrinkage can suppress
faint small-scale signal, so compare the processed image with the untouched
stack. The FITS header records the model type, coefficients, and measured
noise levels.

This separates scientific operations from tile traversal and gives new
methods—such as robust rejection or alternative interpolation—a place to be
added and tested without changing FITS discovery or output writing. AI is not
part of this pixel-math path. The current pipeline contract is a first
foundation, not yet a general-purpose workflow graph: calibration, saturation
masking, debayer, registration resampling, and accumulation are now executed
through named tile operations and `TileStacker`; robust Winsorized accumulation
is implemented in the accumulation backend. The FITS orchestrator commits
completed output tiles to a disk-backed work file and records progress
separately.

## Resource and recovery status

Tile execution bounds image-sized working memory. Stack runs checkpoint after
each completed tile and can resume from that boundary. SSD/HDD-aware scheduling,
RAM/VRAM preflight, and cache reuse are not implemented. Before stacking, the
program now checks that the output volume has enough free disk space for the
float32 work image and staged FITS file; the check does not reserve that space
against other programs writing to the same disk.
Median calibration-master generation still needs a float32 scratch cube
proportional to frame-count × image-pixels, but stages inputs in one pass and
uses full-width tiles when the memory budget permits to avoid rereading the
disk-backed cube through many narrow horizontal tiles.

## Setup

Use a virtual environment, then install the package and the features needed:

```powershell
$env:PYTHONUTF8 = "1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,gpu,gui]"
```

The GPU extra installs CuPy and the CUDA runtime/compiler components needed
for AstroStack's GPU kernels (without unrelated CUDA math libraries). A
compatible NVIDIA driver is still required. The Python CuPy path is the
verified optional GPU implementation; the native C++/CUDA extension is a
separate build artifact and is reported unavailable until CMake, a C++/CUDA
toolchain, and the extension itself are present. The explicit `--device cuda`
path reports an error instead of silently switching to CPU.

On Windows with the current CuPy 14 + CUDA 12 pip packages, CuPy may emit
`CUDA path could not be detected` because the pip toolkit is installed in
separate `site-packages\nvidia\cuda_*` directories rather than one toolkit
root. Setting `CUDA_PATH` to the CUDA runtime package directory does not fix
this detection warning. It is advisory when CUDA initialization and operations
succeed; AstroStack does not set a fabricated system-wide path or hide the
warning.

`PYTHONUTF8` is set because Windows' default legacy encoding cannot reliably
build/install a project located in a path containing Vietnamese characters.

## Stack FITS frames

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\result.fits" --device auto
```

`auto` selects CUDA when a usable CuPy device is available and otherwise uses
the CPU. Use `--device cpu` for the reference implementation or
`--device cuda` to require CUDA. On CPU, frame preparation uses a bounded
worker pool; `--workers 0` selects a safe default and a positive
`--workers` value overrides it. `--tile-mb` controls the approximate
working-memory budget per tile; `--tile-rows` optionally places an upper bound
on tile height. Existing outputs are not overwritten unless `--overwrite` is
supplied.

An interrupted stack can be continued with `--resume`:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\result.fits" `
  --device cuda --resume
```

AstroStack keeps a float32 work image and an atomic checkpoint beside the output
and commits progress after each tile. A failure inside a tile only requires
reprocessing that tile. `--resume` validates the input/master paths, sizes,
modification times, and processing settings; mismatches fail instead of
silently mixing data. Registration estimates are recalculated on resume.
Without `--resume`, a leftover checkpoint requires either `--resume` or
`--overwrite` (which discards it and starts over). Keep enough free space for
the disk-backed work image and the staged FITS output during finalization; the
stacker checks this before processing starts.

Without `--register`, input light frames must already be registered and have
matching dimensions.
Optional calibration masters are read by tile and must have the same dimensions:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\result.fits" `
  --bias "D:\Astro\master-bias.fits" `
  --dark "D:\Astro\master-dark.fits" `
  --flat "D:\Astro\master-flat.fits" `
  --device cuda
```

The dark master is assumed to include bias unless `--dark-bias-subtracted`
is specified. A bias-subtracted dark is subtracted in addition to the bias
master. Dark exposure scaling is not yet implemented, so use a dark master
matched to the light exposure and camera settings. The flat is bias-corrected
when a bias master is supplied, normalized by its global mean over finite,
positive pixels, and invalid/non-positive flat pixels produce NaN output.
Flat-dark correction is not implemented yet; remove significant flat dark
current before supplying the master flat.
Create calibration masters from directories of matching FITS frames. Median is
the default and rejects transient outliers; mean is available when speed is
more important:

```powershell
astrostack master bias "D:\Astro\bias-frames" "D:\Astro\master-bias.fits" `
  --combine median --device cuda
astrostack master dark "D:\Astro\dark-frames" "D:\Astro\master-dark.fits" `
  --combine median --device cuda
astrostack master flat "D:\Astro\flat-frames" "D:\Astro\master-flat.fits" `
  --combine median --device cuda
```

Add `--reject-saturated` when combining integer frames with clipped samples.
This excludes each frame's encoded 8-bit or 16-bit ceiling before the
combination; it is off by default.

Each master command checks dimensions and consistent CFA pattern, units,
instrument, and gain metadata; flats must also have matching filter metadata.
Dark and flat inputs are checked for matching exposure when FITS headers
provide it. If dark frames have
already had bias removed, pass `--dark-bias-subtracted` when creating their
master; the output header records this and the stack command must use the same
flag. Otherwise, the generated dark master is marked as bias-inclusive and is
used without that flag. Exposure scaling is not implemented, so dark masters
must match the light exposure and camera settings.

Master generation is out-of-core. Mean combination streams frame tiles;
median combination uses a disk-backed float32 scratch cube, then computes
bounded spatial tiles on the selected device. For median, reserve roughly
4 bytes per input pixel per frame plus temporary output space on the output
drive; AstroStack checks available space before writing. `--tile-mb` and
`--tile-rows` control working memory. Files with different dimensions or
relevant metadata are rejected rather than silently combined. Inputs already
marked as calibration masters are rejected to avoid accidentally giving a
pre-combined master the same weight as an individual raw frame. Generated
masters carry their type, method, count, backend, and dark bias semantics in
the FITS header; the stack command validates declared master types and
bias/exposure semantics.

For Bayer-mosaic lights, opt in to CFA-aware registration:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\registered-rgb.fits" `
  --register-grbg --device cuda
```

All light frames must have matching dimensions and authoritative CFA metadata.
If a file lost its metadata, provide an explicit override such as
`--cfa-pattern RGGB`; AstroStack never guesses from the camera name:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\registered-rgb.fits" `
  --register-grbg --cfa-pattern RGGB --device cuda
```

By default, AstroStack converts any declared Bayer pattern to its internal
GRBG layout, estimates translation from the green CFA samples, and bilinearly
debayers each calibrated mosaic, then aligns and stacks RGB tiles. The RGB
result is written as a three-plane float32 FITS image in R,G,B order. The reference
frame is the first input in sorted filename order; applied transforms and
registration quality are recorded in FITS history.
For registered RGB outputs, the history records each frame's source name,
quality score, and output-to-source pixel mapping matrix.

When exposure metadata is present, all light frames must report matching
exposures; mixed exposures are rejected because exposure normalization is not
implemented. `EXPTIME` and `EXPOSURE` retain their per-frame values, while
`TOTALEXP` is updated to the sum of the input exposure times. Since the stack
uses a mean, pixel values remain on the per-frame signal scale; the total time
describes the combined acquisition rather than a sum-scaled image.

For small camera rotation and scale changes, opt in to phase-initialized ECC
similarity registration:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\registered-rgb.fits" `
  --register-grbg --registration-model similarity --device cuda
```

Similarity mode supports rotation up to 5 degrees and uniform scale from 0.90
to 1.10. It fails explicitly when registration confidence is low, the
estimated transform exceeds these limits, or significant shear/distortion is
present. Translation mode remains the default. Neither mode corrects optical
distortion or field rotation, and the result is not photometrically
color-calibrated. Both models require at least 32 green-CFA superpixels per
axis and limit center translation to 25% of the frame. Very faint fields,
poor overlap, or unmodeled optical changes can still make registration fail;
the program reports these cases rather than silently using an invalid shift.
Bayer input is rejected if `--register` is omitted rather than silently
stacked as monochrome.

The integrated pipeline (`astrostack-adv stack`) uses star/triangle RANSAC
alignment for `--reg-method auto` and `--reg-method star`; it rejects a frame
when star matching cannot produce a reliable transform instead of silently
stacking it unaligned. DFT registration was removed on 2026-11-04:
`--reg-method dft` is now a CLI error (use `auto` or `star`).
Optional `--drizzle` uses a 2× output scale by default and supports RGB
frames. Preview exports can be selected with `--export jpg|png|both|none`.

The experimental v2 drizzle engine (`--drizzle --drizzle-engine v2
--register-grbg`) accepts the same `--registration-model` as the tile path:
`similarity` feeds a full rotation + uniform-scale affine into the drizzle
scatter (ECC bounded to ±5°/0.90–1.10), and falls back to translation with a
stderr notice when the mean ECC response is below
`--registration-min-quality` (default 0.25). The header records `REGMODEL`
(model actually used), `REGQUAL` (mean ECC response, similarity only) and
`REGFALL` when the guard rejected the ECC fit. `--device cuda` runs the
counts scatter on the GPU (float64 atomics, exact polygon) and, for
>100-frame runs, the out-of-core band accumulator; `auto` uses the GPU
in-memory path and keeps the Numba band path (measured I/O-bound).

The drizzle core also accepts a 3×3 homography
(`DrizzleParams(model="homography")`) for distortion/plate-solve maps;
core, Numba and GPU paths are parity-gated. `--registration-model
homography` (v2 only) estimates that map from star triangles with DLT +
RANSAC, and the out-of-core band path accepts it as well; radial lens
distortion is still out of scope.
The Siril comparison is limited to logic reviewed in the vendored
`siril-master/src/registration/matching/match.c`,
`siril-master/src/registration/3stars.c`, and `siril-master/src/stacking/sum.c`;
AstroStack does not claim exact parity with files absent from this tree.

For integer images with clipped highlights, add `--reject-saturated` to exclude
samples at the encoded integer ceiling from each frame's contribution:

```powershell
astrostack stack "D:\Astro\lights" "D:\Astro\registered-rgb.fits" `
  --register --reject-saturated --device cuda
```

The ceiling is derived separately from each FITS header's `BITPIX`, `BSCALE`,
and `BZERO`. This option supports 8-bit and 16-bit integer FITS only; it fails
explicitly for floating-point or higher-bit-depth integer input. In CFA mode,
invalid samples are omitted during bilinear interpolation and during subpixel
resampling, preventing clipped values from contaminating neighboring output
pixels. Output pixels with no valid samples are NaN. Saturation rejection is
off by default. When enabled, saturated green CFA samples are masked during
both phase-correlation and similarity registration.

Create a display-only PNG preview without changing the FITS pixels:

```powershell
astrostack preview "D:\Astro\eagle-nebula-rgb.fits" `
  "D:\Astro\eagle-nebula-preview.png" --stretch linear
```

The default preview uses a linear stretch after automatic ZScale limits, so it
does not strongly lift the background. Use `--stretch asinh` to emphasize faint
values for inspection; this can also make background noise look brighter and
does not recover signal absent from the stack.

Inspect sampled image quality and any celestial WCS already present in a FITS
header:

```powershell
astrostack quality "D:\Astro\registered-rgb.fits"
```

The JSON report reads at most nine 256×256 patches from the primary image. It
reports a robust background/noise estimate, sampled contrast, detected-source
count, approximate median stellar FWHM and ellipticity in pixels, and the
image-center RA/Dec only when valid celestial WCS metadata is present. These
measurements are diagnostic rather than a calibrated quality grade; they do
not optimize contrast, solve astrometry, reject frames, or alter image data.
AstroStack does not use a generative model to create image details.

### Seestar S30 Pro sample compatibility

AstroStack has been checked against Seestar S30 Pro light frames with a
2160-by-3840 primary image, `BITPIX=16`, `BSCALE=1`, `BZERO=32768`, and a
`GRBG` Bayer mosaic. Scaled FITS sections are read without memory mapping so
Astropy applies the unsigned-pixel convention while only reading the
requested tile. The Bayer pattern is handled by the opt-in registration
workflow above; do not treat these mosaiced light frames as already registered
monochrome images.

### Seestar AI star suppression — capture guidance (card 50 T0)

The Seestar's "AI Enhancement"/Light-Pollution Removal mode runs a per-frame
AI denoiser on the device that crushes faint star flux in most frames; the
main camera's firmware runs `dnoise_1.rknn` unconditionally on firmware
3.3.1 (only the wide camera exposes `wide_denoise:false`), so it cannot be
disabled through the capture protocol. For data meant for stacking:

- Disable AI Enhancement / Light-Pollution Removal in the Seestar app
  (Settings → Astrophotography) before capture, or use the
  `save_discrete_ok_frame` sub-mode and stack the subs in AstroStack.
  This is the #1 fix: configuration beats algorithm.
- Recovery (`--star-recovery`) exists as a **safety net** for frames that
  were already recorded with suppression. It is opt-in (off by default)
  while its falsification gate runs; when used with a registered stack it
  measures evidence on the stack's own calibrated + registered frames
  (pass the stack's registration estimates and calibration frames) and
  writes a `<master>_starrrec.json` position sidecar for audits.

The sample frames also contain exposure, gain, camera temperature, and
observation-time metadata, but do not include WCS or calibration masters.
Use `--reject-saturated` when the input contains clipped pixels at the
16-bit ceiling.

The supplied Eagle Nebula set contains 475 frames (about 7.88 GB) with
3840-by-2160 GRBG, 16-bit images, 10-second exposures, gain 200, and LP filter.
All frames share the same camera and geometry; camera temperature varies
during capture. The historical 475-frame RTX 5060 timing below is retained as
an unverified project report, not a current performance claim. Reproduce
performance with `benchmarks\stack_backend_benchmark.py` on the same hardware
and dataset before comparing backends.

```powershell
astrostack stack "D:\Astro\Eagle nebula" "D:\Astro\eagle-nebula-rgb.fits" `
  --register --device cuda --tile-mb 128
```

Use translation registration for this set: the measured shifts on the full
dataset were small, and rotation/scale alignment is unnecessary. The sample's
16-bit values are well below the saturation ceiling in the checked frames, so
`--reject-saturated` is not enabled by default. The run produced a
`(3, 3840, 2160)` RGB FITS image; all output pixels were finite and both FITS
checksums validated. A subsequent full run with `--reject-saturated` also
reported `NSTACK=475`, `STACKDEV=CUDA`, and `SATPIX=4`. The total-exposure
header update was separately verified with real sample frames and tests.
On the complete set, the writer records `TOTALEXP=4750` seconds while
preserving the 10-second per-frame `EXPTIME`.

A separate 100 GB logical stress run processed 6,027 FITS entries on CUDA in
about 351 seconds. The entries were hard links to six small base files, so the
test exercises frame-count handling and tile accumulation, but does not
simulate 100 GB of physical disk reads or measure real-drive throughput.

The later full Eagle rerun corrected the source-row origin used when resampling
cropped registration tiles. A regression test now checks that identity
registration produces the same pixels whether processed as one tile or many.
The corrected FITS output was validated with the same 475-frame count,
`STACKDEV=CUDA`, `SATPIX=4`, and valid checksum; the run took about 603 seconds.
Its stored values remain linear sensor-scale data (approximately 880–2,006
ADU), not a finished display stretch. The current input set has no bias, dark,
or flat masters. The display-only preview is still noisy and does not yet show
the Eagle Nebula clearly; this run must not be treated as a successful
scientific result just because the FITS structure and checksum are valid.

## Tests

```powershell
python -m pytest
```
