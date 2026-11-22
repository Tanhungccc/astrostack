# Card 102 — the GHS export curve, segment-evaluated (bit-exact)

Date: 2026-11-22 · Status: **landed (bit-exact, 24 export pins green)**
· Lane: AP-21 (services wall — the export step of the finish chain).

## 1. Anatomy of `save_jpg_preview` (1.44 s)

| part | wall |
|---|---|
| `stretch_to_8bit` (GHS) | **1.49 s** |
| saturation round-trip (BGR<->HSV) | 0.09 s |
| `astype(uint8)` + `imwrite` | 0.03 s |

Inside the stretch: the symmetry-point estimation (luminance + finite
copy + 2 percentiles + median) 0.10 s · normalize/clip 0.06 s ·
**`ghs_payne_curve` 1.01 s** — of which the float32 -> float64
conversion of the 75 Mpx plane and the two pow/exp kernel passes are
the bulk.

## 2. The fix

The old curve evaluated BOTH kernel branches (`res1`, `res2` — one pow
each at exponent -1/b) over the WHOLE plane and then selected the
segments with nested `np.where`.  Each branch is now evaluated ONLY on
its own region (below-LP is the linear `b1*x`, LP..SP is `res1`,
SP..HP is `res2`, HP+ and NaN fall to the `a4 + b4*x` tail — the NaN
path is the old `np.where`'s own, since every mask comparison is False
for NaN).  The per-element expressions are literally unchanged, so the
values are bit-identical — the card-37 anchors (`y(0)=0, y(1)=1 at
HP=1, y(SP)=0.2751, y(HP)=0.9322`) are pinned by
`tests/test_export_stretch.py` + `tests/test_render_stretch.py` +
`tests/test_export_silent_failures.py` (24, green unmodified).

Measured: the export step 1.49 -> ~1.41 s; outputs bit-identical across
runs.

## 3. What is deliberately NOT done (named)

The curve's remaining ~1.0 s is the pinned f64 math itself.  Two faster
forms exist and both change the DEFINITION of the preview pixels, so
they are the user's call, not a drive-by:

- **f32 evaluation** (~2x on the kernels, and the conversion drops):
  the curve's contract is f64 — the golden anchors would still pass
  their tolerance but 8-bit boundary pixels can flip;
- **a LUT** (the curve is a 1-D monotone map): ~5x on the kernel, but
  the input quantization flips boundary pixels at the 1/255 level.

Neither touches a master (the JPG is a display artifact), so the cost
of either is cosmetic; the cost of doing them silently is that the
preview stops being a faithful render of the pinned curve.

## 4. Queue (measured, next)

`guided_finish_pass` 0.89-0.91 s · `build_protect_mask` 0.54 s (the
recurrence map) · BE 1.01 s · NLM twin · micro · memo consumers.
