# Card 135 — the PREVIEW LUT contract (user decision) and the honest
# export anatomy; the Chronos lane closes

Date: 2026-11-23 · Status: **landed** · Decisions: **F52, F53** (Canon).

## 1. The two decisions (user, 2026-11-23)

- **F52** — the `local_bayes` AUDIT stays intact: `measure_noise_ratio`
  and `_pinned_fwhm_ratio` are the honest evidence behind the BAYESK
  stamp; the sigma-40 decimation is REFUSED (3-4 s of wall is not worth
  changing a measurement definition after the 6/6-field gate).
- **F53** — the PREVIEW LUT is ON with a split contract: the JPEG/PNG
  export (`stretch_to_8bit`, `curve_lut=True`) may differ from the exact
  curve by **at most 1/255** after quantisation, and **every FITS
  output** (`out.fits`, `<master>_finish.fits`) is written from the
  processed arrays and never through a stretch — **0.000000 ADU
  bit-exact** (pinned against the pre-LUT masters).

## 2. What landed

`color_preserving_stretch(..., curve_lut=)` evaluates the curve through
`_curve_lut_eval` (a 16384-point sampled grid + linear interpolation,
NaN semantics preserved, parameter validation unchanged);
`stretch_to_8bit` (the preview path only — no FITS writer calls it)
defaults to the LUT.  Pins (`tests/test_export_lut_preview.py`, 5):
the quantised 8-bit difference is <= 1 level for ghs/payne/asinh/mtf;
the helper's curve values are within 1/255 of the exact ones; the
preview path takes the LUT while `curve_lut=False` keeps the exact
curve; validation still raises; NaN behaviour unchanged.

Acceptance (product `process`, 20-frame Helix LP): master **0.000000
ADU / 0 px** vs the pre-LUT master; the REAL master's preview differs by
**max 1 level with 0 pixels over the bound**.  Suite: 2104 passed.

## 3. The honest anatomy (the −1.5 s estimate was wrong)

The export split, measured on the real master:

| part | wall |
|---|---|
| `stretch_to_8bit` (exact) | 1.86 s |
| `stretch_to_8bit` (LUT) | 1.81 s |
| HSV + saturation boost | 0.11 s |
| JPEG encode | 0.04 s |

The curve was NEVER the export's bottleneck — it is 0.05 s of the
1.86 s; the rest is the stretch's statistics (percentiles, per-channel
medians, the neutralise) and the array ops.  The LUT therefore saves
**~0.05 s per export, not ~1.5 s**.  The remaining ~3.6 s of the two
exports would need a *statistics sampling* decision (a new preview
bound) — that is a metric-definition change and stops here under F53's
spirit; the exports are priced.

## 4. The Chronos lane CLOSES (user instruction)

Every remaining item is priced or locked: engine (screening 7.3,
combine 7.6 = card 128's floor, registration 2.3, setup 1), services
(solve 3.5, local_bayes 4.5 = F52 locked, export ~3.6 = priced,
guided/BE/protect ~2 = pinned algorithms), gate 1.2, analyze 2.3,
startup ~1.8.  Wall ledger: 129.87 -> 58.12 -> 45.07 -> 43.77 -> 43.61
-> **~41.7 s** for 20 frames (the machine's noise floor is several
seconds).  Next phase: stage-by-stage inspection (the flow tooling) and
then the AP-2 winsorized-sigma A/B.
