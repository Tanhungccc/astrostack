# Card 88 — S27-remainder: root cause fully characterised; window + kernel fixes landed

Date: 2026-11-19 · Status: **partially landed** (root cause pinned to ONE
statistic; the fix is card 89) · Lane: AP-21 / C4 gate.

## 1. The disease (from card 86 §4)

Same frames, only `tile_mb` 64 -> 16 on the star path: 46,723 px of
24.9 M differ (max 48.6 ADU) — on BOTH warp routes.  Mean-combine probe:
the diffs are NOT sigma-clip decision flips (mean shows the same
46.7k px); they are sky-level pixels (values ~1200 ADU, not star
cores), scattered over 2800 rows / 2056 cols.

## 2. Three mechanisms found, two fixed here

**(a) source-window deficit (FIXED).**  `_fused_source_bounds` (the
band/fused route's window) padded 2/3 px — no `_COSMETIC_HALO`, no
virtual-dither margin — while `_prepare_aligned_tile` (the per-tile
route) pads `2 + halo` with the dither folded into the corners.  The
cosmetic median then saw clamped window edges = the exact S27
mechanism.  Fixed: the same pad policy (taps 2/3 + `_COSMETIC_HALO` + 2
for the <=1.125 px dither).  Effect: 46,723 -> 39,715 px.

**(b) sample-position rounding (FIXED, preventive).**  the NVRTC kernel
folded the source-tile origin into the fp32 sample position
(`fl32(g - off)`) and decomposed floor/frac afterwards — the rounding
depends on the window origin.  The kernel now decomposes the GLOBAL
position (identical for every geometry) and subtracts the origin from
the INTEGER part in exact integer math; `fused_warp_rgb_reference`
(numpy twin, pure) is the new CPU-runnable oracle (S23) — pinned
tile-invariant at `max |Δ| = 0`, golden-tap semantics, and agreement
with the legacy cv2 chain within rel 1e-5 where the card-39 contract
was measured (translations, off=0 — the existing GPU parity tests'
domain, so they are unaffected).  Effect on the observed disease: **0
px** (the sampling was not the binding mechanism — but the fix removes
the landmine and is pinned).

**(c) the cosmetic colour-class MAD floor (ROOT CAUSE, fix = card 89).**
`cosmetic_correction`'s `class_mads` (stride-2 subgrid MAD x 1.4826 per
Bayer class) is computed FROM THE WINDOW and clamps the per-pixel scale
(`same_mad = max(same_mad, class_floor)`) for BOTH the hot and the warm
gate — a window-GLOBAL statistic, so the thresholds move with the tile
geometry and borderline pixels flip (the scattered sigma-class diffs).
Evidence: `warm_fraction=0` drops the diff to **32 px** (the warm gate
is where most borderline pixels live), and those 32 also flow through
the same floor (the hot gate uses it too) — the entire residual is ONE
statistic.

Fix design (card 89): per-frame class-MAD floors — the same
"whole-frame per-frame statistics" pattern as the CFA gains (cards
54/84), plumbed into `cosmetic_correction`/`_cosmetic_tile`/the device
batch twin (whose NVRTC kernel ALREADY accepts `floors` — only the
source changes).  Open design point to settle there: the floors must
describe the CALIBRATED tile while a screening-pass fold would see raw
data (flat division changes the noise per pixel) — either a lazy
read+calibrate provider (the `_estimate_frame_cfa_gains` pattern) or a
calibration-aware fold.

## 3. What is pinned now

- `tests/test_warp_canonical_decomposition.py` (4): twin tile-invariance
  EXACT, identity/half-pixel golden taps, legacy-cv2 agreement class;
- `tests/test_device_warp_affine_gate.py::...bounds` (1): the window
  covers taps + halo + dither;
- the existing S27 tripwire (translation config) untouched and green.

## 4. Measured state of the tile-geometry A/B (star, device band)

| config | px differing (tile_mb 64 vs 16) |
|---|---|
| before this card | 46,723 (max 48.6 ADU) |
| after (a)+(b) | 39,715 (max 48.6) |
| after (a)+(b), `warm_fraction=0` | **32** (max 25.6) |
| target (c) fixed | 0 (card 89's acceptance) |
