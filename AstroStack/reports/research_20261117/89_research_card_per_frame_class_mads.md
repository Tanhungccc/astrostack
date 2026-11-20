# Card 89 — per-frame colour-class MAD floors: tile-invariance restored (0 px)

Date: 2026-11-19 · Status: **landed** (0 px, measured) · Lane: AP-21 /
the C4 gate (card 88's root cause).

## 1. The fix

The cosmetic's colour-class MAD floor (`class_mads[row%2, col%2] =
nanmedian(|sub - median|) * 1.4826`) was computed FROM THE WINDOW and
clamped both the hot and warm thresholds
(`same_mad = max(same_mad, class_floor)`) — a window-GLOBAL statistic,
so the thresholds moved with the tile geometry and borderline pixels
flipped (card 88 s2c: 39.7k px of 24.9 M, max 48.6 ADU).

The floors are now **per-FRAME whole-frame statistics**
(`cosmetic._class_mads_from`, the single implementation) supplied to
every cosmetic route:
- `cosmetic_correction(..., class_mads=)` / the CuPy single + batch
  cores (window-local computation stays as the named fallback);
- the NVRTC twin `_cosmetic_mosaic_batch_device(..., class_mads=)` (the
  kernel already accepted floors — only the source changed);
- **every production call site**: the per-tile `_cosmetic_tile` (via
  `cosmetic_mads_for`), the tiled band / device-batch prep
  (`fused_grbg_prep_batch(..., class_mads=)` — the route that kept the
  disease alive through cards 88's fixes), and `read_green`
  (registration — its mosaic IS the full frame).

Statistics ride the C1b screening read (Chronos Đ4) when the gate is
active; otherwise one lazy whole-frame read per frame per run (cached).
Semantics: the floors describe the RAW frame — with a flat the
calibrated noise is scaled per pixel (documented edge; flats are a
distinct regime — card 54 disables equalize_cfa when a flat exists).

## 2. Acceptance (S38: device="cuda", 20 Helix LP frames, warm_fraction=0.35)

| state | px differing (tile_mb 64 vs 16) |
|---|---|
| card 87 (before 88/89) | 46,723 (max 48.6 ADU) |
| card 88 (window + kernel fixes) | 39,715 |
| + `warm_fraction=0` (diagnostic) | 32 |
| **card 89 (per-frame floors)** | **0 (max 0.000000 ADU)** |

C4 (tile size as a RAM knob) is now UNBLOCKED on the star path: the
output is `max |Δ| = 0` across tile geometries, the doctrine's gate.

## 3. Pins (`tests/test_cosmetic_class_mads.py`, 3 + stub updates)

- `_class_mads_from` golden values (handcrafted class medians/MADs);
- supplied floors == window computation **bit-exact**;
- THE CONTRACT: shared per-frame floors make overlapping windows repair
  their shared pixels identically (max |Δ| = 0), and the negative case
  (window-local floors disagree — the pinned disease) is constructed
  with a window-dominating high-noise block.

## 4. What the debugging taught (worth keeping)

Three consecutive fixes moved the engine A/B by exactly ZERO (same
39,715 px, same max) because the executed route kept its own cosmetic
entry: the tiled band path calls `backend.fused_grbg_prep_batch`, NOT
`_cosmetic_tile` — the first plumbing pass missed it.  When an A/B
number is FROZEN across code changes, the change is not on the
executed path — verify engagement before trusting either the fix or
the measurement (same family as S38).
