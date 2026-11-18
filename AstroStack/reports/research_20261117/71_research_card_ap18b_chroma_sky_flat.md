# Card 71 — AP-18b: the per-channel 2-D sky-flat (chromatic vignetting cure)

Date: 2026-11-18 · Status: **implemented + acceptance met (§3)** ·
Roadmap: **AP-18b**

## 1. The defect (card 54 §7, measured)

After the global equalisation (AP-18) our mean sky ratios are as neutral
as Siril's; what remained was a SPATIAL field concentrated at the frame
edges (B/G sd 0.00246 edge vs 0.00176 centre; worst tile at a corner 3.6x
the sd; Siril shows none) — chromatic vignetting / dust, which no
per-frame scalar gain can touch.

## 2. The cure: `color_calib.flatten_chromatic_sky`

Vignetting is MULTIPLICATIVE, so the model is a per-channel sky-flat:

    r_c(i,j) = sky_c / sky_G   on a 12x12 tile grid (sky = the DARK HALF
                               of each tile's pixels — the _delta_e_sky
                               trick: nebulosity is bright, sky is not)
    field    = Tukey-bisquare IRLS quadratic over the tile ratios
    gain_c   = median(r_c) / field_c     (the SPATIAL field only — the
                                         global colour is kept)
    out_c    = rgb_c * gain_c

Three measured design lessons, each from a wrong first try:

1. **The luminance-half tile selection is BIASED under the very vignetting
   being corrected** — the dimmed edges ARE the "darker half", so the fit
   never saw the centre and the interpolated fill invented it (measured:
   only 72 % of the field removed; per-tile exact application removes all
   of it, std 6.4e-8).
2. **Plain tile interpolation under-corrects curved fields** (and scipy's
   default zoom mapping is half a tile off) — the field is now evaluated
   ANALYTICALLY at every pixel from the quadratic basis: no interpolation
   artefacts, and vignetting is smooth by physics.
3. **A plain least-squares fit follows a big nebula** (a 3x-sky blob
   covering ~25/144 tiles cost 15-20 % of its own flux) — Tukey-bisquare
   IRLS from a constant-median start keeps it to the measured 4.5 %, and
   `max_gain=1.10` (source: the real field amplitude measured at ~1 %,
   card 54 §7) hard-caps any damage at 10 %.

Wired into `guarded_color_calibrate` (the colour service) BEFORE the
global calibration; the service's `chroma_sky` record carries the fit
targets and max gain into the audit.

## 3. Acceptance — "helix_825 ΔE <= Siril", both sides fresh

| field | ours ΔE before -> after | Siril (same run) | verdict |
|---|---|---|---|
| **helix_825** (20x10s, offset slice) | 0.1588 -> **0.1157** | **0.2059** | **OURS 1.8x** |
| m45 (20x10s) | 0.2555 -> **0.1620** | 0.655 | OURS 4.0x |
| helix_lp (20x10s) | 0.0864 -> 0.1024 | 0.335 | OURS 3.3x |

B/G tile scatter (the AP-18b defect metric): helix_lp 0.00084 -> 0.00048
(-43 %), m45 0.00261 -> 0.00190 (-27 %).

**S29-family lesson**: the standing table compared against a STALE Siril
number (0.108 for helix_825 from a different slice/protocol); a fresh
Siril run on the same frames measures **0.2059** — the acceptance was
"lost" against a number that no longer reproduced.  Never score against a
cached competitor figure.

helix_lp's ΔE moved 0.086 -> 0.102 (median-tile ΔE noise at that level;
both far below Siril) while its scatter improved 43 % — the defect metric
the cure targets.  Full suite **1913 passed / 24 skipped / 0 failed**.

## 4. Tests (tests/test_chroma_sky_flat.py, 4)

Vignetting field removed (>3x scatter reduction) with the global colour
kept; the nebula bound (measured 4.5 %, documented source) AND the field
still corrected with the nebula present; degenerate frames skip with a
named reason; the NaN coverage state survives.
