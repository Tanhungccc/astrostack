# Card 90 — class-MAD floors: one computation per frame, the right order statistic

Date: 2026-11-19 · Status: **landed** (bit-exact, measured) · Lane: AP-21.

## 1. What the fresh profile said

Post-card-89 product profile: `cosmetic._class_mads_from` +
`_nanmedian_axis0` owned **31.7 of 127.5 thread-s (24.9 %)** — card 89's
own statistic had become the top self cost.  Two reasons:

1. the scalar class medians went through `_nanmedian_axis0(x.reshape(-1,
   1))` — the (K<=16, H, W) STACK reducer called with K=1 and an (N, 1)
   shape, missing its own fast kernel path and paying
   where/astype/sort/take for a single order statistic;
2. `read_green` (registration) computed the floors AGAIN per frame
   outside the engine's per-frame cache — two full computations per
   frame per run.

## 2. The fix

- scalar medians via `np.median` (introselect partition) on the finite
  subset.  **Bit-identical** by IEEE: the reducer's `0.5 * (lo + hi)`
  over the sorted finite values equals numpy's `(a + b) / 2` median, and
  its NaN -> +inf tailing is exactly the finite subset;
- `read_green` now takes the engine's `cosmetic_mads_for` provider — ONE
  computation per frame per run across every route (screening fold /
  registration / tile prep / band prep all share the per-run cache).

## 3. Measurement (S38: device="cuda", 20-frame product `process`)

| | before | after |
|---|---|---|
| class-mads + nanmedian bucket | 31.72 thread-s (24.9 %) | **12.79 (12.0 %)** |
| total thread time | 127.5 | 106.7 (−16 %) |
| product wall | 60.0 s | 61.0 s (noise band) |

**Wall is unchanged within noise — reported honestly.**  The class-mads
work runs inside the screening/registration worker pools, off the
critical path, so its thread-time (and GIL pressure) is not wall at
this scale.  Correctness pins hold exactly: the new master is **0 px**
against the card-89 acceptance master, and the tile-geometry A/B stays
**0 px** (max 0.000000).  Where the saving matters: sessions whose
statistics no longer fit the parallel slack (larger runs, slower hosts,
thread contention).

## 4. Queue

read_tile (14.4 % thread-s, now the top self cost) · the fused
frame-major architecture (own card — the structural item) · NLM twin ·
micro (NVRTC medians, debayer).
