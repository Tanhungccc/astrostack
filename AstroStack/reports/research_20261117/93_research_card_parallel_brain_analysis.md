# Card 93 — the brain's per-frame analysis: 9.31 -> 3.53 s (2.6x), header-only inspect

Date: 2026-11-19 · Status: **landed** (A/B-clean, measured) · Lane:
AP-21 (product wall).

## 1. What the analysis cost

`ImageAnalyzer.analyze_files` inspected every file SEQUENTIALLY with
`fits.open(memmap=False)` — loading each full 33 MB frame just to read
its header fields and dtype — plus `assess_image_quality` (the GPU star
detect) on the bounded quality sample.  Standalone cold measurement
(the honest one — the earlier 2.6 s figure came from a warm-cache run):
**9.31 s for 20 frames**.

## 2. The rewrite (two parallel phases, aggregation in file order)

1. **header phase** (thread pool): `memmap=True` and NEVER touch
   `hdu.data` — shape from the header, dtype from a BITPIX/BZERO/BSCALE
   mapping that matches astropy's `hdu.data.dtype` for the standard
   cases (pinned: the pseudo-unsigned Seestar pattern).  This alone
   removes the per-file full-frame load.  (First attempt touched
   `hdu.data` and CRASHED on BZERO frames — astropy refuses to memmap
   scaled data: "Cannot load a memory-mapped image" — caught by the new
   fixture, see the pin.)
2. **quality phase** (thread pool, waves): the sample stays the first
   `max_quality_files` LIGHTS in file order; a failed assessment does
   not consume a slot (the sequential semantics) so the waves fill the
   sample; aggregation in file order keeps every derived statistic
   identical.

**Worker count is measured, not guessed**: 10 assessments run 3.66 s at
1 worker, **1.83 s at 2**, 1.98 at 4, 1.89 at 8 — and the first
implementation's 16 workers measured 8.8 s (worse than sequential!)
because 10 threads raced the GPU detect's COLD INIT.  The quality pool
caps at 2.

## 3. Measurement (S38 discipline)

- standalone cold A/B (old code stashed, same method): **9.31 -> 3.53 s
  (2.6x)** for 20 frames;
- product wall: one run is inside the ±10 % noise band (the pilot's
  analysis can warm-cache) — no product-wall claim beyond the analyze
  phase itself.

## 4. Side findings (kept, not chased)

- `assess_image_quality` is **not deterministic across runs** at the
  detection margin (star counts 4 vs 5 on a borderline synthetic) — the
  GPU detect's accumulation order.  Pre-existing, outside this card's
  contract; the determinism pin covers structure + sample set only.
- `np.percentile(x, [q1, q2])` is **not** bit-identical to two single-q
  calls (the lerp path differs) — the JPG stretch's three statistics
  stay separate calls (a 2-sort consolidation was considered and
  rejected on this ground).

## 5. Queue

the tile loop 12.5 s (the engine core) · `read_tile` · NLM twin · micro
· services (the finish chain minus the solve ≈ 7 s).
