# Card 131 — the plate solve's field screen: 5.0 -> 2.4 s (vectorised,
# bit-exact) + the services/anatomy map

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21 (the
`apply_services` item).

## 1. Services anatomy (measured, 20-frame product)

| step | wall |
|---|---|
| `apply_services` | 19.3-24.8 s |
| — `solve_stack_wcs` (plate solve) | **5.3-8.9 s** |
| — `denoise_local_bayes` (the plan's denoise service) | 4.5-5.5 s |
| — `save_jpg_preview` x2 (master + finish) | 3.9-4.0 s |
| — `guided_finish_pass` | 1.6 s |
| — BE + neutralize + SCNR + flatten | 3.5 s |
| — `build_protect_mask` + catalog WB | 1.1 s |

And the engine's pre-combine is **priced at ~1.3 s** (`stack_fits` 20-21 s
minus screening 8 s minus registration 3.6 s minus combine 7.6 s) — the
"buffer/statistics preparation before the combine" item the queue named
is small; the combine and the screening were cards 128/130.

## 2. Where the plate solve's time went (the route-counter style split)

`_field_screen_score` runs once per Gaia cache field — **106 fields** —
and cost 35-47 ms each (3.7-5.0 s total).  One call split:

| part | per field |
|---|---|
| `_triangle_signatures(cat)` (4060 triangles) | **11.6 ms** |
| the 35-seed distance + stable top-5 | 8.9 ms |
| the identity-consistent fit loop (<=175 candidates) | 8.4 ms |

The signatures were a **Python triple loop with a `np.hypot` per side**
(3 ufunc calls per triangle = 12 000 Python-level calls per field).

## 3. The fix (card 131)

1. `_triangle_signatures` vectorised: one pairwise-distance ufunc pass +
   indexed side sorting.  The per-triangle values are the SAME
   `np.hypot`/sort/divide on the same inputs in the same (i,j,k)
   lexicographic row order -> bit-identical, pinned against the old loop
   (the oracle lives in `tests/test_field_screen_vectorized.py`, the
   doctrine-#7 pattern).  11.6 ms -> 1.3 ms per field (5.7x).
2. `_field_screen_score`'s seed distances and top-5 hoisted into one
   array expression (`(seed, triangle)` distance matrix + one stable
   argsort along the rows) — the same per-row stable order the per-seed
   calls produced; the fit loop is untouched.

## 4. Result (product `process`, 20-frame Helix LP)

| | before | after |
|---|---|---|
| `solve_stack_wcs` | 8.88 s | **5.34 s** (-40 %) |
| the field screen | 5.00 s | **2.41 s** (-52 %) |
| `_triangle_signatures` | 1.58 s (212 calls) | **0.276 s** (5.7x) |
| master | — | **0.000000 ADU / 0 px** (vs both pre-card masters) |

Suite: 2096 passed / 0 failed (6 new oracle pins).

## 5. Named remainder (the queue's honest tail)

- the screen's fit loop: 22.7 ms/field x 106 = ~2.4 s — the next
  vectorisation candidate (the similarity fit + hit count per candidate);
  the top-5 candidate cap is card 101's measured fix and stays;
- `denoise_local_bayes` 4.5-5.5 s: the AUDIT half (`measure_noise_ratio`
  + `_pinned_fwhm_ratio`, card 97) — the sigma-40 decimation that would
  cut it is a **user decision** (card 97 precedent: metric-definition
  changes are named, not made silently);
- `save_jpg_preview` x2 = 3.9-4.0 s (card 126: 1.5-1.6 s each in
  isolation; priced);
- engine pre-combine ~1.3 s (priced, §1).
