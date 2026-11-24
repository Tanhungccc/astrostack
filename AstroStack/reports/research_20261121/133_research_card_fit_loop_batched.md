# Card 133 — the field screen's fit loop: 2.4 -> 1.26 s (batched,
# bit-exact incl. the early-exit semantics)

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21.

## 1. What was left of the screen (card 131's tail)

Per cache field (106 fields): the vectorised signatures (1.3 ms), the
seed distances/top-5 (~5 ms), and the per-candidate identity-consistent
fit loop — the old code ran up to 175 similarity fits + (12,30) hit
counts as separate Python-level numpy calls.

## 2. The fix: `_identity_hit_counts` (batched over the candidates)

All of a field's (seed, catalogue-triangle) candidates go through ONE
vectorised expression: the 3-point means are the same in-order
reductions, the fit sum is the same flat 6-element reduction, the
complex dot is written as the same left-to-right sum of 3 products,
hypot/compare are element-wise and min/integer-sum are
order-independent.  Degenerate candidates (denom <= 0, non-finite or
zero rot_scale, w_abs <= 0) return 0 — exactly what the old `continue`
left `best` unchanged with.

**The early exit is preserved exactly**: the historical scan
(`best = max(best, hits)` with the `best >= 7` early return) runs over
the batched counts in the SAME visit order, so the returned score is
the same integer the scalar loop produced (the early exit can shorten
the score at 7 — a batched max would not, so the scan is not optional).

## 3. Parity pins (the oracles live in the test)

- `test_identity_hit_counts_match_the_scalar_fit`: 40 candidates
  including degenerate ones, array-equal counts;
- the pre-131 `_field_screen_score` oracle: identical scores on the
  true-field, wrong-field, tolerance-sweep and degenerate fixtures
  (cards 131's pins, still green);
- the solve-quality-gate and plate-matcher suites green.

## 4. Result (product `process`, 20-frame Helix LP)

| | before | after |
|---|---|---|
| `solve_stack_wcs` | 5.34 s | **3.46 s** (-35 %) |
| the field screen | 2.41 s | **1.26 s** (-48 %) |
| the fit batch | ~1.7 s (scalar loop) | **0.053 s** (0.5 ms/field) |
| `apply_services` | 19.3 s | **14.1 s** |
| master | — | **0.000000 ADU / 0 px** |

Suite: 2098 passed / 0 failed.

## 5. The queue's honest tail now

The plate solve is down to 3.46 s (screen 1.26 + the real match ~2 s +
the CSV reads); the remaining named items are:
- `denoise_local_bayes` 4.5-5.5 s — the AUDIT half
  (`measure_noise_ratio` + `_pinned_fwhm_ratio`): the sigma-40
  decimation that would cut it is a **user decision** (card 97);
- `save_jpg_preview` x2 = ~4 s (priced, card 126);
- engine pre-combine ~1.3 s (priced, card 131 §1).

Wall ledger over the Chronos stretch: 129.87 -> 58.12 -> 45.07 ->
43.77 -> **43.61 s** (20-frame product; the machine's noise floor is
several seconds, so the ledger quote is "~44 s class").
