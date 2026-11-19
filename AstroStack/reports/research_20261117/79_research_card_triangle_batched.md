# Card 79 — batched triangle-candidate check (plate solve 3.1x)

Date: 2026-11-19 · Status: **landed** (bit-exact, measured) · Lane: AP-21
/ finish-chain wall.

## 1. Profile first (and the catalogue was a red herring)

`solve_stack_wcs` measured 23.7 s per finish run.  The suspect was the
catalogue side (C(600,3) = 35.8 M signatures) — but the cache's <12-mag
catalogue holds only **66 rows**, and the solve time was flat in N.
cProfile named the real cost: **6,026,582 `np.max` calls** (plus 12 M
`abs`, 6 M `max`) — the grid-hash probe's per-candidate check ran
`np.abs`/`np.max` on 2-element arrays.  ~34 k image triangles x ~115
bin candidates = ~3.9 M candidate checks x ~3 tiny numpy calls = ~20 s
of the 22 s solve.

## 2. The fix: one vectorised pass per image triangle

The candidate errors are computed in a single (Nc, 2) numpy expression
instead of per-candidate calls.  Same fp64 ops, same order (elementwise
ops are per-element independent; `np.max` over 2 columns is exact) and
the same append order (bin-probe order preserved) — so the stable sort
and the downstream verification are untouched.  **Bit-identical** errors
pinned by `test_batched_candidate_error_matches_the_reference_formula`
(the old formula kept live in the test).

## 3. Measurements

- `solve_stack_wcs` on the real 3840x2160 master: **23.7 s -> 7.6 s
  (3.1x)**; same solution (rms 0.104", 4 matches — the reference test
  suite for the matcher, dispatcher and the two route pins: 15 passed).
- end-to-end `process` wall is within run noise (124.6-130.9 s across
  runs) — the component win is the honest number (S33: interleaved A/B
  or component-level for anything under the noise floor).

## 4. Remaining in the solve (7.6 s)

The candidate verification (`candidates[:200]` x 6 permutations x
affine fit + (60, 66) nearest-neighbour norms) plus the one-time
`detect_stars` (~0.75 s) — queued if the chain budget needs it.
