# Card 91 — plate matcher: no millions of candidate tuples (solve 5.24 -> 1.64 s)

Date: 2026-11-19 · Status: **landed** (selection contract pinned,
measured) · Lane: AP-21 (services wall).

## 1. Where the guided-finish solve went

`run_auto_finish` owns 13.2 s of the services wall and
`solve_stack_wcs` (the offline Gaia plate solve) is **5.36 s** of it.
Instrumented decomposition at the real defaults
(`triangle_tolerance=0.04`, `residual_tolerance_arcsec=12`,
`catalog_limit=min(len, 600)`): the triangle enumerations are 0.04 s,
the grid-hash build 0.02 s, the bin probe 0.07 s — but the matcher
ACCEPTED ~3.9 M candidate pairs at the real tolerance and materialised
**millions of Python candidate tuples** (error + two numpy/tuple refs
each), only to stable-sort them and truncate to **200** for the verify
stage.  Card 79 batched the per-candidate CHECK; the tuple churn below
it was untouched.

## 2. The fix

`_grid_hash_candidates` (extracted pure): accepted matches collect as
flat arrays per image triangle; ONE lexsort selects the top 200; the
verify tuples are built for those 200 only.

**Selection contract preserved exactly** — same errors (same fp64 ops on
the same values), same insertion order (the flatten keeps ii-major,
bin-probe order), ties broken by insertion order in both constructions;
`tests/test_plate_matcher_selection.py` pins the new selection against
the VERBATIM pre-card-91 construction (including the >200 truncation
case with deliberate exact-error ties).  The returned solution is
unchanged: `rms_arcsec` bit-identical on the acceptance master
(3.227603141465932 before and after).

## 3. Measurement (S38 discipline)

- in-process solve (same call, same data): **5.24 -> 1.64 s (3.2x)**;
- the whole solve script's py-spy total: 6.42 -> 3.48 thread-s (−46 %);
- **product wall (20-frame `process`): 61.0 -> 56.6 s** — the solve is
  on the services critical path, so the win lands on wall almost fully.

## 4. Debugging notes kept

- my first two replications of the matcher disagreed with the program
  (wrong guessed constants -> a degenerate `best=None`; a tuple-count
  mismatch vs the real 3.9 M) — the card-73 lesson again: **copy the
  contract, or instrument the real call; a hand-replication of hot code
  is a new program**.  The final numbers come from the real call site.
- py-spy line attribution was RIGHT here (the match-loop lines), the
  opposite of the card-73 misattribution cases — attribution is a hint,
  the wall-timer probe is the arbiter.

## 5. Queue

engine tile stream (14.4 s) — the frame-major architecture (own card) ·
`read_tile` · NLM twin · micro items.
