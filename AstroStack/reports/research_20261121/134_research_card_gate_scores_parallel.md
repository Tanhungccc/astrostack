# Card 134 — the quality gate's own scoring goes parallel
# (3.96 -> 1.23 s); the phase map at ~42 s

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21.

## 1. The finding (the phase map after cards 132/133)

| stage | wall |
|---|---|
| CLI total | **42.25 s** |
| `stack_fits` | 17.75 s (screening 7.26 + combine 7.6 + registration 2.29 + setup) |
| `apply_services` | 14.20 s (solve 3.46, local_bayes ~4.5, export ~4, guided/BE/protect ~2) |
| `quality_gate_scores` | **3.96 s** |
| `analyze` | 2.27 s |
| startup/imports | ~1.8 s |

`quality_gate_scores` (card 106) reuses the analysis's scores for the
frames it sampled and scores the rest itself — **sequentially**: 10
frames x 0.40 s.  The analysis's own sample scores in parallel
(0.23 s/frame), so the gate was the only serial scorer left.

## 2. The fix

The frames the analysis did not sample are scored in a bounded pool
(`min(len(missing), ceil(cpus/2))`), same scorer, same bytes, same
order — only the executor changed.  The reuse contract is untouched:
the analysis's recorded scores are still used verbatim (the more
reproducible ones, card 106), and a scoring failure still yields
``None`` (the gate keeps unmeasurable frames).

Why not "have the analysis sample all 20 frames instead"?  Its sample
size also feeds the RECOMMENDATION's statistics — growing it would move
the plan (a pixel change); the gate's parallelism is value-neutral.

## 3. Pins and acceptance

`test_quality_gate_scores_parallel_matches_sequential` (a stubbed
deterministic scorer): each unsampled frame is scored exactly once and
each value lands in its own slot (order preserved); the failure path
stays ``None``.  Product `process` (20-frame Helix LP):

| | before | after |
|---|---|---|
| `quality_gate_scores` | 3.96 s | **1.23 s** |
| CLI wall | 43.61 s | **41.73 s** |
| master | — | **0.000000 ADU / 0 px** (the drop decision unchanged) |

Suite: 2099 passed / 0 failed.

## 4. The wall's honest shape now (~42 s for 20 frames)

engine 17.8 (screening 7.3, combine 7.6, registration 2.3, setup ~1),
services 14.2 (solve 3.5, local_bayes 4.5 [the AUDIT half — the
sigma-40 decimation is a USER decision, card 97], export ~4 [priced],
guided/BE/protect ~2), gate 1.2, analyze 2.3, startup ~1.8.

Remaining named items: the local_bayes decision (user), the export's
f32/LUT option (user, card 102), and the engine's combine (7.6 s, card
128's floor unless the reduce changes).  Wall ledger: 129.87 -> 58.12
-> 45.07 -> 43.77 -> 43.61 -> **41.73 s**.
