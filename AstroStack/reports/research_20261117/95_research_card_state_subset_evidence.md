# Card 95 — the finish artifact's self-check measures only its subset (9.11 -> 0.12 s)

Date: 2026-11-19 · Status: **landed** (bit-exact subset, measured) ·
Lane: AP-21 (product wall).

## 1. The waste

The pilot's end-of-chain self-check calls `measure_master_evidence` for
BOTH artifacts: the linear master (the FULL check — card 70's contract)
and the post-processed finish artifact (the **state-robust subset**
only: NaN majority, saturation majority, degenerate content).  The
measurement ran the full star-integrity + beauty pass for BOTH —
measured **9.11 s on the finish artifact** (the star detector explodes
on the stretched noise: thousands of candidates) to feed a verdict that
reads three cheap statistics.

## 2. The fix

`measure_master_evidence(..., state_only=True)` measures exactly the
subset's three facts and skips both detector passes.  The three fields
are **bit-identical** to the full pass's same fields — the nan-share
reuses the components' own expression (`1.0 - count / max(1, size)`,
from `beauty_metrics.robust_sky`), not an equivalent-looking one: the
first attempt used `np.mean(~isfinite(...))` and differed by one ULP on
the real linear master (caught by the pin's exact-equality assertion).

Pins (`tests/test_self_check_state_subset.py`, 3): the three fields
match the full pass EXACTLY; a degenerate all-zero artifact still
REFUSES under the subset (the card-67 catch that motivated the
finish-artifact check); empty evidence skips rather than refuses.

## 3. Measurement

| artifact | full | state_only |
|---|---|---|
| linear master (contract: full) | 3.38 s | 0.18 s |
| **finish artifact (contract: subset)** | **9.11 s** | **0.12 s (76x)** |

Product wall: one run lands inside the ±10 % noise band — the honest
claim is the measurement phase itself (9.11 -> 0.12 s on the artifact
that uses the subset).

## 4. Queue

the narrow frame-major (read+prep once per frame — the read-call GIL
cost, card 94) · `flatten_background_chroma` 3.1 s · NLM twin · micro ·
the remaining finish steps (local_bayes 5.1 s, guided 1.3, BE 1.1).
