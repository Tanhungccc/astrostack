# Card 87 — sigma-clip combiner inner loop: −38 % thread-time, bit-exact

Date: 2026-11-19 · Status: **landed** (bit-exact pinned, measured) ·
Lane: AP-21.

## 1. What the wall profile said

Post-card-86 product profile (py-spy raw, 10 ms/sample calibrated): the
buffered sigma-clip mirror `_SigmaClipRejectionTileCombiner.run` owned
**25.2 thread-s of 94.8 (26.6 %)** — the top production self cost with
`read_tile` second (19.1 ts / 20.2 %).  The combiner sits on the
consumer's serial critical path, so its cost is wall almost 1:1.

Three sins in the inner loop (per frame, per iteration):
1. `values = frame.astype(np.float64, copy=False)` + `values * values` —
   TWO full-frame float64 temporaries allocated per frame per iteration
   (the astype+square line was the single largest self cost);
2. the clip bounds (`can_clip`, `lower`, `upper`) were rebuilt for EVERY
   frame although they are per-ITERATION invariants (they depend only on
   center/spread) — 20x redundant full-plane work;
3. all of it fed `where=`-masked adds.

## 2. The rewrite (bit-exact by construction)

- one reusable `values64` buffer (`np.copyto` = exact f32->f64) serving
  both the total add and the in-place square;
- the clip bounds hoisted out of the frame loop;
- the accumulations keep the SAME per-frame float64 order on the SAME
  values — every step is the identical operation, so the result is
  bit-exact (pinned, not hoped): `tests/test_sigma_clip_route.py`'s
  buffered-mirror-vs-streaming oracle passes unchanged (9 tests with the
  rejection-parity suite).

## 3. Measurement

- combiner self time: **25.2 -> 15.6 thread-s (−38 %)** in the same
  profile methodology;
- product wall (20 Helix LP frames, `process`): **74.2 -> 60.0 s**;
  pilot engine phase: **36.2 -> 23.8 s**.  The combiner is serial, so the
  thread-time cut lands on wall almost fully.

Wall ledger (20-frame product, all device="cuda" since card 83's S38
rule): 324-544 s (11-16/11 era) -> 125 s -> 89.7 s -> 74.2 s -> **60.0 s**;
engine phase 121 s -> 43 s -> **23.8 s**.

## 4. Residue (the queue stays)

`read_tile` 20.2 % (the reads are now the top self cost) · the S27-remainder
(star-path tile-invariance, card 86 §4) · services ~20 s · analyze 3.4 s ·
the frame-major fused architecture (own card).
