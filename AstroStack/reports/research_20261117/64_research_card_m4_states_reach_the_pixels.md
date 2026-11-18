# Card 64 — M4: the decided states reach the pixels (quality gate + drizzle route)

Date: 2026-11-18 · Status: **implemented (§5)** · Roadmap: **AP-4 / M4**
(S31's closing act: after M3a–M3c made the audit honest, this makes the
remaining *decided-but-not-applied* states actually touch the image.)

## 1. The two pixel states that were still decided-only

After M3c the audit's `NOT APPLIED` set was `engine`, `drizzle_engine`,
`quality_threshold` (+ `colour`/`finish` until services ran).  Two of those
change the IMAGE and had no consumer anywhere:

* **`quality_threshold`** — the brain computes a per-session threshold from
  the SAME scorer scale (`integration.pipeline.assess_image_quality`), yet
  no executor dropped a frame by it: every frame reached the stack.
* **`drizzle_engine`** — `choose_drizzle_engine` decided v2 vs legacy and
  the CLI honoured it, but `pilot.run` always stacked through `stack_fits`
  (legacy drizzle): the plan could say `v2` beside a legacy master.

(`engine` stays NOT APPLIED on purpose: fused dispatch is GPU work in the
N-49a family — the audit keeps saying so.)

## 2. M4a — the quality gate (pilot.run)

Every frame is scored with the brain's scorer and dropped below the
threshold **before** the engine sees the list.  Rules, all tested:

* threshold ≤ 0 = keep everything (the decision `quality_threshold=0` is
  applied faithfully as a no-op);
* an unmeasurable score is **kept** and recorded (never silently dropped);
* all-drop raises loudly ("lower the threshold — nothing to stack");
* the gate record (`threshold / scored / kept / dropped[name, score]`) lands
  in `RunResult.quality_gate` and `plan.json`;
* `rejected_count` at every door now counts **gate drops + engine drops** —
  a rejected frame is rejected whoever dropped it.

One extra read per frame (the RAM path paid the same): AP-21's stream pass
can fold the scoring into an existing traversal later (Đ4 note).

## 3. M4b — the route dispatches

`stack_route(plan)`: `drizzle=True` + `drizzle_engine=v2` → the executor
calls **`stack_drizzle_v2`** (the same engine the CLI honours) instead of
`stack_fits`; `scale=2.0 / pixfrac=0.9` are the CLI's defaults (the plan has
no fields for them — the `--sigma` class of gap, card 57 §3); `output_mode
="rgb"` matches the pilot's master layout; `resume` is refused loudly on the
v2 route.  `equalize_cfa` rides along (unblocked the same week by AP-27).

## 4. Derivation honesty (the two-surface rule)

`EXECUTED_LABELS` derives from `to_stack_kwargs`; the pilot surface derives
the same way — perturb one field, watch `select_frames_by_quality` +
`stack_route` move.  The contract asserted: the pilot surface consumes
EXACTLY the shared labels (`drizzle` is both a kwarg and the route gate)
plus `PILOT_EXECUTED_LABELS = ("quality_threshold", "drizzle_engine")` — no
hidden consumer, none missing.

## 5. Results (2026-11-18)

* Gate e2e: a scored junk frame is dropped pre-engine, NFRAMES reflects it,
  audit records the drop and `applied=true` for `quality_threshold`.
* Route e2e: `drizzle_engine=v2` dispatches `stack_drizzle_v2` (monkeypatched
  dispatch probe) and the audit shows `route=drizzle_v2`, both labels applied.
* **Fixture lessons (recorded because they bit)**: fabricated test analyses
  (mean_quality 55–60) disagree with synthetic frames' real scores, and the
  brain's threshold rule (`quality*0.8`, literally marked "rule unsourced"
  in `build_plan`, AP-7) is aggressive on small-n synthetic sessions — it
  dropped 4 of 5 in the agent fixture.  Tests whose contract is *executor
  transparency* now pin `quality_threshold=0` ("keep all" is itself an
  applied decision); the gate tests pin the opposite.  S29's rule applied to
  test fixtures too: never trust an input you did not verify.
* Full suite **1886 passed / 6 skipped / 0 failed**.

## 6. Reproduce

```
py -3.13 -m pytest tests/test_pilot_run.py tests/test_pilot_plan.py   tests/test_agent_pilot_route.py tests/test_pilot_services.py -q
```
