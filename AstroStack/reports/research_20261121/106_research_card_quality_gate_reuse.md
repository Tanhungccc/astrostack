# Card 106 — the quality gate reuses the brain's scores (5.29 -> 2.59 s)

Date: 2026-11-22 · Status: **landed** · Lane: AP-21 (đòn 1: the
analysis/startup window, ~11 s of the product).

## 1. The startup window, located exactly

The pilot's progress-callback timeline (a clean instrumented run, no
code changes — `run(..., progress_callback=...)`):

| phase | wall |
|---|---|
| Analyzing dataset | 5.28 s |
| Planning decisions | 0.20 s |
| **Quality gate** | **5.00 s** |
| Stacking + services | 42.25 s |
| Reading engine provenance | 2.09 s |

plus the ~1.3 s CLI import outside `run()`.  So the ~11 s overhead is
the analysis (5.3) + the quality gate (5.0) + the read-back (2.1).

## 2. The Đ4 violation inside the quality gate

The gate looped over ALL frames, read each one WHOLE
(`fits.getdata(memmap=False)`) and ran `assess_image_quality` on it —
while the brain's analysis had ALREADY scored its 10-frame sample with
the SAME scorer on the SAME bytes (`analysis["files"][i]["quality"]`).
One frame was being measured twice.

`quality_gate_scores(frames, analysis)` (extracted so the tests pin the
real code path) now reuses the recorded scores verbatim and reads+scores
only the frames the analysis did not sample.

**Measured on the exact function, interleaved x3: 5.29 s -> 2.59 s
(-51 %)** — the timeline's own first reading (5.00 -> 4.49) was machine
noise; the direct A/B is the number to quote (S38: stamp the
engagement — the reuse engages on 10 of 20 frames, verified by name).

## 3. The scores are NOT identical to a recompute — and that is the point

A fresh re-score differs from the recorded one on 1 of 20 frames
(8.925 vs 8.768, delta 0.157): `assess_image_quality` is
non-deterministic at the detection margin (card 93's side finding).  The
reuse is therefore MORE reproducible than the recompute — the recorded
score cannot wobble across runs — and the gate's keep/drop decisions are
unchanged at the threshold.  Pinned:
`tests/test_pilot_run.py` (2) — the reuse (only unsampled frames are
scored) and the no-analysis fallback (every frame scored).

## 4. Queue (the startup window's remainder)

- the warm-site map (AP-24) reads EVERY frame a second time (its own
  comment names the Đ4 fold) — the same class of fold as this card;
- the gate's remaining 10 reads could use the card-82 fast reader;
- the analysis (4.7-5.3 s) — card 93 already parallelised its quality
  waves; its header phase and the scoring itself are the next pieces;
- the engine provenance read-back (2.09 s).
