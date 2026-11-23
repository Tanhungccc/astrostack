# Card 129 — the class-MAD floors ride the warm-flag pass (one device
# pass), and a correction to card 127's mechanism

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21.

## 1. What landed

`_screen_frames._one` no longer makes a separate serialised class-MAD
call: the warm-flag pass computes BOTH the flags and the whole-frame
floors in one device pass (`warm_excess_flags(..., class_mads=None,
class_mads_out=holder)` -> `_cosmetic_gpu` fills the holder from the
shared pure core `_class_mads_values`).  The standalone
`_class_mads_from` (with its card-105b device lock) stays for the
callers that only want the floors (`read_green`, the engine's per-frame
provider), and the CPU reference path uses the same core directly.

Parity (all pinned): the shared core is bit-identical host-vs-device
(card 105's contract, kept); the floors returned by the flag pass are
bit-identical to `_class_mads_from`; the flags are the "floors given"
flags; the product master is **0.000000 ADU / 0 px** against the
pre-card master.

## 2. Measured effect — modest, and honest about it

Isolated screening A/B (20 real frames, 31 workers, interleaved,
load-stamped):

| mode | rep0 | rep1 |
|---|---|---|
| card 127 (separate serialised floors call) | 9.38 s | 8.05 s |
| card 129 (floors inside the flag pass) | 8.11 s | 7.87 s |

~8 % faster, 2/2 reps — real but small: the separate call's lock was
already hidden behind the pool's overlap.  The product wall is inside
the machine's noise either way (58.12 s card 128 vs 63.4-66.3 s card
129 at loads 3-17: inconclusive).  The value of the fold is structural
(Chronos Đ4: one device pass per frame measures the frame ONCE; one
implementation of the floors; the lock off the screening path), not a
wall breakthrough.

## 3. Correction to card 127 §2 (S31: the audit must not lie)

Card 127 blamed the warm-flag bomb on `cosmetic_mads_out` being gated
on `register_grbg` "which the product does not set".  The product's
`engine_kwargs` say `register_grbg: true` (read from the plan sidecar):
the gate was OPEN and the floors WERE computed and passed.  What the
card-127 bisect proved is still true (class_mads=None is 4-8x slower
per call; the given path is fast) but it was not the product's trigger.

The product's pathology was the **unbounded full-frame device
concurrency**: 19 `_cosmetic_gpu` calls of a measured 1303 MB peak on
an 8 GB GPU -> OOM -> the DEBUG-level swallow -> 37x-mosaic CPU
fallback per thread (the 2026-11-23 RAM-full incident).  The operative
fix of card 127 is therefore the **machine-sized gates + the named
loud fallback** (which are what moved the wall 129.87 -> ~60 s), and
the folds (127's once-per-frame floors, 129's single device pass) are
the Chronos Đ4 cleanups around it.  Lesson S40's sibling: when a bisect
names a trigger, re-read what the PRODUCT actually passed before
writing the mechanism down (the plan sidecar is the truth for kwargs).

## 4. Where the wall stands

CLI wall (20-frame Helix LP, same day): 58.12 s (card 128) / 63.4-66.3 s
(card 129, loads 3-17) — the machine's noise floor is ±8 s, so the
ledger quote is "~60 s class".  Phase map: `stack_fits` ~30 s (combine
7.6 s inside), screening 17-18 s (in-product; the same screening runs
in 8 s isolated at 31 workers — see the open question below),
`apply_services` ~21 s (plate solve ~6 s, export 1.5-4 s, guided +
protect ~2 s), analysis + gate ~7 s.

Open (named, next): the in-product screening is 2x the isolated one
(17-18 s vs 8 s at the same 20 frames) — the candidate is the worker
count (`_cpu_worker_count` vs the plan's pin) or machine state; test
before believing either.
