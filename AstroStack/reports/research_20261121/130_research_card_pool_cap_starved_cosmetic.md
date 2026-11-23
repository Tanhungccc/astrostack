# Card 130 — the screening gap was the import-time 512 MiB pool cap
# (root cause proven, fixed: the gate lifts the cap)

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21.

## 1. The mystery (named in card 129)

The same `_screen_frames` call cost **17-18 s in-product** and **7.7-8.3 s
isolated** (same 20 frames, same workers — 24 — same outputs; four
product runs and four isolated runs agreed, so not machine state).

## 2. How it was found (the route counter)

A wrapper counting `_cosmetic_gpu` vs `_cosmetic_cpu_reference` per
context, plus a py-spy raw profile:

| context | gpu_ok | gpu_err | cpu fallback | screening wall |
|---|---|---|---|---|
| product | 0 | **19** | **19** | 16.97 s |
| isolated | 20 | 0 | 0 | 8.05 s |

Every in-product flag call failed with

`OutOfMemoryError: Out of memory allocating 265,420,800 bytes
(allocated so far: 489,661,440 bytes, **limit set to: 536,870,912**)`

— the **CuPy pool cap**, not the VRAM (7.8 GB free at the time).  The
cap comes from `gpu/__init__.py:324`: the import-time default
(`estimate_memory_cap_bytes(256, total)` = exactly 512 MiB) is applied
when the lazy GPU init runs before any backend re-tune.  `stack_fits`
creates its `CudaBackend` (which re-tunes the cap to free VRAM) only in
the SETUP phase — AFTER the screening — so the screening ran under the
import cap.  One full-frame cosmetic call needs ~1303 MB (measured,
card 127: 39x the mosaic) -> OOM at 512 MB on every call -> the named
CPU fallback ran every frame (the notice WAS printing; the run's
`--quiet` output had hidden it from earlier greps).

Note the code already knew this disease: `registration_gpu.
_raise_pool_cap_if_small`'s docstring says "the ~512 MiB default cap
makes the GPU fast path OOM and silently fall back to CPU" — the
registration path lifts the cap, the cosmetic path did not.

## 3. The fix

`_fullframe_cosmetic_gates` (the card-127 gate) now also sizes the
**budget**, not just the concurrency: it lifts the pool cap to hold ALL
its device slots (`slots x 39x-mosaic x 1.1` headroom), LIFTS only
(never shrinks a caller-set larger cap — registration_gpu's rule) and
never above `0.9 x free VRAM` (the 2026-11-23 user directive: never
overflow RAM/VRAM).  If the effective cap cannot hold a slot, the slot
count drops to 0 and the device route is never attempted.  One place
decides "can this machine run the device route" — the gate.

Pins (`tests/test_cosmetic_fullframe_gates.py`, CPU-runnable stub):
the lift grows the cap to one-call + 10 %, never shrinks, and is
bounded by 0.9 x free VRAM.

## 4. Acceptance (product `process`, 20-frame Helix LP)

| | before | after |
|---|---|---|
| flag route | gpu_ok=0 / cpu=19 | **gpu_ok=19 / cpu=0** |
| CLI wall (same harness) | 54.4-56.3 s | **45.07 s** |
| master parity | — | **0.000000 ADU / 0 px** (both vs the CPU-fallback master and vs card 129's) |

Wall ledger over the Chronos stretch (20-frame product, same field):
129.87 s (pre-127) -> 58.12 s (cards 127+128) -> **45.07 s** (card 130).
Suite: 2090 passed / 0 failed.

Interesting side result: the GPU and CPU cosmetic routes produce an
identical master on this data (the docstring warns their float rounding
can differ; the warm-site map's 75 %-recurrence rule absorbs any
single-frame mask flip — measured 0 px, not assumed).

## 5. Where the wall goes now

~45 s for 20 frames: `stack_fits` ~20-21 s (combine 7.6 s inside),
screening ~8 s (now matching the isolated number — the gap is CLOSED),
`apply_services` ~17-21 s (plate solve ~6 s, export 1.5-4 s, guided +
protect ~2 s), analysis + gate ~7 s.  Next structural item: the finish
chain (`apply_services`) and the engine's remaining pre-combine work.
