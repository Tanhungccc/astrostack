# Card 105 — the class-MAD floors on the device: GIL-free, bit-identical

Date: 2026-11-22 · Status: **landed** · Lane: AP-21 (card 104's target
#1: the class-MAD statistics, 25 % of the engine's thread time).

## 1. Why the medians were wall, not just thread-time

The cosmetic class floors cost 8 median partitions per frame (4 class
medians + 4 class MADs, 2.07 M samples each).  Micro-calibrated: 0.14 s
of CPU per frame, ~2.8 s over a 20-frame run — and **`np.median` is
GIL-HELD** (measured: two host threads running it serialise, 0.27 +
0.29 s wall for 0.29 s of work).  The engine's parallel screening
therefore paid those 2.8 s SERIALLY: the largest serialised statistic
in the engine.

## 2. The fix

`_class_mads_from(values, *, cp=None)` — a device path through a
cupy-like module, used by the per-frame provider in the screening.
The median VALUE is algorithm-independent (the true order statistic;
the even-count case averages the same two middle values), so the device
path is **bit-identical** to the host path — pinned on real mosaics and
NaN/inf cases.  And the device work releases the GIL: the medians stop
blocking the engine's other workers.

Why this shape:

- **the host reference path is never removed** (doctrine #10): kill
  switch `ASTROSTACK_CLASSMAD_DEVICE=0` forces it, and a cupy import or
  driver failure falls back to it silently-but-named (the env is the
  name);
- **S23 (the device-twin rule)**: the contract gates production pixels
  (the floors gate cosmetic repair), so the device CODE PATH has a
  CPU-runnable pin — `_NumpyStubCp` (numpy standing in for cupy)
  exercises the slicing, the finite filter, the formula and the dtype
  without a GPU.  The real-GPU parity test can skip; the stub cannot.

## 3. Measured

Micro: one frame's 4-class block 210 ms host -> 44 ms device (4.8x);
two concurrent threads 246 ms -> 77 ms (the GIL release).  Engine A/B
(the kill switch as the B arm, interleaved x3): medians **7.07 s host
vs 6.48 s device** (steady-state pairs 7.07/6.82 vs 6.48/5.53; the
first device run carries the GPU warmup, 16.76 s — the cold-context
class).  Pixels bit-identical: the class floors are pinned equal, and
the suite's cosmetic pins (S27 invariance, star protection) are green
unmodified.

## 4. Tests

`tests/test_cosmetic_class_mads.py` (+3): the stub-cp device-path pin
(CPU-runnable, S23) · the real-GPU median parity (bit-identical, skips
without CUDA) · the kill switch returns None.  Full suite 2045 passed /
0 failed.
