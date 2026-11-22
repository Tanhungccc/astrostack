# Card 105b — card 105 broke the product (GPU pool OOM): the S23/S24 lesson, replayed

Date: 2026-11-22 · Status: **bug found in my own card 105, fixed + pinned**
· Lane: AP-21.

## 1. What happened

The next product run after card 105 DIED at the stacking stage:

    Error: Out of memory allocating 8,294,400 bytes (allocated so far:
    534,341,632 bytes, limit set to: 536,870,912 bytes).

The 512 MB limit is the GPU pool budget; the 8.3 MB allocation is the
class-MAD path's finite copy.  Card 105's device path allocates ~65 MB
per call (the 33 MB mosaic + one class's intermediates) and the SCREENING
calls it once per frame from PARALLEL workers — the concurrent device
allocations exhausted the pool.  Ablated with the kill switch
(`ASTROSTACK_CLASSMAD_DEVICE=0`): the product completes ("Self-check:
OK").  Card 105's engine A/B never saw it: it ran `stack_fits` on the
bench files, whose concurrency/memory profile differs from the product's
screening.

**This is the S23/S24 lesson replayed against myself**: a device path
validated in isolation (even with a CPU-runnable pin and real-GPU
parity!) broke the product under the real worker concurrency.  The card
that fixed the GIL problem introduced a memory-budget problem one layer
up.

## 2. The fix

A module-level `threading.Lock` around the device path in
`_class_mads_from`: the peak device footprint is ONE call (~63 MB), and
the lock holder still releases the GIL while the device works, so the
host workers keep running (the win survives: the calls are 44 ms each,
20 frames ≈ 0.9 s serialised device work).  Intermediates are deleted
per class.  Verified: the product completes with the DEFAULT (device)
path — 60.2 s wall, "Self-check: OK".

## 3. The pins (the class of bug, not just the instance)

- `test_device_path_calls_are_serialised_under_concurrency` — CPU-
  runnable (S23): a recording stub proves the calls never overlap under
  6 threads (the lock is the contract);
- `test_concurrent_device_calls_do_not_oom_the_pool` — 8 concurrent
  real-GPU calls must all succeed (skips without CUDA; the serialization
  pin is the machine-independent one).

## 4. The rule this adds to the doctrine's working set

A device twin whose contract gates production output needs BOTH: the
CPU-runnable pin (S23, card 105 had it) AND a concurrency/memory check
against the REAL caller's parallelism (card 105 did not).  "The A/B
passed" is not "the product ran" — the acceptance door must be the
product command itself, at least once, on the default path.
