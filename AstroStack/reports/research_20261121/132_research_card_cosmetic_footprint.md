# Card 132 — the cosmetic footprint: 39x/37x -> 28x the mosaic (more
# device slots), and the "never shrink" rule must treat 0 as infinity

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21.

## 1. The footprint (measured before/after)

One full-frame cosmetic call on a 3840x2160 mosaic (33.2 MB):

| route | before | after |
|---|---|---|
| device (`_cosmetic_gpu`) | 1303 MB = 39x | **938 MB = 28.3x** |
| CPU reference | 1218 MB RSS = 37x | **926 MB traced = 27.9x** |

Two allocations were pure waste:

1. the parity-class floor plane was built through ``mgrid[0:h, 0:w]`` —
   an int64 index PAIR of 132 MB at 4K to look up four (2,2) values;
   it is now 4 strided fills (same values);
2. the same-colour MAD built ``|neigh - same_median|`` as a second
   (8,H,W) stack (265 MB); ``same_max`` is now taken FIRST and the
   deviation is computed IN PLACE in the neighbour stack (same
   element-wise values — bit-exact).

The gate constants (`_FULLFRAME_DEVICE_X`/`_FULLFRAME_CPU_X`) are the
MEASURED footprints (doctrine #9): 28.5x both, from 39x/37x.

## 2. Why the footprint is the lever

The card-127 gate sizes its concurrency FROM the footprint
(`0.5 x free VRAM / call`): the device slots go 2 -> **4** on this box,
and the card-130 pool-cap lift scales with them.  Product wall 45.07 ->
**43.77 s** (modest — the screening is now 4-way parallel instead of 2);
master **0.000000 ADU / 0 px** against three pre-card masters.

The machine-fit directive benefits directly: a frame twice as large
costs 4x the working set, so the measured multiplier is what decides
whether a given machine runs the device route at all.

## 3. The bug the test suite caught (and what it teaches)

`_lift_pool_cap_mb` implemented "never shrinks a caller-set larger cap"
as `if current < wanted: set_limit(...)`.  With an UNLIMITED pool
(`get_limit() == 0`) that "lifts" the cap to 251 MB — a SHRINK from
infinity.  The star-protection GPU twin then died with
`cupy/thrust.sort: MemoryError: bad allocation` — but only when run
after the gate tests (test-order dependent), which is exactly the kind
of failure a single-test run hides.

Fixed: `current == 0` means unlimited and is left alone; the pin now
covers the unlimited case explicitly.  Rule going forward: in any
"never shrink / only raise" budget rule, **0 (or None) means infinity,
not zero** — the comparison must special-case it.

## 4. Where the wall stands (20-frame product, same day)

~43.8 s: engine ~20 s (screening ~6-8 s, combine 7.6 s, registration
3.6 s, setup 1.3 s), services ~17-19 s (plate solve 5.3 s, local_bayes
4.5-5.5 s [the audit half — sigma-40 decimation is a USER decision,
card 97], export 2x2 s [priced], guided/BE/protect ~3.5 s), analysis +
gate ~7 s.  Named next: the field screen's fit loop (~2.4 s).
