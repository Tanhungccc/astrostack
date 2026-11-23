# Card 120 — the engine read-back loaded the whole image for a SHAPE (2.1 s -> 62 ms)

Date: 2026-11-22 · Status: **landed** · Lane: the Chronos queue's
read-back 2.1 s.

## 1. The defect

`pilot.run._engine_facts(master)` — the step the pilot labels
"Reading engine provenance from the master header" — opened the master
with `memmap=False` and touched `hd[0].data.shape`: **the whole ~100 MB
image was materialised to learn its shape**, while the function only
ever wanted the HEADER cards (`STACKMTH`, `NORMALIZ`, `REGMETH`, ...).

## 2. The fix

`hd[0].shape` (astropy reads it from the header) + `memmap=True` — no
data is materialised.  Measured: **2.09 s -> 62 ms cold / 1 ms warm** on
the real master, the shape identical (`[3, 3840, 2160]`), the 13 fact
cards unchanged.

## 3. The class this belongs to

The same shape as cards 94/107 (the read cost is about WHAT is read, not
how) and 95 (a step whose purpose is metadata paying for pixels): a
metadata probe must never touch `data`.  The tripwire direction for the
future: any `hd[0].data` in a facts/audit path is a smell.

## 4. Queue

warm-site map 7.4 s (the structural levers: the AP-21 stream fold or a
skip-rule) · the engine reads 27 % (cache-conditional) · the other
services 6.4 s · the export context gap.

Full suite 2061 passed / 0 failed / 1 xfailed.
