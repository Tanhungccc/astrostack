# Card 108 — the analysis's 3.2 s import bill: real, but not removable by moving it

Date: 2026-11-22 · Status: **landed (the leak fixed, the win honestly
scoped)** · Lane: AP-21 (đòn 1: the analysis/startup).

## 1. The anatomy

`analyze` measures 5.69 s cold / 2.31 s warm — the 3.4 s gap is
FIRST-CALL IMPORTS, measured by module tracing (1198 new modules):
scipy 343, cupy+cupyx+cuda 295, astropy 169 (the coordinates/WCS
machinery), cv2 94.  The scorer alone (`assess_image_quality`) is 0.21 s
per frame — the analysis's real work is ~2.3 s.

The GPU stack's entry point: `integration/pipeline.py` imported
`gpu_available` / `StreamingStack` at MODULE level, so merely importing
`assess_image_quality` dragged ~300 cupy/cuda modules along.  Now lazy
(the card-85 pattern) with a subprocess tripwire in
`tests/test_startup_import_hygiene.py` (the S23 family: CPU-runnable,
fails if an eager import creeps back).

## 2. The honest finding: for the product the bill is paid anyway

A stack tracer shows the scorer still imports cupy during the analysis —
`assess_image_quality` -> `gpu_available()` -> `import cupy` (its own
legitimate GPU fast path).  And that import is NOT removable for a
product run, because the ENGINE needs cupy a few seconds later: moving
the import between phases changes nothing in the total.

So the analysis's cold overhead is the PROCESS'S ONE-TIME IMPORT BILL
(~2.8-3 s: the CLI's eager numpy/scipy/astropy/cv2/numba at 1.34 s plus
the cupy stack during the first GPU check), paid once per run wherever
it lands.  Measured confirmation: the analysis is 5.60 s cold / 2.39 s
warm after the fix — the module-level leak is gone (the tripwire
proves it), the product's wall is unchanged, and CPU-only runs,
analysis-only callers and the GUI DO save the ~1.5 s.

## 3. What this means for the queue (the real lever)

The bill shrinks only by IMPORTING FEWER MODULES, not by moving them:

1. the CLI's eager imports (numpy/scipy/astropy/cv2/numba = 1.34 s) —
   scipy (343 modules!) and cv2 (94) are the fat ones; which of them
   the CLI's own code path needs at import time is the question (the
   card-85 torch lesson: a path glob found the same thing for free);
2. the scorer's `gpu_available()` could answer without importing cupy
   (a device-presence probe) — real for CPU-only/analysis-only paths,
   zero for the product;
3. the astropy.coordinates chain (169 modules) enters through the WCS
   trust check — only some routes need it.

The warm analysis (2.31-2.39 s) is the real compute and stands.

## 4. Tests

`tests/test_startup_import_hygiene.py` (+1): importing
`assess_image_quality` must not import cupy/cupyx/cuda in a clean
interpreter.  Full suite 2050 passed / 0 failed.
