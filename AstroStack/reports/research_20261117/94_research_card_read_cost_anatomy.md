# Card 94 — the read cost anatomy; the handle-cache attempt REFUTED (S32)

Date: 2026-11-19 · Status: **measurement + refuted fix** (code net =
one contract pin + a comment; the cache is gone) · Lane: AP-21.

## 1. Anatomy of `read_tile`'s cost

A wrap-ALL-bindings probe (the S34 method) on the product engine:
**520 window reads, 27.97 thread-s (54 ms/call)** — the reads looked like
the engine's top cost.  Isolated, the same calls are fast (the raw
window path: **0.9-1.3 ms/call**; a full frame 21 ms).  Under
concurrency the per-call wall inflates: 1.3 ms serial -> 5.4 ms at 8
threads (mixed files) / 4.4 ms (same file) — the `open()` syscall is
GIL-held and 31 worker threads queue behind it.  The engine's 54 ms
thread-time per call is mostly that GIL WAIT, not I/O work.

## 2. The fix attempt and its refutation

Cache one open stream per file (keyed on path+size+mtime, LRU-bounded,
per-stream lock): every call becomes a seek+read (the read releases the
GIL).  **It works for reads — and breaks the atomic-write contract on
Windows.**  A held read handle denies DELETE access: `os.replace(tmp,
target)` (the S32 atomic-write standard) and astropy's
`overwrite=True` both fail with WinError 32.  The new staleness test
caught it on its first run (the rewrite could not even happen).  The
repo's `open_fits` is a concurrency SEMAPHORE, not a handle cache —
precisely because no writer-cooperation contract exists.

**Reverted.**  Per-call open is REQUIRED unless every writer learns to
invalidate (a `fits_io.invalidate_streams(path)` hook in the atomic
writers + a documented contract for raw writers) — a named follow-up,
not a drive-by: a missed writer would cause stale reads, a silent
correctness bug.

## 3. Where the real win lives (unchanged direction)

The safe lever is **fewer read CALLS**, not cheaper calls: the narrow
frame-major form (read + prep ONCE per frame, warp per tile) collapses
480 window opens into 20 full-frame reads — the roadmap's named form,
still queued behind the engine-core items.  Measured baseline for it:
the tile loop is 12.5 s of the 26.5 s engine wall.

## 4. Pins kept

`tests/test_fast_read_tile.py::test_window_reads_are_stale_safe_and_
thread_safe` — the READ contract: exact bytes, a rewritten file served
fresh (no stale caching — the S32 side of the contract), concurrent
readers of one file correct.  Valid with or without any future cache.

## 5. Queue

the narrow frame-major (read-once-per-frame) · NLM twin · micro ·
services (the finish chain minus the solve ≈ 7 s).
