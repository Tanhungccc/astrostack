# Card 82 — the GIL-free raw window reader (`read_tile` fast path)

Date: 2026-11-19 · Status: **landed** (0 px, measured) · Lane: AP-21 /
producer wall.

## 1. Why (py-spy, wall-level)

40 s engine capture (30 917 samples, `--format raw`): `read_tile` ~10 s
aggregate across 31 producer workers — and the workers BARELY overlap
(the workers sweep: 4 -> 31 workers changed the wall by 6 %).  The
astropy `.section` machinery is Python-heavy and GIL-bound, so each
window read blocked the pipeline glue.

## 2. The change

`fits_io._raw_window_meta` caches per-(path, size, mtime) the raw-read
metadata (data offset, BITPIX dtype, BZERO) computed with ONE astropy
open; every window afterwards is a raw seek+read + numpy conversion
(GIL-free during the I/O).  Supported subset: NAXIS==2, BSCALE==1, no
BLANK masking, plain integer/float BITPIX with the standard
pseudo-unsigned BZERO — anything else falls back to astropy (a
correctness branch, not a failure).  The astropy path stays as the LIVE
ORACLE: `tests/test_fast_read_tile.py` pins the fast path elementwise
against it across 6 header variants + NaN/Inf preservation + the three
fallback cases + a fast-path-taken marker.

## 3. Measurements (honest)

- end-to-end engine masters: **0 px** (interleaved 2x2, fast vs
  forced-old).
- engine wall: 45.6 / 44.9 s (fast) vs 46.3 / 45.9 s (old) — **~2 %**.
  The reader is NOT the wall bottleneck at this scale (card 55 §3: the
  page cache serves the 20-frame session; reads are cheap when they fit
  in RAM).
- where it matters: sessions of 50-800 frames whose bytes do NOT fit
  the page cache (the actual target case) — there the raw path removes
  both the per-call astropy open AND the GIL serialisation of I/O.

## 4. Remaining producer items (py-spy, aggregated)

the device cosmetic's NVRTC medians ~4 s · debayer ~3 s · registration's
host cosmetic in `read_green` ~2.7 s (same recipe — routable through the
same device twin, queued behind need) · the buffered combine ~5 s on the
consumer thread.  The engine's serial structure (generator consumed by
the combiner) is the next architectural item — the fused frame-major
domain (own card).
