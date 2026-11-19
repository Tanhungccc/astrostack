# Card 76 — D3 increment 1: the cosmetic device route (tiled producer)

Date: 2026-11-19 · Status: **landed** (bit-exact, measured) · Lane: AP-21
(Chronos / D3), after card 75 closed.

## 1. Measurement first — where the tiled producer's wall actually went

Wall-timer decomposition of `prepare_aligned_tile` (20-frame run,
`--combine sigma-clip --tile-mb 64`, engine wall 72.3 s):

| stage | cum | calls | note |
|---|---|---|---|
| `cosmetic_correction` | **236 s** | 500 | 0.47 s per 0.37-Mpx window — real sort-median compute |
| `read_tile` | 201 s | 540 | 0.37 s/call is THREAD CONTENTION, not I/O: open_fits is 1-2 ms warm (measured) — the earlier per-call attribution was semaphore/GIL queueing under 31 producer threads |
| warp (device) | 10 s | 480 | already fast |
| convert_pattern | ~0 | 500 | |

## 2. The lever: the sorting-network twin already exists and is pinned

`_cosmetic_mosaic_batch_device` (card 42: 190x per frame, one NVRTC
launch) has a complete parity chain PINNED bitwise:
kernel == reference twin == `cosmetic.cosmetic_correction`
(`tests/test_cosmetic_kernel_parity.py`), including the card-53 guards
(same-colour median/MAD floors, spike-isolation rho).  The tiled
per-frame route simply never used it — it ran the host recipe per window.

`_cosmetic_tile` now routes through the twin when the call is inside the
twin's pinned domain: no `site_map` (the AP-24 hook the twin lacks) and
no saturation masking; otherwise the host recipe runs unchanged.  A
device failure falls back to the host recipe LOUDLY (one named
stderr + `cosmetic_device_fallback` telemetry event per run, doctrine 5).
Kill switch: `ASTROSTACK_COSMETIC_DEVICE=0` (mirrors
`ASTROSTACK_WARP_DEVICE`).

## 3. Verification

- **Pixel gate: 0 px (bit-exact) end-to-end** — engine masters with the
  device route vs `ASTROSTACK_COSMETIC_DEVICE=0`, interleaved, 2 rounds.
- **Wall (interleaved, S33)**: device 62.1 / 52.3 s vs host 65.6 / 77.5 s
  — median 57.2 vs 71.6 s = **-20 % engine wall** (the saving varies with
  load because the cosmetic threads overlap other producer work).
- Route pins (CPU-runnable, S23): `tests/test_cosmetic_device_route.py`
  (5 tests — host path == reference verbatim; the twin's output passes
  through untouched; `site_map` and saturation mask force the host
  recipe; a device failure falls back loudly and only once).

## 4. What this leaves for D3

`read_tile`'s 201 s cum is contention, not bytes — the next lever is
either fewer calls (the stream pass, cards 55-56 C-items) or a GIL-free
raw-window reader; and the twin's transfer round-trip per window could
ride the warp's own upload (a fused prep-device chain — the fused
engine's domain, own card).  Both are queued behind the wall budget
check: engine is now ~52-62 s for 20 frames (2.6-3.1 s/frame).
