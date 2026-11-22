# Card 103 — the product phase map (the ledger refreshed)

Date: 2026-11-22 · Status: **measurement-only** · Lane: AP-21.

## 1. The current product wall

`cli process` on the real 20-frame Helix LP session (the one-command
door, 0 knobs, device=auto): **55.7 s / 54.5 s** — the 56.6 s ledger
figure (card 91) is still current after cards 95-102 (their wins are
inside the ±10 % run noise at this scale; the correctness work of card
101 is NOT wall-visible because the old solve was fast-and-wrong).

## 2. Where it goes (instrumented product run, 57.3 s)

| phase | wall |
|---|---|
| **`stack_fits` (the engine)** | **27.16 s** |
| `apply_services` | 19.21 s |
| — `run_auto_finish` (the finish chain) | 12.84 s |
| —— `solve_stack_wcs` (screen + gate + ordering) | 6.07 s |
| —— `save_jpg_preview` | **3.98 s** |
| —— `guided_finish_pass` | 1.36 s |
| —— `build_protect_mask` | 0.63 s |
| —— BE / neutralize / chroma / scnr | ~1 s |
| — the other services (palette, colour, deconv, deblend) | ~6.4 s |
| analysis + plan + startup + pilot overhead | ~11 s |

## 3. The two findings this map forces

**The engine's 27.16 s vs the A/B-scope core's ~8.9 s.**  Same frames,
same data: the product's `stack_fits` carries ~18 s that the tile-sweep
bench does not — screening, registration, the support gate, the CFA
gains, and (suspect #1) the FIRST-RUN NVRTC kernel compile in a fresh
process (one-shot products pay it every run unless the CuPy compile
cache is warm).  This gap is the single biggest unexplained number in
the ledger and gets its own anatomy card before any engine change.

**The export's context gap: 3.98 s in-product vs 1.48-1.62 s isolated.**
The same call, the same pixels: inside the product it costs 2.4 s more.
The likely class is the memory/thread context after the engine's
allocations (the f64 stretch allocates a 600 MB plane), not the export's
own math — the same lesson as card 55 §1 (a micro number is not a wall
number).  Measured again before acting.

## 4. Queue (revised by size)

1. **the engine anatomy (~18 s unexplained)** — the biggest lever left;
2. the other services (~6.4 s: palette, colour, deconv, deblend);
3. the analysis/plan/startup ~11 s (partly card 85/93 territory);
4. the finish chain's remainder (export context, guided 1.4 s, BE 1 s).
