# Card 86 — device warp for the star model (the product default) + card-85 correction

Date: 2026-11-19 · Status: **landed** (measured; one S27-remainder
documented, see s4) · Lane: AP-21.

## 1. The gate was conservatism, not a kernel limit

The tiled engine's device warp gate required
``registration_model == "translation"`` while the product default is the
STAR model (cards 52/66) — so the product engine warped on the CPU
two-remap chain (`per_frame_tile`) even under ``device=cuda``
(telemetry said so plainly: ``device_warp_active: false``).

The NVRTC kernel (`fused_warp_rgb`) consumes backward-affine rows
``[a0..a5, fdx, fdy]`` — matrix-generic.  What it genuinely needs is a
usable output->source map per frame: a star fit whose correction matrix
is not invertible leaves ``source_map = None``.  The gate now admits
``("translation", "star", "similarity")`` guarded by
``_all_source_maps_usable(jobs)`` (finite 2x3 map for every job); a
session that cannot provide maps stays on the host route (the documented
normal route — ineligible is not a failure).

## 2. Acceptance (S38: device stated — `device="cuda"`, 2x2 interleaved, 20 Helix LP frames)

| arm | wall (s) |
|---|---|
| device warp | 15.7 / 9.8 (11.4 with `virtual_dither=False`) |
| host warp | 39.0 / 43.4 (44.1 with `virtual_dither=False`) |

**Engine wall −69 % (41.2 -> 12.8 s).**  Pixels (device vs host,
dither-free to isolate the math): 24,883,200 px — **24,883,191 within
1e-3 ADU, 9 px above, 3 px above 0.5 ADU, max 7.9 ADU** at star cores
(fp32 sampling-position rounding at the steepest gradients).  Same-route
determinism: **0 px**.  This is the established "warp fallbacks are not
pixel-identical by contract" class — with a far tighter tail than the
old cv2-remap divergence (1260 ADU, card 75).  Pins
(`tests/test_device_warp_affine_gate.py`, 3): the map-completeness gate
and the acoeffs row convention (``source_map.reshape(6)`` == the host
map transform).

## 3. Card 85 correction (Red — the S39 lesson)

py-spy raw output is **thread-time at 100 samples/s per sampled thread**
(calibrated: a 5.0 s single-thread busy loop yields exactly 500
samples).  Card 85 converted samples with a 20 ms constant — every
absolute figure in card 85 is **2x too high**.  Corrected: the
before/after startup profiles are 2.79 -> 1.58 thread-seconds (the
**−43 % ratio stands**, the constants do not); the direct wall of the
same refusal path after the fix is 3.44 s including interpreter spawn.
Lesson S39: calibrate the profiler's sample rate before converting
samples to seconds, and remember thread-seconds > wall whenever the
profiled phase is multi-threaded.

## 4. S27-remainder FOUND on the star path (follow-up, own card)

The tile-geometry tripwire (S27, `max |Δ| = 0`) covers the
translation/synthetic configuration — the **star path is not
tile-invariant**: same frames, only `tile_mb` 64 -> 16: **46,723 px of
24.9 M differ, max 48.6 ADU**, on the HOST warp route — and the device
route shows the same disease and nearly the same pixel set (46,713 px),
so it is NOT the new gate.  Structure: differences scattered over 2800
rows / 2056 cols (not tile borders), tail class ~0.5-48 ADU = the
signature of **sigma-clip decision flips seeded by sub-ulp sampling
rounding**.  Hypothesis: for translation the local-coordinate map
evaluation cancels EXACTLY (`x + dx - (x_start + dx)`), for affine it
cannot (`m00*x + m01*y + m02 - source_x_start` rounds per window origin)
— so the sampling position differs by ~1e-4 px across tilings and
borderline outlier decisions flip.  C4 (tile size as a RAM knob) stays
gated on fixing this; the fix direction is a canonical (tile-invariant)
sample-position evaluation, or the frame-major fused domain where the
warp runs once per frame.

## 5. Residue

virtual dither semantics differ by route (device/fused apply VDITHER to
identity frames, the host per-frame path is deliberately dither-free —
`fits_stack.py` note) — measured negligible on this session (the
dither-free A/B shows the same 9-px tail) but worth one explicit policy
line someday.
