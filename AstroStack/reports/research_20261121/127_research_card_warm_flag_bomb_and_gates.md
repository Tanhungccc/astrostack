# Card 127 — the warm-flag pass was the wall AND the RAM bomb (fixed)

Date: 2026-11-23 · Status: **landed** (`2??????` · tests 2069 passed) ·
Lane: Chronos / AP-21.  Started as the read-map fold, ended as the
product's biggest remaining wall item AND the machine's RAM incident.

## 1. The read map (what the fold question measured)

Every engine read tagged by callsite on the 20-frame product run
(`.zzscratch/probe_read_map_20261122.py`): **3.01 frame-equivalents per
frame** = screening `_one` 1.00 + registration `read_green` 1.00 + the
stack's band reads 1.02 (the `_COSMETIC_HALO` overhead of card 61).  The
screening read and the registration read are the SAME bytes (both
`read_tile(path, 0, height)`), so the fold is "share the array".

**Fold verdict: priced and closed.**  A bounded memo (256 MB = 7 frames
of 33.2 MB) folds 3-4 of the 20 registration reads and moves the wall by
nothing measurable (off 76.8/81.9 s vs on 85.9/84.9 s at cpuload 10-21 —
inside the machine's noise); the unbounded memo that folds all 19 needs
664 MB and was rejected on the standing RAM directive (user, 2026-11-23:
no RAM overflow).  Registration reads are I/O-overlapped; they are not
the wall.

## 2. The bomb the probe tripped over

While measuring the read map, the stage probe showed
`warm_excess_flags` at **1066 s of thread time over 19 frames** (56 s per
call) inside the screening pass — the isolated cost of that call is
**0.44 s** (card 118 measured the same 333 ms/frame).  Bisect on 8 real
frames (`_screen_frames`, Helix LP):

| config | wall | per frame |
|---|---|---|
| warm flags off, 31 threads | 0.51 s | 0.06 s |
| warm flags on, class_mads GIVEN, 31 threads | 4.02 s | 0.50 s |
| warm flags on, class_mads=None, 1 thread | 30.76 s | 3.85 s |
| warm flags on, class_mads=None, 4 threads | 264.72 s | 33.09 s |
| warm flags on, class_mads=None, 31 threads | 168.43 s | 21.05 s |

**The mechanism** (all measured):

1. the screening collects `warm_flags_out` (card 122) but the call site
   gated `cosmetic_mads_out` on `register_grbg`, which the product does
   not set -> `warm_excess_flags(data, class_mads=None)`;
2. `cosmetic_correction` then re-derives the class floors internally and
   the full-frame device route (`_cosmetic_gpu`) OOMs under the pool's
   concurrency (19 calls x 1303 MB measured device peak on an 8 GB GPU);
3. the exception is swallowed at DEBUG level ("GPU cosmetic failed;
   falling back to CPU") — doctrine #5 violated in the one place it
   matters most — and the CPU reference allocates its same-colour
   neighbour stack per call: **1218 MB RSS delta at a 33.2 MB mosaic
   (37x)**, 31 threads wide;
4. 19 x 37x mosaic with no gate = the 2026-11-23 RAM-full incident
   (15.3/15.3 GB, committed 42 GB) and 21-33 s per frame.

## 3. The fix (three parts, all pinned)

**(a) The class-MAD fold** — `_screen_frames._one` computes the
whole-frame floors whenever EITHER `cosmetic_mads_out` or
`warm_flags_out` needs them, and the call site stops gating the output
on `register_grbg` (the engine's per-frame provider now serves the
screening's values instead of re-reading every frame — Chronos Đ4 at
the statistics level).  Values are unchanged on both sides: the flag
masks with `class_mads=` and `class_mads=None` are bit-identical
(`diff_px=0` on 3 real frames, pinned), and the floors themselves are
the same whole-frame recipe card 105 pinned device-vs-host.

**(b) Machine-sized concurrency gates** (user directive: "fallback CPU
và GPU hợp lí, vừa đủ từng loại máy, không tràn RAM hay VRAM"):

- footprints measured on a 3840x2160 mosaic (33.2 MB): device route
  peaks at **39x the mosaic** (1303 MB: v + padded + the (8,H,W)
  same-colour stack and its median transients + the (4,H,W) cross stack
  + mgrid indices); CPU reference at **37x** (1218 MB RSS delta);
- `_fullframe_cosmetic_gates(frame_bytes)` sizes slots = **half of the
  free memory of that kind / the route's per-call footprint**, clamped
  `[1, 8]` (device 0 allowed): this box (6.5 GB free VRAM, 4K frames)
  gets 2 device slots and up to 8 CPU slots; a box whose free VRAM
  cannot hold ONE call gets `device_sem = None` and the device route is
  **never attempted** (no cupy import, no OOM surface); a small-RAM box
  gets 1 CPU slot (the work runs, serialised);
- free-memory probes: `device._free_vram_mb` (card 110, NVML) and
  `device._free_ram_mb` (psutil) — both already existed.

**(c) The fallback is NAMED and loud** — `_cosmetic_fallback_notice`
prints once per distinct reason to stderr + logs at WARNING + records
every occurrence in `FALLBACK_NOTICES` (S25's FINCHAIN recipe).  The
DEBUG-level swallow is gone.

## 4. Acceptance (product `process`, 20-frame Helix LP, same machine day)

| | before | after |
|---|---|---|
| CLI wall | 129.87 s (118-130 s over 3 runs) | **70.71 / 62.89 s** |
| `screen_frames` | 62.03 s | 18.72 / 15.05 s |
| `stack_fits` | 93.10 s | 43.26 / 35.56 s |
| `warm_excess_flags` thread-sum | 1066 s | 183 s |
| master vs pre-fix master | — | **0.000000 ADU, 0 px** (both references) |

The master is bit-identical to the pre-fix runs — this card bought
time, not pixels (and removed a RAM bomb).

## 5. Tests (`tests/test_cosmetic_fullframe_gates.py`, 8 pins, CPU-runnable)

- gate sizing per machine (big box -> 8/8 clamped; tiny-RAM box -> 1 CPU
  slot; no GPU -> device route never CALLED);
- named loud fallback: the reason reaches the log and `FALLBACK_NOTICES`
  counts every occurrence while the message prints once; the CPU result
  is bit-exact against `_cosmetic_cpu_reference`;
- the RAM bound directly: 6 threads against a 2-slot gate never exceed 2
  concurrent full-frame calls;
- the fold: `class_mads` given vs None -> identical masks; the screening
  computes the floors **once** per kept frame for both outputs, and a
  flags-only pass still gets whole-frame floors (the regression pin: the
  internal recompute would double the call count).

The GPU/CPU split in `cosmetic_correction` was restructured into
`_cosmetic_cpu_reference` (moved verbatim) + a gated dispatcher — the
existing cosmetic suites (star protection, kernel parity, class mads,
warm repeat map) pass unchanged.

## 6. Where the wall goes now

`stack_fits` 35.6-43.3 s of a 63-71 s CLI wall, and the telemetry's own
accounting says `phase_combine_s` is 26-36 s of that = **the sigma-clip
combine** is the next structural item (the read share is no longer the
story after this card).  The engine reads stay at 3.01 frame-eq with the
registration read as the only foldable one (§1: closed).
