# Card 109 — import boundaries: cut the MODULE COUNT, not the import sites

Date: 2026-11-22 · Status: **landed (5 gates green, cold A/B measured)**
· Lane: AP-21 startup (đòn 1's real lever, named by card 108).

## 1. The three spearheads, delivered

**CLI path-probe layer.**  `cli.py` imported the command modules
(`fits_stack`, `postprocess`, `preview`, `quality.analyzer`,
`calibration.create_master`) at MODULE level, so `--help` paid for every
computation branch.  They now import at their USE SITES (5 call sites).
The light leaves stay top-level (errors/backends/fits_io import none of
the fat families — measured).

**`gpu_available()` without cupy.**  A driver-level probe:
`find_spec("cupy")` + a ctypes `nvcuda.dll` `cuInit`/`cuDeviceGetCount`
call.  The HONEST full check (import cupy, the NVRTC patch, the
tiny-kernel compile probe) still runs at first real use through
`_try_import`; a broken install surfaces there under the existing loud
contracts (doctrine #5).  Forced mode (`ASTROSTACK_GPU=1`) still raises
when the probe fails.

**astropy.coordinates lazy.**  `quality.analyzer` imported
`from astropy.wcs import WCS` at module level (-> astropy.coordinates,
169 modules) — now imported inside the celestial-WCS check only.

## 2. The cold A/B (the directive's gate)

| measurement | before | after |
|---|---|---|
| `import astrostack.cli` modules | 1492 | **434** |
| `astrostack --help` modules | 1492 | **434** (wall 0.44 s) |
| `analyze` cold wall | 5.69 s | **3.37 s** (1272 modules) |
| `--help` pulls scipy/cv2/cupy/coordinates | all | **none** |

## 3. The bug the boundary change exposed (and its fix)

With `gpu_available()` answering without importing, the analysis's
PARALLEL quality workers raced on the real `_try_import`: the loser saw
`_import_tried=True` with `_cp=None` and got a spurious "CUDA not
available: None" (the GPU quality path silently fell back to CPU).  The
race was pre-existing (no lock in `_try_import`) — the probe made it
reachable.  Fixed with one `threading.Lock` + a double-check (the hot
path stays lock-free); the card-109 suite caught the first refactor's
missing `global` (`UnboundLocalError` in the broken-cupy gate — exactly
what that gate is for).

Also fixed en route: `tests/test_tile_auto.py` patched
`cli_module.stack_fits`, which no longer exists as a module attribute —
the patches moved to the canonical source (`astrostack.fits_stack`),
the location the lazy import binds from.

## 4. The five gates (subprocess tripwires, CPU-runnable, no skip)

`tests/test_card109_import_boundaries.py`:
1. `--help` loads none of scipy/cv2/cupy/astropy.coordinates;
2. `gpu_available()` (both the GPU and the forced-failure branch) never
   imports cupy;
3. a basic flow without the WCS check stays clean of
   astropy.coordinates;
4. a package `find_spec` sees but that fails at import (DLL/ABI) falls
   back LOUDLY at the real use (`RuntimeError` naming the cause) while
   the probe itself stays clean;
5. the module-count budget (< 700) — it fails if an eager import
   creeps back.

## 5. Named next (outside this card's scope)

- the analysis flow still imports cupy through `device`'s VRAM probe
  (the memory info needs the driver; an NVML ctypes path would avoid
  cupy there too);
- the brain's detector legitimately needs scipy/cv2 — the remaining
  fat families are compute, not plumbing;
- the `--help` wall (0.44 s) is now interpreter+astropy.io.fits floor.
