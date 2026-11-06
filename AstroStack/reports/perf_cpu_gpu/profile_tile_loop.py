"""Time the tile loop internals for an opt_wmean GPU stack (50 real frames).

Monkeypatches (a) ``_OptWMeanTileCombiner.run``, (b)
``CudaBackend.fused_grbg_batch`` and (c) the per-frame tile reader to
accumulate wall time per category, then runs ``stack_fits`` with the S4
flags.  Prints a category breakdown after the run.

Usage: py -3.13 reports/perf_cpu_gpu/profile_tile_loop.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from astrostack.backends import CudaBackend
from astrostack.fits_stack import _OptWMeanTileCombiner, stack_fits

FRAMES = REPO / "reports/acceptance_825/frames50"
OUT = REPO / "reports/perf_cpu_gpu/tile_prof_out.fits"

times = {"combiner": 0.0, "fused": 0.0, "read": 0.0}


def main() -> int:
    _orig_run = _OptWMeanTileCombiner.run

    def timed_run(self, frame_tiles, *, shape, frame_count=None, rejection_mask=None):
        t0 = time.perf_counter()
        try:
            return _orig_run(self, frame_tiles, shape=shape, frame_count=frame_count,
                             rejection_mask=rejection_mask)
        finally:
            times["combiner"] += time.perf_counter() - t0

    _OptWMeanTileCombiner.run = timed_run

    _orig_fused = CudaBackend.fused_grbg_batch

    def timed_fused(self, frames, **kw):
        t0 = time.perf_counter()
        try:
            return _orig_fused(self, frames, **kw)
        finally:
            times["fused"] += time.perf_counter() - t0

    CudaBackend.fused_grbg_batch = timed_fused

    import astrostack.fits_stack as fs
    _orig_read_tile = fs._read_tile

    def timed_read_tile(*a, **kw):
        t0 = time.perf_counter()
        try:
            return _orig_read_tile(*a, **kw)
        finally:
            times["read"] += time.perf_counter() - t0

    fs._read_tile = timed_read_tile

    t0 = time.perf_counter()
    stack_fits(
        [str(p) for p in sorted(FRAMES.glob("*.fit"))],
        OUT,
        device="cuda",
        tile_mb=256,
        workers=16,
        overwrite=True,
        register_grbg=True,
        cfa_pattern="GRBG",
        registration_model="translation",
        combine="opt_wmean",
        normalize="addscale",
    )
    wall = time.perf_counter() - t0
    print(f"\nWALL total = {wall:.1f}s")
    for k, v in times.items():
        print(f"  {k:10s} {v:7.1f}s ({100*v/max(wall,1e-9):5.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
