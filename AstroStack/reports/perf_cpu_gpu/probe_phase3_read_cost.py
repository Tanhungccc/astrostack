"""Phase 3 probe: measure per-tile read cost for the canary fused GPU path.

Mirrors the exact read pattern of `aligned_frame_tiles` (fused GRBG path):
  - 30 frames, tile of R rows x full width, source region ~= tile region
  - ThreadPoolExecutor(max_workers=31) parallel `read_tile` calls, one open
    per frame per tile (hdus[0].section), exactly like fits_stack.py.
Times a warm pass (files already in OS cache, as after registration) and a
cold pass (cache dropped where possible). Run with `py -3.13`.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import sys
import time

sys.path.insert(0, "src")
from astrostack.fits_io import read_tile  # noqa: E402

FRAMES = sorted(glob.glob("reports/acceptance_825/canary_work/frames30/*.fit"))
N = len(FRAMES)
assert N == 30, N
H, W = 3840, 2160
ROWS = 160  # tile height from --tile-mb 64 (mean combine, 3 ch)
TILES = (H + ROWS - 1) // ROWS
WORKERS = 31


def read_one_tile(y0: int, y1: int) -> float:
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        t0 = time.perf_counter()
        frames = list(ex.map(lambda p: read_tile(p, y0, y1), FRAMES))
        dt = time.perf_counter() - t0
    assert all(f.shape == (y1 - y0, W) for f in frames)
    return dt


def main() -> None:
    print(f"frames={N} tile={ROWS}x{W} tiles={TILES} workers={WORKERS}")

    # Warm pass (files likely in OS cache): 3 full runs.
    for run in range(1, 4):
        total = 0.0
        per_tile = []
        for t in range(TILES):
            y0 = t * ROWS
            y1 = min(H, y0 + ROWS)
            dt = read_one_tile(y0, y1)
            per_tile.append(dt)
            total += dt
        print(
            f"warm run{run}: total_read={total:.3f}s "
            f"per_tile_mean={total / TILES:.4f}s "
            f"per_tile_max={max(per_tile):.4f}s "
            f"per_frame={1000 * total / (TILES * N):.2f}ms"
        )

    # Cold pass (first touch after sleep; best effort).
    time.sleep(2)
    total = 0.0
    for t in range(TILES):
        y0 = t * ROWS
        y1 = min(H, y0 + ROWS)
        total += read_one_tile(y0, y1)
    print(f"cold  total_read={total:.3f}s per_tile_mean={total / TILES:.4f}s")


if __name__ == "__main__":
    main()
