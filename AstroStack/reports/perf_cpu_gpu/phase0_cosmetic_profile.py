"""PHASE 1 probe: cProfile of the hot-pixel cosmetic pass on 5 real frames.

CPU ONLY (cupy blocked so cosmetic_correction falls through to the CPU
path exactly as in a CPU registration run).  Profiles the whole
read_green work (read + convert + cosmetic + superpixel) per frame and
prints the top cumulative hotspots, plus a per-component timing sum.

Run:  py -3.13 reports/perf_cpu_gpu/phase0_cosmetic_profile.py   (from repo root)
"""

from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
SRC = REPO / "src"
PROBE_DIR = SCRIPT.parent
FRAMES_DIR = REPO / "reports" / "acceptance_825" / "frames50"
SHAPE = (2160, 3840)

os.environ["ASTROSTACK_GPU"] = "0"
os.environ.pop("OPENBLAS_NUM_THREADS", None)

import importlib.abc

class _BlockCuPy(importlib.abc.MetaPathFinder):
    _blocked = ("cupy", "cupyx")

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in self._blocked:
            raise ModuleNotFoundError(
                f"{fullname} blocked: CPU-only probe", name=fullname
            )
        return None

sys.meta_path.insert(0, _BlockCuPy())

sys.path.insert(0, str(SRC))

import astrostack.cosmetic as _cosmetic


def _no_gpu(*_a, **_k):
    raise RuntimeError("GPU disabled for CPU-only probe")


_cosmetic._cosmetic_gpu = _no_gpu
_cosmetic._gpu_nanmedian_axis0 = lambda *a, **k: None

from astrostack.cfa import convert_pattern_to_grbg, grbg_green_superpixels
from astrostack.cosmetic import cosmetic_correction
from astrostack.fits_stack import _bayer_pattern, _read_image


def main() -> None:
    paths = sorted(FRAMES_DIR.glob("*.fit"))[:5]
    cfa_patterns = {p: _bayer_pattern(p, None) for p in paths}
    assert all(v is not None for v in cfa_patterns.values()), cfa_patterns

    comp = {"read": 0.0, "convert": 0.0, "cosmetic": 0.0, "superpixel": 0.0}

    def read_green(path: Path) -> "np.ndarray":
        t0 = time.perf_counter()
        mosaic = _read_image(path, SHAPE)
        t1 = time.perf_counter()
        mosaic = convert_pattern_to_grbg(mosaic, cfa_patterns[path])
        t2 = time.perf_counter()
        mosaic, mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
        t3 = time.perf_counter()
        green = grbg_green_superpixels(mosaic)
        t4 = time.perf_counter()
        comp["read"] += t1 - t0
        comp["convert"] += t2 - t1
        comp["cosmetic"] += t3 - t2
        comp["superpixel"] += t4 - t3
        return green, int(mask.sum())

    # Warm the FITS handle budget and page cache once outside the profile.
    read_green(paths[0])

    pr = cProfile.Profile()
    pr.enable()
    for p in paths:
        read_green(p)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(28)
    stats_out = s.getvalue()
    (PROBE_DIR / "phase0_cosmetic_profile.txt").write_text(stats_out, encoding="utf-8")

    n = len(paths)
    per = {k: round(v / n, 4) for k, v in comp.items()}
    print("per-frame component s (5 frames, CPU cosmetic path):")
    print(json.dumps(per, indent=2))
    print(f"per-frame total: {sum(per.values()):.4f} s")
    print("n frames profiled:", n)
    print("top-28 cumulative profile saved -> phase0_cosmetic_profile.txt")


if __name__ == "__main__":
    main()
