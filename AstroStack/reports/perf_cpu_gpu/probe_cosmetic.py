"""PHASE 1 probe: cProfile + component timing of the cosmetic hot-pixel pass.

Confirms the exact hotspot lines in ``astrostack.cosmetic`` on the real
5-frame set (``reports/acceptance_825/frames50``, first 5 — the same set
phase0_cosmetic_profile.py used).  CPU ONLY: cupy import blocked and the
cosmetic GPU entry points monkeypatched to fail fast, so the CPU
``_nanmedian_axis0`` sort path is measured exactly as in a CPU
registration run.

Per run it writes:
  probe_cosmetic_{tag}_profile.txt  - top cumulative cProfile (28 lines)
  probe_cosmetic_{tag}.json         - per-frame component s + per-shape
                                       median-call breakdown

Run:  py -3.13 reports/perf_cpu_gpu/probe_cosmetic.py [tag]   (from repo root)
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
TAG = sys.argv[1] if len(sys.argv) > 1 else "before"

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

# --------------------------------------------------------------------------
# per-shape call accounting for _nanmedian_axis0 (wrapper, negligible overhead)
# --------------------------------------------------------------------------
_original_median = _cosmetic._nanmedian_axis0
_median_counts: dict[str, int] = {}
_median_times: dict[str, float] = {}


def _timed_median(stack):
    key = f"{stack.shape[0]}x{stack.shape[1]}"
    t0 = time.perf_counter()
    out = _original_median(stack)
    dt = time.perf_counter() - t0
    _median_counts[key] = _median_counts.get(key, 0) + 1
    _median_times[key] = _median_times.get(key, 0.0) + dt
    return out


_cosmetic._nanmedian_axis0 = _timed_median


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

    # Warm the FITS handle budget, page cache, and (later) numba JIT compile
    # once outside the profile.  Note: the warm-up also seeds the median-shape
    # counters; we reset counters right before the profiled loop.
    read_green(paths[0])
    _median_counts.clear()
    _median_times.clear()

    pr = cProfile.Profile()
    pr.enable()
    for p in paths:
        read_green(p)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(28)
    stats_out = s.getvalue()
    (PROBE_DIR / f"probe_cosmetic_{TAG}_profile.txt").write_text(
        stats_out, encoding="utf-8"
    )

    n = len(paths)
    per = {k: round(v / n, 4) for k, v in comp.items()}
    median_per = {
        k: {"calls": c, "s_per_frame": round(v / n, 4)}
        for k, (c, v) in ((k, (_median_counts[k], _median_times[k])) for k in _median_counts)
    }
    summary = {
        "tag": TAG,
        "n_frames": n,
        "per_frame_component_s": per,
        "per_frame_total_s": round(sum(comp.values()) / n, 4),
        "median_calls_per_shape": median_per,
        "median_total_s_per_frame": round(sum(_median_times.values()) / n, 4),
        "mask_pixels_per_frame": round(
            sum(int(read_green(p)[1]) for p in paths[:0] or paths[:1]) / 1, 1
        ),
    }
    (PROBE_DIR / f"probe_cosmetic_{TAG}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"tag={TAG}  per-frame component s (5 frames, CPU cosmetic path):")
    print(json.dumps(per, indent=2))
    print(f"per-frame total: {summary['per_frame_total_s']:.4f} s")
    print("median-call breakdown (per frame):")
    for k, v in median_per.items():
        print(f"  shape {k}: {v['calls']} calls, {v['s_per_frame']:.4f} s")
    print(f"median total: {summary['median_total_s_per_frame']:.4f} s/frame")
    print("top-28 cumulative profile saved -> "
          f"probe_cosmetic_{TAG}_profile.txt")


if __name__ == "__main__":
    main()
