from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astrostack.backends import CpuBackend


def _run_cpu(frames: np.ndarray) -> tuple[float, float]:
    backend = CpuBackend()
    start = time.perf_counter()
    result = backend.finish(
        (
            np.sum(frames, axis=0, dtype=np.float64),
            np.full(frames.shape[1:], frames.shape[0], dtype=np.uint32),
        )
    )
    return time.perf_counter() - start, float(np.nanmean(result))


def _run_cupy(frames: np.ndarray) -> tuple[float, float]:
    import cupy as cp

    cp.cuda.Stream.null.synchronize()
    start = time.perf_counter()
    result = cp.mean(cp.asarray(frames), axis=0)
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter() - start, float(cp.mean(result).get())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", type=str)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    frames = rng.normal(
        100.0,
        5.0,
        (args.frames, args.height, args.width),
    ).astype(np.float32)
    results = {"environment": {"python": platform.python_version(), "numpy": np.__version__}}
    elapsed, mean = _run_cpu(frames)
    results["cpu"] = {"status": "available", "seconds": elapsed, "mean": mean}
    try:
        elapsed, mean = _run_cupy(frames)
        results["cupy"] = {"status": "available", "seconds": elapsed, "mean": mean}
    except Exception as exc:
        results["cupy"] = {"status": "unavailable", "reason": str(exc)}
    results["native"] = {
        "status": "available" if find_spec("astrostack_native") else "unavailable",
        "reason": None if find_spec("astrostack_native") else "extension not importable",
    }
    payload = json.dumps(results, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
