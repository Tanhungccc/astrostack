"""Real F50 (NGC 7293) registration parity probe: CPU hierarchical vs GPU hierarchical.

Takes the first 50 real Seestar light frames from the NGC 7293 directory,
runs ``_estimate_registrations`` on CPU and CUDA, and compares per-frame
estimates (worst |delta| on the <= 0.05 px gate) plus registration wall-time
per frame (baseline for the speed phase).

Usage: py -3.13 reports/perf_cpu_gpu/probe_f50_parity.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from astrostack.fits_io import detect_cfa_pattern  # noqa: E402
from astrostack.fits_stack import _estimate_registrations  # noqa: E402

NGC_DIR = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007"
    r"\NGC 7293_sub"
)
N_FRAMES = 50
GATE_PX = 0.05  # superpixel units (same spec as PHASE5 synthetic)


def main() -> int:
    from astrostack.backends import CudaBackend
    from astrostack.gpu import gpu_available

    if not gpu_available():
        print("GPU NOT AVAILABLE — abort")
        return 2

    # Mirror production stack_fits: CudaBackend init re-tunes the CuPy pool
    # cap to measured free VRAM (the import-time default ~512 MiB starves the
    # batched prep → silent CPU fallback → false "parity 0.0000" + CPU speed).
    try:
        backend = CudaBackend()
        print(f"CUDA backend initialized; pool cap re-tuned "
              f"(VRAM free {backend.available_memory()/2**20:.0f} MiB)")
        del backend
    except Exception as exc:
        print(f"CUDA backend init failed: {exc} — abort")
        return 2

    fits_files = sorted(NGC_DIR.glob("*.fit"))[:N_FRAMES]
    if len(fits_files) < 2:
        print(f"need >= 2 frames, found {len(fits_files)} in {NGC_DIR}")
        return 2

    with fits.open(fits_files[0]) as hdul:
        shape = hdul[0].data.shape
        pattern0 = detect_cfa_pattern(hdul[0].header)
    print(f"frames: {len(fits_files)}  shape: {shape}  pattern[0]: {pattern0}")

    cfa_patterns = {}
    for path in fits_files:
        with fits.open(path) as hdul:
            cfa_patterns[path] = detect_cfa_pattern(hdul[0].header)
    n_none = sum(1 for p in cfa_patterns.values() if p is None)
    print(f"detected patterns: {sorted({p for p in cfa_patterns.values()})} "
          f"(None: {n_none})")

    kw = dict(
        model="translation",
        saturation_limits={},
        cfa_patterns=cfa_patterns,
        warm_fraction=0.0,
        workers=2,
    )

    t0 = time.perf_counter()
    cpu = _estimate_registrations(fits_files, shape, use_gpu=False, **kw)
    t_cpu = time.perf_counter() - t0

    t0 = time.perf_counter()
    gpu = _estimate_registrations(fits_files, shape, use_gpu=True, **kw)
    t_gpu = time.perf_counter() - t0

    n = len(cpu) - 1  # first estimate is IDENTITY
    worst = 0.0
    worst_frame = -1
    deltas = []
    print(f"\n{'fr':>3} | {'CPU dx':>9} {'dy':>9} {'resp':>6} "
          f"| {'GPU dx':>9} {'dy':>9} {'resp':>6} | {'|d|':>8}")
    for i, (c, g) in enumerate(zip(cpu[1:], gpu[1:]), start=1):
        d = max(abs(c.dx - g.dx), abs(c.dy - g.dy))
        deltas.append(d)
        if d > worst:
            worst = d
            worst_frame = i
        print(f"{i:>3} | {c.dx:>9.4f} {c.dy:>9.4f} {c.response:>6.3f} "
              f"| {g.dx:>9.4f} {g.dy:>9.4f} {g.response:>6.3f} | {d:>8.4f}")

    mean_d = float(np.mean(deltas))
    p99 = float(np.percentile(deltas, 99))
    passed = worst <= GATE_PX
    print(f"\nworst |GPU-CPU| = {worst:.4f} px (frame {worst_frame})  "
          f"mean = {mean_d:.4f}  p99 = {p99:.4f}  gate <= {GATE_PX} → "
          f"{'PASS' if passed else 'FAIL'}")
    print(f"registration wall: CPU {t_cpu:.1f}s ({t_cpu/n:.3f}s/frame)  "
          f"GPU {t_gpu:.1f}s ({t_gpu/n:.3f}s/frame)  "
          f"speedup {t_cpu/t_gpu:.1f}x")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
