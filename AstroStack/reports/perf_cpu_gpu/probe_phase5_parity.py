"""Phase 5 parity probe: CPU hierarchical vs GPU hierarchical estimates.

Builds the same synthetic registration fixtures as
``tests/test_firststep_gpu_registration.py`` (noisy 2048x1024 GRBG, 8
frames, 60 px large drift; plus the noise-free exact-translate e2e set) and
compares per-frame ``_estimate_registrations`` CPU vs CUDA estimates.

Usage: py -3.13 reports/perf_cpu_gpu/probe_phase5_parity.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from astrostack.fits_stack import _estimate_registrations  # noqa: E402
from tests.synth import frames as fx  # noqa: E402

SHAPE = (2048, 1024)
N_FRAMES = 8
LARGE_DRIFT_PX = 60.0


def main() -> int:
    from astrostack.gpu import gpu_available

    if not gpu_available():
        print("GPU NOT AVAILABLE — abort")
        return 2
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Noisy shifted fixtures (registration-parity set).
        shifts = fx.make_frame_shifts(
            N_FRAMES, max_drift=8.0, large_drift=LARGE_DRIFT_PX
        )
        paths = fx.write_registration_lights(
            root / "lights", N_FRAMES, SHAPE, fx.registration_truth(),
            mode="noisy", pattern="GRBG", shifts=shifts,
        )
        cfa = {p: "GRBG" for p in paths}
        kw = dict(
            model="translation", saturation_limits={}, cfa_patterns=cfa,
            warm_fraction=0.0, workers=2,
        )
        cpu = _estimate_registrations(paths, SHAPE, use_gpu=False, **kw)
        gpu = _estimate_registrations(paths, SHAPE, use_gpu=True, **kw)
        worst = 0.0
        print(f"{'fr':>3} {'shift':>14} | {'CPU dx':>9} {'dy':>9} "
              f"{'method':>10} {'resp':>6} | {'GPU dx':>9} {'dy':>9} "
              f"{'method':>10} {'resp':>6} | {'|d|':>8}")
        for i, (c, g) in enumerate(zip(cpu[1:], gpu[1:]), start=1):
            d = max(abs(c.dx - g.dx), abs(c.dy - g.dy))
            worst = max(worst, d)
            print(
                f"{i:3d} {shifts[i]!s:>14} | {c.dx:9.4f} {c.dy:9.4f} "
                f"{c.method:>10} {c.response:6.2f} | "
                f"{g.dx:9.4f} {g.dy:9.4f} {g.method:>10} {g.response:6.2f} "
                f"| {d:8.4f}"
            )
        print(f"\nWORST |delta| = {worst:.4f} px (superpixel units; tol 0.05)")

        # Exact-translate e2e fixture set (stack parity is covered by the
        # test module; here just confirm estimate parity on those shifts).
        e2e_shifts = [
            (0, 0), (2, 0), (-4, 2), (6, -4),
            (-8, 6), (10, -8), (-12, 10), (LARGE_DRIFT_PX, 0),
        ]
        e2e = fx.write_registration_lights(
            root / "e2e", N_FRAMES, SHAPE, fx.registration_truth(),
            mode="exact-int", pattern="GRBG", shifts=e2e_shifts,
        )
        cfa2 = {p: "GRBG" for p in e2e}
        kw2 = dict(kw, cfa_patterns=cfa2)
        cpu2 = _estimate_registrations(e2e, SHAPE, use_gpu=False, **kw2)
        gpu2 = _estimate_registrations(e2e, SHAPE, use_gpu=True, **kw2)
        worst2 = 0.0
        for c, g in zip(cpu2[1:], gpu2[1:]):
            worst2 = max(worst2, max(abs(c.dx - g.dx), abs(c.dy - g.dy)))
        print(f"e2e exact-int worst |delta| = {worst2:.6f} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
