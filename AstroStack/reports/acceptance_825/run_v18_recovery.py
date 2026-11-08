"""Produce ngc7293_v18.fits: v17 master + cross-frame-consistency star
recovery (per-frame verification, min 2 frames).  Copy of the master, so
the reference v17 stays untouched."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, "src")
from astrostack.star_recovery import recover_suppressed_stars

ROOT = Path("reports/acceptance_825")
MASTER = ROOT / "ngc7293_v17.fits"
OUT = ROOT / "ngc7293_v18.fits"
FRAMES = sorted((ROOT / "test150").glob("*.fit"))

def main() -> int:
    assert FRAMES, f"no frames under {ROOT/'test150'}"
    shutil.copy2(MASTER, OUT)
    print(f"frames: {len(FRAMES)}; master: {OUT}")
    stats = recover_suppressed_stars(
        OUT, FRAMES, cfa_pattern="GRBG", workers=31, cross_frame_min=2
    )
    print("stats:", {k: v for k, v in stats.items() if k != "max_excess"})
    print("max_excess (R,G,B):", stats["max_excess"])
    return 0

if __name__ == "__main__":
    sys.exit(main())
