"""Produce ngc7293_v18b.fits: v14 (clean, pre-recovery) master +
cross-frame-consistency star recovery.  Mimics the production flow
(stack -> recovery) without a full re-stack."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, "src")
from astrostack.star_recovery import recover_suppressed_stars

ROOT = Path("reports/acceptance_825")
MASTER = ROOT / "ngc7293_v14.fits"
OUT = ROOT / "ngc7293_v18b.fits"
FRAMES = sorted((ROOT / "test150").glob("*.fit"))

def main() -> int:
    shutil.copy2(MASTER, OUT)
    stats = recover_suppressed_stars(
        OUT, FRAMES, cfa_pattern="GRBG", workers=31, cross_frame_min=2
    )
    print("stats:", {k: v for k, v in stats.items() if k != "max_excess"})
    return 0

if __name__ == "__main__":
    sys.exit(main())
