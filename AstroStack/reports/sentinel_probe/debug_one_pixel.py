"""Debug: inspect batch-local clip at a few trail pixels for A=4 and A=100."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

sys.path.insert(0, str(Path(__file__).parent))
from probe_batch_clip import make_stack, TRAIL_ROWS, TRAIL_COLS, MU, SIGMA  # noqa

for amp in (4.0, 100.0):
    frames = make_stack(amp)
    print(f"===== A = {amp} sigma =====")
    # batch 0 = frames 0..7; trail frame index 7
    batch = frames[0:8]
    for (r, c) in [(100, 120), (101, 150), (100, 199)]:
        vals = batch[:, r, c]
        centre = np.median(vals)
        dev = np.abs(vals - centre)
        mad = np.median(dev) * 1.4826
        scale = max(mad, max(abs(centre) * 1e-6, 1e-6))
        lower, upper = centre - 3 * scale, centre + 3 * scale
        acc = (vals >= lower) & (vals <= upper)
        print(f"px({r},{c}) vals={np.round(vals,1)}")
        print(f"  centre={centre:.2f} MAD*1.4826={mad:.2f} scale={scale:.2f} "
              f"window=[{lower:.1f},{upper:.1f}]")
        print(f"  accepted={acc.astype(int)} sum={acc.sum()}")
    # clean pixel nearby for contrast
    r, c = 105, 150
    vals = batch[:, r, c]
    centre = np.median(vals)
    dev = np.abs(vals - centre)
    mad = np.median(dev) * 1.4826
    scale = max(mad, max(abs(centre) * 1e-6, 1e-6))
    acc = (vals >= centre - 3 * scale) & (vals <= centre + 3 * scale)
    print(f"clean px({r},{c}) vals={np.round(vals,1)} MAD*1.4826={mad:.2f} "
          f"accepted={acc.astype(int).tolist()} sum={acc.sum()}")
