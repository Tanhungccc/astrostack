"""Compare v15/v16/v17 vs v18 (consistency-gated recovery): star counts,
phantom-trail leakage near the known satellite column, and peak ADU."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path("reports/acceptance_825")

def master_stats(path: Path):
    h = fits.open(path)
    data = h[0].data.astype(np.float32)
    hdr = h[0].header
    ns = hdr.get("STARNSRC"); nc = hdr.get("STARNCON")
    # known phantom trail near x=11 (full-res): count of pixels with ADU>20000
    # within +-4 columns of x=11 (robust sky ~1200; a star of 20k+ is rare)
    band = data[:, :, 7:16]
    hot = int((band > 20000).sum())
    return {
        "file": path.name,
        "STARNSRC": ns, "STARNCON": nc,
        "max_adu": float(data.max()),
        "hot_near_col11": hot,
        "shape": tuple(data.shape),
    }

def main() -> int:
    for name in ("ngc7293_v15.fits", "ngc7293_v16.fits",
                 "ngc7293_v17.fits", "ngc7293_v18.fits"):
        p = ROOT / name
        if not p.exists():
            print(name, "MISSING")
            continue
        print(master_stats(p))
    return 0

if __name__ == "__main__":
    sys.exit(main())
