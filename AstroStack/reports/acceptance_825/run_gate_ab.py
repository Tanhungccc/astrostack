"""Gate A/B/C on the SAME master (v14): isolate what the object priors
(z/compactness/elongation) and the cross-frame consistency gate each do to
(a) top-50 placement vs Siril and (b) the col-11 trail phantoms."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from astrostack.star_recovery import recover_suppressed_stars
import star_xcheck as sx

ROOT = Path("reports/acceptance_825")
SRC = ROOT / "ngc7293_v14.fits"
FRAMES = sorted((ROOT / "test150").glob("*.fit"))


def run(cfg: dict, tag: str) -> dict:
    out = ROOT / f"ngc7293_ab_{tag}.fits"
    shutil.copy2(SRC, out)
    stats = recover_suppressed_stars(
        out, FRAMES, cfa_pattern="GRBG", workers=31, **cfg
    )
    siril = sx.detect_stars(sx.load_luminance(sx.SIRIL_MASTER), "siril")
    ours = sx.detect_stars(sx.load_luminance(out), "ours")
    syx = np.stack([siril["ys"], siril["xs"]], axis=1)
    oyx = np.stack([ours["ys"], ours["xs"]], axis=1)
    tree = cKDTree(oyx)
    dd, _ = tree.query(syx[np.argsort(siril["peak_flux"])[::-1][:50]], k=1)
    top50 = int((dd <= 3).sum())
    lum = sx.load_luminance(out)
    hot = int((lum[1790:1850, 3:20] > 20000).sum())
    weak = int((lum[1790:1850, 7:16] > 3000).sum())
    print(
        f"{tag}: n_stars={stats['n_stars']} raw={stats.get('raw_cells')} "
        f"verified={stats.get('verified_cells')} top50={top50}/50 "
        f"hot_col11={hot} weak_trail={weak} max_lum={float(lum.max()):.0f}",
        flush=True,
    )
    return {"tag": tag, "top50": top50, "hot": hot, "weak": weak,
            "n_stars": stats["n_stars"]}


def main() -> int:
    run(dict(z_min=0.0, compact_min=0.0, elong_min=0.0), "A_psf_only")
    run(dict(z_min=6.0, compact_min=0.55, elong_min=0.4), "B_gates")
    run(dict(z_min=6.0, compact_min=0.55, elong_min=0.4, cross_frame_min=2),
        "C_gates_consistency_spread")
    run(dict(z_min=4.0, compact_min=0.40, elong_min=0.30, cross_frame_min=2),
        "E_soft_gates_full_gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
