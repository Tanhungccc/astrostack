#!/usr/bin/env python3
"""F50 canary survival v2 — per-star aperture flux ratio vs the S1 plain-mean
master (same registered output grid; canary_survival.py's master-A anchor
design). The raw-frame reference is unusable on this set: inter-frame shifts
median 28.4 px erase stars from a per-pixel median, and single-frame argmax
is contaminated by hot pixels/cosmic rays. Comparing S1 (plain mean of the
same registered, warped frames — no normalize, no rejection, no recovery)
against S4 (opt_wmean) and S5/main (+recovery) isolates exactly the effects
under test: does combine/rejection/normalize/recovery change star flux?

Usage: py -3.13 -I f50_canary_master.py <master> <s1_master> [--json out]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from f50_metrics import aperture_flux, detect_top_stars  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("s1_master")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    g = fits.getdata(args.master).astype(np.float32)[1]
    g1 = fits.getdata(args.s1_master).astype(np.float32)[1]

    pts = detect_top_stars(g, 25)
    fm = np.array(aperture_flux(g, pts))
    f1 = np.array(aperture_flux(g1, pts))
    ok = (f1 > 0) & (fm > 0)
    r = fm[ok] / f1[ok]

    res = {
        "master": str(args.master),
        "reference": str(args.s1_master),
        "n_stars": int(ok.sum()),
        "median_flux_ratio": round(float(np.median(r)), 3),
        "min_flux_ratio": round(float(r.min()), 3),
        "max_flux_ratio": round(float(r.max()), 3),
        "pct_within_0.8_1.2": round(float(((r > 0.8) & (r < 1.2)).mean() * 100), 1),
        "per_star": [
            {"y": int(p[0]), "x": int(p[1]),
             "master_flux": round(float(m), 1),
             "s1_flux": round(float(q), 1),
             "ratio": round(float(m / q), 3)}
            for p, m, q, k in zip(pts, fm, f1, ok) if k
        ],
    }
    print(json.dumps({k: v for k, v in res.items() if k != "per_star"}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
