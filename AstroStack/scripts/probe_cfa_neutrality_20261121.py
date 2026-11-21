"""P0 CFA-gain probe (bug lead 18-11 -> VERDICT 2026-11-21: not reproducible).

Stacks 20 frames three ways (default, --equalize-cfa, --normalize none)
and measures the sky R/G and B/G on the SAME sky-band definition for
every master and for the raw mosaic class medians.

Measured verdict (both colour regimes):

- M45 IRCUT (red EXCESS, raw R/G = 1.00882): default -> 1.00017,
  bit-identical to --equalize-cfa and to --normalize none (0.000000 ADU).
- Helix LP (red DEFICIT, raw R/G = 0.99083 - the lead's regime):
  default -> 1.00110, bit-identical to the flag; delta_e_sky 0.0832.
- The default master stamps EQCFA=True: the plan turns the equalize ON
  by default (card 54 / AP-18 / card 62), so the flag is a NO-OP and the
  lead's 'default overshoots ~1 pp, --equalize-cfa fixes it' gap does
  not exist on current code.

Reopens only with the reporter's exact data slice + build SHA: the
lead's raw figure (0.9890) matches neither measured session.

Usage: P0_DIR=in PYTHONPATH=src py -3.13 scripts/probe_cfa_neutrality_20261121.py
(P0_DIR = a directory of ~20 raw frames; defaults to ./in next to the script.)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SRC = REPO / "src"


def run(cmd: list[str]) -> float:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"  FAILED ({dt:.1f}s): {(r.stderr or '')[-300:]}")
        raise SystemExit(1)
    return dt


def sky_ratios(rgb: np.ndarray) -> tuple[float, float]:
    """(R/G, B/G) median ratios on the P10-P60 luminance band."""
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    f = np.isfinite(lum)
    p10, p60 = np.percentile(lum[f], [10, 60])
    m = f & (lum < p60) & (lum > p10)
    meds = [float(np.median(rgb[..., c][m])) for c in range(3)]
    return meds[0] / meds[1], meds[2] / meds[1]


def raw_class_ratio(paths) -> tuple[float, float]:
    """(R/G, B/G) from raw mosaic class medians (stride-4, whole frame)."""
    from astrostack.fits_io import detect_cfa_pattern
    acc = {"R": [], "G1": [], "G2": [], "B": []}
    for p in paths[:5]:
        from astropy.io import fits
        from astrostack.fits_stack import _cfa_class_medians
        with fits.open(p) as hdus:
            data = np.asarray(hdus[0].data)
            pat = detect_cfa_pattern(hdus[0].header) or "RGGB"
        for k, v in _cfa_class_medians(data, pat).items():
            acc[k].append(v)
    med = {k: float(np.median(v)) for k, v in acc.items()}
    g = (med["G1"] + med["G2"]) / 2.0
    return med["R"] / g, med["B"] / g


def master_rgb(path: Path) -> np.ndarray:
    from astropy.io import fits
    data = np.asarray(fits.getdata(path), dtype=np.float32)
    if data.shape[0] == 3:
        data = np.transpose(data, (1, 2, 0))
    return data


def main() -> None:
    import os
    frames = sorted((HERE / os.environ.get("P0_DIR", "in")).glob("*.fit"))
    rr, rb = raw_class_ratio(frames)
    print(f"RAW  class medians: R/G={rr:.5f}  B/G={rb:.5f}", flush=True)
    cases = {
        "default": [],
        "equalize_cfa": ["--equalize-cfa"],
        "normalize_none": ["--normalize", "none"],
    }
    for name, extra in cases.items():
        out = HERE / f"{os.environ.get("P0_DIR", "in")}_{name}.fits"
        cmd = [sys.executable, "-m", "astrostack.cli", "stack",
               str(HERE / os.environ.get("P0_DIR", "in")), str(out), "--register-grbg", "--overwrite",
               "--device", "cpu", *extra]
        dt = run(cmd)
        rgb = master_rgb(out)
        rg, bg = sky_ratios(rgb)
        print(f"{name:16s} R/G={rg:.5f}  B/G={bg:.5f}  wall={dt:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()