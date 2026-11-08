"""Baseline clean-run (card 54 metric v3): F50 original frames, recovery ON,
NO synthetic injection.  Every recovery blend here is an un-reconciled
detection — matched against the canary reference (top-25 real stars) to
separate true-star recoveries from false positives.

Usage:
    py -3.13 falsif_v2_clean.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
WORK = HERE / "falsif_v2_work"
REPO = HERE.parents[2]
FRAMES = HERE.parents[1] / "reports" / "acceptance_825" / "frames50"
CANARY = HERE / "_canary_reference.json"


def main() -> int:
    assert FRAMES.exists(), f"frames50 missing: {FRAMES}"
    out = WORK / "clean_stack.fits"
    log = WORK / "clean_stack_stdout.log"
    cmd = [
        sys.executable, "-m", "astrostack.cli", "stack",
        str(FRAMES), str(out),
        "--register-grbg", "--cfa-pattern", "GRBG",
        "--registration-model", "translation",
        "--combine", "opt_wmean",
        "--normalize", "addscale",
        "--star-recovery",
        "--star-recovery-detect-mode", "legacy",
        "--tile-mb", "256",
        "--workers", "16",
        "--overwrite",
    ]
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO / "src")
    print("running clean stack (recovery ON, no injection)...")
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(log.read_text(encoding="utf-8", errors="replace")[-3000:])
        return rc

    sidecar = WORK / "clean_stack_starrrec.json"
    assert sidecar.exists(), "no recovery sidecar written"
    sc = json.loads(sidecar.read_text(encoding="utf-8"))
    blends = sc.get("positions", [])

    ref = json.loads(CANARY.read_text(encoding="utf-8"))
    stars = ref["per_star"]

    # match each blend to nearest canary star (r=8px)
    matched = 0
    unmatched = []
    for b in blends:
        dmin = min(
            (b["y"] - s["y"]) ** 2 + (b["x"] - s["x"]) ** 2 for s in stars
        )
        if np.sqrt(dmin) <= 8.0:
            matched += 1
        else:
            unmatched.append({"pos": (b["y"], b["x"]), "dist_px": float(np.sqrt(dmin))})
    print(f"clean-stack recovery blends: {len(blends)} total")
    print(f"  matched to canary top-25 stars (<=8px): {matched}")
    print(f"  unmatched (candidate false positives): {len(unmatched)}")
    if unmatched:
        print(f"  unmatched dist: min {min(u['dist_px'] for u in unmatched):.1f}px, "
              f"max {max(u['dist_px'] for u in unmatched):.1f}px, "
              f"median {float(np.median([u['dist_px'] for u in unmatched])):.1f}px")
    (WORK / "clean_metrics.json").write_text(
        json.dumps({
            "total_blends": len(blends),
            "matched_canary": matched,
            "unmatched": len(unmatched),
            "blends": blends,
            "unmatched_positions": unmatched,
        }, indent=1),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
