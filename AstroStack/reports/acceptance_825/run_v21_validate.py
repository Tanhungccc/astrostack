"""Post-validation pipeline for ngc7293_v21_150.fits (all-fixes run).

1. render full + ring crop (default stretch=mtf + sRGB + --subtract-bg 100)
2. ring SNR pinned at the Helix centre (1880,1089) vs Siril reference
3. star cross-check vs Siril reference (XCHECK_OURS env)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AR = ROOT / "reports" / "acceptance_825"
MASTER = AR / "ngc7293_v21_150.fits"
SIRIL = AR / "siril_ref" / "result_150.fit"


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED:", " ".join(map(str, cmd)))
        print(r.stdout[-1200:]); print(r.stderr[-1200:])
        return None
    return r.stdout


def main() -> int:
    if not MASTER.exists():
        print("master not found:", MASTER)
        return 1
    # 1) renders
    print("== render ==")
    run([sys.executable, str(ROOT / "scripts" / "render_master.py"),
         str(MASTER), str(AR / "FINAL_v21_full.png"), "--subtract-bg", "100"])
    run([sys.executable, str(ROOT / "scripts" / "render_master.py"),
         str(MASTER), str(AR / "FINAL_v21_ring.png"), "--subtract-bg", "100",
         "--crop", "700"])
    # 2) ring SNR pinned
    print("== ring SNR ==")
    out = run([sys.executable, str(ROOT / "scripts" / "ring_snr.py"),
               str(MASTER), str(SIRIL), "--cy", "1880", "--cx", "1089"])
    if out:
        for line in out.splitlines():
            if "SNRloc" in line or "ratio" in line or "master" in line.lower():
                print(line)
    # 3) star cross-check
    print("== star xcheck ==")
    env = dict(os.environ, XCHECK_OURS="ngc7293_v21_150.fits")
    r = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "star_xcheck.py")],
        env=env, capture_output=True, text=True)
    print(r.stdout[-1500:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
