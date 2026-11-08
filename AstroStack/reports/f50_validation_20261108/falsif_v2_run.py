"""Run the F50 falsification stack (injection version) with recovery ON.

Uses the production CLI exactly like the S5 ladder, with the injected
frame set as input.  Writes the master to ``falsif_v2_work/stack.fits``
and keeps the stack stdout for registration maps parsing.

Usage:
    py -3.13 falsif_v2_run.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "falsif_v2_work"
REPO = HERE.parents[2]

def main() -> int:
    indir = WORK / "inputs"
    assert indir.exists(), "run falsif_v2_inject.py first"
    out = WORK / "stack.fits"
    log = WORK / "stack_stdout.log"
    cmd = [
        sys.executable, "-m", "astrostack.cli", "stack",
        str(indir), str(out),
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
    print("running:", " ".join(cmd))
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"stack rc={rc}; log: {log}")
    if rc != 0:
        print(log.read_text(encoding="utf-8", errors="replace")[-4000:])
    return rc

if __name__ == "__main__":
    sys.exit(main())
