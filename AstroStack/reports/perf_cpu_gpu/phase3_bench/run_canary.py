"""Phase 3 canary bench driver: same fixed command as PHASE2_RESULTS.md.

Usage: py -3.13 run_canary.py <device> <outdir>
Creates <outdir>/tmp.fits, prints telemetry (registration phase, wall).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FRAMES = ROOT / "reports/acceptance_825/canary_work/frames30"
OUT = Path(sys.argv[2]).resolve()
DEVICE = sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)
OUT_FITS = OUT / "tmp.fits"

cmd = [
    sys.executable, "-m", "astrostack.cli", "stack",
    str(FRAMES), str(OUT_FITS),
    "--register-grbg", "--registration-model", "translation",
    "--overwrite", "--tile-mb", "64", "--device", DEVICE,
]
env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
print("CMD:", " ".join(cmd), flush=True)
proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
print(proc.stdout[-4000:])
if proc.stderr:
    print("STDERR tail:", proc.stderr[-2000:])
if proc.returncode != 0:
    print("FAILED rc", proc.returncode)
    sys.exit(proc.returncode)

tele = OUT / ".astrostack-telemetry.jsonl"
phases = {}
elapsed = None
for line in tele.read_text().splitlines():
    try:
        ev = json.loads(line)
    except (ValueError, KeyError):
        continue
    if ev.get("event") == "phases":
        phases = ev
    elif ev.get("event") == "done":
        elapsed = ev.get("elapsed_s")
print(
    "RESULT device", DEVICE,
    "reg_s", round(phases.get("phase_registration_s", float("nan")), 3),
    "setup_s", round(phases.get("phase_setup_s", float("nan")), 3),
    "wall_s", round(elapsed if elapsed is not None else float("nan"), 3),
)
