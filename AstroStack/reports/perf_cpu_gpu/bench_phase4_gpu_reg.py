"""Phase 4 bench: canary-30 registration phase, GPU vs CPU (default wiring).

Reproduces the PHASE2/3 command shape on the same 30 real frames
(`reports/acceptance_825/canary_work/frames30`):

    py -3.13 -m astrostack.cli stack <frames30> <out> \
        --register-grbg --registration-model translation --overwrite \
        --tile-mb 64 --device cuda|cpu

Runs 2 clean runs per device (fresh output dir each, so no registration-cache
hits).  Extracts `phase_registration_s` and wall `elapsed_s` from the
`.astrostack-telemetry.jsonl` telemetry lines.  GPU runs are gated on an idle
nvidia-smi (no foreign compute apps, util < 5 %); if busy at start, the bench
exits with a clear message instead of contending.

Usage: py -3.13 reports/perf_cpu_gpu/bench_phase4_gpu_reg.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FRAMES = REPO / "reports/acceptance_825/canary_work/frames30"
OUT_ROOT = REPO / "reports/perf_cpu_gpu/canary30_out_phase4"
PY = [sys.executable]  # the interpreter running this script (py -3.13)
PYTHONPATH = str(REPO / "src")


def gpu_idle() -> tuple[bool, str]:
    own_pid = str(os.getpid())
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            ln.strip() for ln in apps.stdout.splitlines()
            if ln.strip() and ln.strip().split(",")[0].strip() != own_pid
        ]
        if compute:
            return False, f"GPU compute processes active: {compute}"
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        text = util.stdout.strip().splitlines()
        if not text:
            return False, "nvidia-smi utilization query returned no data"
        percent = int(text[0].strip().rstrip("%"))
        if percent >= 5:
            return False, f"GPU utilization {percent}% >= 5%"
        return True, ""
    except Exception as exc:
        return False, f"nvidia-smi unavailable ({exc})"


def telemetry(dirpath: Path) -> dict:
    """Aggregate the run's telemetry events: phases + done + dispatch."""
    events = {}
    log = dirpath / ".astrostack-telemetry.jsonl"
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        events.setdefault(ev.get("event"), ev)
    return events


def run(device: str, tag: str) -> dict | None:
    outdir = OUT_ROOT / f"{device}_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "stack.fits"
    cmd = (
        PY + ["-m", "astrostack.cli", "stack", str(FRAMES), str(out),
              "--register-grbg", "--registration-model", "translation",
              "--overwrite", "--tile-mb", "64", "--device", device]
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = PYTHONPATH
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if result.returncode != 0:
        print(f"RUN FAILED [{device} {tag}] rc={result.returncode}\n{result.stderr[-2000:]}")
        return None
    fallback = "falling back" in result.stderr or "CUDA" in result.stderr and "fallback" in result.stderr
    events = telemetry(outdir)
    phases = events.get("phases", {})
    done = events.get("done", {})
    dispatch = events.get("dispatch", {})
    row = {
        "device": dispatch.get("device") or device,
        "registration_s": phases.get("phase_registration_s"),
        "setup_s": phases.get("phase_setup_s"),
        "wall_s": done.get("elapsed_s"),
        "vram_free_mb": dispatch.get("vram_free_mb"),
        "stderr_fallback_noticed": fallback,
    }
    print(f"{device:5s} {tag}: registration={row['registration_s']:.3f}s "
          f"setup={row['setup_s']:.3f}s wall={row['wall_s']:.3f}s "
          f"vram_free={row['vram_free_mb']}MiB fallback={fallback}")
    return row


def main() -> int:
    idle, reason = gpu_idle()
    print(f"GPU idle: {idle} ({reason})")
    if not idle:
        print("ABORT: GPU busy — bench not run (strictly sequential discipline).")
        return 2
    print(f"frames: {FRAMES} ({sum(1 for _ in FRAMES.iterdir() if _.suffix.lower() in ('.fit', '.fits'))} files)")
    rows = []
    for device in ("cpu", "cuda"):
        for tag in ("r1", "r2"):
            row = run(device, tag)
            if row:
                rows.append(row)
    if not rows:
        print("no successful runs")
        return 1
    OUT_ROOT.joinpath("phase4_results.json").write_text(
        json.dumps({"run_date": "2026-11-06", "rows": rows}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
