"""Wait for an idle GPU, then run the sigma-divergence probes sequentially.

Strictly-sequential GPU discipline: this script itself never touches the
GPU; it polls nvidia-smi until no foreign compute app is active and
utilization < 5 %, then launches the probes (which perform their own idle
check at entry and self-skip if the GPU became busy again). Outputs are
logged next to the scripts.

Run:  py -3.13 reports/perf_cpu_gpu/wait_gpu_then_probe.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBES = [
    (REPO / "reports/perf_cpu_gpu/probe_sigma_divergence.py", "probe_sigma_divergence.log"),
    (REPO / "reports/perf_cpu_gpu/probe_sigma_e2e_canary.py", "probe_canary_gpu.log"),
]


def gpu_idle() -> tuple[bool, str]:
    own_pid = str(__import__("os").getpid())
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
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


def main() -> int:
    print(f"waiting for idle GPU (poll every 30s) at {time.strftime('%H:%M:%S')}")
    while True:
        idle, reason = gpu_idle()
        if idle:
            print(f"GPU idle at {time.strftime('%H:%M:%S')} — running probes")
            break
        time.sleep(30)
    for script, logname in PROBES:
        log = script.with_name(logname)
        print(f"running {script.name} -> {log}")
        with open(log, "w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(REPO),
                stdout=fh, stderr=subprocess.STDOUT,
                timeout=60 * 20,
            )
        print(f"{script.name} exit={proc.returncode}")
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
