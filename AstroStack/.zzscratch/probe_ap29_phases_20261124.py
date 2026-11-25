# AP-29 (card 157): 100-frame WALL PHASE BREAKDOWN -- measure first, no optimisation.
#
# The user's phase contract: non-overlapping phases summing to ~100% of the
# wall: pre-analysis & quality gate | engine (its own internals: inspect /
# ramp / normalize / filter / registration / setup / combine) | post-stack
# (services + self-check + writes).  Siril is re-run FRESH both rounds (S29:
# never score against a cached competitor figure), interleaved with ours to
# cancel hardware drift (cards 55/103/126).
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("D:/tapcode/AstroStack")
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FRAMES = Path("D:/tmp/bench_ap29/in")
WORK = Path("D:/tmp/ap29_probe")
SIRIL = r"C:\Program Files\Siril\bin\siril-cli.exe"
N_ROUNDS = 2

SIRIL_SCRIPT = """requires 1.2.0
link m45
register m45 -2pass
seqapplyreg m45
stack r_m45 rej 3 3 -norm=addscale
"""


def run_ours(round_i: int) -> dict:
    out = WORK / f"ours_r{round_i}.fits"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "astrostack.cli", "process", str(FRAMES),
         "-o", str(out)], capture_output=True, text=True, timeout=2400,
        env=dict(__import__("os").environ,
                 PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1",
                 TEMP="D:/tmp", TMP="D:/tmp", TMPDIR="D:/tmp"))
    wall = time.perf_counter() - t0
    plan = json.loads((WORK / f"ours_r{round_i}.plan.json")
                      .read_text(encoding="utf-8"))
    act = plan.get("actuals", {})
    # the engine's internal phases from the telemetry JSONL beside the output
    eng = {}
    for j in [WORK / ".astrostack-telemetry.jsonl"]:
        for line in j.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("event") == "phases" and e.get("n_frames") == 100:
                eng = {k: round(float(v), 3) for k, v in e.items()
                       if k.endswith("_s")}
    return {"wall_s": round(wall, 2), "actuals": act, "engine_phases_s": eng,
            "streamed": act.get("streamed") or plan.get("estimate", {}).get("streamed"),
            "peak_ram_mb": act.get("peak_ram_mb")}


def run_siril(round_i: int) -> float:
    seq = WORK / f"seq_r{round_i}"
    if seq.exists():
        for f in seq.iterdir():
            f.unlink()
    seq.mkdir(parents=True, exist_ok=True)
    files = sorted(FRAMES.glob("*.fit"))
    for i, f in enumerate(files[:100]):
        dst = seq / f"m45_{i:05d}.fit"
        try:
            os.link(f, dst)                 # hardlink (no privilege needed)
        except OSError:
            import shutil
            shutil.copy(f, dst)
    script = WORK / f"siril_r{round_i}.ssf"
    script.write_text(SIRIL_SCRIPT, encoding="utf-8")
    t0 = time.perf_counter()
    r = subprocess.run([SIRIL, "-d", str(seq), "-s", str(script)],
                       capture_output=True, text=True, timeout=2400)
    (WORK / f"siril_r{round_i}.log").write_text(
        (r.stdout or "")[-2000:] + (r.stderr or "")[-2000:], encoding="utf-8")
    return round(time.perf_counter() - t0, 2)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(N_ROUNDS):
        print(f"[round {i}] ours ...", flush=True)
        ours = run_ours(i)
        print(f"[round {i}] siril ...", flush=True)
        siril = run_siril(i)
        rows.append({"round": i, "ours": ours, "siril_s": siril})
        print(f"  ours wall {ours['wall_s']} s | siril {siril} s", flush=True)
    (WORK / "ap29_phases.json").write_text(
        json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(rows, indent=1)[:2000])


if __name__ == "__main__":
    main()
