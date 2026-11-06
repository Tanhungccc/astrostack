"""PR1 combine-phase A/B probe (card 39 §4.2; temporary until perf/).

Times the canary-30 combine phase (warp + accumulate, telemetry
``done.phase_combine_s``) and the E2E wall clock for:

- ``old``: pre-PR1 host route (``ASTROSTACK_WARP_DEVICE=0`` — fused_grbg_batch
  with the B-spline map_coordinates warp + D2H download + H2D re-upload),
- ``new``: PR1 semi-fused device warp (``ASTROSTACK_WARP_DEVICE`` unset).

Every measured run is a fresh CLI subprocess (probe-mirrors-production, R30,
bench_canary.py conventions), ``ASTROSTACK_CUDA_BATCH=8`` pinned (R07),
min-of-3 after one excluded warmup run per arm, GPU-idle nvidia-smi gate
(R16) — busy => exit 2 with no partial verdict.

Acceptance (ADR 32 T2 entry gate): combine >= 2x (<= 9.25 s vs the 18.5 s
baseline) AND E2E not slower.

Usage:
    py -3.13 reports/research_20261106/probe_pr1_combine_phase.py
        [--runs 3] [--frames-dir DIR] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from bench_canary import CANARY_FRAMES, build_env, cli_command, gpu_idle  # noqa: E402

ARM_ENV_KEYS = {
    "old": {"ASTROSTACK_WARP_DEVICE": "0"},
    "new": {},
}
COMBINE_BASELINE_S = 18.5  # digest 05 §1 canary-30 combine phase
E2E_BASELINE_S = 26.1      # digest 05 §1 canary-30 E2E wall (upper bound)
DEFAULT_OUT = REPO / "reports" / "perf_cpu_gpu" / "pr1_combine_phase.json"
RUN_ROOT = REPO / "reports" / "perf_cpu_gpu" / "pr1_combine_phase"


def telemetry_phase(outdir: Path) -> dict:
    """Parse one run's telemetry: combine phase + fallback/warp events."""
    log = outdir / ".astrostack-telemetry.jsonl"
    phase_combine_s = None
    warp_events: list[dict] = []
    fallbacks = 0
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = event.get("event")
            if name == "done":
                phase_combine_s = float(event.get("phase_combine_s") or 0.0)
            elif name == "gpu_warp_kernel":
                warp_events.append(event)
            elif name in ("gpu_fallback", "oom_fallback", "method_fallback"):
                fallbacks += 1
    return {
        "phase_combine_s": phase_combine_s,
        "fallbacks": fallbacks,
        "warp_events": warp_events,
    }


def run_arm(arm: str, frames: Path, runs: int, tag: str) -> list[dict]:
    """One warmup + ``runs`` measured fresh-subprocess CLI runs."""
    env = build_env()
    env.update(ARM_ENV_KEYS[arm])
    rows: list[dict] = []
    total = runs + 1  # warmup first, excluded
    for index in range(total):
        outdir = RUN_ROOT / f"{arm}_{tag}_r{index}"
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / "stack.fits"
        cmd = cli_command("cuda", frames, out)
        start = time.perf_counter()
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            cmd, capture_output=True, text=True, env=env, cwd=str(REPO),
            timeout=900,
        )
        wall = time.perf_counter() - start
        stats = telemetry_phase(outdir)
        row = {
            "arm": arm,
            "run": index,
            "warmup": index == 0,
            "ok": proc.returncode == 0,
            "wall_s": round(wall, 3),
            **stats,
        }
        if proc.returncode != 0:
            row["error"] = (proc.stderr or "")[-1500:]
        rows.append(row)
        kind = "warmup" if row["warmup"] else f"r{index}"
        print(
            f"{arm:4s} {kind:6s}: wall={wall:6.2f}s "
            f"combine={stats['phase_combine_s']}s "
            f"fallbacks={stats['fallbacks']}",
            flush=True,
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    measured = [r for r in rows if r["ok"] and not r["warmup"]]
    combines = sorted(r["phase_combine_s"] for r in measured if r["phase_combine_s"])
    walls = sorted(r["wall_s"] for r in measured)
    return {
        "ok_runs": len(measured),
        "combine_min_s": combines[0] if combines else None,
        "combine_median_s": combines[len(combines) // 2] if combines else None,
        "wall_min_s": walls[0] if walls else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PR1 combine-phase A/B probe")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--frames-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    frames = Path(args.frames_dir) if args.frames_dir else CANARY_FRAMES
    if not frames.is_dir() or not any(frames.glob("*.fit*")):
        print(f"ABORT: canary fixture missing: {frames}", file=sys.stderr)
        return 2
    idle, reason = gpu_idle()
    if not idle:
        print(f"ABORT: GPU busy — no partial verdict ({reason})", file=sys.stderr)
        return 2

    results = {
        "schema": 1,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "fixture": str(frames),
        "n_frames": len(list(frames.glob("*.fit*"))),
        "runs_per_arm": args.runs,
        "env": {"ASTROSTACK_CUDA_BATCH": "8", "old": "ASTROSTACK_WARP_DEVICE=0"},
        "baselines_s": {"combine": COMBINE_BASELINE_S, "e2e": E2E_BASELINE_S},
        "arms": {},
    }
    for arm in ("old", "new"):
        rows = run_arm(arm, frames, args.runs, tag=time.strftime("%H%M%S"))
        results["arms"][arm] = {"rows": rows, **summarize(rows)}

    old = results["arms"]["old"]
    new = results["arms"]["new"]
    verdict = "FAIL"
    if old["combine_min_s"] and new["combine_min_s"]:
        speedup = old["combine_min_s"] / new["combine_min_s"]
        results["combine_speedup"] = round(speedup, 3)
        # T2 entry gate (ADR 32): combine >= 2x AND E2E not slower than the
        # same-session old arm.  The digest-05 absolute baselines are
        # context (recorded below), not gates: this host's timing state
        # differs from the digest-05 session (old arm measured 28 s here).
        combine_ok = new["combine_min_s"] <= COMBINE_BASELINE_S / 2.0
        e2e_ok = (
            new["wall_min_s"] is not None
            and old["wall_min_s"] is not None
            and new["wall_min_s"] <= old["wall_min_s"] + 0.5
        )
        results["combine_gate"] = {
            "target_max_s": COMBINE_BASELINE_S / 2.0,
            "new_min_s": new["combine_min_s"],
            "pass": combine_ok,
        }
        results["e2e_gate"] = {
            "old_min_s": old["wall_min_s"],
            "new_min_s": new["wall_min_s"],
            "not_slower": e2e_ok,
            "digest05_baseline_s": E2E_BASELINE_S,
        }
        verdict = "PASS" if (combine_ok and e2e_ok) else "FAIL"
        print(f"combine speedup: {speedup:.2f}x  (gate >= 2x: {combine_ok})")
        print(
            f"e2e: old {old['wall_min_s']:.2f}s -> new {new['wall_min_s']:.2f}s "
            f"(not slower: {e2e_ok})"
        )
    results["verdict"] = verdict

    out_path = Path(args.out) if args.out else DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"verdict: {verdict} -> {out_path}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
