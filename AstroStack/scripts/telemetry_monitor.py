"""Stack data-flow monitor: turn telemetry JSONL into a human-readable
flight-recorder report (like an anti-hack/intrusion dashboard: every stage,
every fallback, every number in one table).

Usage:
    py -3.13 scripts/telemetry_monitor.py <telemetry.jsonl> [--md out.md]

Events understood (telemetry schema):
    phases      pre-dispatch wall times per phase
    dispatch    device / tile_mb / workers / vram_free_mb
    oom_fallback, gpu_fallback   resilience events
    gpu_pool    per-tile pool usage
    weights_auto, normalize_stats  pre-pass outcomes
    done        elapsed_s for the tile loop + write
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
DIM = "\033[2m"
RESET = "\033[0m"


def _fmt_s(v):
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:.2f}s"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--md", default=None, help="also write a markdown report")
    args = ap.parse_args()

    events = []
    with open(args.jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    lines = []
    md = []
    lines.append(f"{CYAN}=== ASTROSTACK FLIGHT RECORDER ==={RESET} {args.jsonl}")
    md.append("# AstroStack flight recorder\n")
    md.append(f"Source: `{args.jsonl}`\n")

    # --- runs: split by dispatch boundaries ---
    runs = []
    current = None
    for ev in events:
        if ev.get("event") == "dispatch":
            if current:
                runs.append(current)
            current = {"dispatch": ev, "phases": None, "fallbacks": [],
                       "prepass": [], "pool": [], "done": None, "other": []}
        elif current is not None:
            k = ev.get("event")
            if k == "phases":
                current["phases"] = ev
            elif k in ("oom_fallback", "gpu_fallback"):
                current["fallbacks"].append(ev)
            elif k in ("weights_auto", "normalize_stats"):
                current["prepass"].append(ev)
            elif k == "gpu_pool":
                current["pool"].append(ev)
            elif k == "done":
                current["done"] = ev
                runs.append(current)
                current = None
            else:
                current["other"].append(ev)
    if current:
        runs.append(current)

    md.append(f"Runs detected: **{len(runs)}**\n")
    for i, run in enumerate(runs, 1):
        d = run["dispatch"]
        ts = d.get("ts", "?")
        lines.append(f"\n{CYAN}--- RUN {i} @ {ts} ---{RESET}")
        md.append(f"\n## Run {i} — {ts}\n")
        md.append("| item | value |\n|---|---|")
        dev = d.get("device", "?")
        dev_s = f"{GREEN}{dev}{RESET}" if dev == "cuda" else f"{YELLOW}{dev}{RESET}"
        lines.append(f"device={dev_s}  tile={d.get('tile_mb')}MB  workers={d.get('workers')}  vram_free={d.get('vram_free_mb')}MB")
        md.append(f"| device | {dev} |")
        md.append(f"| tile_mb / workers | {d.get('tile_mb')} / {d.get('workers')} |")
        md.append(f"| vram_free_mb | {d.get('vram_free_mb')} |")

        p = run["phases"]
        if p:
            phases = ["phase_inspect_s", "phase_filter_s", "phase_weights_s",
                      "phase_normalize_s", "phase_registration_s", "phase_setup_s"]
            total = sum(float(p.get(k) or 0) for k in phases)
            lines.append(f"{DIM}pre-dispatch total {total:.1f}s{RESET}")
            md.append(f"| pre-dispatch total | {total:.1f}s |")
            for k in phases:
                v = float(p.get(k) or 0)
                if v > 0:
                    bar = "#" * max(1, int(v / max(total, 0.01) * 30))
                    lines.append(f"  {k[6:-2]:13s} {v:7.2f}s {DIM}{bar}{RESET}")
                    md.append(f"| {k} | {v:.2f}s |")
            md.append(f"| n_frames / n_jobs | {p.get('n_frames')} / {p.get('n_jobs')} |")
            md.append(f"| method | {p.get('method')} |")

        for ev in run["prepass"]:
            k = ev["event"]
            if k == "weights_auto":
                lines.append(f"auto-weight: {ev.get('zeroed')}/{ev.get('n_frames')} zeroed (clip {ev.get('clip_percentile')}%)")
                md.append(f"| auto-weight zeroed | {ev.get('zeroed')}/{ev.get('n_frames')} |")
            elif k == "normalize_stats":
                lines.append(f"normalize: mode={ev.get('mode')} n={ev.get('n_frames')}")
                md.append(f"| normalize | mode={ev.get('mode')} n={ev.get('n_frames')} |")

        fb = run["fallbacks"]
        if fb:
            for ev in fb:
                k = ev["event"]
                color = YELLOW if k == "oom_fallback" else RED
                lines.append(f"{color}!! {k}: attempt={ev.get('attempt')} tile_mb={ev.get('tile_mb')} dev={ev.get('device', '')}{RESET}")
                md.append(f"| ⚠️ {k} | attempt={ev.get('attempt')} tile_mb={ev.get('tile_mb')} {ev.get('device','')} |")
        else:
            lines.append(f"{GREEN}no fallbacks ✓{RESET}")
            md.append("| fallbacks | none ✓ |")

        if run["pool"]:
            peak = max(float(e.get("used_mb") or 0) for e in run["pool"])
            lines.append(f"gpu_pool peak used: {peak:.0f} MB ({len(run['pool'])} samples)")
            md.append(f"| gpu_pool peak | {peak:.0f} MB |")

        dn = run["done"]
        if dn:
            el = float(dn.get("elapsed_s") or 0)
            lines.append(f"{GREEN}DONE: tile-work+write {el:.1f}s{RESET}")
            md.append(f"| **done elapsed_s** | **{el:.1f}s** |")
        else:
            lines.append(f"{RED}NO done event — run incomplete/aborted{RESET}")
            md.append("| **status** | ⚠️ no done event — aborted |")

    print("\n".join(lines))
    if args.md:
        Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\nmarkdown report: {args.md}")
    return 0


if __name__ == "__main__":
    main()
