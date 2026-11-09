#!/usr/bin/env python
"""Aggregate N per-seed Alcyone battery reports (conference D7).

Usage::

    PYTHONPATH=src py -3.13 scripts/aggregate_battery.py \
        --battery D:/tapcode/astro_models/runB/battery_v2.json \
                  D:/tapcode/astro_models/run_s1/battery.json \
        --out D:/tapcode/astro_models/battery_5seeds.json

Exit codes: 0 = every gate passed in every seed; 1 = not (pending gates
count as not passed); 2 = malformed input.

The aggregation rules (median, Bessel std, no best-of-k) live in the pure
core ``astrostack.ai.battery_report`` — this script only does I/O + a
human-readable table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from astrostack.ai.battery_report import summarize


def _fmt(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}g}"


def _print_table(summary: dict, labels: list[str]) -> None:
    print(f"seeds: {summary['n_seeds']}  ({', '.join(labels)})")
    print(f"\n{'metric':<34} {'median':>10} {'std':>10} "
          f"{'min':>10} {'max':>10}  n")
    for key, stats in summary["metrics"].items():
        print(f"{key:<34} {_fmt(stats['median']):>10} {_fmt(stats['std']):>10} "
              f"{_fmt(stats['min']):>10} {_fmt(stats['max']):>10}  {stats['n']}")
    print(f"\n{'gate':<24} {'pass':>6} {'fail':>6} {'pending':>8}  all_pass")
    for key, gate in summary["gates"].items():
        print(f"{key:<24} {gate['pass']:>6} {gate['fail']:>6} "
              f"{gate['pending']:>8}  {gate['all_pass']}")
    verdict = "PASS" if summary["aggregate_pass"] else "FAIL"
    print(f"\naggregate_pass = {verdict}"
          f"  (decided_pass={summary['decided_pass']})")
    if summary["gates_pending"]:
        print("pending gates (cannot claim pass): "
              + ", ".join(summary["gates_pending"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--battery", type=Path, nargs="+", required=True,
                    help="per-seed battery JSON reports (one per seed)")
    ap.add_argument("--label", nargs="+", default=None,
                    help="seed labels (default: file parent directory)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the aggregated JSON here")
    args = ap.parse_args(argv)

    reports, labels = [], []
    for path in args.battery:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: cannot read {path}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(data, dict):
            print(f"ERROR: {path} is not a battery report object",
                  file=sys.stderr)
            return 2
        reports.append(data)
        labels.append(path.parent.name or path.stem)

    if args.label:
        if len(args.label) != len(reports):
            print("ERROR: --label count must match --battery count",
                  file=sys.stderr)
            return 2
        labels = list(args.label)

    summary = summarize(reports, labels=labels)
    summary["sources"] = [str(p) for p in args.battery]
    _print_table(summary, labels)

    if args.out:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0 if summary["aggregate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
