#!/usr/bin/env python
"""Stack local Seestar fields into compact masters (card 56 data prep).

Stages Light_*.fit files via hardlinks (same volume, no copies), runs the
CLI stack per field (dir-based, avoids command-line length limits), then
cleans the stage.  Output: <out_dir>/<name>_master.fits (~100 MB each).

Usage:
    py -3.13 scripts/stack_fields.py \
        --out /d/tapcode/astro_masters \
        --fields "MilkyWay|D:/.../Milky Way" "Eagle|D:/.../Eagle nebula" ...
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

STAGE_ROOT = Path("D:/tapcode/astro_masters/_stage")


def _stage(field: str, src_dir: Path, root: Path) -> Path:
    stage = root / field
    stage.mkdir(parents=True, exist_ok=True)
    n = 0
    _tags = ("stacked", "result", "graxpert", "_rej", "drizzle", "preview")
    for f in sorted(src_dir.glob("*.fit")):
        low = f.name.lower()
        if any(t in low for t in _tags):
            continue  # processed artifacts, not raw lights
        dst = stage / f.name
        if not dst.exists():
            try:
                os.link(f, dst)  # hardlink: same volume, no copy
            except OSError:
                shutil.copy2(f, dst)
        n += 1
    return stage, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("D:/tapcode/astro_masters"))
    ap.add_argument("--fields", nargs="+", required=True,
                    help="NAME|srcdir entries")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    spec = []
    for s in args.fields:
        name, path = s.split("|", 1)
        spec.append((name, Path(path)))
    args.out.mkdir(parents=True, exist_ok=True)

    for name, src in spec:
        out = args.out / f"{name}_master_v2.fits"
        if args.skip_existing and out.exists():
            print(f"[skip] {name}: {out} exists")
            continue
        stage, n = _stage(name, src, STAGE_ROOT)
        print(f"[stack] {name}: {n} light frames staged -> {out}")
        base = [sys.executable, "-m", "astrostack.cli", "stack",
                str(stage), str(out),
                "--register-grbg",
                "--combine", "winsorized-sigma",
                "--sigma-low", "3", "--sigma-high", "3",
                "--overwrite", "--tile-mb", "auto"]
        r = subprocess.run(
            base + ["--registration-model", "similarity"],
            env={**os.environ, "PYTHONPATH": "src"},
            cwd=Path("D:/tapcode/AstroStack"))
        if r.returncode != 0:
            print(f"[warn] {name}: similarity failed (exit {r.returncode}) "
                  f"— falling back to translation")
            r = subprocess.run(
                base + ["--registration-model", "translation"],
                env={**os.environ, "PYTHONPATH": "src"},
                cwd=Path("D:/tapcode/AstroStack"))
        if r.returncode != 0:
            print(f"[FAIL] {name}: cli exit {r.returncode}")
            return r.returncode
        shutil.rmtree(stage, ignore_errors=True)
        qa = subprocess.run(
            [sys.executable, "scripts/qa_master.py", str(out),
             "--preview", str(args.out / f"_qa_{name}_v2.png")],
            cwd=Path("D:/tapcode/AstroStack"),
            env={**os.environ, "PYTHONPATH": "src"},
        )
        print(f"[ok] {name}: {out} ({out.stat().st_size/1e6:.1f} MB) "
              f"qa_exit={qa.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
