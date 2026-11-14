#!/usr/bin/env python
"""Managed Google-Drive download with skip-if-exists (card 56 data prep).

Lists the public drive folder once via ``gdown --folder --json`` and
downloads only files that are not already present on disk (size > 0).
Safe to re-run: existing files are never re-fetched.

Usage:
    py -3.13 scripts/download_drive.py
        [--drive-url URL]
        [--root D:\\tapcode\\astro_drive_data]
        [--max-files N]   # eyeball limit (0 = no limit)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "1icMSbZkwyqmccExxTG62lnjN71VK0Jzd?usp=sharing"
)
GDOWN = [sys.executable, "-m", "gdown"]


def _list_remote(url: str) -> list[dict]:
    out = subprocess.run(
        GDOWN + ["--folder", "--json", url],
        capture_output=True, text=True, timeout=300, check=True,
    ).stdout
    return json.loads(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-url", default=FOLDER_URL)
    ap.add_argument("--root", type=Path,
                    default=Path("D:/tapcode/astro_drive_data"))
    ap.add_argument("--max-files", type=int, default=0)
    args = ap.parse_args()

    root = args.root / "astro img"  # mirror existing partial layout
    root.mkdir(parents=True, exist_ok=True)

    items = _list_remote(args.drive_url)
    print(f"remote listing: {len(items)} files")

    skipped = downloaded = failed = 0
    for i, it in enumerate(items, 1):
        if args.max_files and i > args.max_files:
            break
        rel = Path(it["path"])
        target = root / rel
        if target.exists() and target.stat().st_size > 0:
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            GDOWN + [it["url"], "-O", str(target), "-q"],
            capture_output=True, text=True, timeout=600,
        )
        if r.returncode == 0 and target.exists() and target.stat().st_size > 0:
            downloaded += 1
        else:
            failed += 1
            print(f"FAIL {rel}: {r.stderr.strip()[:200]}")
        if i % 250 == 0:
            print(f"  progress {i}/{len(items)} "
                  f"(dl={downloaded} skip={skipped} fail={failed})")

    print(f"DONE downloaded={downloaded} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
