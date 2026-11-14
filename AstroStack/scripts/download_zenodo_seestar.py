#!/usr/bin/env python
"""Download & verify Zenodo Seestar datasets (CC BY 4.0 records).

- metadata from api.zenodo.org/records/<id>
- downloads each file to D:/tapcode/astro_drive_data/zenodo/<id>/
- verifies SHA-256, extracts .zip, removes archive after extraction
Usage:
    py -3.13 scripts/download_zenodo_seestar.py 23080220 [22970298 ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path("D:/tapcode/astro_drive_data/zenodo")
API = "https://zenodo.org/api/records/{}"


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AstroStack/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _download(url: str, dest: Path, timeout: int = 300) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "AstroStack/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def process(rec: str, max_gb: float | None = None) -> None:
    out = ROOT / rec
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(_get(API.format(rec)))
    files = meta.get("files", [])
    print(f"[zenodo:{rec}] {len(files)} files", flush=True)
    used = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e9
    for f in files:
        key = f["key"]
        size = f.get("size", 0) / 1e9
        if max_gb is not None and used + size > max_gb:
            print(f"  SKIP {key} (would exceed {max_gb:.0f} GB)", flush=True)
            continue
        dest = out / key
        if dest.exists() and dest.stat().st_size == f.get("size", 0):
            print(f"  exists {key}", flush=True)
            continue
        print(f"  downloading {key} ({size:.1f} GB)", flush=True)
        _download(f["links"]["self"], dest)
        if "checksum" in f and f["checksum"].startswith("sha256:"):
            want = f["checksum"][7:]
            got = _sha256(dest)
            if got != want:
                print(f"  FAIL checksum {key}", flush=True)
                dest.unlink(missing_ok=True)
                sys.exit(2)
        if key.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(dest) as z:
                    z.extractall(out)
                dest.unlink()
                print(f"  extracted {key}", flush=True)
            except Exception as exc:  # pragma: no cover
                print(f"  zip error {key}: {exc}", flush=True)
        used += size
    print(f"[zenodo:{rec}] done", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--max-gb", type=float, default=None)
    args = ap.parse_args()
    for r in args.records:
        process(r, args.max_gb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
