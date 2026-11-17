"""AP-21 / Chronos measurement: how many times is one frame actually read?

Law D4: a frame is read once and every statistic rides that stream.  This probe
counts every pixel read through ``fits_stack._read_tile`` during one `stack_fits`
run, names the astrostack call site that asked for it, and reports bytes moved
against bytes on disk -- so duplication is measured instead of argued.

Measurement hygiene this file is required to obey (each of these produced a wrong
number in an earlier version):
1. **isolated output dirs per run** -- the registration cache is keyed by the
   session, so a second run in the same dir silently skips the whole pre-pass
   (it once reported equalise as "-36 % faster", which was pure cache reuse);
2. **interleaved A/B repeats, median reported** -- the first run pays cold
   OS-cache and compile costs;
3. **reads are the primary evidence, wall time secondary** -- read counts are
   deterministic, timing on this machine is not.
4. scratch goes to ``TMPDIR`` (D: drive here; C: is nearly full).

Usage:
    TMPDIR=D:/tapcode/AstroStack/.zzscratch PYTHONPATH=src PYTHONUTF8=1 py -3.13 \
        scripts/probe_frame_read_multiplicity_20261117.py "bench_siril/in/*.fit" 4 3
"""
from __future__ import annotations

import glob
import os
import statistics
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import astrostack.fits_stack as fs  # noqa: E402

HERE = Path(__file__).name
WRAPPERS = {"_read_tile", "counted_read_tile", "_call_site", "_read_bytes"}


def _call_site() -> str:
    """Nearest caller of _read_tile, INSIDE astrostack (fits_stack.py included).

    The first version skipped every frame from fits_stack.py to avoid counting
    the wrapper -- but that file is where all the real call sites live, so every
    read was attributed to "?" and the map was useless.
    """
    for frame in reversed(traceback.extract_stack()[:-2]):
        fn = Path(frame.filename).name
        if fn == HERE or frame.name in WRAPPERS:
            continue
        if "site-packages" in frame.filename:
            continue
        return f"{fn}:{frame.name}:{frame.lineno}"
    return "?"


def one_run(paths: list[str], *, equalize: bool, workers: int) -> dict:
    work = Path(tempfile.mkdtemp(prefix="probe_read_"))   # honours TMPDIR
    out = work / "master.fits"
    reads: Counter[str] = Counter()
    sites: Counter[str] = Counter()
    moved: defaultdict[str, int] = defaultdict(int)

    orig = fs._read_tile
    names = {Path(p).name: p for p in paths}

    def counted(path, y_start, y_end, *a, **kw):
        data = orig(path, y_start, y_end, *a, **kw)
        key = names.get(Path(str(path)).name)
        if key is not None:
            reads[key] += 1
            moved[key] += int(np.size(data)) * 4
            sites[_call_site()] += 1
        return data

    fs._read_tile = counted
    try:
        t0 = time.perf_counter()
        fs.stack_fits(paths, str(out), register_grbg=True, device="cpu",
                      workers=workers, tile_mb=64, combine="median",
                      normalize="addscale", equalize_cfa=equalize, overwrite=True)
        wall = time.perf_counter() - t0
    finally:
        fs._read_tile = orig

    per = [reads[p] for p in paths]
    return {"wall": wall, "reads": per, "bytes": sum(moved.values()),
            "sites": dict(sites)}


def main(glob_str: str, n_frames: int, repeats: int, workers: int) -> None:
    paths = sorted(glob.glob(glob_str))[:n_frames]
    if not paths:
        raise SystemExit(f"no frames match {glob_str!r}")
    disk = sum(Path(p).stat().st_size for p in paths)
    one_frame_mb = Path(paths[0]).stat().st_size / 1e6
    print(f"{len(paths)} frames | {disk / 1e6:.1f} MB on disk ({one_frame_mb:.1f} MB/frame) "
          f"| CPU, workers={workers}, tile_mb=64")
    print(f"scratch under: {tempfile.gettempdir()}")

    runs: dict[bool, list[dict]] = {False: [], True: []}
    for rep in range(repeats):                 # interleaved, not blocked
        for eq in (False, True):
            runs[eq].append(one_run(paths, equalize=eq, workers=workers))
        print(f"  repeat {rep + 1}/{repeats} done", flush=True)

    for eq in (False, True):
        best = max(runs[eq], key=lambda r: -min(r["reads"]))   # reads identical anyway
        walls = [r["wall"] for r in runs[eq]]
        reads = {tuple(r["reads"]) for r in runs[eq]}
        print(f"\n=== equalize_cfa={eq}: wall median {statistics.median(walls):6.2f} s "
              f"(runs {[round(x, 1) for x in walls]})")
        print(f"  reads/frame (deterministic across repeats: {len(reads) == 1}): "
              f"{sorted(reads)[0] if len(reads) == 1 else reads}")
        n_med = int(np.median([x for r in runs[eq] for x in r["reads"]]))
        moved = statistics.median([r["bytes"] for r in runs[eq]]) / 1e6
        print(f"  {n_med} reads/frame | {moved:7.1f} MB moved = "
              f"{moved / (disk / 1e6):4.1f}x the bytes on disk")
        print("  call sites (reads each):")
        agg: Counter[str] = Counter()
        for r in runs[eq]:
            agg.update(r["sites"])
        for site, c in agg.most_common(9):
            print(f"    {c / repeats:6.1f}  {site}")

    a = statistics.median([r["wall"] for r in runs[False]])
    b = statistics.median([r["wall"] for r in runs[True]])
    ra = int(np.median([x for r in runs[False] for x in r["reads"]]))
    rb = int(np.median([x for r in runs[True] for x in r["reads"]]))
    print(f"\n=== Chronos budget")
    print(f"  equalise: {ra} -> {rb} reads/frame ({rb - ra:+d}), "
          f"wall {a:.2f} -> {b:.2f} s ({(b / a - 1) * 100:+.1f} %), "
          f"{(b - a) / len(paths) * 1000:+.0f} ms/frame")
    print(f"  D4 says 1 read of the pixel data for statistics + the combine pass; "
          f"today every frame is read {ra} times without equalise.")


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "bench_siril/in/*.fit"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    wk = int(os.environ.get("PROBE_WORKERS", "1"))
    main(g, n, reps, wk)
