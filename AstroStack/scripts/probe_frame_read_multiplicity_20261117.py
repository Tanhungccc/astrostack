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
5. **wrap EVERY binding of the pixel readers, identity-based** (card 56 §1) --
   patching ``fits_stack._read_tile`` alone missed ``auto_exclusion``'s own
   ``from ... import read_tile``: its whole-frame gate read was invisible and
   the map said 3.01 frame-equivalents when the truth was 4.01.  A monkeypatch
   of one module's name does not see other modules' bindings.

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
from astropy.io import fits  # noqa: E402

HERE = Path(__file__).name
WRAPPERS = {"_read_tile", "counted_read_tile", "_call_site", "_read_bytes"}
READER_ATTRS = ("read_tile", "read_tile_strided", "read_rgb_channel", "read_rgb_tile")


def wrap_all_bindings(make_wrapper):
    """Patch EVERY astrostack binding of the fits_io pixel readers.

    Identity-based (hygiene rule 5): any attribute of any loaded astrostack
    module that IS one of the reader function objects gets its own wrapper.
    Each wrapper calls the ORIGINAL object directly, so overlapping bindings
    (``fits_stack._read_tile`` is ``fits_io.read_tile``) cannot double count.
    Returns an ordered [(module, attr, original)] list for exact restore.
    """
    import astrostack.fits_io as fio

    targets = {getattr(fio, name) for name in READER_ATTRS if hasattr(fio, name)}
    patched = []
    for mod_name, mod in list(sys.modules.items()):
        if mod_name != "astrostack" and not mod_name.startswith("astrostack."):
            continue
        for attr in list(vars(mod)):
            fn = getattr(mod, attr, None)
            if callable(fn) and fn in targets:
                setattr(mod, attr, make_wrapper(fn))
                patched.append((mod_name, attr, fn))
    return patched


def unwrap_all_bindings(patched):
    for mod_name, attr, fn in patched:
        setattr(sys.modules[mod_name], attr, fn)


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
    site_bytes: defaultdict[str, int] = defaultdict(int)

    orig = fs._read_tile
    names = {Path(p).name: p for p in paths}

    def make_counted(orig_fn):
        def counted(*a, **kw):
            data = orig_fn(*a, **kw)
            name = a[0] if a else kw.get("path")
            key = names.get(Path(str(name)).name)
            if key is not None:
                reads[key] += 1
                # keyed by CALL SITE, not by file: the per-site table below looks up
                # site strings, and keying bytes by file made every row print 0.00 eq
                # while only the grand total stayed correct.
                site = _call_site()
                site_bytes[site] += int(np.size(data)) * 4
                sites[site] += 1
            return data
        return counted

    patched = wrap_all_bindings(make_counted)
    try:
        t0 = time.perf_counter()
        fs.stack_fits(paths, str(out), register_grbg=True, device="cpu",
                      workers=workers, tile_mb=64, combine="median",
                      normalize="addscale", equalize_cfa=equalize, overwrite=True)
        wall = time.perf_counter() - t0
    finally:
        unwrap_all_bindings(patched)
    del orig

    per = [reads[p] for p in paths]
    return {"wall": wall, "reads": per, "bytes": sum(site_bytes.values()),
            "site_bytes": dict(site_bytes), "sites": dict(sites)}


def main(glob_str: str, n_frames: int, repeats: int, workers: int) -> None:
    paths = sorted(glob.glob(glob_str))[:n_frames]
    if not paths:
        raise SystemExit(f"no frames match {glob_str!r}")
    disk = sum(Path(p).stat().st_size for p in paths)
    one_frame_mb = Path(paths[0]).stat().st_size / 1e6
    # The honest unit.  A call is not a traversal and bytes-on-disk is not bytes
    # read: FITS stores uint16 (16.6 MB here) while the engine materialises
    # float32 (33.2 MB), so "6.0x the disk" really means 3.0 frame-equivalents.
    # Card 55 §7.2: report both, and let the equivalence decide.
    h, w = fits.getdata(paths[0]).shape[:2]
    frame_eq = h * w
    print(f"{len(paths)} frames | {disk / 1e6:.1f} MB on disk ({one_frame_mb:.1f} MB/frame) "
          f"| {w}x{h} = {frame_eq / 1e6:.2f} Mpx/frame | CPU, workers={workers}, tile_mb=64")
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
        print("  call sites (calls | frame-equivalents per frame):")
        agg: Counter[str] = Counter()
        px: dict[str, int] = defaultdict(int)
        for r in runs[eq]:
            agg.update(r["sites"])
            for site, n in r["site_bytes"].items():
                px[site] += n
        # px[] holds BYTES (float32 = 4 B/px) while frame_eq holds PIXELS.
        # Dividing one by the other reported 0.00 eq and a 4x-inflated TOTAL in
        # the first version of this probe -- the exact unit confusion the card
        # had to correct, so it is corrected here instead of silently.
        denom = frame_eq * 4 * len(paths) * repeats
        for site, c in agg.most_common(9):
            print(f"    {c / repeats:6.1f} calls  {px[site] / denom:5.2f} eq  {site}")
        total_eq = sum(px.values()) / denom
        print(f"  TOTAL {total_eq:.2f} frame-equivalents read per frame"
              f"   (D4 ideal ~1.0 stats + ~1.0 combine; a CALL is not a traversal)")

    a = statistics.median([r["wall"] for r in runs[False]])
    b = statistics.median([r["wall"] for r in runs[True]])
    ra = int(np.median([x for r in runs[False] for x in r["reads"]]))
    rb = int(np.median([x for r in runs[True] for x in r["reads"]]))
    lo = min(min(r["wall"] for r in runs[False]), min(r["wall"] for r in runs[True]))
    hi = max(max(r["wall"] for r in runs[False]), max(r["wall"] for r in runs[True]))
    spread, delta = hi - lo, b - a
    verdict = ("WITHIN NOISE - do not quote it" if abs(delta) < spread else
               ("equalise costs wall" if delta > 0 else "equalise saves wall"))
    mb_off = sum(sum(x["site_bytes"].values()) for x in runs[False]) / len(paths) / repeats / 1e6
    mb_on = sum(sum(x["site_bytes"].values()) for x in runs[True]) / len(paths) / repeats / 1e6
    print(f"\n=== Chronos budget")
    print(f"  reads/frame {ra} -> {rb} ({rb - ra:+d} call) | MB moved/frame "
          f"{mb_off:.1f} -> {mb_on:.1f} ({mb_on - mb_off:+.1f} MB)")
    print(f"  wall medians {a:.2f} -> {b:.2f} s ({100 * delta / a:+.1f} %), "
          f"run-to-run spread {spread:.2f} s -> {verdict}")
    print("  cite the MB/eq figures (deterministic); resolving a ~100 ms/frame effect "
          "needs >=5 interleaved repeats, and blocked repeats have already produced "
          "two false readings here (-36 % from a cache reuse, +8.5 % from cold pages).")


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "bench_siril/in/*.fit"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    wk = int(os.environ.get("PROBE_WORKERS", "1"))
    main(g, n, reps, wk)
