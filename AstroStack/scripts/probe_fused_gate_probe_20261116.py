"""Card 49 probe: can the fused route arbitrate star support from a *decimated*
device probe instead of downloading whole planes?

Context (card 48b, N-48b)
------------------------
The star-support gate (``astrostack.registration.support``) arbitrates
``translation`` shifts on the host, over the superpixel green plane.  On the
tiled GPU route that plane is already downloaded for other reasons, so the gate
is free there.  The **fused** device route never brings pixels to the host: it
correlates on device and warps on device, so applying the gate as-is would mean
one full-plane download per frame (for a 4656x3512 mosaic the superpixel plane
is 2328x1756 float32 = 16.3 MB/frame).  That is what
``warn_fused_gate_not_applied`` currently refuses to pay, and why the fused
header stamps ``REGGATE=NOT_APPLIED``.

Question this probe answers
---------------------------
If the device reduces the plane to a coarse probe (block-mean or stride) and
downloads only that, does the arbitration still (a) separate the collapsed pairs
from the good ones the way card 48 measured, and (b) pick the same winning
shift within ~1 px?  Two decimation families, several decimation factors and
several tolerances, all compared against the native-scale arbitration -- the
answer card 48 validated on real data.

Units
-----
``1 superpixel = 2 full-resolution pixels``; decimating by ``s`` makes
``1 probe unit = 2*s full-resolution pixels``.  Tolerances are therefore given
here in *full-resolution* pixels and divided by ``2*s`` before being handed to
the gate, which always works in the units of the plane it is given.

Read-only: no production module is modified by this script.

Reproduce
---------
    PYTHONPATH=src PYTHONUTF8=1 py -3.13 \
        scripts/probe_fused_gate_probe_20261116.py \
        --name helix_s25 --stride 25 --max-pairs 12 \
        --frames "D:/tapcode/AstroStack/bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
        --json C:/Users/LENOVO/AppData/Local/Temp/card49_helix.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

FULL_RES_PER_SUPERPIXEL = 2.0  # cfa.grbg_green_superpixels halves both axes


# --------------------------------------------------------------------------
# production input chain (identical to card 48's probe) + probe construction
# --------------------------------------------------------------------------
def green_from_frame(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from astrostack import cfa
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.fits_stack import _bayer_pattern, _read_image

    mosaic = _read_image(path, shape)
    pattern = _bayer_pattern(path) or "GRBG"
    mosaic = cfa.convert_pattern_to_grbg(np.asarray(mosaic, np.float32), pattern)
    mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
    return cfa.grbg_green_superpixels(mosaic)


def decimate(plane: np.ndarray, s: int, family: str) -> np.ndarray:
    """Reduce ``plane`` by an integer factor ``s`` (probe construction).

    ``boxmean`` is what the device would do (a block reduction, no aliasing);
    ``stride`` is the cheap ``arr[::s, ::s]`` slice a caller might be tempted to
    use, which *samples* instead of averaging and therefore throws flux away.
    """
    if s <= 1:
        return plane
    if family == "stride":
        return np.ascontiguousarray(plane[::s, ::s])
    if family != "boxmean":
        raise ValueError(f"unknown family {family!r}")
    height, width = plane.shape
    rows, cols = height // s, width // s
    return np.ascontiguousarray(
        plane[: rows * s, : cols * s].reshape(rows, s, cols, s).mean(axis=(1, 3))
    )


def probe_bytes(plane_shape: tuple[int, int], s: int) -> int:
    """Bytes crossing PCIe per frame for one decimated probe (float32).

    Both families reduce on device, so only the probe itself is transferred.
    """
    rows, cols = plane_shape
    return (int(rows) // s) * (int(cols) // s) * 4


# --------------------------------------------------------------------------
# one pair, every option
# --------------------------------------------------------------------------
def arbitrate_on(plane_ref, plane_mov, dx_unit, dy_unit, *, tol_px,
                 max_stars: int = 120, k_sigma: float = 6.0):
    from astrostack.registration.support import SupportGateParams, arbitrate

    params = SupportGateParams(tol_px=tol_px, max_stars=max_stars, k_sigma=k_sigma)
    started = time.perf_counter()
    verdict = arbitrate(plane_ref, plane_mov, dx_unit, dy_unit, params=params)
    return verdict, time.perf_counter() - started


def _shift_full_res(verdict, unit: float):
    """Winning shift in full-resolution pixels, or None when nothing wins."""
    shift = verdict.shift if verdict.state == "override" else None
    if shift is None:
        return None
    return (float(shift[0]) * unit, float(shift[1]) * unit)


def measure_pair(reference: np.ndarray, moving: np.ndarray, *, tol_list,
                 options: list[tuple[int, str]], max_stars: int,
                 k_sigma: float) -> dict:
    """Baseline = native superpixel arbitration (the card-48 validated answer)."""
    from astrostack import cfa

    est = cfa.estimate_translation_hierarchical(reference, moving)
    unit0 = FULL_RES_PER_SUPERPIXEL
    base, base_dt = arbitrate_on(reference, moving, est.dx, est.dy, tol_px=2.0,
                                 max_stars=max_stars, k_sigma=k_sigma)
    base_shift = _shift_full_res(base, unit0)
    row = {
        "phase_shift_full": [round(est.dx * unit0, 3), round(est.dy * unit0, 3)],
        "baseline": {
            "state": base.state,
            "support": round(base.support, 4),
            "best_support": round(base.best.support, 4) if base.best else None,
            "best_key": base.best_key,
            "shift_full": None if base_shift is None
            else [round(base_shift[0], 3), round(base_shift[1], 3)],
            "n_ref": base.accepted.n_ref,
            "ms": round(base_dt * 1e3, 1),
        },
        "options": [],
    }
    for s, family in options:
        pref = decimate(reference, s, family)
        pmov = decimate(moving, s, family)
        unit = unit0 * s
        for tol_full in tol_list:
            verdict, dt = arbitrate_on(
                pref, pmov, est.dx / s, est.dy / s, tol_px=tol_full / unit,
                max_stars=max_stars, k_sigma=k_sigma)
            shift = _shift_full_res(verdict, unit)
            delta = None
            if shift is not None and base_shift is not None:
                delta = float(np.hypot(shift[0] - base_shift[0],
                                       shift[1] - base_shift[1]))
            row["options"].append({
                "s": s, "family": family, "tol_full_px": tol_full,
                "state": verdict.state,
                "support": round(verdict.support, 4),
                "best_support": round(verdict.best.support, 4) if verdict.best else None,
                "best_key": verdict.best_key,
                "shift_full": None if shift is None else [round(shift[0], 3),
                                                          round(shift[1], 3)],
                "delta_vs_baseline_px": None if delta is None else round(delta, 3),
                "n_ref": verdict.accepted.n_ref,
                "n_mov": verdict.accepted.n_mov,
                "bytes_per_frame": probe_bytes(reference.shape, s),
                "ms": round(dt * 1e3, 1),
            })
    return row


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate(rows: list[dict], options: list[tuple[int, str]],
              tol_list: list[float]) -> list[dict]:
    """Per option: does the probe reproduce the baseline arbitration, and cheaply?"""
    out = []
    for s, family in options:
        for tol in tol_list:
            cells = []  # (row, option) for this setting
            for row in rows:
                for opt in row["options"]:
                    if (opt["s"] == s and opt["family"] == family
                            and opt["tol_full_px"] == tol):
                        cells.append((row, opt))
            if not cells:
                continue
            states: dict[str, int] = {}
            for _, opt in cells:
                states[opt["state"]] = states.get(opt["state"], 0) + 1
            flips = sum(1 for row, opt in cells
                        if opt["state"] != row["baseline"]["state"])
            base_ovr = [c for c in cells if c[0]["baseline"]["state"] == "override"]
            agreed = sum(1 for row, opt in base_ovr if opt["state"] == "override")
            collapsed = [c for c in cells if row["baseline"]["support"] < 0.25]
            caught = sum(1 for row, opt in collapsed
                         if opt["state"] in ("override", "unreliable"))
            deltas = [opt["delta_vs_baseline_px"] for _, opt in cells
                      if opt["delta_vs_baseline_px"] is not None]
            stars = [opt["n_ref"] for _, opt in cells]
            out.append({
                "s": s, "family": family, "tol_full_px": tol,
                "pairs": len(cells),
                "states": states,
                "state_flips_vs_baseline": flips,
                "override_agreement": agreed,
                "overrides_in_baseline": len(base_ovr),
                "collapsed_pairs": len(collapsed),
                "collapsed_caught": caught,
                "max_delta_px": None if not deltas else round(max(deltas), 3),
                "median_delta_px": None if not deltas else round(
                    float(np.median(deltas)), 3),
                "min_stars_seen": int(min(stars)),
                "median_stars": round(float(np.median(stars)), 1),
                "bytes_per_frame": cells[0][1]["bytes_per_frame"],
                "median_gate_ms": round(float(np.median(
                    [opt["ms"] for _, opt in cells])), 1),
            })
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True, help="glob of raw light frames")
    ap.add_argument("--name", default="field")
    ap.add_argument("--stride", type=int, default=25,
                    help="frame index step for pairs (session-scale dither)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-pairs", type=int, default=12)
    ap.add_argument("--scales", default="2,4",
                    help="probe decimation factors, comma separated (1 = native)")
    ap.add_argument("--families", default="boxmean,stride")
    ap.add_argument("--tols", default="2,4,6",
                    help="matching tolerance in FULL-RESOLUTION pixels")
    ap.add_argument("--max-stars", type=int, default=120)
    ap.add_argument("--k-sigma", type=float, default=6.0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    scales = [int(v) for v in args.scales.split(",")]
    families = args.families.split(",")
    options = [(s, fam) for fam in families for s in scales]
    tol_list = [float(v) for v in args.tols.split(",")]

    from astropy.io import fits

    paths = sorted(Path(p) for p in glob.glob(args.frames))
    if len(paths) < args.stride + 1:
        print(f"need more frames (found {len(paths)})", file=sys.stderr)
        return 2
    with fits.open(paths[0], memmap=False) as hdul:
        shape = tuple(int(v) for v in hdul[0].data.shape[:2])

    cache: dict[Path, np.ndarray] = {}

    def plane(path: Path) -> np.ndarray:
        if path not in cache:
            cache[path] = green_from_frame(path, shape).astype(np.float32,
                                                               copy=False)
        return cache[path]

    pairs = []
    first = paths[args.offset]
    for i in range(args.offset + args.stride, len(paths), args.stride):
        if len(pairs) >= args.max_pairs:
            break
        pairs.append((first, paths[i]))
    if not pairs:
        print("no pairs for that stride/offset", file=sys.stderr)
        return 2

    print(f"[{args.name}] {len(pairs)} pairs, options={options}, "
          f"tol(full-px)={tol_list}", flush=True)
    rows = []
    for index, (ref_path, mov_path) in enumerate(pairs):
        started = time.perf_counter()
        reference = plane(ref_path)
        moving = plane(mov_path)
        row = measure_pair(reference, moving, tol_list=tol_list, options=options,
                           max_stars=args.max_stars, k_sigma=args.k_sigma)
        row["pair"] = index
        row["moving"] = mov_path.name
        row["load_ms"] = round((time.perf_counter() - started) * 1e3, 1)
        row["plane_shape"] = list(reference.shape)
        rows.append(row)
        b = row["baseline"]
        print(f"  pair {index:02d} {mov_path.name[:22]:24s} {b['state']:>11s} "
              f"sup={b['support']:.3f} stars={b['n_ref']} best={b['best_key']} "
              f"({row['load_ms']:.0f} ms)", flush=True)
        if index > 0:
            cache.pop(ref_path, None)  # reference plane stays cached for the run

    summary = aggregate(rows, options, tol_list)
    print(f"\n[{args.name}] option sweep (baseline = native superpixel arbitration)")
    print("s  fam      tol  states                            flips  ovr->ovr  "
          "coll  maxDpx  stars min/med  kB/frame  gate ms")
    for r in summary:
        states = " ".join(f"{k}={v}" for k, v in sorted(r["states"].items()))
        print(f"{r['s']:<2} {r['family'][:8]:8s} {r['tol_full_px']:<4.0f} "
              f"{states:<32s} {r['state_flips_vs_baseline']:>4d}  "
              f"{r['override_agreement']:>4d}/{r['overrides_in_baseline']:<5d} "
              f"{r['collapsed_caught']:>3d}/{r['collapsed_pairs']:<5d} "
              f"{str(r['max_delta_px']):>6s}  "
              f"{r['min_stars_seen']:>4d}/{r['median_stars']:<7.1f} "
              f"{r['bytes_per_frame'] / 1024:>8.0f} {r['median_gate_ms']:>7.1f}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"name": args.name, "frames": str(args.frames),
             "stride": args.stride, "scales": scales, "families": families,
             "tol_full_px": tol_list, "rows": rows, "summary": summary},
            indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
