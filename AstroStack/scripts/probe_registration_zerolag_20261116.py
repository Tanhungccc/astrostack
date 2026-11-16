#!/usr/bin/env python3
"""Card 48 probe — does production translation registration silently accept
(0, 0) when the sky moved, and can *star support* arbitrate the answer?

READ-ONLY.  Nothing here is imported by the product.  The probe replicates the
input chain and the internals of
``astrostack.cfa.estimate_translation_hierarchical`` (cfa.py:325-420) so every
measured number can be attributed to a line of production code, then scores
candidate gate rules against a measured verdict.

Why this exists
---------------
Three independent field incidents document one mechanism: a static sensor
(fixed-pattern) signal correlates at ZERO lag far above the dithered sky, so
phase correlation reports (0, 0) for frames that really moved 15-80 px, and
stacking them erases every star.

* Eagle/M16, 475 frames, 2026-11-10 — phase (0, 0) for 475/475 frames while the
  true dither had p50 43.7 px; zero-lag surface amplitude 0.25 vs 0.010 at the
  true shift.  Sources: ``cfa.py:237-244`` (``_prefer_star_shift`` docstring),
  ``phase.py:279-292`` (``star_map_image`` docstring), ``fits_stack.py:3167-3172``.
* NGC 7293 LP set, 2026-11-16 (card 47) — 11/19 pairs misregistered, median
  |error| 59.4 px, max 78.6 px; the masters built from them
  (``NGC7293_master{,_v2,_v3}.fits``) contain no stars (peak/sky 1.14-1.75,
  aperture star retention 0.046).
* The defences exist but are deliberately OFF on the CPU path: the star-map
  override needs ``ASTROSTACK_STAR_GUARD=1`` (fits_stack.py:3506-3519 — "it can
  pick a wrong star-map candidate on dense fields, measured 37.9 px
  disagreement on NGC7293"), the star-lattice estimator needs
  ``ASTROSTACK_REG=lattice`` (fits_stack.py:3171-3173 — "off by default while
  it is being validated on every field").

The open question is therefore NOT "add a gate" but **what arbitrates**: on the
same field, phase can say (0,0) and the star map 60 px, and the star map is
itself accused of 37.9 px false positives.  This probe measures, per pair,
(i) the prior-free star-pair support of every competing hypothesis and (ii) the
correlation-surface response at each hypothesis lag, then scores candidate gate
rules against the support-based verdict, across a bad field and control fields.

Metrics and conventions (the probe's parity contract)
-----------------------------------------------------
* Input chain mirrors ``fits_stack._estimate_registrations.read_green``:
  ``_read_image`` -> ``convert_pattern_to_grbg(mosaic, _bayer_pattern(path))``
  -> ``cosmetic_correction(sigma=8.0, warm_fraction=0.0)`` ->
  ``grbg_green_superpixels``.  ``sigma=8.0`` and ``warm_fraction=0.0`` are the
  production defaults (fits_stack.py:3243-3244); saturated-pixel masking is NOT
  applied here because the stale-master reproduction did not have it either.
* Shifts are reported in superpixel units (what the estimator returns) and
  full-resolution pixels (x2 for CFA input — production scale, fits_stack.py:3428).
* ``surface[i, j]`` is the phase-only cross-correlation at cyclic shift
  ``(i, j)``; signed lag per ``cfa._phase_shift_core`` (x + W/2) % W - W/2.
* ``response = (value - mean(surface)) / std(surface)`` — the same normalization
  production stores in ``RegistrationEstimate.response``.
* Star support (prior-free arbiter): brightest ``--max-stars`` sub-pixel
  centroids per frame (``phase.star_centroids``), then for candidate shift
  ``(dx, dy)`` count reference points with a moving counterpart within
  ``--tol`` px; ``fraction = matches / min(n_ref, n_mov)``.  Both shift
  directions are scored and the max is used — a sign-convention mistake must
  not be mistaken for physics — and the two are stored separately.
* Verdict ground truth: ``support_gap = max_candidate_support - chosen_support``.
  ``support_gap >= --verdict-gap`` (default 0.15) means the accepted answer
  contradicts the star evidence by more than 15 % of the field.

Usage
-----
    PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_zerolag_20261116.py \
        --name helix_lp --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
        --max-pairs 20 --json reg_zerolag_helix.json

Exit code: 0 = measurements produced, 2 = no usable pair.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

SUPERPIXEL_SCALE = 2.0  # CFA green superpixel -> full-res px (fits_stack.py:3428)
# CAP-EXCEED(file>400): ~100 of these lines are the method contract in the module
# docstring (doctrine #6 - the protocol IS the deliverable); splitting the probe would
# fragment one measurement pipeline that must stay byte-for-byte reproducible.
VERDICT_GAP_DEFAULT = 0.15


# --------------------------------------------------------------------------
# production input chain (mirrors fits_stack._estimate_registrations.read_green)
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


# --------------------------------------------------------------------------
# internals of estimate_translation_hierarchical, exposed as measurements
# --------------------------------------------------------------------------
def hierarchical_internals(reference, moving, *, window: int = 8,
                           coarse_scale: int = 4) -> dict:
    """Reproduce cfa.py:352-405 stage by stage and return every diagnostic.

    ``use_origin`` names the exact branch that produced a silent (0, 0);
    ``origin_response`` / ``window_response`` / ``global_response`` are the
    quantities a gate would have to compare.
    """
    import cv2

    from astrostack.registration import phase

    ref = phase.prepare_phase_image(reference)
    mov = phase.prepare_phase_image(moving)
    height, width = ref.shape

    cw, ch = max(1, width // coarse_scale), max(1, height // coarse_scale)
    ref_c = cv2.resize(ref, (cw, ch), interpolation=cv2.INTER_AREA)
    mov_c = cv2.resize(mov, (cw, ch), interpolation=cv2.INTER_AREA)
    try:
        x_c, y_c, resp_c = phase._coarse_peak(ref_c, mov_c)
    except Exception as exc:  # production falls back to the single-stage path
        return {"coarse_error": str(exc)}
    coarse = (float(x_c) * coarse_scale, float(y_c) * coarse_scale)

    surface = phase.phase_correlate_surface(ref, mov)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    if not np.isfinite((mean, spread)).all() or spread <= 0:
        return {"surface_error": "non-finite or degenerate surface"}

    def signed(x: float, y: float) -> tuple[float, float]:
        return ((x + width / 2.0) % width - width / 2.0,
                (y + height / 2.0) % height - height / 2.0)

    def resp_at(ix: int, iy: int) -> float:
        return (float(surface[iy % height, ix % width]) - mean) / spread

    gy, gx = np.unravel_index(int(np.argmax(surface)), surface.shape)
    global_dx, global_dy = signed(float(gx), float(gy))

    xs = (np.arange(-window, window + 1) + int(round(coarse[0]))) % width
    ys = (np.arange(-window, window + 1) + int(round(coarse[1]))) % height
    origin_in_window = bool((xs == 0).any() and (ys == 0).any())
    win = surface[np.ix_(ys, xs)]
    wy, wx = np.unravel_index(int(np.argmax(win)), win.shape)
    window_peak = float(win[wy, wx])
    window_lag = signed(float(xs[wx]), float(ys[wy]))

    origin_win = surface[np.ix_(np.arange(-1, 2) % height, np.arange(-1, 2) % width)]
    origin_peak = float(np.max(origin_win))
    use_origin = (not origin_in_window) and origin_peak > window_peak

    return {
        "coarse_dx": coarse[0], "coarse_dy": coarse[1], "coarse_response": resp_c,
        "global_dx": global_dx, "global_dy": global_dy,
        "global_response": (float(surface[gy, gx]) - mean) / spread,
        "window_dx": window_lag[0], "window_dy": window_lag[1],
        "window_response": (window_peak - mean) / spread,
        "origin_response": (origin_peak - mean) / spread,
        "zero_lag_response": resp_at(0, 0),
        "origin_in_window": origin_in_window, "use_origin": bool(use_origin),
        "surface_mean": mean, "surface_std": spread,
    }


# --------------------------------------------------------------------------
# prior-free arbiter: star-pair support of a candidate shift
# --------------------------------------------------------------------------
def support_of(ref_pts, mov_pts, dx, dy, tol):
    """(fwd, bwd) match fractions and matched-pair median residual for (dx, dy).

    ``fwd`` pairs reference+shift onto moving points, ``bwd`` the inverse;
    nearest neighbour via cKDTree (exact, O(n log n)), radius ``tol``.
    """
    from scipy.spatial import cKDTree

    if len(ref_pts) == 0 or len(mov_pts) == 0:
        return 0.0, 0.0, float("nan")
    n = float(min(len(ref_pts), len(mov_pts)))
    d_fwd, _ = cKDTree(mov_pts).query(ref_pts + np.array([[dy, dx]]), k=1)
    d_bwd, _ = cKDTree(ref_pts).query(mov_pts - np.array([[dy, dx]]), k=1)
    f_fwd = float(np.count_nonzero(d_fwd <= tol)) / n
    f_bwd = float(np.count_nonzero(d_bwd <= tol)) / n
    keep = d_fwd if f_fwd >= f_bwd else d_bwd
    ok = keep <= tol
    resid = float(np.median(keep[ok])) if np.count_nonzero(ok) else float("nan")
    return f_fwd, f_bwd, resid


# --------------------------------------------------------------------------
# candidate gate rules, all pure functions of the measured row
# --------------------------------------------------------------------------
def rules():
    """name -> callable(row) -> bool (would the gate reject the accepted answer?).

    Margins are the grid a card has to justify; the probe prints each rule's
    recall against the support verdict and its false-alarm count on pairs the
    verdict says are fine.
    """
    out = {
        "R1_use_origin_branch": lambda r: bool(r["internals"].get("use_origin")),
        "R2_zero_and_origin_wins_global": lambda r: (
            r["chosen_is_zero"]
            and r["internals"].get("origin_response", -9) < r["internals"].get("global_response", -9)
        ),
        "R3_global_far_and_stronger": lambda r: (
            r["lag_gap_px"] > r["window"] and r["d_response_global_vs_chosen"] > 0.0
        ),
        "R4_support_gap>0.15": lambda r: r["support_gap"] > 0.15,
        "R5_zerolag_ratio>1.5": lambda r: r["origin_over_global"] > 1.5,
    }
    for dr in (0.5, 1.0, 2.0, 4.0):
        out[f"R6_dResp_global_minus_window>{dr}"] = (
            lambda r, dr=dr: r["d_response_global_vs_window"] > dr
        )
    for margin in (0.05, 0.10, 0.15, 0.25):
        out[f"R7_zero_and_gap>{margin}"] = (
            lambda r, margin=margin: r["chosen_is_zero"] and r["support_gap"] > margin
        )
        out[f"R8_gap>{margin}_and_dResp>1"] = (
            lambda r, margin=margin: (r["support_gap"] > margin
                                      and r["d_response_global_vs_window"] > 1.0)
        )
    return out


def score_rules(rows, verdict_gap):
    bad = [r for r in rows if r["support_gap"] >= verdict_gap]
    good = [r for r in rows if r["support_gap"] < verdict_gap]
    table = {}
    for name, fn in rules().items():
        caught = sum(1 for r in bad if _safe(fn, r))
        false = sum(1 for r in good if _safe(fn, r))
        table[name] = {"caught": caught, "n_bad": len(bad), "false": false, "n_good": len(good)}
    return table, bad, good


def _safe(fn, r):
    try:
        return bool(fn(r))
    except Exception:
        return False


# --------------------------------------------------------------------------
# one pair
# --------------------------------------------------------------------------
def probe_pair(reference, moving, *, tol, max_stars, k_sigma, window):
    from astrostack import cfa
    from astrostack.registration import phase

    est = cfa.estimate_translation_hierarchical(reference, moving)
    internals = hierarchical_internals(reference, moving, window=window)
    ref_pts = phase.star_centroids(reference, k_sigma=k_sigma, max_stars=max_stars)
    mov_pts = phase.star_centroids(moving, k_sigma=k_sigma, max_stars=max_stars)

    cands = {
        "chosen": (float(est.dx), float(est.dy)),
        "zero": (0.0, 0.0),
        "global_peak": (float(internals.get("global_dx", 0.0)),
                        float(internals.get("global_dy", 0.0))),
        "window_peak": (float(internals.get("window_dx", 0.0)),
                        float(internals.get("window_dy", 0.0))),
    }
    star_map = phase.star_map_translation(reference, moving)
    if star_map is not None:
        cands["star_map"] = (float(star_map[0]), float(star_map[1]))
    mode = phase.centroid_mode_shift(reference, moving, max_shift=200.0)
    if mode is not None:
        cands["mode"] = (float(mode[0]), float(mode[1]))

    row: dict = {"response": float(est.response), "method": est.method,
                 "n_ref_stars": int(len(ref_pts)), "n_mov_stars": int(len(mov_pts)),
                 "star_map_score": float(star_map[2]) if star_map else None,
                 "star_map_n": [int(star_map[3]), int(star_map[4])] if star_map else None,
                 "mode_votes": int(mode[2]) if mode else None,
                 "internals": internals, "window": window}
    for name, (dx, dy) in cands.items():
        f_fwd, f_bwd, resid = support_of(ref_pts, mov_pts, dx, dy, tol)
        row[name] = {"dx": dx, "dy": dy, "support": max(f_fwd, f_bwd),
                     "support_fwd": f_fwd, "support_bwd": f_bwd,
                     "residual_med_px": resid}

    supports = {k: v["support"] for k, v in row.items()
                if isinstance(v, dict) and "support" in v}
    best = max(supports, key=lambda k: supports[k])
    row["best_support_key"] = best
    row["support_gap"] = supports[best] - supports["chosen"]
    row["chosen_is_zero"] = abs(row["chosen"]["dx"]) < 0.5 and abs(row["chosen"]["dy"]) < 0.5
    row["lag_gap_px"] = float(np.hypot(row["chosen"]["dx"] - internals.get("global_dx", 0.0),
                                       row["chosen"]["dy"] - internals.get("global_dy", 0.0)))
    row["d_response_global_vs_window"] = (internals.get("global_response", 0.0)
                                          - internals.get("window_response", 0.0))
    row["d_response_global_vs_chosen"] = (internals.get("global_response", 0.0)
                                          - row["response"])
    row["origin_over_global"] = (internals.get("origin_response", 0.0)
                                 / max(internals.get("global_response", 1e-9), 1e-9))
    row["error_px"] = (float(np.hypot(row["chosen"]["dx"] - row[best]["dx"],
                                      row["chosen"]["dy"] - row[best]["dy"])
                             * SUPERPIXEL_SCALE) if best != "chosen" else 0.0)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Card 48 zero-lag registration probe")
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames", required=True, help="glob of raw CFA frames")
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0,
                    help="index of the reference frame inside the glob (default 0)")
    ap.add_argument("--stride", type=int, default=1,
                    help="take every Nth frame after the reference (session-scale sampling)")
    ap.add_argument("--tol", type=float, default=2.0, help="star match radius, superpixel px")
    ap.add_argument("--max-stars", type=int, default=120)
    ap.add_argument("--k-sigma", type=float, default=6.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--verdict-gap", type=float, default=VERDICT_GAP_DEFAULT)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    from astropy.io import fits

    paths = [Path(p) for p in sorted(glob.glob(args.frames))]
    if len(paths) < 3:
        print(f"{args.name}: found {len(paths)} frames -> no usable sample")
        return 2
    ref_path = paths[min(args.offset, len(paths) - 1)]
    movers = paths[args.offset + 1:][:: max(1, args.stride)][: args.max_pairs]
    paths = [ref_path] + movers
    with fits.open(paths[0], memmap=False) as hdul:
        shape = tuple(int(v) for v in hdul[0].data.shape[:2])

    print(f"== {args.name}: {len(paths) - 1} pairs against {paths[0].name} "
          f"(frame {shape}, superpixel {shape[0] // 2}x{shape[1] // 2}, "
          f"stride={args.stride}) ==")
    t0 = time.perf_counter()
    reference = green_from_frame(paths[0], shape)
    rows = []
    for path in paths[1:]:
        moving = green_from_frame(path, shape)
        row = probe_pair(reference, moving, tol=args.tol, max_stars=args.max_stars,
                         k_sigma=args.k_sigma, window=args.window)
        row["frame"] = path.name
        rows.append(row)
        i = row["internals"]
        print(f"  {path.name[-26:]:26s} chosen=({row['chosen']['dx']:7.2f},"
              f"{row['chosen']['dy']:7.2f}) sup={row['chosen']['support']:.2f} "
              f"| zero={row['zero']['support']:.2f} "
              f"star={row.get('star_map', {}).get('support', float('nan')):.2f} "
              f"mode={row.get('mode', {}).get('support', float('nan')):.2f} "
              f"glob=({i.get('global_dx', 0):7.2f},{i.get('global_dy', 0):7.2f}) "
              f"| best={row['best_support_key']:11s} gap={row['support_gap']:.2f} "
              f"err={row['error_px']:6.1f}px use_origin={int(i.get('use_origin', -1))} "
              f"resp(o/w/g)={i.get('origin_response', 0):.2f}/"
              f"{i.get('window_response', 0):.2f}/{i.get('global_response', 0):.2f}")

    errs = sorted(r["error_px"] for r in rows)
    bad = sum(1 for r in rows if r["support_gap"] >= args.verdict_gap)
    print(f"-- summary {args.name}: pairs={len(rows)} chosen_zero="
          f"{sum(r['chosen_is_zero'] for r in rows)} support_wrong={bad} "
          f"median_err={errs[len(errs) // 2]:.1f}px max_err={errs[-1]:.1f}px "
          f"stars/pair={np.mean([r['n_ref_stars'] for r in rows]):.0f} "
          f"({time.perf_counter() - t0:.1f}s)")

    table, bad_rows, good_rows = score_rules(rows, args.verdict_gap)
    print("   rule scan (caught/n_bad  false/n_good):")
    for name, s in sorted(table.items(), key=lambda kv: (-kv[1]["caught"], kv[1]["false"])):
        print(f"     {name:38s} {s['caught']:2d}/{s['n_bad']:2d}  "
              f"false={s['false']:2d}/{s['n_good']:2d}")

    for label, group in (("WRONG", bad_rows), ("OK", good_rows)):
        if not group:
            continue
        q = lambda k: np.median([float(r.get(k, 0.0)) for r in group])  # noqa: E731
        print(f"   median {label}: dResp(g-w)={q('d_response_global_vs_window'):.2f} "
              f"origin/global={q('origin_over_global'):.2f} "
              f"lag_gap={q('lag_gap_px'):.1f}px gap={q('support_gap'):.2f}")

    payload = {"name": args.name, "reference_shape": list(shape), "tol": args.tol,
               "max_stars": args.max_stars, "k_sigma": args.k_sigma,
               "window": args.window, "verdict_gap": args.verdict_gap,
               "seconds": time.perf_counter() - t0,
               "summary": {"n_pairs": len(rows),
                           "n_chosen_zero": int(sum(r["chosen_is_zero"] for r in rows)),
                           "n_support_wrong": bad,
                           "median_err_px": errs[len(errs) // 2], "max_err_px": errs[-1]},
               "rule_scan": table, "rows": rows,
               "frames": [str(p) for p in paths]}
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"   json -> {args.json}")
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
