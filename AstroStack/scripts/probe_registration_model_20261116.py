#!/usr/bin/env python3
"""AP-7 probe: measure what ``registration`` should be, per session.

Why this exists
---------------
``ai/agent.py:472`` hardcodes ``registration = "star"`` for every OSC dataset,
while ``cli.py:1727`` refuses drizzle v2 whenever ``registration_model ==
"star"`` -- so the brain blocks the better drizzle engine by construction
(card 51 section 1, roadmap AP-7).  Before un-hardcoding it we need the number
the rule keys on.  The candidate rule is physical, not nominal:

    translation-only registration is adequate while the rotation of the session
    moves a corner star by no more than the tolerance the star-support gate
    already enforces; beyond that it smears, and the gate would cull frames.

So for real sessions and increasing baselines we record, from ONE measurement
pass per pair:

* ``rot_deg``            rotation of the best affine fit (production
                         ``registration.pipeline._try`` chain: detect_stars ->
                         build_triangle_patterns -> match_triangles ->
                         compute_affine_transform, RANSAC floor 4/6,
                         threshold 2.0 -- pipeline.py:511-537),
* ``corner_disp_px``     hypot(H, W)/2 * radians(|rot_deg|): displacement the
                         corner stars suffer if rotation is ignored, in full-res
                         pixels.  This is the quantity a *nominal* mount-mode
                         check cannot give and this probe can.
* ``gate_state/support/residual_px`` of the **translation-only** answer
  ``(tx, ty)`` under ``support.measure_translation_support`` -- the same formula
  and thresholds the production gate uses (card 48, AP-1), so the rule is
  written against the arbiter that is already live, not a new one.
* ``dt_s``              header ``DATE-OBS`` delta, to express rotation as a
  rate per minute.

Inputs go through the production input chain (card 48 rule: probe must not
invent its own preprocessing): ``fits_stack._read_image`` ->
``convert_pattern_to_grbg`` -> ``cosmetic_correction(sigma=8.0,
warm_fraction=0.0)`` -> ``grbg_green_superpixels``.  ``sigma=8.0`` /
``warm_fraction=0.0`` are the values ``_read_image``-based screening uses in
production.

Read-only: writes nothing outside ``--out``.

Usage
-----
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_model_20261116.py \
    --fields 4 --max-pairs 8 --out reports/research_20261106/52_registration_model_evidence.json
"""
from __future__ import annotations
# CAP-EXCEED(file>400): measurement harness -- the two estimators, the convention
# grid and the rejected arbiters must stay in one runnable script so the card's
# evidence reproduces from a single command; splitting it would fork the protocol.

import argparse
import glob
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def green_plane(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Return the registration plane exactly as production builds it.

    NAMING TRAP, measured here (card 52): ``grbg_green_superpixels`` of a
    3072x2160 mosaic is 1536x1080, and so is ``mosaic[1::2, 1::2]`` -- they are
    the SAME sampling.  "Full resolution" in this codebase means the BAYER
    MOSAIC (``support.FULL_RES_PER_SUPERPIXEL = 2.0``), while registration
    estimators and the star-support gate live at half that.  Every shift, centroid
    and threshold in this probe is therefore in PLANE pixels unless the key says
    ``mosaic_``.
    """
    from astrostack import cfa
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.fits_stack import _bayer_pattern, _read_image

    mosaic = _read_image(path, shape)
    pattern = _bayer_pattern(path)
    if pattern is not None:
        mosaic = cfa.convert_pattern_to_grbg(mosaic, pattern)
    mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
    return cfa.grbg_green_superpixels(mosaic)


def header_epoch(path: Path) -> float | None:
    from astropy.io import fits

    try:
        raw = fits.getheader(str(path)).get("DATE-OBS")
        if not raw:
            return None
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except Exception:  # noqa: BLE001 - header archaeology, absence is data too
        return None


def affine_of_pair(ref_plane: np.ndarray, mov_plane: np.ndarray):
    """Production star chain on the registration plane (pipeline.py:511-537)."""
    from astrostack.registration.star_alignment import (
        build_triangle_patterns,
        compute_affine_transform,
        detect_stars,
        match_triangles,
    )

    r_stars = detect_stars(ref_plane)
    m_stars = detect_stars(mov_plane)
    if len(r_stars) < 3 or len(m_stars) < 3:
        return None, len(r_stars), len(m_stars)
    r_tris = build_triangle_patterns(r_stars)
    m_tris = build_triangle_patterns(m_stars)
    if not r_tris or not m_tris:
        return None, len(r_stars), len(m_stars)
    matches = match_triangles(r_tris, m_tris)
    if not matches:
        return None, len(r_stars), len(m_stars)
    n_common = min(len(r_stars), len(m_stars))
    min_inliers = 4 if 8 <= n_common < 12 else 6
    matrix, confidence = compute_affine_transform(
        r_stars, m_stars, matches, min_inliers=min_inliers, ransac_threshold=2.0,
    )
    if matrix is None:
        return None, len(r_stars), len(m_stars)
    return (matrix, float(confidence)), len(r_stars), len(m_stars)


def pixel_truth(ref_full: np.ndarray, mov_full: np.ndarray, cells: dict) -> dict:
    """Decide units and sign by STACKING SHARPNESS, the product's own currency.

    ``RegistrationEstimate.dx/dy`` is documented in superpixel units (cfa.py:340)
    while this probe's support grid said the numerically-full-resolution shift is
    the one that pairs stars.  Both cannot be right, and the question has
    production consequences (a 2x shift error would make the live gate cull good
    frames at large dither), so the arbiter must be image space -- but NOT a
    whole-plane MAD: measured here, MAD-of-difference separated a correct
    alignment from zero-lag by only 1-3 % and flipped its winner between pairs,
    because a 10 s sub-exposure is noise-dominated and stars occupy a fraction of
    a percent of the pixels.  A weak arbiter is worse than none (card 48 learned
    this with peak-shape rules).

    Instead each candidate is *applied*: mean(reference, shift(moving, dx, dy))
    and scored with the golden-tested ``qc.beauty_metrics.measure_master`` FWHM.
    A wrong sign or a 2x scale drops one star onto another star's halo, so the
    PSF broadens or splits -- FWHM cannot be fooled by noise the way MAD is.
    Lowest FWHM wins, and the margin over zero-lag is recorded so a weak
    separation stays visible in the evidence instead of hiding in a conclusion.
    """
    from scipy.ndimage import shift as ndshift
    from astrostack.qc.beauty_metrics import measure_master

    out = {}
    for label, (dx, dy) in cells.items():
        if max(abs(dx), abs(dy)) >= 200:
            out[label] = {"dx": round(dx, 2), "dy": round(dy, 2), "skip": "outside frame"}
            continue
        moved = ndshift(mov_full, (dy, dx), order=1, mode="nearest")
        pair = np.stack([(ref_full + moved) * 0.5] * 3).astype(np.float32)
        try:
            m = measure_master(pair, exposure_s=10.0, ceiling=65535.0)
            out[label] = {
                "dx": round(dx, 2), "dy": round(dy, 2),
                "fwhm_px": None if m.fwhm_px is None else round(m.fwhm_px, 3),
                "n_stars": m.n_stars,
                "elongation": round(m.elongation, 3) if m.elongation else None,
                "notes": m.notes[:1] if m.notes else [],
            }
        except Exception as exc:  # noqa: BLE001 - metric refusal is data, not a crash
            out[label] = {"dx": round(dx, 2), "dy": round(dy, 2),
                          "refused": repr(exc)[:120]}
    scored = {k: v["fwhm_px"] for k, v in out.items()
              if v.get("fwhm_px") is not None}
    best = min(scored, key=scored.get) if scored else None
    zero = out.get("zero_lag", {}).get("fwhm_px")
    return {"cells": out, "best": best,
            "best_fwhm_px": scored.get(best),
            "zero_lag_fwhm_px": zero,
            "margin_vs_zero": (round(zero / scored[best], 3)
                               if best and zero else None)}


def measure_pair(ref_path: Path, mov_path: Path, shape: tuple[int, int],
                *, truth: bool = False) -> dict:
    from astrostack.registration import support

    t0 = time.perf_counter()
    pl_ref = green_plane(ref_path, shape)
    pl_mov = green_plane(mov_path, shape)
    out: dict = {
        "ref": ref_path.name,
        "mov": mov_path.name,
        "dt_s": None,
    }
    e1, e2 = header_epoch(ref_path), header_epoch(mov_path)
    if e1 is not None and e2 is not None:
        out["dt_s"] = round(e2 - e1, 2)

    got, n_ref, n_mov = affine_of_pair(pl_ref, pl_mov)
    out["n_stars_ref"] = n_ref
    out["n_stars_mov"] = n_mov
    if got is None:
        out["affine"] = None
        return out | {"seconds": round(time.perf_counter() - t0, 2)}

    matrix, confidence = got
    lin = matrix[:2, :2]
    rot_deg = float(math.degrees(math.atan2(lin[1, 0], lin[0, 0])))
    tx = float(matrix[0, 2])
    ty = float(matrix[1, 2])
    h, w = pl_ref.shape
    corner = math.hypot(h / 2.0, w / 2.0) * abs(math.radians(rot_deg))
    out["affine"] = {
        "rot_deg": round(rot_deg, 4),
        "rot_deg_per_min": (round(rot_deg / (out["dt_s"] / 60.0), 4)
                            if out["dt_s"] else None),
        "tx_px": round(tx, 3),
        "ty_px": round(ty, 3),
        "scale": round(float(math.sqrt(abs(float(np.linalg.det(lin))))), 5),
        "confidence": round(confidence, 4),
        "corner_disp_px": round(corner, 3),
        "frame": [h, w],
    }

    # Score the affine's OWN translation under the production gate.  The first
    # two runs of this probe got the convention wrong and announced "the star
    # model's translation pairs no stars" -- an artifact, twice:
    #   (1) SIGN: ``star_pair_support`` asks whether ``ref + (dx,dy)`` lands on a
    #       moving star, i.e. dx/dy is the ref->source displacement (the
    #       ``source_map`` convention), while ``compute_affine_transform`` solves
    #       ``ref ~= A*mov + t`` (mov->ref).  The gate's shift is ``-t``.
    #   (2) SAMPLING: a shift must be in the units of the plane it is scored on,
    #       and here both candidate planes turned out to be the SAME sampling
    #       (see green_plane), so dividing by FULL_RES_PER_SUPERPIXEL invented a
    #       2x error that never existed.
    # The convention was then pinned by construction, not by reading: shift a real
    # plane by a KNOWN offset and ask the gate what wins -- support 0.97 for the
    # true offset vs 0.01 for negated/half/double/zero (card 52 evidence).
    grid = {
        "correct_negated": (pl_ref, pl_mov, -tx, -ty, None),
        "sign_error": (pl_ref, pl_mov, tx, ty, None),
        "half_scale_error": (pl_ref, pl_mov, -tx / 2.0, -ty / 2.0, None),
    }
    out["gate_variants"] = {}
    for label, (pr, pm, vdx, vdy, pp) in grid.items():
        ver = support.measure_translation_support(pr, pm, vdx, vdy, params=pp)
        out["gate_variants"][label] = {
            "dx_plane": round(vdx, 3), "dy_plane": round(vdy, 3),
            "state": ver.state,
            "support": round(float(ver.support), 4),
            "residual_px": (round(float(ver.accepted.residual_px), 3)
                            if math.isfinite(ver.accepted.residual_px) else None),
        }

    # What the engine would actually do under registration_model="translation":
    # the phase ladder answer, scored on the same plane in the same units.
    from astrostack import cfa

    est = cfa.estimate_translation_hierarchical(pl_ref, pl_mov)
    gver = support.measure_translation_support(pl_ref, pl_mov, est.dx, est.dy)
    after, aver = support.gate_translation_estimate(pl_ref, pl_mov, est)
    out["production_translation"] = {
        "ladder_method": est.method,
        "ladder_dx_plane": round(float(est.dx), 3),
        "ladder_dy_plane": round(float(est.dy), 3),
        "support_before": round(float(gver.support), 4),
        "state_before": gver.state,
        "final_method": after.method,
        "final_dx_plane": round(float(after.dx), 3),
        "final_dy_plane": round(float(after.dy), 3),
        "support_after": round(float(after.support), 4),
        "state_after": aver.state,
        "residual_after_px": (round(float(aver.accepted.residual_px), 3)
                             if math.isfinite(aver.accepted.residual_px) else None),
        "best_key": aver.best_key,
        "best_support": round(float(aver.best.support), 4) if aver.best else None,
    }
    # Card 52's own estimator: rotation left unmodelled by the ACCEPTED shift,
    # fitted on the centroids the gate already extracts (no extra frame read).
    # Validated here against the independent triangle-matching fit above: two
    # different estimators agreeing on angle and sign is the parity proof; the
    # accepted shift fed in is the gate's FINAL answer, because on the collapsed
    # pairs the ladder's (0,0) is not a shift worth refining.
    from astrostack.registration import model as reg_model
    from astrostack.registration import phase as _phase

    rp = _phase._cached_reference_centroids(pl_ref, max_stars=120)
    mp = _phase.star_centroids(pl_mov, k_sigma=6.0, max_stars=120)
    rm = reg_model.rotation_from_paired_centroids(rp, mp, after.dx, after.dy)
    if rm is None:
        out["rotation_fit"] = None
    else:
        corner_new = reg_model.corner_displacement_px(rm.rot_deg, h, w)
        out["rotation_fit"] = {
            "rot_deg": round(rm.rot_deg, 4),
            "scale": round(rm.scale, 5),
            "n_pairs": rm.n_pairs,
            "corner_px": round(corner_new, 3),
            "rms_similarity_px": round(rm.rms_similarity_px, 3),
            "rms_translation_px": round(rm.rms_translation_px, 3),
            "tangential_excess_px": round(rm.tangential_excess_px, 3),
            "max_radius_px": round(rm.max_radius_px, 1),
            "triangle_anchor_deg": round(rot_deg, 4),
            "agreement_deg": round(abs(rm.rot_deg - rot_deg), 4),
            "sign_agrees": bool(np.sign(rm.rot_deg) == np.sign(rot_deg)),
            "dx_dy_fit": [round(rm.dx, 3), round(rm.dy, 3)],
            "dx_dy_accepted": [round(float(after.dx), 3), round(float(after.dy), 3)],
        }
    out["seconds"] = round(time.perf_counter() - t0, 2)
    if truth:
        est_dx = out["production_translation"]["ladder_dx_plane"]
        est_dy = out["production_translation"]["ladder_dy_plane"]
        out["pixel_truth"] = pixel_truth(pl_ref, pl_mov, {
            "affine_neg_t_fullres": (-tx, -ty),
            "affine_plus_t": (tx, ty),
            "affine_neg_t_half": (-tx / 2.0, -ty / 2.0),
            "ladder_as_is": (est_dx, est_dy),
            "ladder_negated": (-est_dx, -est_dy),
            "ladder_times_two": (2.0 * est_dx, 2.0 * est_dy),
            "ladder_neg_times_two": (-2.0 * est_dx, -2.0 * est_dy),
            "affine_plus_t_half": (tx / 2.0, ty / 2.0),
            "zero_lag": (0.0, 0.0),
        })
    return out


FIELDS = [
    ("helix_825", "D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub/*.fit"),
    ("m45", "D:/Users/LENOVO/Downloads/M 45_sub-20261024T190531Z-1-002/M 45_sub/*.fit"),
    ("ngc7023", "D:/Users/LENOVO/Downloads/NGC 7023_sub1/NGC 7023_sub/*.fit"),
    ("helix_bench20", "D:/tapcode/AstroStack/bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fields", type=int, default=4)
    ap.add_argument("--max-pairs", type=int, default=8)
    ap.add_argument("--offsets", default="1,4,10,30")
    ap.add_argument("--shape", default="3072,4096")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", action="store_true",
                    help="also run the pixel-space units/sign arbiter (2x cost)")
    args = ap.parse_args()
    h, w = (int(v) for v in args.shape.split(","))
    offsets = [int(v) for v in args.offsets.split(",")]

    report: dict = {
        "purpose": "AP-7: derive `registration` from measured session rotation "
                   "instead of hardcoding 'star' (agent.py:472)",
        "chain": "_read_image -> convert_pattern_to_grbg -> cosmetic_correction"
                 "(sigma=8.0, warm_fraction=0.0) -> grbg_green_superpixels; "
                 "affine = pipeline.py:511-537 params; gate = support.measure_translation_support",
        "fields": [],
    }
    for name, pat in FIELDS[: args.fields]:
        files = sorted(Path(p) for p in glob.glob(pat))
        if not files:
            report["fields"].append({"field": name, "error": "no files"})
            continue
        entry: dict = {"field": name, "n_files": len(files), "pairs": []}
        base = files[len(files) // 4]  # mid-session reference, not the very first frame
        for off in offsets:
            idx = files.index(base) + off
            if idx >= len(files):
                continue
            try:
                rec = measure_pair(base, files[idx], (h, w), truth=args.truth)
                rec["offset_frames"] = off
                entry["pairs"].append(rec)
                a = rec.get("affine")
                pt = rec.get("production_translation", {})
                gv = rec.get("gate_variants", {}).get("correct_negated", {})
                print(f"{name:12s} +{off:<3d} "
                      + (f"rot={a['rot_deg']:+.4f} corner={a['corner_disp_px']:.2f}px "
                         f"affGate={gv.get('state')}/{gv.get('support')} "
                         f"ladder={pt.get('state_before')}->{pt.get('state_after')} "
                         f"sup {pt.get('support_before')}->{pt.get('support_after')} "
                         f"via {pt.get('final_method')} res={pt.get('residual_after_px')}px"
                         if a else f"no_affine (stars {rec['n_stars_ref']}/{rec['n_stars_mov']})")
                      + f"  [{rec.get('seconds')} s]")
                rf = rec.get("rotation_fit")
                if rf:
                    print(f"    rotfit {rf['rot_deg']:+.4f} vs anchor "
                          f"{rf['triangle_anchor_deg']:+.4f} "
                          f"(d={rf['agreement_deg']}, sign={'Y' if rf['sign_agrees'] else 'N'}) "
                          f"pairs={rf['n_pairs']} corner={rf['corner_px']}px "
                          f"rms sim/trans={rf['rms_similarity_px']}/{rf['rms_translation_px']} "
                          f"excess={rf['tangential_excess_px']}")
                elif "rotation_fit" in rec:
                    print("    rotfit None (<8 pairs)")
                if args.truth and rec.get("pixel_truth"):
                    pv = rec["pixel_truth"]
                    order = sorted(((v.get("fwhm_px") or 9e9, k)
                                    for k, v in pv["cells"].items()))
                    print(f"    truth best={pv['best']} fwhm={pv['best_fwhm_px']} "
                          f"zero={pv['zero_lag_fwhm_px']} margin={pv['margin_vs_zero']} | "
                          + " ".join(f"{k}:{v:.2f}" for v, k in order[:5]))
            except Exception as exc:  # noqa: BLE001 - probe reports, never hides
                entry["pairs"].append({"offset_frames": off, "error": repr(exc)[:200]})
                print(f"{name:12s} +{off:<3d} ERROR {exc!r}"[:200])
        report["fields"].append(entry)

    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
