#!/usr/bin/env python3
"""AP-7b instrument: registration-model A/B that is valid to compare.

Why this exists
---------------
Card 52 measured that ``registration_model="translation"`` LOSES to ``"star"``
on the gated tiled route (fwhm 3.778 vs 3.427, n_stars 132 vs 162, peak/sky
10.50 vs 11.17) at only 0.80 px of measured corner smear.  That overturned the
rule this card was going to ship, and it overturned an earlier, invalid version
of itself: the first A/B compared two masters whose canvases differed
(2106x3778 @offset(0,62) vs 2030x3770 @offset(76,62)) and "found" a gradient
+315 % / SNR -9.9 % that were pure region effects -- the mistake card 50 already
recorded in a different form (never compare metrics from differently-sampled or
differently-covered planes).

So this harness does two things that the manual runs got wrong or did by hand:

1. **same-rectangle comparison, from the headers.**  Each master records
   ``CLIPX/CLIPY/CLIPW/CLIPH`` (its source rectangle) and stores ``(3, H, W)``;
   the intersection is computed from those keys and both crops are asserted to
   have identical shape before any metric is looked at.
2. **the x-axis of the curve, measured on the same frames.**  For every stacked
   frame the probe measures the rotation that the *accepted* shift leaves
   unmodelled (``registration.model``, zero extra frame reads -- Chronos D4) and
   converts it to corner displacement in plane pixels.  A point of the
   FWHM-vs-smear curve is then (corner_px, metric delta), which is exactly what
   is needed to establish ``registration.model.SAFE_CORNER_PX``.

Canon F48: a pixel-affecting default may change only when the gate passes, so
the script prints a verdict, not a table to interpret later.

Usage
-----
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/ab_registration_model_20261116.py \
    --frames "path/*.fit" --stride 15 --count 4 --models translation,star \
    --out reports/research_20261106/53_model_ab.json

Read-only apart from its ``--out`` file and a scratch master directory.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import tempfile
from pathlib import Path

import numpy as np

METRICS = ("fwhm_px", "elongation", "n_stars", "snr_per_sqrt_s", "delta_e_sky",
           "bg_gradient_pct")
LOWER_BETTER = {"fwhm_px", "elongation", "delta_e_sky", "bg_gradient_pct"}


def stack_one(frames: list[Path], model: str, out: Path, tile_mb: int) -> dict:
    """Stack with one registration model; return the header facts we need."""
    from astrostack.fits_stack import stack_fits

    stack_fits(input_paths=[str(f) for f in frames], output_path=str(out),
               registration_model=model, register_grbg=True, combine="mean",
               normalize="addscale", overwrite=True, tile_mb=tile_mb)
    from astropy.io import fits

    with fits.open(out, memmap=False) as hd:
        hdr = hd[0].header
        data = np.asarray(hd[0].data)
    # The two engines record geometry differently and the harness must not assume:
    # the RAM pipeline clips to the common overlap and writes CLIPX/CLIPY/CLIPW/
    # CLIPH, while this tiled/fused route keeps the full frame (no CLIP* keys), so
    # its rectangle is the whole array.  Data order is (3, H, W); NAXIS1 = W.
    rect = [int(hdr.get("CLIPX", 0)), int(hdr.get("CLIPY", 0)),
            int(hdr.get("CLIPW", data.shape[2])), int(hdr.get("CLIPH", data.shape[1]))]
    return {"rect": rect,
            "clip_keys_present": all(k in hdr for k in ("CLIPX", "CLIPY",
                                                       "CLIPW", "CLIPH")),
            "regmeth": hdr.get("REGMETH"), "regmodel": hdr.get("REGMODEL"),
            "reggate": hdr.get("REGGATE"),
            "nstack": hdr.get("NSTACK"), "shape": list(data.shape)}


def cropped_master(path: Path, own_rect, target_rect) -> np.ndarray:
    """Crop a master to ``target_rect`` using where that master starts.

    ``own_rect`` is the master's own ``CLIPX/CLIPY/CLIPW/CLIPH``: the array's
    pixel (0, 0) IS source pixel (CLIPX, CLIPY), so the crop offsets are the
    difference of the two rectangles.  Data order is ``(3, H, W)`` (NAXIS1 = W).
    """
    from astropy.io import fits

    x, y, w, h = target_rect
    with fits.open(path, memmap=False) as hd:
        data = np.asarray(hd[0].data, dtype=np.float32)
    return data[:, y - own_rect[1]:y - own_rect[1] + h,
                x - own_rect[0]:x - own_rect[0] + w].transpose(1, 2, 0)


def measure(rgb: np.ndarray, exposure_s: float) -> dict:
    from astrostack.celestial.calib.star_integrity import measure_star_integrity
    from astrostack.qc.beauty_metrics import measure_master

    m = measure_master(rgb, exposure_s=exposure_s, ceiling=65535.0)
    si = measure_star_integrity(rgb.astype(np.float64))
    out = {k: getattr(m, k) for k in METRICS}
    out["peak_sky"] = si.peak_sky_ratio
    out["fwhm_se"] = m.fwhm_se
    return out


def smear_of_pairs(frames: list[Path]) -> dict:
    """Corner displacement (plane px) of the exact pairs this session stacks."""
    from astrostack import cfa
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.fits_stack import _bayer_pattern, _read_image
    from astrostack.registration import model as reg_model
    from astrostack.registration import phase, support

    def plane(path: Path) -> np.ndarray:
        from astropy.io import fits

        hdr = fits.getheader(str(path))
        shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))   # (rows, cols)
        mosaic = _read_image(path, shape)
        pattern = _bayer_pattern(path)
        if pattern is not None:
            mosaic = cfa.convert_pattern_to_grbg(mosaic, pattern)
        mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
        return cfa.grbg_green_superpixels(mosaic)

    base = plane(frames[0])
    h, w = base.shape
    rp = phase._cached_reference_centroids(base, max_stars=120)
    rows = []
    for f in frames[1:]:
        mov = plane(f)
        from astrostack import cfa as _c
        est = _c.estimate_translation_hierarchical(base, mov)
        after, ver = support.gate_translation_estimate(base, mov, est)
        mp = phase.star_centroids(mov, k_sigma=6.0, max_stars=120)
        rm = reg_model.rotation_from_paired_centroids(rp, mp, after.dx, after.dy)
        rows.append({
            "frame": f.name, "gate_state": ver.state,
            "support": round(float(ver.support), 4),
            "rot_deg": None if rm is None else round(rm.rot_deg, 4),
            "corner_px": None if rm is None else round(
                reg_model.corner_displacement_px(rm.rot_deg, h, w), 3),
            "excess_px": None if rm is None else round(rm.tangential_excess_px, 3),
        })
    corners = [r["corner_px"] for r in rows if r["corner_px"] is not None]
    return {"pairs": rows, "max_corner_px": max(corners) if corners else None,
            "plane_shape": [h, w],
            "note": "plane px; 1 plane px = 2 Bayer mosaic px"}


def verdict(ref: dict, alt: dict) -> list[str]:
    lines = []
    for k in list(METRICS) + ["peak_sky"]:
        a, b = ref.get(k), alt.get(k)
        if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)) or a == 0:
            continue
        rel = (b - a) / a * 100.0
        better = (b < a) if k in LOWER_BETTER else (b > a)
        bad = (not better) and abs(rel) > 5.0
        lines.append(f"{k}: {a:.4g} -> {b:.4g} ({rel:+.2f} %)"
                     + ("  REGRESSION >5% = F48 REJECT" if bad else ""))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", required=True, help="glob of the light frames")
    ap.add_argument("--stride", type=int, default=15, help="frame spacing (sets the baseline)")
    ap.add_argument("--count", type=int, default=4, help="frames to stack")
    ap.add_argument("--base", type=int, default=0, help="first frame index")
    ap.add_argument("--models", default="translation,star")
    ap.add_argument("--exposure-s", type=float, default=10.0)
    ap.add_argument("--tile-mb", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    all_files = sorted(Path(p) for p in glob.glob(args.frames))
    if not all_files:
        raise SystemExit(f"no frames match {args.frames!r}")
    idx = [min(args.base + i * args.stride, len(all_files) - 1) for i in range(args.count)]
    frames = [all_files[i] for i in sorted(set(idx))]
    print(f"{len(frames)} frames, indices {sorted(set(idx))} of {len(all_files)}")

    smear = smear_of_pairs(frames)
    print(f"measured smear: max corner {smear['max_corner_px']} plane px; "
          + "; ".join(f"{p['frame'][-18:]} {p['gate_state']}/{p['support']} "
                      f"{p['corner_px']}px" for p in smear["pairs"]))

    models = [m.strip() for m in args.models.split(",")]
    scratch = Path(tempfile.mkdtemp(prefix="ab_reg_"))
    results, masters = {}, {}
    for model in models:
        out = scratch / f"master_{model}.fits"
        info = stack_one(frames, model, out, args.tile_mb)
        masters[model] = (out, info)
        print(f"{model}: REGMETH={info['regmeth']} REGMODEL={info['regmodel']} "
              f"REGGATE={info['reggate']} "
              f"shape={info['shape']} rect={info['rect']}")

    if len(models) < 2:
        raise SystemExit("need >=2 models to compare")
    rects = [masters[m][1]["rect"] for m in models]
    x0 = max(r[0] for r in rects)
    y0 = max(r[1] for r in rects)
    x1 = min(r[0] + r[2] for r in rects)
    y1 = min(r[1] + r[3] for r in rects)
    w, h = x1 - x0, y1 - y0
    if w < 500 or h < 500:
        raise SystemExit(f"intersection {w}x{h} too small to compare honestly")
    print(f"common rectangle: {w} x {h} source px at ({x0}, {y0})")

    for model in models:
        path, info = masters[model]
        rgb = cropped_master(path, info["rect"], [x0, y0, w, h])
        assert rgb.shape[0] == h and rgb.shape[1] == w, (model, rgb.shape, (h, w))
        results[model] = measure(rgb, args.exposure_s)

    ref, alt = models[0], models[1]
    lines = verdict(results[ref], results[alt])
    report = {"frames": [str(f) for f in frames], "frame_indices": sorted(set(idx)),
              "stride": args.stride, "models": models, "metrics": results,
              "smear": smear, "rectangle": [x0, y0, w, h],
              "comparison": f"{ref} -> {alt}", "verdict": lines,
              "f48_pass": not any("REJECT" in l for l in lines)}
    print(f"\n=== {ref} -> {alt} ===")
    for l in lines:
        print("  " + l)
    print("F48 gate:", "PASS" if report["f48_pass"] else "FAIL")
    print(f"(the curve x-axis for this point: {smear['max_corner_px']} plane px)")
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
