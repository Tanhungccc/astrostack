"""Measure the falsification gate (card 50 §2) on the injected F50 stack.

Loads ``falsif_v2_work/stack.fits`` (recovery ON), the recovery sidecar
(blended positions) and the ground truth.  For every injected star:
  * expected master position = warp(inverse source_map, injected frame pos)
  * recovered position = nearest sidecar blend within 6 px
  * flux ratio = recovered aperture flux (G plane, r=4, bg annulus 14)
    / injected aperture flux (measured on the same frame geometry)
Then applies the frozen gate:
  (i)   0 placements > 1.5 px from truth
  (ii)  median flux ratio in [0.8, 1.2]
  (iii) max flux ratio <= 3
  (iv)  clone phantoms = blends near a target but not the target itself -> 0

Usage:
    py -3.13 falsif_v2_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
WORK = HERE / "falsif_v2_work"

# Moffat beta (must match the injection profile).
BETA_VALUE = 4.765


def aperture_flux(plane, y, x, r=4, bg_r=14):
    h, w = plane.shape
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    patch = plane[y0:y1, x0:x1]
    by0, by1 = max(0, y - bg_r), min(h, y + bg_r + 1)
    bx0, bx1 = max(0, x - bg_r), min(w, x + bg_r + 1)
    bg = float(np.median(plane[by0:by1, bx0:bx1]))
    return float(patch.sum()) - bg * patch.size


def main() -> int:
    truth = json.loads((WORK / "truth.json").read_text(encoding="utf-8"))
    master_path = WORK / "stack.fits"
    sidecar_path = WORK / "stack_starrrec.json"
    assert master_path.exists() and sidecar_path.exists(), "run falsif_v2_run.py first"

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    master = fits.getdata(master_path).astype(np.float32)
    g = master[1]

    # Registration source maps are taken DIRECTLY from the PHASE lines in
    # stack_stdout.log ("Registration <name> ... dx=.. dy=..") so no
    # name/estimate pairing assumption can misalign.  The warp translation
    # (source_map tx/ty) is 2x the printed (dx, dy) shift (verified against
    # the registration cache: tx == 2*dx, ty == 2*dy).
    import os
    import re
    src_maps = {}
    log_path = WORK / "stack_stdout.log"
    if log_path.exists():
        pat = re.compile(
            r"Registration (.+?) \(PHASE[^)]*\): dx=([-0-9.]+), dy=([-0-9.]+)"
        )
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.search(line)
            if m:
                name = m.group(1).strip()
                dx = float(m.group(2))
                dy = float(m.group(3))
                src_maps[name] = (2.0 * dx, 2.0 * dy)

    def expected_master_pos(name, sy, sx):
        # source = output + (tx, ty) => output = source - (tx, ty)
        tx, ty = src_maps.get(name, (0.0, 0.0))
        return sy - ty, sx - tx

    # Injected aperture flux = same math on a blank profile (pure star).
    prof_flux = {}
    for star in truth["stars"]:
        amp = star["amplitude"]
        alpha = star["alpha"]
        # aperture flux of the analytic profile over r=4 disc, G-plane
        # sampling is the same as the raw-additive star (we add the profile
        # directly to the mosaic, so the G plane sees the profile sampled at
        # its sites); approximate by sampling the profile on a fine grid.
        r = 4
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
        r2 = yy**2 + xx**2
        prof = amp * (1.0 + r2 / (alpha * alpha)) ** (-BETA_VALUE)
        prof_flux[star["id"]] = float(prof.sum())

    blends = sidecar.get("positions", [])
    hits = []
    clones = []
    missed = []
    for star in truth["stars"]:
        fid = star["id"]
        exp_y, exp_x = None, None
        # Expected master position: world-anchored injections carry the exact
        # target (star["y"], star["x"]); legacy same-mosaic injections fall
        # back to the median warped position.
        if "frame_positions" in star:
            oy = float(star["y"])
            ox = float(star["x"])
        else:
            outs = []
            for fr in star["frames"]:
                name = truth["active_frames"][fr]
                outs.append(expected_master_pos(name, star["y"], star["x"]))
            oy = float(np.median([o[0] for o in outs]))
            ox = float(np.median([o[1] for o in outs]))
        # nearest blend within 6 px
        best = None
        best_d2 = 8.0**2
        for b in blends:
            d2 = (b["y"] - oy) ** 2 + (b["x"] - ox) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = b
        if best is None:
            missed.append(fid)
            continue
        dist = float(np.sqrt(best_d2))
        rec_flux = aperture_flux(g, best["y"], best["x"])
        ratio = rec_flux / prof_flux[fid]
        hits.append({"id": fid, "dist": dist, "ratio": ratio, "pos": (best["y"], best["x"])})
    # clones: blends within 8 px of a target but NOT the closest hit
    for b in blends:
        nearest_target = None
        nd2 = 8.0**2
        for star in truth["stars"]:
            if "frame_positions" in star:
                oy, ox = float(star["y"]), float(star["x"])
            else:
                outs = []
                for fr in star["frames"]:
                    name = truth["active_frames"][fr]
                    outs.append(expected_master_pos(name, star["y"], star["x"]))
                oy = float(np.median([o[0] for o in outs]))
                ox = float(np.median([o[1] for o in outs]))
            d2 = (b["y"] - oy) ** 2 + (b["x"] - ox) ** 2
            if d2 < nd2:
                nd2 = d2
                nearest_target = star["id"]
        if nearest_target is not None:
            # is this blend itself a hit? (already counted as the nearest
            # blend for its target)
            hit_for = [h for h in hits if h["id"] == nearest_target]
            if hit_for and (hit_for[0]["pos"] == (b["y"], b["x"])):
                continue
            clones.append({"id": nearest_target, "dist": float(np.sqrt(nd2)), "pos": (b["y"], b["x"])})

    print(f"injected stars: {len(truth['stars'])}")
    print(f"recovered hits: {len(hits)}; missed: {missed}")
    print(f"clone phantoms near targets: {len(clones)}")
    if hits:
        dists = [h["dist"] for h in hits]
        ratios = [h["ratio"] for h in hits]
        print(f"placement err: max {max(dists):.3f} px, median {float(np.median(dists)):.3f} px")
        print(f"flux ratio: median {float(np.median(ratios)):.3f}, max {max(ratios):.3f}, min {min(ratios):.3f}")
        worst = max(hits, key=lambda h: h["ratio"])
        print(f"worst ratio star id={worst['id']} dist={worst['dist']:.2f} ratio={worst['ratio']:.2f}")
    gate = {
        "max_placement_err_le_1_5px": bool(hits) and max(h["dist"] for h in hits) <= 1.5,
        "median_flux_ratio_in_0_8_1_2": bool(hits) and 0.8 <= float(np.median([h["ratio"] for h in hits])) <= 1.2,
        "max_flux_ratio_le_3": bool(hits) and max(h["ratio"] for h in hits) <= 3.0,
        "zero_clones": len(clones) == 0,
    }
    print("GATE:", json.dumps(gate, indent=1))
    (WORK / "falsif_metrics.json").write_text(
        json.dumps({"hits": hits, "clones": clones, "missed": missed, "gate": gate}, indent=1),
        encoding="utf-8",
    )
    return 0 if all(gate.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
