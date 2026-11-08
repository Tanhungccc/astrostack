#!/usr/bin/env python3
"""F50 canary survival — top-25 master stars vs per-frame aperture flux.

Frames have large inter-frame shifts (median 28.4 px, max 52.6 px from the
PHASE registration log), so each star must be measured at its per-frame
position. Method:
  1. Parse per-frame (dx,dy) from the stack stdout registration log
     (50th frame = reference, shift 0).
  2. Debayer all 50 frames (GRBG) -> G planes.
  3. Sign-orient the shift once using the brightest star (sum of flux over
     frames for +shift vs -shift prediction).
  4. Per star per frame: local-max search within +-20 px of the predicted
     position, aperture flux (r=4, bgr=14 — canary_survival constants).
  5. Reference per star = MEDIAN across frames (kills transient/cosmic rays).
  6. ratio = master aperture flux / median frame flux. For a mean-combine
     stack (normalize=none) the expectation is ~1.0 (minus warp spreading).

Writes _canary_reference.json with per-star frame-flux medians for reuse
across masters.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parents[2] / "src"))
from f50_metrics import aperture_flux  # noqa: E402
from astrostack.cfa import debayer_any_pattern  # noqa: E402

FRAMES = OUT.parents[1] / "reports" / "acceptance_825" / "frames50"
LOG = OUT / "_main_stdout.log"


def parse_shifts() -> dict[str, tuple[float, float]]:
    shifts = {}
    pat = re.compile(r"Registration (.+\.fit) \(PHASE\): dx=([-0-9.]+), dy=([-0-9.]+)")
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m:
            shifts[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    return shifts


def main() -> int:
    shifts = parse_shifts()
    files = sorted(FRAMES.glob("*.fit"))
    assert len(files) == 50
    print(f"parsed shifts for {len(shifts)} frames (1 reference = shift 0)")

    gplanes = []
    for f in files:
        raw = fits.getdata(f).astype(np.float32)
        gplanes.append(debayer_any_pattern(raw, "GRBG")[..., 1])
    G = np.stack(gplanes)  # (50, H, W)
    print("debayered", G.shape)

    # master star positions (top-25 on main master G)
    import f50_metrics as M
    g_master = fits.getdata(OUT / "master_v22.fits").astype(np.float32)[1]
    pts = M.detect_top_stars(g_master, 25)
    print("top-25 stars:", pts[:5], "...")

    # sign orientation via brightest star (pts sorted by y; pick brightest flux)
    order = sorted(pts, key=lambda p: -g_master[p[0], p[1]])
    probe = order[0]
    py_, px_ = probe
    s0 = list(shifts.values())
    best, best_sum = None, -1.0
    for sign in (1, -1):
        tot = 0.0
        for (dx, dy) in s0:
            yy = int(round(py_ + sign * dy)); xx = int(round(px_ + sign * dx))
            y0, y1 = max(0, yy - 20), min(G.shape[1], yy + 21)
            x0, x1 = max(0, xx - 20), min(G.shape[2], xx + 21)
            win = G[:, y0:y1, x0:x1]
            pk = np.unravel_index(np.argmax(win.reshape(win.shape[0], -1), axis=1),
                                  (win.shape[1], win.shape[2]))
            tot += float(np.median(win[:, pk[0], pk[1]]))
        print(f"sign {sign:+d}: peak-sum {tot:.1f}")
        if tot > best_sum:
            best, best_sum = sign, tot
    print("chosen shift sign:", best, "=> star_frame = star_master + s*(dx,dy)")

    # per star per frame flux
    per_star = []
    H, W = G.shape[1], G.shape[2]
    for (cy, cx) in pts:
        frame_flux = []
        for fi, f in enumerate(files):
            dx, dy = shifts.get(f.name, (0.0, 0.0))
            yy = int(round(cy + best * dy)); xx = int(round(cx + best * dx))
            y0, y1 = max(0, yy - 20), min(H, yy + 21)
            x0, x1 = max(0, xx - 20), min(W, xx + 21)
            win = G[fi, y0:y1, x0:x1]
            di, dj = np.unravel_index(int(np.argmax(win)), win.shape)
            sy, sx = y0 + int(di), x0 + int(dj)
            # aperture flux at found position on this frame
            y0a, y1a = max(0, sy - 4), min(H, sy + 5)
            x0a, x1a = max(0, sx - 4), min(W, sx + 5)
            patch = G[fi, y0a:y1a, x0a:x1a]
            by0, by1 = max(0, sy - 14), min(H, sy + 15)
            bx0, bx1 = max(0, sx - 14), min(W, sx + 15)
            bgt = float(np.median(G[fi, by0:by1, bx0:bx1]))
            frame_flux.append(float(patch.sum()) - bgt * patch.size)
        per_star.append({
            "y": cy, "x": cx,
            "median_frame_flux": float(np.median(frame_flux)),
            "max_frame_flux": float(np.max(frame_flux)),
        })

    (OUT / "_canary_reference.json").write_text(
        json.dumps({"sign": best, "pts": pts, "per_star": per_star}, indent=1),
        encoding="utf-8")
    print("reference written:", OUT / "_canary_reference.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
