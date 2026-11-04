"""Optical/quality analysis of the 50-frame Helix stack — ASIFitView-style.

1. STAR SHAPE MAP (aberration inspector): second-moment ellipse per star
   -> FWHM_x/FWHM_y/position angle, eccentricity; 3x3 zone table (tilt:
   left-vs-right / top-vs-bottom FWHM differences), radial coma trend,
   elongated-star (streak) census.
2. PER-FRAME DRIFT: sub-pixel registration shifts of sampled frames vs
   the reference (small shifts the user sees between frames).
3. STREAKS: extreme-aspect stars + per-frame satellite-trail scan
   (rows/cols whose median jumps vs neighbours).
4. COLOUR: why the raw stack looks washed ("nhợt như mono") — channel
   balance + saturation of raw vs finished stacks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from astropy.io import fits  # noqa: E402

from astrostack.quality.star_detection import detect_and_refine_stars  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path(r"D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub")


def load_hwc(p):
    d = np.asarray(fits.getdata(p), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def star_ellipse(g: np.ndarray, x: float, y: float, half: int = 7):
    """Second-moment ellipse of a stamp; returns (fx, fy, theta_deg, peak)."""
    h, w = g.shape
    x0, x1 = int(x) - half, int(x) + half + 1
    y0, y1 = int(y) - half, int(y) + half + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    s = g[y0:y1, x0:x1].astype(np.float64).copy()
    bg = np.median(np.r_[s[0, :], s[-1, :], s[:, 0], s[:, -1]])
    s = np.clip(s - bg, 0, None)
    tot = s.sum()
    if tot <= 0:
        return None
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    cy = (s * yy).sum() / tot
    cx = (s * xx).sum() / tot
    vyy = (s * (yy - cy) ** 2).sum() / tot
    vxx = (s * (xx - cx) ** 2).sum() / tot
    vxy = (s * (yy - cy) * (xx - cx)).sum() / tot
    cov = np.array([[vxx, vxy], [vxy, vyy]])
    evals, evecs = np.linalg.eigh(cov)
    if evals[1] <= 0:
        return None
    fx = 2.3548 * np.sqrt(max(evals[1], 1e-9))  # major axis
    fy = 2.3548 * np.sqrt(max(evals[0], 1e-9))  # minor axis
    v = evecs[:, 1]  # major-axis direction
    theta = float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)
    return fx, fy, theta, float(s.max())


def analyze_shapes():
    g = load_hwc(HERE / "stack.fits")[..., 1]
    dim = g[g < np.percentile(g, 60)]
    sig = 1.4826 * np.median(np.abs(dim - np.median(dim)))  # robust noise
    stars = detect_and_refine_stars(g, max_stars=200)
    rows = []
    for st in stars:
        e = star_ellipse(g, st.x, st.y)
        if e is None:
            continue
        fx, fy, th, peak = e
        if peak < max(10 * sig, 30):  # SNR gate: field stars are faint
            continue
        rows.append(dict(x=st.x, y=st.y, fx=fx, fy=fy, th=th,
                         ecc=float(np.sqrt(max(1 - (fy / fx) ** 2, 0.0)))))
    h, w = g.shape
    cx, cy = w / 2, h / 2
    for r in rows:
        r["rad"] = float(np.hypot(r["x"] - cx, r["y"] - cy) / max(cx, cy))

    # 3x3 zone table (ASI aberration-inspector layout)
    zones = []
    for iz in range(3):
        for jz in range(3):
            sel = [r for r in rows
                   if abs(r["x"] - (jz + 0.5) * w / 3) < w / 6
                   and abs(r["y"] - (iz + 0.5) * h / 3) < h / 6]
            if sel:
                zones.append(dict(
                    zone=f"r{iz}c{jz}", n=len(sel),
                    fwhm=float(np.median([r["fx"] for r in sel])),
                    ecc=float(np.median([r["ecc"] for r in sel])),
                    ang=float(np.median([r["th"] for r in sel]))))
    left = [z for z in zones if z["zone"].endswith("c0")]
    right = [z for z in zones if z["zone"].endswith("c2")]
    top = [z for z in zones if z["zone"].startswith("r0")]
    bot = [z for z in zones if z["zone"].startswith("r2")]
    lw = np.median([z["fwhm"] for z in left]); rw = np.median([z["fwhm"] for z in right])
    tw = np.median([z["fwhm"] for z in top]); bw = np.median([z["fwhm"] for z in bot])
    fecc = np.array([r["ecc"] for r in rows])
    frad = np.array([r["rad"] for r in rows])
    # coma trend: eccentricity growth towards the corner (fit e = a + b*rad)
    b = float(np.polyfit(frad, fecc, 1)[0]) if len(rows) > 10 else 0.0
    streaks = [r for r in rows if r["fx"] / max(r["fy"], 0.1) > 1.8]
    out = dict(
        n_stars=len(rows),
        fwhm_med=float(np.median([r["fx"] for r in rows])),
        fwhm_minor_med=float(np.median([r["fy"] for r in rows])),
        ecc_med=float(np.median(fecc)),
        ecc_p90=float(np.percentile(fecc, 90)),
        zone_table=zones,
        tilt_lr_pct=float(100 * (rw - lw) / lw),
        tilt_tb_pct=float(100 * (bw - tw) / tw),
        coma_trend_per_radius=b,
        streaks=[dict(x=round(r["x"]), y=round(r["y"]),
                      ratio=round(r["fx"] / r["fy"], 2)) for r in streaks[:12]],
    )
    # map: arrow per star — direction = major axis, length ∝ (fx-fy)
    fig, ax = plt.subplots(figsize=(7, 12))
    ax.scatter([r["x"] for r in rows], [r["y"] for r in rows],
               c=[r["ecc"] for r in rows], cmap="viridis", s=14)
    for r in rows:
        dl = min((r["fx"] - r["fy"]) * 2.0, 40.0)
        th = np.deg2rad(r["th"])
        ax.arrow(r["x"], r["y"], dl * np.cos(th), -dl * np.sin(th),
                 head_width=0, color="red", alpha=0.5, lw=0.8)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_title("Star-shape map: colour=eccentricity, arrow=elongation dir")
    ax.set_aspect("equal")
    fig.savefig(HERE / "aberration_map.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return out, rows


def analyze_drift(n_sample: int = 40):
    """Sub-pixel shift of sampled raw frames vs the first (skimage phase
    correlation with 20x upsampling on the decimated green plane)."""
    from skimage.registration import phase_cross_correlation

    files = sorted(DATA.glob("*.fit"))[:n_sample]
    shifts = []
    ref = None
    for i, f in enumerate(files):
        d = np.asarray(fits.getdata(f), dtype=np.float32)
        # GRBG: G at (0,1) and (1,0)
        g = (d[0::2, 1::2] + d[1::2, 0::2]) / 2.0
        if ref is None:
            ref = g
            shifts.append((0.0, 0.0))
            continue
        sh, err, _ = phase_cross_correlation(ref, g, upsample_factor=20,
                                             normalization=None)
        shifts.append((float(sh[1]), float(sh[0])))
    arr = np.array(shifts)
    out = dict(
        n=len(files),
        drift_med_px=[float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))],
        drift_range_px=[float(np.ptp(arr[:, 0])), float(np.ptp(arr[:, 1]))],
        consecutive_max_px=float(np.max(np.abs(np.diff(arr, axis=0)))),
        shifts=[(round(s[0], 2), round(s[1], 2)) for s in shifts],
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.quiver(np.zeros(len(arr)), np.zeros(len(arr)),
              arr[:, 0], arr[:, 1], angles="xy", scale_units="xy", scale=1, alpha=0.6)
    ax.plot(arr[:, 0], arr[:, 1], "k-", alpha=0.3, lw=0.7)
    ax.set_title(f"Frame drift vs first ({len(files)} frames, px)")
    ax.set_aspect("equal")
    fig.savefig(HERE / "drift_map.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return out


def analyze_streaks_frames(n_sample: int = 40):
    """Satellite/dark trails: per-frame row/col median jumps after sky removal."""
    files = sorted(DATA.glob("*.fit"))[n_sample:2 * n_sample]
    hits = []
    for f in files:
        d = np.asarray(fits.getdata(f), dtype=np.float32)
        g = (d[0::2, 1::2] + d[1::2, 0::2]) / 2.0
        sm = g - np.median(g)
        row_m = np.median(sm, axis=1)
        col_m = np.median(sm, axis=0)
        rb = float(np.max(np.abs(np.diff(row_m))))
        cb = float(np.max(np.abs(np.diff(col_m))))
        mad = float(np.median(np.abs(np.diff(row_m)))) + 1e-9
        if rb > 25 * mad or cb > 25 * mad:
            hits.append((f.name, round(rb / mad), round(cb / mad)))
    return dict(n=len(files), suspicious=hits)


def analyze_color():
    raw = load_hwc(HERE / "stack.fits")
    nlm = load_hwc(HERE / "stack_finish_nlm.fits")
    out = {}
    for name, img in (("raw", raw), ("finish_nlm", nlm)):
        sat = np.clip(img, 0, None)
        mx = sat.max(axis=2); mn = sat.min(axis=2)
        s = np.where(mx > 20, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
        out[name] = dict(
            bg_rgb=[float(np.median(img[..., c][img[..., 1] < np.percentile(img[..., 1], 50)]))
                    for c in range(3)],
            mean_saturation=float(s.mean()),
        )
    return out


def main():
    res = {}
    res["shapes"], rows = analyze_shapes()
    print("== star shapes ==")
    print(f"n={res['shapes']['n_stars']} FWHM med {res['shapes']['fwhm_med']:.2f}px "
          f"(minor {res['shapes']['fwhm_minor_med']:.2f}) ecc med "
          f"{res['shapes']['ecc_med']:.2f} p90 {res['shapes']['ecc_p90']:.2f}")
    for z in res["shapes"]["zone_table"]:
        print(f"  {z['zone']} n={z['n']:3d} fwhm={z['fwhm']:.2f} ecc={z['ecc']:.2f} ang={z['ang']:.0f}")
    print(f"tilt L-R {res['shapes']['tilt_lr_pct']:+.1f}%  T-B {res['shapes']['tilt_tb_pct']:+.1f}%"
          f"  coma trend {res['shapes']['coma_trend_per_radius']:+.3f}/radius"
          f"  streaks(>1.8x): {len(res['shapes']['streaks'])}")
    res["drift"] = analyze_drift()
    print("== drift ==")
    print(f"median {res['drift']['drift_med_px']} range {res['drift']['drift_range_px']} "
          f"max consecutive {res['drift']['consecutive_max_px']}px")
    res["frame_streaks"] = analyze_streaks_frames()
    print(f"== frame streaks == {res['frame_streaks']['suspicious']}")
    res["color"] = analyze_color()
    print("== color ==")
    for k, v in res["color"].items():
        print(f"  {k}: bg {['%.1f' % x for x in v['bg_rgb']]} mean_sat {v['mean_saturation']:.3f}")
    (HERE / "optics_report.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
