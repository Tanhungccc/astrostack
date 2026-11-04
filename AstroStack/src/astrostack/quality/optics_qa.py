"""Optics QA — ASIFitView-style star-shape / tilt / aberration analysis.

Measured on the STACK's green (luminance) plane, all functions pure numpy:

- Second-moment ellipse per star -> FWHM major/minor, position angle,
  eccentricity.
- TILT: least-squares PLANE fit FWHM(x, y) = a + b·x + c·y — the gradient
  magnitude (FWHM px per 1000 px) and its direction are the tilt signature
  ASIFitView shows; plus the coarser left-right / top-bottom zone split.
- COMA: eccentricity growth towards the field corner (d(ecc)/d(radius)).
- STREAKS: stars elongated beyond a ratio threshold (trailing/satellites).

``analyze_optics_qa`` returns a plain dict (JSON-able) and never raises on
star-poor fields (it degrades to empty stats).
"""
from __future__ import annotations

import numpy as np

__all__ = ["analyze_optics_qa", "star_ellipse", "render_aberration_map"]


def star_ellipse(g: np.ndarray, x: float, y: float, half: int = 8):
    """Second-moment ellipse of a stamp.

    Returns (fwhm_major, fwhm_minor, theta_deg, peak) or None when the
    stamp falls off the frame or carries no signal.
    """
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
    # an off-centre stamp truncates the PSF asymmetrically and fakes
    # elongation — reject rather than measure
    if max(abs(cx), abs(cy)) > half * 0.4:
        return None
    vxx = (s * (xx - cx) ** 2).sum() / tot
    vyy = (s * (yy - cy) ** 2).sum() / tot
    vxy = (s * (yy - cy) * (xx - cx)).sum() / tot
    evals, evecs = np.linalg.eigh(np.array([[vxx, vxy], [vxy, vyy]]))
    if evals[1] <= 0:
        return None
    fx = 2.3548 * float(np.sqrt(max(evals[1], 1e-9)))
    fy = 2.3548 * float(np.sqrt(max(evals[0], 1e-9)))
    v = evecs[:, 1]
    theta = float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)
    return fx, fy, theta, float(s.max())


def analyze_optics_qa(green: np.ndarray, n_stars: int = 200,
                      streak_ratio: float = 1.8,
                      include_rows: bool = False) -> dict:
    """Full optics QA on a 2-D (green/luminance) plane.

    ``include_rows`` also returns the per-star ellipse rows (for plotting).
    """
    from astrostack.quality.star_detection import detect_and_refine_stars

    g = np.asarray(green, dtype=np.float32)
    h, w = g.shape
    dim = g[g < np.percentile(g, 60)]
    sky = float(np.median(dim))
    sig = 1.4826 * float(np.median(np.abs(dim - sky)))  # robust noise
    rows = []
    for st in detect_and_refine_stars(g, max_stars=n_stars):
        e = star_ellipse(g, st.x, st.y)
        if e is None:
            continue
        fx, fy, th, peak = e
        if peak < max(15 * sig, 50):
            continue
        rows.append(dict(x=float(st.x), y=float(st.y), fx=fx, fy=fy,
                         th=th, peak=peak,
                         ecc=float(np.sqrt(max(1 - (fy / fx) ** 2, 0.0)))))

    out: dict = dict(n_stars=len(rows), sky=sky, noise_sigma=sig)
    if len(rows) < 8:
        out["verdict"] = "Quá ít sao để phân tích quang học (<8)."
        return out

    fx = np.array([r["fx"] for r in rows])
    fy = np.array([r["fy"] for r in rows])
    xs = np.array([r["x"] for r in rows])
    ys = np.array([r["y"] for r in rows])
    ecc = np.array([r["ecc"] for r in rows])
    cx, cy = w / 2.0, h / 2.0
    rad = np.hypot(xs - cx, ys - cy) / max(cx, cy)

    # --- tilt: plane fit FWHM(x, y) = a + b·x + c·y ---
    A = np.c_[np.ones_like(xs), xs, ys]
    (a0, b, c), *_ = np.linalg.lstsq(A, fx, rcond=None)
    grad = np.hypot(b, c)  # FWHM px per pixel
    out["tilt"] = dict(
        grad_px_per_kpx=float(grad * 1000.0),
        direction_deg=float(np.degrees(np.arctan2(-c, b)) % 180.0),
        left_fwhm=float(np.median(fx[xs < w / 3])),
        right_fwhm=float(np.median(fx[xs > 2 * w / 3])),
        top_fwhm=float(np.median(fx[ys < h / 3])),
        bottom_fwhm=float(np.median(fx[ys > 2 * h / 3])),
        lr_pct=float(100 * (np.median(fx[xs > 2 * w / 3])
                            - np.median(fx[xs < w / 3]))
                     / max(np.median(fx[xs < w / 3]), 1e-6)),
        tb_pct=float(100 * (np.median(fx[ys > 2 * h / 3])
                            - np.median(fx[ys < h / 3]))
                     / max(np.median(fx[ys < h / 3]), 1e-6)),
    )

    # --- 3x3 zone table ---
    zones = []
    for iz in range(3):
        for jz in range(3):
            sel = [(xi, yi, f, e_, t) for xi, yi, f, e_, t
                   in zip(xs, ys, fx, ecc, [r["th"] for r in rows])
                   if abs(xi - (jz + 0.5) * w / 3) < w / 6
                   and abs(yi - (iz + 0.5) * h / 3) < h / 6]
            if sel:
                zones.append(dict(
                    zone=f"r{iz}c{jz}", n=len(sel),
                    fwhm=float(np.median([s_[2] for s_ in sel])),
                    ecc=float(np.median([s_[3] for s_ in sel])),
                    ang=float(np.median([s_[4] for s_ in sel]))))
    out["zones"] = zones
    out["fwhm_med"] = float(np.median(fx))
    out["fwhm_minor_med"] = float(np.median(fy))
    # moment FWHM of FAINT stars is inflated by noise (a 48-frame stack
    # still has enough noise to widen second moments by ~30 %): the
    # top-SNR quartile is the trustworthy "true seeing" number
    pk = np.array([r["peak"] for r in rows])
    top = pk >= np.percentile(pk, 75)
    out["fwhm_top_snr"] = float(np.median(fx[top]))
    out["ecc_top_snr"] = float(np.median(ecc[top]))
    out["ecc_med"] = float(np.median(ecc))
    out["ecc_p90"] = float(np.percentile(ecc, 90))
    out["coma_trend_per_radius"] = float(np.polyfit(rad, ecc, 1)[0])
    streaks = [r for r in rows if r["fx"] / max(r["fy"], 0.1) > streak_ratio]
    out["streaks"] = [dict(x=round(r["x"]), y=round(r["y"]),
                           ratio=round(r["fx"] / max(r["fy"], 0.1), 2))
                      for r in streaks[:12]]

    # --- verdict (Vietnamese, matches the GUI's style) ---
    t = out["tilt"]
    parts = []
    if abs(t["lr_pct"]) < 5 and abs(t["tb_pct"]) < 5:
        parts.append("TILT: không phát hiện (L-R %+.1f%%, T-B %+.1f%%)"
                     % (t["lr_pct"], t["tb_pct"]))
    else:
        parts.append("TILT: CÓ — L-R %+.1f%%, T-B %+.1f%% (mặt phẳng FWHM "
                     "nghiêng %.1f px/1000px, hướng %.0f°)"
                     % (t["lr_pct"], t["tb_pct"],
                        t["grad_px_per_kpx"], t["direction_deg"]))
    coma = out["coma_trend_per_radius"]
    parts.append("COMA: %s (%+.3f/radius)"
                 % ("không" if abs(coma) < 0.05 else "CÓ dấu hiệu", coma))
    parts.append("Sao: FWHM %.2f px (sao sáng top-25%%: %.2f px), ecc %.2f "
                 "(p90 %.2f) — %d sao"
                 % (out["fwhm_med"], out["fwhm_top_snr"], out["ecc_med"],
                    out["ecc_p90"], len(rows)))
    if out["streaks"]:
        parts.append("STREAK: %d sao kéo dài >%.1f× — kiểm tra vị trí"
                     % (len(out["streaks"]), streak_ratio))
    else:
        parts.append("STREAK: không có")
    out["verdict"] = "\n".join(parts)
    if include_rows:
        out["rows"] = rows
    return out


def render_aberration_map(green: np.ndarray, rows: list[dict], out_path) -> None:
    """ASI-style map: colour = eccentricity, arrow = elongation direction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = np.asarray(green, dtype=np.float32)
    h, w = g.shape
    fig, ax = plt.subplots(figsize=(7, 10))
    ax.scatter([r["x"] for r in rows], [r["y"] for r in rows],
               c=[r["ecc"] for r in rows], cmap="viridis", s=14)
    for r in rows:
        dl = min((r["fx"] - r["fy"]) * 2.0, 40.0)
        th = np.deg2rad(r["th"])
        ax.arrow(r["x"], r["y"], dl * np.cos(th), -dl * np.sin(th),
                 head_width=0, color="red", alpha=0.5, lw=0.8)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title("Star-shape: colour=eccentricity, arrow=elongation")
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
