"""Canary-star survival measurement across pipeline variants.

Detects real faint stars (including the close pair below Helix) on frame 0
and tracks their aperture flux through:
  raw frame 0 (baseline 100%)
  -> normalized frame 0 (addscale, same stats as the stack)
  -> master A: stack --combine mean
  -> master B: stack --combine opt_wmean
  -> master C: B + --denoise-mode wavelet
  -> master D: C + --star-recovery --star-recovery-detect-mode psf_fdr
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
FRAMES = sorted(SRC.glob("*.fit"))[:30]
WORK = ROOT / "reports" / "acceptance_825" / "canary_work"
WORK.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = WORK / "frames30"
if not FRAMES_DIR.exists():
    FRAMES_DIR.mkdir()
    import shutil
    for p in FRAMES:
        shutil.copy2(p, FRAMES_DIR / p.name)

PAIR_FORCE = [(1491, 1266), (1495, 1268)]


def poly_residual(d):
    sys.path.insert(0, str(ROOT / "src"))
    from astrostack.auto_optimize import _cell_background, _fit_surface
    gh, gw, order = 10, 14, 3
    h, w = d.shape
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    cells, cxa, cya, wta = [], [], [], []
    for i in range(gh):
        y0, y1 = ys[i], ys[i + 1]
        cy = 0.5 * (y0 + y1)
        for j in range(gw):
            x0, x1 = xs[j], xs[j + 1]
            cx = 0.5 * (x0 + x1)
            bg, wt = _cell_background(d[y0:y1, x0:x1], 2.5)
            if bg is None:
                continue
            cells.append(bg); cxa.append(cx); cya.append(cy); wta.append(wt)
    ev = _fit_surface(cells, cxa, cya, wta, order=order)
    yy, xx = np.mgrid[0:h, 0:w]
    return d - ev(xx, yy).astype(np.float32)


def detect_canaries(d):
    r = poly_residual(d)
    bg = ndimage.median_filter(r, size=31, mode="reflect")
    res = r - bg
    noise = 1.4826 * np.median(np.abs(res - np.median(res)))
    lm = ndimage.maximum_filter(res, size=5, mode="nearest")
    yy, xx = np.mgrid[0: d.shape[0], 0: d.shape[1]]
    interior = (yy > 30) & (yy < d.shape[0] - 30) & (xx > 30) & (xx < d.shape[1] - 30)
    cand = (res == lm) & (res > 4 * noise) & interior
    ys, xs = np.nonzero(cand)
    peaks = res[ys, xs]
    order = np.argsort(-peaks)
    kept = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if any((y - ky) ** 2 + (x - kx) ** 2 < 144 for ky, kx in kept):
            continue
        kept.append((y, x))
        if len(kept) >= 15:
            break
    # force the close pair in; drop nearest keepers near them
    for py_, px_ in PAIR_FORCE:
        kept = [k for k in kept if (k[0] - py_) ** 2 + (k[1] - px_) ** 2 > 64]
        kept.append((py_, px_))
    kept = sorted(kept)
    return kept, noise


def aperture_flux(img, pts, r=4, bgr=14):
    """img: (H,W) float; returns per-point flux list.

    Each expected position is first matched to the nearest local maximum
    within 14 px (registration/dither shifts the grid by a few px), so
    the aperture is measured on the actual star, not on the raw-frame
    coordinates blindly applied to the master.
    """
    out = []
    H, W = img.shape
    for cy, cx in pts:
        y1 = max(0, cy - 14); y2 = min(H, cy + 15)
        x1 = max(0, cx - 14); x2 = min(W, cx + 15)
        win = img[y1:y2, x1:x2]
        if win.size == 0:
            out.append(0.0); continue
        di = int(np.unravel_index(np.argmax(win), win.shape)[0])
        dj = int(np.unravel_index(np.argmax(win), win.shape)[1])
        cy, cx = y1 + di, x1 + dj
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        patch = img[y0:y1, x0:x1]
        by0, by1 = max(0, cy - bgr), min(H, cy + bgr + 1)
        bx0, bx1 = max(0, cx - bgr), min(W, cx + bgr + 1)
        bgt = float(np.median(img[by0:by1, bx0:bx1]))
        out.append(float(patch.sum()) - bgt * patch.size)
    return out


def run_stack(combine, recovery, tag):
    out = WORK / f"master_{tag}.fits"
    if out.exists():
        print(f"[{tag}] reuse existing stack {out.name}")
        return out
    cmd = [
        sys.executable, "-m", "astrostack.cli", "stack",
        str(FRAMES_DIR), str(out),
        "--device", "cuda", "--tile-mb", "256", "--workers", "16",
        "--overwrite", "--register-grbg", "--cfa-pattern", "GRBG",
        "--registration-model", "translation", "--normalize", "addscale",
        "--combine", combine,
    ]
    if recovery:
        cmd += ["--star-recovery", "--star-recovery-detect-mode", "psf_fdr"]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    if r.returncode != 0:
        print(f"[{tag}] STACK FAILED:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        return None
    return out


def run_postprocess_denoise(src_path, tag):
    out = WORK / f"master_{tag}_denoised.fits"
    cmd = [
        sys.executable, "-m", "astrostack.cli", "postprocess",
        str(src_path), str(out),
        "--denoise-mode", "wavelet", "--overwrite",
    ]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    if r.returncode != 0:
        print(f"[{tag}] POSTPROCESS FAILED:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        return None
    return out


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from astrostack.fits_stack import _estimate_frame_normalization

    with fits.open(FRAMES[0], memmap=False) as h:
        d0 = h[0].data.astype(np.float32)
    canaries, noise = detect_canaries(d0)
    print(f"canaries: {len(canaries)} (noise={noise:.1f} ADU)")
    for i, (y, x) in enumerate(canaries):
        print(f"  [{i}] ({y},{x})")

    # baseline + normalized frame 0
    base = aperture_flux(d0, canaries)
    loc, scl = _estimate_frame_normalization(FRAMES, (2160, 3840), workers=8)
    dn0 = (d0 - loc[0]) * (scl[0] / scl[0]) + loc[0]
    norm = aperture_flux(dn0, canaries)

    print("\nim  stage            flux0  flux1  flux2 ... (fraction of raw)")
    print(" 0  raw frame0        " + " ".join(f"{v:.0f}" for v in base))
    print(" 1  +normalize        " + " ".join(f"{v:.0f}" for v in norm))

    for tag, combine, rec in [
        ("mean", "mean", False),
        ("opt_wmean", "opt_wmean", False),
        ("opt_wmean_wavelet", "opt_wmean", False),
        ("opt_wmean_wavelet_rec", "opt_wmean", True),
    ]:
        out = run_stack(combine, rec, tag)
        if out is None:
            continue
        if "wavelet" in tag:
            out = run_postprocess_denoise(out, tag)
            if out is None:
                continue
        with fits.open(out, memmap=False) as h:
            data = h[0].data.astype(np.float32)
        # stack output is channels-first (3,H,W); use green plane for flux
        fluxes = aperture_flux(data[1], canaries)
        fracs = [100.0 * f / b if b > 1e-3 else float("nan")
                 for f, b in zip(fluxes, base)]
        print(f" 2  {tag:<20} " + " ".join(f"{f:.0f}" for f in fluxes))
        print(f"      % raw            " + " ".join(f"{f:.0f}" for f in fracs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
