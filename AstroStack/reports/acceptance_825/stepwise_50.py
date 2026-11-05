"""Stepwise 50-frame build: add one mechanism at a time, check each.

S1  mean, no normalize, no virtual dither
S2  + normalize addscale
S3  + virtual dither (CUDA fused path)
S4  + opt_wmean (calibrated noise model)
S5  + star-recovery (legacy gates)

Per-stage metrics on the same full-res grid:
  ring SNR (pinned), bright-star FWHM, channel balance, chromatic blob
  count (red/magenta/blue speckle), detected-star count.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AR = ROOT / "reports" / "acceptance_825"
SRC = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
FRAMES50 = AR / "frames50"
if not FRAMES50.exists():
    FRAMES50.mkdir()
    import shutil
    for p in sorted(SRC.glob("*.fit"))[:50]:
        shutil.copy2(p, FRAMES50 / p.name)

STAR = (3118, 1282)
CY, CX = 1880, 1089


def stack(tag, combine, normalize, dither, recovery=False):
    out = AR / f"w50_{tag}.fits"
    if out.exists():
        return out
    cmd = [
        sys.executable, "-m", "astrostack.cli", "stack",
        str(FRAMES50), str(out),
        "--device", "cuda", "--tile-mb", "256", "--workers", "16",
        "--overwrite", "--register-grbg", "--cfa-pattern", "GRBG",
        "--registration-model", "translation",
        "--combine", combine, "--normalize", normalize,
    ]
    if not dither:
        cmd += ["--no-virtual-dither"]
    if recovery:
        cmd += ["--star-recovery", "--star-recovery-detect-mode", "legacy"]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    if r.returncode != 0:
        print(f"[{tag}] FAILED:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}")
        return None
    return out


def fwhm_g(plane, cy, cx):
    crop = plane[cy - 20: cy + 21, cx - 20: cx + 21]
    pk = np.unravel_index(np.argmax(crop), crop.shape)
    row = crop[pk[0], :]
    above = np.nonzero(row > row.max() * 0.5)[0]
    return (above.max() - above.min() + 1) if len(above) else 0


def ring_snr_approx(plane):
    yy, xx = np.mgrid[0: plane.shape[0], 0: plane.shape[1]]
    r2 = (yy - CY) ** 2 + (xx - CX) ** 2
    ring = plane[(r2 >= 55 ** 2) & (r2 < 85 ** 2)]
    ann = plane[(r2 >= 150 ** 2) & (r2 < 250 ** 2)]
    sigma = 1.4826 * np.median(np.abs(ann - np.median(ann)))
    return float((np.median(ring) - np.median(ann)) / max(sigma, 1e-9))


def chromatic_blobs(data):
    """Count pixels with strong, unbalanced color (red/magenta/blue speckle)
    away from bright star cores."""
    r, g, b = data
    rg = np.abs(r - g)
    bg = np.abs(b - g)
    lum = (r + g + b) / 3.0
    # exclude bright star cores (lum far above sky) from the blob count
    sky = float(np.median(lum))
    core = lum > sky + 2500
    blob = ((rg > 250) | (bg > 250)) & ~core
    return int(blob.sum())


def star_count(plane):
    bg = ndimage.median_filter(plane, size=31, mode="reflect")
    res = plane - bg
    sigma = 1.4826 * np.median(np.abs(res - np.median(res)))
    n = int((res > 5 * sigma).sum())
    return n


def measure(tag, out):
    d = fits.getdata(out).astype(np.float32)
    g = d[1]
    return {
        "tag": tag,
        "ring_snr": ring_snr_approx(g),
        "fwhm_star": fwhm_g(g, *STAR),
        "med": [round(float(np.median(d[c])), 1) for c in range(3)],
        "chroma_blobs": chromatic_blobs(d),
        "stars_5sig": star_count(g),
    }


def render_preview(tag, out):
    d = fits.getdata(out).astype(np.float32)
    import sys as _s
    _s.path.insert(0, str(ROOT / "scripts"))
    from render_master import _apply_srgb, _render_array
    img = _render_array(d, stretch="mtf")
    img = np.stack([_apply_srgb(img[c]) for c in range(3)])
    # downsampled full + ring crop
    small = img[:, ::4, ::4]
    Image.fromarray((small.transpose(1, 2, 0) * 255).astype(np.uint8)).save(
        AR / f"w50_{tag}_preview.png")
    ring = img[:, CY - 450: CY + 450, CX - 450: CX + 450]
    Image.fromarray((ring.transpose(1, 2, 0) * 255).astype(np.uint8)).save(
        AR / f"w50_{tag}_ring.png")


def main() -> int:
    # S1..S5
    jobs = [
        ("S1_mean_noreg_nodith", "mean", "none", False, False),
        ("S2_plus_normalize", "mean", "addscale", False, False),
        ("S3_plus_dither", "mean", "addscale", True, False),
        ("S4_plus_optwmean", "opt_wmean", "addscale", True, False),
        ("S5_plus_recovery", "opt_wmean", "addscale", True, True),
    ]
    results = []
    for tag, combine, norm, dith, rec in jobs:
        out = stack(tag, combine, norm, dith, rec)
        if out is None:
            continue
        m = measure(tag, out)
        results.append(m)
        render_preview(tag, out)
        print(m, flush=True)
    print("\nSUMMARY")
    print(f"{'stage':<26}{'ringSNR':>8}{'FWHM':>6}{'medRGB':>16}{'blobs':>7}{'stars5sig':>10}")
    for m in results:
        print(f"{m['tag']:<26}{m['ring_snr']:>8.3f}{m['fwhm_star']:>6d}"
              f"{str(m['med']):>16}{m['chroma_blobs']:>7d}{m['stars_5sig']:>10d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
