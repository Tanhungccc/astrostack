"""Final head-to-head: our 825-frame CFA-drizzle chain vs the user's Siril
reference (same 825 frames — perfectly fair comparison).

Measures on BOTH images: background level + tint, Ha-rim saturation
(R-G, R/G), OIII-core tint; renders our Helix crop framed like the
reference for visual side-by-side.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import median_filter, uniform_filter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

REF = Path(r"D:\Users\LENOVO\Downloads\Helix 32 bit.jpg")
STACK = Path(__file__).resolve().parent / "stack_cfa_825.fits"


def load(path, is_jpg=False):
    if is_jpg:
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    return np.moveaxis(d, 0, -1) if d.ndim == 3 and d.shape[0] == 3 else d


def find_nebula(img):
    """Ring centre via median-filtered red-excess (stars suppressed)."""
    r_ex = img[..., 0] - np.maximum(img[..., 1], img[..., 2])
    small = r_ex[::8, ::8]
    sm = median_filter(small, size=7)
    iy, ix = np.unravel_index(np.argmax(sm), sm.shape)
    return iy * 8, ix * 8


def metrics(img, cy, cx, scale=1.0):
    r = int(180 / scale)
    crop = img[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]
    r_ex = crop[..., 0] - np.maximum(crop[..., 1], crop[..., 2])
    rs = uniform_filter(r_ex, 21)
    jy, jx = np.unravel_index(np.argmax(rs), rs.shape)
    win = crop[max(jy - 15, 0):jy + 15, max(jx - 15, 0):jx + 15]
    L = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    bg = float(np.percentile(L, 30))
    rg = float(np.mean(win[..., 0] - win[..., 1]))
    rg_ratio = float(np.mean(win[..., 0]) / max(np.mean(win[..., 1]), 1e-6))
    core = img[cy - 40:cy + 40, cx - 40:cx + 40]
    g_r = float(np.mean(core[..., 1] - core[..., 0]))
    return dict(bg=bg, rim_rg=rg, rim_ratio=rg_ratio, core_gr=g_r)


def main():
    ref = load(REF, is_jpg=True)
    ours = load(STACK)
    print(f"ours shape {ours.shape}")
    from astrostack.export import photo_export

    cy, cx = find_nebula(ours)
    print(f"nebula centre in our stack: ({cy}, {cx})")
    r = 520
    crop = ours[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]
    rendered = photo_export(crop, q=8.0, saturation=1.9)
    out_jpg = Path(__file__).resolve().parent / "ours_825_photo.jpg"
    Image.fromarray((np.clip(rendered, 0, 1) * 255).astype(np.uint8)).save(
        out_jpg, quality=93)

    mr = metrics(ref, ref.shape[0] // 2, ref.shape[1] // 2)
    mo = metrics(rendered, rendered.shape[0] // 2, rendered.shape[1] // 2)
    print(f"{'metric':<12} {'Siril ref':>10} {'AstroStack':>11}")
    for k in ("bg", "rim_rg", "rim_ratio", "core_gr"):
        print(f"{k:<12} {mr[k]:>10.3f} {mo[k]:>11.3f}")

    # side-by-side: resize ours to the reference's height
    h_ref = ref.shape[0]
    im = Image.fromarray((np.clip(rendered, 0, 1) * 255).astype(np.uint8))
    w_new = int(im.width * h_ref / im.height)
    ours_small = np.asarray(im.resize((w_new, h_ref), Image.LANCZOS),
                            dtype=np.float32) / 255.0
    w_min = min(ref.shape[1], ours_small.shape[1])
    side = np.hstack([
        ref[:, :w_min // 2 - 3],
        np.full((h_ref, 6, 3), 255, np.float32),
        ours_small[:, :w_min // 2 - 3],
    ])
    Image.fromarray((np.clip(side, 0, 1) * 255).astype(np.uint8)).save(
        Path(__file__).resolve().parent / "final_vs_siril.jpg", quality=92)
    print("saved ours_825_photo.jpg + final_vs_siril.jpg "
          "(trai = Siril, phai = AstroStack)")


if __name__ == "__main__":
    main()
