"""Re-render F50 masters with the FULL display chain (user eye-gate feedback
2026-11-08: the first crops skipped the green-background step — 'nền xanh'.

Chain per preview conventions (src/astrostack/stretch.py):
  1. background_neutralization  — mode-of-sky-hump pedestal -> neutral grey
  2. scnr_green(0.5)            — Siril SCNR, blend G toward min(R,B), linear
  3. render_master.render()     — MTF (mad window) + sRGB encode
Variant B renders the S5 (star-recovery) master for a like-for-like
comparison of the recovery star artifacts under the same neutral chain.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from astrostack.stretch import background_neutralization, scnr_green  # noqa: E402
import render_master  # noqa: E402

OUT = Path(__file__).resolve().parent
CROPS = {"full": None, "core600": (1880, 1089, 600), "starfield": (1322, 1700, 800)}


def load_rgb(path: Path) -> np.ndarray:
    data = fits.getdata(path).astype(np.float32)
    if data.shape[0] == 3:  # channels-first CLI layout -> (H, W, 3)
        data = np.transpose(data, (1, 2, 0))
    return data


def save_rgb_fits(rgb: np.ndarray, path: Path) -> None:
    fits.PrimaryHDU(data=np.transpose(rgb, (2, 0, 1))).writeto(path, overwrite=True)


def crop_arr(rgb: np.ndarray, spec) -> np.ndarray | None:
    if spec is None:
        return rgb
    cx, cy, size = spec
    h, w = rgb.shape[:2]
    x0, x1 = max(0, cx - size // 2), min(w, cx + size // 2)
    y0, y1 = max(0, cy - size // 2), min(h, cy + size // 2)
    return rgb[y0:y1, x0:x1]


def bg_medians(rgb: np.ndarray) -> tuple[float, float, float]:
    vals = []
    for c in range(3):
        ch = rgb[..., c]
        finite = ch[np.isfinite(ch)]
        vals.append(float(np.median(finite)))
    return tuple(vals)


def process(master: Path, tag: str) -> None:
    rgb = load_rgb(master)
    before = bg_medians(rgb)
    neutral, pedestals = background_neutralization(rgb)
    clean = scnr_green(neutral, amount=0.5)
    after = bg_medians(clean)
    print(f"{tag}: bg median before {before} -> after {after} "
          f"(pedestals {tuple(round(p, 2) for p in pedestals)})")
    for name, spec in CROPS.items():
        arr = crop_arr(clean, spec)
        if arr is None:
            continue
        tmp = OUT / f"_neutral_{tag}_{name}.fits"
        save_rgb_fits(arr, tmp)
        png = OUT / f"{tag}_{name}_neutral.png"
        render_master.render(
            tmp, png, stretch="mtf", window="mad", mad_mult=30.0,
            black_mad=1.0, crop=0, crop_margin=0,
        )
        tmp.unlink()


if __name__ == "__main__":
    process(OUT / "s4_optwmean_addscale.fits", "s4")
    process(OUT / "s5_optwmean_recovery.fits", "s5")
    print("done")
