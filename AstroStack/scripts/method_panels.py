"""Framed comparison panels: ref vs our renders, same sky coverage.

Our Helix centre = (row 1680, col 918) — the validated manual location
(find_nebula's argmax latches onto red stars).  Ref centre estimated
visually at (row 410, col 430) of the 792x853 jpg.  Zoom window = 750
our-px / 385 ref-px (~1.5x the outer ring diameter).
"""
from pathlib import Path

import json

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "reports/NGC7293_validation/method_search"
FULL = MS / "full"
OUT = MS / "panels"
OUT.mkdir(parents=True, exist_ok=True)

REF = Path(r"D:\Users\LENOVO\Downloads\Helix 32 bit.jpg")
OUR_CY, OUR_CX = 1680, 918
REF_CY, REF_CX = 410, 430
SCALE = json.loads((MS / "work" / "scale.json").read_text())["scale"]
REF_HALF = 192
OUR_HALF = int(round(REF_HALF / SCALE))
PANEL = 420

CANDS = ["REF_siril", "X01_B_nlmR", "X02_B_n2vRx", "X03_B_guiR",
         "X04_B_n2vRx_s12", "V03_B_n2vRx", "S01_B_nlmR_mk"]


def panel(img: np.ndarray, cy: int, cx: int, half: int) -> np.ndarray:
    crop = img[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    pil = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize((PANEL, PANEL), Image.LANCZOS))


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


tiles = []
for name in CANDS:
    if name == "REF_siril":
        img = load(REF)
        t = panel(img, REF_CY, REF_CX, REF_HALF)
    else:
        p = FULL / f"{name}.jpg"
        if not p.exists():
            continue
        img = load(p)
        t = panel(img, OUR_CY, OUR_CX, OUR_HALF)
    tile = Image.fromarray(t.astype(np.uint8))
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, PANEL - 1, 18], fill=(0, 0, 0))
    d.text((6, 3), name, fill=(255, 255, 80))
    tiles.append(np.asarray(tile))

cols = 3
rows = (len(tiles) + cols - 1) // cols
grid = np.zeros((rows * PANEL, cols * PANEL, 3), dtype=np.uint8)
for i, t in enumerate(tiles):
    r, c = divmod(i, cols)
    grid[r * PANEL:(r + 1) * PANEL, c * PANEL:(c + 1) * PANEL] = t
Image.fromarray(grid).save(OUT / "compare_grid.jpg", quality=90)
print(f"saved {OUT / 'compare_grid.jpg'} ({grid.shape[1]}x{grid.shape[0]}, "
      f"{len(tiles)} panels)")
