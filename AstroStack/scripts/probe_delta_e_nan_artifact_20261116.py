"""AP-18 residual on helix_825: is the extra tile-to-tile colour scatter real,
or an artifact of NaN borders / tile sample counts?

The metric takes the median of each 8x8 tile's mean RGB.  A tile whose coverage
is partly NaN (no input frame reached it) is measured on fewer pixels, so its
median moves more from pure sampling noise.  If our extra scatter concentrates in
low-coverage tiles, the remaining delta_e gap is a measurement artifact and the
cure belongs in the metric, not in the pipeline.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, 'src')
sys.path.insert(0, str(Path(__file__).parent))
from astrostack.qc.beauty_metrics import SKY_TILES  # noqa: E402
from bench_vs_siril_20261116 import debayer_for_metrics  # noqa: E402  (same ruler as the harness)


def load_rgb(path):
    """Same treatment the harness uses: a 2-D Siril master is debayered with
    OUR debayer before any pixel-scale comparison (card 50 §2.3 — comparing
    planes of different sampling is how we once 'proved' Siril found 4x more
    stars)."""
    with fits.open(path, memmap=False) as hd:
        data = np.asarray(hd[0].data, np.float64)
        pattern = str(hd[0].header.get("BAYERPAT") or "GRBG")
    if data.ndim == 2:
        return np.asarray(debayer_for_metrics(data.astype(np.float32), pattern), np.float64)
    return np.moveaxis(data, 0, -1) if data.shape[0] == 3 else data


def per_tile(path):
    rgb = load_rgb(path)
    h, w = rgb.shape[:2]
    ys = np.linspace(0, h, SKY_TILES + 1).astype(int)
    xs = np.linspace(0, w, SKY_TILES + 1).astype(int)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    rows = []
    for i in range(SKY_TILES):
        for j in range(SKY_TILES):
            blk = rgb[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            l = lum[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            finite = np.isfinite(l)
            n = int(finite.sum())
            if n < 100:
                continue
            med = np.nanmedian(l)
            dark = finite & (l <= med)          # sky pixels of this tile only
            m = np.nanmean(blk[dark], axis=0)
            if not np.all(np.isfinite(m)) or np.any(m <= 0):
                continue
            rows.append(dict(i=i, j=j, n=n, nan=1.0 - n / blk[..., 0].size,
                             rg=m[0] / m[1], bg=m[2] / m[1]))
    return np.array([r["nan"] for r in rows]), np.array([r["rg"] for r in rows]), \
        np.array([r["bg"] for r in rows]), np.array([[r["i"], r["j"]] for r in rows])


def report(tag, path):
    nan, rg, bg, ij = per_tile(path)
    clean = nan < 1e-4
    print(f"\n=== {tag}: {len(nan)} tiles | NaN>0.1% in {int((~clean).sum())} of them "
          f"(max NaN {100 * nan.max():.3f}%)")
    print(f"  R/G  all: sd={rg.std():.5f} | NaN-free only: sd={rg[clean].std():.5f}")
    print(f"  B/G  all: sd={bg.std():.5f} | NaN-free only: sd={bg[clean].std():.5f}")
    # edge (vignette-carrying) vs centre tiles: the decisive test for the
    # "chromatic corner structure" hypothesis.
    edge = (ij[:, 0] < 1) | (ij[:, 0] > SKY_TILES - 2) | (ij[:, 1] < 1) | (ij[:, 1] > SKY_TILES - 2)
    centre = ~edge
    print(f"  EDGE   ({int(edge.sum())} tiles): B/G sd={bg[edge].std():.5f}  "
          f"mean dev={np.abs(bg[edge] - np.median(bg)).mean():.5f}")
    print(f"  CENTRE ({int(centre.sum())} tiles): B/G sd={bg[centre].std():.5f}  "
          f"mean dev={np.abs(bg[centre] - np.median(bg)).mean():.5f}")
    dev = np.abs(bg - np.median(bg))
    k = int(np.argmax(dev))
    print(f"  worst B/G tile = (row {ij[k][0]}, col {ij[k][1]}) dev={dev[k]:.5f} nan={100*nan[k]:.3f}%")
    return rg[clean].std(), bg[clean].std(), bg[centre].std(), bg[edge].std()


if __name__ == "__main__":
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    a = report("ASTROSTACK", d["metrics"]["astrostack"]["master"])
    s = report("SIRIL", d["metrics"]["siril"]["master"])
    print(f"\n--- summary (NaN-free)")
    print(f"  B/G sd ALL     ours={a[1]:.5f}  siril={s[1]:.5f}   ratio={a[1]/max(s[1],1e-12):.2f}x")
    print(f"  B/G sd CENTRE  ours={a[2]:.5f}  siril={s[2]:.5f}   ratio={a[2]/max(s[2],1e-12):.2f}x")
    print(f"  B/G sd EDGE    ours={a[3]:.5f}  siril={s[3]:.5f}   ratio={a[3]/max(s[3],1e-12):.2f}x")
    if a[2] / max(s[2], 1e-12) < 1.3 and a[3] / max(s[3], 1e-12) > 1.5:
        print("  => the residual gap is EDGE-localised, not a global colour error: "
              "chromatic vignetting/dust, i.e. something only a flat (or a per-channel "
              "2-D sky model) can remove — per-frame gains are already doing their job.")
