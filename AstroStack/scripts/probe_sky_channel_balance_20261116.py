"""AP-18: where does the per-channel sky imbalance come from?

Compares channel ratios of the SKY (not the stars) across:
  * a single raw mosaic per colour class (the physical truth of the data)
  * our stack at defaults / normalize=none / equalize_cfa / combine=mean
  * Siril's master
If the raw sky already carries the offset, our pipeline is preserving reality and
Siril is *changing* it (a neutralisation step) — then AP-18's cure is an explicit,
named per-channel sky neutralisation, not a bug fix.  If the offset appears only in
our stack, a knob of ours introduces it and that knob is the bug.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, 'src')
from astrostack import cfa  # noqa: E402
from astrostack.fits_stack import stack_fits  # noqa: E402


def sky_channels_rgb(rgb):
    """Median of each channel over the darkest 40 % of luminance pixels."""
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cut = np.quantile(lum[np.isfinite(lum)], 0.40)
    sel = np.isfinite(lum) & (lum <= cut)
    out = [float(np.nanmedian(rgb[..., i][sel])) for i in range(3)]
    g = out[1] or 1.0
    return out, out[0] / g, out[2] / g


def raw_colour_classes(path):
    """Per-Bayer-class sky medians of one unprocessed mosaic (no debayer)."""
    with fits.open(path, memmap=False) as hd:
        data = np.asarray(hd[0].data, np.float32)
        pat = str(hd[0].header.get("BAYERPAT") or "GRBG")
    mos = cfa.convert_pattern_to_grbg(data, pat) if pat != "GRBG" else data
    cut_glob = np.quantile(mos, 0.40)
    out = {}
    for (r, c), label in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ("G", "R", "B", "G2")):
        sub = mos[r::2, c::2]
        out[label] = float(np.median(sub[sub <= np.quantile(sub, 0.40)]))
    return out, pat


def stack_case(paths, out, **kw):
    stack_fits([str(p) for p in paths], str(out), overwrite=True,
               register_grbg=True, device='cuda', tile_mb=256, **kw)
    with fits.open(out, memmap=False) as hd:
        data = np.asarray(hd[0].data, np.float64)
    rgb = np.moveaxis(data, 0, -1) if data.shape[0] == 3 else data
    med, rg, bg = sky_channels_rgb(rgb)
    return med, rg, bg


if __name__ == "__main__":
    d = json.load(open(sys.argv[1], encoding='utf-8'))
    paths = sorted(Path('bench_siril/in').glob('*.fit'))[:20]
    tmp = Path(sys.argv[1]).parent

    print("--- raw frames, per-Bayer-class sky medians (physical truth, no pipeline)")
    rg_list, bg_list = [], []
    for p in paths[:6]:
        cls, pat = raw_colour_classes(p)
        g = (cls["G"] + cls["G2"]) / 2
        rg, bg = cls["R"] / g, cls["B"] / g
        rg_list.append(rg); bg_list.append(bg)
        print(f"  {p.name[-14:]} ({pat})  R/G={rg:.5f}  B/G={bg:.5f}   "
              f"sky G={g:7.1f} R={cls['R']:7.1f} B={cls['B']:7.1f}")
    print(f"  MEAN raw     R/G={np.mean(rg_list):.5f}  B/G={np.mean(bg_list):.5f}  "
          f"(sd {np.std(rg_list):.5f}/{np.std(bg_list):.5f})")

    print("\n--- our stack, one knob at a time")
    cases = {
        "defaults (median+addscale)": dict(combine='median', normalize='addscale'),
        "normalize=none": dict(combine='median', normalize='none'),
        "equalize_cfa=True": dict(combine='median', normalize='addscale', equalize_cfa=True),
        "combine=mean": dict(combine='mean', normalize='addscale'),
    }
    for label, kw in cases.items():
        out = tmp / f"case_{abs(hash(label)) % 1000}.fits"
        med, rg, bg = stack_case(paths, out, **kw)
        print(f"  {label:28s} sky R={med[0]:8.2f} G={med[1]:8.2f} B={med[2]:8.2f}  "
              f"R/G={rg:.5f} B/G={bg:.5f}  -> {out.name}")

    print("\n--- Siril master (same frames)")
    siril = d["metrics"]["siril"]["master"]
    with fits.open(siril, memmap=False) as hd:
        data = np.asarray(hd[0].data, np.float64)
    rgb = np.moveaxis(data, 0, -1) if data.shape[0] == 3 else data
    med, rg, bg = sky_channels_rgb(rgb)
    print(f"  {'siril stacked.fit':28s} sky R={med[0]:8.5f} G={med[1]:8.5f} B={med[2]:8.5f}  "
          f"R/G={rg:.5f} B/G={bg:.5f}")
    print("\n  NOTE: subtracting a per-channel sky pedestal (what Siril's own GUI")
    print("  calls 'sky neutralisation') moves R/G and B/G toward 1.0 without")
    print("  changing any photon; that is a colour decision, not a bug fix.")
