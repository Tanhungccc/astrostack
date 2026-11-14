"""Smoke test: end-to-end sentinel + repair on synthetic canary frames.

Generates 50 frames (256x256, sky 100, sigma 20) with 20 faint stars and a
trail injected in ONE frame at A*sigma, runs stack_fits with
--sentinel-map + --sentinel-repair, and prints the gate numbers.
Run: py -3.13 -I reports/sentinel_probe/smoke_sentinel.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from astrostack.fits_stack import stack_fits  # noqa: E402
from astrostack.errors import StackError  # noqa: E402


def make_frames(folder: Path, n=50, seed=7, sigma=20.0, sky=100.0,
                trail_amp=0.0, trail_len=120):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:256, 0:256]
    # 20 faint stars, final-stack SNR 3-10
    stars = []
    for i in range(20):
        sy = float(rng.uniform(20, 236))
        sx = float(rng.uniform(20, 236))
        amp = float(rng.uniform(3, 10)) * sigma / np.sqrt(n)
        stars.append((sy, sx, amp))
    for i in range(n):
        frame = sky + rng.normal(0.0, sigma, size=(256, 256))
        for sy, sx, amp in stars:
            frame += amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.5 ** 2))
        if trail_amp > 0 and i == 13:  # single-frame trail in frame 13
            r0 = 60
            c = r0 + (xx - 40) * 0.5
            band = np.abs(yy - c) <= 1.0
            band &= (xx >= 40) & (xx <= 40 + trail_len)
            frame[band] += trail_amp * sigma
        fits.PrimaryHDU(frame.astype(np.float32)).writeto(
            folder / f"frame_{i:03d}.fits", overwrite=True
        )
    return stars


def fluxes(stack_path: Path, stars):
    data = fits.getdata(stack_path).astype(np.float64)
    out = []
    for sy, sx, _amp in stars:
        patch = data[int(sy) - 4:int(sy) + 5, int(sx) - 4:int(sx) + 5]
        out.append(float(np.nansum(patch) - 81 * np.nanmedian(data)))
    return np.array(out)


def main():
    sigma = 20.0
    root = Path(tempfile.mkdtemp(prefix="sentinel_smoke_"))
    for label, amp in (("a6", 6.0), ("a20", 20.0), ("a100", 100.0), ("clean", 0.0)):
        frames = root / f"frames_{label}"
        stars = make_frames(frames, trail_amp=amp, seed=11)
        out = root / f"stack_{label}.fits"
        sent = root / f"sent_{label}.fits"
        kwargs = dict(
            device="cpu", workers=4, tile_mb=16, register_grbg=False,
            combine="mean", normalize="none",
            sentinel_map=sent, sentinel_repair=True, sentinel_cap=5.0,
            overwrite=True,
        )
        try:
            stack_fits(sorted(frames.glob("*.fits")), out, **kwargs)
        except StackError as exc:
            print(f"{label}: StackError: {exc}")
            continue
        import astropy.io.fits as fitsmod
        hdul = fitsmod.open(sent)
        z = hdul[0].data
        mask = hdul["MASK"].data
        hdr = hdul[0].header
        stack = fits.getdata(out).astype(np.float64)
        if amp > 0:
            band = np.zeros((256, 256), bool)
            r0 = 60 + (np.arange(256) - 40) * 0.5
            for cx in range(40, 160):
                band[int(r0[cx]) - 2:int(r0[cx]) + 3, cx] = True
            off = ~band
            local_mad = np.nanmedian(np.abs(stack - np.nanmedian(stack))) * 1.4826
            resid = np.nanmean(stack[band]) - np.nanmean(stack[off])
            print(f"{label}: residual={resid / max(local_mad,1e-9):+.3f} sigma_final_units "
                  f"maskpx={int(mask.sum())} zmax={np.nanmax(np.abs(z)):.2f} "
                  f"hdr[SENTREP]={hdr.get('SENTREP')} hdr[SENTNPX]={hdr.get('SENTNPX')} "
                  f"hdr[SENTFRM]={hdr.get('SENTFRM')} hdr[SENTGRP]={hdr.get('SENTGRP')}")
        else:
            print(f"{label}: maskpx={int(mask.sum())} (expect 0) "
                  f"hdr[SENTREP]={hdr.get('SENTREP')}")
        print(f"    star flux ratio vs clean: ", end="")
        if amp > 0:
            print("n/a (per-gate script measures vs pre-repair)")
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
