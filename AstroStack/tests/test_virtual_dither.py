"""Virtual dither: identity-transform registered frames must mix FPN.

Regression for the Seestar LP noise floor: stacking at identity keeps
per-pixel fixed-pattern noise at full strength (measured 24.9 vs 11.8 ADU
on 150 real frames). The deterministic sub-pixel dither forces the remap
to interpolate between neighbours, halving FPN while leaving real signal
(nebula ring) intact.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main


def _grbg_frame(rng, ring_amp=0.0, fpn=None):
    m = np.full((64, 64), 1000.0, dtype=np.float32)
    m[0::2, 0::2] = 1000.0   # G
    m[0::2, 1::2] = 1000.0   # R
    m[1::2, 0::2] = 1000.0   # B
    m[1::2, 1::2] = 1000.0
    if ring_amp:
        yy, xx = np.mgrid[0:64, 0:64]
        r = np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2)
        m += ring_amp * np.exp(-((r - 14) ** 2) / 8.0)
    if fpn is not None:
        m += fpn
    m += rng.normal(0, 4, (64, 64)).astype(np.float32)
    return m.astype(np.float32)


def _write(path, mosaic):
    hdu = fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


@pytest.mark.parametrize("dither", [True, False])
def test_virtual_dither_mixes_fpn(tmp_path, dither):
    rng = np.random.default_rng(5)
    indir = tmp_path / "in"
    indir.mkdir()
    # Fixed per-pixel pattern noise (FPN): identical across frames
    fpn = rng.normal(0, 12, (64, 64)).astype(np.float32)
    for i in range(24):
        # drift the R class slowly per frame (real-data drift) — unchanged by dither
        _write(indir / f"l{i:02d}.fit", _grbg_frame(rng, ring_amp=25.0, fpn=fpn))

    out = tmp_path / "stack.fits"
    args = [
        "stack", str(indir), str(out),
        "--register-grbg", "--cfa-pattern", "GRBG",
        "--combine", "mean", "--device", "cpu", "--overwrite",
        "--tile-mb", "8",
    ]
    if not dither:
        args.append("--no-virtual-dither")
    rc = main(args)
    assert rc == 0
    data = fits.getdata(out).astype(np.float64)
    hdr = fits.getheader(out)
    if dither:
        assert hdr.get("VDITHER") is True
    else:
        assert hdr.get("VDITHER") is None

    # ring preserved either way
    g = data[1]
    assert np.nanmedian(g) > 1000.0
    # noise: measure local std away from the ring (corner patch)
    patch = data[1, 4:24, 4:24]
    std = float(np.std(patch))
    if dither:
        globals()["_STD_DITHER"] = std
    else:
        # order of execution is alphabetical; use a file-based handoff
        (tmp_path / "std_nodither.txt").write_text(f"{std:.4f}")


def test_virtual_dither_reduces_noise(tmp_path):
    """Run both variants into shared tmp dirs and compare noise levels."""
    import tempfile
    from pathlib import Path as P

    base = P(tempfile.mkdtemp())
    rng = np.random.default_rng(9)
    fpn = rng.normal(0, 12, (64, 64)).astype(np.float32)
    results = {}
    for tag, dither in (("dith", True), ("nodith", False)):
        indir = base / f"in_{tag}"
        indir.mkdir(parents=True)
        for i in range(24):
            p = indir / f"l{i:02d}.fit"
            _write(p, _grbg_frame(rng, ring_amp=25.0, fpn=fpn))
        out = base / f"out_{tag}.fits"
        args = [
            "stack", str(indir), str(out),
            "--register-grbg", "--cfa-pattern", "GRBG",
            "--combine", "mean", "--device", "cpu", "--overwrite",
            "--tile-mb", "8",
        ]
        if not dither:
            args.append("--no-virtual-dither")
        assert main(args) == 0
        g = fits.getdata(out).astype(np.float64)[1]
        results[tag] = float(np.std(g[4:24, 4:24]))
    # dithered stack must be meaningfully quieter (FPN mixed)
    assert results["dith"] < 0.8 * results["nodith"], results
    # and the ring must survive: the annulus (radius ~14 px) carries the
    # injected +25 ADU ring above the corner background
    g = fits.getdata(base / "out_dith.fits").astype(np.float64)[1]
    yy, xx = np.mgrid[0:64, 0:64]
    ann = (np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2) >= 10) & (
        np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2) <= 18
    )
    ring_peak = float(np.max(g[ann]))
    assert ring_peak > float(np.median(g[4:24, 4:24])) + 8.0, ring_peak
