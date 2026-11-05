"""Virtual dither: identity-transform registered frames must mix FPN.

Regression for the Seestar LP noise floor: stacking at identity keeps
per-pixel fixed-pattern noise at full strength (measured 24.9 vs 11.8 ADU
local std on 150 real frames).  The deterministic sub-pixel dither forces
the fused-CUDA remap to interpolate between neighbours, roughly halving
FPN while leaving real signal (nebula ring) intact.

The dither lives in the fused CUDA batch path (the real-data route for
large identity-transform runs); frames must be >= 2 MP so the batch path
engages, hence the size and the CUDA gate.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main

H = W = 1450  # 2.1 MP — above the fused-batch gate


def _cuda_usable():
    import importlib.util

    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except Exception as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")


def _grbg_frame(rng, ring_amp=0.0, fpn=None):
    m = np.full((H, W), 1000.0, dtype=np.float32)
    if ring_amp:
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.sqrt((yy - H // 2) ** 2 + (xx - W // 2) ** 2)
        m += (ring_amp * np.exp(-((r - 120) ** 2) / 400.0)).astype(np.float32)
    if fpn is not None:
        m += fpn
    m += rng.normal(0, 4, (H, W)).astype(np.float32)
    return m.astype(np.float32)


def _write(path, mosaic):
    hdu = fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _stack(tmp, tag, fpn, rng, dither):
    indir = tmp / f"in_{tag}"
    indir.mkdir(parents=True, exist_ok=True)
    for i in range(12):
        _write(indir / f"l{i:02d}.fit", _grbg_frame(rng, ring_amp=25.0, fpn=fpn))
    out = tmp / f"out_{tag}.fits"
    args = [
        "stack", str(indir), str(out),
        "--register-grbg", "--cfa-pattern", "GRBG",
        "--combine", "mean", "--device", "cuda", "--overwrite",
        "--tile-mb", "64",
    ]
    if not dither:
        args.append("--no-virtual-dither")
    assert main(args) == 0
    return fits.getdata(out).astype(np.float64)


def test_virtual_dither_mixes_fpn_and_keeps_ring(tmp_path):
    _cuda_usable()
    rng = np.random.default_rng(5)
    fpn = rng.normal(0, 12, (H, W)).astype(np.float32)  # fixed across frames

    dith = _stack(tmp_path, "dith", fpn, rng, dither=True)
    hdr = fits.getheader(tmp_path / "out_dith.fits")
    assert hdr.get("VDITHER") is True
    nodith = _stack(tmp_path, "nodith", fpn, rng, dither=False)
    assert fits.getheader(tmp_path / "out_nodith.fits").get("VDITHER") is None

    # noise (corner patch, away from the ring): dither must mix FPN
    std_d = float(np.std(dith[1, 40:340, 40:340]))
    std_n = float(np.std(nodith[1, 40:340, 40:340]))
    assert std_d < 0.8 * std_n, (std_d, std_n)

    # ring preserved: annulus (r ~120) peak above local background + 8 ADU
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((yy - H // 2) ** 2 + (xx - W // 2) ** 2)
    ann = (r >= 100) & (r <= 140)
    ring_peak = float(np.max(dith[1][ann]))
    bg = float(np.median(dith[1][40:340, 40:340]))
    assert ring_peak > bg + 8.0, (ring_peak, bg)
