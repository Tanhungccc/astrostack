"""Interaction-matrix verification: combinations must not cancel signal.

User directive: "nhớ test xem cái nào kết hợp cái nào mà không triệt tiêu
lẫn nhau để sắp xếp ma trận hợp lí" — every claimed-helpful pairing must
be verified end-to-end.

Covered pairings:
1. --normalize addscale + --combine weighted_sigma_clip + --rejection-map
   (global normalization + weight-aware rejection + sidecar all at once).
2. --normalize addscale + --combine sigma-clip (reading order: normalize
   before rejection).
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main

BASE = 100.0


def _write_frames(directory, *, n=6, seed=7):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    offsets = (0.0, 25.0, 0.0, 25.0, 0.0, 0.0)
    gains = (1.0, 1.0, 1.6, 1.6, 1.0, 1.0)
    for i in range(n):
        img = BASE + offsets[i] + rng.normal(0, 2.0, (128, 128))
        img = (img * gains[i]).astype(np.float32)
        p = directory / f"f{i}.fits"
        fits.PrimaryHDU(img).writeto(p)
        paths.append(p)
    return paths


def test_normalize_wsc_rejectionmap_combined(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    # inject a hot spike in the last frame (would survive mean/max)
    with fits.open(paths[5]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32).copy()
    data[60, 60] = 8000.0
    fits.PrimaryHDU(data).writeto(paths[5], overwrite=True)

    out = tmp_path / "combined.fits"
    rmap = tmp_path / "reject.map"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "weighted_sigma_clip",
            "--normalize",
            "addscale",
            "--weight",
            "auto",
            "--rejection-map",
            str(rmap),
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    # normalized backgrounds converge to BASE; spike rejected
    assert float(np.nanmedian(data)) == pytest.approx(BASE, abs=6.0)
    assert float(data[60, 60]) < 300.0
    # rejection-map sidecar exists with correct shape and flags the spike
    assert rmap.exists()
    mask = np.fromfile(rmap, dtype=np.uint8).reshape(6, 128, 128)
    assert mask.shape == (6, 128, 128)
    assert mask[5, 60, 60] == 1
    assert mask[5].sum() > 0


def test_normalize_sigma_clip_combined(tmp_path) -> None:
    paths = _write_frames(tmp_path, n=5)
    out = tmp_path / "sc.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "sigma-clip",
            "--normalize",
            "addscale",
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    assert float(np.nanmedian(data)) == pytest.approx(BASE, abs=6.0)
