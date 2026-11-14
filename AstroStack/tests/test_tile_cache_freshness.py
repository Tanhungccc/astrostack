"""S5 — the tile cache must not serve pixels from a previous file version."""

from __future__ import annotations

import os

import numpy as np
from astropy.io import fits

from astrostack.fits_stack import _READ_TILE_CACHE, _cached_read_tile


def test_cached_tile_is_not_stale_after_rewrite(tmp_path) -> None:
    _READ_TILE_CACHE.clear()
    path = tmp_path / "frame.fits"
    fits.writeto(path, np.zeros((8, 8), dtype=np.float32), overwrite=True)
    first = _cached_read_tile(path, 0, 8, 0, 8)
    assert np.all(first == 0.0)

    fits.writeto(path, np.ones((8, 8), dtype=np.float32), overwrite=True)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))

    second = _cached_read_tile(path, 0, 8, 0, 8)
    assert np.all(second == 1.0)
