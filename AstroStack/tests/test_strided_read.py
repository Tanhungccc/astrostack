"""Strided FITS read + global normalize stats (speed S1/A9)."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

from astrostack.fits_io import read_tile_strided
from astrostack.fits_stack import _estimate_frame_normalization


def test_strided_read_matches_full_sample_2d(tmp_path):
    rng = np.random.default_rng(4)
    data = rng.normal(1000.0, 5.0, (37, 29)).astype(np.float32)
    path = tmp_path / "frame.fit"
    fits.writeto(path, data, overwrite=True)
    sampled = read_tile_strided(path, step=4)
    np.testing.assert_array_equal(sampled, data[::4, ::4])


def test_strided_read_matches_full_sample_3d(tmp_path):
    rng = np.random.default_rng(5)
    data = rng.normal(1000.0, 5.0, (3, 21, 17)).astype(np.float32)
    path = tmp_path / "cube.fit"
    fits.writeto(path, data, overwrite=True)
    sampled = read_tile_strided(path, step=4)
    np.testing.assert_array_equal(sampled, data[:, ::4, ::4])


def test_normalize_stats_match_full_frame_sample(tmp_path):
    rng = np.random.default_rng(6)
    paths = []
    arrays = []
    for i in range(2):
        data = rng.normal(1000.0 + 50.0 * i, 5.0, (32, 24)).astype(np.float32)
        path = tmp_path / f"n{i}.fit"
        fits.writeto(path, data, overwrite=True)
        paths.append(path)
        arrays.append(data)
    locations, scales = _estimate_frame_normalization(
        paths, arrays[0].shape, workers=1
    )
    expected_loc = []
    expected_scale = []
    for data in arrays:
        sub = data[::4, ::4]
        finite = sub[np.isfinite(sub)]
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median)))
        expected_loc.append(median)
        expected_scale.append(1.4826 * mad)
    np.testing.assert_array_equal(locations, np.asarray(expected_loc))
    np.testing.assert_array_equal(scales, np.asarray(expected_scale))
