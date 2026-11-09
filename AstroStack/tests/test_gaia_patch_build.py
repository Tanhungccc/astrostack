"""Tests for the Gaia patch builder (offline — fake TAP source injected)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest

from astrostack.celestial.catalogs.gaia_patch import (_default_fetch,
                                                      build_patch,
                                                      catalog_cache_path,
                                                      load_cached_patch,
                                                      tile_centers)
from astrostack.errors import WCSBootstrapError


@dataclass
class _Star:
    ra: float
    dec: float
    phot_g_mean_mag: float
    bp_rp: float = 0.8
    parallax: float = 2.0


def _fake_fetch(n=200, seed=3):
    rng = np.random.default_rng(seed)

    def fetch(ra, dec, radius, mag_limit):
        return [_Star(ra + rng.uniform(-0.5, 0.5), dec + rng.uniform(-0.5, 0.5),
                      rng.uniform(6.0, mag_limit))
                for _ in range(n)]

    return fetch


def test_build_writes_parquet_and_provenance(tmp_path):
    path = build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch())
    assert path == catalog_cache_path(57.15, 24.19, tmp_path)
    assert path.exists()

    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    entry = index[path.stem]
    assert entry["n_stars"] == 200
    assert entry["pm_applied"] is False
    assert entry["license"].startswith("Gaia DR3")
    assert entry["mag_limit"] == 14.0
    assert set(entry["columns"]) >= {"ra", "dec", "gmag"}


def test_patch_loads_through_offline_contract(tmp_path):
    build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch())
    catalog = load_cached_patch(57.15, 24.19, cache_root=tmp_path)
    stars = catalog.cone(57.15, 24.19, 1.0)
    assert stars.shape[1] >= 3
    assert stars.shape[0] > 0
    # brightest first along column 2
    assert np.all(np.diff(stars[:, 2]) >= 0)


def test_gmag_is_ascending_in_the_file(tmp_path):
    import pandas as pd

    path = build_patch(10.0, -20.0, cache_root=tmp_path, fetch=_fake_fetch())
    frame = pd.read_parquet(path)
    assert np.all(np.diff(frame["gmag"].to_numpy()) >= 0)


def test_idempotent_unless_force(tmp_path):
    path = build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch(n=150))
    mtime = path.stat().st_mtime_ns
    build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch(n=300))
    import pandas as pd
    assert len(pd.read_parquet(path)) == 150  # untouched
    build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch(n=300), force=True)
    assert len(pd.read_parquet(path)) == 300
    assert path.stat().st_mtime_ns >= mtime


def test_empty_source_is_loud(tmp_path):
    with pytest.raises(WCSBootstrapError, match="0 stars"):
        build_patch(57.15, 24.19, cache_root=tmp_path, fetch=lambda *a: [])


def test_too_few_stars_is_loud(tmp_path):
    with pytest.raises(WCSBootstrapError, match="min_stars"):
        build_patch(57.15, 24.19, cache_root=tmp_path, fetch=_fake_fetch(n=5),
                    min_stars=100)


def test_missing_patch_raises_typed_error(tmp_path):
    with pytest.raises(WCSBootstrapError):
        load_cached_patch(123.0, 45.0, cache_root=tmp_path)


def test_tile_centers_cover_the_cone():
    import math

    ra, dec, radius, tile = 57.15, 24.19, 2.6, 0.9
    centres = tile_centers(ra, dec, radius, tile)
    assert centres
    # every point on the cone rim must fall inside some tile
    for bearing in range(0, 360, 15):
        ang = math.radians(bearing)
        p_ra = ra + radius * math.cos(ang) / math.cos(math.radians(dec))
        p_dec = dec + radius * math.sin(ang)
        assert any(
            math.hypot((p_ra - c_ra) * math.cos(math.radians(dec)), p_dec - c_dec)
            <= tile * 1.0001 for c_ra, c_dec in centres
        ), bearing


def test_default_fetch_tiles_and_dedupes():
    calls = []

    def tile_fetch(ra, dec, radius):
        calls.append((ra, dec, radius))
        return [_Star(ra, dec, 10.0), _Star(ra + 0.01, dec, 9.0)]

    rows = _default_fetch(57.15, 24.19, 2.6, 14.0, tile_deg=0.9,
                          tile_fetch=tile_fetch)
    assert len(calls) > 1                      # tiled
    assert len(rows) == len(calls) * 2         # fake stars have no source_id
    small = _default_fetch(57.15, 24.19, 0.5, 14.0, tile_deg=0.9,
                           tile_fetch=tile_fetch)
    assert len(small) == 2 and len(calls) > 1  # single tile for small radius


def test_default_fetch_failing_tile_is_loud():
    state = {"n": 0}

    def flaky(ra, dec, radius):
        state["n"] += 1
        raise RuntimeError("HTTP 500")

    with pytest.raises(WCSBootstrapError, match="partial catalog"):
        _default_fetch(57.15, 24.19, 2.6, 14.0, tile_deg=0.9, tile_fetch=flaky)
