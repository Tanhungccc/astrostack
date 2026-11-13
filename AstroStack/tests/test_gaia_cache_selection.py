"""Gaia cache selection: densest covering field wins, coverage is angular.

Regression tests for the offline PCC catalog cache:
- among cached fields that cover the request, the DENSEST (largest mag
  limit, then radius) must be chosen, not whichever sorts first by name;
- coverage uses true angular separation (cos(dec) + RA wrap), so a cache
  centred across the RA 0/360 seam can still serve a request;
- a non-covering far-away cache must NOT satisfy the request.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from unittest import mock

from astrostack.photometric_calib import query_gaia_field

FIELDS = [
    "source_id", "ra", "dec", "phot_g_mean_mag",
    "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "parallax",
]


def _write_cache(cache_dir: Path, name: str, rows: list[dict]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _star(ra: float, dec: float, mag: float = 12.0, sid: int = 1) -> dict:
    return {
        "source_id": sid, "ra": ra, "dec": dec, "phot_g_mean_mag": mag,
        "phot_bp_mean_mag": mag - 0.3, "phot_rp_mean_mag": mag + 0.3,
        "bp_rp": 0.6, "parallax": "",
    }


def _ring(cache_ra: float, cache_dec: float, r_deg: float, n: int,
          start_sid: int = 1) -> list[dict]:
    """n stars on a ring of radius r_deg around the cache centre."""
    cosd = max(math.cos(math.radians(cache_dec)), 0.2)
    return [
        _star(cache_ra + r_deg * math.cos(2 * math.pi * i / n) / cosd,
              cache_dec + r_deg * math.sin(2 * math.pi * i / n),
              sid=start_sid + i)
        for i in range(n)
    ]


class TestGaiaCacheSelection:
    def test_densest_covering_cache_wins(self, tmp_path):
        # Two caches both cover the request. The SPARSE one (mag 15) sorts
        # first by filename; its stars sit on a 2.8-deg ring (outside the
        # 1-deg request circle). The DENSE one (mag 18) holds a 0.4-deg
        # ring of 40 stars. If selection preferred the sparse file, the
        # cache would look empty and re-query online.
        _write_cache(tmp_path, "gaia_150.0000_10.0000_3.000_15.0",
                     _ring(150.0, 10.0, 2.8, 40))
        _write_cache(tmp_path, "gaia_150.5000_10.5000_3.000_18.0",
                     _ring(150.5, 10.5, 0.4, 40, start_sid=1000))
        stars = query_gaia_field(150.5, 10.5, 1.0, mag_limit=14.0,
                                 cache_dir=tmp_path)
        assert len(stars) == 40
        assert all(1000 <= s.source_id < 1040 for s in stars)  # dense file

    def test_cache_across_ra_seam_is_used(self, tmp_path):
        # Cached field centred at RA 359.9; request at RA 0.1 — 0.2 deg
        # apart across the wrap. Planar (sra - ra) arithmetic sees 359.8 deg
        # and drops every row.
        rows = [_star(359.95 + (i % 3) * 0.02, 10.0 + (i % 5) * 0.02,
                      sid=i) for i in range(40)]
        _write_cache(tmp_path, "gaia_359.9000_10.0000_1.000_18.0", rows)
        stars = query_gaia_field(0.1, 10.0, 0.5, mag_limit=18.0,
                                 cache_dir=tmp_path)
        assert len(stars) >= 20  # cache hit, no network needed

    def test_non_covering_cache_is_rejected(self, tmp_path):
        # Dense cache 20 deg away must not serve this request: with the
        # network mocked out, the query must fall through and return [].
        _write_cache(tmp_path, "gaia_170.0000_10.0000_3.000_18.0",
                     _ring(170.0, 10.0, 0.4, 40))
        with mock.patch("astroquery.gaia.Gaia.launch_job_async",
                        side_effect=RuntimeError("offline")):
            stars = query_gaia_field(150.0, 10.0, 1.0, mag_limit=16.0,
                                     cache_dir=tmp_path)
        assert stars == []

    def test_magnitude_filter_applies_to_cached_rows(self, tmp_path, monkeypatch):
        rows = [_star(150.0, 10.0, mag=10.0 + i * 0.4, sid=i) for i in range(40)]
        _write_cache(tmp_path, "gaia_150.0000_10.0000_1.000_18.0", rows)
        # The sparse-cache guard (<=19 stars -> "too sparse, re-query")
        # must NOT send this offline test to the network: the cache has
        # only the 5 rows under mag 12 (mags 10.0..11.6).  Block the TAP
        # path so a fallback query would fail loudly instead of hitting
        # Gaia (rate-limit 429 made this test order-dependent).
        monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
        stars = query_gaia_field(150.0, 10.0, 0.5, mag_limit=12.0,
                                 cache_dir=tmp_path)
        assert stars and all(s.phot_g_mean_mag < 12.0 for s in stars)
