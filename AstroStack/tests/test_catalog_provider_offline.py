import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from astrostack.celestial.catalog_provider import (
    CatalogCoverageError,
    GaiaCatalogProvider,
    is_gaia_offline,
)
from astrostack.celestial.catalogs.gaia_patch import build_patch


def _fake_frame(ra, dec, radius, mag_limit):
    # deterministic small field around center, returned as GaiaStar-like objects
    ras = np.linspace(ra - 0.1, ra + 0.1, 20) % 360.0
    decs = np.linspace(dec - 0.1, dec + 0.1, 20)
    decs = np.clip(decs, -89.0, 89.0)
    g = np.linspace(10.0, min(float(mag_limit), 16.0), 20)
    bp_rp = np.linspace(0.5, 1.5, 20)
    out = []
    for i, (r, d, gv, br) in enumerate(zip(ras, decs, g, bp_rp)):
        out.append(
            SimpleNamespace(
                source_id=1000 + i,
                ra=float(r),
                dec=float(d),
                phot_g_mean_mag=float(gv),
                phot_bp_mean_mag=float(gv + br / 2),
                phot_rp_mean_mag=float(gv - br / 2),
                bp_rp=float(br),
                parallax=2.0,
            )
        )
    return out


def test_is_gaia_offline_env(monkeypatch):
    monkeypatch.delenv("ASTROSTACK_GAIA_OFFLINE", raising=False)
    assert is_gaia_offline() is False
    for v in ["1", "true", "YES", "on"]:
        monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", v)
        assert is_gaia_offline() is True
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "0")
    assert is_gaia_offline() is False


def test_query_cone_prefers_vendored_patch_over_csv(tmp_path, monkeypatch):
    vend = tmp_path / "vendored"
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    # build a vendored patch covering the field
    build_patch(150.0, 10.0, radius_deg=2.0, mag_limit=18.0, cache_root=vend, fetch=_fake_frame, min_stars=1)
    # also create a CSV cache covering same field
    csv_path = csv_dir / "gaia_150.0000_10.0000_2.000_18.0.csv"
    pd.DataFrame(
        {
            "source_id": [1, 2],
            "ra": [150.0, 150.01],
            "dec": [10.0, 10.01],
            "phot_g_mean_mag": [11.0, 12.0],
            "phot_bp_mean_mag": [11.5, 12.5],
            "phot_rp_mean_mag": [10.5, 11.5],
            "bp_rp": [1.0, 1.0],
            "parallax": [1.0, 1.0],
        }
    ).to_csv(csv_path, index=False)

    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    provider = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=csv_dir)
    res = provider.query_cone(150.0, 10.0, 0.5, mag_limit=17.0)
    assert res.provenance.source == "local_patch"
    assert len(res.records) > 0
    assert res.provenance.row_count == len(res.records)
    # records within cone and mag limit
    assert all(r.phot_g_mean_mag is not None and r.phot_g_mean_mag <= 17.0 for r in res.records)


def test_query_cone_falls_back_to_csv_cache(tmp_path, monkeypatch):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    csv_path = csv_dir / "gaia_150.0000_10.0000_1.000_16.0.csv"
    pd.DataFrame(
        {
            "source_id": [1, 2, 3],
            "ra": [150.0, 150.05, 150.9],  # last is outside 0.3 cone
            "dec": [10.0, 10.02, 10.0],
            "phot_g_mean_mag": [11.0, 12.0, 13.0],
            "phot_bp_mean_mag": [11.5, 12.5, 13.5],
            "phot_rp_mean_mag": [10.5, 11.5, 12.5],
            "bp_rp": [1.0, 1.0, 1.0],
            "parallax": [1.0, 1.0, 1.0],
        }
    ).to_csv(csv_path, index=False)

    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    provider = GaiaCatalogProvider(vendored_root=tmp_path / "no_vendored", csv_cache_dir=csv_dir)
    res = provider.query_cone(150.0, 10.0, 0.3, mag_limit=15.0)
    assert res.provenance.source == "local_csv_cache"
    assert len(res.records) == 2  # third filtered by cone
    gaia = res.to_gaia_stars()
    assert len(gaia) == 2
    assert gaia[0].ra == pytest.approx(150.0, abs=1e-6)


def test_query_cone_offline_fail_loud_without_coverage(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    provider = GaiaCatalogProvider(vendored_root=tmp_path / "empty", csv_cache_dir=tmp_path / "emptycsv")
    with pytest.raises(CatalogCoverageError) as ei:
        provider.query_cone(10.0, -20.0, 0.5, mag_limit=14.0)
    msg = str(ei.value)
    assert "10.000000" in msg
    assert "-20.000000" in msg
    assert "0.5000" in msg
    assert "14.00" in msg
    assert "Remediation" in msg


def test_query_cone_allow_empty_returns_empty_local(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    provider = GaiaCatalogProvider(vendored_root=tmp_path / "empty", csv_cache_dir=tmp_path / "emptycsv")
    res = provider.query_cone(10.0, -20.0, 0.5, mag_limit=14.0, allow_empty=True)
    assert len(res.records) == 0
    assert res.provenance.source == "local_none"


def test_coverage_reports_vendored(tmp_path):
    vend = tmp_path / "vendored"
    build_patch(80.0, -5.0, radius_deg=2.0, mag_limit=18.0, cache_root=vend, fetch=_fake_frame, min_stars=1)
    provider = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=tmp_path / "csv", offline=True)
    cov = provider.coverage(80.1, -5.0, 0.5, mag_limit=17.0)
    assert cov.covered is True
    assert cov.source == "local_patch"
    miss = provider.coverage(180.0, 50.0, 0.5, mag_limit=17.0)
    assert miss.covered is False


def test_query_cone_network_path_contract(tmp_path, monkeypatch):
    """Regression: network path must map GaiaStar -> CatalogRecord with the
    correct field names (ra/dec), provenance and coverage (was broken by the
    catalog-unification refactor: ra_deg/dec_deg + CoverageInfo.complete)."""
    import astrostack.photometric_calib as pc_mod

    fetched = {}

    def fake_fetch(ra, dec, radius, ml, lo, hi, cache_dir, cache_file, fields):
        fetched["args"] = (ra, dec, radius, ml)
        return _fake_frame(ra, dec, radius, ml)

    monkeypatch.setattr(pc_mod, "_fetch_gaia_field_network", fake_fetch)
    monkeypatch.delenv("ASTROSTACK_GAIA_OFFLINE", raising=False)
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "empty",
        csv_cache_dir=tmp_path / "csv",
        offline=False,
        allow_network=True,
    )
    res = provider.query_cone(150.0, 10.0, 0.5, mag_limit=17.0)
    assert fetched["args"] == (150.0, 10.0, 0.5, 17.0)
    assert res.provenance.source == "network"
    assert res.coverage is not None and res.coverage.source == "network"
    assert len(res.records) > 0
    first = res.records[0]
    assert first.ra == pytest.approx(res.records[0].ra)
    assert 149.9 <= first.ra <= 150.1 and 9.9 <= first.dec <= 10.1
    assert first.phot_g_mean_mag is not None and first.phot_g_mean_mag <= 17.0
    gaia = res.to_gaia_stars()
    assert len(gaia) == len(res.records)
    assert gaia[0].source_id == 1000


def test_to_star_catalog(tmp_path, monkeypatch):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    pd.DataFrame(
        {
            "source_id": [1],
            "ra": [123.4],
            "dec": [-5.6],
            "phot_g_mean_mag": [9.5],
            "phot_bp_mean_mag": [10.0],
            "phot_rp_mean_mag": [9.0],
            "bp_rp": [1.0],
            "parallax": [1.0],
        }
    ).to_csv(csv_dir / "gaia_123.4000_-5.6000_1.000_16.0.csv", index=False)
    provider = GaiaCatalogProvider(vendored_root=tmp_path / "v", csv_cache_dir=csv_dir, offline=True)
    res = provider.query_cone(123.4, -5.6, 0.2)
    cat = res.to_star_catalog()
    assert cat.stars.shape[0] == 1
    assert float(cat.stars[0, 0]) == pytest.approx(123.4)
    assert float(cat.stars[0, 2]) == pytest.approx(9.5)
