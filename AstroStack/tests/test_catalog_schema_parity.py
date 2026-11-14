"""Schema parity tests between local catalog sources (plan R-CAT-3).

The vendored parquet patches and the ``~/.astrostack/gaia_cache`` CSV files
must produce equivalent typed ``CatalogRecord`` / ``GaiaStar`` values for the
same stars: same units (RA/Dec in degrees, mag), same strict mag filter
(``mag >= mag_limit`` excluded), same cone filter, and the same field
mapping.  Float values stored as float32 in parquet are compared with
float32 tolerance; row selection semantics must match exactly.
"""
import numpy as np
import pandas as pd
import pytest

from astrostack.celestial.catalog_provider import GaiaCatalogProvider
from astrostack.celestial.catalogs.gaia_patch import build_patch


def _star_frame(ra, dec, radius, mag_limit):
    """Deterministic field: 8 stars with varied colors, plus one at the
    mag boundary that must be excluded by the strict filter."""
    stars = []
    for i in range(8):
        ra_i = ra - 0.05 + i * 0.02
        dec_i = dec - 0.05 + i * 0.02
        g = 9.0 + 0.7 * i
        bp_rp = 0.4 + 0.15 * i
        stars.append(
            {
                "source_id": 100 + i,
                "ra": float(ra_i),
                "dec": float(dec_i),
                "phot_g_mean_mag": float(g),
                "phot_bp_mean_mag": float(g + bp_rp / 2),
                "phot_rp_mean_mag": float(g - bp_rp / 2),
                "bp_rp": float(bp_rp),
                "parallax": 1.0 + 0.1 * i,
            }
        )
    # Boundary star exactly at mag_limit: strict filter must exclude it.
    stars.append(
        {
            "source_id": 999,
            "ra": float(ra),
            "dec": float(dec),
            "phot_g_mean_mag": float(mag_limit),
            "phot_bp_mean_mag": float(mag_limit),
            "phot_rp_mean_mag": float(mag_limit),
            "bp_rp": 1.0,
            "parallax": 1.0,
        }
    )
    return stars


def _fetch_stub_factory(stars):
    def fetch(ra, dec, radius, mag_limit):
        # mimic a GaiaStar-like object with attributes
        from types import SimpleNamespace

        return [
            SimpleNamespace(
                source_id=s["source_id"],
                ra=s["ra"],
                dec=s["dec"],
                phot_g_mean_mag=s["phot_g_mean_mag"],
                phot_bp_mean_mag=s["phot_bp_mean_mag"],
                phot_rp_mean_mag=s["phot_rp_mean_mag"],
                bp_rp=s["bp_rp"],
                parallax=s["parallax"],
            )
            for s in stars
        ]

    return fetch


@pytest.fixture()
def parity_fields(tmp_path):
    stars = _star_frame(150.0, 10.0, 2.0, 14.0)
    vend = tmp_path / "vendored"
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    build_patch(
        150.0,
        10.0,
        radius_deg=2.0,
        mag_limit=14.0,
        cache_root=vend,
        fetch=_fetch_stub_factory(stars),
        min_stars=1,
    )
    rows = {k: [s[k] for s in stars] for k in stars[0]}
    pd.DataFrame(rows).to_csv(
        csv_dir / "gaia_150.0000_10.0000_2.000_14.0.csv", index=False
    )
    return stars, vend, csv_dir


def _query(provider, mag_limit=13.5):
    return provider.query_cone(150.0, 10.0, 0.5, mag_limit=mag_limit)


def test_parity_csv_vs_vendored_records(parity_fields):
    stars, vend, csv_dir = parity_fields
    pv = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=csv_dir / "none", offline=True)
    pc = GaiaCatalogProvider(vendored_root=vend / "none", csv_cache_dir=csv_dir, offline=True)
    rv = _query(pv)
    rc = _query(pc)
    assert rv.provenance.source == "local_patch"
    assert rc.provenance.source == "local_csv_cache"
    # Same star set: boundary star (mag == mag_limit) excluded in both;
    # star 7 (gmag 13.9) is above mag_limit=13.5 and excluded too.
    assert len(rv.records) == len(rc.records) == 7
    # Vendored patches (build_patch contract) carry no source_id column;
    # the CSV cache preserves it. Key records by rounded (ra, dec).
    assert all(r.source_id is None for r in rv.records)
    assert sorted(r.source_id for r in rc.records) == sorted(
        s["source_id"] for s in stars[:7]
    )

    rec_v = {round(r.ra, 9): r for r in rv.records}
    rec_c = {round(r.ra, 9): r for r in rc.records}
    assert set(rec_v) == set(rec_c)
    for key in rec_v:
        a, b = rec_v[key], rec_c[key]
        # ra/dec are float64 in both sources: exact parity.
        assert a.ra == pytest.approx(b.ra, abs=1e-9)
        assert a.dec == pytest.approx(b.dec, abs=1e-9)
        # gmag: parquet stores float32; compare at float32 tolerance.
        assert a.phot_g_mean_mag == pytest.approx(
            b.phot_g_mean_mag, rel=2e-6, abs=2e-6
        )
        assert a.bp_rp == pytest.approx(b.bp_rp, rel=2e-6, abs=2e-6)
        if a.parallax is not None and b.parallax is not None:
            assert a.parallax == pytest.approx(b.parallax, rel=2e-6, abs=2e-6)


def test_parity_gaia_star_conversion(parity_fields):
    stars, vend, csv_dir = parity_fields
    pv = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=csv_dir / "none", offline=True)
    pc = GaiaCatalogProvider(vendored_root=vend / "none", csv_cache_dir=csv_dir, offline=True)
    gv = _query(pv).to_gaia_stars()
    gc = _query(pc).to_gaia_stars()
    assert len(gv) == len(gc) == 7
    mv = {round(g.ra, 9): g for g in gv}
    mc = {round(g.ra, 9): g for g in gc}
    assert set(mv) == set(mc)
    for key in mv:
        a, b = mv[key], mc[key]
        assert a.ra == pytest.approx(b.ra, abs=1e-9)
        assert a.dec == pytest.approx(b.dec, abs=1e-9)
        assert a.phot_g_mean_mag == pytest.approx(b.phot_g_mean_mag, rel=2e-6, abs=2e-6)
        assert a.bp_rp == pytest.approx(b.bp_rp, rel=2e-6, abs=2e-6)
        # bp_rp must equal bp - rp when both mags are present (CSV path) and
        # equal the stored bp_rp (vendored path) within float32 tolerance.
        s = next(s for s in stars if round(s["ra"], 9) == key)
        assert a.bp_rp == pytest.approx(s["bp_rp"], rel=2e-6, abs=2e-6)
        # source_id semantics: preserved in CSV, sentinel -1 in vendored.
        assert b.source_id == s["source_id"]
        assert a.source_id == -1


def test_parity_strict_mag_filter_boundary(parity_fields):
    stars, vend, csv_dir = parity_fields
    pv = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=csv_dir / "none", offline=True)
    pc = GaiaCatalogProvider(vendored_root=vend / "none", csv_cache_dir=csv_dir, offline=True)
    # mag_limit exactly at boundary star's magnitude: excluded (strict <).
    rv = _query(pv, mag_limit=14.0)
    rc = _query(pc, mag_limit=14.0)
    assert all(round(r.ra, 9) != round(float(stars[-1]["ra"]), 9) for r in rv.records)
    assert all(r.source_id != 999 for r in rc.records)


def test_parity_units_degrees_and_cone(parity_fields):
    stars, vend, csv_dir = parity_fields
    pv = GaiaCatalogProvider(vendored_root=vend, csv_cache_dir=csv_dir / "none", offline=True)
    pc = GaiaCatalogProvider(vendored_root=vend / "none", csv_cache_dir=csv_dir, offline=True)
    # Cone of 0.01 deg centered on the field must drop stars beyond it in
    # both sources with identical row selection.
    rv = pv.query_cone(150.0, 10.0, 0.01, mag_limit=13.5)
    rc = pc.query_cone(150.0, 10.0, 0.01, mag_limit=13.5)
    assert len(rv.records) == len(rc.records)
    assert sorted(r.source_id for r in rv.records) == sorted(r.source_id for r in rc.records)
    for r in rv.records:
        assert 0.0 <= r.ra < 360.0 and -90.0 <= r.dec <= 90.0
