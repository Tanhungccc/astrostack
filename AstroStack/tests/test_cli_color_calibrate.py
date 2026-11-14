"""CLI `color-calibrate` surface tests (plan P1.4): preflight guidance,
provenance header cards, and loud `--no-fallback` failure (exit 2)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import astrostack.photometric_calib as pcb
from astrostack.celestial.catalog_provider import CoverageInfo
from astrostack.photometric_calib import GaiaStar
from astrostack.cli import main as cli_main


W = 240
H = 180


def _make_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [W / 2, H / 2]
    wcs.wcs.crval = [150.0, 10.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _synthetic_field():
    """25-star field (>= preflight min_stars=20, >= PCC min_matches=10)."""
    from astrostack.photometric_calib import bp_rp_to_temperature, temperature_to_rgb

    wcs = _make_wcs()
    yy, xx = np.mgrid[0:H, 0:W]
    image = np.full((H, W, 3), 100.0, dtype=np.float32)
    gaia = []
    positions = []
    for i in range(25):
        x = 35.0 + (i % 5) * 30.0
        y = 25.0 + (i // 5) * 30.0
        bp_rp = 0.3 + 0.05 * (i % 10)
        ra, dec = wcs.all_pix2world(x, y, 0)
        gaia.append(
            GaiaStar(
                source_id=1000 + i,
                ra=float(ra),
                dec=float(dec),
                phot_g_mean_mag=11.0,
                phot_bp_mean_mag=11.0 + bp_rp / 2,
                phot_rp_mean_mag=11.0 - bp_rp / 2,
                bp_rp=bp_rp,
                parallax=2.0,
            )
        )
        positions.append((float(x), float(y)))
        cat_rgb = np.asarray(temperature_to_rgb(bp_rp_to_temperature(bp_rp)))
        for c in range(3):
            image[..., c] += float(300.0 * cat_rgb[c]) * np.exp(
                -((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2)
            )
    return image, wcs, gaia, positions


def _write_fits(path, image, wcs):
    hdr = wcs.to_header(relax=True)
    data = np.moveaxis(image, -1, 0).astype(np.float32)
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)


@pytest.fixture()
def local_coverage_field(tmp_path, monkeypatch):
    """Deterministic local coverage: provider coverage() + local query both
    report the same 25-star field from a synthetic CSV cache."""
    from astrostack.celestial import catalog_provider as cpm

    image, wcs, gaia, positions = _synthetic_field()
    records = [
        cpm.CatalogRecord(
            ra=g.ra, dec=g.dec, phot_g_mean_mag=g.phot_g_mean_mag,
            bp_rp=g.bp_rp, source_id=g.source_id,
        )
        for g in gaia
    ]
    result = cpm.CatalogQueryResult(
        records=records,
        provenance=cpm.CatalogProvenance(
            source="local_csv_cache", row_count=len(records)
        ),
    )
    monkeypatch.setattr(
        cpm.GaiaCatalogProvider,
        "coverage",
        lambda self, *a, **k: CoverageInfo(
            covered=True, source="local_csv_cache", detail="test coverage"
        ),
    )
    monkeypatch.setattr(cpm.GaiaCatalogProvider, "_query_vendored", lambda self, *a, **k: None)
    monkeypatch.setattr(cpm.GaiaCatalogProvider, "_query_csv_cache", lambda self, *a, **k: result)
    return image, wcs, gaia, positions


def test_cli_gaia_happy_path(tmp_path, monkeypatch, capsys, local_coverage_field):
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    image, wcs, gaia, _positions = local_coverage_field
    monkeypatch.setattr(pcb, "query_gaia_field", lambda *a, **k: list(gaia))
    src = tmp_path / "in.fits"
    out = tmp_path / "out.fits"
    _write_fits(src, image, wcs)

    rc = cli_main(["color-calibrate", str(src), str(out), "--method", "gaia", "--overwrite"])

    assert rc == 0
    captured = capsys.readouterr().out
    assert "Catalog preflight: ok" in captured
    assert "Method: photometric_gaia" in captured
    assert "usable: 25" in captured
    with fits.open(out) as hdul:
        hdr = hdul[0].header
        assert hdr["COLMETH"] == "photometric_gaia"
        assert hdr["PCCSRC"] == "local_csv_cache"
        assert "PCCRSN" not in hdr


def test_cli_no_fallback_fails_loud(tmp_path, monkeypatch, capsys, local_coverage_field):
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    image, wcs, _gaia, _positions = local_coverage_field
    monkeypatch.setattr(pcb, "query_gaia_field", lambda *a, **k: [])
    src = tmp_path / "in.fits"
    out = tmp_path / "out.fits"
    _write_fits(src, image, wcs)

    rc = cli_main(
        ["color-calibrate", str(src), str(out), "--method", "gaia",
         "--no-fallback", "--overwrite"]
    )

    captured = capsys.readouterr()
    assert rc == 2
    assert "fallback is disabled" in (captured.err + captured.out)
    assert not out.exists()


def test_cli_uncovered_preflight_guidance(tmp_path, monkeypatch, capsys, local_coverage_field):
    """Offline + uncovered cone: loud guidance, then (default) labeled fallback."""
    from astrostack.celestial import catalog_provider as cpm

    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    monkeypatch.setattr(
        cpm.GaiaCatalogProvider,
        "coverage",
        lambda self, *a, **k: CoverageInfo(
            covered=False, source=None, detail="no local Gaia coverage"
        ),
    )
    image, wcs, _gaia, _positions = local_coverage_field
    monkeypatch.setattr(pcb, "query_gaia_field", lambda *a, **k: [])
    src = tmp_path / "in.fits"
    out = tmp_path / "out.fits"
    _write_fits(src, image, wcs)

    rc = cli_main(["color-calibrate", str(src), str(out), "--method", "gaia", "--overwrite"])

    assert rc == 0
    captured = capsys.readouterr().out
    assert "Catalog preflight: uncovered" in captured
    assert "catalog guidance:" in captured
    assert "fallback used:" in captured
    with fits.open(out) as hdul:
        hdr = hdul[0].header
        assert hdr["COLMETH"] == "star_wb"
        assert hdr["PCCSRC"] == "unknown"
        assert "too_few_catalog_stars" in hdr["PCCRSN"]
