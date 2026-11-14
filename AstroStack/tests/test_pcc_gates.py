"""PCC quality gates, provenance and linear-input contract (plan P1.3).

Gates (card 40): min matches, outlier-reject ratio, gain sanity bounds.
Every fallback must be labeled (``fallback_reason`` + ``provenance``).
"""
import logging

import numpy as np
import pytest
from astropy.wcs import WCS

import astrostack.photometric_calib as pcb
from astrostack.photometric_calib import (
    GaiaStar,
    PCCGateConfig,
    photometric_color_calibration,
)
from astrostack.celestial.catalog_provider import (
    GaiaCatalogProvider,
    assess_catalog_readiness,
)


W = 240
H = 180
SCALE_ARCSEC_PX = 1.0


def _make_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [W / 2, H / 2]
    wcs.wcs.crval = [150.0, 10.0]
    wcs.wcs.cdelt = [-SCALE_ARCSEC_PX / 3600.0, SCALE_ARCSEC_PX / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _grid_positions(n_x=4, n_y=3, spacing=36):
    xs = np.arange(n_x) * spacing + 40
    ys = np.arange(n_y) * spacing + 30
    return [(float(x), float(y)) for y in ys for x in xs][:12]


def _synthetic_field(measured_ratios_by_star):
    """Build an RGB image + Gaia stars whose catalog colors come from the
    standard BP-RP -> temperature -> RGB mapping; measured per-star channel
    amplitudes come from ``measured_ratios_by_star(idx, cat_rgb)``."""
    from astrostack.photometric_calib import bp_rp_to_temperature, temperature_to_rgb

    wcs = _make_wcs()
    positions = _grid_positions()
    yy, xx = np.mgrid[0:H, 0:W]
    image = np.full((H, W, 3), 100.0, dtype=np.float32)
    gaia = []
    for i, (x, y) in enumerate(positions):
        bp_rp = 0.3 + 0.12 * i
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
        cat_rgb = np.asarray(temperature_to_rgb(bp_rp_to_temperature(bp_rp)))
        amps = measured_ratios_by_star(i, cat_rgb)
        for c in range(3):
            image[..., c] += float(amps[c]) * np.exp(
                -((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2)
            )
    return image, wcs, gaia, positions


def _patch_query(monkeypatch, gaia):
    monkeypatch.setattr(pcb, "query_gaia_field", lambda *a, **k: list(gaia))


def test_happy_path_provenance_and_gains(monkeypatch):
    def ratios(i, cat_rgb):
        return 300.0 * cat_rgb * np.array([1.2, 1.0, 0.8])

    image, wcs, gaia, positions = _synthetic_field(ratios)
    _patch_query(monkeypatch, gaia)
    res = photometric_color_calibration(image, wcs, detected_stars=positions)
    assert res.method == "photometric_gaia"
    assert res.fallback_reason is None
    assert res.provenance is not None
    assert res.provenance.n_detected == 12
    assert res.provenance.n_catalog == 12
    assert res.provenance.n_pairs == 12
    assert res.provenance.n_usable == 12
    assert res.provenance.linear_input is True
    assert max(res.r_squared) > 0.9
    # Recovered color: R/G measured 1.2 -> gain ratio k_r/k_g = 1/1.2 < 1,
    # B/G measured 0.8 -> k_b/k_g = 1.25 > 1; all within sanity bounds.
    assert res.gains[0] < res.gains[1] < res.gains[2]


def test_gate_too_few_detected(monkeypatch):
    image, wcs, gaia, positions = _synthetic_field(
        lambda i, c: 300.0 * c * (1.0, 1.0, 1.0)
    )
    _patch_query(monkeypatch, gaia)
    res = photometric_color_calibration(
        image, wcs, detected_stars=positions[:9]
    )
    assert res.method == "star_wb"
    assert res.fallback_reason is not None
    assert "too_few_detected_stars" in res.fallback_reason
    assert res.provenance is not None


def test_gate_outlier_ratio(monkeypatch):
    rng = np.random.default_rng(7)

    def ratios(i, cat_rgb):
        if i < 8:
            return 300.0 * cat_rgb * (1.2, 1.0, 0.8)
        # 4/12 bogus colors: repeated-median rejects them, ratio 1/3.
        return 300.0 * cat_rgb * rng.uniform(0.3, 2.5, size=3)

    image, wcs, gaia, positions = _synthetic_field(ratios)
    _patch_query(monkeypatch, gaia)
    # Tighter gate than the 1/3 default: 4/12 = 0.33 fails at 0.3.
    res = photometric_color_calibration(
        image, wcs, detected_stars=positions,
        gates=PCCGateConfig(max_outlier_ratio=0.3),
    )
    assert res.method in ("star_wb", "gray_world")
    assert res.fallback_reason is not None
    assert "outlier_ratio" in res.fallback_reason
    assert res.provenance.outlier_ratio is not None
    assert res.provenance.outlier_ratio > 0.3


def test_gate_gain_sanity(monkeypatch):
    def ratios(i, cat_rgb):
        # Uniform 3x red/blue excess: gains collapse to ~1/3 -> out of bounds.
        return 300.0 * cat_rgb * (3.0, 1.0, 3.0)

    image, wcs, gaia, positions = _synthetic_field(ratios)
    _patch_query(monkeypatch, gaia)
    res = photometric_color_calibration(image, wcs, detected_stars=positions)
    assert res.method in ("star_wb", "gray_world")
    assert res.fallback_reason is not None
    assert "gain_outside_sanity_bounds" in res.fallback_reason


def test_gate_low_r_squared_warns_not_fails(monkeypatch, caplog):
    def ratios(i, cat_rgb):
        # Slightly noisy but sane gains; r2 may be lowish, no gate on r2.
        jitter = 1.0 + 0.05 * np.sin(7.0 * i)
        return 300.0 * cat_rgb * (1.2 * jitter, 1.0, 0.8 / jitter)

    image, wcs, gaia, positions = _synthetic_field(ratios)
    _patch_query(monkeypatch, gaia)
    with caplog.at_level(logging.WARNING, logger="astrostack.photometric_calib"):
        res = photometric_color_calibration(image, wcs, detected_stars=positions)
    # No hard gate on r²: happy path is kept even when warning fires.
    assert res.method == "photometric_gaia"


def test_linear_input_contract(monkeypatch, caplog):
    image, wcs, gaia, positions = _synthetic_field(
        lambda i, c: 300.0 * c * (1.0, 1.0, 1.0)
    )
    _patch_query(monkeypatch, gaia)
    with pytest.raises(ValueError, match="linear"):
        photometric_color_calibration(image, wcs, detected_stars=positions, assume_linear=False)
    with caplog.at_level(logging.WARNING, logger="astrostack.photometric_calib"):
        photometric_color_calibration(
            image.astype(np.uint8), wcs, detected_stars=positions
        )
    assert any("uint8" in r.message for r in caplog.records)


def test_no_fallback_raises_typed(monkeypatch):
    """fallback_method="none" must raise a typed StackError with the labeled
    reason — previously "none" silently degraded to gray_world."""
    from astrostack.errors import StackError

    image, wcs, gaia, positions = _synthetic_field(
        lambda i, c: 300.0 * c * (1.0, 1.0, 1.0)
    )
    _patch_query(monkeypatch, [])
    with pytest.raises(StackError, match="fallback is disabled"):
        photometric_color_calibration(
            image, wcs, detected_stars=positions,
            fallback_method="none",
        )


def test_gate_config_validation():
    with pytest.raises(ValueError):
        PCCGateConfig(min_matches=2)
    with pytest.raises(ValueError):
        PCCGateConfig(max_outlier_ratio=1.5)
    with pytest.raises(ValueError):
        PCCGateConfig(gain_bounds=(2.0, 0.5))


def _mk_csv_field(tmp_path, n_stars):
    import pandas as pd

    csv_dir = tmp_path / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    rows = {
        "source_id": list(range(n_stars)),
        "ra": [150.0 + 0.001 * i for i in range(n_stars)],
        "dec": [10.0 + 0.001 * i for i in range(n_stars)],
        "phot_g_mean_mag": [11.0] * n_stars,
        "phot_bp_mean_mag": [11.5] * n_stars,
        "phot_rp_mean_mag": [10.5] * n_stars,
        "bp_rp": [1.0] * n_stars,
        "parallax": [1.0] * n_stars,
    }
    pd.DataFrame(rows).to_csv(
        csv_dir / "gaia_150.0000_10.0000_2.000_14.0.csv", index=False
    )
    return csv_dir


def test_preflight_states(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    empty = tmp_path / "empty"
    csv_dir = _mk_csv_field(tmp_path, 25)
    provider = GaiaCatalogProvider(vendored_root=empty, csv_cache_dir=csv_dir, offline=True)

    ok = assess_catalog_readiness(provider, 150.0, 10.0, 0.5, mag_limit=14.0)
    assert ok.ok and ok.readiness == "ok" and ok.n_stars == 25
    assert ok.source == "local_csv_cache"

    sparse = _mk_csv_field(tmp_path / "sparse2", 3)
    provider_sparse = GaiaCatalogProvider(
        vendored_root=empty, csv_cache_dir=sparse, offline=True
    )
    ins = assess_catalog_readiness(provider_sparse, 150.0, 10.0, 0.5, mag_limit=14.0)
    assert not ins.ok and ins.readiness == "insufficient_stars"
    assert "deeper patch" in ins.guidance

    provider_none = GaiaCatalogProvider(
        vendored_root=empty, csv_cache_dir=tmp_path / "nocache", offline=True
    )
    unc = assess_catalog_readiness(provider_none, 180.0, -30.0, 0.5, mag_limit=14.0)
    assert not unc.ok and unc.readiness == "uncovered"
    assert "vendored" in unc.guidance
