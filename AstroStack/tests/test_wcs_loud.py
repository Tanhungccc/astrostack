"""S7 — a broken WCS must fail loud, not look like an empty star field."""

from __future__ import annotations

import pytest
from astropy.io import fits

from astrostack.star_recovery import WcsMappingError, _world_to_pixel


class _StructuralBoom:
    def world_to_pixel(self, ra, dec):
        raise RuntimeError("axis mismatch")


class _OffFrame:
    def world_to_pixel(self, ra, dec):
        raise ValueError("outside the projection")


def test_unexpected_wcs_failure_raises_typed_error() -> None:
    with pytest.raises(WcsMappingError, match="unexpectedly"):
        _world_to_pixel(10.0, 20.0, _StructuralBoom(), None)


def test_per_coordinate_value_error_is_benign() -> None:
    assert _world_to_pixel(10.0, 20.0, _OffFrame(), None) is None


def test_header_wcs_parse_failure_raises(monkeypatch) -> None:
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 16.0
    header["CRPIX2"] = 16.0
    header["CD1_1"] = -0.01

    def _boom(_header):
        raise RuntimeError("cannot parse")

    monkeypatch.setattr("astropy.wcs.WCS", _boom)
    with pytest.raises(WcsMappingError, match="failed to parse"):
        _world_to_pixel(0.0, 0.0, None, header)
