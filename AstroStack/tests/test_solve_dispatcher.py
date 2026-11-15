"""Card 43 §8: solve_plate_auto — quadhash first, triangle-bounded fallback.

Both-fail combines into ONE typed wcs_no_match carrying both reasons; the
fallback is loud (logged), never silent (doctrine 26 §5).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrostack.celestial.plate_solving import (
    QuadHashParams,
    TriangleMatchParams,
    solve_plate,
    solve_plate_auto,
)
from astrostack.errors import WCSBootstrapError


def _field(seed: int = 21, n: int = 70):
    """Synthetic field at (56.0, 30.0): pixels = similarity of tangent coords."""
    rng = np.random.default_rng(seed)
    xt = rng.uniform(-1000.0, 1000.0, n)
    yt = rng.uniform(-1000.0, 1000.0, n)
    ra = 56.0 + (xt / 3600.0) / math.cos(math.radians(30.0))
    dec = 30.0 + yt / 3600.0
    cat = np.column_stack((ra, dec, np.sort(rng.uniform(8.0, 14.0, n))))
    theta = np.deg2rad(41.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pix = (rot @ np.vstack([xt, yt])) / 3.74 + np.array([[500.0], [400.0]])
    return cat, pix.T + rng.normal(0.0, 0.3, (n, 2))


def _render_image(pix: np.ndarray, shape: tuple[int, int] = (1000, 1000)) -> np.ndarray:
    """Render a detectable synthetic star image at ``pix`` positions."""
    img = np.zeros(shape, dtype=np.float32)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    for x, y in pix:
        if 3 <= x < shape[1] - 3 and 3 <= y < shape[0] - 3:
            img += 5000.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.5**2))
    return img


def test_auto_solves_easy_case_with_quadhash():
    cat, pix = _field()
    sol = solve_plate_auto(
        _render_image(pix), cat, seed=(56.0, 30.0),
        quad_params=QuadHashParams(pixel_scale_arcsec=3.74),
        catalog_id="syn",
    )
    assert sol.method == "quadhash"


def test_auto_falls_back_when_seed_outside_quadhash_radius():
    """Seed 4 deg off: quadhash cone prefilter fails, triangle still solves."""
    cat, pix = _field()
    sol = solve_plate_auto(
        _render_image(pix), cat, seed=(60.0, 27.0),  # ~4 deg off
        quad_params=QuadHashParams(pixel_scale_arcsec=3.74, search_radius_deg=1.0),
        catalog_id="syn",
    )
    assert sol.method == "triangle-bounded"


def test_auto_both_fail_typed_combined():
    rng = np.random.default_rng(5)
    junk = rng.uniform(0.0, 1000.0, (40, 2))
    with pytest.raises(WCSBootstrapError) as exc:
        solve_plate_auto(
            _render_image(junk), _field()[0], seed=(56.0, 30.0),
            quad_params=QuadHashParams(pixel_scale_arcsec=3.74),
        )
    msg = str(exc.value)
    assert exc.value.reason == "wcs_no_match"
    assert "quadhash" in msg and "triangle-bounded" in msg


def test_dispatch_method_auto_and_named():
    cat, pix = _field()
    img = _render_image(pix)
    sol = solve_plate(
        img, cat, method="auto", seed=(56.0, 30.0),
        quad_params=QuadHashParams(pixel_scale_arcsec=3.74),
    )
    assert sol.method in ("quadhash", "triangle-bounded")
    sol2 = solve_plate(
        img, cat, method="triangle-bounded", seed=(56.0, 30.0),
        pixel_scale_arcsec=3.74,
    )
    assert sol2.method == "triangle-bounded"
    with pytest.raises(ValueError):
        solve_plate(img, cat, method="nope")
