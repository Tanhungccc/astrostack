"""Card 43 tests: bounded similar-triangle matcher (tolerant plate solve).

Golden synthetic contract: a random star field transformed with rotation +
scale + flip + pixel jitter must solve exactly against the untransformed
catalog (translation- and mirror-invariant signatures, similarity fit),
with every gate exercised as a typed failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.errors import WCSBootstrapError
from astrostack.celestial.plate_solving.triangle_match import (
    TriangleMatchParams,
    fit_similarity,
    solve_from_pixels_triangle,
)


def _synthetic_field(
    seed: int = 7,
    n: int = 60,
    rot_deg: float = 37.0,
    flip: bool = True,
    jitter: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Random catalog (ra, dec, mag) and its pixel layout on a 1000px frame.

    Physically sane construction (card 43 §4.1): the sky field spans
    ±1200" around (314, 68) (≈ ±0.33°, inside a 3.74–4.3"/px 1000px frame),
    the pixel side applies rotation ``rot_deg``, optional x-flip and unit
    scale 4.3"/px, plus detection jitter.  The catalog stays untransformed
    — the solver must recover the inverse mapping.
    """
    import math

    rng = np.random.default_rng(seed)
    xt = rng.uniform(-1200.0, 1200.0, n)  # tangent arcsec around the field
    yt = rng.uniform(-1200.0, 1200.0, n)
    ra = 314.0 + (xt / 3600.0) / math.cos(math.radians(68.0))
    dec = 68.0 + yt / 3600.0
    mag = np.sort(rng.uniform(8.0, 14.0, n))  # ascending = brightest first
    cat = np.column_stack((ra, dec, mag))
    theta = np.deg2rad(rot_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    flip_m = np.array([[-1.0, 0.0], [0.0, 1.0]]) if flip else np.eye(2)
    linear = (flip_m @ rot) / 4.3  # 4.3"/px plate scale
    centre = np.array([[650.0], [400.0]])  # field centre in pixels
    pix = (linear @ np.vstack([xt, yt])) + centre
    pix = pix.T + rng.normal(0.0, jitter, (n, 2))
    return cat, pix


def test_similarity_fit_exactness():
    """Procrustes recovers a known similarity including reflection."""
    rng = np.random.default_rng(3)
    src = rng.uniform(-100, 100, (12, 2))
    theta = np.deg2rad(-23.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    mirror = np.array([[1.0, 0.0], [0.0, -1.0]])  # reflection
    t = np.array([31.0, -17.0])
    dst = 0.85 * (mirror @ rot) @ src.T + t[:, None]
    got = fit_similarity(src, dst.T)
    expected = np.column_stack((0.85 * (mirror @ rot), t))
    assert np.allclose(got, expected, atol=1e-9)


def test_golden_rotation_scale_flip_seed_offset():
    cat, pix = _synthetic_field()
    params = TriangleMatchParams()
    sol = solve_from_pixels_triangle(
        pix, cat, seed=(315.5, 69.0),  # ~1.7 deg off the true field
        image_shape=(1000, 1000),
        params=params,
        catalog_id="synthetic",
        pixel_scale_arcsec=4.3,
    )
    assert sol.method == "triangle-bounded"
    assert len(sol.matches) >= 8
    assert sol.rms_arcsec < 3.0
    # CRVAL must land near the frame centre's sky position, not the seed.
    from astropy.coordinates import SkyCoord

    crval = SkyCoord(*sol.wcs.wcs.crval, unit="deg")
    assert crval.separation(SkyCoord(314.0, 68.0, unit="deg")).deg < 0.6
    # Solved scale within 2% of the injected 4.3"/px.
    import math

    cd = np.asarray(sol.wcs.wcs.cd)
    solved = math.sqrt((cd**2).sum() / 2.0) * 3600.0
    assert abs(solved - 4.3) < 0.1


def test_flip_only_field():
    """Mirror-invariant signature: a pure x-flip frame solves without it."""
    import math

    rng = np.random.default_rng(11)
    n = 50
    xt = rng.uniform(-1000.0, 1000.0, n)
    yt = rng.uniform(-1000.0, 1000.0, n)
    ra = 56.0 + (xt / 3600.0) / math.cos(math.radians(24.0))
    dec = 24.0 + yt / 3600.0
    cat = np.column_stack((ra, dec, np.sort(rng.uniform(8.0, 14.0, n))))
    pix = np.vstack([xt, yt]) / 3.74 + np.array([[500.0], [500.0]])
    pix[0] = 1000.0 - pix[0]  # x-flip
    pix = pix.T
    sol = solve_from_pixels_triangle(
        pix, cat, seed=(56.0, 24.0), image_shape=(1000, 1000),
        params=TriangleMatchParams(), pixel_scale_arcsec=3.74,
    )
    assert len(sol.matches) >= 8
    assert sol.rms_arcsec < 3.0


def test_scale_gate_blocks_wrong_seed_scale():
    cat, pix = _synthetic_field()
    with pytest.raises(WCSBootstrapError) as exc:
        solve_from_pixels_triangle(
            pix, cat, seed=(314.0, 68.0), image_shape=(1000, 1000),
            params=TriangleMatchParams(),
            pixel_scale_arcsec=8.6,  # 2x off the true 4.3
        )
    assert exc.value.reason == "wcs_scale_out_of_range"


def test_too_few_stars_typed():
    cat, _ = _synthetic_field()
    with pytest.raises(WCSBootstrapError) as exc:
        solve_from_pixels_triangle(
            np.full((2, 2), 100.0), cat, image_shape=(1000, 1000),
        )
    assert exc.value.reason == "wcs_few_stars"


def test_no_match_typed_on_unrelated_catalog():
    """Pattern that cannot match: 3-pointDegenerate scattered detections."""
    cat, _ = _synthetic_field(seed=5)
    rng = np.random.default_rng(99)
    junk = rng.uniform(0, 1000, (30, 2))
    with pytest.raises(WCSBootstrapError) as exc:
        solve_from_pixels_triangle(
            junk, cat, seed=(314.0, 68.0), image_shape=(1000, 1000),
        )
    assert exc.value.reason in ("wcs_no_match", "wcs_cross_check_failed")


def test_perf_60x60_under_budget():
    """Hypothesis scan 60x60 must stay inside the 2 s budget (card 43 §4.6)."""
    import time

    cat, pix = _synthetic_field(seed=13)
    t0 = time.perf_counter()
    sol = solve_from_pixels_triangle(
        pix, cat, seed=(315.0, 69.0), image_shape=(1000, 1000),
        params=TriangleMatchParams(), pixel_scale_arcsec=4.3,
    )
    dt = time.perf_counter() - t0
    assert len(sol.matches) >= 8
    assert dt < 2.0, f"hypothesis scan took {dt:.2f}s (>2s budget)"
