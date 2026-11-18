import numpy as np

from astrostack.celestial.plate_solving import solve_plate


def test_triangle_plate_solver_recovers_local_wcs() -> None:
    image = np.zeros((160, 160), dtype=np.float32)
    pixels = np.array([[30, 40], [110, 45], [75, 120], [130, 110], [45, 115]], dtype=float)
    for x, y in pixels:
        image[int(y), int(x)] = 1000
    ra0, dec0 = 120.0, 22.0
    scale = 0.002
    catalog = np.column_stack(
        (
            ra0 + (pixels[:, 0] - 80) * scale,
            dec0 + (pixels[:, 1] - 80) * scale,
            np.ones(len(pixels)),
        )
    )
    solution = solve_plate(
        image,
        catalog,
        residual_tolerance_arcsec=15.0,
        min_matches=4,
    )
    assert len(solution.matches) >= 4
    assert solution.rms_arcsec < 15.0
    assert solution.confidence > 0.5


def test_precomputed_image_pixels_are_bit_exact() -> None:
    """card 73 increment 2: passing the detections in (the guided-finish
    cache loop detects once and re-solves per cache file) must produce the
    IDENTICAL solution to letting the solver detect them itself."""
    from astrostack.registration.star_alignment import detect_stars

    image = np.zeros((160, 160), dtype=np.float32)
    pixels = np.array([[30, 40], [110, 45], [75, 120], [130, 110], [45, 115]],
                      dtype=float)
    for x, y in pixels:
        image[int(y), int(x)] = 1000
    ra0, dec0 = 120.0, 22.0
    scale = 0.002
    catalog = np.column_stack(
        (
            ra0 + (pixels[:, 0] - 80) * scale,
            dec0 + (pixels[:, 1] - 80) * scale,
            np.ones(len(pixels)),
        )
    )
    detected = detect_stars(image, threshold_factor=3.0, max_stars=40)
    given = np.array([(s.x, s.y) for s in detected[:40]], dtype=float)

    a = solve_plate(image, catalog, residual_tolerance_arcsec=15.0, min_matches=4)
    b = solve_plate(image, catalog, residual_tolerance_arcsec=15.0, min_matches=4,
                    image_pixels=given)
    assert a.rms_arcsec == b.rms_arcsec
    assert a.confidence == b.confidence
    assert np.array_equal(a.matches, b.matches), "solution changed with image_pixels"
    assert np.array_equal(a.wcs.wcs.crpix, b.wcs.wcs.crpix)
    assert np.array_equal(a.wcs.wcs.crval, b.wcs.wcs.crval)
    assert np.array_equal(a.wcs.wcs.cd, b.wcs.wcs.cd)


def test_image_pixels_shape_guard_is_typed() -> None:
    import pytest as _pytest

    from astrostack.celestial.plate_solving.triangle import (
        solve_plate as _triangle_solve,
    )
    image = np.zeros((32, 32), dtype=np.float32)
    cat = np.column_stack((np.linspace(0, 1, 5), np.linspace(0, 1, 5)))
    with _pytest.raises(ValueError, match="image_pixels"):
        _triangle_solve(image, cat, image_pixels=np.zeros((5, 3)))
    with _pytest.raises(ValueError, match="Fewer than three"):
        _triangle_solve(image, cat, image_pixels=np.zeros((2, 2)))
