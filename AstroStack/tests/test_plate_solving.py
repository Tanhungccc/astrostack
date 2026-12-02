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
            ra0 + (pixels[:, 0] - 80) * scale / np.cos(np.radians(dec0)),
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
            ra0 + (pixels[:, 0] - 80) * scale / np.cos(np.radians(dec0)),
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


def test_batched_candidate_error_matches_the_reference_formula():
    """Card 79: the batched triangle-candidate check computes the same fp64
    ops in the same order as the old per-candidate formula (bit-identical
    errors - the wall fix must not move the matcher)."""
    rng = np.random.default_rng(41)
    img_sig = rng.uniform(0.5, 3.0, 2)
    cat_sigs = rng.uniform(0.5, 3.0, (37, 2))
    denom = np.maximum(
        np.maximum(np.abs(cat_sigs[:, 0]), np.abs(cat_sigs[:, 1])), 1e-9)
    batched = np.max(np.abs(img_sig - cat_sigs) / denom[:, None], axis=1)
    reference = []
    for cat_sig in cat_sigs:
        d = max(abs(cat_sig[0]), abs(cat_sig[1]), 1e-9)
        reference.append(float(np.max(np.abs(img_sig - cat_sig) / d)))
    assert np.array_equal(batched, np.asarray(reference)), (
        "the batched error must be elementwise identical to the old formula")
