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
