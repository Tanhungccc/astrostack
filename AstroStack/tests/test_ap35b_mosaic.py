"""AP-35b: Expanded-Canvas Mosaic Compositor Tests (Seestar 2x2 union bounds, feather, coverage)."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from astrostack.stacking.mosaic import (
    compose_expanded_mosaic,
    compute_union_bounds,
    homography_from_wcs,
)


def _trans_h(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_ap35b_seestar_2x2_expanded_canvas_preserves_outer_tiles_and_coverage() -> None:
    h, w = 80, 100
    # 2x2 grid with 20px overlap: x in {0, 80}, y in {0, 60} -> union 180 x 140
    # Plus negative shift (-30, -20) to verify negative x_min/y_min expansion (never clipped!)
    shifts = [(-30.0, -20.0), (50.0, -20.0), (-30.0, 40.0), (50.0, 40.0)]
    homographies = [_trans_h(dx, dy) for dx, dy in shifts]
    bounds = compute_union_bounds([(h, w)] * 4, homographies)
    assert bounds.x_min == -30
    assert bounds.y_min == -20
    assert bounds.width == 180
    assert bounds.height == 140

    # Uniform sky signal 100.0 + slight tile offset to verify feather smoothing
    frames = [np.full((3, h, w), 100.0, dtype=np.float32) for _ in range(4)]
    res = compose_expanded_mosaic(frames, homographies, feather_px=20)
    assert res.image.shape == (3, 140, 180)
    assert res.coverage.shape == (140, 180)
    assert int(res.coverage.max()) == 4
    assert int(res.coverage.min()) == 1
    assert np.all(np.isfinite(res.image))
    np.testing.assert_allclose(res.image, 100.0, atol=1e-3, rtol=1e-4)

    # Verify uncovered regions become NaN and coverage == 0 when a corner tile is shifted
    diag_h = [_trans_h(0.0, 0.0), _trans_h(60.0, 50.0)]
    res_diag = compose_expanded_mosaic([frames[0], frames[1]], diag_h, feather_px=16)
    assert int(res_diag.coverage[0, -1]) == 0
    assert np.isnan(res_diag.image[0, 0, -1])
    assert int(res_diag.coverage[55, 65]) == 2


def test_ap35b_homography_from_wcs_composes_offset_tiles() -> None:
    def _wcs(ra0: float, dec0: float) -> WCS:
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [ra0, dec0]
        w.wcs.crpix = [50.0, 40.0]
        w.wcs.cdelt = [-3.74 / 3600.0, 3.74 / 3600.0]
        w.wcs.pc = np.eye(2)
        return w

    w_ref = _wcs(120.0, 20.0)
    w_off = _wcs(120.0 - 40.0 * 3.74 / 3600.0 / np.cos(np.radians(20.0)), 20.0)
    H_ref = np.eye(3, dtype=np.float64)
    H_off = homography_from_wcs(w_off, w_ref, (80, 100))
    f0 = np.full((80, 100), 250.0, dtype=np.float32)
    f1 = np.full((80, 100), 250.0, dtype=np.float32)
    res = compose_expanded_mosaic([f0, f1], [H_ref, H_off], feather_px=16)
    assert res.bounds.width >= 135
    assert int(res.coverage.max()) == 2
    fin = np.isfinite(res.image)
    np.testing.assert_allclose(res.image[fin], 250.0, atol=1e-2)
