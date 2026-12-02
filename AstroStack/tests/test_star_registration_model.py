"""P0.2c: `--registration-model star` estimates a ref->moving affine."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

from astrostack.fits_stack import _estimate_registrations

H = W = 128
STARS = [
    (20.0, 22.0, 7000.0),
    (52.0, 20.0, 6000.0),
    (86.0, 24.0, 8000.0),
    (108.0, 30.0, 5500.0),
    (26.0, 58.0, 6500.0),
    (60.0, 54.0, 9000.0),
    (94.0, 60.0, 6000.0),
    (116.0, 64.0, 5000.0),
    (22.0, 96.0, 7500.0),
    (56.0, 100.0, 6000.0),
    (92.0, 98.0, 7000.0),
    (114.0, 104.0, 5500.0),
]


def _field() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    image = np.full((H, W), 1000.0, dtype=np.float32)
    for sx, sy, flux in STARS:
        image += flux * np.exp(
            -(((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * 1.5 ** 2))
        )
    return image


def _write(path: Path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    fits.writeto(path, data.astype(np.float32), header, overwrite=True)


def test_star_model_returns_a_star_affine(tmp_path: Path) -> None:
    base = _field()
    moved = ndimage.shift(base, shift=(2.2, -1.7), order=3, mode="nearest")
    p0 = tmp_path / "f0.fit"
    p1 = tmp_path / "f1.fit"
    _write(p0, base)
    _write(p1, moved)
    estimates = _estimate_registrations(
        [p0, p1],
        (H, W),
        model="star",
        saturation_limits={},
        cfa_patterns={p0: "GRBG", p1: "GRBG"},
        workers=1,
        use_gpu=False,
    )
    assert len(estimates) == 2
    estimate = estimates[1]
    assert estimate.method == "STAR"
    assert np.isfinite(np.asarray(estimate.source_map)).all()
    # source_map is ref->moving; the applied shift is (+2.2, -1.7) px.
    assert abs(estimate.source_map[0][2] - (-1.7)) < 1.0
    assert abs(estimate.source_map[1][2] - 2.2) < 1.0


def test_correction_matrix_to_source_map_inverts_translation() -> None:
    """Golden vector: mov->ref correction [I | -d] -> source map [I | +d].

    Convention pinned by the synthetic control
    (scripts/diag_star_matrix_20261113.py): ``compute_affine_transform``
    returns t = -d for a known displacement d, and the warps consume
    source = source_map . output (audit B-P1).
    """
    from astrostack.registration.pipeline import correction_matrix_to_source_map

    d = (3.4, -2.1)  # measured displacement (dx, dy) in superpixel units
    correction = np.array(
        [[1.0, 0.0, -d[0]], [0.0, 1.0, -d[1]], [0.0, 0.0, 1.0]]
    )
    source_map = correction_matrix_to_source_map(correction, scale=2.0)
    # source_map translation must be +d, scaled superpixel -> full-res.
    assert abs(source_map[0][2] - d[0] * 2.0) < 1e-12
    assert abs(source_map[1][2] - d[1] * 2.0) < 1e-12
    # Identity linear part survives the round trip.
    assert abs(source_map[0][0] - 1.0) < 1e-12
    assert abs(source_map[1][1] - 1.0) < 1e-12


def test_correction_matrix_to_source_map_rotated_affine_round_trips() -> None:
    """A rotated correction must invert exactly: sampling map = inv(M)."""
    from astrostack.registration.pipeline import correction_matrix_to_source_map

    theta = np.radians(3.0)
    cos, sin = np.cos(theta), np.sin(theta)
    matrix = np.array(
        [[cos, -sin, 2.0], [sin, cos, -1.5], [0.0, 0.0, 1.0]]
    )
    source_map = correction_matrix_to_source_map(matrix, scale=2.0)
    m = np.array(
        [
            [source_map[0][0], source_map[0][1], source_map[0][2]],
            [source_map[1][0], source_map[1][1], source_map[1][2]],
            [0.0, 0.0, 1.0],
        ]
    )
    expected = np.linalg.inv(matrix).copy()
    expected[:2, 2] *= 2.0
    np.testing.assert_allclose(m, expected, atol=1e-12)


def test_correction_matrix_to_source_map_refuses_degenerate() -> None:
    from astrostack.errors import StackError
    from astrostack.registration.pipeline import correction_matrix_to_source_map

    singular = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 1.0]])
    try:
        correction_matrix_to_source_map(singular, scale=2.0)
    except StackError:
        pass
    else:  # pragma: no cover - asserted behaviour
        raise AssertionError("degenerate affine must raise StackError, not map")


def _stars(points: list[tuple[float, float]]):
    from astrostack.registration.star_alignment import StarCandidate

    return [StarCandidate(x=x, y=y, intensity=1000.0) for x, y in points]


def test_affine_star_support_confirms_real_and_rejects_wrong() -> None:
    """Golden: a real source map confirms most stars; a wrong one few.

    Threshold rationale (fits_stack two-key guard): real matrices measured
    53-54% support on NGC7293, wrong/degenerate ones 0-4%
    (scripts/diag_guard_reject_20261113.py, 2026-11-13).
    """
    from astrostack.registration.pipeline import affine_star_support

    pts = [(20.0 + 30 * i, 18.0 + 25 * j) for i in range(8) for j in range(6)]
    ref = _stars(pts)
    # Moving frame displaced by (+5, -3): content from p sits at p + (5, -3).
    mov = _stars([(x + 5.0, y - 3.0) for x, y in pts])
    # source_map (output->source) must map ref p -> mov p + (5, -3).
    sm = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]])
    n_pairs, frac = affine_star_support(ref, mov, sm, tol=1.0)
    assert n_pairs == len(pts)
    assert frac > 0.9
    # Wrong map (identity on a displaced field): nothing lines up.
    n_bad, frac_bad = affine_star_support(ref, mov, np.eye(2, 3), tol=1.0)
    assert frac_bad < 0.05


def test_star_model_accepts_via_support_when_phase_degenerate(
    tmp_path: Path, monkeypatch
) -> None:
    """Second guard key: phase (0,0) + real star affine -> STAR accepted.

    Measured failure mode (2026-11-13): AI-denoised CFA frames make the
    hierarchical phase estimator return ~(0,0) (static sensor pattern wins
    the zero-lag correlation) while the star matrix is real.
    """
    import astrostack.fits_stack as fs

    base = _field()
    moved = ndimage.shift(base, shift=(14.0, -11.0), order=3, mode="nearest")
    p0 = tmp_path / "f0.fit"
    p1 = tmp_path / "f1.fit"
    _write(p0, base)
    _write(p1, moved)

    from astrostack.cfa import RegistrationEstimate

    def degenerate_phase(ref, mov, **kwargs):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=150.0,
            method="PHASE",
            dx=0.0,
            dy=0.0,
        )

    monkeypatch.setattr(fs, "estimate_translation_hierarchical", degenerate_phase)
    estimates = _estimate_registrations(
        [p0, p1],
        (H, W),
        model="star",
        saturation_limits={},
        cfa_patterns={p0: "GRBG", p1: "GRBG"},
        workers=1,
        use_gpu=False,
    )
    estimate = estimates[1]
    assert estimate.method == "STAR"
    # source_map translation = the real displacement (full-res, scale 2).
    assert abs(estimate.source_map[0][2] - (-11.0)) < 1.5
    assert abs(estimate.source_map[1][2] - 14.0) < 1.5


def test_rotated_star_affine_with_low_fraction_accepts_by_inlier_count(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Bug #1 regression: >2 deg rotation must not compare corner star_dx vs phase FFT."""
    import astrostack.fits_stack as fs
    import astrostack.registration.pipeline as reg_pl
    from astrostack.cfa import RegistrationEstimate
    from astrostack.registration.pipeline import RegistrationResult

    base = _field()
    p0 = tmp_path / "f0.fit"
    p1 = tmp_path / "f1.fit"
    _write(p0, base)
    _write(p1, base)

    # 55-deg rotation around superpixel center (32, 32): corner translation is huge
    # even when frame center stays pinned.
    theta = np.radians(55.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    mat = np.array(
        [
            [c, -s, 32.0 - 32.0 * c + 32.0 * s],
            [s, c, 32.0 - 32.0 * s - 32.0 * c],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    def rotated_star_reg(ref, mov, **kwargs):
        return RegistrationResult(
            registered_image=mov,
            translation=(0.0, 0.0),
            confidence=0.92,
            method="star",
            transform_matrix=mat,
        )

    def phase_should_not_reject(*args, **kwargs):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=0.1,
            method="PHASE",
            dx=0.0,
            dy=0.0,
        )

    # 12 confirmed pairs out of >50 ref stars -> frac < 0.25, valid rotated fit
    monkeypatch.setattr(reg_pl, "register_images", rotated_star_reg)
    monkeypatch.setattr(reg_pl, "affine_star_support", lambda *a, **k: (12, 0.18))
    monkeypatch.setattr(fs, "estimate_translation_hierarchical", phase_should_not_reject)

    estimates = _estimate_registrations(
        [p0, p1],
        (H, W),
        model="star",
        saturation_limits={},
        cfa_patterns={p0: "GRBG", p1: "GRBG"},
        workers=1,
        use_gpu=False,
    )
    err = capsys.readouterr().err
    assert estimates[1].method == "STAR"
    assert "disagrees with phase" not in err

    # Below minimum rotated inlier count (< 4 pairs & < 25% frac) -> loud fallback
    monkeypatch.setattr(reg_pl, "affine_star_support", lambda *a, **k: (2, 0.04))
    estimates_low = _estimate_registrations(
        [p0, p1],
        (H, W),
        model="star",
        saturation_limits={},
        cfa_patterns={p0: "GRBG", p1: "GRBG"},
        workers=1,
        use_gpu=False,
    )
    err_low = capsys.readouterr().err
    assert estimates_low[1].method != "STAR"
    assert "has low support" in err_low
