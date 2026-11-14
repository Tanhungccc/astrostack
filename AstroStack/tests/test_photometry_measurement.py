"""Golden and fail-loud tests for the pure CPU photometry reference module.

Covers:
- synthetic flux/background recovery (golden)
- parity anchor vs legacy ``color_calib._aperture_flux`` (default geometry)
- fail-loud flags: edge, saturation, bad background, low SNR, crowding
- input validation / purity
"""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.color_calib import _aperture_flux
from astrostack.photometry import PhotometryParams, measure_star_photometry


def _make_flat_rgb(h: int, w: int, bkg: float = 100.0) -> np.ndarray:
    img = np.full((h, w, 3), bkg, dtype=np.float32)
    return img


def _add_gaussian_star(img: np.ndarray, x: float, y: float, amp: float, sigma: float = 1.5) -> None:
    """Add an isotropic Gaussian star in-place (all channels equally)."""
    h, w = img.shape[:2]
    r = int(np.ceil(4 * sigma))
    x0 = max(int(np.floor(x)) - r, 0)
    x1 = min(int(np.floor(x)) + r + 1, w)
    y0 = max(int(np.floor(y)) - r, 0)
    y1 = min(int(np.floor(y)) + r + 1, h)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2))
    if img.ndim == 3:
        for c in range(img.shape[2]):
            img[y0:y1, x0:x1, c] += g.astype(img.dtype)
    else:
        img[y0:y1, x0:x1] += g.astype(img.dtype)


def test_golden_flat_background_constant_star_flux_recovery():
    """Constant disk-like star over uniform background: flux ~= sum(signal-bkg)."""
    bkg = 100.0
    amp = 50.0
    x, y = 40.0, 35.0
    img = _make_flat_rgb(80, 90, bkg=bkg)
    params = PhotometryParams(r_aperture=5.0, r_in_annulus=7.0, r_out_annulus=12.0, min_snr=0.0)

    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    rr = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    ap = rr < params.r_aperture
    # add constant amplitude inside aperture only (well inside, no annulus contamination)
    for c in range(3):
        img[ap, c] += amp

    res = measure_star_photometry(img, [(x, y)], params=params)
    assert len(res) == 1
    m = res[0]
    assert m.usable, m.flags
    assert "edge" not in m.flags
    expected_flux_ch = float(np.count_nonzero(ap)) * amp
    for fc in m.flux:
        assert fc == pytest.approx(expected_flux_ch, rel=1e-5, abs=1e-4)
    for bc in m.background:
        assert bc == pytest.approx(bkg, rel=1e-6, abs=1e-4)
    assert m.flux_sum == pytest.approx(3.0 * expected_flux_ch, rel=1e-5, abs=1e-4)


def test_golden_gaussian_star_background_near_constant():
    bkg = 200.0
    x, y = 50.0, 50.0
    img = _make_flat_rgb(120, 120, bkg=bkg)
    _add_gaussian_star(img, x, y, amp=500.0, sigma=1.8)
    params = PhotometryParams(r_aperture=6.0, r_in_annulus=8.0, r_out_annulus=14.0, min_snr=0.0)
    m = measure_star_photometry(img, [(x, y)], params=params)[0]
    assert m.usable, m.flags
    assert m.snr > 10.0
    assert m.flux_sum > 0.0
    for bc in m.background:
        assert bc == pytest.approx(bkg, rel=0, abs=0.5)


def test_per_channel_scaling():
    bkg = 10.0
    x, y = 40.0, 40.0
    img = _make_flat_rgb(90, 90, bkg=bkg)
    params = PhotometryParams(r_aperture=5.0, r_in_annulus=7.0, r_out_annulus=12.0, min_snr=0.0)
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    ap = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) < params.r_aperture
    scales = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    for c, s in enumerate(scales):
        img[ap, c] += s
    m = measure_star_photometry(img, [(x, y)], params=params)[0]
    assert m.usable, m.flags
    n = float(np.count_nonzero(ap))
    assert np.allclose(m.flux, scales * n, rtol=1e-5, atol=1e-4)
    # ratios preserved
    assert (m.flux[1] / m.flux[0]) == pytest.approx(2.0, rel=1e-6)
    assert (m.flux[2] / m.flux[0]) == pytest.approx(3.0, rel=1e-6)


def test_parity_with_legacy_aperture_flux_default_geometry():
    """Parity anchor: for valid cases, per-channel flux matches _aperture_flux."""
    rng = np.random.default_rng(42)
    img = rng.normal(loc=0.2, scale=0.01, size=(100, 110, 3)).astype(np.float32)
    # add a few well-separated stars
    stars = [(30.0, 30.0), (70.0, 40.0), (55.0, 75.0)]
    for sx, sy in stars:
        _add_gaussian_star(img, sx, sy, amp=0.5, sigma=1.4)
    img = np.clip(img, 0.0, 1.0)

    params = PhotometryParams(r_aperture=6.0, r_in_annulus=6.0, r_out_annulus=12.0, min_snr=0.0, crowd_sep_px=None)
    res = measure_star_photometry(img, stars, params=params)
    for (sx, sy), m in zip(stars, res):
        legacy = _aperture_flux(img, sx, sy, r_apt=6, r_ann=12)
        assert legacy is not None
        assert m.usable, (m.flags, (sx, sy))
        assert np.allclose(m.flux, legacy, rtol=1e-6, atol=1e-6), (m.flux, legacy)


def test_edge_flag_fail_loud():
    img = _make_flat_rgb(40, 40, bkg=10.0)
    params = PhotometryParams(r_aperture=6.0, r_in_annulus=6.0, r_out_annulus=12.0, min_snr=0.0)
    m = measure_star_photometry(img, [(3.0, 20.0)], params=params)[0]
    assert not m.usable
    assert "edge" in m.flags


def test_saturation_flag_fail_loud():
    img = _make_flat_rgb(80, 80, bkg=100.0)
    x, y = 40.0, 40.0
    _add_gaussian_star(img, x, y, amp=2000.0, sigma=1.5)
    params = PhotometryParams(
        r_aperture=6.0, r_in_annulus=7.0, r_out_annulus=12.0, saturation_adu=1000.0, min_snr=0.0
    )
    m = measure_star_photometry(img, [(x, y)], params=params)[0]
    assert not m.usable
    assert "saturated" in m.flags


def test_bad_background_insufficient_annulus_fail_loud():
    img = _make_flat_rgb(30, 30, bkg=5.0)
    # force annulus outside image while aperture partly inside? easier: tiny image + huge annulus requirement
    params = PhotometryParams(r_aperture=2.0, r_in_annulus=2.0, r_out_annulus=4.0, min_snr=0.0, min_annulus_samples=10**6)
    m = measure_star_photometry(img, [(15.0, 15.0)], params=params)[0]
    assert not m.usable
    assert "bad_background" in m.flags
    assert all(not np.isfinite(v) for v in m.flux)


def test_low_snr_flagged():
    rng = np.random.default_rng(7)
    # high background noise, tiny star
    img = rng.normal(loc=1000.0, scale=50.0, size=(120, 120, 3)).astype(np.float32)
    x, y = 60.0, 60.0
    _add_gaussian_star(img, x, y, amp=1.0, sigma=1.0)  # negligible vs noise
    params = PhotometryParams(r_aperture=5.0, r_in_annulus=7.0, r_out_annulus=14.0, min_snr=10.0)
    m = measure_star_photometry(img, [(x, y)], params=params)[0]
    assert "low_snr" in m.flags
    # low_snr alone is not a hard-fail (measurement is defined), but flagged
    assert m.usable


def test_crowding_flag_geometric():
    img = _make_flat_rgb(100, 100, bkg=10.0)
    params = PhotometryParams(r_aperture=5.0, r_in_annulus=7.0, r_out_annulus=12.0, min_snr=0.0, crowd_sep_px=8.0)
    detections = [(40.0, 40.0), (43.0, 41.0), (80.0, 80.0)]
    res = measure_star_photometry(img, detections, params=params)
    assert "crowded" in res[0].flags and "crowded" in res[1].flags
    assert "crowded" not in res[2].flags


def test_mono_image_and_object_detection():
    img = np.full((80, 80), 50.0, dtype=np.float32)
    yy, xx = np.mgrid[0:80, 0:80]
    ap = (xx - 40) ** 2 + (yy - 40) ** 2 < 25
    img[ap] += 20.0

    class Det:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    params = PhotometryParams(r_aperture=5.0, r_in_annulus=7.0, r_out_annulus=12.0, min_snr=0.0)
    m = measure_star_photometry(img, [Det(40, 40), {"x": 40, "y": 40}], params=params)
    assert len(m) == 2
    assert len(m[0].flux) == 1
    assert m[0].flux_sum == pytest.approx(m[0].flux[0])
    assert m[0].flux == m[1].flux


def test_pure_no_input_mutation_and_deterministic():
    img = _make_flat_rgb(80, 80, bkg=10.0)
    _add_gaussian_star(img, 40.0, 40.0, amp=100.0)
    snapshot = img.copy()
    params = PhotometryParams(min_snr=0.0)
    a = measure_star_photometry(img, [(40.0, 40.0)], params=params)
    b = measure_star_photometry(img, [(40.0, 40.0)], params=params)
    assert np.array_equal(img, snapshot)
    assert a == b


def test_invalid_inputs_fail_loud():
    with pytest.raises(ValueError):
        measure_star_photometry(np.zeros((10, 10, 0), dtype=np.float32), [(5, 5)])
    with pytest.raises(ValueError):
        measure_star_photometry(np.zeros((10, 10, 10, 2), dtype=np.float32), [(5, 5)])
    with pytest.raises(TypeError):
        measure_star_photometry(np.array([["a"] * 10] * 10, dtype=object), [(5, 5)])
    with pytest.raises(ValueError):
        PhotometryParams(r_aperture=0)
    with pytest.raises(ValueError):
        PhotometryParams(r_in_annulus=8.0, r_out_annulus=6.0)


def test_empty_detections_returns_empty():
    img = _make_flat_rgb(50, 50)
    assert measure_star_photometry(img, []) == []


def test_gradient_background_recovery():
    """Robust local background (median annulus) should recover flux on a slope."""
    h, w = 120, 120
    yy, xx = np.mgrid[0:h, 0:w]
    slope = (80.0 + 0.5 * yy + 0.2 * xx).astype(np.float32)  # nền dốc
    img = np.stack([slope, slope.copy(), slope.copy()], axis=-1)
    x, y = 60.0, 60.0
    sigma = 2.0
    amps = (300.0, 360.0, 240.0)
    for c, amp in enumerate(amps):
        img[..., c] += (np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2)) * amp).astype(np.float32)
    ap = (xx - x) ** 2 + (yy - y) ** 2 <= 6.0**2
    bkg_at_star = 80.0 + 0.5 * y + 0.2 * x
    star_only = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2))
    expected = [float(np.sum(star_only[ap]) * amp) for amp in amps]

    params = PhotometryParams(
        r_aperture=6.0, r_in_annulus=8.0, r_out_annulus=14.0, min_snr=0.0
    )
    m = measure_star_photometry(img, [(x, y)], params=params)[0]
    assert m.usable
    assert np.all(np.isfinite(m.flux))
    for c in range(3):
        assert abs(m.flux[c] - expected[c]) <= 0.12 * expected[c] + 5.0
    assert m.flux[2] < m.flux[0] < m.flux[1]
    assert not any(f in m.flags for f in ("bad_background", "edge"))
    assert abs(m.background[0] - bkg_at_star) <= 3.0
