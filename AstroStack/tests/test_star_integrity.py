"""Star-integrity gate (card 47 §3.4) — typed refusal of starless masters.

Regression this module exists for: ``NGC7293_master_v3.fits`` (825 frames,
``--registration-model translation``) keeps a smooth sky but lost ~95 % of its
stellar flux (aperture retention 0.046, peak/sky 1.75 while one raw frame reaches
21.9).  Photometry on it produced "reasonable" gains from 14 stars, and two research
conclusions were later found to rest on that file.  The engine must refuse the input
instead of computing.

These tests are the parity contract for the numbers in the card, so the thresholds and
the docstring that sources them are pinned here.
"""
import numpy as np
import pytest
from astropy.wcs import WCS

from astrostack.celestial.calib import pcc_v2, star_integrity
from astrostack.celestial.calib.star_integrity import (
    DEFAULT_MAD_SIGMA,
    DEFAULT_MIN_PEAK_SKY_RATIO,
    DEFAULT_PEAK_FOOTPRINT,
    measure_star_integrity,
)

W, H = 240, 180
SKY = 100.0


def _make_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [W / 2, H / 2]
    wcs.wcs.crval = [150.0, 10.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _star_field(n=12, amp=2000.0, sigma=2.0, seed=7) -> np.ndarray:
    """Healthy stack: flat sky + Gaussian noise + ``n`` isolated Gaussian stars."""
    rng = np.random.default_rng(seed)
    img = SKY + rng.normal(0.0, 1.0, (H, W, 3))
    yy, xx = np.mgrid[0:H, 0:W]
    ys = np.linspace(30, H - 30, 3)
    xs = np.linspace(30, W - 30, n // 3)
    for y in ys:
        for x in xs:
            d = (xx - x) ** 2 + (yy - y) ** 2
            for c in range(3):
                img[..., c] += amp * (1.0 + 0.1 * c) * np.exp(-d / (2 * sigma**2))
    return img.astype(np.float32)


def _smeared_field(seed=3) -> np.ndarray:
    """Registration-destroyed stack: sky + noise only (what a 0-shift mean of badly
    dithered frames leaves behind — card 47 §3.4 measured peak/sky 1.14–1.75)."""
    rng = np.random.default_rng(seed)
    return (SKY + rng.normal(0.0, 1.0, (H, W, 3))).astype(np.float32)


def test_healthy_master_passes():
    it = measure_star_integrity(_star_field())
    assert it.ok is True
    assert it.sky == pytest.approx(SKY, rel=0.05)
    assert it.peak_sky_ratio > 10.0          # same regime as the real healthy stacks
    assert it.n_peaks == 12                  # one footprint-9 local max per star


def test_starless_master_is_detected():
    it = measure_star_integrity(_smeared_field())
    assert it.ok is False
    assert 1.0 < it.peak_sky_ratio < 2.0     # the measured stale-master band
    assert str(it).startswith("star-integrity")
    assert "NO STELLAR SIGNAL" in str(it)


def test_faint_but_real_stars_still_pass():
    """The gate is about integrity, not depth: stars at ~2.5× sky peak (ratio ≈ 3.7)
    must pass, while a noise-only field (ratio ≈ 1.5) must not."""
    it = measure_star_integrity(_star_field(amp=250.0))
    assert it.ok is True and it.peak_sky_ratio > 2.0


def test_nonpositive_sky_is_refused_not_divided():
    img = np.zeros((H, W, 3), dtype=np.float32)
    it = measure_star_integrity(img)
    assert it.peak_sky_ratio == 0.0 and it.ok is False


def test_channels_first_layout_is_rejected():
    """The CLI stacker emits (3, H, W); silently reading channel 1 as "G" would give
    a wrong verdict, so the shape contract is loud."""
    with pytest.raises(ValueError, match="channels-last"):
        measure_star_integrity(np.zeros((3, H, W), dtype=np.float32))


def test_nan_coverage_border_does_not_refuse_a_good_master():
    """Real-data regression (2026-11-16, Helix LP strided 4-frame tiled stack).

    A dithered tiled stack leaves NaN where no frame covered the pixel (measured
    1.5e-5 of the frame).  Reducing over the raw array made ``median``/``max`` NaN,
    which collapsed to ``peak/sky = 0`` and refused a master holding 1399 star
    peaks — a false refusal by the very gate that exists to catch dead masters.
    """
    field = _star_field()
    field[:20, :, :] = np.nan            # 11 % of rows: no coverage
    field[:, :10, :] = np.nan
    it = measure_star_integrity(field)
    assert it.ok is True, str(it)
    assert 0.0 < it.nan_fraction < 0.2
    assert it.n_peaks == 12              # NaN must not delete a neighbouring peak
    assert it.peak_sky_ratio > 10.0
    assert "nan=" in str(it)             # and the hole is reported, not hidden


def test_majority_unmeasured_frame_is_refused():
    """NaN over most of the frame is not "no stars", but it is still unusable."""
    field = _star_field()
    field[int(H * 0.4):, :, :] = np.nan    # 60 % of the frame has no coverage
    it = measure_star_integrity(field)
    assert it.nan_fraction > star_integrity.DEFAULT_MAX_NAN_FRACTION
    assert it.ok is False
    all_nan = np.full((H, W, 3), np.nan, dtype=np.float32)
    dead = measure_star_integrity(all_nan)
    assert dead.ok is False and dead.n_peaks == 0 and dead.peak_sky_ratio == 0.0


def test_compute_pcc_v2_refuses_before_touching_the_catalog(monkeypatch):
    monkeypatch.setattr(
        pcc_v2.SirilXpPackCollection, "cone_search_decoded",
        lambda *a, **k: pytest.fail("catalog queried after a failed integrity gate"),
    )
    with pytest.raises(pcc_v2.PCCv2Error) as ei:
        pcc_v2.compute_pcc_v2(_smeared_field(), _make_wcs())
    assert ei.value.reason == "no_stellar_signal"
    assert "registration" in str(ei.value)


def test_gate_opt_out_reaches_the_catalog(monkeypatch):
    called = {}

    def _none(*a, **k):
        called["yes"] = True
        return None

    monkeypatch.setattr(pcc_v2.SirilXpPackCollection, "cone_search_decoded", _none)
    with pytest.raises(pcc_v2.PCCv2Error) as ei:
        pcc_v2.compute_pcc_v2(
            _smeared_field(), _make_wcs(),
            params=pcc_v2.PCCv2Params(require_stellar_signal=False),
        )
    assert called.get("yes") and ei.value.reason == "l1x_unavailable"


def test_thresholds_are_pinned_by_the_measurement_that_sourced_them():
    """Doctrine #6/#9: the docstring is the parity contract for magic constants."""
    assert DEFAULT_MIN_PEAK_SKY_RATIO == pcc_v2.PCCv2Params().min_peak_sky_ratio == 2.0
    assert DEFAULT_MAD_SIGMA == 10.0 and DEFAULT_PEAK_FOOTPRINT == 9
    assert star_integrity.DEFAULT_MAX_NAN_FRACTION == 0.5
    doc = star_integrity.__doc__
    for token in ("1.14", "1.75", "10.5", "21.9", "0.046", "median(G)", "1.4826"):
        assert token in doc, f"star_integrity docstring lost {token!r}"
    assert "NaN policy" in doc, "the NaN rule needs its measurement, not just code"
