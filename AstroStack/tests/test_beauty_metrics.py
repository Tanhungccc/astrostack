"""Card 50 — golden vectors for the beauty metrics.

The harness compares us against Siril, so it has to be wrong in a *testable* way:
each metric gets a synthetic master whose true value is known analytically, plus
the negative control (the failure the metric exists to catch).  Numbers pinned
here are the measured response of the estimators, including where the estimator
is knowingly biased (fixed 9x9 window truncation) — a change to any of them must
be a conscious edit of this file plus the card.

Regenerate the golden JSON after an intentional change::

    ASTROSTACK_WRITE_GOLDEN=1 PYTHONPATH=src py -3.13 -m pytest \
        tests/test_beauty_metrics.py -q
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from astrostack.qc.beauty_metrics import (
    FIXED_WINDOW,
    BeautyMetrics,
    as_planes,
    green_luminance,
    measure_master,
    robust_sky,
)

SIZE = 480
STARS = [(80 + 160 * i, 80 + 160 * j) for i in range(3) for j in range(3)]
GOLDEN = (Path(__file__).resolve().parents[1]
          / "reports/research_20261106/50_beauty_metrics_golden.json")
FWHM_INJECTED = (2.6, 3.2, 4.5, 6.0)


def _field(fwhm=3.2, *, amp=4000.0, sky=1000.0, noise=8.0, seed=2, cast=None,
           tilt=0.0, spikes=(), smear=0.0, nan_rows=0) -> np.ndarray:
    """RGB master of ``STARS`` Gaussian stars with the named perturbation."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    plane = np.full((SIZE, SIZE), sky, dtype=np.float32)
    sigma = fwhm / 2.3548
    for y, x in STARS:
        offsets = (-smear / 2.0, smear / 2.0) if smear else (0.0,)
        for off in offsets:
            plane += ((amp / len(offsets)) * np.exp(
                -((yy - (y + off)) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
            ).astype(np.float32)
    if tilt:
        plane = plane + (tilt * (xx - SIZE / 2)).astype(np.float32)
    rgb = np.stack([plane] * 3, axis=-1).astype(np.float32)
    if cast is not None:
        rgb = rgb + np.asarray(cast, dtype=np.float32)
    for y, x in spikes:
        rgb[y, x] += 5000.0
    rng = np.random.default_rng(seed)
    rgb = rgb + rng.normal(0.0, noise, rgb.shape).astype(np.float32)
    if nan_rows:
        rgb[:nan_rows] = np.nan
    return rgb


def _measure(rgb: np.ndarray) -> BeautyMetrics:
    return measure_master(rgb, exposure_s=100.0, ceiling=65535.0)


# --------------------------------------------------------------------------
# plane construction
# --------------------------------------------------------------------------
def test_green_luminance_averages_photosites_without_interpolating() -> None:
    """``GRBG`` greens sit at (0,1) and (1,0); the mean must be exact, no resample."""
    mosaic = np.arange(16, dtype=np.float32).reshape(4, 4)
    # rows: 0..3, 4..7, 8..11, 12..15 ; greens = 1,4 / 3,6 / 9,12 / 11,14
    np.testing.assert_allclose(green_luminance(mosaic, "GRBG"),
                               [[2.5, 4.5], [10.5, 12.5]])
    assert green_luminance(mosaic, "grbg").shape == (2, 2)   # case-insensitive
    with pytest.raises(ValueError, match="unknown Bayer pattern"):
        green_luminance(mosaic, "XYZW")


def test_master_layouts_are_normalised_to_green_plus_rgb() -> None:
    rgb = _field()
    plane_last, out_last, _ = as_planes(rgb)                      # (H,W,3) GUI/engine
    plane_first, out_first, _ = as_planes(np.moveaxis(rgb, -1, 0))  # (3,H,W) CLI stack
    np.testing.assert_allclose(plane_last, plane_first)
    np.testing.assert_allclose(out_last, out_first)
    plane_cfa, rgb_cfa, notes = as_planes(rgb[..., 1], pattern="GRBG")
    assert rgb_cfa is None and any("green_mean" in n for n in notes)
    assert plane_cfa.shape == (SIZE // 2, SIZE // 2)     # green sites, no upscale
    with pytest.raises(ValueError, match="ambiguous 3-D master shape"):
        as_planes(np.zeros((4, 5, 6), np.float32))


# --------------------------------------------------------------------------
# the eight numbers
# --------------------------------------------------------------------------
def test_fwhm_window_response_is_pinned_including_its_bias() -> None:
    """Accurate to ~1 % up to FWHM 3.2 px; the fixed window then under-reads."""
    measured = {f: _measure(_field(fwhm=f)).fwhm_px for f in FWHM_INJECTED}
    expected = {2.6: 2.62, 3.2: 3.19, 4.5: 4.23, 6.0: 4.95}
    for f, want in expected.items():
        assert measured[f] == pytest.approx(want, abs=0.08), (f, measured)
    # monotone, but compressed at the ceiling — and the code says so out loud
    assert measured[2.6] < measured[3.2] < measured[4.5] < measured[6.0]
    near = _measure(_field(fwhm=6.0))
    assert any("fwhm_near_window_limit" in n for n in near.notes)
    sharp = _measure(_field(fwhm=3.2))
    assert not any("fwhm_near_window_limit" in n for n in sharp.notes)


def test_smear_is_caught_by_three_metrics_at_once() -> None:
    """The negative control: a stack whose stars are doubled must look worse,
    not "more stars" — this is the card-48 failure class in metric form."""
    clean, smeared = _measure(_field()), _measure(_field(smear=3.0))
    assert smeared.fwhm_px > clean.fwhm_px + 0.4
    assert smeared.elongation > clean.elongation + 0.2
    assert smeared.snr_per_sqrt_s < clean.snr_per_sqrt_s * 0.8
    assert smeared.n_stars == clean.n_stars            # not a star counter trick


def test_single_photosite_spikes_count_as_residue_not_as_stars() -> None:
    """Hot/warm residue: 12 injected spikes are 12 defects and zero extra stars."""
    spikes = [(60 + 30 * i, 450) for i in range(12)]  # 50 px clear of every star
    clean, dirty = _measure(_field()), _measure(_field(spikes=spikes))
    assert clean.hot_residue == 0
    assert dirty.hot_residue == 12
    assert dirty.n_stars == clean.n_stars              # defects kept out of PSF stats
    assert dirty.fwhm_px == pytest.approx(clean.fwhm_px, abs=0.02)


def test_colour_cast_moves_delta_e_and_a_neutral_field_does_not() -> None:
    neutral = _measure(_field()).delta_e_sky
    cast = _measure(_field(cast=(6.0, 0.0, -6.0))).delta_e_sky
    assert neutral < 0.1
    assert cast > 0.5


def test_background_gradient_recovers_a_known_tilt() -> None:
    """0.4 ADU/px across the 7-tile pitch the fit can see = 84 ADU."""
    tilt = 0.4
    want = tilt * (SIZE * (8 - 1) / 8) / 2.0
    got = _measure(_field(tilt=tilt)).bg_gradient
    assert got == pytest.approx(want, rel=0.1)
    assert _measure(_field()).bg_gradient < 1.0        # flat field reads flat


def test_nan_border_is_a_state_not_a_value() -> None:
    """S22 lesson carried into the harness: holes must not poison the statistics."""
    m = _measure(_field(nan_rows=40))
    assert np.isfinite(m.fwhm_px) and m.n_stars > 0
    assert m.nan_fraction == pytest.approx(40 / SIZE, abs=0.01)


def test_measure_master_is_pure() -> None:
    rgb = _field()
    before = rgb.copy()
    _measure(rgb)
    np.testing.assert_array_equal(rgb, before)


def test_zero_dispersion_sky_is_refused_not_invented() -> None:
    """No noise model -> no defensible detection threshold or S/N floor."""
    noiseless = np.stack([np.full((SIZE, SIZE), 1000.0, np.float32)] * 3, -1)
    result = measure_master(noiseless, exposure_s=1.0)
    assert result.n_stars == 0 and math_is_nan(result.fwhm_px)
    assert "degenerate_sky" in result.notes


def math_is_nan(value: float) -> bool:
    return value != value


def test_snr_needs_exposure_and_says_so_without_it() -> None:
    rgb = _field()
    without = measure_master(rgb, ceiling=65535.0)
    assert without.snr_per_sqrt_s != without.snr_per_sqrt_s     # NaN, not a guess
    assert any("no exposure_s" in n for n in without.notes)


# --------------------------------------------------------------------------
# golden file (the numbers the card quotes)
# --------------------------------------------------------------------------
def test_golden_vectors_match_the_pinned_file() -> None:
    vectors = {
        "fwhm_response": {str(f): _measure(_field(fwhm=f)).fwhm_px
                          for f in FWHM_INJECTED},
        "clean": _measure(_field()).as_dict(),
        "smeared_3px": _measure(_field(smear=3.0)).as_dict(),
        "spikes_12": _measure(_field(spikes=[(60 + 30 * i, 450)
                                            for i in range(12)])).as_dict(),
        "cast_6_0_-6": _measure(_field(cast=(6.0, 0.0, -6.0))).as_dict(),
        "tilt_0p4": _measure(_field(tilt=0.4)).as_dict(),
        "window": FIXED_WINDOW,
    }
    if os.environ.get("ASTROSTACK_WRITE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(vectors, indent=1, sort_keys=True),
                          encoding="utf-8")
        pytest.skip("golden file rewritten")
    if not GOLDEN.exists():
        pytest.skip(f"golden file missing: run with ASTROSTACK_WRITE_GOLDEN=1")
    stored = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert stored["window"] == FIXED_WINDOW
    for name, expected in stored["fwhm_response"].items():
        assert vectors["fwhm_response"][name] == pytest.approx(expected, abs=0.02)
    for name in ("clean", "smeared_3px", "spikes_12", "cast_6_0_-6", "tilt_0p4"):
        for key in ("fwhm_px", "elongation", "delta_e_sky", "bg_gradient"):
            got, want = vectors[name][key], stored[name][key]
            if got is None or want is None:
                assert got == want, (name, key)
            else:
                assert got == pytest.approx(want, abs=0.05), (name, key)
        assert vectors[name]["hot_residue"] == stored[name]["hot_residue"]
        assert vectors[name]["n_stars"] == stored[name]["n_stars"]


def test_snr_se_follows_the_fwhm_se_contract() -> None:
    """Card 61 §3: ``snr_se`` is the MAD-based SE of the median star S/N.

    Same construction as ``fwhm_se`` (deterministic, no bootstrap RNG), same
    exposure contract as ``snr_per_sqrt_s`` (NaN without an exposure), and the
    same 1/sqrt(exposure) scaling.
    """
    m10 = measure_master(_field(), pattern="GRBG", exposure_s=10.0)
    assert np.isfinite(m10.snr_se) and m10.snr_se > 0.0
    m40 = measure_master(_field(), pattern="GRBG", exposure_s=40.0)
    assert np.isfinite(m40.snr_se)
    assert abs(m40.snr_se * 2.0 - m10.snr_se) / m10.snr_se < 0.02
    m_noexp = measure_master(_field(), pattern="GRBG")
    assert not np.isfinite(m_noexp.snr_se)
