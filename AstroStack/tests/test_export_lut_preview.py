"""Card 135 — the PREVIEW export uses the f32/LUT curve (user decision
2026-11-23): the quantised 8-bit pixels may differ from the exact curve
by AT MOST 1/255, and no FITS output ever goes through this path.

The contract is split on purpose:
- ``out.fits`` and ``<master>_finish.fits`` are written from the
  processed arrays and never touch a stretch — they stay bit-exact
  (the product acceptance pins 0.000000 ADU against the pre-LUT
  masters);
- the JPEG/PNG preview goes through ``stretch_to_8bit`` with
  ``curve_lut=True``, where 1/255 is invisible after quantisation.
"""
from __future__ import annotations

import numpy as np

from astrostack.export import stretch_to_8bit
from astrostack.stretch import (
    _curve_lut_eval,
    _quantize_uint8,
    asinh_curve,
    color_preserving_stretch,
    ghs_curve,
    ghs_payne_curve,
    mtf_curve,
)


def _sky(seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.normal(0.02, 0.004, size=(48, 48, 3)).astype(np.float32)
    img[20:26, 20:26] += 0.55          # a bright core
    img[8:12, 30:34] += 0.12          # a faint smudge
    return np.clip(img, 0.0, None)


def test_lut_preview_is_within_one_quantisaton_level():
    """The signed bound: |lut8 - exact8| <= 1 for every pixel, every
    curve.  (The 8-bit output IS the preview's pixel contract.)"""
    img = _sky()
    for kwargs in (
        dict(method="ghs", stretch_factor=5.0, symmetry_point=0.05),
        dict(method="ghs", ghs_b=0.5, ghs_lp=0.05, ghs_hp=0.9,
             stretch_factor=2.5, symmetry_point=0.4),
        dict(method="asinh", stretch_factor=10.0),
        dict(method="mtf", midtones=0.25),
    ):
        exact = _quantize_uint8(
            color_preserving_stretch(img, curve_lut=False, **kwargs),
            source="test")
        lut = _quantize_uint8(
            color_preserving_stretch(img, curve_lut=True, **kwargs),
            source="test")
        diff = np.abs(exact.astype(np.int16) - lut.astype(np.int16))
        assert diff.max() <= 1, (kwargs, int(diff.max()))


def test_preview_export_defaults_to_the_lut_curve(monkeypatch):
    """``stretch_to_8bit`` is the PREVIEW path and uses the LUT by
    default; ``curve_lut=False`` restores the exact curve."""
    calls = []
    real = _curve_lut_eval

    def spy(fn, x, **k):
        calls.append(1)
        return real(fn, x, **k)

    monkeypatch.setattr("astrostack.stretch._curve_lut_eval", spy)
    img = _sky()
    stretch_to_8bit(img, method="ghs")
    assert calls, "the preview export must take the LUT path"
    calls.clear()
    stretch_to_8bit(img, method="ghs", curve_lut=False)
    assert not calls, "curve_lut=False must keep the exact curve"


def test_lut_matches_the_exact_curve_values_within_the_bound():
    """The LUT helper itself: sampled + interpolated == the curve within
    the 1/255 budget on [0, 1]."""
    x = np.linspace(0.0, 1.0, 4097, dtype=np.float32)
    for fn, args in (
        (ghs_curve, (5.0, 0.05)),
        (asinh_curve, (10.0,)),
        (mtf_curve, (0.18,)),
        (ghs_payne_curve, (2.5, 0.4)),
    ):
        exact = fn(x, *args)
        lut = _curve_lut_eval(lambda t: fn(t, *args), x)
        assert np.nanmax(np.abs(exact - lut)) <= 1.0 / 255.0, fn.__name__


def test_lut_path_still_validates_curve_parameters():
    import pytest

    with pytest.raises(ValueError):
        color_preserving_stretch(
            _sky(), method="ghs", ghs_b=0.5, stretch_factor=0.0,
            curve_lut=True)
    with pytest.raises(ValueError):
        color_preserving_stretch(
            _sky(), method="ghs", stretch_factor=5.0, symmetry_point=2.0,
            curve_lut=True)


def test_lut_keeps_nan_behaviour():
    img = _sky()
    img[3, 3] = np.nan
    out = color_preserving_stretch(img, method="ghs", curve_lut=True)
    assert not np.isnan(out).any()   # NaN pixels are zeroed, as before
    exact = color_preserving_stretch(img, method="ghs", curve_lut=False)
    assert np.array_equal(np.isnan(out), np.isnan(exact))