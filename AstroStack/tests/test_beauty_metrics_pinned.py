"""Lessons S35 pin: PSF/flux comparisons must use a PINNED star sample.

Measured motivation (card 61 §11): the same master, the same instrument, the same crop
gave fwhm 3.228 -> 3.571 ("+11 % PSF damage") when `measure_master` re-selected its
sample, and 3.228 -> 3.147 when the input's 129 positions were pinned.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.qc.beauty_metrics import measure_master, star_positions_of


def _image(seed: int = 0, noise: float = 4.0, size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 1200.0)
    stars = [(y, x, 600.0 - 15.0 * i)
             for i, (y, x) in enumerate((yy_, xx_) for yy_ in (24, 64, 104, 144)
                                        for xx_ in (24, 64, 104, 144))]  # 16 stars, >=40 px apart
    for cy, cx, amp in stars:
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        img += amp * (1.0 + r2 / 4.0) ** -3.0
    img += rng.normal(0.0, noise, img.shape)
    # 3-channel RGB (channels FIRST, the master layout) so as_planes takes the green
    # plane instead of treating the array as a CFA mosaic
    return np.ascontiguousarray(np.repeat(img.astype(np.float32)[None, :, :], 3, axis=0))


def test_pinned_sample_is_stable_when_noise_changes():
    clean, noisy = _image(noise=2.0), _image(noise=10.0)
    pinned = star_positions_of(clean)
    assert len(pinned) >= 3

    a = measure_master(clean, star_positions=pinned)
    b = measure_master(noisy, star_positions=pinned)
    assert any(n.startswith("stars=pinned") for n in a.notes)
    # a pure noise change must not move the median FWHM much (same stars)
    assert abs(b.fwhm_px / a.fwhm_px - 1.0) < 0.15, (a.fwhm_px, b.fwhm_px)


def test_auto_sample_is_flagged():
    img = _image()
    auto = measure_master(img)
    assert "stars=auto" in auto.notes
    pinned = measure_master(img, star_positions=star_positions_of(img))
    assert auto.fwhm_px == pytest.approx(pinned.fwhm_px, rel=0.05)


def test_pinned_sample_rejects_garbage_positions_gracefully():
    img = _image()
    tiny = measure_master(img, star_positions=np.empty((0, 2), dtype=int))
    assert tiny.n_stars == 0
    assert np.isnan(tiny.fwhm_px)
