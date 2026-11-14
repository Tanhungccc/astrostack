"""Reference-frame caches for the star-map guard (speed S1/A1)."""

from __future__ import annotations

import numpy as np

import astrostack.registration.phase as phase


def _field(seed=3, n=128):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    image = np.full((n, n), 1000.0, dtype=np.float32)
    for _ in range(30):
        cy, cx = rng.uniform(10, n - 10, 2)
        image += rng.uniform(1500, 6000) * np.exp(
            -(((y - cy) ** 2 + (x - cx) ** 2) / (2 * 1.3 ** 2))
        )
    image += rng.normal(0.0, 2.0, (n, n)).astype(np.float32)
    return image


def _reset_caches() -> None:
    phase._REFERENCE_STAR_MAP_CACHE = None
    phase._REFERENCE_CENTROID_CACHE = None


def test_reference_star_map_is_computed_once(monkeypatch):
    _reset_caches()
    reference = _field()
    calls = {"n": 0}
    original = phase.star_map_image

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(phase, "star_map_image", counted)
    first = phase._cached_reference_star_map(reference, k_sigma=8.0)
    second = phase._cached_reference_star_map(reference, k_sigma=8.0)
    assert calls["n"] == 1
    assert first[0] is second[0]

    other = reference.copy()
    phase._cached_reference_star_map(other, k_sigma=8.0)
    assert calls["n"] == 2


def test_reference_centroids_are_computed_once(monkeypatch):
    _reset_caches()
    reference = _field()
    calls = {"n": 0}
    original = phase.star_centroids

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(phase, "star_centroids", counted)
    first = phase._cached_reference_centroids(reference, max_stars=120)
    second = phase._cached_reference_centroids(reference, max_stars=120)
    assert calls["n"] == 1
    assert first is second

    phase._cached_reference_centroids(reference, max_stars=60)
    assert calls["n"] == 2


def test_cached_and_uncached_translation_agree():
    reference = _field(seed=5)
    moving = np.roll(reference, shift=(3, -2), axis=(0, 1))

    _reset_caches()
    cached = phase.star_map_translation(reference, moving)
    _reset_caches()
    fresh = phase.star_map_translation(reference, moving.copy())
    assert cached is not None and fresh is not None
    np.testing.assert_allclose(cached[:3], fresh[:3], rtol=0, atol=0)

    _reset_caches()
    cached_mode = phase.centroid_mode_shift(reference, moving)
    _reset_caches()
    fresh_mode = phase.centroid_mode_shift(reference, moving.copy())
    assert cached_mode == fresh_mode
