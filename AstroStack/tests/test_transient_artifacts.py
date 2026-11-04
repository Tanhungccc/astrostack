import numpy as np

from astrostack.artifacts import detect_cosmic_ray_mask, detect_transient_artifacts


def test_cosmic_ray_detector_finds_isolated_spike_not_star_core():
    image = np.full((32, 32), 100.0, dtype=np.float32)
    image[12, 14] = 10000.0
    yy, xx = np.mgrid[:32, :32]
    image += 1000.0 * np.exp(-((yy - 23) ** 2 + (xx - 23) ** 2) / 8.0)
    mask = detect_cosmic_ray_mask(image)
    assert mask[12, 14]
    assert not mask[23, 23]


def test_protected_pixels_are_not_transient_candidates():
    image = np.full((32, 32), 100.0, dtype=np.float32)
    image[12, 14] = 10000.0
    protected = np.zeros((32, 32), dtype=bool)
    protected[12, 14] = True
    mask, stats = detect_transient_artifacts(image, protected_mask=protected)
    assert not mask[12, 14]
    assert stats["cosmic_ray_candidates"] == 0
