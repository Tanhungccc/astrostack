"""Super-pixel CFA split + HOO narrowband combine (no interpolation mixing)."""
import numpy as np

from astrostack.cfa import hoo_combine, split_cfa_planes


def test_split_planes_isolate_bands():
    # R plane carries H-alpha, G/B carry OIII: a spike on R must not leak.
    mosaic = np.full((8, 8), 100.0, dtype=np.float32)
    mosaic[0, 1] = 5000.0  # R site in GRBG
    planes = split_cfa_planes(mosaic, "GRBG")
    assert planes["R"].shape == (4, 4)
    assert planes["G"].shape == (4, 4)
    assert planes["B"].shape == (4, 4)
    assert float(planes["R"].max()) == 5000.0
    assert float(planes["G"].max()) < 200.0
    assert float(planes["B"].max()) < 200.0


def test_split_planes_preserve_photons():
    rng = np.random.default_rng(0)
    mosaic = (1000.0 + rng.normal(0, 5, (64, 64))).astype(np.float32)
    planes = split_cfa_planes(mosaic, "GRBG")
    # G mean of the two parities: flux conserved up to sampling noise.
    assert abs(float(np.median(planes["G"])) - 1000.0) < 5.0
    assert abs(float(np.median(planes["R"])) - 1000.0) < 5.0
    assert abs(float(np.median(planes["B"])) - 1000.0) < 5.0


def test_hoo_combine_identity_and_weights():
    planes = {
        "R": np.full((4, 4), 10.0, np.float32),
        "G": np.full((4, 4), 20.0, np.float32),
        "B": np.full((4, 4), 30.0, np.float32),
    }
    rgb = hoo_combine(planes)
    assert rgb.shape == (4, 4, 3)
    np.testing.assert_allclose(rgb[..., 0], 10.0)
    np.testing.assert_allclose(rgb[..., 1], 50.0)  # 20 + 30
    np.testing.assert_allclose(rgb[..., 2], 50.0)
    rgb2 = hoo_combine(planes, alpha=0.0, beta=1.0, gamma=1.0, delta=0.0)
    np.testing.assert_allclose(rgb2[..., 1], 30.0)
    np.testing.assert_allclose(rgb2[..., 2], 20.0)


def test_split_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        split_cfa_planes(np.zeros((7, 8), dtype=np.float32), "GRBG")
    with pytest.raises(ValueError):
        split_cfa_planes(np.zeros((8, 8), dtype=np.float32), "XXXX")
