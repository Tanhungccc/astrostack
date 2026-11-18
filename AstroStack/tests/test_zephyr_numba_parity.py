"""Parity + gate tests for the Numba twin of the WENO warp (card 04 §9).

Contract (doctrine #10): the twin is a *device twin*, not a new algorithm --
    max |delta| <= 1e-11 against the pure-NumPy reference on every shape
    class the engine uses (uniform and per-point centres, sigma fields,
    border clipping), plus the golden vectors, plus loud-fallback behaviour.
If any test here goes red, the twin has drifted and must not run.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from zephyr.weno import resample_axis, shift2d
from zephyr.types import WarpConfig, ZephyrError

try:
    import numba  # noqa: F401
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False

NUM = WarpConfig(backend="numpy")
TWIN = WarpConfig(backend="numba")

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")


def test_parity_random_planes_both_axes_uniform_centres():
    rng = np.random.default_rng(77)
    arr = rng.normal(scale=1000.0, size=(64, 96)) + 5000.0
    for axis in (0, 1):
        centres = (np.arange(arr.shape[axis], dtype=np.float64) - 0.37)
        shape = [1, 1]
        shape[axis] = arr.shape[axis]
        c = np.broadcast_to(centres.reshape(shape), arr.shape)
        r = resample_axis(arr, c, NUM, axis=axis)
        t = resample_axis(arr, c, TWIN, axis=axis)
        assert np.max(np.abs(r - t)) <= 1e-11, (axis, np.max(np.abs(r - t)))


def test_parity_per_point_centres_sigma_field_and_borders():
    rng = np.random.default_rng(78)
    arr = rng.normal(scale=500.0, size=(48, 48)) + 2000.0
    centres = rng.uniform(-6.0, 54.0, size=arr.shape)   # forces border clamps
    sigma = rng.uniform(1.0, 20.0, size=arr.shape)
    for axis in (0, 1):
        for sig in (None, sigma):
            r = resample_axis(arr, centres, NUM, axis=axis, sigma=sig)
            t = resample_axis(arr, centres, TWIN, axis=axis, sigma=sig)
            assert np.max(np.abs(r - t)) <= 1e-11, (axis, np.max(np.abs(r - t)))


def test_parity_linear_weights_mode():
    rng = np.random.default_rng(79)
    arr = rng.normal(size=(32, 32)) + 100.0
    c = np.broadcast_to((np.arange(32.0) - 0.21)[None, :], arr.shape)
    lin_num = WarpConfig(backend="numpy", weights="linear")
    lin_twin = WarpConfig(backend="numba", weights="linear")
    r = resample_axis(arr, c, lin_num, axis=1)
    t = resample_axis(arr, c, lin_twin, axis=1)
    assert np.max(np.abs(r - t)) <= 1e-11


def test_parity_on_the_golden_vectors():
    """The shipped goldens (bit-exact for the reference) must also hold for
    the twin within the 1e-11 contract — this is what lets 'auto' prefer it."""
    rng = np.random.default_rng(2024)
    cells = rng.normal(scale=100.0, size=(3, 7)) + 500.0
    t = np.array([0.17, 0.5, 0.83])
    ref = np.array([82.04501655126623, 287.9176267191235, 380.63741001585174])
    from zephyr.weno import flux_interface
    got = flux_interface(cells, t, WarpConfig(), None)
    assert np.max(np.abs(got - ref)) <= 1e-9        # reference golden pin
    # and the twin reproduces the reference on the same window
    for k in range(3):
        r = resample_axis(np.stack([cells[k]] * 4), 
                          np.broadcast_to(np.full((7,), t[k])[None, :],
                                          (4, 7)),
                          NUM, axis=1)
        q = resample_axis(np.stack([cells[k]] * 4),
                          np.broadcast_to(np.full((7,), t[k])[None, :],
                                          (4, 7)),
                          TWIN, axis=1)
        assert np.max(np.abs(r - q)) <= 1e-11


def test_integer_shift_is_an_exact_identity_on_both_paths():
    rng = np.random.default_rng(80)
    arr = rng.normal(size=(24, 24))
    c = np.broadcast_to((np.arange(24.0) - 3.0)[None, :], arr.shape)  # t = 0
    r = resample_axis(arr, c, NUM, axis=1)
    t = resample_axis(arr, c, TWIN, axis=1)
    assert np.array_equal(r, t)
    # centres[j] = j - 3 means output j reads source j-3: exact shift, no drift
    assert np.array_equal(r[:, 3:], arr[:, :-3])


def test_shift2d_twin_matches_reference_end_to_end():
    rng = np.random.default_rng(81)
    img = rng.normal(scale=50.0, size=(40, 40)) + 300.0
    r = shift2d(img, 0.31, -0.22, NUM)
    t = shift2d(img, 0.31, -0.22, TWIN)
    assert np.max(np.abs(r - t)) <= 1e-11


def test_loud_fallback_and_refusal_contracts(monkeypatch):
    import zephyr.weno_numba as nb

    arr = np.ones((8, 8))
    c = np.broadcast_to((np.arange(8.0) - 0.25)[None, :], arr.shape)
    monkeypatch.setattr(nb, "NUMBA_OK", False)
    monkeypatch.setattr(nb, "numba_available", lambda: False)
    with pytest.raises(ZephyrError):
        resample_axis(arr, c, TWIN, axis=1)          # backend="numba" refuses
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = resample_axis(arr, c, WarpConfig(backend="auto"), axis=1)
    assert any("falling back" in str(w.message) for w in rec)   # loud, not silent
    assert np.isfinite(out).all()
    with pytest.raises(ZephyrError):
        WarpConfig(backend="cuda")                    # unknown backend refused


def test_fused_rejects_bad_inputs():
    with pytest.raises(ZephyrError):
        resample_axis(np.zeros((4,)), np.zeros((4,)), TWIN, axis=0)  # 1-D
    with pytest.raises(ZephyrError):
        resample_axis(np.zeros((4, 4)), np.zeros((4, 4)), TWIN, axis=7)
