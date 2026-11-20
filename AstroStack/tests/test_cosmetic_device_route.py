"""Card 75 / D3 — `_cosmetic_tile`'s device route plumbing.

The sorting-network twin's OUTPUT parity is pinned elsewhere
(``tests/test_cosmetic_kernel_parity.py``: kernel == reference twin ==
``cosmetic_correction``, bitwise).  What is pinned here is the ROUTE
selection and its failure shape, CPU-runnable (S23): the device route is
taken only inside the twin's pinned domain (no ``site_map``, no
saturation mask), its output is returned verbatim, and a device failure
falls back to the host recipe LOUDLY (named stderr + telemetry, doctrine
5) instead of silently or fatally.
"""
from __future__ import annotations

import numpy as np

import astrostack.fits_stack as fs
from astrostack.cosmetic import cosmetic_correction


def _tile(seed=3, h=64, w=64):
    rng = np.random.default_rng(seed)
    t = (1000.0 + rng.normal(0.0, 12.0, (h, w))).astype(np.float32)
    for _ in range(6):
        t[rng.integers(2, h - 2), rng.integers(2, w - 2)] += 2500.0
    return t


class _FakeCp:
    float32 = np.float32

    class _Arr(np.ndarray):
        pass

    @staticmethod
    def asarray(a, dtype=None):
        return np.asarray(a, dtype=dtype)

    @staticmethod
    def asnumpy(a):
        return np.asarray(a)


class _FakeBackend:
    _cp = _FakeCp


class _ExplodingCp(_FakeCp):
    @staticmethod
    def asarray(a, dtype=None):
        raise RuntimeError("synthetic device failure (card 75 test)")


class _ExplodingBackend:
    _cp = _ExplodingCp


def test_host_path_without_backend_is_the_reference(monkeypatch):
    tile = _tile()
    got = fs._cosmetic_tile(tile, None, 0.0, None)
    want, _ = cosmetic_correction(
        np.asarray(tile, np.float32), sigma=8.0, warm_fraction=0.0)
    assert np.array_equal(got, want, equal_nan=True)


def test_device_route_is_taken_and_returns_the_twin_output(monkeypatch):
    tile = _tile()
    calls = []

    def fake_twin(cp, mosaics, warm_fraction, class_mads=None):
        calls.append((float(warm_fraction), mosaics.shape))
        return np.asarray(mosaics) + 1.0   # a recognisable transformation

    monkeypatch.setattr(
        "astrostack.gpu.registration_gpu._cosmetic_mosaic_batch_device",
        fake_twin, raising=False)
    # also pre-patch the import target used inside _cosmetic_tile
    import astrostack.gpu.registration_gpu as rg
    monkeypatch.setattr(rg, "_cosmetic_mosaic_batch_device", fake_twin)

    got = fs._cosmetic_tile(tile, None, 0.25, None, backend=_FakeBackend())
    assert calls == [(0.25, (1, tile.shape[0], tile.shape[1]))]
    assert np.array_equal(got, tile + 1.0), "the twin output must pass through"


def test_site_map_forces_the_host_recipe(monkeypatch):
    tile = _tile()
    calls = []
    import astrostack.gpu.registration_gpu as rg

    def fake_twin(cp, mosaics, warm_fraction, class_mads=None):
        calls.append(1)

    monkeypatch.setattr(rg, "_cosmetic_mosaic_batch_device", fake_twin)
    site = np.zeros(tile.shape, dtype=bool)
    got = fs._cosmetic_tile(tile, None, 0.0, site, backend=_FakeBackend())
    assert calls == [], "the twin has no site_map hook - the host path must run"
    want, _ = cosmetic_correction(
        np.asarray(tile, np.float32), sigma=8.0, warm_fraction=0.0,
        site_map=site)
    assert np.array_equal(got, want, equal_nan=True)


def test_saturation_mask_forces_the_host_recipe(monkeypatch):
    tile = _tile()
    calls = []
    import astrostack.gpu.registration_gpu as rg

    def fake_twin(cp, mosaics, warm_fraction, class_mads=None):
        calls.append(1)

    monkeypatch.setattr(rg, "_cosmetic_mosaic_batch_device", fake_twin)
    sat = np.zeros(tile.shape, dtype=bool)
    sat[3, 3] = True
    got = fs._cosmetic_tile(tile, sat, 0.0, None, backend=_FakeBackend())
    assert calls == []
    assert got[3, 3] == tile[3, 3], "saturated pixels must pass through"


def test_device_failure_falls_back_to_host_loudly(monkeypatch, capsys):
    tile = _tile(9)
    want, _ = cosmetic_correction(
        np.asarray(tile, np.float32), sigma=8.0, warm_fraction=0.0)
    fs._COSMETIC_DEVICE_FALLBACKS = 0
    got = fs._cosmetic_tile(
        tile, None, 0.0, None, backend=_ExplodingBackend())
    assert np.array_equal(got, want, equal_nan=True), (
        "the fallback must be the host recipe, pixel-exact")
    err = capsys.readouterr().err
    assert "device cosmetic failed" in err, "the fallback must be loud"
    # and only one notice per run
    got2 = fs._cosmetic_tile(
        tile, None, 0.0, None, backend=_ExplodingBackend())
    err2 = capsys.readouterr().err
    assert "device cosmetic failed" not in err2


def test_registration_call_site_is_the_pinned_recipe():
    """Card 83: `read_green` (registration) now calls `_cosmetic_tile` at the
    SAME sigma/warm_fraction as its old direct `cosmetic_correction` call.

    The swap must be bit-exact — registration inputs are unchanged when the
    device route is off — including NaN state (a state, not a value)."""
    mosaic = _tile(seed=7, h=96, w=128)
    mosaic[3, 3] = np.nan
    expected, _ = cosmetic_correction(
        np.asarray(mosaic, np.float32), sigma=8.0, warm_fraction=0.35)
    got = fs._cosmetic_tile(mosaic, None, 0.35, cp=None)
    assert np.array_equal(got, expected, equal_nan=True)


def test_explicit_cp_keyword_routes_to_the_twin(monkeypatch):
    """The registration path passes `cp=` directly (it has no engine backend
    object) — the device route must engage and its output pass through."""
    tile = _tile()
    calls = []

    def fake_twin(cp, mosaics, warm_fraction, class_mads=None):
        calls.append(cp is _FakeCp)
        return np.asarray(mosaics) * 2.0

    import astrostack.gpu.registration_gpu as rg
    monkeypatch.setattr(rg, "_cosmetic_mosaic_batch_device", fake_twin)

    got = fs._cosmetic_tile(tile, None, 0.35, cp=_FakeCp)
    assert calls == [True], "the explicit cp must reach the twin"
    assert np.array_equal(got, tile * 2.0), "the twin output must pass through"
    assert fs._registration_cosmetic_cp(False) is None
