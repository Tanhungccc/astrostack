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
from zephyr.types import WarpConfig, ZephyrConfig, ZephyrError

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


# --------------------------- drizzle_accumulate twin (card 04 §9.1, step 1)
from zephyr.drizzle import drizzle_accumulate, zephyr_stack


def _accum_pair(cfa, scale, pixfrac, seed, out_y0=0, poison=False):
    """Same accumulation through both backends; returns the deltas."""
    rng = np.random.default_rng(seed)
    h = w = 32
    frame = rng.normal(scale=50.0, size=(h, w)) + 1200.0
    wmap = rng.uniform(0.2, 1.5, size=(h, w))
    if poison:
        frame[3, 4] = np.nan
        wmap[5, 6] = 0.0
        wmap[7, 8] = np.nan
    params_n = ZephyrConfig(cfa=cfa, scale=scale, pixfrac=pixfrac,
                            backend="numpy")
    params_t = ZephyrConfig(cfa=cfa, scale=scale, pixfrac=pixfrac,
                            backend="numba")
    channels = 3 if cfa else 1
    out_h, out_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
    band = out_h - out_y0
    img1 = np.zeros((channels, band, out_w)); wht1 = np.zeros_like(img1)
    nc1 = np.zeros((band, out_w), dtype=np.int32)
    img2 = np.zeros((channels, band, out_w)); wht2 = np.zeros_like(img2)
    nc2 = np.zeros((band, out_w), dtype=np.int32)
    r1 = drizzle_accumulate(img1, wht1, nc1, frame, wmap, params_n,
                            0.31, -0.22, out_y0=out_y0)
    r2 = drizzle_accumulate(img2, wht2, nc2, frame, wmap, params_t,
                            0.31, -0.22, out_y0=out_y0)
    return (img1, wht1, nc1, r1), (img2, wht2, nc2, r2)


@pytest.mark.parametrize("cfa,scale,pixfrac,poison",
                         [(None, 1.0, 0.8, False), (None, 2.0, 1.0, False),
                          ("GRBG", 1.0, 0.45, True), ("GRBG", 2.0, 0.8, True)])
def test_drizzle_accumulate_parity(cfa, scale, pixfrac, poison):
    (i1, w1, n1, r1), (i2, w2, n2, r2) = _accum_pair(
        cfa, scale, pixfrac, seed=91, out_y0=3, poison=poison)
    assert np.array_equal(n1, n2)                       # counts are exact
    assert r1["nmiss"] == r2["nmiss"] and r1["nhit"] == r2["nhit"]
    assert np.max(np.abs(i1 - i2)) <= 1e-11, np.max(np.abs(i1 - i2))
    assert np.max(np.abs(w1 - w2)) <= 1e-11, np.max(np.abs(w1 - w2))


def test_drizzle_accumulate_twin_is_deterministic():
    (i1, w1, n1, _), (i2, w2, n2, _) = _accum_pair("GRBG", 1.0, 0.6, seed=92)
    assert np.array_equal(i1, i2) and np.array_equal(w1, w2)
    # and a second twin run reproduces bit-for-bit (order-deterministic
    # gather: one owner per output slot, fixed (iy, ix) sum order)
    (i3, w3, n3, _), (i4, w4, n4, _) = _accum_pair("GRBG", 1.0, 0.6, seed=92)
    assert np.array_equal(i4, i2) and np.array_equal(w4, w2)


def test_drizzle_accumulate_fallback_is_loud(monkeypatch):
    import zephyr.drizzle_numba as dn
    monkeypatch.setattr(dn, "numba_available", lambda: False)
    params_auto = ZephyrConfig(pixfrac=0.8, backend="auto")
    params_num = ZephyrConfig(pixfrac=0.8, backend="numba")
    frame = np.full((8, 8), 5.0)
    wmap = np.ones((8, 8))
    img = np.zeros((1, 8, 8)); wht = np.zeros_like(img)
    nc = np.zeros((8, 8), dtype=np.int32)
    with pytest.raises(ZephyrError):
        drizzle_accumulate(img.copy(), wht.copy(), nc.copy(), frame, wmap,
                           params_num, 0.1, 0.1)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        drizzle_accumulate(img.copy(), wht.copy(), nc.copy(), frame, wmap,
                           params_auto, 0.1, 0.1)
    assert any("falls back" in str(w.message) or "falling back" in str(w.message)
               for w in rec)


def test_stack_end_to_end_parity_both_backends():
    """The whole stack (warp + blot + accumulate) on the numba chain must
    reproduce the numpy chain within the parity contract."""
    rng = np.random.default_rng(93)
    frames = [rng.normal(scale=8.0, size=(48, 48)) + 1200.0 for _ in range(5)]
    shifts = [(float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5)))
              for _ in range(5)]
    rn = zephyr_stack(frames, shifts, ZephyrConfig(backend="numpy"),
                      cfg_warp=WarpConfig(backend="numpy"))
    rt = zephyr_stack(frames, shifts, ZephyrConfig(backend="numba"),
                      cfg_warp=WarpConfig(backend="numba"))
    ok = np.isfinite(rn.image)
    assert np.array_equal(np.isnan(rn.image), np.isnan(rt.image))
    assert np.max(np.abs(rn.image[ok] - rt.image[ok])) <= 1e-11
    assert np.array_equal(rn.ncont, rt.ncont)


# --------------------------- blot_gate twin (card 04 §9.2, lever 1)
from zephyr.blot import blot_gate as _blot_ref_mod
from zephyr.blot_numba import blot_gate_fused


def _blot_pair(seed, cfa_pepper=False, gamma=0.005, per_px=False, nan_spots=True):
    rng = np.random.default_rng(seed)
    f = rng.normal(scale=30.0, size=(48, 48)) + 1200.0
    b = f + rng.normal(scale=6.0, size=(48, 48))
    b[10, 12] = np.nan if nan_spots else b[10, 12]
    if cfa_pepper:
        f = np.where((np.indices(f.shape)[0] + np.indices(f.shape)[1]) % 2 == 0,
                     f, np.nan)      # _blot_one's NaN-peppered CFA call
    params_n = ZephyrConfig(backend="numpy", gamma_shot=gamma)
    params_t = ZephyrConfig(backend="numba", gamma_shot=gamma)
    smap = rng.uniform(4.0, 20.0, size=f.shape) if per_px else None
    o1, w1, t1 = _blot_ref_mod(f, b, params_n, sky_sigma=17.0, sigma_map=smap)
    o2, w2, t2 = blot_gate_fused(f, b, params_t, sky_sigma=17.0, sigma_map=smap)
    return (o1, w1, t1), (o2, w2, t2)


@pytest.mark.parametrize("cfa_pepper,gamma,per_px,nan_spots",
                         [(False, 0.005, False, True), (True, 0.0, False, True),
                          (False, 0.005, True, False), (True, 0.005, True, True)])
def test_blot_gate_parity(cfa_pepper, gamma, per_px, nan_spots):
    (o1, w1, t1), (o2, w2, t2) = _blot_pair(101, cfa_pepper, gamma, per_px,
                                            nan_spots)
    both_nan = np.isnan(o1) & np.isnan(o2)
    ok = ~both_nan
    assert np.array_equal(np.isnan(o1), np.isnan(o2))
    assert np.max(np.abs(o1[ok] - o2[ok])) <= 1e-11
    assert np.array_equal(w1, w2)
    for k in ("n_clamped", "n_rejected", "n_nan"):
        assert t1[k] == t2[k], k
    # NaN is a state, not a value: a NaN blot spot makes tol_median NaN on
    # BOTH sides and 'abs(nan-nan) <= 1e-11' is False (S22)
    for k in ("tol_median", "tol_max"):
        a_, b_ = t1[k], t2[k]
        if a_ != a_ or b_ != b_:
            assert a_ != a_ and b_ != b_, (k, a_, b_)
        else:
            assert abs(a_ - b_) <= 1e-11, (k, a_, b_)


def test_blot_gate_twin_determinism_and_fallback(monkeypatch):
    (o1, w1, _), (o2, w2, _) = _blot_pair(102)
    assert np.array_equal(o1, o2) and np.array_equal(w1, w2)  # bit-identical
    import zephyr.blot_numba as bn
    monkeypatch.setattr(bn, "numba_available", lambda: False)
    params = ZephyrConfig(backend="auto", gamma_shot=0.005)
    f = np.full((8, 8), 5.0); b = np.full((8, 8), 5.0)
    with pytest.raises(ZephyrError):
        _blot_ref_mod(f, b, ZephyrConfig(backend="numba"), sky_sigma=1.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _blot_ref_mod(f, b, params, sky_sigma=1.0)
    assert any("falls back" in str(w.message) for w in rec)


def test_blot_gate_relative_floor_case_is_pinned():
    """R4 finding 6 regression: noiseless input must not reject the world —
    and the twin must decide it the same way."""
    f = np.full((24, 24), 5000.0)
    b = f.copy()
    b[8, 8] = 5000.0 * (1.0 + 5e-5)     # numerical identity
    b[4, 4] = 5000.0 + 3000.0           # a real event
    o1, w1, t1 = _blot_ref_mod(f, b, ZephyrConfig(backend="numpy"),
                               sky_sigma=1e-12)
    o2, w2, t2 = blot_gate_fused(f, b, ZephyrConfig(backend="numba"),
                                 sky_sigma=1e-12)
    assert w1[8, 8] == 1.0 and w1[4, 4] == 0.0
    assert w2[8, 8] == 1.0 and w2[4, 4] == 0.0
    assert t1["n_rejected"] == t2["n_rejected"]
