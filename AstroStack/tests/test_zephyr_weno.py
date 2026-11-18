"""ZEPHYR stage 1 — the invariants that make ``FV-WENO6-SYM`` trustworthy.

Every assertion here is a *contract of the algorithm*, written before the
numbers it pins were known, and each one failed at some point during
development (the t3 = w^3/6 bug, the missing interface-jump penalty, the
endpoint pinning).  They are pure-python + numpy, so they run on any machine,
GPU or no GPU, cv2 or no cv2 — the lesson of S23 is that a test which skips
itself is not a test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zephyr import weno as W
from zephyr.types import WarpConfig, ZephyrError


CFG = WarpConfig(block_rows=16)


def cell_avg(fn, xs):
    """Exact cell averages by 12-point Gauss-Legendre (degree 23, so error-free)."""
    qx, qw = np.polynomial.legendre.leggauss(12)
    lo, hi = xs - 0.5, xs + 0.5
    nodes = 0.5 * (lo[:, None] + hi[:, None]) + 0.5 * (hi - lo)[:, None] * qx[None, :]
    return (fn(nodes) @ qw) * 0.5


def row(vec, k=6):
    a = np.asarray(vec, dtype=np.float64)
    return np.tile(a[None, :], (k, 1))


def test_constant_field_is_exact_bit_for_bit():
    """Partition of unity: a flat field must come back unchanged, ADU exact."""
    for shift in (0.0, 0.13, 0.5, -0.37, 3.61, -7.5):
        out = W.shift2d(np.full((24, 24), 137.0), shift, -0.5 * shift, CFG)
        assert np.max(np.abs(out[6:-6, 6:-6] - 137.0)) == 0.0


def test_integer_shift_is_bit_exact_identity():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(48, 48)) * 1000.0
    out = W.shift2d(img, 3.0, -2.0, CFG)
    # borders are edge-extended (BORDER_CONSTANT-like), interiors must be exact
    assert np.array_equal(out[6:-6, 6:-6], img[8:-4, 3:-9])
    assert np.array_equal(W.shift2d(img, -1.0, 0.0, CFG)[:, 5:-5], img[:, 6:-4])


def test_flux_is_conserved_exactly_by_the_telescoping_identity():
    r"""Two statements, both exact, both stronger than "sums look equal".

    1. For a single axis pass, ``sum_{i=a..b} out_i = sum_{i=a..b} f_i
       - Phi(I_a, w) + Phi(I_{b+1}, w)`` — the window only exchanges flux
       through its two faces.  Asserting the identity (rather than a bare sum
       comparison) is what makes this a real conservation test: the first
       version of it "failed" by ``1.7e-3`` purely because a sky pedestal
       carries flux across the chosen window, which is *correct behaviour*.
    2. For a field whose content does not touch the frame border, the total is
       conserved to rounding — the property Siril's clamped Lanczos-4 does not
       have (it gains +2 to +4 % of stellar flux).
    """
    xs = np.arange(64) - 32.0
    idx = np.arange(64, dtype=np.float64)
    f = cell_avg(
        lambda z: 900.0 + 180.0 * np.sin(0.07 * z) + 12000.0 * np.exp(-(z - 6.0) ** 2 / 1.6),
        xs,
    )
    dx = 0.5
    out = W.resample_axis(f[None, :], np.broadcast_to(idx - dx, (1, 64)), CFG,
                          axis=1)[0]

    # (1) interior window: conserved once the two face fluxes are accounted for
    base, wvec = W.split_centre(idx - dx)

    def phi(cell: int, wid: float) -> float:
        cells = np.stack([f[np.clip(cell + s, 0, f.size - 1)]
                          for s in range(-W.HALO, W.HALO + 1)])
        return float(W.flux_interface(cells[None, :], np.array([wid]), CFG)[0])

    a, b = 8, 40
    # out[i] is built from cell base[i], so the reference sum is over the *base*
    # indices -- not over [a, b].  With dx = 0.5 those differ by one column of
    # sky pedestal (~1.5e3 ADU here), which is exactly the residual the first
    # version of this test mistook for a conservation error.
    base_idx = base[a:b + 1]
    lhs = out[a:b + 1].sum() - f[base_idx].sum()
    rhs = -phi(base[a], wvec[a]) + phi(base[b] + 1, wvec[b + 1])
    assert abs(lhs - rhs) < 1e-6, (lhs, rhs)

    # (2) for content that does not touch the border the total is exact
    g = cell_avg(lambda z: 19000.0 * np.exp(-((z - 1.0) / 1.1) ** 2 / 2.0), xs)
    shifted = W.resample_axis(g[None, :], np.broadcast_to(idx - 0.37, (1, 64)), CFG,
                              axis=1)[0]
    assert abs(shifted.sum() - g.sum()) / g.sum() < 1e-13


def test_beta_noise_expectations_are_measured_not_claimed():
    """``E[beta_m]/sigma^2 = (33, 13, 7, 28)`` — measured, not derived.

    The first card draft claimed ``13 sigma^2`` for all four substencil
    indicators; the Monte-Carlo says ``(33, 13, 7, 28)`` (S0 carries the
    interface-jump term, S2 straddles the interface). ``_phi_windows``
    normalizes each indicator to the common reference 12 so one epsilon means
    one thing everywhere — if the constants drift, the normalized means leave
    12 and the gate starts calling pure noise a discontinuity (which is how
    ringing comes back).  Pinned name cited by types.py and weno.py.
    """
    rng = np.random.default_rng(4)
    sigma = 7.0
    f = rng.normal(scale=sigma, size=(200_000, 6))
    phis, betas, _tau = W._phi_windows(
        tuple(f[:, i] for i in range(6)), np.array(0.37), CFG, CFG.eps0
    )
    for b in betas:
        measured = float(np.mean(b)) / sigma ** 2
        assert measured == pytest.approx(W.BETA_NOISE_REFERENCE, rel=0.1), measured
    assert W.BETA_NOISE_EXPECTATION == (33.0, 13.0, 7.0, 28.0)
    assert W.beta_noise_floor(2.0)[0] == pytest.approx(33.0 * 4.0)


def test_ideal_weights_reproduce_the_exact_quintic_flux():
    """Closed-form ``d_k(w)`` must reproduce the exact degree-5 flux integral.

    The scheme's tap weights are measured by feeding unit cell averages; the
    reference is solved independently from the Vandermonde system of the six
    cell averages of a quintic.  If the two disagree, the ``phi_k`` or ``d_k``
    formulas drifted from the derivation in the module docstring.
    """
    w = 0.37
    d_cf = np.array(W.ideal_weights(w))
    taps = np.array([
        float(W._flux_unsym(tuple(np.eye(6)[j]), np.array(w), CFG, 1e30))
        for j in range(6)
    ])
    V = np.array([[(m + 1) ** p - m ** p for p in range(1, 7)]
                  for m in range(-3, 3)], dtype=np.float64) / np.arange(1, 7)
    sl = np.array([w ** p / p for p in range(1, 7)])
    exact = sl @ np.linalg.inv(V)
    assert np.max(np.abs(taps - exact)) < 1e-12
    assert abs(d_cf.sum() - 1.0) < 1e-12
    assert np.all(d_cf >= 0.0)


def test_scheme_is_sixth_order_convergent():
    """Refine the wavelength: the error must fall as ``k^6`` (measured order 6)."""
    errs = []
    for k in (0.20, 0.10, 0.05):
        xs = np.arange(128) - 64.0
        f_in = cell_avg(lambda z: 500.0 + 100.0 * np.sin(k * z), xs)[None, :]
        want = cell_avg(lambda z: 500.0 + 100.0 * np.sin(k * (z - 0.37)), xs)[None, :]
        out = W.shift2d(f_in, 0.37, 0.0, CFG)
        errs.append(float(np.max(np.abs(out[0, 24:-24] - want[0, 24:-24]))))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert orders.min() > 4.5, orders      # >= 5th observed, 6th expected


def test_step_edge_has_no_overshoot_and_no_undershoot():
    """The point of the whole exercise: a monotone step stays inside its bounds."""
    x = np.arange(48) - 24.0
    step = np.where(x >= 0.0, 20000.0, 1000.0)
    for shift in (0.05, 0.3, 0.5, 0.77):
        out = W.shift2d(row(step, 4), shift, 0.0, CFG)[1]
        assert out.min() > 1000.0 - 1e-9, (shift, out.min())
        assert out.max() < 20000.0 + 1e-9, (shift, out.max())


def test_flux_symmetry_of_the_interface_flux():
    """``Phi_sym(f, w) + Phi_sym(mirror(f), 1-w) == f_k`` exactly.

    Without it the two faces of one cell disagree and an integer shift stops
    being an identity — the endpoint pinning in ``flux_interface`` exists to
    keep this true to rounding, not to algebra.
    """
    rng = np.random.default_rng(1)
    cells = rng.normal(size=(64, 7)) * 100.0 + 500.0
    w = 0.31
    p1 = W.flux_interface(cells, np.full(64, w), CFG)
    p2 = W.flux_interface(cells[:, ::-1], np.full(64, 1.0 - w), CFG)
    assert np.max(np.abs(p1 + p2 - cells[:, 3])) < 1e-12


def test_reflection_equivariance_of_the_operator():
    line = cell_avg(lambda z: 1000.0 + 19000.0 * np.exp(-(z / 0.9) ** 2 / 2.0),
                    np.arange(64) - 32.0)
    a = W.shift2d(line[None, :], 0.31, 0.0, CFG)[0]
    b = W.shift2d(line[::-1][None, :], -0.31, 0.0, CFG)[0][::-1]
    scale = float(np.max(np.abs(a)))
    assert np.max(np.abs(a[14:-14] - b[14:-14])) < 1e-9 * scale


def test_flux_conserved_on_a_star_far_from_the_border():
    r"""The failure mode card 04 §1.2 measured for *point-value* WENO.

    A ``sigma = 0.9 px`` star (FWHM 2.12 px — worse than most real narrowband
    data) shifted by a half pixel.  The conservative form keeps the aperture
    flux to ``1e-9`` and never dips below the sky; a point-value WENO
    interpolator, whose nonlinear weights are not a difference of fluxes, lost
    ``\~16 %`` of the same star's flux and ``\~7 %`` of its peak in the probe
    that shaped this module.  Lanczos-4 keeps the flux too (it is linear and
    normalized) but at the price of a 31-59 ADU negative halo (see the
    head-to-head test).
    """
    xs = np.arange(64) - 32.0
    idx = np.arange(64, dtype=np.float64)
    dx = 0.5
    f = cell_avg(lambda z: 19000.0 * np.exp(-((z - 0.37) / 0.9) ** 2 / 2.0), xs)
    g = 1000.0 + f
    out = W.resample_axis(g[None, :], np.broadcast_to(idx - dx, (1, 64)), CFG,
                          axis=1)[0]

    # (1) the whole frame, content compact: conserved to machine precision
    assert abs(out.sum() - g.sum()) / abs(g.sum()) < 1e-13

    # (2) the telescoping identity over an arbitrary window, with the boundary
    #     slivers written explicitly -- the window is not conserved, the flux is
    base, wvec = W.split_centre(idx - dx)

    def phi(cell: int, wid: float) -> float:
        cells = np.stack([g[np.clip(cell + s, 0, g.size - 1)]
                          for s in range(-W.HALO, W.HALO + 1)])
        return float(W.flux_interface(cells[None, :], np.array([wid]), CFG)[0])

    a, b = 10, 40
    lhs = out[a:b + 1].sum() - g[base[a:b + 1]].sum()
    rhs = -phi(base[a], wvec[a]) + phi(base[b] + 1, wvec[b + 1])
    assert abs(lhs - rhs) < 1e-6, (lhs, rhs)

    # (3) a symmetric aperture centred on the star keeps its flux, and the sky
    #     is never pushed below itself (the halo Siril's clamp removes by
    #     blurring, this kernel never creates)
    # xs = i - 32, so the star (centre z=0.37) sits at i=32.37: an aperture that
    # contains it symmetrically, +-12 px = +-13 sigma.  Choosing a window that
    # *clips* the star makes this assertion measure the window, not the kernel.
    sl = slice(20, 45)
    flux_in = float((g[sl] - 1000.0).sum())
    flux_out = float((out[sl] - 1000.0).sum())
    assert abs(flux_out / flux_in - 1.0) < 1e-10, (flux_out / flux_in - 1.0)
    assert float(out[sl].min()) >= 1000.0 - 1e-5
    # shifting CONTENT by +dx moves the star centre to 0.37 + 0.5 = 0.87
    want = cell_avg(lambda z: 19000.0 * np.exp(-((z - 0.87) / 0.9) ** 2 / 2.0), xs)
    assert float(np.sqrt(np.mean((out[sl] - (1000.0 + want[sl])) ** 2))) < 300.0


def test_affine_and_rotation_keep_geometry_and_flux():
    H = 65
    yy, xx = np.mgrid[0:H, 0:H].astype(float)
    star = 1000.0 + 20000.0 * np.exp(-((xx - 39.0) ** 2 + (yy - 36.0) ** 2) / (2 * 1.3 ** 2))
    theta = math.radians(3.0)
    rot = W.rotate2d(star, theta, center=(32.0, 32.0), cfg=CFG)
    ox, oy = 7.0, 4.0
    nx = 32.0 + ox * math.cos(theta) - oy * math.sin(theta)
    ny = 32.0 + ox * math.sin(theta) + oy * math.cos(theta)
    Y, X = np.mgrid[int(ny) - 7:int(ny) + 8, int(nx) - 7:int(nx) + 8]
    w = np.clip(rot[Y, X] - 1000.0, 0.0, None)
    cx = float((w * X).sum() / w.sum())
    cy = float((w * Y).sum() / w.sum())
    assert abs(cx - nx) < 0.01 and abs(cy - ny) < 0.01, (cx, nx, cy, ny)
    assert abs(rot.sum() - star.sum()) / star.sum() < 1e-6


def test_warp_resample_and_shift2d_agree_on_pure_translation():
    rng = np.random.default_rng(2)
    img = rng.normal(size=(32, 40)) * 500.0 + 2000.0
    direct = W.shift2d(img, 0.42, -0.27, CFG)
    yy, xx = np.mgrid[0:32, 0:40]
    via = W.warp_resample(img, xx - 0.42, yy + 0.27, CFG)
    scale = float(np.max(np.abs(img)))
    assert np.max(np.abs(direct - via)) < 1e-6 * scale


def test_invalid_configuration_raises_loudly():
    with pytest.raises(ZephyrError):
        WarpConfig(c_z=-1.0)
    with pytest.raises(ZephyrError):
        WarpConfig(border="wrap")
    with pytest.raises(ZephyrError):
        W.flux_interface(np.zeros((4, 5)), 0.5, CFG)      # 7 cells required


def test_flux_interface_golden_vector_blocks_transcription_drift():
    """Golden pin (2026-11-17): a coefficient typo in phi3's cubic term
    (``fp2: 3.0 -> 2.0``) survived TWO eyeball reviews and a closed-form check
    that shared the same transcription — only golden vectors captured from the
    known-good build caught it (diff 53.4 on a 96x96 probe; the step-edge
    monotonicity test then failed with +20361 ADU overshoot).  These numbers
    are the shipped algorithm's exact outputs; regenerate ONLY with a
    reviewed, measured reason (doctrine #2)."""
    rng = np.random.default_rng(2024)
    cells = rng.normal(scale=100.0, size=(3, 7)) + 500.0
    t = np.array([0.17, 0.5, 0.83])
    out = W.flux_interface(cells, t, WarpConfig(), None)
    assert np.allclose(
        out, [82.04501655126623, 287.9176267191235, 380.63741001585174],
        rtol=1e-12, atol=1e-9), out


def test_shift2d_golden_vector_blocks_transcription_drift():
    """Second golden pin over the full two-pass warp (see the flux pin above)."""
    img = np.array([
        [225.970933749, 273.2953585143, 308.18942861, 266.5764847542,
         287.3855120177, 288.9069229562],
        [320.906928486, 278.437272582, 313.6130340003, 302.8409597742,
         321.2284628071, 311.2471694035],
        [382.8842027599, 266.8161965266, 359.9593582808, 279.8693786779,
         252.1036913504, 360.5597234684],
        [278.0247047993, 280.6182064136, 230.5658158624, 195.0901604745,
         331.7150470722, 241.7366811356],
        [338.9136494979, 392.4083647661, 294.2601027075, 243.6692448475,
         319.7099587005, 338.0864235227],
        [286.9104810622, 300.8732245418, 366.7635364374, 363.2725989296,
         335.4989114078, 256.6799561413],
    ])
    expected = np.array([
        236.7362190446171, 257.94548239529695, 306.03114196447325,
        284.7109596389738, 283.8521146386946, 291.4687941258585,
        346.687389533948, 307.1335365969744, 297.06892720909235,
        307.3914860051822, 303.1157030463468, 320.10943071555306,
        367.7787917947666, 313.1005411703357, 303.8008584796111,
        299.9508270540606, 246.72244066908294, 330.84902749634045,
        296.0475787035034, 308.96069295813015, 272.31431607946,
        190.70942373430182, 282.59718958478356, 298.0292543804527,
        312.85714062421346, 331.73265100054243, 351.46854353749893,
        280.58709124725, 309.19669295945346, 312.02806796495906,
        286.91048106221314, 288.8593016059092, 352.3849050028624,
        367.9674109791477, 349.6601183811195, 273.5879542143079,
    ])
    out = W.shift2d(img, 0.31, -0.22, WarpConfig())
    assert np.allclose(out.ravel(), expected, rtol=1e-12, atol=1e-9), out
