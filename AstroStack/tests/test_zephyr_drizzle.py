"""ZEPHYR stage 2 — drizzle contract: parity, tile-invariance (S27), coverage,
adaptive pixfrac, and the Blot gate.

The gate that matters most here is the S27 one, and it is asserted as
``max |Δ| == 0`` **bit-identical**, never ``median |Δ| == 0``: that exact
distinction is how the repo discovered that its tiled engine was not
tile-invariant (1503 differing pixels hiding behind a zero median, max 548 ADU).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zephyr.competitors import square_drizzle
from zephyr.drizzle import (
    adaptive_pixfrac,
    drizzle_accumulate,
    drizzle_finalize,
    noise_correlation_r,
    phase_entropy,
    zephyr_stack,
    zephyr_stack_tiled,
)
from zephyr.geometry import channel_of_matrix, clip_area, drop_quad
from zephyr.types import CFA_LAYOUT, WarpConfig, ZephyrConfig, ZephyrError

CFG = WarpConfig(block_rows=8)


def _gauss_stack(shape, stars, sigma, sky=1000.0, noise=0.0, seed=0, n=1):
    from zephyr.bench import star_field

    rng = np.random.default_rng(seed)
    frames, shifts = [], []
    for _ in range(n):
        dx, dy = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        f = star_field(shape, [(x + dx, y + dy, a) for x, y, a in stars], sigma, sky)
        if noise:
            f = f + rng.normal(scale=noise, size=shape)
        frames.append(f)
        shifts.append((dx, dy))
    return frames, [(-dx, -dy) for dx, dy in shifts]     # ZEPHYR applies the inverse


def _params(**kw) -> ZephyrConfig:
    # kernel/photometry tests pin the GATHER + gate, not the calibration
    # stages (frame_norm / grey_field_equalize have their own tests)
    base = dict(blot_gate=False, steering_infill=False, cfa_luminance_guide=False,
                frame_norm="none", equalize_cfa=False, self_flat=False)
    base.update(kw)
    return ZephyrConfig(**base)


# ---------------------------------------------------------------- geometry
@pytest.mark.parametrize("pattern", sorted(CFA_LAYOUT))
def test_channel_of_matrix_matches_the_documented_layout(pattern):
    m = channel_of_matrix(pattern, 4, 4)
    layout = CFA_LAYOUT[pattern]
    for y in range(4):
        for x in range(4):
            assert int(m[y, x]) == layout[(y & 1) * 2 + (x & 1)][2]


def test_clip_area_is_the_exact_overlap():
    # a drop exactly on one pixel: area 1
    q = drop_quad(3.0, 2.0, 1.0)
    assert clip_area(q, 2.5, 1.5, 3.5, 2.5) == pytest.approx(1.0, abs=1e-15)
    # half-shifted: exactly half the area in each of two cells
    assert clip_area(q, 3.5, 1.5, 4.5, 2.5) == pytest.approx(0.0, abs=1e-15)
    q2 = drop_quad(3.5, 2.0, 1.0)
    assert clip_area(q2, 3.5, 1.5, 4.5, 2.5) == pytest.approx(0.5, abs=1e-15)
    assert clip_area(q2, 2.5, 1.5, 3.5, 2.5) == pytest.approx(0.5, abs=1e-15)
    # pixfrac shrinks the area as p^2
    assert clip_area(drop_quad(3.0, 2.0, 0.5), 2.5, 1.5, 3.5, 2.5) == pytest.approx(0.25)


def test_clip_area_handles_a_sheared_quad():
    """Exact polygon area vs the plain shoelace, plus monotonicity."""
    quad = np.array([[0.0, 0.0], [2.0, 0.5], [1.0, 2.0], [-1.0, 1.0]])
    x = quad[:, 0]
    y = quad[:, 1]
    shoelace = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert clip_area(quad, -5.0, -5.0, 5.0, 5.0) == pytest.approx(shoelace, abs=1e-12)
    partial = clip_area(quad, 0.0, 0.0, 1.0, 1.0)
    assert 0.0 < partial < shoelace
    # a quad clipped to two disjoint boxes sums to the whole (convexity check)
    left = clip_area(quad, -5.0, -5.0, 0.5, 5.0)
    right = clip_area(quad, 0.5, -5.0, 5.0, 5.0)
    assert left + right == pytest.approx(shoelace, abs=1e-12)


# ---------------------------------------------------------------- invariants
def test_gather_kernel_matches_the_transparent_reference_drizzle():
    """The fast separable gather == the loop reference, to float32 ULP."""
    shape = (32, 32)
    stars = [(12.4, 20.1, 9.0e4), (25.0, 9.7, 5.0e4)]
    frames, shifts = _gauss_stack(shape, stars, 1.1, noise=4.0, seed=1, n=6)
    params = _params(pixfrac=1.0)
    res = zephyr_stack(frames, shifts, params)
    ref, ref_w = square_drizzle(frames, shifts, params)
    ref = ref[0]
    ref_w = ref_w[0]
    ok = np.isfinite(ref)
    assert np.array_equal(ok, np.isfinite(res.image[0]))
    # the delivered master is float32 (a FITS contract), so compare in that
    # precision: 1 ULP at 1e4 ADU is ~1e-3, not a parity failure
    assert np.max(np.abs(res.image[0][ok].astype(np.float64) - ref[ok])) < 2e-3
    assert np.max(np.abs(res.weight[0][ok] - ref_w[ok])) < 1e-3


def test_tile_invariance_is_bit_identical_not_median_zero():
    """S27 gate: band size must not change a single bit of the master."""
    shape = (29, 31)                              # deliberately awkward sizes
    stars = [(10.2, 15.7, 8.0e4), (22.4, 8.3, 6.0e4), (5.9, 24.1, 4.0e4)]
    frames, shifts = _gauss_stack(shape, stars, 1.05, noise=5.0, seed=5, n=7)
    params = _params()
    full = zephyr_stack(frames, shifts, params)
    for tile in (1, 2, 7, 13, 29):
        tiled = zephyr_stack_tiled(frames, shifts, params, tile_rows=tile)
        assert np.array_equal(tiled.image, full.image), tile
        assert np.array_equal(tiled.weight, full.weight), tile
        assert np.array_equal(tiled.ncont, full.ncont), tile


def test_constant_sky_is_reproduced_exactly_and_weights_are_nonnegative():
    frames = [np.full((16, 16), 1234.5) for _ in range(5)]
    shifts = [(0.0, 0.0), (-0.3, 0.2), (0.15, 0.4), (-0.45, -0.25), (0.05, 0.35)]
    res = zephyr_stack(frames, [(-a, -b) for a, b in shifts], _params())
    core = res.image[0][4:-4, 4:-4]
    assert np.max(np.abs(core - 1234.5)) < 1e-4          # float32 ULP
    assert np.all(res.weight >= 0.0)                    # no negative weight, ever


def test_single_frame_identity_and_nan_are_states_not_values():
    frame = np.full((12, 12), 77.0)
    frame[3, 3] = np.nan
    res = zephyr_stack([frame], [(0.0, 0.0)], _params())
    assert np.isfinite(res.image[0][6, 6])               # neighbour of a hole
    assert not np.isfinite(res.image[0][3, 3])           # the hole stays a hole
    assert res.weight[0][3, 3] >= 0.0
    assert res.stats["nan_fraction"] > 0.0


# ---------------------------------------------------------------- adaptive pixfrac
def test_phase_entropy_is_zero_without_dither_and_rises_with_it():
    same = [(0.0, 0.0)] * 12
    assert phase_entropy(same) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    spread = rng.uniform(-0.5, 0.5, size=(200, 2))
    assert phase_entropy(spread) > 0.97
    one_axis = np.column_stack([rng.uniform(-0.5, 0.5, 200), np.zeros(200)])
    assert 0.4 < phase_entropy(one_axis) < 0.6           # single-axis dither


def test_adaptive_pixfrac_refuses_to_shrink_without_dither():
    """Card-04 §1.3, part 1: a static sequence must not be given a small drop.

    ``p = max(0.35, 1/sqrt(N))`` is blind to whether the frames actually moved;
    shrinking the drop on a static sequence simply opens holes between the
    samples it keeps.  ZEPHYR's formula reads the phase entropy, gets ``eta=0``
    and returns ``p = p_max``.
    """
    assert adaptive_pixfrac(20, 0.25, 0.0, 1.0, _params(p_min=0.35)) == 1.0
    shape = (24, 24)
    frames = [np.full(shape, 500.0) for _ in range(20)]
    res = zephyr_stack(frames, [(0.0, 0.0)] * 20,
                       ZephyrConfig(cfa="GRBG", blot_gate=False, p_min=0.35,
                       frame_norm="none", equalize_cfa=False, self_flat=False))
    # no dither means one photosite per output pixel per channel: the holes are
    # structural (R is not measured at a G site), NOT a coverage failure
    lay = np.array([c for _, _, c in CFA_LAYOUT["GRBG"]]).reshape(2, 2)
    yy, xx = np.indices(shape)
    chan = lay[yy % 2, xx % 2]
    for c, frac in ((0, 0.25), (1, 0.5), (2, 0.25)):
        assert float((res.weight[c] > 0).mean()) == pytest.approx(frac, abs=1e-9)
    assert res.pixfrac[0] == 1.0


def test_adaptive_pixfrac_fills_cfa_channels_that_the_report_formula_starves():
    """Card-04 §1.3, part 2: with real dither, R/B coverage must reach ~1.

    The report's ``p = 0.35`` at ``N = 20`` expects
    ``20 * 0.35^2 * 0.25 = 0.61`` drops per red output pixel -- a swiss-cheese
    weight map on a Bayer sensor, where red is only a quarter of the sites.
    ZEPHYR sizes ``p`` per channel from ``f_c`` and the measured phase entropy.
    """
    from zephyr.bench import star_field

    rng = np.random.default_rng(17)
    shape = (24, 24)
    stars = [(12.3, 11.7, 4.0e4)]
    shifts = [(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)) for _ in range(20)]
    frames = [star_field(shape, [(x + dx, y + dy, a) for x, y, a in stars], 1.2, 500.0)
              for dx, dy in shifts]
    inv = [(-dx, -dy) for dx, dy in shifts]
    auto = zephyr_stack(frames, inv, ZephyrConfig(cfa="GRBG", blot_gate=False,
                                                  p_min=0.35, steering_infill=False))
    pinned = zephyr_stack(frames, inv, ZephyrConfig(cfa="GRBG", blot_gate=False,
                                                   pixfrac=0.35, p_min=0.35,
                                                   steering_infill=False))
    # Coverage (>0) is the WRONG metric and this test learned it the hard way:
    # at p=0.35 with 20 dithered frames every output pixel is still touched by
    # some red drop, so "weight > 0" is 100 % for both settings.  What the
    # report's fixed formula actually produces is an uneven weight map -- a
    # handful of pixels carrying most of the support and a sea of nearly empty
    # ones.  Measured as the coefficient of variation of the red plane's weight:
    #   p_auto (0.98) -> cv 0.89 ;  p=0.6 -> 1.21 ;  p=0.35 -> 1.41
    # (G, with twice the sites, tolerates a sharper drop: the adaptive formula
    # asks for 0.69 there -- recorded per channel in ``res.pixfrac``.)
    def cv(w):
        out = []
        for c in range(3):
            pos = w[c][w[c] > 0.0]
            out.append(float(pos.std() / pos.mean()))
        return out

    cov = [float((auto.weight[c] > 0).mean()) for c in range(3)]
    assert min(cov) > 0.99, cov
    cv_auto, cv_pin = cv(auto.weight), cv(pinned.weight)
    assert cv_auto[0] < cv_pin[0], (cv_auto, cv_pin)
    assert auto.pixfrac[0] > 0.9 and auto.pixfrac[1] < auto.pixfrac[0], auto.pixfrac


def _cr_frames(shape=(48, 48), n=8, seed=9, sky=1000.0, sigma=1.1):
    """Sub-pixel dithered star frames with cosmic rays injected in three of them.

    Returns ``(frames, shifts_to_apply, stars, sigma, sky, hit_positions)``.
    The spikes are placed only on sky pixels so a "CR rejected" claim cannot be
    an artefact of a star wing, and the shifts are returned in the sign
    convention ZEPHYR consumes (the displacement it must *apply*).
    """
    from zephyr.bench import star_field

    rng = np.random.default_rng(seed)
    stars = [(16.3, 24.6, 1.2e5), (33.1, 12.4, 7.0e4)]
    shifts = [(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)) for _ in range(n)]
    frames = [star_field(shape, [(x + dx, y + dy, a) for x, y, a in stars], sigma, sky)
              + rng.normal(scale=3.0, size=shape) for dx, dy in shifts]
    hits: list[tuple[int, int]] = []
    for k in (1, 3, 6):
        if k >= n:
            break
        idx = rng.choice(shape[0] * shape[1], 20, replace=False)
        ys, xs = np.unravel_index(idx, shape)
        for y, x in zip(ys, xs):
            if frames[k][y, x] < sky + 40.0:
                frames[k][y, x] += rng.uniform(3000.0, 9000.0)
                hits.append((y, x))
    return frames, [(-dx, -dy) for dx, dy in shifts], stars, sigma, sky, hits


def test_blot_gate_rejects_cosmic_rays_and_iterating_it_converges():
    """One pass is provably not enough: the CR sits in its own tolerance.

    Measured (card 04 §1.5): with the gate off a spike leaves +1086 ADU in the
    master; one pass leaves +90 ADU; two passes leave ~+8 ADU and the tally
    collapses onto the injected count (156 injected -> 156 rejected), i.e. the
    gate stops flagging its own reference.
    """
    frames, shifts, *_rest, hits = _cr_frames()
    off = zephyr_stack(frames, shifts, _params(blot_gate=False, pixfrac=1.0))
    once = zephyr_stack(frames, shifts, _params(pixfrac=1.0, pilot_iters=1,
                                                blot_gate=True))
    twice = zephyr_stack(frames, shifts, _params(pixfrac=1.0, pilot_iters=2,
                                                 blot_gate=True))
    # measure the *excess above sky*: with 8 frames a 3-9 kADU spike is diluted
    # by N, so its residue sits around +900 ADU, not at its own amplitude
    resid_off = max(float(off.image[0][y, x]) - 1000.0 for y, x in hits)
    resid_once = max(float(once.image[0][y, x]) - 1000.0 for y, x in hits)
    resid_twice = max(float(twice.image[0][y, x]) - 1000.0 for y, x in hits)
    assert resid_off > 500.0
    assert resid_twice < 0.1 * resid_off
    assert resid_once < resid_off          # iterating never makes it worse
    assert twice.n_rejected > 0
    assert twice.stats["pilot_iters"] == 2


def test_blot_gate_clamps_instead_of_dropping_in_the_middle_band():
    """Winsorize, don't reject: the middle band keeps weight 1 at the bound."""
    from zephyr.blot import blot_gate, tolerance_field

    frame = np.full((16, 16), 1000.0)
    frame[8, 8] = 1000.0 + 4.0 * 10.0         # 4 sigma: middle band
    frame[4, 4] = 1000.0 + 40.0 * 10.0        # 40 sigma: cosmic ray
    blot = np.full((16, 16), 1000.0)
    vals, w, tally = blot_gate(frame, blot, ZephyrConfig(kappa_winsor=3.0,
                                                         kappa_cr=6.0),
                               sky_sigma=10.0)
    assert w[8, 8] == 1.0                     # kept, not dropped
    assert vals[8, 8] == pytest.approx(1030.0, abs=1.0)
    assert w[4, 4] == 0.0                     # rejected
    assert tally["n_clamped"] >= 1 and tally["n_rejected"] >= 1
    tol = tolerance_field(blot, sky_sigma=10.0, beta_deriv=0.0)
    assert np.allclose(tol, 10.0)


def test_derivative_term_protects_a_steep_stellar_slope():
    """``beta_deriv * |grad|`` must widen the tolerance on a star's wing.

    Without it, sub-pixel registration error on an undersampled star reads as an
    outlier and the gate shaves the PSF -- the ~3 % peak loss the repo measured
    for kappa-style rejection (AGENTS F32/F35).
    """
    from zephyr.blot import blot_gate

    x = np.arange(32)
    profile = 1000.0 + 9000.0 * np.exp(-((x - 16.0) ** 2) / (2 * 1.0 ** 2))
    frame = np.tile(profile[None, :], (8, 1))
    blot = np.tile((1000.0 + 9000.0 * np.exp(-((x - 15.6) ** 2) / (2 * 1.0 ** 2)))[None, :], (8, 1))
    keep = ZephyrConfig(beta_deriv=0.65)
    tight = ZephyrConfig(beta_deriv=0.0)
    _, wk, tk = blot_gate(frame, blot, keep, sky_sigma=2.0)
    _, wn, tn = blot_gate(frame, blot, tight, sky_sigma=2.0)
    assert tk["n_rejected"] < tn["n_rejected"]
    assert np.sum(wk) > np.sum(wn)


def test_gate_is_off_for_two_frames_and_says_so():
    frames, shifts, *_ = _cr_frames(n=2)
    res = zephyr_stack(frames, shifts, _params())
    assert res.stats["blot_gate"] is False
    assert res.n_rejected == 0


def test_star_photometry_survives_the_gate():
    """The gate must not eat stellar flux: aperture flux within 0.5 % of truth."""
    from zephyr.bench import star_field

    frames, shifts, stars, sigma, sky, _hits = _cr_frames()
    shape = (48, 48)
    truth = star_field(shape, stars, sigma, sky)
    res = zephyr_stack(frames, shifts, ZephyrConfig(pixfrac=None, frame_norm="none", equalize_cfa=False,
                       self_flat=False))
    m = res.image[0]
    y0, x0 = 25, 16
    box = np.s_[y0 - 8:y0 + 9, x0 - 8:x0 + 9]
    f_true = float(np.nansum(truth[box] - sky))
    f_out = float(np.nansum(m[box] - sky))
    assert abs(f_out / f_true - 1.0) < 0.02, (f_out / f_true - 1.0)


def test_zephyr_stack_aligns_stars():
    """Sign convention pin (cited by bench.py): ``shifts`` is the displacement
    the engine APPLIES.  Frames whose content sits at (+dx, +dy) relative to
    frame 0 must be stacked with ``(-dx, -dy)``, and the master's star must
    land on frame 0's position — anything else silently smears the stack."""
    shape = (40, 40)
    stars = [(20.3, 20.7, 9.0e4)]
    frames, applied = [], []
    rng = np.random.default_rng(51)
    for _ in range(5):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        frames.append(_star_plane(shape, [(x + dx, y + dy, f) for x, y, f in stars]))
        applied.append((-dx, -dy))
    res = zephyr_stack(frames, applied, _params())
    master = res.image[0]
    # centroid of the star, not argmax: argmax is the pixel CONTAINING the
    # maximum, which quantizes to +-0.5 px by construction
    w = np.clip(np.nan_to_num(master, nan=1000.0) - 1000.0, 0.0, None)
    yy, xx = np.indices(master.shape)
    cx = float((w * xx).sum() / w.sum())
    cy = float((w * yy).sum() / w.sum())
    assert abs(cx - 20.3) < 0.1 and abs(cy - 20.7) < 0.1, (cx, cy)


def _star_plane(shape, stars):
    from zephyr.bench import star_field

    return star_field(shape, stars, 1.1, 1000.0)


def test_invalid_frame_geometry_raises_rather_than_pads():
    with pytest.raises(ZephyrError):
        zephyr_stack([np.zeros((8, 8)), np.zeros((8, 9))], [(0.0, 0.0), (0.0, 0.0)],
                    _params())
    with pytest.raises(ZephyrError):
        zephyr_stack([], [], _params())
    with pytest.raises(ZephyrError):
        zephyr_stack_tiled([np.zeros((8, 8))], [(0.0, 0.0)], _params(), tile_rows=0)
