"""Pins for the research-council findings (R2 adversarial, R3 code, R4 astro).

Every test here exists because a reviewer measured a real defect on
2026-11-17; the reports live in ``.zscratch/council/r{2,3,4}/``. If one of
these tests goes red, the defect it names has come back.

    R2 (adversarial benchmark): border artefact, estimator bias, CR straw man,
        the near-Nyquist sharpness tax and the weno/linear knob trade.
    R3 (code): B1 NaN destruction, M2 SuShi tie-shift, M3 _eval dead branch,
        M4 band-local coverage threshold (S27), M5 parabolic axis bug,
        M6 oracle units at S!=1, N-series validation gaps.
    R4 (astro): noiseless Blot degeneration, per-channel pixfrac provenance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zephyr import competitors
from zephyr.bench import _place_stars, star_field
from zephyr.blot import RELATIVE_TOLERANCE_FLOOR, blot_gate
from zephyr.drizzle import (
    _accumulate_frame,
    _expected_weight,
    noise_correlation_r,
    zephyr_stack,
    zephyr_stack_tiled,
)
from zephyr.fits import estimate_shifts, write_master
from zephyr.post import sushi_dering_1d, split_bregman_vtv
from zephyr.steering import _eval, kr_grid
from zephyr.types import (
    SteeringConfig,
    WarpConfig,
    ZephyrConfig,
    ZephyrError,
)
from zephyr.weno import shift2d

CFG = WarpConfig(block_rows=64)


# ---------------------------------------------------------------- R2: knob trade
def test_weights_knob_is_the_measured_sharpness_vs_monotonicity_trade():
    """Pin the trade the ``WarpConfig.weights`` knob exposes (R2 attack 4).

    WENO (default): a step edge is monotone to the last ADU — the property that
    removes dark halos — at the price of near-Nyquist transmission.
    Linear: transmits more of a 2.5 px-period structure but overshoots a step.
    Both numbers are measured facts; if either flips, the default must be
    re-decided, not silently kept.
    """
    x = np.arange(48) - 24.0
    step = np.where(x >= 0.0, 20000.0, 1000.0)
    row = np.tile(step[None, :], (4, 1))
    weno = WarpConfig(weights="weno")
    linear = WarpConfig(weights="linear")
    for shift in (0.3, 0.5):
        out_w = shift2d(row, shift, 0.0, weno)[1]
        out_l = shift2d(row, shift, 0.0, linear)[1]
        assert out_w.min() >= 1000.0 - 1e-6 and out_w.max() <= 20000.0 + 1e-6
        assert out_l.max() > 20000.0 + 50.0, "linear mode should overshoot a step"

    # near-Nyquist transmission: 2.5 px period, half-pixel shift
    k = 2.0 * math.pi / 2.5
    xs = np.arange(121)
    cellavg = (np.cos(k * (xs - 0.5)) - np.cos(k * (xs + 0.5))) / k
    frame = np.tile(1000.0 + 1000.0 * cellavg, (8, 1))

    def amp(img):
        sub = img[2:-2, 2:-2]
        s = np.sin(k * xs)[None, 2:-2]
        c = np.cos(k * xs)[None, 2:-2]
        n = s.size
        return math.hypot(2 * np.sum((sub - 1000.0) * s) / n,
                          2 * np.sum((sub - 1000.0) * c) / n)

    truth = np.tile(1000.0 + 1000.0 * (np.cos(k * (xs - 0.5 - 0.5))
                                      - np.cos(k * (xs + 0.5 - 0.5))) / k, (8, 1))
    ref = amp(truth)
    t_w = amp(shift2d(frame, 0.5, 0.0, weno)) / ref
    t_l = amp(shift2d(frame, 0.5, 0.0, linear)) / ref
    assert t_l > t_w * 1.5, (t_w, t_l)
    assert t_l < 1.01


# ---------------------------------------------------------------- R3: M3
def test_eval_reproduces_the_fitted_model():
    """Audit M3: ``_eval`` must return the FULL fitted polynomial.

    The dead-branch bug made it return the constant term only, which poisoned
    the L1 residuals and the reported ``resid`` (480.7 ADU on a ramp the N=2
    basis represents exactly).
    """
    sol = np.array([1.0, 2.0, 3.0, 0.5, -0.25, 2.0])          # 1-D: 6 coefs
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    off = np.array([2.0, 3.0])
    got = float(_eval(sol, b, off))
    want = 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 0.5 * 4.0 - 0.25 * 6.0 + 2.0 * 9.0
    assert got == pytest.approx(want)
    # order 0 (single coefficient) must not raise
    assert float(_eval(np.array([7.0]), np.array([1.0]), off)) == 7.0


def test_kr_grid_residual_is_zero_on_a_representable_surface():
    """A linear ramp is in the N=2 span: ``resid`` must be ~0 (was 480 ADU)."""
    yy, xx = np.mgrid[0:24, 0:24]
    ramp = 5.0 + 2.0 * xx + 3.0 * yy
    res = kr_grid(ramp, SteeringConfig(window_radius=2, order=2))
    inner = res["resid"][3:-3, 3:-3]
    assert float(np.max(inner)) < 1e-6, float(np.max(inner))


# ---------------------------------------------------------------- R3: B1 / M2
def test_post_refuses_nan_and_one_nan_cannot_destroy_the_image():
    """Audit B1: one NaN hole used to become a FITS file of zeros."""
    from zephyr.post import apply_post
    from zephyr.types import PostConfig

    img = np.full((24, 24), 5.0)
    img[2, 2] = np.nan
    for mode in ("sushi", "vtv", "sushi+vtv"):
        with pytest.raises(ZephyrError):
            apply_post(img, PostConfig(mode=mode))
    # mode none is a documented no-op and must PRESERVE the NaN state
    out = apply_post(img, PostConfig(mode="none"))
    assert np.isnan(out[2, 2]) and np.isfinite(out[5, 5])
    with pytest.raises(ZephyrError):
        split_bregman_vtv(img[None], np.full((24, 24), 1.0))
    with pytest.raises(ZephyrError):
        sushi_dering_1d(img)


def test_su_shi_ties_leave_the_pixel_alone():
    """Audit M2: an all-equal TV row must give r = 0, not a silent -0.5 px shift.

    On a constant row every candidate shift ties; argmin returns index 0,
    which the old code turned into r = -M and shifted the row by half a pixel.
    """
    const = np.full((16, 32), 42.0)
    out = sushi_dering_1d(const, axis=1, shifts=16, k1=1, k2=3)
    assert np.max(np.abs(out - 42.0)) < 1e-9


# ---------------------------------------------------------------- R3: M4 / S27
def test_tile_invariance_holds_on_the_default_path_with_coverage_blending():
    """Audit M4/T2: the S27 gate must hold with ``steering_infill=True``.

    The old test disabled the coverage blend, and the blend's threshold was a
    band-local median — so the DEFAULT path was tile-dependent (8 pixels,
    max 43.5 ADU). The threshold is now analytic (``_expected_weight``).
    """
    rng = np.random.default_rng(21)
    shape = (37, 41)
    stars = [(10.4, 15.7, 8.0e4), (28.4, 20.3, 6.0e4)]
    frames, shifts = [], []
    for _ in range(5):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        frames.append(star_field(shape, [(x + dx, y + dy, f) for x, y, f in stars],
                                 1.05, 1000.0))
        shifts.append((-dx, -dy))
    # default config: blot off (2 frames? no - 5 frames -> gate on), infill ON
    params = ZephyrConfig(pixfrac=0.45)      # thin coverage -> blend engages
    full = zephyr_stack(frames, shifts, params)
    for tile in (2, 6, 12, 38):
        tiled = zephyr_stack_tiled(frames, shifts, params, tile_rows=tile)
        # NaN is a state: compare the pattern, then the finite pixels (S22)
        assert np.array_equal(np.isnan(tiled.image), np.isnan(full.image)), tile
        ok = np.isfinite(full.image)
        assert np.array_equal(tiled.image[ok], full.image[ok]), tile
        assert np.array_equal(tiled.weight, full.weight), tile


def test_expected_weight_is_scale_invariant():
    """``N f_c p^2`` must not depend on S (drop area x input density cancel)."""
    params = ZephyrConfig()
    e1 = _expected_weight(10, (0.5,), ZephyrConfig(scale=1.0))
    e2 = _expected_weight(10, (0.5,), ZephyrConfig(scale=3.0))
    assert e1[0] == pytest.approx(10 * 0.25)
    assert e1[0] == e2[0]


# ---------------------------------------------------------------- R3: M1 / R4
def test_per_channel_pixfrac_is_applied_not_just_reported():
    """Audit M1: ``res.pixfrac`` must be the drop size that actually ran.

    The old engine reported per-channel values but accumulated with
    ``max(pixfracs)`` — so ``ZPIXFRA`` and ``ZNOISER`` described a run that did
    not happen (R4 measured R understated 9.3 %).
    """
    rng = np.random.default_rng(31)
    shape = (32, 32)
    yy, xx = np.indices(shape)
    lay = np.array([[1, 0], [2, 1]])
    chan = lay[yy % 2, xx % 2]
    frames, shifts = [], []
    for _ in range(12):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        m = np.where(chan == 0, 100.0, np.where(chan == 1, 200.0, 300.0))
        frames.append(m + rng.normal(scale=1.0, size=shape))
        shifts.append((-dx, -dy))
    params = ZephyrConfig(cfa="GRBG", blot_gate=False,
                           frame_norm="none", equalize_cfa=False,
                           self_flat=False)
    res = zephyr_stack(frames, shifts, params)
    # applied == reported
    assert res.stats["pixfrac_used"] == res.pixfrac
    # and R is computed from those exact drops
    for p, r in zip(res.pixfrac, res.noise_correlation_r):
        assert r == pytest.approx(noise_correlation_r(p, params.scale))
    # a manual accumulation with the reported per-channel drops reproduces
    # the delivered G plane bit-for-bit (the applied path IS _accumulate_frame)
    from zephyr.drizzle import _deliver

    img, wht, ncont, _ = _deliver(
        frames, shifts, [np.ones(shape)] * len(frames), params,
        shape[0], shape[1], 3, list(res.pixfrac), None)
    assert np.array_equal(img[1].astype(np.float32), res.image[1])


def test_accumulate_frame_equals_single_call_when_drop_sizes_agree():
    acc1 = np.zeros((3, 8, 8)); accw1 = np.zeros((3, 8, 8)); nc1 = np.zeros((8, 8), np.int32)
    acc2 = np.zeros((3, 8, 8)); accw2 = np.zeros((3, 8, 8)); nc2 = np.zeros((8, 8), np.int32)
    rng = np.random.default_rng(5)
    frame = rng.normal(size=(8, 8))
    w = np.ones((8, 8))
    params = ZephyrConfig(cfa="GRBG", pixfrac=0.7)
    _accumulate_frame(acc1, accw1, nc1, frame, w, params, 0.1, -0.2,
                      (0.7, 0.7, 0.7))
    _accumulate_frame(acc2, accw2, nc2, frame, w, params, 0.1, -0.2,
                      (0.7,) * 3)
    assert np.array_equal(acc1, acc2) and np.array_equal(accw1, accw2)


# ---------------------------------------------------------------- R3: M5 / M6
def test_estimate_shifts_returns_applied_displacement():
    """The one convention end-to-end (gate finding, 2026-11-17).

    ``estimate_shifts`` returns the displacement to APPLY (= minus the
    content displacement), because ``zephyr_stack``/``--shifts`` consume
    applied displacements.  A first version returned the raw content
    displacement and ``--shifts auto`` then warped every frame the WRONG
    way — real stacks smeared by twice the dither (Helix LP 20 frames:
    9 stars vs Siril's 342, fwhm 4.8 vs 3.7).  The parabolic refinement
    must also read the peak column/row (audit M5: an averaged line gave up
    to 0.58 px error against the 0.05-0.1 px contract).
    """
    rng = np.random.default_rng(41)
    shape = (128, 128)
    stars = _place_stars(shape, 12, rng, min_sep=24.0)
    base = star_field(shape, stars, 1.3, 1000.0)
    truth = star_field(shape, [(x + 0.35, y - 0.22, f) for x, y, f in stars], 1.3, 1000.0)
    est = estimate_shifts([base, truth])
    dx, dy = est[1]
    assert abs(dx + 0.35) < 0.1, est[1]      # applied = -content
    assert abs(dy - 0.22) < 0.1, est[1]


def test_auto_shifts_register_the_right_way_through_the_engine():
    """Integration pin of the same contract: feed estimate_shifts output
    straight into zephyr_stack (what cmd_stack does) — the master must land
    the star on frame 0's position, and the wrong-sign stack must be visibly
    worse (so the pin can never pass vacuously)."""
    shape = (80, 80)
    stars = [(40.3, 40.7, 9.0e4)]
    frames = [star_field(shape, [(x + dx, y + dy, f) for x, y, f in stars],
                         1.2, 1000.0)
              for dx, dy in [(0, 0), (0.6, 0.4), (-0.5, 0.7), (0.3, -0.6)]]
    est = estimate_shifts(frames)
    cfg = ZephyrConfig(pixfrac=1.0, blot_gate=False, steering_infill=False,
                       cfa_luminance_guide=False, frame_norm="none",
                       equalize_cfa=False, self_flat=False)
    good = zephyr_stack(frames, est, cfg).image[0]
    bad = zephyr_stack(frames, [(-a, -b) for a, b in est], cfg).image[0]
    w = np.clip(good - 1000.0, 0.0, None)
    yy, xx = np.indices(good.shape)
    cx = float((w * xx).sum() / w.sum())
    cy = float((w * yy).sum() / w.sum())
    assert abs(cx - 40.3) < 0.1 and abs(cy - 40.7) < 0.1, (cx, cy)
    assert good.max() > bad.max() * 1.02, (good.max(), bad.max())


def test_square_drizzle_oracle_agrees_with_the_engine_at_scale_2():
    """Audit M6: the oracle's drop must be p*S in OUTPUT units at scale S."""
    from zephyr.competitors import square_drizzle

    rng = np.random.default_rng(43)
    shape = (24, 24)
    stars = [(12.4, 12.1, 8.0e4)]
    frames, shifts = [], []
    for _ in range(4):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        frames.append(star_field(shape, [(x + dx, y + dy, f) for x, y, f in stars],
                                 1.1, 1000.0))
        shifts.append((-dx, -dy))
    params = ZephyrConfig(scale=2.0, pixfrac=1.0, blot_gate=False,
                          steering_infill=False, cfa_luminance_guide=False,
                          frame_norm="none", equalize_cfa=False,
                          self_flat=False)
    res = zephyr_stack(frames, shifts, params)
    ref, ref_w = square_drizzle(frames, shifts, params)
    ref = ref[0]; ref_w = ref_w[0]
    ok = np.isfinite(ref)
    assert np.array_equal(ok, np.isfinite(res.image[0])), "NaN patterns differ"
    assert np.max(np.abs(res.image[0][ok].astype(np.float64) - ref[ok])) < 2e-3


# ---------------------------------------------------------------- R4: blot physics
def test_blot_noiseless_input_does_not_reject_the_world():
    """R4 finding 6: with sigma_sky -> 0 the old tolerance rejected 8777 pixels
    of a noiseless synthetic. The relative floor (1e-4 of the local signal)
    makes a residual below numerical identity a non-event."""
    frame = np.full((24, 24), 5000.0)
    blot = np.full((24, 24), 5000.0)
    blot[8, 8] = 5000.0 * (1.0 + 5e-5)      # 0.005 % = numerical identity
    blot[4, 4] = 5000.0 + 3000.0            # a real event
    vals, w, tally = blot_gate(frame, blot, ZephyrConfig(), sky_sigma=1e-12)
    assert w[8, 8] == 1.0
    assert w[4, 4] == 0.0
    assert RELATIVE_TOLERANCE_FLOOR == 1e-4


def test_blot_units_typo_is_rejected():
    from zephyr.blot import blot_reference

    with pytest.raises(ZephyrError):
        blot_reference(np.full((8, 8), 3.0), 0.1, 0.1, scale=2.0, units="Counts")
    with pytest.raises(ZephyrError):
        blot_reference(np.full((8, 8), 3.0), 0.1, 0.1, scale=2.0, units="cps2")


# ---------------------------------------------------------------- R3: I/O + config
def test_write_master_preserves_nan_as_a_state_and_refuses_uint16_with_nan(tmp_path):
    """Audit N11/B1-writer: NaN must survive a float32 master; bitpix=16 must
    refuse rather than conflate NaN/+inf/negatives into 0."""
    from zephyr.types import ZephyrResult

    img = np.full((1, 16, 16), 7.0, np.float32)
    img[0, 3, 3] = np.nan
    res = ZephyrResult(image=img, weight=np.ones_like(img),
                       ncont=np.ones((16, 16), np.int32),
                       pixfrac=(1.0,), noise_correlation_r=(1.5,),
                       dither_entropy=0.5, n_clamped=0, n_rejected=0, stats={})
    out = tmp_path / "m.fits"
    write_master(out, img, weight=res.weight, params=ZephyrConfig(), res=res,
                 headers=[{}], shifts=[(0.0, 0.0)], elapsed_s=0.0, bitpix=32)
    from astropy.io import fits

    with fits.open(out) as hdul:
        back = np.asarray(hdul[0].data, dtype=np.float64)
    assert np.isnan(back[0, 3, 3])
    assert back[0, 5, 5] == 7.0
    with pytest.raises(ZephyrError):
        write_master(tmp_path / "m16.fits", img, weight=res.weight,
                     params=ZephyrConfig(), res=res, headers=[{}],
                     shifts=[(0.0, 0.0)], elapsed_s=0.0, bitpix=16)


def test_config_surfaces_that_used_to_be_silent():
    # N5 was "backend=\"numba\" silently ran numpy"; the twin now EXISTS
    # (card 04 §9) so the surface moved: unknown backends raise, and numba
    # with the toolchain missing raises/refuses loudly (parity tests).
    WarpConfig(backend="numba")                # valid since the twin passed its gate
    WarpConfig(backend="numpy")                # the parity anchor stays
    with pytest.raises(ZephyrError):
        WarpConfig(border="zero")              # N4: accepted-and-ignored before
    with pytest.raises(ZephyrError):
        WarpConfig(weights="sinc")             # new knob validated
    with pytest.raises(ZephyrError):
        ZephyrConfig(gamma_shot=-5.0)          # N15
    with pytest.raises(ZephyrError):
        zephyr_stack([np.zeros((8, 8))], [(float("nan"), 0.0)], ZephyrConfig())


def test_competitor_refuses_loudly_without_cv2(monkeypatch):
    """T1: the no-cv2 guard must RUN even on machines that have cv2.

    The old guard lived in a module skipped wholesale by importorskip — it
    could never execute anywhere (S23 lesson: a skipped guard is no guard).
    """
    monkeypatch.setattr(competitors, "_CV2", False)
    with pytest.raises(ZephyrError):
        competitors.lanczos4_warp(np.zeros((8, 8)), 0.1, 0.1)
    with pytest.raises(ZephyrError):
        competitors.siril_clamped_lanczos4(np.zeros((8, 8)), 0.1, 0.1)
    monkeypatch.setattr(competitors, "_CV2", True)


# ------------------------------------------------- item-1 contracts (17-11 b)
def test_phot_aperture_correction_measures_the_broadening():
    """The card-promised aperture correction (§1.4/§11) now EXISTS and
    measures what it names: a drizzle master of dithered frames closes ~1.5 %
    less flux at r = 3 px for fwhm 2.6 (R4's regime, same sign), the answer is
    ~1 far out, and it is INDEPENDENT of the units convention (the fraction
    form kills the S^2 factor a mixed-convention first version invented:
    C(S=2) came out 4.03 instead of ~1.0)."""
    from zephyr.psf_qa import phot_aperture_correction as C

    c1 = C(2.6, 3.0, 1.0, 0.8)
    assert 1.005 < c1 < 1.06, c1
    assert abs(C(2.6, 12.0, 1.0, 0.8) - 1.0) < 5e-3
    c2 = C(5.2, 6.0, 2.0, 0.8)          # same physical radius at S = 2
    assert 1.002 < c2 < 1.06, c2
    assert abs(C(5.2, 12.0, 2.0, 0.8) - 1.0) < 5e-3
    with pytest.raises(ZephyrError):
        C(0.0, 3.0)
    with pytest.raises(ZephyrError):
        C(2.6, 3.0, scale=0.5)
    with pytest.raises(ZephyrError):
        C(2.6, 3.0, pixfrac=1.5)
    with pytest.raises(ZephyrError):
        C(2.6, 3.0, beta=0.5)
    with pytest.raises(ZephyrError):
        C(2.6, 3.0, phases=())


def test_pixel_flux_convention_is_pinned_not_accidental():
    """`units` docstring (types.py): "counts" = flux per output pixel
    (values / S^2), "cps" = surface brightness (values preserved).

    A constant field must land exactly on each convention at every scale —
    this is what test parity between engine and oracle could NOT see (both
    shared one convention) and what phot_aperture_correction's first version
    tripped over.  If either number moves, every S>1 flux claim moves with it.
    """
    f = np.full((21, 21), 7.0)
    for units, expect in (("counts", 7.0 / 4.0), ("cps", 7.0)):
        cfg = ZephyrConfig(scale=2.0, pixfrac=0.8, units=units, blot_gate=False,
                           steering_infill=False, cfa_luminance_guide=False)
        m = zephyr_stack([f, f], [(0.0, 0.0), (0.3, 0.2)], cfg).image[0]
        inner = m[8:34, 8:34]
        assert np.allclose(inner, expect, rtol=0, atol=1e-9), (units, inner[0, 0])
    # and at S=1 the two conventions coincide
    cfg1 = ZephyrConfig(scale=1.0, units="counts", blot_gate=False,
                        steering_infill=False, cfa_luminance_guide=False)
    m1 = zephyr_stack([f], [(0.0, 0.0)], cfg1).image[0]
    assert np.allclose(m1[4:17, 4:17], 7.0, rtol=0, atol=1e-9)


def test_gamma_shot_from_headers():
    """R4: gamma = 1/gain [1/ADU]. Missing -> None (documented read-noise-only
    model); garbage or mixed cameras -> raise, never silently pick one."""
    from zephyr.fits import gamma_shot_from_headers

    assert gamma_shot_from_headers([{"GAIN": 2.0}]) == pytest.approx(0.5)
    assert gamma_shot_from_headers([{"EGAIN": 4.0}, {"GAIN": 4.0}]) == pytest.approx(0.25)
    assert gamma_shot_from_headers([{"GAIN": None}, {}]) is None
    for bad in ({"GAIN": 0.0}, {"GAIN": -1.5}, {"GAIN": "fast"}):
        with pytest.raises(ZephyrError):
            gamma_shot_from_headers([bad])
    with pytest.raises(ZephyrError):
        gamma_shot_from_headers([{"GAIN": 1.5}, {"GAIN": 2.5}])


# ------------------------- frame_norm + grey_field_equalize (gate-fix round 2)
def test_frame_normalize_kills_sky_drift_and_keeps_the_reference():
    """Siril's `-norm=addscale` class (measured: our defaults vs its defaults
    differed by a normalization class — per-frame sky drifts +-20 ADU on real
    LP data).  Frame 0 is the reference for BOTH sky and transparency."""
    from zephyr.drizzle import frame_normalize

    rng = np.random.default_rng(11)
    base = rng.normal(scale=2.0, size=(64, 64))
    frames = [base + 1000.0 + 37.0, 0.5 * base + 1000.0 - 21.0, base + 1000.0 + 5.0]
    normed, offsets, scales, _ref = frame_normalize(frames, "addscale")
    skies = [float(np.median(f)) for f in normed]
    assert max(skies) - min(skies) < 1e-6, skies
    assert offsets[0] == 0.0 and offsets[1] == pytest.approx(58.0, abs=0.5)
    assert scales[0] == 1.0 and scales[1] > 1.5   # dimmer scene scaled up ~2x
    # offset-only keeps scales at 1
    _, offs2, sc2, ref2 = frame_normalize(frames, "offset")
    assert sc2 == [1.0, 1.0, 1.0] and offs2[1] == pytest.approx(58.0, abs=0.5)
    # none is a documented no-op
    out3, offs3, sc3, ref3 = frame_normalize(frames, "none")
    assert offs3 == [0.0, 0.0, 0.0] and out3[1] is frames[1]
    # flat scenes (zero scene level) must not divide by zero
    flat = [np.full((8, 8), 5.0), np.full((8, 8), 6.0)]
    _, _, sc4, _r4 = frame_normalize(flat, "addscale")
    assert sc4 == [1.0, 1.0]
    with pytest.raises(ZephyrError):
        frame_normalize(frames, "ikss")


def test_grey_field_equalize_recovers_known_gains():
    """card 54 class: the master's channel cast must be measurable and
    removable.  Equal channels pass through BIT-identical (gains exactly 1)."""
    from zephyr.drizzle import grey_field_equalize

    rng = np.random.default_rng(12)
    scene = 1200.0 + rng.normal(scale=3.0, size=(3, 96, 96))
    cast = scene * np.array([0.979, 1.0, 1.007])[:, None, None]
    fixed, gains = grey_field_equalize(cast)
    assert max(gains) - min(gains) > 0.01      # the cast was found
    skies = [float(np.median(fixed[c])) for c in range(3)]
    assert max(skies) - min(skies) < 1.0, (skies, gains)
    # exactly-equal channels -> gains exactly 1 and BIT-identical output
    tri = np.stack([scene[0]] * 3)
    same, gains2 = grey_field_equalize(tri)
    assert gains2 == (1.0, 1.0, 1.0)
    assert np.array_equal(same, tri)
    # noisy-but-neutral input -> gains within noise of 1
    _, gains3 = grey_field_equalize(scene)
    assert max(abs(g - 1.0) for g in gains3) < 1e-3, gains3
    with pytest.raises(ZephyrError):
        grey_field_equalize(np.full((2, 8, 8), 1.0))
    with pytest.raises(ZephyrError):
        grey_field_equalize(np.zeros((3, 8, 8)))


def test_frame_norm_and_equalize_are_tile_invariant():
    """The S27 gate must hold WITH the new default stages on: both normalize
    and equalize compute from whole frames / the whole master, so banding
    cannot move a value."""
    rng = np.random.default_rng(13)
    shape = (38, 42)
    stars = [(10.4, 15.7, 8.0e4), (28.4, 20.3, 6.0e4)]
    yy, xx = np.indices(shape)
    lay = np.array([[1, 0], [2, 1]])
    chan = lay[yy % 2, xx % 2]
    frames, shifts = [], []
    for k in range(5):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        m = np.where(chan == 0, 100.0, np.where(chan == 1, 200.0, 300.0))
        frames.append(m + rng.normal(scale=1.0, size=shape) + 7.0 * k)  # drift!
        shifts.append((-dx, -dy))
    params = ZephyrConfig(cfa="GRBG")          # defaults: addscale + equalize ON
    full = zephyr_stack(frames, shifts, params)
    for tile in (2, 6, 12, 38):
        tiled = zephyr_stack_tiled(frames, shifts, params, tile_rows=tile)
        # NaN is a state: compare the pattern, then the finite pixels (S22)
        assert np.array_equal(np.isnan(tiled.image), np.isnan(full.image)), tile
        ok = np.isfinite(full.image)
        assert np.array_equal(tiled.image[ok], full.image[ok]), tile
        assert np.array_equal(tiled.weight, full.weight), tile
    assert full.stats["frame_norm"] == "addscale"
    assert full.stats["eq_gains"] != (1.0, 1.0, 1.0)  # the class cast is removed


def test_plane_normalization_kills_the_gradient_imprint():
    """The imprint cure (round 3/4): heterogeneous drizzle coverage x a
    DRIFTING sky stacked to 2.3x the raw gradient on real data.  After
    normalization every frame carries frame 0's sky field, so the master must
    too no matter how the coverage weights vary."""
    from zephyr.drizzle import frame_normalize

    rng = np.random.default_rng(17)
    shape = (64, 64)
    yy, xx = np.indices(shape)
    star = 9.0e4 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2 * 1.4 ** 2))
    frames, shifts = [], []
    for k in range(8):
        dx, dy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        sky = (1000.0 + 13.0 * k
               + (0.4 + 0.06 * k) * xx + (0.25 + 0.03 * k) * yy)  # plane drift!
        frames.append(sky + star + rng.normal(scale=1.5, size=shape))
        shifts.append((-dx, -dy))

    def border_grad(img):
        return float(np.median(img[:, -6:]) - np.median(img[:, :6]))

    normed, _, _, ref_field = frame_normalize(frames, "addscale")
    raw_grads = [border_grad(f) for f in frames]
    norm_grads = [border_grad(f) for f in normed]
    # contract: the spread ACROSS frames collapses (the drift leaves); the
    # absolute residual is tile-median noise and scales with the scene term
    raw_spread = max(raw_grads) - min(raw_grads)
    norm_spread = max(norm_grads) - min(norm_grads)
    assert norm_spread < 0.4 * raw_spread, (norm_spread, raw_spread)

    res = zephyr_stack(frames, shifts,
                       ZephyrConfig(frame_norm="addscale", equalize_cfa=False,
                                    self_flat=False))
    g_master = border_grad(res.image[0])
    g_unnorm = float(np.mean(raw_grads))
    # master-space add-back: the master carries the REFERENCE's own field
    # (raw frame 0), not the dither-smeared mix
    assert abs(g_master - raw_grads[0]) < abs(g_unnorm - raw_grads[0]),         (g_master, raw_grads[0], g_unnorm)
    assert ref_field is not None


def test_self_flat_divides_out_a_known_vignette():
    """Flat-from-lights (research card 8.4 method 1): a MULTIPLICATIVE
    detector-fixed field must leave the master even though no additive sky
    model can touch it.  Frames carry a radial vignette + sky drift + dither;
    with self_flat on, the master's corner/centre ratio goes to ~1."""
    rng = np.random.default_rng(23)
    shape = (96, 96)
    yy, xx = np.indices(shape)
    r2 = ((xx - 48.0) ** 2 + (yy - 48.0) ** 2) / (2 * 40.0 ** 2)
    vignette = 1.0 - 0.05 * r2                     # 5 % detector-fixed falloff
    # the star sits AWAY from every measurement window: at (48, 48) its wings
    # (amp 9e4) lifted the centre-window median to 2138 and masked the
    # vignette entirely (measured) — a test-scenario bug, not an engine one
    star = 9.0e4 * np.exp(-((xx - 24.0) ** 2 + (yy - 24.0) ** 2) / (2 * 1.5 ** 2))
    frames, shifts = [], []
    for k in range(10):
        dx, dy = rng.uniform(-12, 12), rng.uniform(-12, 12)  # real dither
        scene = star + 1200.0 + 3.0 * k
        frames.append(np.roll(np.roll(scene, int(dy), 0), int(dx), 1) * vignette
                      + rng.normal(scale=2.0, size=shape))
        shifts.append((-dx, -dy))

    def corner_ratio(img):
        c = float(np.nanmedian(img[60:72, 42:54]))     # sky, away from the star
        e = float(np.nanmedian([np.nanmedian(img[40:52, 6:18]),
                                np.nanmedian(img[40:52, -18:-6]),
                                np.nanmedian(img[-18:-6, 42:54])]))
        return e / c

    on = zephyr_stack(frames, shifts,
                      ZephyrConfig(self_flat=True, frame_norm="none",
                                   equalize_cfa=False))
    off = zephyr_stack(frames, shifts,
                       ZephyrConfig(self_flat=False, frame_norm="none",
                                    equalize_cfa=False))
    r_on = corner_ratio(on.image[0])
    r_off = corner_ratio(off.image[0])
    assert r_on > 0.99, r_on             # vignette gone
    assert r_on > r_off + 0.008, (r_on, r_off)   # and it really was there
    assert on.stats["self_flat_amp"] > 0.02


# ------------------------- sky_tilt: absolute tilt + SE (metric replacement)
def test_sky_tilt_recovers_a_known_ramp_and_reports_se():
    """bg_gradient_pct replacement (user directive 2026-11-18): an absolute
    tilt in ADU and % of sky WITH a bootstrap standard error — a metric
    without an SE cannot decide close calls, and a ratio alone hides that
    both engines carry the data's own sky tilt."""
    from zephyr.psf_qa import sky_tilt

    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:256, 0:256]
    img = 1200.0 + 0.003 * (xx - 128) + rng.normal(scale=2.0, size=(256, 256))
    t = sky_tilt(img)
    assert abs(t.tilt_adu - 0.720) < 0.06, t      # 15 tile-steps * 0.048 ADU
    assert t.tilt_pct == pytest.approx(100.0 * t.tilt_adu / t.sky)
    assert 0.0 < t.se_adu < 0.1, t.se_adu
    assert t.n_tiles > 100
    # a symmetric nebula has NO tilt: the SE must say so
    img2 = (1200.0 + 300.0 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2)
                                    / (2 * 40.0 ** 2))
            + rng.normal(scale=2.0, size=(256, 256)))
    t2 = sky_tilt(img2)
    assert t2.tilt_adu < 2.0 * t2.se_adu, t2      # not significant
    with pytest.raises(ZephyrError):
        sky_tilt(np.zeros(4))            # not a plane
    with pytest.raises(ZephyrError):
        sky_tilt(np.full((2, 2), 1.0))   # too few tiles
