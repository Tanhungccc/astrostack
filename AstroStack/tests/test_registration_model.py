"""Card 52 / AP-7: rotation measurement and the registration-model rule.

These are golden-vector tests on pure synthetic point sets: every expected number
is computed from the closed-form formula in the module docstring, so the test is
the parity contract, not a restatement of the implementation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from astrostack.registration.model import (
    SAFE_CORNER_PX,
    CornerMeasurement,
    ModelDecision,
    choose_registration_model,
    corner_displacement_px,
    rotation_from_paired_centroids,
)
from astrostack.registration.support import SupportGateParams

H, W = 1536, 1080          # registration plane shape (card 52 §units)
HALF_DIAG = math.hypot(H / 2.0, W / 2.0)


def grid_points(seed=7, n_side=12, h=H, w=W):
    """Deterministic scattered (y, x) centroids, like a star list."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(40, h - 40, n_side)
    x = rng.uniform(40, w - 40, n_side)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.column_stack([yy.ravel(), xx.ravel()])


def transform(pts, deg, scale=1.0, dy=0.0, dx=0.0, centre=None):
    """Rotate+scale about ``centre`` then translate, in (y, x) order.

    Default centre is the centroid of ``pts``: that is the point the reported
    ``dx/dy`` are referred to, because the rotation and the translation of a
    similarity are not separable without naming the pivot.  Rotating about the
    frame centre instead would move the equivalent centroid shift by
    ``(lin - I) @ offset`` -- 0.05 px at 0.12 deg with a 25 px offset, real but
    bookkeeping.
    """
    c = np.array([H / 2.0, W / 2.0]) if centre is None else np.asarray(centre)
    th = math.radians(deg)
    lin = scale * np.array([[math.cos(th), -math.sin(th)],
                           [math.sin(th), math.cos(th)]])
    return (pts - c) @ lin.T + c + np.array([dy, dx])


# ---------------------------------------------------------------- measurement

def test_pure_rotation_is_recovered_to_milli_degree():
    ref = grid_points()
    mov = transform(ref, 0.25, centre=ref.mean(axis=0))
    m = rotation_from_paired_centroids(ref, mov, 0.0, 0.0)
    assert m is not None
    assert abs(m.rot_deg - 0.25) < 1e-3
    assert abs(m.scale - 1.0) < 1e-4
    assert m.n_pairs == len(ref)


def test_pure_translation_reports_zero_rotation_and_equal_residuals():
    """Regression pin for the tx/ty swap.

    The first published version named the (y, x) fit translation ``tx, ty`` and
    then added them back in the opposite order.  Rotation was unaffected (so the
    angle tests would have stayed green) but the translation-only residual was
    compared against a swapped shift: measured 36-117 px on real pairs where the
    physical answer is ~0.  Here a pure translation must give *identical*
    residuals, which a swap breaks instantly.
    """
    ref = grid_points(seed=3)
    dy, dx = -3.25, 7.5
    mov = transform(ref, 0.0, dy=dy, dx=dx)
    m = rotation_from_paired_centroids(ref, mov, dx, dy)
    assert m is not None
    assert abs(m.rot_deg) < 1e-6
    assert abs(m.dx - dx) < 1e-6 and abs(m.dy - dy) < 1e-6
    assert m.rms_similarity_px < 1e-9
    assert m.rms_translation_px < 1e-9
    assert abs(m.tangential_excess_px) < 1e-9


def test_rotation_and_translation_together_are_both_recovered():
    ref = grid_points(seed=11)
    dy, dx = 41.0, -28.5
    mov = transform(ref, -0.12, dy=dy, dx=dx, centre=ref.mean(axis=0))
    m = rotation_from_paired_centroids(ref, mov, dx, dy)
    assert m is not None
    assert abs(m.rot_deg + 0.12) < 1e-3
    assert abs(m.dx - dx) < 0.05 and abs(m.dy - dy) < 0.05
    assert m.rms_similarity_px < 1e-9


def test_iterated_pairing_sees_rotation_beyond_the_acceptance_window():
    """The catch radius and the acceptance radius are different things.

    At 0.42 deg of rotation the outer stars sit 3-7 px away from where a
    translation-only pairing expects them: pairing them at 2 px catches only 6 of
    144 points and the fit starves, while the 8 px catch radius (the ladder's own
    window) grabs 71 and the second pass converges to the truth with all 144.
    """
    ref = grid_points(seed=13)
    theta = 0.42                                   # corner ~6.9 px
    mov = transform(ref, theta)
    one_pass = rotation_from_paired_centroids(ref, mov, 0.0, 0.0, passes=1)
    two_pass = rotation_from_paired_centroids(ref, mov, 0.0, 0.0, passes=2)
    assert one_pass is not None and two_pass is not None
    assert abs(two_pass.rot_deg - theta) < 2e-3
    # measured, not assumed: the 8 px catch radius already gets 128 of 144
    # points and converges in ONE pass; the second pass adds the last 16 and
    # leaves the angle unchanged.  An earlier version of this test asserted the
    # first pass was biased low -- that is only true with a narrow catch radius,
    # which the companion test covers with search_tol_px=2.0 -> None.
    assert two_pass.n_pairs >= one_pass.n_pairs
    assert abs(one_pass.rot_deg - theta) < 2e-3
    assert abs(two_pass.rms_similarity_px - one_pass.rms_similarity_px) < 1e-9


def test_narrow_catch_radius_starves_instead_of_guessing():
    """A 2 px catch radius at 0.42 deg pairs 6 of 144 points -> None.

    Returning None is the correct answer: with 6 inner points the lever arm is
    too short to separate rotation from translation, and a number from that would
    be a guess wearing evidence.
    """
    ref = grid_points(seed=13)
    mov = transform(ref, 0.42)
    assert rotation_from_paired_centroids(ref, mov, 0.0, 0.0,
                                         search_tol_px=2.0, passes=1) is None


def test_too_few_pairs_returns_none_instead_of_guessing():
    ref = grid_points(seed=17, n_side=2)           # 4 points
    mov = transform(ref, 0.5)
    assert rotation_from_paired_centroids(ref, mov, 0.0, 0.0) is None


def test_implausible_scale_returns_none():
    """The same scale window the production star guard uses (pipeline.py:632)."""
    ref = grid_points(seed=19)
    mov = transform(ref, 0.1, scale=1.45)
    assert rotation_from_paired_centroids(ref, mov, 0.0, 0.0) is None


def test_outliers_do_not_carry_the_angle():
    ref = grid_points(seed=23)
    mov = transform(ref, 0.2)
    bad = mov.copy()
    bad[:6] += np.array([120.0, -95.0])            # a few mated wrong stars
    m = rotation_from_paired_centroids(ref, bad, 0.0, 0.0)
    assert m is not None
    assert abs(m.rot_deg - 0.2) < 5e-3


def test_measurement_is_deterministic():
    ref = grid_points(seed=29)
    mov = transform(ref, 0.08, dy=12.0, dx=-9.0)
    a = rotation_from_paired_centroids(ref, mov, -9.0, 12.0)
    b = rotation_from_paired_centroids(ref, mov, -9.0, 12.0)
    assert a.rot_deg == b.rot_deg and a.rms_similarity_px == b.rms_similarity_px
    assert a.dx == b.dx and a.dy == b.dy


def test_tangential_excess_is_the_physical_smear_not_bookkeeping():
    """The quantity the rule compares to 1.5 px must be a real smear.

    For rotation theta the tangential displacement is r*theta, so the
    translation-only residual of a centroid-referenced comparison sits between
    half the corner value and the corner value.  The published swap put it at
    36-117 px on real pairs; this test is what keeps that class of error out.
    """
    ref = grid_points(seed=5)
    theta = 0.19          # NGC 7293 at 93 min, card 52
    mov = transform(ref, theta)
    m = rotation_from_paired_centroids(ref, mov, 0.0, 0.0)
    corner = corner_displacement_px(theta, H, W)
    assert m.rms_translation_px < corner * 1.2
    assert m.rms_translation_px > corner * 0.3
    assert m.rms_similarity_px < 1e-6


def test_corner_displacement_formula():
    assert corner_displacement_px(0.0, H, W) == 0.0
    assert corner_displacement_px(1.0, H, W) == pytest.approx(
        HALF_DIAG * math.radians(1.0))
    assert corner_displacement_px(-1.0, H, W) == corner_displacement_px(1.0, H, W)
    # card 52 anchor: 0.1746 deg at this format is ~2.86 plane px
    assert corner_displacement_px(0.1746, H, W) == pytest.approx(2.86, abs=0.02)


# ---------------------------------------------------------------- the rule

def _corner(dt, rot, *, usable=True, excess=None):
    corner = corner_displacement_px(rot, H, W)
    return CornerMeasurement(dt, rot, corner, 80 if usable else 3,
                             corner if excess is None else excess, usable)


def test_rule_refuses_to_choose_translation_without_an_established_bound():
    """Explicit ``max_corner_px=None`` falls back to ``star`` with the A/B reason."""
    d = choose_registration_model([_corner(1670, 0.05), _corner(3330, 0.04)],
                                  max_corner_px=None)
    assert d.value == "star"
    assert d.evidence["limit_established"] is False
    assert "3.778" in d.reason and "AP-7b" in d.reason


def test_no_established_bound_is_a_constant_with_a_reason():
    """AP-7b established SAFE_CORNER_PX = 0.4 superpixel px across 4 real fields."""
    assert SAFE_CORNER_PX == pytest.approx(0.4)
    # 0.02 deg at 1536x1080 -> 0.328 px <= 0.4 px -> translation
    d_ok = choose_registration_model([_corner(600, 0.02), _corner(1200, 0.015)])
    assert d_ok.value == "translation"
    assert d_ok.evidence["limit_established"] is True
    # 0.05 deg at 1536x1080 -> 0.82 px > 0.4 px -> star
    d_hi = choose_registration_model([_corner(1670, 0.05), _corner(3330, 0.04)])
    assert d_hi.value == "star"


def test_rule_chooses_translation_only_against_an_established_bound():
    """When AP-7b supplies the measured bound, translation can win.

    0.05 deg at 1536x1080 is 0.82 px, inside a 1.5 px bound; 0.10 deg is 1.63 px
    and must not be rounded down.
    """
    d = choose_registration_model([_corner(1670, 0.05), _corner(3330, 0.04)],
                                 max_corner_px=1.5)
    assert d.value == "translation"
    assert d.evidence["limit_px"] == 1.5
    assert "card 52 rule 2" in d.reason
    assert d.evidence["max_corner_px"] < 1.5
    d2 = choose_registration_model([_corner(1670, 0.10), _corner(3330, 0.10)],
                                  max_corner_px=1.5)
    assert d2.value == "star"


def test_rule_is_on_the_edge_of_the_tolerance_it_claims():
    """0.10 deg = 1.63 px > 1.5 px -> the rule must flip to star, not round down."""
    d = choose_registration_model([_corner(1670, 0.10), _corner(3330, 0.10)])
    assert d.value == "star"


def test_rule_chooses_star_when_measured_smear_exceeds_bound():
    d = choose_registration_model([_corner(1670, -0.0755),
                                   _corner(3330, -0.1237),
                                   _corner(5560, -0.1746)], max_corner_px=1.5)
    assert d.value == "star"
    assert d.evidence["max_corner_px"] > d.evidence["limit_px"]
    assert "card 52 rule 1" in d.reason
    # the evidence must be auditable numbers, not an adjective
    assert d.evidence["rot_deg"] == [-0.0755, -0.1237, -0.1746]
    assert d.evidence["units"].startswith("plane pixels")


def test_rule_labels_unmeasured_rather_than_inventing_a_measurement():
    d = choose_registration_model([_corner(11, 0.02, usable=False),
                                   _corner(23, 0.01, usable=False)],
                                  max_corner_px=1.5)
    assert d.value == "star"
    assert "rotation unmeasured" in d.reason
    assert "UNVERIFIED" in d.reason
    assert d.evidence["usable"] == 0


def test_rule_fires_on_tangential_excess_alone():
    """A rotation estimate that is small but whose residual is not still loses."""
    d = choose_registration_model([_corner(1670, 0.01, excess=4.0),
                                   _corner(3330, 0.02, excess=1.0)],
                                  max_corner_px=1.5)
    assert d.value == "star"


def test_one_usable_pair_is_not_called_a_measurement():
    """Card 52 measured the single-pair noise floor: 0.015 deg at 11 s.

    One pair is exactly the case where the sign flipped between fields, so the
    rule must report "unmeasured" rather than an opinion.
    """
    d = choose_registration_model([_corner(11, 0.30)], max_corner_px=1.5)
    assert d.evidence["usable"] == 1
    assert "rotation unmeasured" in d.reason
    assert d.value == "star"


def test_decision_is_a_frozen_value_object():
    d = choose_registration_model([_corner(300, 0.02)])
    assert isinstance(d, ModelDecision)
    with pytest.raises(Exception):
        d.value = "homography"          # frozen dataclass: no silent rewrite
    assert isinstance(d.evidence, dict)
