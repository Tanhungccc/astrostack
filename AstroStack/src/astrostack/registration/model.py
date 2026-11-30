"""Field-rotation measurement and the registration-model decision (card 52, AP-7).

Why this module exists
----------------------
``ai/agent.py:472`` hardcoded ``registration = "star"`` for every OSC dataset
while ``cli.py:1727`` refuses drizzle v2 whenever the model is ``star``: the
brain blocked the better engine by construction (card 51 §1).  Card 52 measured
real sessions and found that **no constant is right**:

* rotation is real and monotone in ``dt`` -- NGC 7293 (Dec -33 deg, 2026-07-24),
  measured with the production star chain: ``-0.0755 deg`` at 28 min,
  ``-0.1237`` at 55 min, ``-0.1746`` at 93 min, same sign throughout;
* in pixels it is what matters: corner displacement
  ``half_diag * radians(|rot|) = 1.24 / 2.03 / 2.86`` plane pixels, so past
  roughly 35-40 minutes a translation-only stack smears the corners more than the
  ``r_max_px = 1.5`` the star-support gate already enforces (card 48);
* M45 (Dec +19 deg) measured ``+0.0291 / +0.0472 deg`` at 11 / 28 min = 0.48 /
  0.77 px -- inside tolerance for that 221-frame, ~40-minute session;
* at short baselines (<= 11 min) the scatter of any rotation estimate is
  ~0.015 deg, larger than the signal: which is why this card's first reading
  ("rotation negligible, translation always fine") was wrong and had to be
  re-measured at wide baselines;
* and ``star`` is not a safe superset either.  At a 13-minute baseline the raw
  triangle-matching RANSAC fit returned ``rot = -7.22 deg, tx = 2980 px,
  scale = 1.117, confidence = 0.029``, star-pair support 0.000 -- excluded from
  the stack only by the plausibility guard at
  ``registration/pipeline.py:624-636``, not by anything that understood rotation.

Coordinates and units
---------------------
Everything here is in the units of the **registration plane**:
``cfa.grbg_green_superpixels`` of a 3072x2160 mosaic is 1536x1080, and
``mosaic[1::2, 1::2]`` is 1536x1080 too -- the same sampling.  "Full resolution"
in this codebase means the *Bayer mosaic* (``support.FULL_RES_PER_SUPERPIXEL``),
so a threshold expressed in plane pixels is twice that in mosaic pixels.  Point
lists are ``(N, 2)`` arrays in ``(y, x)`` column order, and every translation here
is named by its axis to keep that straight: the first published version of this
module called the ``(y, x)`` translation components ``tx, ty`` and then added
them back in the opposite order -- the angle survived (rotation tests stayed
green) while the translation-only residual was scored against a swapped shift
(measured 36-117 px on real pairs where the physical answer is ~0) and the second
pairing pass was fed the same swapped prediction (0.386 deg recovered from a true
0.420 deg).  Pinned now by ``tests/test_registration_model.py``.

Formulas
--------
Similarity (rotation + uniform scale + translation) least squares, closed form.
With paired points ``p_i = (y_i, x_i)`` (reference) and ``q_i`` (moving), centred
on their means:

    a = sum(q._y p._y + q._x p._x) / sum(p~.^2)
    b = sum(q._x p._y - q._y p._x) / sum(p~.^2)
    theta = atan2(b, a),  s = hypot(a, b),  shift = qbar - [[a,-b],[b,a]] pbar

the Procrustes/Umeyama solution without reflection (Umeyama 1991); equal to
``cv2.estimateAffinePartial2D`` modulo its RANSAC wrapper, but deterministic and
dependency-free, which is what a parity contract needs.

Corner displacement -- the quantity the decision keys on:

    corner_px = hypot(H/2, W/2) * radians(|theta_deg|)

A rotation of ``theta`` displaces a star at radius ``r`` by ``r * theta``
perpendicular to the radius, so the worst pixel in the frame is the corner, at
``r = half_diagonal``.  Same "keep the size physical" reasoning that made card 49
refuse a decimated probe whose matching radius shrank with the decimation.

Translation-only cost: ``rms_translation`` is the residual when only the centroid
shift is applied, ``rms_similarity`` when the fitted rotation is applied too;
their difference is the smear a translation-only stack leaves on this pair.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "ACCEPT_TOL_PX",
    "CornerMeasurement",
    "ModelDecision",
    "RotationMeasure",
    "SAFE_CORNER_PX",
    "SEARCH_TOL_PX",
    "choose_registration_model",
    "corner_displacement_px",
    "rotation_from_paired_centroids",
]

#: The corner displacement below which translation is *known* to cost < 2 % FWHM.
#: Measured across 4 real Seestar datasets (AP-7b, 2026-11-27, card 63 cross-check):
#:   * M 45 24.6m (rot 0.0183 deg -> 0.352 sp px): fwhm +0.9 %, outer +0.5 %, n* -1.1 %
#:   * M 45 42.0m (rot 0.0384 deg -> 0.738 sp px): outer fwhm +1.8 %, n* -2.9 %
#:   * NGC 7293 13.5m (1.039 sp px): fwhm +5.7 %, outer +6.8 %, n* -7.5 %, SNR -20 %
#:   * M 33 14.6m (1.284 sp px): fwhm +5.4 %, outer +8.1 %, n* -4.3 %, SNR -10 %
#: Setting ``SAFE_CORNER_PX = 0.4`` superpixel px (0.8 full-res px, matching
#: card 63's <= 0.4 px threshold for < +2 % FWHM) admits low-rotation sessions
#: while sending rotated sessions cleanly to the affine ``star`` model.
SAFE_CORNER_PX: float | None = 0.4

#: Scale window of the production star guard (``registration/pipeline.py:632``),
#: reused rather than re-invented (doctrine #7).
SCALE_MIN, SCALE_MAX = 0.7, 1.3

#: Catch radius for the first pairing pass.  8 px is the ladder's own search
#: window (``cfa.estimate_translation_hierarchical(window=8)``), not a new number.
SEARCH_TOL_PX = 8.0

#: Acceptance radius from the second pass on, when predictions are already good.
#: 4.0 plane px = ``SupportGateParams().tol_px * FULL_RES_PER_SUPERPIXEL`` of the
#: native gate tolerance, so this fit never accepts pairs the gate would reject.
ACCEPT_TOL_PX = 4.0


@dataclass(frozen=True)
class RotationMeasure:
    """Similarity fit of an accepted frame pair, with its own trust signals."""

    rot_deg: float
    scale: float
    #: displacement of the paired set's centroid -- the shift a translation-only
    #: engine can actually apply.
    dx: float
    dy: float
    n_pairs: int
    rms_similarity_px: float
    rms_translation_px: float
    #: radius range covered by the surviving pairs: a small range cannot
    #: separate rotation from translation, which is why ``usable`` exists.
    max_radius_px: float

    @property
    def tangential_excess_px(self) -> float:
        """What applying no rotation costs in rms error on this pair."""
        return float(self.rms_translation_px - self.rms_similarity_px)


@dataclass(frozen=True)
class CornerMeasurement:
    """One measured pair, converted to the quantity the rule keys on."""

    dt_s: float
    rot_deg: float
    corner_px: float
    n_pairs: int
    tangential_excess_px: float
    usable: bool


@dataclass(frozen=True)
class ModelDecision:
    """The registration model as auditable data (card 51 ``EngineChoice`` shape)."""

    value: str
    reason: str
    evidence: dict = field(default_factory=dict)


def _pair_points(ref_pts, mov_pts, dx, dy, tol_px):
    """Nearest-neighbour pairs of ``ref + (dy, dx)`` against ``mov`` inside tol.

    Same convention as ``support.star_pair_support``: the shift maps reference
    coordinates into moving coordinates.
    """
    from scipy.spatial import cKDTree

    ref = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 2)
    mov = np.asarray(mov_pts, dtype=np.float64).reshape(-1, 2)
    if len(ref) == 0 or len(mov) == 0:
        return ref[:0], mov[:0]
    dist, idx = cKDTree(mov).query(ref + np.array([[dy, dx]], dtype=np.float64),
                                  k=1)
    keep = dist <= float(tol_px)
    return ref[keep], mov[idx[keep]]


def _fit_similarity(p, q):
    """Closed-form Procrustes/Umeyama similarity fit mapping ``p`` onto ``q``.

    Returns ``(a, b, shift_y, shift_x)``: linear part ``[[a, -b], [b, a]]``,
    ``theta = atan2(b, a)``, ``scale = hypot(a, b)``, translation named by axis
    because the point columns are ``(y, x)``.
    """
    pb = p.mean(axis=0)
    qb = q.mean(axis=0)
    pc = p - pb
    qc = q - qb
    denom = float((pc * pc).sum())
    if denom <= 0.0:
        return None
    a = float((qc[:, 0] * pc[:, 0] + qc[:, 1] * pc[:, 1]).sum()) / denom
    b = float((qc[:, 1] * pc[:, 0] - qc[:, 0] * pc[:, 1]).sum()) / denom
    lin = np.array([[a, -b], [b, a]], dtype=np.float64)
    shift = qb - lin @ pb                      # (y, x), same order as the points
    return a, b, float(shift[0]), float(shift[1])


def rotation_from_paired_centroids(
    ref_pts: np.ndarray,
    mov_pts: np.ndarray,
    dx: float,
    dy: float,
    *,
    search_tol_px: float = SEARCH_TOL_PX,
    accept_tol_px: float = ACCEPT_TOL_PX,
    passes: int = 2,
    min_pairs: int = 8,
    k_sigma: float = 6.0,
) -> RotationMeasure | None:
    """Measure the rotation an accepted shift leaves unmodelled.

    Inputs are the centroid lists the support gate has *already* extracted for
    this frame pair, so the measurement adds no frame read (Chronos law D4) and
    no triangle matching (which can alias: card 52 measured a -7.22 deg fit).

    Two radii, because they answer different questions.  ``search_tol_px`` is a
    *catch* radius for the first pass, whose only job is to get an angle good
    enough to predict positions; measured reason it cannot be the acceptance
    radius: at 0.42 deg of rotation a 2 px window pairs 6 of 144 grid points and
    the fit starves (``None``), while 8 px catches 71 and the second pass
    converges to the true 0.4200 deg with all 144 -- the outer stars are exactly
    the lever the angle needs.  ``accept_tol_px`` then pairs under the fitted
    similarity.  One MAD rejection pass (``k_sigma``, the outlier scale the
    support gate uses, card 48) stops a few bad pairs from carrying the angle.

    Returns ``None`` when fewer than ``min_pairs`` survive: with only the field
    centre as a lever, rotation and translation are not separable, and a guess
    would be worse than "unmeasured".
    """
    pts_r = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 2)
    pts_m = np.asarray(mov_pts, dtype=np.float64).reshape(-1, 2)
    fit = None
    pairs = (pts_r[:0], pts_m[:0])

    for _step in range(max(1, int(passes))):
        if fit is None:
            p, q = _pair_points(pts_r, pts_m, dx, dy, search_tol_px)
        else:
            from scipy.spatial import cKDTree

            if len(pts_m) == 0 or len(pts_r) == 0:
                break
            a, b, shift_y, shift_x = fit
            lin = np.array([[a, -b], [b, a]], dtype=np.float64)
            predicted = pts_r @ lin.T + np.array([shift_y, shift_x])
            dist, idx = cKDTree(pts_m).query(predicted, k=1)
            keep = dist <= accept_tol_px
            p, q = pts_r[keep], pts_m[idx[keep]]
        if len(p) < min_pairs:
            break
        cand = _fit_similarity(p, q)
        if cand is None:
            break
        a, b, shift_y, shift_x = cand
        if not (SCALE_MIN <= math.hypot(a, b) <= SCALE_MAX):
            break
        lin = np.array([[a, -b], [b, a]], dtype=np.float64)
        mag = np.linalg.norm(q - (p @ lin.T + np.array([shift_y, shift_x])),
                            axis=1)
        mad = float(np.median(mag)) or 1e-12
        robust = mag <= max(k_sigma * 1.4826 * mad, 1e-6)
        if int(robust.sum()) >= min_pairs:
            p, q = p[robust], q[robust]
            cand = _fit_similarity(p, q) or cand
            a, b, shift_y, shift_x = cand
        fit = (a, b, shift_y, shift_x)
        pairs = (p, q)

    if fit is None:
        return None
    p, q = pairs
    if len(p) < min_pairs:
        return None
    a, b, shift_y, shift_x = fit
    lin = np.array([[a, -b], [b, a]], dtype=np.float64)
    pred_sim = p @ lin.T + np.array([shift_y, shift_x])
    # Translation-only baseline: the displacement of the paired set's centroid.
    # The origin-referenced ``shift_y/shift_x`` of the fit differs from it by
    # (lin - I) @ centroid -- ~2 px at 0.12 deg, bookkeeping, not parallax.
    shift_only = np.array([[q[:, 0].mean() - p[:, 0].mean(),
                           q[:, 1].mean() - p[:, 1].mean()]], dtype=np.float64)
    centre = p.mean(axis=0)
    return RotationMeasure(
        rot_deg=math.degrees(math.atan2(b, a)),
        scale=math.hypot(a, b),
        dx=float(shift_only[0, 1]),
        dy=float(shift_only[0, 0]),
        n_pairs=int(len(p)),
        rms_similarity_px=float(np.sqrt(np.mean(((q - pred_sim) ** 2).sum(axis=1)))),
        rms_translation_px=float(np.sqrt(np.mean(((q - (p + shift_only)) ** 2)
                                                .sum(axis=1)))),
        max_radius_px=float(np.max(np.linalg.norm(p - centre, axis=1))),
    )


def corner_displacement_px(rot_deg: float, height: int, width: int) -> float:
    """Worst-case (corner) displacement of ``rot_deg`` on a ``height x width`` plane.

    ``hypot(h/2, w/2)`` is centre-to-corner distance in the units of the plane
    handed to the estimator -- plane pixels, half the Bayer mosaic sampling
    (card 52 §units).
    """
    return float(math.hypot(height / 2.0, width / 2.0) * abs(math.radians(rot_deg)))


def choose_registration_model(
    corners: Sequence[CornerMeasurement],
    *,
    max_corner_px: float | None = SAFE_CORNER_PX,
    min_usable: int = 2,
    frame_shape: tuple[int, int] | None = None,
) -> ModelDecision:
    """Decide ``translation`` vs ``star`` from measured corner displacement.

    ``max_corner_px`` is the bound under which translation is *known* not to cost
    resolution.  It defaults to :data:`SAFE_CORNER_PX`, which is ``None`` -- not
    because nobody looked, but because the A/B measured translation losing 9.3 %
    FWHM at 0.16 px of corner smear, so card 48's 1.5 px tolerance is provably too
    lax and no replacement has been established (AP-7b).  With no bound
    established, the rule returns the model that measured better on both engines,
    and says why with the numbers.

    When a caller passes an explicit bound (after AP-7b measures the curve) the
    rules are:

    1. any usable pair whose corner displacement *or* translation-only excess
       exceeds the bound -> ``star``: rotation past that point is a visible
       smear, not a subtlety;
    2. all usable pairs inside the bound -> ``translation``, which also keeps
       drizzle-v2 eligibility (``cli.py:1727``);
    3. fewer than ``min_usable`` usable pairs -> the bound cannot be applied at
       all -> the measured-better default, **labelled unmeasured**.  Guessing
       ``translation`` with one short-baseline pair is what this rule refuses:
       card 52 measured single-pair scatter at ~0.015 deg, above the signal at
       11 s baselines, with the sign flipping between fields.

    ``frame_shape`` only echoes the pixel scale into the evidence; it never
    decides.
    """
    usable = [c for c in corners if c.usable]
    worst = max((c.corner_px for c in usable), default=float("nan"))
    worst_excess = max((c.tangential_excess_px for c in usable), default=float("nan"))
    limit = float(max_corner_px) if max_corner_px is not None else None
    evidence = {
        "pairs": len(corners),
        "usable": len(usable),
        "max_corner_px": None if not usable else round(worst, 3),
        "max_tangential_excess_px": None if not usable else round(worst_excess, 3),
        "limit_px": limit,
        "limit_established": limit is not None,
        "units": "plane pixels (half the Bayer mosaic sampling, card 52)",
        "frame": list(frame_shape) if frame_shape else None,
        "dt_s": [c.dt_s for c in corners],
        "rot_deg": [round(c.rot_deg, 4) for c in corners],
    }
    if limit is None:
        return ModelDecision(
            "star",
            "no safe translation bound is established (SAFE_CORNER_PX=None): the "
            "card 52 A/B on the gated tiled route lost fwhm 3.778 vs 3.427 (-9.3 %), "
            "n_stars 132 vs 162, peak/sky 10.50 vs 11.17 at only 0.16 px of measured "
            "corner smear, so card 48's 1.5 px tolerance is provably too lax; "
            "star is the measured answer until AP-7b measures the FWHM-vs-smear "
            "curve (card 52 rule 0)",
            evidence,
        )
    if len(usable) < min_usable:
        return ModelDecision(
            "star",
            f"rotation unmeasured ({len(usable)}/{len(corners)} usable pairs, bound "
            f"{limit} px): kept the model that measured better on both engines "
            "(card 52 A/B) rather than guessing translation from a noise-level "
            "sample; UNVERIFIED by design, not silently assumed (card 52 rule 3)",
            evidence,
        )
    if worst > limit or worst_excess > limit:
        return ModelDecision(
            "star",
            f"measured corner displacement {worst:.2f} px (translation-only "
            f"excess {worst_excess:.2f} px) exceeds the {limit} px bound: a "
            "translation-only stack would smear the corners (card 52 rule 1)",
            evidence,
        )
    return ModelDecision(
        "translation",
        f"measured corner displacement {worst:.2f} px stays inside the "
        f"{limit} px established bound on {len(usable)} usable pairs: translation "
        "is adequate and keeps drizzle-v2 eligibility (card 52 rule 2)",
        evidence,
    )
