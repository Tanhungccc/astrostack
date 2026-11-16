"""Star-pair support arbitration for translation registration.

Research card: ``reports/research_20261106/48_research_card_star_support_arbitration.md``
(evidence: ``reports/research_20261106/48_registration_support_evidence.json``).
Measurement probe (read-only, kept separate on purpose): ``scripts/
probe_registration_zerolag_20261116.py``.

Why this exists
---------------
``cfa.estimate_translation_hierarchical`` can return ``(0, 0)`` for frames whose
sky really moved 15-80 px: a fixed sensor pattern correlates at zero lag far
above the dithered sky, so stacking those frames unaligned erases every star
(measured: 139 pairs, 53 such pairs, median error 52.9 px, max 812.5 px; the
starless ``NGC7293_master{,_v2,_v3}.fits`` masters are its artifact).

Peak-shape rules were measured and are NOT sufficient — the origin-override
branch (cfa.py:391-405) explains only 36/53 failures, and the zero-lag surface
amplitude is 1.00 even on correctly registered pairs.  What does separate the
classes is whether the accepted shift actually **pairs up stars**:

    support(chosen) <= 0.011   for every measured failure        (53/53)
    support(chosen) >= 0.593   for every measured success        (75/75)

Formulas (parity contract — pinned by tests/test_registration_support.py)
------------------------------------------------------------------------
Let ``R`` = brightest ``max_stars`` sub-pixel centroids of the reference plane
(``registration.phase.star_centroids``), ``M`` the same for the moving plane,
``delta = (dy, dx)`` the candidate shift in the same units as the points.

    match_fwd = |{ p in R : min_{q in M} ||p + delta - q||_2 <= tol }|
    match_bwd = |{ q in M : min_{p in R} ||q - delta - p||_2 <= tol }|
    support   = max(match_fwd, match_bwd) / max(1, min(|R|, |M|))
    residual  = median ||p + delta - NN(p)||_2  over the matched pairs of the
                better-scoring direction   (NaN when fewer than 1 match)

``support`` takes the max over both directions on purpose: a sign-convention
mistake must never be able to masquerade as a physical result (the two values
are kept in ``SupportMeasure`` so a real convention bug still shows up).

Decision (``SupportVerdict.state``)
----------------------------------
    ok          support(chosen) >= s_min
    override    support(chosen) <  s_min
                and support(best candidate) >= s_ok
                and residual(best candidate) <= r_max_px
    unreliable  support(chosen) < s_min and no candidate qualifies
    unmeasured  either plane yields fewer than ``min_stars`` centroids
                (gate is blind here: loud, never silent, and never a cull)

Parameter sources (doctrine #9 — no unsourced magic numbers)
-----------------------------------------------------------
``s_min=0.25``    measured class gap 0.011 <-> 0.593 (card 48 §5.1); every
                  threshold in 0.10-0.55 gives 53/53 caught and 0/75 false
                  alarms.  0.25 is chosen because it equals constants that
                  already exist in production: ``min_quality=0.25``
                  (fits_stack.py:3238), ``registration_min_quality=0.25``
                  (fits_stack.py:4621, :4840) and the star two-key guard floor
                  ``frac >= 0.25`` (fits_stack.py:3367).
``s_ok=0.30``     lowest winning-candidate support observed in the failed class.
``r_max_px=1.5``  winner residual distribution: median 1.04, p90 1.30, max 1.74
                  superpixel px (card 48 §5.1) -> 1.5 admits ~p95 and rejects
                  the loosest measured fits.
``tol_px=2.0``    ``select_shift_by_star_match`` default ``tol=2.0``
                  (registration/phase.py:632).  Detection is invariant at
                  tol 1.0/3.0; candidate *magnitudes* are not (card 48 §5.3),
                  which is why tol and s_ok are documented as a pair.
``max_stars=120``, ``k_sigma=6.0``  ``star_centroids`` defaults
                  (registration/phase.py:536).
``min_stars=6``   RANSAC inlier floor reused by the star guard
                  ``n_pairs >= 6`` (fits_stack.py:3366-3367).

No I/O, no globals mutated, device-agnostic numpy: both the CPU estimator and
the GPU batch path call :func:`gate_estimate` on their host green-superpixel
planes, so the two backends share one implementation and one threshold set.

The fused device route: probe first, native second (card 49)
----------------------------------------------------------
The fused engine never brings pixels back to the host, so gating it with the
full plane would cost an 8.3 MB download per frame.  Card 49 measured that the
*decision* survives a 4x coarser probe (:data:`PROBE_SCALE`), while the
*replacement shift* does not:

    s=2 block-mean probe, tol 4 full-res px, 77 real pairs (46 placed, 31
    flagged by the native arbiter):
        good-pair accepted support    0.611 .. 1.000
        flagged-pair accepted support 0.000 .. 0.052   (12x margin)
        misses 0/31   false alarms 0/46   state flips vs native 2/77
        but the probe's own winner differs from the native winner by up to
        2.8 px (s=4: up to 5.5 px) -- a visible registration error, and a
        fused/tiled parity break.

So the fused route runs :func:`blockmean_probe` + :func:`probe_gate` on every
frame (2.1 MB, ~15 ms healthy) and escalates to the ordinary :func:`arbitrate`
on the full plane only when the probe does not say ``ok`` -- which makes the
pixel-affecting answer identical to the tiled route's by construction.  Block
mean, never striding: :func:`blockmean_probe` averages each ``s x s`` block
(flux-conserving), while ``plane[::s, ::s]`` samples and was measured to lose
72 % of the centroids at s=4 and 97 % at s=8, which turns the gate blind
(:data:`PROBE_SCALE` sources: card 49 §4, §6).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import os
import sys

import numpy as np

logger = logging.getLogger(__name__)

#: ``ASTROSTACK_REG_GATE`` = ``off`` | ``warn`` (measure, never act) | default enforce.
MODE_ENV = "ASTROSTACK_REG_GATE"
STATES = ("ok", "override", "unreliable", "unmeasured")

#: Card 49 §6: stage-1 probe decimation and its matching tolerance.
PROBE_SCALE = 2
PROBE_TOL_FULL_PX = 4.0
#: ``cfa.grbg_green_superpixels`` halves both axes, so one plane unit is two
#: full-resolution pixels.
FULL_RES_PER_SUPERPIXEL = 2.0


def gate_mode(env: dict[str, str] | None = None) -> str:
    """``"enforce"`` | ``"warn"`` | ``"off"`` from :data:`MODE_ENV` (default enforce)."""
    value = (env or os.environ).get(MODE_ENV, "").strip().lower()
    if value in {"0", "off", "no"}:
        return "off"
    if value in {"warn", "report"}:
        return "warn"
    return "enforce"


@dataclass(frozen=True)
class SupportGateParams:
    """Thresholds of :func:`arbitrate`; all sourced in the module docstring."""

    s_min: float = 0.25
    s_ok: float = 0.30
    r_max_px: float = 1.5
    tol_px: float = 2.0
    max_stars: int = 120
    k_sigma: float = 6.0
    min_stars: int = 6
    max_shift_frac: float = 0.25  # candidate ceiling, = _prefer_star_shift limit

    def __post_init__(self) -> None:
        if not 0.0 < self.s_min <= 1.0 or not 0.0 < self.s_ok <= 1.0:
            raise ValueError("s_min and s_ok must lie in (0, 1]")
        if self.tol_px <= 0 or self.max_stars < 1 or self.min_stars < 1:
            raise ValueError("tol_px, max_stars and min_stars must be positive")
        if self.r_max_px <= 0:
            raise ValueError("r_max_px must be positive")
        if not 0.0 < self.max_shift_frac <= 0.5:
            raise ValueError("max_shift_frac must lie in (0, 0.5]")


@dataclass(frozen=True)
class SupportMeasure:
    """One candidate shift scored against the star lists."""

    shift: tuple[float, float]
    support: float
    support_fwd: float
    support_bwd: float
    residual_px: float
    n_ref: int
    n_mov: int


@dataclass(frozen=True)
class SupportVerdict:
    """Outcome of the gate, carried into telemetry (`state`, `support`)."""

    state: str
    accepted: SupportMeasure
    best_key: str
    best: SupportMeasure | None
    candidates: dict[str, SupportMeasure]
    mode: str

    @property
    def support(self) -> float:
        return float(self.accepted.support)

    @property
    def shift(self) -> tuple[float, float] | None:
        """Shift to use from now on, or ``None`` when the frame must be culled."""
        if self.state == "override" and self.best is not None:
            return self.best.shift
        return None

    def summary(self) -> dict[str, float | str]:
        return {
            "state": self.state,
            "mode": self.mode,
            "support": round(self.accepted.support, 4),
            "best_support": round(self.best.support, 4) if self.best else 0.0,
            "best_key": self.best_key,
            "residual_px": round(self.best.residual_px, 4)
            if self.best and np.isfinite(self.best.residual_px) else -1.0,
            "n_ref_stars": int(self.accepted.n_ref),
            "n_mov_stars": int(self.accepted.n_mov),
        }


def star_pair_support(
    ref_pts: np.ndarray,
    mov_pts: np.ndarray,
    dx: float,
    dy: float,
    *,
    tol_px: float = 2.0,
) -> SupportMeasure:
    """Score candidate shift ``(dx, dy)`` by how many stars it pairs up.

    ``ref_pts``/``mov_pts`` are ``(N, 2)`` arrays of ``(y, x)`` centroids.  The
    formula is the one in the module docstring; nearest neighbours are exact
    (``cKDTree``), so the result is independent of point order.
    """
    from scipy.spatial import cKDTree

    ref = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 2)
    mov = np.asarray(mov_pts, dtype=np.float64).reshape(-1, 2)
    delta = np.array([[float(dy), float(dx)]], dtype=np.float64)
    denom = float(max(1, min(len(ref), len(mov))))

    if len(ref) == 0 or len(mov) == 0:
        return SupportMeasure((float(dx), float(dy)), 0.0, 0.0, 0.0,
                              float("nan"), len(ref), len(mov))

    d_fwd, _ = cKDTree(mov).query(ref + delta, k=1)
    d_bwd, _ = cKDTree(ref).query(mov - delta, k=1)
    fwd = float(np.count_nonzero(d_fwd <= tol_px)) / denom
    bwd = float(np.count_nonzero(d_bwd <= tol_px)) / denom
    if fwd >= bwd:
        near, dist = d_fwd <= tol_px, d_fwd
    else:
        near, dist = d_bwd <= tol_px, d_bwd
    residual = float(np.median(dist[near])) if np.any(near) else float("nan")
    return SupportMeasure((float(dx), float(dy)), max(fwd, bwd), fwd, bwd,
                          residual, len(ref), len(mov))


def candidate_shifts(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    params: SupportGateParams,
    include_surface: bool = True,
) -> dict[str, tuple[float, float]]:
    """Independent translation hypotheses, in superpixel (array) units.

    Measured winner distribution over the 53 failed pairs (card 48 §5.4):
    ``mode`` 31, ``window_peak`` 12, ``star_map`` 9, ``global_peak`` 1 — no
    single estimator may be trusted alone, which is exactly why the caller
    scores all of them by support instead of picking one.
    """
    from astrostack.registration import phase

    out: dict[str, tuple[float, float]] = {"zero": (0.0, 0.0)}
    limit = params.max_shift_frac * float(min(reference.shape))
    star = phase.star_map_translation(reference, moving)
    if star is not None and _within(abs(star[0]), limit) and _within(abs(star[1]), limit):
        out["star_map"] = (float(star[0]), float(star[1]))
    mode = phase.centroid_mode_shift(reference, moving, max_shift=limit,
                                     max_stars=params.max_stars)
    if mode is not None:
        out["mode"] = (float(mode[0]), float(mode[1]))
    if include_surface:
        peaks = _surface_peaks(reference, moving)
        for key in ("global_peak", "window_peak"):
            if key in peaks:
                out[key] = peaks[key]
    return out


def _within(value: float, limit: float) -> bool:
    return bool(value <= limit)


def _surface_peaks(
    reference: np.ndarray, moving: np.ndarray, *, window: int = 8, coarse_scale: int = 4
) -> dict[str, tuple[float, float]]:
    """Global and fine-window correlation peaks (the answers phase would have
    given without its origin override).

    Mirrors ``cfa.estimate_translation_hierarchical`` stage 1/2 geometry
    (cfa.py:360-400) without its origin branch, which is the part measured to
    be unsafe.  Costs one full-resolution surface (~60 ms at 4K) and runs only
    on suspect frames, i.e. after ``support(chosen) < s_min``.
    """
    import cv2

    from astrostack.registration import phase

    ref = phase.prepare_phase_image(reference)
    mov = phase.prepare_phase_image(moving)
    height, width = ref.shape
    surface = phase.phase_correlate_surface(ref, mov)

    def signed(x: float, y: float) -> tuple[float, float]:
        return ((x + width / 2.0) % width - width / 2.0,
                (y + height / 2.0) % height - height / 2.0)

    gy, gx = np.unravel_index(int(np.argmax(surface)), surface.shape)
    out = {"global_peak": signed(float(gx), float(gy))}
    cw, ch = max(1, width // coarse_scale), max(1, height // coarse_scale)
    ref_c = cv2.resize(ref, (cw, ch), interpolation=cv2.INTER_AREA)
    mov_c = cv2.resize(mov, (cw, ch), interpolation=cv2.INTER_AREA)
    try:
        x_c, y_c, _ = phase._coarse_peak(ref_c, mov_c)
    except Exception:  # noqa: BLE001 - degenerate coarse stage: no window answer
        return out
    xs = (np.arange(-window, window + 1) + int(round(float(x_c) * coarse_scale))) % width
    ys = (np.arange(-window, window + 1) + int(round(float(y_c) * coarse_scale))) % height
    win = surface[np.ix_(ys, xs)]
    wy, wx = np.unravel_index(int(np.argmax(win)), win.shape)
    out["window_peak"] = signed(float(xs[wx]), float(ys[wy]))
    return out


def arbitrate(
    reference: np.ndarray,
    moving: np.ndarray,
    dx: float,
    dy: float,
    *,
    params: SupportGateParams | None = None,
    mode: str | None = None,
) -> SupportVerdict:
    """Decide whether the accepted shift ``(dx, dy)`` survives the star evidence.

    Cost: two centroid passes only.  Candidate generation (star map, offset
    mode, correlation surface) runs *after* the accepted answer is found
    suspect, so a healthy field pays nothing extra (card 48 §6 perf budget:
    ~50 ms/frame healthy, ~+320 ms only when support is low).
    """
    from astrostack.registration import phase

    p = params or SupportGateParams()
    settings = mode or gate_mode()
    ref_pts = phase._cached_reference_centroids(reference, max_stars=p.max_stars)
    mov_pts = phase.star_centroids(moving, k_sigma=p.k_sigma, max_stars=p.max_stars)
    accepted = star_pair_support(ref_pts, mov_pts, dx, dy, tol_px=p.tol_px)
    if min(accepted.n_ref, accepted.n_mov) < p.min_stars:
        return SupportVerdict("unmeasured", accepted, "n/a", None, {}, settings)
    if accepted.support >= p.s_min:
        return SupportVerdict("ok", accepted, "accepted", accepted, {}, settings)

    candidates = {"accepted": accepted}
    for key, (cdx, cdy) in candidate_shifts(reference, moving, params=p).items():
        if (abs(cdx - dx) < 0.5 and abs(cdy - dy) < 0.5) or key in candidates:
            continue  # same answer as the accepted one, or already scored
        candidates[key] = star_pair_support(ref_pts, mov_pts, cdx, cdy, tol_px=p.tol_px)
    best_key = max(candidates, key=lambda k: candidates[k].support)
    best = candidates[best_key]
    qualifies = (best_key != "accepted" and best.support >= p.s_ok
                 and bool(np.isfinite(best.residual_px)) and best.residual_px <= p.r_max_px)
    state = "override" if qualifies else "unreliable"
    if state == "override" and settings == "warn":
        # Measurement-only mode: report the would-be override, change nothing.
        return SupportVerdict("ok", accepted, best_key, best, candidates, settings)
    return SupportVerdict(state, accepted, best_key, best, candidates, settings)


def full_resolution_params(**overrides) -> SupportGateParams:
    """Gate params whose ``tol_px`` is the card-48 radius in **full-resolution** pixels.

    ``arbitrate`` is normally fed the green-superpixel plane, where
    ``tol_px=2.0`` means two superpixels = ``2 * FULL_RES_PER_SUPERPIXEL = 4``
    full-resolution pixels (card 49 §5 spelled the same rule out for decimated
    probes: the matching radius must stay a fixed *physical* size, otherwise a
    coarser plane silently tightens the gate -- measured consequence: at the
    native tol the s=4 probe mislabelled 15/16 Helix pairs).

    Callers that arbitrate on a full-resolution plane (the RAM autopilot, whose
    registration answer comes back in image pixels) use this instead of
    hand-multiplying the constant.  ``overrides`` win, so a caller may still
    state an explicit radius.
    """
    base = SupportGateParams()
    overrides.setdefault("tol_px", base.tol_px * FULL_RES_PER_SUPERPIXEL)
    return replace(base, **overrides)


def measure_translation_support(
    reference: np.ndarray,
    moving: np.ndarray,
    dx: float,
    dy: float,
    *,
    params: SupportGateParams | None = None,
    mode: str | None = None,
) -> SupportVerdict:
    """Veto-only star check: the :func:`arbitrate` formula without repair.

    For engines whose accepted answer does **not** come from the phase ladder.
    The RAM autopilot registers through ``registration.register_images`` (star
    triangle matching primary, phase correlation last resort -- card 41) and
    warps with whatever transform that produced; rewriting only ``dx/dy`` from a
    superpixel candidate there would desynchronise the shift from the matrix it
    actually uses.  What such an engine can honestly do with a shift that pairs
    no stars is **refuse the frame**.

    Shares with :func:`arbitrate` the formula, the centroid source and every
    threshold in :class:`SupportGateParams` (doctrine #7: one threshold set, all
    engines), and returns the same ``STATES`` minus ``override`` -- no candidate
    generation happens, so the cost is two centroid passes only, and a
    ``verdict.best`` is always ``None``.

    ``ASTROSTACK_REG_GATE=off`` returns ``unmeasured`` after the one loud notice;
    ``warn`` reports but never blocks (``ok``), matching :func:`arbitrate`.
    """
    from astrostack.registration import phase

    p = params or full_resolution_params()
    settings = mode or gate_mode()
    if settings == "off":
        notice_gate_disabled_once()
        blind = SupportMeasure((float(dx), float(dy)), 0.0, 0.0, 0.0,
                              float("nan"), 0, 0)
        return SupportVerdict("unmeasured", blind, "n/a", None, {}, settings)

    ref_pts = phase._cached_reference_centroids(reference, max_stars=p.max_stars)
    mov_pts = phase.star_centroids(moving, k_sigma=p.k_sigma, max_stars=p.max_stars)
    accepted = star_pair_support(ref_pts, mov_pts, dx, dy, tol_px=p.tol_px)
    if min(accepted.n_ref, accepted.n_mov) < p.min_stars:
        return SupportVerdict("unmeasured", accepted, "n/a", None, {}, settings)
    if accepted.support >= p.s_min:
        return SupportVerdict("ok", accepted, "accepted", accepted, {}, settings)
    state = "ok" if settings == "warn" else "unreliable"
    return SupportVerdict(state, accepted, "n/a", None, {}, settings)


def gate_estimate(
    reference: np.ndarray,
    moving: np.ndarray,
    estimate,
    *,
    params: SupportGateParams | None = None,
    mode: str | None = None,
    scale: float = 2.0,
):
    """Return ``(estimate, verdict)`` with the gate applied to a phase estimate.

    ``estimate`` is a ``cfa.RegistrationEstimate`` in **superpixel** ``dx/dy``
    units (its ``source_map`` already carries the full-resolution translation,
    i.e. ``scale * dx``).  On ``override`` the winning shift replaces both, so
    the caller never has to remember to rescale; ``method``/``response`` stay
    untouched to preserve existing telemetry contracts, and the gate outcome is
    published in the new ``reg_state``/``support`` fields.
    """
    verdict = arbitrate(reference, moving, float(estimate.dx), float(estimate.dy),
                        params=params, mode=mode)
    if verdict.state == "override" and verdict.shift is not None:
        ndx, ndy = verdict.shift
        return replace(
            estimate,
            source_map=((1.0, 0.0, ndx * scale), (0.0, 1.0, ndy * scale)),
            dx=float(ndx),
            dy=float(ndy),
            support=float(verdict.best.support if verdict.best else ndx),
            reg_state=verdict.state,
        ), verdict
    return replace(estimate, support=verdict.support,
                   reg_state=verdict.state), verdict


#: printed once per process when the gate is disabled, so a long multi-run
#: session cannot bury the warning in frame noise.
_OFF_NOTICED = False


def notice_gate_disabled_once() -> None:
    global _OFF_NOTICED
    if _OFF_NOTICED:
        return
    _OFF_NOTICED = True
    print(
        "astrostack: notice: star-support registration gate DISABLED "
        f"({MODE_ENV}=off): degenerate (0,0) translations will be stacked "
        "unaligned, which card 48 measured to erase stars.",
        file=sys.stderr, flush=True,
    )


def gate_translation_estimate(
    reference: np.ndarray,
    moving: np.ndarray,
    estimate,
    *,
    scale: float = 2.0,
    name: str = "",
    tally: dict[str, int] | None = None,
    on_unreliable: str = "cull",
    params: SupportGateParams | None = None,
    mode: str | None = None,
):
    """One gate, one notice set, every engine (doctrine #7).

    The *algorithm* lives in :func:`arbitrate`; this wrapper adds the loud
    per-frame notices and the two policies the engines can afford:

    ``on_unreliable="cull"``  tiled stacker, which can still drop the frame from
                              ``paths`` and keep stacking the rest (card 48
                              policy (a)).
    ``on_unreliable="raise"`` fused/drizzle pre-pass, which cannot drop a frame
                              without desynchronising its own frame list — so it
                              stops the run loudly instead of stacking a shift
                              that pairs no stars.
    """
    from astrostack.errors import StackError

    settings = mode or gate_mode()
    if settings == "off":
        notice_gate_disabled_once()
        return estimate, None
    gated, verdict = gate_estimate(reference, moving, estimate, params=params,
                                  mode=settings, scale=scale)
    if tally is not None:
        tally[verdict.state] = int(tally.get(verdict.state, 0)) + 1
    best = verdict.best
    if verdict.state == "override":
        print(
            f"astrostack: registration gate: {name}: accepted "
            f"({estimate.dx:.2f},{estimate.dy:.2f}) px superpixel pairs only "
            f"{verdict.support * 100:.0f}% of stars; replaced by {verdict.best_key} "
            f"({gated.dx:.2f},{gated.dy:.2f}) at {best.support * 100:.0f}% support, "
            f"residual {best.residual_px:.2f} px.",
            file=sys.stderr, flush=True,
        )
    elif verdict.state == "unreliable":
        detail = (
            f"best {best_key_support(best)} of candidates ({verdict.best_key})"
            if best is not None else "no candidate"
        )
        message = (
            f"astrostack: registration gate: {name}: no translation hypothesis "
            f"pairs enough stars ({detail}) — stacking at "
            f"({estimate.dx:.2f},{estimate.dy:.2f}) would erase the stars."
        )
        if on_unreliable == "raise":
            raise StackError(
                message + " Use --registration-model star (rotation-aware), a "
                "shorter session, or the tiled engine to drop the frame; "
                f"{MODE_ENV}=off stacks it unaligned knowingly."
            )
        print(message + " Frame is culled (try --registration-model star for "
              "this session).", file=sys.stderr, flush=True)
    elif verdict.state == "unmeasured":
        print(
            f"astrostack: registration gate: {name}: too few compact sources "
            f"({verdict.accepted.n_ref}/{verdict.accepted.n_mov} centroids) to "
            "verify the shift; keeping the unverified answer (loud by design).",
            file=sys.stderr, flush=True,
        )
    return gated, verdict


def blockmean_probe(plane, scale: int = PROBE_SCALE):
    """Flux-conserving ``scale x scale`` block reduction of a plane (card 49 §5).

    ``probe[y, x] = mean(plane[y*s:(y+1)*s, x*s:(x+1)*s])``, trailing partial
    blocks dropped (``H // s`` by ``W // s`` output); the reduction runs over
    the **last two axes**, so a ``(B, H, W)`` device batch is probed in one call.
    Averaging is mandatory,
    not cosmetic: striding the same plane loses 72 % of the star centroids at
    s=4 and 97 % at s=8 (card 49 §4 Q1), which turns the gate blind.

    Device-agnostic on purpose -- only ``shape``, slicing, ``reshape`` and
    ``mean`` are used -- so the fused route can reduce the plane on the GPU and
    download ``1/s**2`` of the bytes.  dtype is preserved.
    """
    s = int(scale)
    if s < 1:
        raise ValueError("probe scale must be >= 1")
    if s == 1:
        return plane
    height, width = int(plane.shape[-2]), int(plane.shape[-1])
    rows, cols = height // s, width // s
    if rows < 1 or cols < 1:
        raise ValueError(f"plane {height}x{width} cannot be reduced by {s}")
    block = plane[..., : rows * s, : cols * s]
    shape = tuple(block.shape[:-2]) + (rows, s, cols, s)
    return block.reshape(shape).mean(axis=(-3, -1)).astype(plane.dtype, copy=False)


def probe_gate(
    reference_probe,
    moving_probe,
    dx,
    dy,
    *,
    probe_scale: int = PROBE_SCALE,
    tol_full_px: float = PROBE_TOL_FULL_PX,
    full_res_per_unit: float = FULL_RES_PER_SUPERPIXEL,
    params: SupportGateParams | None = None,
    mode: str | None = None,
) -> SupportVerdict:
    """Stage 1 of the fused gate: decide on the probe, never rewrite the shift.

    ``dx``/``dy`` are in **native plane units** (the units the engine estimated
    in).  A probe divides every distance by ``probe_scale``, so the verdict is
    computed on ``dx / probe_scale`` with

        tol_probe = tol_full_px / (probe_scale * full_res_per_unit)

    which keeps the matching radius a fixed *physical* (full-resolution) size
    whatever the decimation.

    Parameters measured, not guessed (card 49 §4, §6; 77 real pairs, 5 field /
    stride configurations, native arbitration as reference): at ``s=2``,
    ``tol_full_px=4`` the accepted-support classes are 0.611..1.000 (placed)
    versus 0.000..0.052 (flagged) -- a 12x margin, 0 misses in 31 flagged pairs,
    0 false alarms in 46 placed pairs.  tol 2 px mislabels 11/16 Helix pairs;
    tol 8 px lets one flagged pair through.

    A non-``ok`` verdict is a **request to escalate**: the caller re-runs
    :func:`arbitrate` on the full plane before touching a pixel, because the
    probe's own winning shift differs from the native one by up to 2.8 px at
    s=2 and 5.5 px at s=4 (card 49 §4 Q2) -- engine drift of exactly that size
    is what doctrine #7 forbids.
    """
    s = int(probe_scale)
    if s < 1:
        raise ValueError("probe_scale must be >= 1")
    if tol_full_px <= 0 or full_res_per_unit <= 0:
        raise ValueError("tol_full_px and full_res_per_unit must be positive")
    base = params or SupportGateParams()
    probe_params = replace(base, tol_px=float(tol_full_px) / (s * float(full_res_per_unit)))
    return arbitrate(reference_probe, moving_probe, float(dx) / s, float(dy) / s,
                     params=probe_params, mode=mode)


def best_key_support(best) -> str:
    return f"{best.support * 100:.0f}%" if best is not None else "n/a"


# CAP-EXCEED(file>400): one gate, one threshold set, every engine (doctrine #7)
# -- params, the pure arbiter and the three engine-facing wrappers (gate_estimate,
# gate_translation_estimate, probe_gate) live together so CPU/GPU/fused cannot
# drift apart; splitting them would fork the constants that card 48 measured.
__all__ = [
    "MODE_ENV",
    "STATES",
    "PROBE_SCALE",
    "PROBE_TOL_FULL_PX",
    "FULL_RES_PER_SUPERPIXEL",
    "SupportGateParams",
    "SupportMeasure",
    "SupportVerdict",
    "arbitrate",
    "best_key_support",
    "blockmean_probe",
    "candidate_shifts",
    "full_resolution_params",
    "gate_estimate",
    "gate_mode",
    "gate_translation_estimate",
    "measure_translation_support",
    "notice_gate_disabled_once",
    "probe_gate",
    "star_pair_support",
]
