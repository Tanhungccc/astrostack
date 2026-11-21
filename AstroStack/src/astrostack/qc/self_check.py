"""End-of-chain self-check (card 67, AP-8) — refuse broken masters loudly.

The one-command autopilot may not hand the user a broken image: at the end
of the chain the FINAL artifact (the master, or ``<stem>_finish.fits`` when
the finish chain ran) is measured once and checked against refusal
conditions that each have a named source.  A refusal is loud: the verdict
is stamped into the master (``SELFCHK``/``SELFWHY``), recorded in the
audit, and the run fails with the reasons (the file is kept for evidence —
never deleted, never silently passed).

Refusal conditions (source in the constant comment — doctrine #9):

* ``nan_fraction > 0.5`` — majority-unmeasured master.  Same NaN-is-a-state
  rule as ``star_integrity``: NaN is a state, not a value.
* ``peak_sky_ratio < 2.0`` — no stellar signal (card 47: collapsed stacks
  measure 1.14–1.75, healthy ones 10.5–17.8; 2.0 is the existing midpoint
  the PCC input gate already uses).  **Pedestal-conditional**: the ratio is
  a peak-over-sky quantity, so it only decides when a sky pedestal exists
  (``sky_level > 0``).  A background-extracted artifact (the auto-finish
  chain runs BE) has sky ≈ 0 by construction — there star presence is
  decided by the offset-robust ``n_stars`` instead, and the ΔE check is
  skipped for the same reason (a sky colour needs a sky).  Same lesson
  family as "NaN is a state": the check must fit the artifact's state.
* ``n_stars == 0`` — the beauty metric found no stars to measure: a colour
  master without stars is not a usable astro image.
* ``sat_fraction > 0.5`` — majority-blown master carries no data (same
  majority rule as NaN).
* ``fwhm_px > session_fwhm_px × 1.3`` — session-anchored RELATIVE check:
  the anchor is the STACK's own output ("stacking must not widen stars") —
  PSF-modifying master services (star white balance, the local_bayes
  estimator service) legitimately change the measured PSF afterwards, so
  pilot.run captures ``fwhm_px`` BEFORE services run (card 77).
  stacking must not make stars visibly WIDER than the frames it stacked.
  Provisional constant; its named source is the AP-8 acceptance run
  (3 fields × 20 frames: 0 broken passes, 0 good refused).
* ``delta_e_sky > 2.0`` — sky colour drift far outside every measured
  master (ours 0.08–0.42, Siril up to 0.655 — card 63 §7).  Provisional;
  same acceptance source.

Checks the evidence cannot support are SKIPPED (and warned), never guessed:
no session anchor → no FWHM regression check, unmeasurable ΔE → no ΔE
check.  Thresholds with a provisional source are flagged ``provisional`` in
their comments; tightening them is the acceptance run's job, loosening them
needs a measurement.

**Two artifact states (card 70):** the linear master gets the FULL check
above; a post-processed artifact (the auto-finish chain runs BE +
neutralise + SCNR + chroma flatten) gets the **state-robust subset** —
NaN majority, saturation majority, degenerate content.  Measured reason:
on a real Helix LP finish artifact the pedestal sits at 0.033 ADU and the
beauty star detector finds 0 of the stars that are visibly there (p99
17.2, max 18086) while ``delta_E`` reads 78.7 — linear-contract metrics
are INVALID on that state, they do not fail safe.  The degenerate-content
check (finite p99.9 − p0.1 ≤ 0) still catches the all-zero artifact this
self-check caught on day one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Majority-unmeasured master = broken output (star_integrity's rule).
NAN_MAJORITY = 0.5
#: No-stellar-signal boundary (card 47 clusters 1.14-1.75 vs 10.5-17.8).
MIN_PEAK_SKY_RATIO = 2.0
#: Majority-saturated master = no data (same majority rule as NaN).
SAT_MAJORITY = 0.5
#: Session-relative FWHM regression bound.  PROVISIONAL — source: the AP-8
#: acceptance run (3 fields x 20 frames: 0 broken passes, 0 good refused).
FWHM_REGRESSION = 1.3
#: Sky-colour drift refusal.  PROVISIONAL — source: AP-8 acceptance run;
#: the measured good band is 0.08-0.42 (ours) / 0.11-0.655 (Siril, card 63 §7).
DELTA_E_REFUSE = 2.0
#: Drift warn band (recorded, never refuses).
DELTA_E_WARN = 1.0


@dataclass(frozen=True)
class SelfCheckEvidence:
    """Measured facts about the final artifact (missing = check skipped)."""

    nan_fraction: float = 0.0
    peak_sky_ratio: float = float("nan")
    #: robust sky pedestal (ADU).  ``<= 0`` marks a pedestal-free artifact
    #: (background-extracted): peak/sky and ΔE checks do not apply there.
    sky_level: float | None = None
    n_stars: int | None = None
    sat_fraction: float = 0.0
    fwhm_px: float | None = None
    session_fwhm_px: float | None = None
    delta_e_sky: float | None = None
    #: finite p99.9 − p0.1 of the artifact — the state-robust "does this
    #: image contain an image" statistic (0 for a flat/zero artifact).
    content_range: float | None = None


@dataclass(frozen=True)
class SelfCheckVerdict:
    """Pure outcome: ``ok`` only when nothing refuses."""

    ok: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    measured: dict = field(default_factory=dict)


def self_check(ev: SelfCheckEvidence, *, state_only: bool = False) -> SelfCheckVerdict:
    """The AP-8 policy as a pure function (no I/O, fully pinned).

    ``state_only=True`` runs the state-robust subset for post-processed
    artifacts (see the module docstring, card 70).
    """
    reasons: list[str] = []
    warnings: list[str] = []

    if ev.nan_fraction > NAN_MAJORITY:
        reasons.append(
            f"nan_majority ({ev.nan_fraction:.3f} > {NAN_MAJORITY}: "
            "majority-unmeasured master — NaN is a state, not a value)"
        )
    if ev.sat_fraction > SAT_MAJORITY:
        reasons.append(
            f"saturation_majority ({ev.sat_fraction:.3f} > {SAT_MAJORITY}: "
            "majority-blown master carries no data)"
        )
    if ev.content_range is not None and float(ev.content_range) <= 0.0:
        reasons.append(
            f"degenerate_content (finite range {ev.content_range:.3g} <= 0: "
            "the artifact contains no image)")
    if state_only:
        measured = {
            "nan_fraction": float(ev.nan_fraction),
            "sat_fraction": float(ev.sat_fraction),
            "content_range": (
                float(ev.content_range) if ev.content_range is not None
                else None),
        }
        return SelfCheckVerdict(
            ok=not reasons, reasons=tuple(reasons), warnings=tuple(warnings),
            measured=measured,
        )

    pedestal = ev.sky_level is None or float(ev.sky_level) > 0
    if not pedestal:
        warnings.append(
            "peak_sky_check_skipped (pedestal-free artifact: star presence "
            "decided by n_stars)")
    elif not np.isfinite(ev.peak_sky_ratio):
        reasons.append("no_stellar_signal (peak/sky unmeasurable)")
    elif ev.peak_sky_ratio < MIN_PEAK_SKY_RATIO:
        reasons.append(
            f"no_stellar_signal (peak/sky {ev.peak_sky_ratio:.2f} < "
            f"{MIN_PEAK_SKY_RATIO}: card 47 collapsed cluster)"
        )
    if ev.n_stars == 0:
        reasons.append("no_stars_detected (beauty metric found no stars)")
    if ev.sat_fraction > SAT_MAJORITY:
        reasons.append(
            f"saturation_majority ({ev.sat_fraction:.3f} > {SAT_MAJORITY}: "
            "majority-blown master carries no data)"
        )

    session = ev.session_fwhm_px
    if ev.fwhm_px is not None and np.isfinite(ev.fwhm_px):
        if session is not None and np.isfinite(session) and session > 0:
            limit = float(session) * FWHM_REGRESSION
            if float(ev.fwhm_px) > limit:
                reasons.append(
                    f"fwhm_regression (master {ev.fwhm_px:.2f} px > session "
                    f"{session:.2f} px x {FWHM_REGRESSION}: stacking must not "
                    "widen stars)"
                )
        else:
            warnings.append("fwhm_regression_check_skipped (no session anchor)")
    else:
        warnings.append("fwhm_unmeasured")

    if ev.delta_e_sky is not None and np.isfinite(ev.delta_e_sky) and pedestal:
        de = float(ev.delta_e_sky)
        if de > DELTA_E_REFUSE:
            reasons.append(
                f"sky_colour_drift (delta_E {de:.3f} > {DELTA_E_REFUSE}: "
                "far outside every measured master)"
            )
        elif de > DELTA_E_WARN:
            warnings.append(
                f"sky_colour_drift_warn (delta_E {de:.3f} > {DELTA_E_WARN})"
            )
    elif not pedestal:
        warnings.append(
            "delta_e_check_skipped (pedestal-free artifact: a sky colour "
            "needs a sky)")
    else:
        warnings.append("delta_e_unmeasured")

    measured = {
        "nan_fraction": float(ev.nan_fraction),
        "peak_sky_ratio": float(ev.peak_sky_ratio),
        "sky_level": (
            float(ev.sky_level) if ev.sky_level is not None else None
        ),
        "n_stars": ev.n_stars,
        "sat_fraction": float(ev.sat_fraction),
        "content_range": (
            float(ev.content_range) if ev.content_range is not None else None),
        "fwhm_px": float(ev.fwhm_px) if ev.fwhm_px is not None else None,
        "session_fwhm_px": (
            float(ev.session_fwhm_px) if ev.session_fwhm_px is not None else None
        ),
        "delta_e_sky": (
            float(ev.delta_e_sky) if ev.delta_e_sky is not None else None
        ),
    }
    return SelfCheckVerdict(
        ok=not reasons, reasons=tuple(reasons), warnings=tuple(warnings),
        measured=measured,
    )


def measure_master_evidence(
    data: np.ndarray,
    *,
    session_fwhm_px: float | None = None,
    pattern: str = "GRBG",
    ceiling: float = 65535.0,
    state_only: bool = False,
) -> SelfCheckEvidence:
    """Measure the final artifact for :func:`self_check` (one pass, CPU).

    ``data`` accepts the master's channels-first ``(3, H, W)`` layout or a
    channels-last ``(H, W, 3)``/mono plane; the star-integrity and beauty
    measurements get the conventions they document.

    ``state_only=True`` (card 95) measures ONLY the state-robust subset's
    three facts — NaN share, saturation share, content range — and skips
    the star-integrity + beauty passes.  A post-processed finish artifact
    is checked against that subset alone (card 70), and the full pass cost
    **8.4 s** on a stretched artifact (the detector explodes on the
    stretched noise) to feed a verdict that reads none of it.  The three
    fields are bit-identical to the full pass's same fields — pinned by
    ``tests/test_self_check_state_subset.py``.
    """
    from astrostack.celestial.calib.star_integrity import measure_star_integrity
    from astrostack.qc.beauty_metrics import measure_master

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        rgb = np.transpose(arr, (1, 2, 0))
        plane = rgb.mean(axis=2)
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        rgb = arr
        plane = rgb.mean(axis=2)
    else:
        rgb = np.stack([arr] * 3, axis=-1)
        plane = arr

    finite = plane[np.isfinite(plane)]
    sat_fraction = (
        float(np.mean(finite >= float(ceiling))) if finite.size else 0.0
    )
    content_range = (
        float(np.percentile(finite, 99.9) - np.percentile(finite, 0.1))
        if finite.size else 0.0
    )
    if state_only:
        # the same nan_share expression as the full path's components
        # (beauty_metrics.robust_sky: `1.0 - finite.size / max(1,
        # values.size)`; star_integrity: the same over the green samples)
        # so the state fields are BIT-identical to the full pass's — the
        # pin asserts exact equality.
        def _nan_share(a: np.ndarray) -> float:
            finite_count = int(np.count_nonzero(np.isfinite(a)))
            return 1.0 - finite_count / max(1, int(a.size))

        nan_fraction = float(max(
            _nan_share(rgb[:, :, 1]), _nan_share(plane)))
        return SelfCheckEvidence(
            nan_fraction=nan_fraction,
            sat_fraction=sat_fraction,
            content_range=content_range,
        )
    integrity = measure_star_integrity(rgb)
    beauty = measure_master(rgb, pattern=pattern, ceiling=ceiling)
    return SelfCheckEvidence(
        nan_fraction=float(max(integrity.nan_fraction, beauty.nan_fraction)),
        peak_sky_ratio=float(integrity.peak_sky_ratio),
        sky_level=float(integrity.sky),
        n_stars=int(beauty.n_stars),
        sat_fraction=sat_fraction,
        content_range=content_range,
        fwhm_px=(
            float(beauty.fwhm_px) if np.isfinite(beauty.fwhm_px) else None
        ),
        session_fwhm_px=session_fwhm_px,
        delta_e_sky=(
            float(beauty.delta_e_sky) if np.isfinite(beauty.delta_e_sky)
            else None
        ),
    )


def stamp_self_check(path: Path, verdict: SelfCheckVerdict) -> None:
    """Stamp the verdict into the master header (kept for evidence either way).

    ``SELFCHK = OK | REFUSED`` and ``SELFWHY`` (reasons joined, truncated
    to FITS-safe ASCII) — the same honesty family as ``REGGATE``/``REGMETH``.
    """
    from astropy.io import fits

    why = "; ".join(verdict.reasons) or "ok"
    why = why.encode("ascii", errors="replace").decode("ascii")[:67]
    with fits.open(path, mode="update") as hdul:
        hdul[0].header["SELFCHK"] = ("OK" if verdict.ok else "REFUSED",
                                       "End-of-chain self-check verdict")
        hdul[0].header["SELFWHY"] = why
        hdul[0].header.add_history(
            f"AstroStack self-check (AP-8): {'OK' if verdict.ok else 'REFUSED ' + why}"
        )


__all__ = [
    "DELTA_E_REFUSE",
    "DELTA_E_WARN",
    "FWHM_REGRESSION",
    "MIN_PEAK_SKY_RATIO",
    "NAN_MAJORITY",
    "SAT_MAJORITY",
    "SelfCheckEvidence",
    "SelfCheckVerdict",
    "measure_master_evidence",
    "self_check",
    "stamp_self_check",
]
