"""WCS bootstrap: restricted plate-solve rung of the registration ladder.

Plan v5 §2.3 ladder (adjudication 25 ruling 1) with the card 34 rung:

    1. star triangle + RANSAC affine (primary, ``star_alignment.py``)
    2. restricted quad-hash plate solve -> WCS   <- this module (card 34)
    3. hierarchical phase correlation (translation-only, ``phase.py``)
    4. reject with a typed reason

The rung plate-solves the REFERENCE frame only (seeded from the header
RA/DEC + nominal Seestar pixel scale 3.74"/px ±20 %, task item 2) exactly
once per stack (:meth:`WCSBootstrapper.bootstrap_reference`, memoized), and
registers a frame that failed star matching by solving IT against the same
catalog and composing the two WCSs into a mov->ref affine
(:meth:`WCSBootstrapper.register_pair`).  Per-frame relative WCS for the
star-registered frames are composed from the reference WCS + the existing
affines (:func:`relative_wcs`).

Ordering contract (task T5): the plate-solve rung is invoked ONLY from the
star-failure branch of the ladder — a star-match success never triggers a
plate solve, and the PC rung stays untouched as the last resort.  Every
bootstrap failure raises :class:`~astrostack.errors.WCSBootstrapError` with
a typed reason; the ladder catches it, logs it loud and falls through to PC
(T3: the stack continues WITHOUT WCS — never a silent skip).

Telemetry (task item 3): every attempt emits a ``wcs_bootstrap`` event dict
(:func:`telemetry_event`) through the injected sink (the stack's JSONL
telemetry) and the module logger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import time

import numpy as np
from astropy.wcs import WCS

from astrostack.errors import WCSBootstrapError
from astrostack.celestial.plate_solving import (
    QuadHashParams,
    solve_plate_quadhash,
)
from astrostack.celestial.plate_solving.triangle import PlateSolution

logger = logging.getLogger(__name__)

__all__ = [
    "WCSBootstrapResult",
    "WCSBootstrapper",
    "affine_from_wcs_pair",
    "relative_wcs",
    "telemetry_event",
    "wcs_to_header",
]


@dataclass(frozen=True)
class WCSBootstrapResult:
    """Solved reference WCS + the evidence the ladder/telemetry report."""

    wcs: WCS
    solution: PlateSolution
    stats: dict = field(default_factory=dict)

    @property
    def rms_arcsec(self) -> float:
        return float(self.solution.rms_arcsec)


def telemetry_event(
    *, status: str, reason: str | None = None, stats: dict | None = None
) -> dict:
    """Build the ``wcs_bootstrap`` telemetry event (task item 3)."""
    event: dict = {"event": "wcs_bootstrap", "status": status}
    if reason is not None:
        event["reason"] = reason
    if stats:
        event.update(stats)
    return event


def _stats_from_solution(solution: PlateSolution) -> dict:
    """Solve stats for the header/telemetry contract (task item 3)."""
    scale = None
    cd = getattr(solution.wcs.wcs, "cd", None)
    if cd is not None:
        len_x2 = float(cd[0, 0] ** 2 + cd[0, 1] ** 2)
        len_y2 = float(cd[1, 0] ** 2 + cd[1, 1] ** 2)
        scale = math.sqrt((len_x2 + len_y2) / 2.0) * 3600.0
    return {
        "quads_matched": int(solution.quads_matched),
        "rms_arcsec": round(float(solution.rms_arcsec), 4),
        "catalog_id": str(solution.catalog_id),
        "n_matches": len(solution.matches),
        "pixel_scale_arcsec": (
            round(float(scale), 4) if scale is not None else None
        ),
        "sip": solution.wcs.sip is not None,
    }


def wcs_to_header(result: WCSBootstrapResult) -> dict:
    """Stack-header entries for a solved WCS (task items 2+3).

    Returns a dict of ``key -> (value, comment)`` suitable for
    ``fits.Header.update``: WCSAXES/CTYPE/CRPIX/CRVAL/CDi_j (+ SIP A/B when
    solved) plus the WCSBOOT=1 provenance and solve stats (WCSQUADS,
    WCSRMS, WCSCAT).  SIP keys are emitted ONLY when the card §12.3 gate
    produced them (task T4: off by default).
    """
    wcs = result.wcs
    header: dict = {
        "WCSBOOT": (True, "WCS bootstrapped by restricted quad-hash solve"),
        "WCSAXES": (2, "Number of WCS axes"),
        "CTYPE1": ("RA---TAN", "Axis 1 type (TAN projection)"),
        "CTYPE2": ("DEC--TAN", "Axis 2 type (TAN projection)"),
        "CRPIX1": (float(wcs.wcs.crpix[0]), "Reference pixel axis 1"),
        "CRPIX2": (float(wcs.wcs.crpix[1]), "Reference pixel axis 2"),
        "CRVAL1": (float(wcs.wcs.crval[0]), "RA at reference pixel (deg)"),
        "CRVAL2": (float(wcs.wcs.crval[1]), "DEC at reference pixel (deg)"),
        "CD1_1": (float(wcs.wcs.cd[0, 0]), "CD matrix (deg/px)"),
        "CD1_2": (float(wcs.wcs.cd[0, 1]), "CD matrix (deg/px)"),
        "CD2_1": (float(wcs.wcs.cd[1, 0]), "CD matrix (deg/px)"),
        "CD2_2": (float(wcs.wcs.cd[1, 1]), "CD matrix (deg/px)"),
    }
    sip = wcs.sip
    if sip is not None:
        order = int(sip.a_order)
        header["A_ORDER"] = (order, "SIP forward polynomial order (axis 1)")
        header["B_ORDER"] = (int(sip.b_order), "SIP forward polynomial order (axis 2)")
        for i in range(order + 1):
            for j in range(order + 1):
                if 2 <= i + j <= order:
                    if sip.a[i, j] != 0.0:
                        header[f"A_{i}_{j}"] = (float(sip.a[i, j]), "SIP coefficient")
                    if sip.b[i, j] != 0.0:
                        header[f"B_{i}_{j}"] = (float(sip.b[i, j]), "SIP coefficient")
    stats = _stats_from_solution(result.solution)
    header["WCSMETH"] = (str(result.solution.method), "Plate-solve method")
    header["WCSQUADS"] = (stats["quads_matched"], "Quad matches used by the solve")
    header["WCSRMS"] = (stats["rms_arcsec"], "Solve residual RMS (arcsec)")
    header["WCSCAT"] = (stats["catalog_id"], "Catalog id used by the solve")
    return header


def relative_wcs(wcs_ref: WCS, matrix_2x3: np.ndarray) -> WCS:
    """Compose a mov->ref affine with the reference WCS (task item 2).

    ``matrix_2x3`` is the star-path affine ``p_ref = L @ p_mov + t``.  The
    composed TAN WCS keeps CRVAL (the tangent point is a sky property) and
    maps mov pixels through the affine: ``CD_m = CD_r @ L`` and
    ``CRPIX_m = L^-1 (CRPIX_r - 1 - t) + 1`` (FITS 1-based).  The reference
    SIP is intentionally DROPPED — SIP coefficients are a property of the
    reference pixel grid and do not survive an affine reparameterisation.
    """
    L = np.asarray(matrix_2x3, dtype=float)[:, :2]
    t = np.asarray(matrix_2x3, dtype=float)[:, 2]
    det = float(np.linalg.det(L))
    if not np.isfinite(det) or abs(det) < 1e-9:
        raise WCSBootstrapError(
            "wcs_sanity_failed",
            f"relative WCS composition got a degenerate affine (det={det!r})",
        )
    out = WCS(naxis=2)
    out.wcs.ctype = list(wcs_ref.wcs.ctype)
    out.wcs.crval = np.asarray(wcs_ref.wcs.crval, dtype=float).copy()
    out.wcs.cunit = list(wcs_ref.wcs.cunit)
    cd = getattr(wcs_ref.wcs, "cd", None)
    if cd is None:
        # PC+CDELT reference: fold into the CD convention first.
        pc = np.asarray(wcs_ref.wcs.get_pc(), dtype=float)
        cdelt = np.asarray(wcs_ref.wcs.cdelt, dtype=float)
        cd = pc * cdelt[:, None]
    out.wcs.cd = np.asarray(cd, dtype=float) @ L
    crpix_r0 = np.asarray(wcs_ref.wcs.crpix, dtype=float) - 1.0
    crpix_m0 = np.linalg.solve(L, crpix_r0 - t)
    out.wcs.crpix = crpix_m0 + 1.0
    return out


def affine_from_wcs_pair(
    wcs_ref: WCS, wcs_mov: WCS, shape: tuple[int, int]
) -> np.ndarray:
    """Fit the mov->ref affine implied by two solved WCSs (rung 2).

    A 7x7 grid of mov pixels is mapped mov->sky->ref through the two WCSs
    and the mov->ref point map is fitted per axis (``p_ref = L @ p_mov +
    t`` — the star-path matrix convention, card 28 §7.9).
    """
    height, width = int(shape[0]), int(shape[1])
    xs = np.linspace(0.0, width - 1.0, 7)
    ys = np.linspace(0.0, height - 1.0, 7)
    grid_x, grid_y = np.meshgrid(xs, ys)
    ra, dec = wcs_mov.all_pix2world(grid_x.ravel(), grid_y.ravel(), 0)
    ref_x, ref_y = wcs_ref.all_world2pix(ra, dec, 0)
    design = np.column_stack((grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)))
    coef_x, *_ = np.linalg.lstsq(design, ref_x, rcond=None)
    coef_y, *_ = np.linalg.lstsq(design, ref_y, rcond=None)
    if not np.isfinite(np.concatenate((coef_x, coef_y))).all():
        raise WCSBootstrapError(
            "wcs_sanity_failed", "relative WCS grid fit produced non-finite coefficients"
        )
    return np.vstack((coef_x, coef_y))


class WCSBootstrapper:
    """Memoized restricted plate-solve rung for one stack/reference.

    Parameters mirror the card 34 frozen params: ``seed`` is the header
    (RA, DEC) in degrees, ``catalog`` is an injectable
    :class:`~astrostack.celestial.catalogs.gaia_patch.StarCatalog` (or a raw
    (M, >=2) ra/dec array), ``params`` the solver bundle.  ``telemetry_sink``
    (optional) receives every :func:`telemetry_event` dict — the stack's
    ``_telemetry`` JSONL helper in production.
    """

    def __init__(
        self,
        *,
        seed: tuple[float, float] | None,
        catalog,
        params: QuadHashParams | None = None,
        telemetry_sink=None,
    ):
        self.seed = seed
        if hasattr(catalog, "cone"):
            self._catalog = catalog
        else:
            from astrostack.celestial.catalogs.gaia_patch import StarCatalog

            self._catalog = StarCatalog(
                stars=np.asarray(catalog, dtype=float), catalog_id="injected"
            )
        # Task item 2: the bootstrap seeds the restricted solve with the
        # nominal Seestar pixel scale 3.74"/px (±20 % gate inside the solver)
        # — the generic dispatch default (no scale) stays in the solver.
        self.params = params or QuadHashParams(pixel_scale_arcsec=3.74)
        self.telemetry_sink = telemetry_sink
        self._ref_result: WCSBootstrapResult | None = None
        self._ref_error: WCSBootstrapError | None = None

    # -- state ------------------------------------------------------------

    @property
    def reference_wcs(self) -> WCS | None:
        """Solved reference WCS (None while unsolved/failed)."""
        return self._ref_result.wcs if self._ref_result is not None else None

    @property
    def reference_result(self) -> WCSBootstrapResult | None:
        return self._ref_result

    @property
    def failure_reason(self) -> str | None:
        """Typed reason of the memoized bootstrap failure, if any."""
        return self._ref_error.reason if self._ref_error is not None else None

    def reset(self) -> None:
        """Forget the memoized reference solve (tests / a new reference)."""
        self._ref_result = None
        self._ref_error = None

    def _emit(self, event: dict) -> None:
        logger.info(
            "wcs_bootstrap %s", {k: event[k] for k in sorted(event) if k != "event"}
        )
        if self.telemetry_sink is not None:
            try:
                self.telemetry_sink(event)
            except Exception:  # telemetry must never fail a stack
                logger.debug("wcs_bootstrap telemetry sink raised", exc_info=True)

    # -- rungs ------------------------------------------------------------

    def bootstrap_reference(self, reference: np.ndarray) -> WCSBootstrapResult:
        """Restricted quad-hash solve of the REFERENCE frame (memoized).

        Seed comes from the header RA/DEC (task item 2).  Success is cached;
        a failure is ALSO cached (the solver is deterministic — the same
        reference fails identically, and re-solving every frame would burn
        the ladder budget) and the typed error re-raised.  One bootstrapper
        serves ONE reference frame; :meth:`reset` clears the memoization
        for a new reference (tests / a new stack).
        """
        if self._ref_error is not None:
            raise self._ref_error
        if self._ref_result is not None:
            return self._ref_result
        if self.seed is None:
            error = WCSBootstrapError(
                "wcs_seed_missing",
                "wcs bootstrap: no header RA/DEC seed available — cannot "
                "anchor the restricted solve",
            )
            self._ref_error = error
            self._emit(telemetry_event(status="failed", reason=error.reason))
            raise error
        started = time.perf_counter()
        try:
            solution = solve_plate_quadhash(
                reference,
                self._catalog.stars,
                seed=self.seed,
                params=self.params,
                catalog_id=getattr(self._catalog, "catalog_id", "injected"),
            )
        except WCSBootstrapError as exc:
            self._ref_error = exc
            self._emit(
                telemetry_event(
                    status="failed",
                    reason=exc.reason,
                    stats={"wall_ms": round((time.perf_counter() - started) * 1000.0, 1)},
                )
            )
            raise
        result = WCSBootstrapResult(
            wcs=solution.wcs,
            solution=solution,
            stats=_stats_from_solution(solution),
        )
        self._ref_result = result
        self._emit(
            telemetry_event(
                status="solved",
                stats={
                    **result.stats,
                    "wall_ms": round((time.perf_counter() - started) * 1000.0, 1),
                },
            )
        )
        return result

    def register_pair(
        self, ref: np.ndarray, mov: np.ndarray
    ) -> tuple[np.ndarray, WCSBootstrapResult, PlateSolution]:
        """Rung 2 registration: solve ref (once) + mov, compose the affine.

        Returns ``(affine_2x3 mov->ref, reference_result, mov_solution)``.
        Raises :class:`WCSBootstrapError` with the reference failure reason
        when the reference solve already failed (memoized) — the ladder
        falls through to PC.
        """
        ref_result = self.bootstrap_reference(ref)
        mov_solution = solve_plate_quadhash(
            mov,
            self._catalog.stars,
            seed=self.seed,
            params=self.params,
            catalog_id=getattr(self._catalog, "catalog_id", "injected"),
        )
        affine = affine_from_wcs_pair(
            ref_result.wcs, mov_solution.wcs, np.asarray(mov).shape[-2:]
        )
        return affine, ref_result, mov_solution

    def relative_wcs_for_frame(self, matrix_2x3: np.ndarray) -> WCS | None:
        """Per-frame relative WCS from the existing affine (task item 2).

        None while the reference WCS is not solved (no plate-solve call is
        triggered here — the ladder ordering contract, task T5).
        """
        if self._ref_result is None:
            return None
        return relative_wcs(self._ref_result.wcs, matrix_2x3)
