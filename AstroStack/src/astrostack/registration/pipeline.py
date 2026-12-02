"""Registration pipeline: star-based primary + phase-correlation last resort.

Registration ladder (plan v5 §2.3, adjudication 25 ruling 1):

1. star triangle matching + RANSAC affine (primary, ``star_alignment.py``)
2. relaxed-floor retries (coarse -> full-resolution cascade in
   ``_register_stars``)
3. WCS / restricted plate-solve bootstrap (``wcs_bootstrap.py``, card 34):
   only from the star-failure branch — the REFERENCE is plate-solved once
   (memoized, header RA/DEC seed) and a failing frame is registered by
   solving IT against the same catalog and composing the two WCSs; a
   star-match success never triggers a plate solve (task T5 ordering)
4. hierarchical phase correlation, translation-only, LAST RESORT
   (``phase.py``) — accepted only when the peak/secondary ratio >= 1.5 and
   the response z-score > 0; metadata flags ``translation_only: True``,
   confidence capped < 0.5; skipped when the failed star attempt shows a
   candidate rotation > 2°
5. reject with a typed reason (``pc_flat_field``, ``pc_no_peak``,
   ``pc_ratio_below_gate``, ``pc_shift_out_of_bounds``) — a frame that fails
   every rung is never stacked (``register_image_list`` returns it as a
   documented reject entry, never a silent ``(0, 0)`` pin).

``method="dft"`` forces rung 4 directly (single call, no star attempt).
Transformations are applied to full-resolution imagery with proper handling
of coordinate spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from astrostack.errors import PCRegistrationError, StackError, WCSBootstrapError
from .phase import PCParams, estimate_pc_translation
from .star_alignment import (
    StarCandidate,
    detect_stars,
    build_triangle_patterns,
    match_triangles,
    compute_affine_transform,
)
from .distortion import DistortionModel, apply_distortion_correction
# Card 85: WCSBootstrapper/relative_wcs come from .wcs_bootstrap — imported
# LAZILY at the call site (line ~416) and as string annotations only, so
# importing this module does not pull the plate-solving chain (~0.9 s of
# every run's startup).  Do not re-add a module-level edge here.


def _relative_wcs(ref_wcs, affine):
    """Lazy forwarder to ``wcs_bootstrap.relative_wcs`` (card 85)."""
    from .wcs_bootstrap import relative_wcs

    return relative_wcs(ref_wcs, affine)

# CAP-EXCEED(file>400): one contract module for ladder + star matcher + warp
# plumbing (pre-existing size; +90 LOC for the PC last-resort rung, card 41
# A.5 — the ladder branches must see the same _apply_affine the star path
# warps with).
logger = logging.getLogger(__name__)

_WARNED_KEYS: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    """Log one degraded-path warning per process.

    Registration runs per frame, so a missing fast path would otherwise
    emit hundreds of identical lines; the first one is the actionable one.
    """
    if key in _WARNED_KEYS:
        return
    _WARNED_KEYS.add(key)
    logger.warning(message, *args)


class RegistrationMethod(str, Enum):
    """Available registration algorithms."""

    DFT = "dft"
    STAR_BASED = "star"
    WCS = "wcs"
    HYBRID = "hybrid"
    AUTO = "auto"


# PC ladder-run parameters (card 41 A.6: levels (4,1), fine_window 8,
# refine_order 32, guizar1d, hann True, peak_ratio_min 1.5, saturation_mask
# False, max_shift_frac 0.5, plane green).
DEFAULT_PC_PARAMS = PCParams()

# Rotation veto (card 28 §7.6, Q15 provisional): a failed star candidate
# with |rot| beyond this means the field is rotating — translation-only PC
# output would smear stars, so PC is skipped and the failure propagates.
PC_ROTATION_VETO_DEG = 2.0

# PC confidence cap (card 41 A.5.2 "capped < 0.5"): downstream plausibility
# gates must treat PC results as low-confidence telemetry, never as a
# star-grade solution.
PC_CONFIDENCE_CAP = 0.49


class _ImplausibleStarTransform(ValueError):
    """Star solution failed the plausibility guard.

    Carries the rejected candidate's rotation so the ladder can apply the
    2° veto before attempting phase correlation (card 41 A.5.3).
    """

    def __init__(self, message: str, rotation_deg: float):
        super().__init__(message)
        self.rotation_deg = float(rotation_deg)


@dataclass
class RegistrationResult:
    """Result of image registration."""

    registered_image: Optional[np.ndarray]
    translation: Tuple[float, float]
    transform_matrix: Optional[np.ndarray] = None
    correlation_peak: float = 1.0
    confidence: float = 1.0
    method: RegistrationMethod = RegistrationMethod.DFT
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def register_images(
    ref: np.ndarray,
    mov: np.ndarray,
    method: RegistrationMethod | str = RegistrationMethod.AUTO,
    apply_distortion: bool = False,
    distortion_model: Optional[DistortionModel] = None,
    downscale_for_estimation: int = 1,
    return_matrix: bool = False,
    use_gpu: bool = False,
    catalog_pixels: np.ndarray | None = None,
    wcs_bootstrapper: Optional[WCSBootstrapper] = None,
    warp: bool = True,
) -> RegistrationResult:
    """Register a moving image onto a reference image.

    Parameters
    ----------
    ref : np.ndarray
        Reference image (2D or 3D).
    mov : np.ndarray
        Moving image to align (same shape as ref).
    method : RegistrationMethod or str
        "star" for triangle matching (primary), "dft" for the phase-
        correlation last-resort rung (forced, no star attempt), "hybrid"/
        "auto" (default) for the full ladder: star matching first, then the
        WCS plate-solve rung (when ``wcs_bootstrapper`` is provided) and one
        phase-correlation attempt when the star path fails (2° rotation
        veto applies, see module docstring).
    apply_distortion : bool
        If True and distortion_model is provided, correct distortion.
    distortion_model : DistortionModel, optional
        Distortion model to apply (requires apply_distortion=True).
    downscale_for_estimation : int
        Downscale factor for initial alignment estimation (speeds up star detection).
    return_matrix : bool
        If True, include the full 3x3 transformation matrix in result.
    use_gpu : bool
        Use GPU acceleration if available.
    wcs_bootstrapper : WCSBootstrapper, optional
        Card 34 rung 2 (restricted quad-hash plate solve).  Only consulted
        on the star-failure branch (ladder ordering, task T5): it solves the
        reference once (header RA/DEC seed) and registers the failing frame
        through the composed WCS affine.  With a solved reference WCS, every
        star-registered frame also carries a per-frame relative WCS in
        ``metadata["relative_wcs"]`` (composed from the existing affine —
        no plate solve is triggered on the success path).

    Returns
    -------
    RegistrationResult
        Registered image plus alignment metadata.

    Raises
    ------
    astrostack.errors.PCRegistrationError
        When the phase-correlation rung is reached and fails its gates
        (typed reasons; never a silent ``(0, 0)``).
    """
    if isinstance(method, str):
        method = RegistrationMethod(method)

    ref = np.asarray(ref)
    mov = np.asarray(mov)

    if ref.shape != mov.shape:
        raise ValueError(f"Images must have identical shapes: {ref.shape} vs {mov.shape}")

    # Apply distortion correction if requested
    if apply_distortion and distortion_model is not None:
        mov = apply_distortion_correction(mov, distortion_model)

    if method == RegistrationMethod.DFT:
        # Rung 4 forced: PC only, no star attempt (card 41 A.5.1).
        return _register_phase(
            ref, mov, DEFAULT_PC_PARAMS, reason="forced", use_gpu=use_gpu, warp=warp
        )

    if method in (RegistrationMethod.AUTO, RegistrationMethod.HYBRID):
        # Full ladder (card 41 A.5.2/A.5.3 + card 34 rung 2): star primary;
        # on failure the WCS plate-solve rung (when wired) and then one PC
        # attempt with the 2° candidate-rotation veto.  PC failures raise
        # their typed reason — never a silent (0, 0) pin.  The star path is
        # called with return_matrix=True so a solved reference WCS can emit
        # the per-frame relative WCS from the affine; the caller's flag is
        # honoured afterwards.
        try:
            result = _register_stars(
                ref, mov, downscale_for_estimation, True, use_gpu,
                catalog_pixels=catalog_pixels,
                warp=warp,
            )
        except _ImplausibleStarTransform as exc:
            if wcs_bootstrapper is not None:
                wcs_result = _try_wcs_rung(
                    ref, mov, wcs_bootstrapper, reason="plausibility_failed"
                )
                if wcs_result is not None:
                    return wcs_result
            if abs(exc.rotation_deg) > PC_ROTATION_VETO_DEG:
                raise
            return _register_phase(
                ref, mov, DEFAULT_PC_PARAMS, reason="plausibility_failed",
                use_gpu=use_gpu, warp=warp,
            )
        except ValueError:
            if wcs_bootstrapper is not None:
                wcs_result = _try_wcs_rung(
                    ref, mov, wcs_bootstrapper, reason="star_match_failed"
                )
                if wcs_result is not None:
                    return wcs_result
            return _register_phase(
                ref, mov, DEFAULT_PC_PARAMS, reason="star_match_failed",
                use_gpu=use_gpu, warp=warp,
            )
        if wcs_bootstrapper is not None and result.transform_matrix is not None:
            # Per-frame relative WCS via the existing affine (task item 2).
            # Deliberately NO plate-solve call here: reference_wcs is only
            # read when a previous rung already solved it (task T5).
            relative = wcs_bootstrapper.relative_wcs_for_frame(
                np.asarray(result.transform_matrix, dtype=float)[:2]
            )
            if relative is not None:
                result.metadata["relative_wcs"] = relative
        if not return_matrix:
            result.transform_matrix = None
        return result

    if method == RegistrationMethod.STAR_BASED:
        return _register_stars(
            ref, mov, downscale_for_estimation, return_matrix, use_gpu,
            catalog_pixels=catalog_pixels,
            warp=warp,
        )

    raise ValueError(f"Unknown registration method: {method}")


def correction_matrix_to_source_map(
    matrix: np.ndarray, scale: float = 1.0
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Convert a mov->ref correction affine into the ref->mov sampling map.

    The star rung (``compute_affine_transform``) fits moving points onto
    reference points, so ``transform_matrix`` is the mov->ref CORRECTION:
    for a measured displacement ``d`` its translation is ``t = -d``
    (synthetic control 2026-11-13, ``scripts/diag_star_matrix_20261113.py``;
    same convention as ``_register_phase``, pinned by
    ``test_pc_wrap_sign_end_to_end``).  The tile and fused warps sample
    ``source = source_map . output`` (output->source map, audit B-P1), i.e.
    they need the INVERSE of the correction.

    ``scale`` converts superpixel coordinates to full-resolution sensor
    coordinates: with ``p_full = scale * p_sp`` an affine map transforms as
    ``D M D^-1`` (translations multiplied by ``scale``, linear part kept),
    so the inverse is taken in superpixel space and only its translation is
    scaled afterwards.

    Raises :class:`~astrostack.errors.StackError` on a degenerate linear
    part instead of silently downgrading to translation-only.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise StackError(
            f"Star affine is not a finite 3x3 matrix (shape={m.shape}); "
            "refusing to build a source map from it."
        )
    det = float(np.linalg.det(m[:2, :2]))
    if abs(det) < 0.1:
        raise StackError(
            f"Degenerate star affine (det={det!r}): refusing to invert a "
            "near-singular correction matrix into a source map."
        )
    inv = np.linalg.inv(m)
    return (
        (float(inv[0, 0]), float(inv[0, 1]), float(inv[0, 2]) * scale),
        (float(inv[1, 0]), float(inv[1, 1]), float(inv[1, 2]) * scale),
    )


def affine_star_support(
    ref_stars: List[StarCandidate],
    mov_stars: List[StarCandidate],
    source_map: np.ndarray,
    tol: float = 1.0,
) -> Tuple[int, float]:
    """Count reference stars confirmed by the sampling map at sub-pixel accuracy.

    ``source_map`` maps output (reference) coordinates to moving-frame
    coordinates.  A transform is REAL when many independent reference stars
    land within ``tol`` px of a detected moving star; a self-consistent
    wrong solution (aliased sparse field) is confirmed by few stars no
    matter how many triangle matches repeat them (the same reasoning as
    ``_affine_inlier_stats`` but over ALL detected stars, not matched
    pairs).  Measured on NGC7293 2026-11-13
    (``scripts/diag_guard_reject_20261113.py``): real matrices show 53-54 %
    support (>= 50 of 100 stars < 1 px) while the degenerate phase
    translation (0, 0) shows 0-4 %.

    Returns ``(n_confirmed, fraction)``.
    """
    if not ref_stars or not mov_stars:
        return 0, 0.0
    m = np.asarray(source_map, dtype=np.float64)
    if m.shape != (2, 3) and m.shape != (3, 3):
        return 0, 0.0
    lin = np.asarray(m[:2, :2], dtype=np.float64)
    tr = np.asarray(m[:2, 2], dtype=np.float64)
    ref = np.array([(s.x, s.y) for s in ref_stars], dtype=np.float64)
    mov = np.array([(s.x, s.y) for s in mov_stars], dtype=np.float64)
    if len(ref) == 0 or len(mov) == 0:
        return 0, 0.0
    # Sample the moving frame where each reference star claims its content
    # lives, then take the nearest detected moving star.
    sampled = ref @ lin.T + tr
    diff = sampled[:, None, :] - mov[None, :, :]
    nearest2 = (diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]).min(axis=1)
    n_confirmed = int(np.count_nonzero(nearest2 <= tol * tol))
    return n_confirmed, float(n_confirmed / len(ref))


def _try_wcs_rung(
    ref: np.ndarray,
    mov: np.ndarray,
    bootstrapper: WCSBootstrapper,
    *,
    reason: str,
) -> Optional[RegistrationResult]:
    """Attempt ladder rung 3 (card 34); None (loud-logged) on typed failure.

    Every :class:`~astrostack.errors.WCSBootstrapError` is caught here — the
    typed reason is logged and the caller falls through to the PC last
    resort (task T3: the stack continues WITHOUT WCS, never a silent skip).
    """
    try:
        return _register_via_wcs(ref, mov, bootstrapper, reason=reason)
    except WCSBootstrapError as exc:
        logger.warning(
            "wcs bootstrap rung failed [%s]: %s -- falling through to "
            "phase correlation",
            exc.reason,
            exc,
        )
        return None


def _register_via_wcs(
    ref: np.ndarray,
    mov: np.ndarray,
    bootstrapper: WCSBootstrapper,
    *,
    reason: str,
) -> RegistrationResult:
    """Ladder rung 3 (card 34): WCS registration via restricted plate solve.

    The bootstrapper solves the REFERENCE once (memoized, header RA/DEC
    seed) and the moving frame against the same catalog, then composes the
    two WCSs into the mov->ref affine (star-path matrix convention, so
    ``_apply_affine`` and ``translation`` match the other rungs).  Every
    solver failure raises :class:`~astrostack.errors.WCSBootstrapError` with
    a typed reason — :func:`_try_wcs_rung` catches it for the ladder.
    """
    import time

    started = time.perf_counter()
    affine, ref_result, mov_solution = bootstrapper.register_pair(ref, mov)
    wall_ms = (time.perf_counter() - started) * 1000.0
    matrix = np.vstack((affine, np.array([0.0, 0.0, 1.0])))
    registered = _apply_affine(mov, matrix)
    stats = dict(ref_result.stats)
    stats.update(
        mov_quads_matched=int(mov_solution.quads_matched),
        mov_rms_arcsec=round(float(mov_solution.rms_arcsec), 4),
    )
    logger.info(
        "wcs rung accepted [reason=%s]: quads=%d rms=%.3f\" mov_rms=%.3f\" "
        "wall_ms=%.1f",
        reason,
        stats.get("quads_matched", -1),
        float(stats.get("rms_arcsec", float("nan"))),
        float(stats.get("mov_rms_arcsec", float("nan"))),
        wall_ms,
    )
    return RegistrationResult(
        registered_image=registered,
        translation=(float(affine[0, 2]), float(affine[1, 2])),
        transform_matrix=matrix,
        correlation_peak=1.0,
        confidence=float(mov_solution.confidence),
        method=RegistrationMethod.WCS,
        metadata={
            "wcs": True,
            "wcs_reason": reason,
            "relative_wcs": _relative_wcs(ref_result.wcs, affine),
            **stats,
        },
    )


def register_image_list(
    images: list,
    ref_index: int = 0,
    method: str = "auto",
    progress_callback=None,
    use_gpu: bool = False,
    wcs_bootstrapper: Optional[WCSBootstrapper] = None,
):
    """Register a list of images to a reference image.
    
    Parameters
    ----------
    images : list
        List of numpy arrays
    ref_index : int
        Index of reference image
    method : str
        Registration method ("dft", "star", "auto", "hybrid")
    progress_callback : callable, optional
        Progress callback function
    use_gpu : bool
        Use GPU acceleration if available
        
    Returns
    -------
    tuple
        (registered_images, translations)

    Reject contract (card 41 A.5.4 / card 28 §10.3): a frame that fails
    every ladder rung is a documented REJECT entry — the reason is logged,
    the frame is NOT added to ``registered_images`` (it is never stacked
    unaligned), and ``translations`` carries a ``None`` sentinel at that
    position for the caller to filter.  No silent ``(0, 0)`` pin.
    """
    if len(images) < 1:
        raise ValueError("Need at least 1 image")

    ref = images[ref_index]
    registered = [ref.copy()]  # Reference stays as-is
    translations: list = [(0.0, 0.0)]

    for i, mov in enumerate(images):
        if i == ref_index:
            continue

        if progress_callback:
            progress_callback(f"Registration {i+1}/{len(images)}", i / len(images))

        try:
            result = register_images(
                ref, mov,
                method=method,
                return_matrix=False,
                use_gpu=use_gpu,
                wcs_bootstrapper=wcs_bootstrapper,
            )
            registered.append(result.registered_image)
            translations.append(result.translation)
        except Exception as e:
            import logging
            logging.warning(f"Registration rejected for frame {i}: {e}")
            # Documented reject entry: no image, None sentinel (card 41 A.5.4).
            translations.append(None)

    return registered, translations


def _select_registration_method(img: np.ndarray) -> RegistrationMethod:
    """Return the robust default registration method for astro frames."""
    return RegistrationMethod.STAR_BASED


def _register_stars(
    ref: np.ndarray,
    mov: np.ndarray,
    downscale: int = 1,
    return_matrix: bool = False,
    use_gpu: bool = False,
    catalog_pixels: np.ndarray | None = None,
    warp: bool = True,
) -> RegistrationResult:
    """Register using star detection and triangle matching.

    Two stages when ``downscale > 1``:
    1. Coarse estimate on downscaled frames (fast, tolerance a few px).
    2. Full-resolution refinement with a tight RANSAC threshold — the
       coarse matrix maps star coordinates back to full-res coordinates
       with up to ±downscale/2 px quantisation error, which would otherwise
       smear every star in the stack by a visible fraction of its diameter.
    """
    def _try(ds: int, ransac_threshold: float = 2.0):
        from .star_alignment import match_triangles_ransac_stars

        if ds > 1:
            r = ref[::ds, ::ds]
            m = mov[::ds, ::ds]
        else:
            r = ref
            m = mov
        r_stars = detect_stars(r)
        m_stars = detect_stars(m)
        if len(r_stars) < 3 or len(m_stars) < 3:
            return None
        # RANSAC inlier floor. Kept at the original values: a 4-star field
        # has at most 4 unique pairs, and lowering the floor for sparse
        # fields let a wrong 5-pair fit through (rotation-gate regression).
        n_common = min(len(r_stars), len(m_stars))
        min_inliers = 4 if 8 <= n_common < 12 else 6
        matrix, confidence, matches = match_triangles_ransac_stars(
            r_stars,
            m_stars,
            min_inliers=min_inliers,
            ransac_threshold=ransac_threshold,
        )
        if matrix is None:
            return None
        # Scale back to full resolution
        if ds > 1:
            matrix = np.array(matrix, dtype=np.float64, copy=True)
            matrix[0, 2] *= ds
            matrix[1, 2] *= ds
        return matrix, confidence, ds, r_stars, m_stars, matches

    attempt = _try(downscale)
    if attempt is None and downscale > 1:
        attempt = _try(1)
    if attempt is None:
        # Ladder rungs 3 (WCS plate solve, card 34) and 4 (PC last resort)
        # are attempted by register_images when this propagates under
        # AUTO/HYBRID (card 41 A.5.2).
        raise ValueError("Insufficient stars for triangle matching; registration failed.")

    matrix, confidence, used_ds, r_stars, m_stars, matches = attempt

    def _affine_support(mat, ref_s, mov_s, match_list, tol: float = 1.0) -> int:
        """Count matched star pairs consistent with ``mat`` at full res.

        Triangle matching on sparse fields is ambiguous — a repeating or
        aliased pattern can produce a self-consistent WRONG solution that
        beats the right one in a coarse stage (loose px tolerance).  The
        correct tiebreak is inlier SUPPORT, not agreement with the coarse
        guess (the old consistency gate vetoed the true solution).
        """
        stats = _affine_inlier_stats(mat, ref_s, mov_s, match_list, tol)
        return stats[0]

    def _affine_inlier_stats(mat, ref_s, mov_s, match_list, tol: float = 1.0):
        """Return (n_consistent_star_pairs, median_residual_px) for a matrix.

        ``n`` counts UNIQUE matched star pairs (deduplicated — triangle
        matches repeat the same pair across many triangles) whose
        transformed position lands within ``tol`` px of the reference star.
        A real transform (even with strong field rotation) is confirmed by
        MANY distinct stars at sub-pixel residual; a wrong correspondence
        is confirmed by few stars no matter how many triangles repeat them.
        """
        if mat is None:
            return -1, float("inf")
        m = np.asarray(mat, dtype=float)
        if isinstance(match_list, np.ndarray):
            if match_list.size == 0:
                return 0, float("inf")
            r_idx = match_list[:, 0]
            m_idx = match_list[:, 1]
            r_xy = np.array([(ref_s[i].x, ref_s[i].y) for i in r_idx], dtype=np.float64)
            m_xy = np.array([(mov_s[i].x, mov_s[i].y) for i in m_idx], dtype=np.float64)
            pred_x = m[0, 0] * m_xy[:, 0] + m[0, 1] * m_xy[:, 1] + m[0, 2]
            pred_y = m[1, 0] * m_xy[:, 0] + m[1, 1] * m_xy[:, 1] + m[1, 2]
            res_vals = np.hypot(r_xy[:, 0] - pred_x, r_xy[:, 1] - pred_y)
            inliers = res_vals[res_vals <= tol]
            if inliers.size == 0:
                return 0, float("inf")
            return int(inliers.size), float(np.median(inliers))
        residuals: dict[tuple[int, int], float] = {}
        for match in match_list:
            ref_ids = match.ref_triangle.star_indices
            mov_ids = match.mov_triangle.star_indices
            for ri, mi in zip(ref_ids, mov_ids):
                mx = m[0, 0] * mov_s[mi].x + m[0, 1] * mov_s[mi].y + m[0, 2]
                my = m[1, 0] * mov_s[mi].x + m[1, 1] * mov_s[mi].y + m[1, 2]
                r = float(np.hypot(ref_s[ri].x - mx, ref_s[ri].y - my))
                key = (ri, mi)
                if key not in residuals or r < residuals[key]:
                    residuals[key] = r
        if not residuals:
            return 0, float("inf")
        inliers = sorted(r for r in residuals.values() if r <= tol)
        median = float(np.median(inliers)) if inliers else float("inf")
        return len(inliers), median

    # Full-resolution refinement: re-match at ds=1 with a tight inlier gate.
    # Each candidate is scored by its inlier support on both match sets;
    # the stronger solution wins, so a wrong coarse match cannot veto the
    # correct refined one.
    final_stars = (r_stars, m_stars, matches)
    if used_ds > 1:
        refine = _try(1, ransac_threshold=1.0)
        if refine is not None:
            r_matrix, r_conf, _, rr_stars, rm_stars, r_matches = refine
            sup_coarse = max(
                _affine_support(matrix, r_stars, m_stars, matches),
                _affine_support(matrix, rr_stars, rm_stars, r_matches),
            )
            sup_refine = max(
                _affine_support(r_matrix, r_stars, m_stars, matches),
                _affine_support(r_matrix, rr_stars, rm_stars, r_matches),
            )
            if sup_refine >= sup_coarse and sup_refine > 0:
                matrix, confidence, used_ds = r_matrix, r_conf, 1
                final_stars = (rr_stars, rm_stars, r_matches)
    # Full-field star polish across ALL detected stars (not only top-30 triangle
    # vertices): anchors corners tightly on strongly rotated Alt-Az frames.
    try:
        from scipy.spatial import cKDTree
        from .star_alignment import _apply_affine_to_points, _estimate_affine_from_points

        rr_s, mm_s, _ = final_stars
        if len(rr_s) >= 6 and len(mm_s) >= 6:
            r_pts_all = np.array([(s.x, s.y) for s in rr_s], dtype=np.float64)
            m_pts_all = np.array([(s.x, s.y) for s in mm_s], dtype=np.float64)
            pred_all = _apply_affine_to_points(m_pts_all, np.asarray(matrix, dtype=np.float64))
            dists_all, nn_idx = cKDTree(r_pts_all).query(pred_all, distance_upper_bound=1.5)
            used_r: dict[int, tuple[int, float]] = {}
            for mi_idx, (ri_idx, d_val) in enumerate(zip(nn_idx, dists_all)):
                if not np.isfinite(d_val) or ri_idx >= len(r_pts_all):
                    continue
                if ri_idx not in used_r or d_val < used_r[ri_idx][1]:
                    used_r[ri_idx] = (mi_idx, float(d_val))
            if len(used_r) >= 6:
                src_p = m_pts_all[[v[0] for v in used_r.values()]]
                dst_p = r_pts_all[list(used_r.keys())]
                polished = _estimate_affine_from_points(src_p, dst_p)
                if polished is not None and np.isfinite(polished).all():
                    p_lin = polished[:2, :2]
                    p_det = float(np.linalg.det(p_lin))
                    p_scale = float(np.sqrt(max(p_det, 0.0)))
                    if 0.95 <= p_scale <= 1.05 and p_det > 0.0:
                        res_before = np.median([v[1] for v in used_r.values()])
                        res_after = np.median(np.linalg.norm(_apply_affine_to_points(src_p, polished) - dst_p, axis=1))
                        if res_after <= max(res_before, 1.0):
                            matrix = polished
    except Exception:
        pass

    # Sanity-check the transform using image-center displacement, scale isotropy,
    # and inlier consistency without an artificial 45 deg rotation cap (Alt-Az
    # sessions routinely span +/-180 deg across meridian/zenith crossings).
    m = np.asarray(matrix, dtype=float)
    if m.shape == (3, 3):
        linear = m[:2, :2]
        rot = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
        det = float(np.linalg.det(linear))
        scale = float(np.sqrt(max(det, 0.0)))
        sv = np.linalg.svd(linear, compute_uv=False)
        anisotropy = float(sv[0] / max(sv[1], 1e-12)) if len(sv) == 2 else 1.0
        h, w = ref.shape[:2]
        cx_out = float(m[0, 0] * (0.5 * w) + m[0, 1] * (0.5 * h) + m[0, 2])
        cy_out = float(m[1, 0] * (0.5 * w) + m[1, 1] * (0.5 * h) + m[1, 2])
        cdx = cx_out - 0.5 * w
        cdy = cy_out - 0.5 * h
        n_inl_chk, med_res_chk = _affine_inlier_stats(m, *final_stars, tol=2.0)
        if (
            det <= 0.0
            or scale < 0.95
            or scale > 1.05
            or anisotropy > 1.10
            or abs(cdx) > 0.8 * w
            or abs(cdy) > 0.8 * h
            or confidence < 0.05
            or (n_inl_chk >= 0 and n_inl_chk < 3)
            or (np.isfinite(med_res_chk) and med_res_chk > 2.5)
        ):
            raise _ImplausibleStarTransform(
                "Implausible star transform; registration failed.", rot
            )

    catalog_info = {}
    if catalog_pixels is not None:
        from .star_alignment import refine_with_catalog

        catalog_refine = refine_with_catalog(
            matrix, final_stars[0], final_stars[1], catalog_pixels
        )
        if catalog_refine is not None:
            candidate, info = catalog_refine
            if info["catalog_median_residual_px"] <= 1.5:
                matrix = candidate
                catalog_info = info

    # Apply transformation to full-resolution image unless matrix-only caller opts out
    registered = _apply_affine(mov, matrix) if warp else None

    # Consensus stats for downstream plausibility gates: a REAL transform
    # (even with strong field rotation) is confirmed by many matched star
    # pairs at sub-pixel residual; a wrong correspondence is confirmed by
    # few pairs with scattered residuals.
    n_inliers, median_residual = _affine_inlier_stats(
        matrix, *final_stars, tol=1.0
    )

    # Extract translation from matrix
    translation = (float(matrix[0, 2]), float(matrix[1, 2]))

    if not return_matrix:
        matrix = None

    return RegistrationResult(
        registered_image=registered,
        translation=translation,
        transform_matrix=matrix,
        correlation_peak=1.0,
        confidence=confidence,
        method=RegistrationMethod.STAR_BASED,
        metadata={
            "n_inliers": int(n_inliers),
            "median_residual_px": (
                float(median_residual) if np.isfinite(median_residual) else None
            ),
            **catalog_info,
        },
    )


def _register_phase(
    ref: np.ndarray,
    mov: np.ndarray,
    params: PCParams = DEFAULT_PC_PARAMS,
    *,
    reason: str,
    use_gpu: bool = False,
    warp: bool = True,
) -> RegistrationResult:
    """Ladder rung 4: hierarchical phase correlation, translation-only.

    Wraps :func:`astrostack.registration.phase.estimate_pc_translation`
    (CPU) or its GPU twin ``gpu.registration_gpu.pc_translation_batch``
    (when ``use_gpu`` and the GPU is available — no CPU downgrade: a GPU
    failure propagates, doctrine no-silent-fallback).  The result carries
    the peak/secondary ratio in ``correlation_peak`` (legacy constant 1.0
    repurposed, card 41 A.3), a confidence capped < 0.5 (card 41 A.5.2) and
    the PC metadata contract (card 28 §5).  PC gate failures raise
    :class:`~astrostack.errors.PCRegistrationError` — never a silent
    ``(0, 0)``.

    Sign convention (card 28 §7.9 A1 trap, verified empirically): the
    estimate is the MEASURED displacement ``d`` of mov content relative to
    ref.  The star path's matrix is the mov->ref CORRECTION
    (``t = -d`` — verified: ``compute_affine_transform`` returns
    ``t = -d`` for a known displacement, and ``_apply_affine`` warping
    ``cv2.warpAffine`` moves content by ``+t``), so ``_register_phase``
    negates the measured displacement EXACTLY ONCE when building
    ``transform_matrix`` / ``translation`` — the warped mov lands back on
    ref, pinned end-to-end by ``test_pc_wrap_sign_end_to_end``.

    The GPU twin runs the same (4, 1)/window-8/order-32 scheme; custom
    ``params`` dispatch to the CPU estimator (documented boundary, the GPU
    batch exposes no param surface yet).
    """
    import time

    started = time.perf_counter()
    if use_gpu:
        from astrostack.gpu.registration_gpu import pc_translation_batch

        records = pc_translation_batch(ref, mov, hann=params.hann)
        dx, dy, response, ratio = records[0]
        level_used, subpixel = 1, params.subpixel
        hann_effective = params.hann
        # The GPU batch reports raw gate evidence; enforce the same gates the
        # CPU estimator enforces internally (typed reasons, no silent pass).
        # ratio = inf (no positive secondary) dominates absolutely and passes
        # the formula; only NaN fails (mirrors phase.estimate_pc_translation).
        if np.isnan(ratio) or not np.isfinite((dx, dy, response)).all() or response <= 0:
            raise PCRegistrationError(
                "pc_no_peak", f"GPU record response_z={response!r}"
            )
        if ratio < params.peak_ratio_min:
            raise PCRegistrationError(
                "pc_ratio_below_gate",
                f"GPU record ratio={ratio:.3f} < {params.peak_ratio_min:g}",
            )
    else:
        estimate = estimate_pc_translation(ref, mov, params)
        dx, dy = estimate.dx, estimate.dy
        response = estimate.response_z
        ratio = estimate.peak_ratio
        level_used = estimate.level_used
        subpixel = estimate.subpixel_method
        hann_effective = estimate.hann
    wall_ms = (time.perf_counter() - started) * 1000.0

    conf = min(
        1.0,
        0.5 * float(ratio) + 0.5 * min(1.0, float(response) / 10.0),
    )
    conf = min(conf, PC_CONFIDENCE_CAP)

    # mov->ref correction (star-path contract): the measured displacement is
    # negated exactly once here; _apply_affine's warp then moves the content
    # by -d, landing mov back on ref (card 28 §7.9, golden vector 10).
    matrix = np.array([[1.0, 0.0, -float(dx)], [0.0, 1.0, -float(dy)]])
    registered = _apply_affine(mov, matrix) if warp else None

    # Undersampling-bias telemetry (card 41 A.10.3): the accumulated table
    # is the Q9 debias evidence from real runs.
    logger.info(
        "pc accepted [reason=%s]: dx_frac=%.4f dy_frac=%.4f subpixel=%s "
        "ratio=%.3f response_z=%.2f hann=%s level=%d wall_ms=%.1f",
        reason,
        float(dx) / max(ref.shape[1], 1),
        float(dy) / max(ref.shape[0], 1),
        subpixel,
        float(ratio),
        float(response),
        hann_effective,
        level_used,
        wall_ms,
    )

    return RegistrationResult(
        registered_image=registered,
        # Correction contract (matches the star path): the caller applies
        # translation as "content moves +(dx, dy)".
        translation=(-float(dx), -float(dy)),
        transform_matrix=matrix,
        correlation_peak=float(ratio),
        confidence=float(conf),
        method=RegistrationMethod.DFT,
        metadata={
            "pc": True,
            "translation_only": True,
            "pc_response_z": float(response),
            "pc_level": int(level_used),
            "pc_subpixel": str(subpixel),
            "pc_hann": bool(hann_effective),
            "reason": reason,
        },
    )

def _translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate image by (dx, dy) pixels using Lanczos-4 interpolation.

    ``dx, dy`` is the *correction* (negated measured shift): content moves by
    ``+(dx, dy)``, matching :func:`_apply_affine` and Siril's resampling.
    """
    try:
        from astrostack.gpu.registration_gpu import translate_image as _fast_translate

        # Same convention: pass the correction straight through (no second
        # negation here — the only negation is in _register_dft, A1).
        return _fast_translate(img, dx, dy)
    except ImportError:
        pass  # Optional fast path absent on a CPU-only install.
    except Exception as exc:
        _warn_once(
            "translate_fast",
            "Fast translate failed (%s: %s); using the OpenCV Lanczos-4 "
            "path for the remaining frames.",
            type(exc).__name__,
            exc,
        )
    img = np.asarray(img)
    h, w = img.shape[:2]
    # Lanczos-4 via OpenCV for sharper sub-pixel translation
    try:
        import cv2

        # Same convention as the GPU helper: the correction moves content by
        # +(dx, dy), so warpAffine gets the matrix unchanged.
        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)
        if img.ndim == 2:
            return cv2.warpAffine(
                img.astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            out[..., c] = cv2.warpAffine(
                img[..., c].astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        return out.astype(img.dtype if img.dtype != np.float32 else np.float32)
    except ImportError:
        pass  # OpenCV not installed: scipy fallback below.
    except Exception as exc:
        _warn_once(
            "translate_cv2",
            "cv2.warpAffine translate failed (%s: %s); falling back to "
            "scipy spline order=3 (softer PSF).",
            type(exc).__name__,
            exc,
        )
    yy, xx = np.mgrid[0:h, 0:w]
    # Backward resampling consistent with the cv2 branch: the correction
    # moves content by +(dx, dy).
    x_in = xx.astype(np.float64) - dx
    y_in = yy.astype(np.float64) - dy
    if img.ndim == 2:
        return ndimage.map_coordinates(img, [y_in, x_in], order=3, mode='constant', cval=0.0)
    else:
        result = np.zeros_like(img)
        for c in range(img.shape[2]):
            result[..., c] = ndimage.map_coordinates(img[..., c], [y_in, x_in], order=3, mode='constant', cval=0.0)
        return result


def _apply_affine(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply 3x3 affine transformation to an image.

    ``matrix`` is the measured registration mapping ``x_mov = L·x_ref + t``.
    cv2/scipy warps map OUTPUT→INPUT coordinates, so the warp matrix is the
    inverse of the content transform: ``M = [L | t]`` gives content motion
    ``−t`` (matching :func:`_translate_image`) and rotation ``−θ`` for
    ``L = R(θ)``.

    Real-data bug fixed here (NGC 7293 chain): the old code used
    ``[L⁻¹ | L⁻¹·t]`` — with near-unity scale the translation looked
    correct, but the rotation was applied in the WRONG direction, leaving
    a 2×θ residual that smeared stars far from the field centre into
    diagonal trails (residual/true ratio measured at 2.03).
    """
    from scipy.ndimage import affine_transform

    img = np.asarray(img)
    h, w = img.shape[:2]

    linear = matrix[:2, :2]
    translation = matrix[:2, 2]

    # Guard against degenerate linear parts: silently dropping rotation/scale
    # would stack visibly rotated frames (doctrine 26 §5: no silent fallback).
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) < 0.1:
        raise StackError(
            f"Degenerate registration affine (det={det!r}): refusing to "
            "silently downgrade a similarity/affine transform to "
            "translation-only."
        )

    # Try Lanczos-4 via OpenCV for sharper results (Siril-grade interpolation)
    try:
        import cv2

        M = np.hstack([linear, translation[:, None]]).astype(np.float64)
        if img.ndim == 2:
            return cv2.warpAffine(
                np.asarray(img, dtype=np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ).astype(np.asarray(img).dtype if np.asarray(img).dtype != np.float32 else np.float32)
        out = np.zeros_like(img, dtype=np.float32)
        arr = np.asarray(img)
        for c in range(arr.shape[2]):
            out[..., c] = cv2.warpAffine(
                arr[..., c].astype(np.float32), M, (w, h),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        return out.astype(arr.dtype if arr.dtype != np.float32 else np.float32)
    except ImportError:
        pass  # OpenCV not installed: scipy affine_transform below.
    except Exception as exc:
        _warn_once(
            "affine_cv2",
            "cv2.warpAffine affine failed (%s: %s); falling back to "
            "scipy affine_transform order=3 (softer PSF).",
            type(exc).__name__,
            exc,
        )

    if img.ndim == 2:
        return affine_transform(img, linear, offset=translation, order=3, mode='constant', cval=0.0)
    else:
        result = np.zeros_like(img)
        for c in range(img.shape[2]):
            result[..., c] = affine_transform(
                img[..., c], linear, offset=translation, order=3, mode='constant', cval=0.0
            )
        return result
