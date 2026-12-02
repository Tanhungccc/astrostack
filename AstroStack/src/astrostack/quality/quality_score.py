"""
Image quality scoring for astrophotography.

Combines FWHM, SNR, and saturation metrics into overall quality score.
Reference: Siril quality.c - quality assessment
"""

import os
from pathlib import Path
import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass


def _rust_quality_shapes():
    """Return ``astrostack_core_rs.quality`` when enabled and built, else None."""
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None and hasattr(mod, "measure_star_shapes_and_fwhm"):
            return mod
    except Exception:
        pass
    import sys as _sys

    rs_py = Path(__file__).resolve().parents[3] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "quality", None)
            if mod is not None and hasattr(mod, "measure_star_shapes_and_fwhm"):
                return mod
        except Exception:
            return None
    return None


@dataclass
class QualityMetrics:
    """Individual quality metrics."""
    fwhm_pixels: float
    fwhm_score: float
    snr: float
    snr_score: float
    saturation: float
    saturation_score: float
    num_stars: int
    median_ab: float = 1.0
    median_ellipticity: float = 0.0
    theta_coh: float = 0.0
    central_ab: float = 1.0
    roundness_score: float = 1.0
    shape_n_stars: int = 0

    def __repr__(self):
        return (f"QualityMetrics(FWHM={self.fwhm_pixels:.2f}px, "
                f"a/b={self.median_ab:.2f}, coh={self.theta_coh:.2f}, "
                f"SNR={self.snr:.1f}, saturation={self.saturation*100:.1f}%)")


@dataclass(frozen=True)
class StarShapeSummary:
    """Summary of 2D PSF elongation and field coherence from local star stamps."""
    n_measured: int = 0
    median_ab: float = 1.0
    median_ellipticity: float = 0.0
    theta_coh: float = 0.0
    central_ab: float = 1.0
    roundness_score: float = 1.0


@dataclass
class QualityScore:
    """Overall image quality score."""
    score: float  # 0-100, higher is better
    metrics: QualityMetrics
    
    def __repr__(self):
        return f"QualityScore(score={self.score:.1f}/100, {self.metrics})"


def compute_fwhm_score(fwhm_pixels: float, ideal_fwhm: float = 2.5) -> float:
    """
    Compute FWHM quality score.
    
    Score = exp(-((FWHM - ideal_FWHM) / ideal_FWHM)^2)
    
    Parameters:
    - fwhm_pixels: measured FWHM in pixels
    - ideal_fwhm: ideal FWHM in pixels (typically 2-3 for well-sampled)
    
    Returns:
    - score in [0, 1]
    """
    if fwhm_pixels <= 0:
        return 0.0
    
    normalized_diff = (fwhm_pixels - ideal_fwhm) / ideal_fwhm
    score = np.exp(-(normalized_diff ** 2))
    
    return score


def compute_snr_score(snr: float, min_snr: float = 10.0, max_snr: float = 100.0) -> float:
    """
    Compute SNR quality score.
    
    Uses sigmoid scaling between min and max SNR.
    
    Parameters:
    - snr: signal-to-noise ratio
    - min_snr: SNR below which quality is poor
    - max_snr: SNR above which quality is excellent
    
    Returns:
    - score in [0, 1]
    """
    if snr <= 0:
        return 0.0
    
    # Sigmoid scaling
    # score = 1 / (1 + exp(-k * (snr - mid)))
    # Maps [min_snr, max_snr] -> [~0.1, ~0.9]
    
    mid_snr = (min_snr + max_snr) / 2
    k = 4.0 / (max_snr - min_snr)  # Steepness
    
    score = 1.0 / (1.0 + np.exp(-k * (snr - mid_snr)))
    
    return score


def compute_saturation_score(saturation: float, max_acceptable: float = 0.01) -> float:
    """
    Compute saturation quality score.
    
    Saturation is fraction of pixels at or near maximum value.
    
    Parameters:
    - saturation: fraction of saturated pixels (0-1)
    - max_acceptable: maximum acceptable saturation fraction
    
    Returns:
    - score in [0, 1]
    """
    if saturation <= max_acceptable:
        return 1.0
    
    # Linear penalty above threshold
    score = max(0.0, 1.0 - (saturation - max_acceptable) / (1.0 - max_acceptable))
    
    return score


def measure_image_snr(image: np.ndarray, num_stars: int = 50) -> float:
    """
    Measure median SNR from detected stars.
    
    Parameters:
    - image: input image
    - num_stars: number of stars to use
    
    Returns:
    - median SNR
    """
    from .star_detection import detect_and_refine_stars
    
    stars = detect_and_refine_stars(image, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=num_stars)
    
    if len(stars) == 0:
        return 0.0
    
    # Extract SNR values
    snr_values = [star.snr for star in stars if star.snr is not None and star.snr > 0]
    
    if len(snr_values) == 0:
        return 0.0
    
    return np.median(snr_values)


def image_normalized(image: np.ndarray) -> np.ndarray:
    """THE shared scorer-input normalisation (card 115): min/max to
    float64 — the exact expression ``compute_quality_score`` used
    internally.  Both quality scorers prepare their input through this,
    so the Powell refine and the fwhm stamps see IDENTICAL values (the
    GPU path previously fed its float32 prepared frame straight through
    and the refine converged differently: one star's centroid moved
    0.18 px and the median fwhm 3.77 -> 4.58)."""
    finite = np.asarray(image, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    else:
        lo, hi = 0.0, 1.0
    span = hi - lo
    if span > 0 and np.isfinite(span):
        return ((np.asarray(image, dtype=float) - lo) / span).astype(float)
    return np.zeros_like(np.asarray(image, dtype=float))


def median_fwhm_from_positions(image: np.ndarray, positions) -> float:
    """THE shared fwhm definition (card 112) — used by BOTH quality
    scorers (the CPU ``compute_quality_score`` and the GPU
    ``quality_gpu._score_from_stars``).

    Radial-profile FWHM per star via :func:`quality.fwhm.measure_fwhm_profile`,
    with the two selection rules the CPU path established (and the GPU
    path previously skipped, measuring 6 % narrower on the same stars):

    - saturated stars (brightness >= 0.98 of the normalisation ceiling)
      have clipped profiles and are dropped unless fewer than 3
      unsaturated ones remain;
    - the stamp is sized from the NEAREST-NEIGHBOUR distance and capped
      at 32 px — a fixed 32-px stamp also contains neighbouring stars on
      a crowded field and their light swells the radial profile (a
      10-star 64-px crop measured 11.6 px for stars that are really
      ~3 px wide).

    ``positions`` is ``[(x, y, brightness), ...]``; the median is taken
    over per-star FWHMs inside the 0.5-25 px range.
    """
    from .fwhm import measure_fwhm_profile
    from .star_detection import extract_star_image

    rs_q = _rust_quality_shapes()
    img_arr = np.asarray(image)
    if rs_q is not None and hasattr(rs_q, "median_fwhm_from_positions") and img_arr.ndim == 2 and len(positions) > 0:
        img64 = img_arr if img_arr.dtype == np.float64 else np.asarray(img_arr, dtype=np.float64)
        stars_arr = np.asarray(
            [(float(s[0]), float(s[1]), float(s[2])) for s in positions],
            dtype=np.float64,
        )
        return float(rs_q.median_fwhm_from_positions(img64, stars_arr))

    unsaturated = [s for s in positions if s[2] < 0.98]
    candidates = unsaturated if len(unsaturated) >= 3 else positions
    used = list(candidates[:20])
    coords = np.array([(s[0], s[1]) for s in used], dtype=np.float64).reshape(-1, 2)
    fwhm_values = []
    for index, star in enumerate(used):
        try:
            nearest = 32.0
            if len(coords) > 1:
                dist = np.hypot(
                    coords[:, 0] - coords[index, 0],
                    coords[:, 1] - coords[index, 1],
                )
                positive = dist[dist > 0]
                if positive.size:
                    nearest = float(positive.min())
            size = int(min(32, max(9, 2 * int(nearest // 2) + 1)))
            star_img, (cx, cy) = extract_star_image(
                image, star[0], star[1], size=size
            )
            fwhm = measure_fwhm_profile(star_img, (cx, cy))
            if 0.5 <= fwhm <= 25.0:
                fwhm_values.append(fwhm)
        except Exception:
            continue
    return float(np.median(fwhm_values)) if fwhm_values else 0.0


def _median_fwhm_from_stars(stars: list, image: np.ndarray) -> float:
    """Median FWHM from a pre-detected star list — the Star-object wrapper
    over the shared definition (:func:`median_fwhm_from_positions`)."""
    return median_fwhm_from_positions(
        image, [(s.x, s.y, s.brightness) for s in stars]
    )


def _median_snr_from_stars(stars: list) -> float:
    """Median SNR from pre-detected star list."""
    snr_values = [s.snr for s in stars if s.snr is not None and s.snr > 0]
    return float(np.median(snr_values)) if snr_values else 0.0


def measure_saturation(
    image: np.ndarray,
    threshold: float = 0.98,
    bit_depth: Optional[int] = None,
) -> float:
    """
    Measure fraction of saturated pixels.

    Parameters:
    - image: input image on its native scale (ADU, electrons, or [0, 1]).
      The function never rescales by ``image.max()``: dividing by the
      brightest pixel would move the goalposts so a single bright star
      hides real clipping elsewhere.
    - threshold: absolute saturation level in the image's own units when
      ``bit_depth`` is None; otherwise the fraction of the integer full
      scale (e.g. 0.98 of 65535 for 16-bit).
    - bit_depth: integer full-scale bits (8/12/14/16) used to derive the
      absolute ceiling as ``2**bit_depth - 1``.

    Returns:
    - fraction of saturated pixels
    """
    arr = np.asarray(image, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    if bit_depth is not None:
        if bit_depth <= 0:
            raise ValueError(f"bit_depth must be positive, got {bit_depth}")
        ceiling = float(2 ** int(bit_depth) - 1)
        level = threshold * ceiling
    elif float(np.nanmax(finite)) <= 1.0 and float(np.nanmin(finite)) >= 0.0:
        # Genuine [0, 1] data (e.g. a stretched preview): fractional level.
        level = threshold
    else:
        # Linear data: saturation means piled up at the sensor ceiling, not
        # at 98 % of whatever the brightest pixel happens to be.  Use a
        # high percentile of the finite data as the empirical ceiling so one
        # hot pixel cannot mask a clipped population.
        ceiling = float(np.percentile(finite, 99.99))
        level = threshold * ceiling if ceiling > 0 else threshold

    saturated = arr >= level
    saturated &= np.isfinite(arr)

    fraction = float(np.sum(saturated) / arr.size)

    return fraction


# Coherent trailing thresholds calibrated against Seestar S30 Pro NGC7293/C34 sessions:
# optical corner coma exhibits ab~1.20-1.32 with theta_coh~0.17-0.38; wind/tracking drift
# raises both central/median ab (>1.28) and coherent alignment (theta_coh > 0.55..0.95).
_WIND_COH_FLOOR = 0.55
_WIND_COH_SAT = 0.85
_WIND_AB_BASELINE = 1.28
_WIND_CENTER_AB_BASELINE = 1.26
_WIND_AB_SCALE = 0.14
_CORE_MASK_RADIUS_PX = 4.8
_ANNULUS_R_MIN_PX = 6.0
_ANNULUS_R_MAX_PX = 7.5
_STAMP_HALF_PX = 7
_YY_STAMP, _XX_STAMP = np.mgrid[
    -_STAMP_HALF_PX : _STAMP_HALF_PX + 1, -_STAMP_HALF_PX : _STAMP_HALF_PX + 1
]
_RR_STAMP = np.hypot(_YY_STAMP, _XX_STAMP)
_CORE_MASK = _RR_STAMP <= _CORE_MASK_RADIUS_PX
_ANNULUS_MASK = (_RR_STAMP >= _ANNULUS_R_MIN_PX) & (_RR_STAMP <= _ANNULUS_R_MAX_PX)


def compute_roundness_score(
    median_ab: float,
    theta_coh: float,
    *,
    central_ab: Optional[float] = None,
    n_measured: int = 0,
) -> float:
    """Penalize coherent wind/tracking trailing while sparing radial corner coma.

    Returns a multiplier in ``[0.10, 1.0]``.  Unmeasurable frames (``n_measured < 5``)
    or low-coherence frames (``theta_coh <= 0.55``, characteristic of optical corner coma)
    receive ``1.0`` (no penalty).
    """
    if n_measured < 5 or not np.isfinite(median_ab) or not np.isfinite(theta_coh):
        return 1.0
    coh_w = float(np.clip((theta_coh - _WIND_COH_FLOOR) / (_WIND_COH_SAT - _WIND_COH_FLOOR), 0.0, 1.0))
    if coh_w <= 0.0:
        return 1.0
    cab = float(central_ab) if (central_ab is not None and np.isfinite(central_ab)) else float(median_ab)
    excess = max(max(0.0, float(median_ab) - _WIND_AB_BASELINE), max(0.0, cab - _WIND_CENTER_AB_BASELINE) * 0.9)
    if excess <= 0.0:
        return 1.0
    penalty = float(np.exp(-((excess / _WIND_AB_SCALE) ** 2) * (0.5 + 1.5 * coh_w)))
    return float(max(0.10, min(1.0, penalty)))


def _patch_green_plane(sub: np.ndarray, cfa_pattern: Optional[str]) -> np.ndarray:
    """Extract luminance/green plane on a small 22x22 stamp for unbiased 2D moments."""
    if sub.ndim == 3:
        if sub.shape[0] == 3 and sub.shape[2] != 3:
            return np.asarray(sub[1], dtype=np.float32)
        return np.asarray(sub[..., 1], dtype=np.float32)
    if cfa_pattern:
        from astrostack.cfa import debayer_any_pattern

        return debayer_any_pattern(sub, cfa_pattern)[..., 1].astype(np.float32)
    return np.asarray(sub, dtype=np.float32)


def measure_star_shapes_from_fullres(
    image: np.ndarray,
    positions,
    small_shape: tuple[int, int],
    *,
    cfa_pattern: Optional[str] = None,
    sat_limit: Optional[float] = None,
    max_stars_measure: int = 120,
) -> StarShapeSummary:
    """Measure isolated 2D star elongation (a/b) and field axis coherence from local stamps.

    Zero full-frame copies and zero extra disk reads (Chronos D4): extracts only
    22x22 patches around candidate coordinates mapped back onto ``image``.
    """
    arr = np.asarray(image)
    if arr.ndim == 3:
        H, W = (arr.shape[1], arr.shape[2]) if (arr.shape[0] == 3 and arr.shape[2] != 3) else (arr.shape[0], arr.shape[1])
    elif arr.ndim == 2:
        H, W = arr.shape
    else:
        return StarShapeSummary()

    sh, sw = int(small_shape[0]), int(small_shape[1])
    if sh <= 0 or sw <= 0 or H < 24 or W < 24 or not positions:
        return StarShapeSummary()

    rs_q = _rust_quality_shapes()
    if rs_q is not None and arr.ndim == 2 and (
        cfa_pattern is None or str(cfa_pattern).strip().upper() in ("", "MONO", "NONE", "GRBG", "RGGB", "BGGR", "GBRG")
    ):
        arr32 = arr if arr.dtype == np.float32 else np.asarray(arr, dtype=np.float32)
        pos_arr = np.asarray(
            [
                (
                    float(star.x) if hasattr(star, "x") else float(star[0]),
                    float(star.y) if hasattr(star, "y") else float(star[1]),
                )
                for star in positions[:max_stars_measure]
            ],
            dtype=np.float64,
        ).reshape(-1, 2)
        res = rs_q.measure_star_shapes_and_fwhm(
            arr32,
            pos_arr,
            (sh, sw),
            cfa_pattern=cfa_pattern,
            sat_limit=sat_limit,
            max_stars_measure=int(max_stars_measure),
        )
        return StarShapeSummary(
            n_measured=int(res["n_measured"]),
            median_ab=float(res["median_ab"]),
            median_ellipticity=float(res["median_ellipticity"]),
            theta_coh=float(res["theta_coh"]),
            central_ab=float(res["central_ab"]),
            roundness_score=float(res["roundness_score"]),
        )

    sx = W / float(sw)
    sy = H / float(sh)

    # Estimate sky noise & saturation limit on a fast strided view (no full copy)
    if arr.ndim == 2:
        stride_view = np.asarray(arr[::4, ::4], dtype=np.float32)
    elif arr.shape[0] == 3 and arr.shape[2] != 3:
        stride_view = np.asarray(arr[1, ::4, ::4], dtype=np.float32)
    else:
        stride_view = np.asarray(arr[::4, ::4, 1], dtype=np.float32)
    fin_view = stride_view[np.isfinite(stride_view)]
    if fin_view.size == 0:
        return StarShapeSummary()
    sky_est = float(np.median(fin_view))
    sig_est = max(1.4826 * float(np.median(np.abs(fin_view - sky_est))), 1e-4)
    if sat_limit is None:
        max_est = float(np.max(fin_view))
        sat_limit = 52000.0 if max_est > 20000.0 else float("inf")

    rows: list[tuple[float, float, float, float]] = []
    half_crop = 10
    patch_span = 2 * half_crop + 2  # 22x22 preserves Bayer 2x2 parity alignment
    xx = _XX_STAMP.astype(np.float64)
    yy = _YY_STAMP.astype(np.float64)

    for star in positions[:max_stars_measure]:
        px_s = float(star.x) if hasattr(star, "x") else float(star[0])
        py_s = float(star.y) if hasattr(star, "y") else float(star[1])
        cx0 = int(round(px_s * sx))
        cy0 = int(round(py_s * sy))
        x0 = (cx0 - half_crop) & ~1
        y0 = (cy0 - half_crop) & ~1
        if x0 < 0 or y0 < 0 or x0 + patch_span > W or y0 + patch_span > H:
            continue
        if arr.ndim == 2:
            sub_raw = arr[y0 : y0 + patch_span, x0 : x0 + patch_span]
        elif arr.shape[0] == 3 and arr.shape[2] != 3:
            sub_raw = arr[:, y0 : y0 + patch_span, x0 : x0 + patch_span]
        else:
            sub_raw = arr[y0 : y0 + patch_span, x0 : x0 + patch_span, :]
        if not np.isfinite(sub_raw).all() or float(np.max(sub_raw)) >= sat_limit:
            continue
        g = _patch_green_plane(np.asarray(sub_raw, dtype=np.float32), cfa_pattern)
        sub_c = g[5:17, 5:17]
        iy, ix = np.unravel_index(int(np.argmax(sub_c)), sub_c.shape)
        px_c, py_c = 5 + ix, 5 + iy
        if (
            px_c < _STAMP_HALF_PX
            or py_c < _STAMP_HALF_PX
            or px_c + _STAMP_HALF_PX + 1 > patch_span
            or py_c + _STAMP_HALF_PX + 1 > patch_span
        ):
            continue
        patch = g[
            py_c - _STAMP_HALF_PX : py_c + _STAMP_HALF_PX + 1,
            px_c - _STAMP_HALF_PX : px_c + _STAMP_HALF_PX + 1,
        ].astype(np.float64)
        ann = patch[_ANNULUS_MASK]
        b_loc = float(np.median(ann))
        ann_sig = max(1.4826 * float(np.median(np.abs(ann - b_loc))), sig_est, 1e-4)
        sub = np.maximum(patch - b_loc, 0.0)
        pk = float(np.max(sub[5:10, 5:10]))
        if pk < 15.0 * ann_sig:
            continue
        w_m = np.where(_CORE_MASK & (sub > 0.12 * pk), sub, 0.0)
        s_w = float(np.sum(w_m))
        if s_w <= 0.0:
            continue
        mx = float(np.sum(w_m * xx) / s_w)
        my = float(np.sum(w_m * yy) / s_w)
        if max(abs(mx), abs(my)) > 3.2:
            continue
        dx, dy = xx - mx, yy - my
        ixx = float(np.sum(w_m * dx * dx) / s_w)
        iyy = float(np.sum(w_m * dy * dy) / s_w)
        ixy = float(np.sum(w_m * dx * dy) / s_w)
        tr = ixx + iyy
        disc = max(0.0, (ixx - iyy) ** 2 + 4.0 * ixy * ixy)
        lam1 = max(0.5 * (tr + np.sqrt(disc)), 1e-6)
        lam2 = max(0.5 * (tr - np.sqrt(disc)), 1e-6)
        ab = float(np.sqrt(lam1 / lam2))
        theta = float(np.degrees(0.5 * np.arctan2(2.0 * ixy, ixx - iyy)))
        rows.append((float(x0 + px_c) + mx, float(y0 + py_c) + my, ab, theta))

    if len(rows) < 5:
        if rows:
            med_ab = float(np.median([r[2] for r in rows]))
            return StarShapeSummary(
                n_measured=len(rows),
                median_ab=med_ab,
                median_ellipticity=max(0.0, 1.0 - 1.0 / med_ab),
                theta_coh=0.0,
                central_ab=med_ab,
                roundness_score=1.0,
            )
        return StarShapeSummary()

    abs_arr = np.array([r[2] for r in rows], dtype=np.float64)
    th_rad = np.deg2rad([r[3] for r in rows])
    coh = float(np.abs(np.mean(np.exp(2j * th_rad))))
    med_ab = float(np.median(abs_arr))
    c_abs = [
        r[2] for r in rows
        if abs(r[0] - 0.5 * W) < 0.30 * W and abs(r[1] - 0.5 * H) < 0.30 * H
    ]
    cen_ab = float(np.median(c_abs)) if c_abs else med_ab
    rnd = compute_roundness_score(med_ab, coh, central_ab=cen_ab, n_measured=len(rows))
    return StarShapeSummary(
        n_measured=len(rows),
        median_ab=med_ab,
        median_ellipticity=max(0.0, 1.0 - 1.0 / med_ab),
        theta_coh=coh,
        central_ab=cen_ab,
        roundness_score=rnd,
    )


def compute_quality_score(image: np.ndarray, ideal_fwhm: float = 2.5,
                         num_stars: int = 50,
                         pixel_scale: Optional[float] = None,
                         use_gpu: bool = False,
                         *,
                         fullres_image: Optional[np.ndarray] = None,
                         cfa_pattern: Optional[str] = None) -> QualityScore:
    """
    Compute overall image quality score.
    
    Combines FWHM, SNR, and saturation into 0-100 score.
    
    Formula:
    quality = 100 * fwhm_score * snr_score * saturation_score
    
    Parameters:
    - image: input image
    - ideal_fwhm: ideal FWHM in pixels
    - num_stars: number of stars for measurement
    - pixel_scale: plate scale in arcsec/pixel (optional)
    - use_gpu: use GPU acceleration if available
    
    Returns:
    - QualityScore object
    """
    from .fwhm import measure_image_fwhm
    
    # Normalize image to [0, 1] for consistent processing.  Star detection
    # and FWHM are scale-invariant, so the normalisation is only a display
    # convenience; saturation is measured on the *native* scale (A12).
    import numpy as _np

    image_norm = image_normalized(image)
    
    # CPU path (the legacy native-CUDA quality kernel was removed; GPU
    # image processing runs through the CuPy backends instead).
    # Detect all separation-filtered stars for true density/star_count while
    # refining only the brightest ``num_stars`` for FWHM/SNR estimation.
    from .star_detection import detect_and_refine_stars
    total_out: List[int] = []
    all_candidates: list = []
    stars = detect_and_refine_stars(image_norm, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=num_stars,
                                    refine=True, count_out=total_out,
                                    candidates_out=all_candidates)
    num_detected = total_out[0] if total_out else len(stars)

    # Measure 2D PSF elongation (a/b) and radial FWHM together when Rust core is available.
    shape_src = fullres_image if fullres_image is not None else image
    shape_candidates = all_candidates if all_candidates else stars
    rs_q = _rust_quality_shapes()
    shape_arr = np.asarray(shape_src)
    if (
        rs_q is not None
        and shape_arr.ndim == 2
        and image_norm.ndim == 2
        and shape_candidates
        and (
            cfa_pattern is None
            or str(cfa_pattern).strip().upper() in ("", "MONO", "NONE", "GRBG", "RGGB", "BGGR", "GBRG")
        )
    ):
        arr32 = shape_arr if shape_arr.dtype == np.float32 else np.asarray(shape_arr, dtype=np.float32)
        pos_arr = np.asarray(
            [
                (
                    float(s.x) if hasattr(s, "x") else float(s[0]),
                    float(s.y) if hasattr(s, "y") else float(s[1]),
                )
                for s in shape_candidates[:120]
            ],
            dtype=np.float64,
        ).reshape(-1, 2)
        img64 = image_norm if image_norm.dtype == np.float64 else np.asarray(image_norm, dtype=np.float64)
        fwhm_arr = np.asarray(
            [(float(s.x), float(s.y), float(s.brightness)) for s in stars],
            dtype=np.float64,
        ).reshape(-1, 3)
        res = rs_q.measure_star_shapes_and_fwhm(
            arr32,
            pos_arr,
            (image_norm.shape[0], image_norm.shape[1]),
            cfa_pattern=cfa_pattern,
            fwhm_image=img64,
            fwhm_stars=fwhm_arr,
        )
        fwhm_pixels = float(res["median_fwhm"])
        shape_summary = StarShapeSummary(
            n_measured=int(res["n_measured"]),
            median_ab=float(res["median_ab"]),
            median_ellipticity=float(res["median_ellipticity"]),
            theta_coh=float(res["theta_coh"]),
            central_ab=float(res["central_ab"]),
            roundness_score=float(res["roundness_score"]),
        )
    else:
        fwhm_pixels = _median_fwhm_from_stars(stars, image_norm)
        shape_summary = measure_star_shapes_from_fullres(
            shape_src,
            shape_candidates,
            (image_norm.shape[0], image_norm.shape[1]),
            cfa_pattern=cfa_pattern,
        )

    # Measure SNR from detected stars
    snr = _median_snr_from_stars(stars)

    # Measure saturation on the native (unnormalised) scale; see A12.
    saturation = measure_saturation(image, threshold=0.98)

    # Compute individual scores
    fwhm_score = compute_fwhm_score(fwhm_pixels, ideal_fwhm)
    snr_score = compute_snr_score(snr, min_snr=10.0, max_snr=100.0)
    saturation_score = compute_saturation_score(saturation, max_acceptable=0.01)

    # Combine into overall score
    overall = (
        100.0 * fwhm_score * snr_score * saturation_score
        * shape_summary.roundness_score
    )

    metrics = QualityMetrics(
        fwhm_pixels=fwhm_pixels,
        fwhm_score=fwhm_score,
        snr=snr,
        snr_score=snr_score,
        saturation=saturation,
        saturation_score=saturation_score,
        num_stars=num_detected,
        median_ab=shape_summary.median_ab,
        median_ellipticity=shape_summary.median_ellipticity,
        theta_coh=shape_summary.theta_coh,
        central_ab=shape_summary.central_ab,
        roundness_score=shape_summary.roundness_score,
        shape_n_stars=shape_summary.n_measured,
    )
    
    return QualityScore(score=overall, metrics=metrics)


def compute_relative_quality(reference_score: QualityScore, 
                            test_score: QualityScore) -> float:
    """
    Compute relative quality of test image compared to reference.
    
    Parameters:
    - reference_score: quality score of reference image
    - test_score: quality score of test image
    
    Returns:
    - relative quality (1.0 = same, >1.0 = better, <1.0 = worse)
    """
    if reference_score.score <= 0:
        return 0.0
    
    return test_score.score / reference_score.score


def rank_images_by_quality(scores: List[QualityScore]) -> List[int]:
    """
    Rank images by quality score (best first).
    
    Parameters:
    - scores: list of QualityScore objects
    
    Returns:
    - list of indices sorted by quality (descending)
    """
    indices = list(range(len(scores)))
    indices.sort(key=lambda i: scores[i].score, reverse=True)
    return indices


def filter_images_by_quality(scores: List[QualityScore], 
                            min_score: float = 50.0) -> List[int]:
    """
    Filter images by minimum quality threshold.
    
    Parameters:
    - scores: list of QualityScore objects
    - min_score: minimum acceptable quality score
    
    Returns:
    - list of indices meeting quality threshold
    """
    return [i for i, score in enumerate(scores) if score.score >= min_score]


def select_best_images(scores: List[QualityScore], 
                      fraction: float = 0.5) -> List[int]:
    """
    Select best fraction of images by quality.
    
    Parameters:
    - scores: list of QualityScore objects
    - fraction: fraction to keep (0-1)
    
    Returns:
    - list of indices of best images
    """
    ranked = rank_images_by_quality(scores)
    num_to_keep = int(len(scores) * fraction)
    return ranked[:num_to_keep]
