"""
Image quality scoring for astrophotography.

Combines FWHM, SNR, and saturation metrics into overall quality score.
Reference: Siril quality.c - quality assessment
"""

import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass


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
    
    def __repr__(self):
        return (f"QualityMetrics(FWHM={self.fwhm_pixels:.2f}px, "
                f"SNR={self.snr:.1f}, saturation={self.saturation*100:.1f}%)")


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


def compute_quality_score(image: np.ndarray, ideal_fwhm: float = 2.5,
                         num_stars: int = 50,
                         pixel_scale: Optional[float] = None,
                         use_gpu: bool = False) -> QualityScore:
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
    stars = detect_and_refine_stars(image_norm, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=num_stars,
                                    refine=True, count_out=total_out)
    num_detected = total_out[0] if total_out else len(stars)

    # Measure FWHM from the detected stars (avoids a second detection pass)
    fwhm_pixels = _median_fwhm_from_stars(stars, image_norm)

    # Measure SNR from detected stars
    snr = _median_snr_from_stars(stars)

    # Measure saturation on the native (unnormalised) scale; see A12.
    saturation = measure_saturation(image, threshold=0.98)

    # Compute individual scores
    fwhm_score = compute_fwhm_score(fwhm_pixels, ideal_fwhm)
    snr_score = compute_snr_score(snr, min_snr=10.0, max_snr=100.0)
    saturation_score = compute_saturation_score(saturation, max_acceptable=0.01)

    # Combine into overall score
    overall = 100.0 * fwhm_score * snr_score * saturation_score
    
    metrics = QualityMetrics(
        fwhm_pixels=fwhm_pixels,
        fwhm_score=fwhm_score,
        snr=snr,
        snr_score=snr_score,
        saturation=saturation,
        saturation_score=saturation_score,
        num_stars=num_detected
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
