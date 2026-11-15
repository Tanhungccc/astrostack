"""Star-integrity check for stacked masters (card 47 §3.4).

A mean/σ-clipped stack whose registration collapsed to zero shift keeps a *beautiful*
uniform sky and loses essentially all of its stars: measured 2026-11-16 on the
Seestar NGC 7293 masters, the worst offender had

    peak/sky = 1.14 – 1.75,  >10·MAD peaks = 32 – 48   (starless, registration dead)
    peak/sky = 10.5 – 17.8   (>1 frame),   397 – 748 peaks (healthy 50–825 frame stacks)
    peak/sky = 21.9          (single raw frame)

Aperture-flux retention (master vs raw frame) in those cases was 0.046 — i.e. 95 % of
the stellar signal was gone while the image still looked "clean".  Photometric
calibration run on such a file produces confident, meaningless gains, so the check
belongs in front of any calibration path.

Formulas (pure, no I/O)::

    sky            = median(G)                       # robust, source-model free
    peak_sky_ratio = max(G) / sky
    n_peaks        = #{local maxima of G over a footprint² box, G > sky + σ_mad·MAD(G)}

    MAD(G) = 1.4826 · median(|G − median(G)|)        # σ estimate for a Gaussian core

The default threshold 2.0 is the midpoint of the two measured clusters above, not a
derived constant: a stellar PSF that survives stacking is always many σ above sky.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_MIN_PEAK_SKY_RATIO = 2.0   # measured gap 1.75 ↔ 10.5 (module docstring)
DEFAULT_MAD_SIGMA = 10.0           # detection threshold used for every count in card 47
DEFAULT_PEAK_FOOTPRINT = 9         # px, > PSF FWHM (~4.6 px) so one star = one peak


@dataclass(frozen=True)
class StarIntegrity:
    """Measurement of "does this linear image still contain stars?".

    Attributes:
        peak_sky_ratio: max(G)/median(G); < ~2 means no stellar signal.
        n_peaks: local maxima above sky + MAD_SIGMA·MAD (noise peaks count too, so
            this alone cannot detect a smeared stack — see ``peak_sky_ratio``).
        sky: median of the G channel (ADU, linear).
        ok: ``peak_sky_ratio >= min_peak_sky_ratio``.
        min_peak_sky_ratio: the threshold actually applied.
    """

    peak_sky_ratio: float
    n_peaks: int
    sky: float
    ok: bool
    min_peak_sky_ratio: float = DEFAULT_MIN_PEAK_SKY_RATIO

    def __str__(self) -> str:  # one-line telemetry, safe for logs/reports
        return (f"star-integrity peak/sky={self.peak_sky_ratio:.2f} "
                f"(min {self.min_peak_sky_ratio}), peaks>{DEFAULT_MAD_SIGMA:g}MAD={self.n_peaks}, "
                f"sky={self.sky:.1f} → {'OK' if self.ok else 'NO STELLAR SIGNAL'}")


def measure_star_integrity(
    rgb: np.ndarray,
    *,
    min_peak_sky_ratio: float = DEFAULT_MIN_PEAK_SKY_RATIO,
    mad_sigma: float = DEFAULT_MAD_SIGMA,
    footprint: int = DEFAULT_PEAK_FOOTPRINT,
) -> StarIntegrity:
    """Measure stellar integrity of a linear channels-last image.

    Args:
        rgb: (H, W, 3) linear image (any float dtype).  Channels-last is the
            GUI/pipeline convention (:mod:`astrostack.integration.pipeline`).
        min_peak_sky_ratio: verdict threshold (module docstring for its source).
        mad_sigma: peak detection threshold in robust σ above sky.
        footprint: local-maximum box size in px (odd).

    Returns:
        :class:`StarIntegrity`.  A non-positive sky (masked/empty frame) yields
        ``peak_sky_ratio = 0.0`` and ``ok = False`` rather than a division blow-up.

    Note:
        CPU-only plumbing (scipy max-filter).  The decisive statistics — ``sky``,
        ``peak_sky_ratio``, MAD — are plain reductions and stay device-agnostic.
    """
    from scipy.ndimage import maximum_filter

    a = np.asarray(rgb, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) channels-last, got {a.shape}")
    g = a[..., 1]
    sky = float(np.median(g))
    peak = float(np.max(g))
    ratio = peak / sky if sky > 0 else 0.0
    mad = 1.4826 * float(np.median(np.abs(g - sky)))
    m = maximum_filter(g, size=int(footprint) | 1)
    n_peaks = int(np.count_nonzero((g >= m) & (g > sky + mad_sigma * mad)))
    return StarIntegrity(
        peak_sky_ratio=ratio, n_peaks=n_peaks, sky=sky,
        ok=ratio >= min_peak_sky_ratio, min_peak_sky_ratio=min_peak_sky_ratio,
    )
