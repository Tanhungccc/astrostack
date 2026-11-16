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

    G            = green channel, finite samples only (NaN = "no coverage", not a value)
    sky            = median(G)                       # robust, source-model free
    peak_sky_ratio = max(G) / sky
    n_peaks        = #{local maxima of G over a footprint² box, G > sky + σ_mad·MAD(G)}

    MAD(G) = 1.4826 · median(|G − median(G)|)        # σ estimate for a Gaussian core

The default threshold 2.0 is the midpoint of the two measured clusters above, not a
derived constant: a stellar PSF that survives stacking is always many σ above sky.

NaN policy (added 2026-11-16 after a real-data false refusal): a tiled stack of
heavily dithered frames carries NaN borders where no input frame covered the
pixel — measured 124 NaN samples in the G channel of a 4-frame Helix LP strided
stack (1.5e-5 of the frame) which nevertheless holds 1399 star peaks.  Reducing
over raw ``np.median``/``np.max`` made that master report ``peak/sky = 0`` and the
gate refused *good* data — the exact failure this module exists to prevent.  So
every statistic runs over finite samples, ``nan_fraction`` is reported separately,
and ``ok`` additionally requires ``nan_fraction <= 0.5`` (a frame that is majority
unmeasured has nothing to calibrate; the worst legitimate case measured so far is
five orders of magnitude below that line).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_MIN_PEAK_SKY_RATIO = 2.0   # measured gap 1.75 ↔ 10.5 (module docstring)
DEFAULT_MAD_SIGMA = 10.0           # detection threshold used for every count in card 47
DEFAULT_PEAK_FOOTPRINT = 9         # px, > PSF FWHM (~4.6 px) so one star = one peak
DEFAULT_MAX_NAN_FRACTION = 0.5     # majority-unmeasured = nothing to calibrate; worst
# legitimate case measured 2026-11-16: 1.5e-5 (dithered tiled stack border).


@dataclass(frozen=True)
class StarIntegrity:
    """Measurement of "does this linear image still contain stars?".

    Attributes:
        peak_sky_ratio: max(G)/median(G); < ~2 means no stellar signal.
        n_peaks: local maxima above sky + MAD_SIGMA·MAD (noise peaks count too, so
            this alone cannot detect a smeared stack — see ``peak_sky_ratio``).
        sky: median of the G channel (ADU, linear), over finite samples.
        ok: ``peak_sky_ratio >= min_peak_sky_ratio`` AND the frame is not mostly
            unmeasured (``nan_fraction <= max_nan_fraction``).
        min_peak_sky_ratio: the threshold actually applied.
        nan_fraction: share of G samples that are not finite (NaN border left by
            dithered/tiled stacking).  Reported so "no coverage" can never be
            mistaken for "no stars", in either direction.
    """

    peak_sky_ratio: float
    n_peaks: int
    sky: float
    ok: bool
    min_peak_sky_ratio: float = DEFAULT_MIN_PEAK_SKY_RATIO
    nan_fraction: float = 0.0
    max_nan_fraction: float = DEFAULT_MAX_NAN_FRACTION

    def __str__(self) -> str:  # one-line telemetry, safe for logs/reports
        extra = f", nan={self.nan_fraction * 100:.2f}%" if self.nan_fraction > 0 else ""
        return (f"star-integrity peak/sky={self.peak_sky_ratio:.2f} "
                f"(min {self.min_peak_sky_ratio}), peaks>{DEFAULT_MAD_SIGMA:g}MAD={self.n_peaks}, "
                f"sky={self.sky:.1f}{extra} → {'OK' if self.ok else 'NO STELLAR SIGNAL'}")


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
        :class:`StarIntegrity`.  A non-positive or absent sky (masked/empty frame)
        yields ``peak_sky_ratio = 0.0`` and ``ok = False`` rather than a division
        blow-up.  Non-finite samples are excluded from every statistic and reported
        as ``nan_fraction``; a frame more than half unmeasured is refused.

    Note:
        CPU-only plumbing (scipy max-filter).  The decisive statistics — ``sky``,
        ``peak_sky_ratio``, MAD — are plain reductions and stay device-agnostic.
    """
    from scipy.ndimage import maximum_filter

    a = np.asarray(rgb, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) channels-last, got {a.shape}")
    g = a[..., 1]
    finite = np.isfinite(g)
    nan_fraction = 1.0 - float(finite.mean()) if g.size else 0.0
    samples = g[finite]
    if samples.size == 0:
        return StarIntegrity(peak_sky_ratio=0.0, n_peaks=0, sky=0.0, ok=False,
                             min_peak_sky_ratio=min_peak_sky_ratio,
                             nan_fraction=nan_fraction)
    sky = float(np.median(samples))
    peak = float(np.max(samples))
    ratio = peak / sky if sky > 0 else 0.0
    mad = 1.4826 * float(np.median(np.abs(samples - sky)))
    # -inf (not the NaN-poisoned value) outside coverage: a NaN border must not
    # delete a real peak next to it, and must never count itself as a peak.
    filled = np.where(finite, g, -np.inf)
    m = maximum_filter(filled, size=int(footprint) | 1)
    n_peaks = int(np.count_nonzero(finite & (g >= m) & (g > sky + mad_sigma * mad)))
    return StarIntegrity(
        peak_sky_ratio=ratio, n_peaks=n_peaks, sky=sky,
        ok=bool(ratio >= min_peak_sky_ratio
                and nan_fraction <= DEFAULT_MAX_NAN_FRACTION),
        min_peak_sky_ratio=min_peak_sky_ratio, nan_fraction=nan_fraction,
    )
