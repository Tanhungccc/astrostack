"""Split-half sentinel: grouping, per-group moments, z-map math, analysis.

Implements the statistical and geometric core of
``DESIGN_SENTINEL_STACKING.md`` (sentinel Steps 2-4) with the amendments of
``RISK_AUDIT_SENTINEL.md`` (model-floored sigma_pred S2-1/S2-2, mandatory
global Hough confirmation S2-5, flood-abort policy S3-1).  The module is
pure numpy/scipy/opencv on the CPU; ``fits_stack`` wires it into the tiled
out-of-core stack by observing the prepared frame stream — the main
combiners are untouched, so the stack output is byte-identical with and
without an active sentinel observer (Step-4 batch-invariance is preserved
by construction).

Division of labor (what the sentinel deliberately does NOT do):
- Persistent artifacts repeating in both halves cancel in the group-mean
  difference by design (cosmetic correction + persistence gates own them).
- Even-length bursts under K=2 random grouping can split blind with
  P_blind = C(m, m/2)/2^m (the documented 5-frame burst case is odd and
  therefore never blind).
- Drizzle-native sentinels are DEFERRED (2.3-9.2 GB accumulator memory at
  2-4x supersampling; drizzle inherits every repair through the rejection
  sidecar the repair stage updates).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

__all__ = [
    "GROUP_A",
    "GROUP_B",
    "GROUP_EXCLUDED",
    "MIN_GROUP_SAMPLES",
    "NOISE_GAIN",
    "NOISE_BIAS",
    "NOISE_READ_NOISE",
    "SIGMA_EPS",
    "DEFAULT_Z_TRIG",
    "DEFAULT_Z_EXT",
    "DEFAULT_SEED_FALLBACK",
    "DEFAULT_COHERENCE_MIN",
    "DEFAULT_SEED_SIGNIFICANCE",
    "DEFAULT_CORE_BLOB_RADIUS",
    "DEFAULT_MIN_LENGTH",
    "DEFAULT_MAX_WIDTH_STD",
    "DEFAULT_WIDTH_CONTRAST_MIN",
    "DEFAULT_MAX_LINE_GAP",
    "DEFAULT_CAP_PERCENT",
    "DEFAULT_DETREND_BOX",
    "DEFAULT_DETREND_FILTER",
    "DEFAULT_STAR_PROTECT_RADIUS",
    "DEFAULT_SAT_PROTECT_RADIUS",
    "REPAIR_PAD_PX",
    "REPAIR_DILATE_PX",
    "build_sentinel_groups",
    "grouping_seed",
    "SentinelBandAccumulator",
    "group_moments_to_z",
    "SentinelAnalysis",
    "analyze_sentinel",
    "build_protected_mask",
    "boxes_from_mask",
    "identify_offenders",
    "offender_core_mask",
    "sentinel_sidecar_path",
    "write_sentinel_fits",
]

# Group book-keeping (int8 array over frames).
GROUP_A = 0
GROUP_B = 1
GROUP_EXCLUDED = 2

# A group needs at least this many finite samples per pixel before its
# moments are trusted (same >=3-frame convention as precheck_stack_method).
MIN_GROUP_SAMPLES = 3

# Calibrated noise-model floor constants (reports/acceptance_825/
# calibrate_noise_model.py): var_ADU = read_noise^2 + gain*(level - bias),
# i.e. the fitted var = g*mean + c line with c = rn^2 - g*bias.  Below the
# pedestal the model collapses to the read-noise term and the empirical
# per-group moments dominate — which keeps the design's stated per-pixel
# sentinel SNR A/(sigma*sqrt(N)) intact for the synthetic canary.
NOISE_GAIN = 19.4183      # ADU / e-
NOISE_BIAS = 1018.3       # ADU pedestal
NOISE_READ_NOISE = 0.0    # ADU

# Dead-pixel 0/0 guard: sigma never drops below this (all-zero pixels give
# d = 0 exactly, so the floor never manufactures triggers).
SIGMA_EPS = 1e-6

# Trigger / confirmation parameters (DESIGN 4 — all header-recorded and
# arbitrated by the S1/S2 injection gates; the repo convention is no
# unmeasured constants).
#
# z_trig binarizes the (protected-masked, detrended) |z| map to seed the
# global probabilistic Hough.  At the canary's A = 6-sigma single-frame
# trail the per-pixel sentinel SNR is only A/(sigma*sqrt(N)) ~= 0.85, so
# individual trail pixels clear z_trig ~18 % of the time and per-pixel
# evidence alone CANNOT confirm the geometry — exactly why DESIGN 1d steps
# 5-7 add band-level tests on top of the per-pixel trigger.  Those band
# tests are implemented here as signed-coherence statistics:
#
# - width test (design step 5, verbatim): perpendicular residual std of the
#   trigger pixels within 2 px of the segment <= max_width_std (1.0 px
#   => width <= 3 px, the project's golden rule);
# - coherence test (replaces/augments the step-6 band mean): the SIGNED
#   mean of z over the segment's +/-1 px core band, as a z-score against
#   its own sampling error (|mean|*sqrt(n_core) >= coherence_min).  A real
#   trail is a coherent polarity excursion (band-mean z ~= A/(sigma*sqrt(N))
#   with SE 1/sqrt(n_core)) while noise band-means cancel to N(0, 1/n) —
#   at 6-sigma the whole-trail coherence z-score is ~13 vs threshold 5,
#   and a false 40 px candidate passes with p ~= 6e-5 (x ~10^3 candidates
#   => ~4 % of clean images get one false segment, further cut by the
#   width test — measured by the S2 clean-control gate);
# - extension (design step 6): march 8 px steps outward while the probe's
#   signed core-band mean keeps the segment's polarity and its z-score
#   stays >= z_ext.  Band-integrated evidence grows as sqrt(band samples),
#   so the extension reaches far below the per-pixel binarization.
DEFAULT_Z_TRIG = 2.0
DEFAULT_Z_EXT = 2.0
DEFAULT_SEED_FALLBACK = 1.5
DEFAULT_COHERENCE_MIN = 5.0
DEFAULT_SEED_SIGNIFICANCE = 4.0
DEFAULT_MIN_LENGTH = 20
DEFAULT_MAX_WIDTH_STD = 1.0
DEFAULT_WIDTH_CONTRAST_MIN = 3.0
DEFAULT_MAX_LINE_GAP = 6
DEFAULT_CAP_PERCENT = 1.0
DEFAULT_DETREND_BOX = 64
DEFAULT_DETREND_FILTER = 3
DEFAULT_STAR_PROTECT_RADIUS = 4
DEFAULT_SAT_PROTECT_RADIUS = 2
# Dynamic star-core gate: a compact blob needs this radius of SOLID
# trigger pixels to count as a star core (a 5-px disk cannot fit inside
# any golden-rule <= 3 px trail, while star cores and saturated cores
# are several px across).
DEFAULT_CORE_BLOB_RADIUS = 2
REPAIR_PAD_PX = 16
REPAIR_DILATE_PX = 2
# Offender-core gate: a mask pixel counts as trail CORE when the max over
# frames of its |x_i - median_N| deviation exceeds this multiple of the
# per-pixel sigma_pred.  Under the null hypothesis each d_i is ~ HalfNormal
# (1 sigma), so the max over N=24-30 frames clears 3.0 sigma only ~6% of
# the time (P ~ 1 - (1 - 2(1-Phi(3)))^N); real single-frame trails (canary
# >= 6 sigma) clear it easily, so the core tightens around the trail pixels
# instead of the whole dilated band (the measured dilution failure: P75
# over the dilated+pad mask sat at the clean majority and emptied the
# offender set).
CORE_MAX_DEV_Z = 3.0
# When the core covers this fraction of the mask it IS the mask (near-total
# subset): score and seed the full mask (nothing is gained by shaving a few
# perimeter pixels, and it keeps the simple full-mask path stable).
CORE_NEAR_TOTAL_FRACTION = 0.5

_SENTINEL_SEED_DOMAIN = b"astrostack-sentinel-grouping-v1"


def grouping_seed(fingerprint_items: list[tuple[str, int, int]], mode: str) -> int:
    """Deterministic grouping seed derived from the stack configuration.

    The seed hashes the input fingerprints (path/size/mtime_ns, the same
    ``_file_fingerprint`` triples the checkpoint config uses) plus the
    grouping mode, so two runs over the same inputs with the same settings
    always deal the same groups (binding decision 1: deterministic per
    config hash), while different frame sets produce independent deals.
    """
    payload = json_dumps_payload(fingerprint_items, mode)
    digest = hashlib.sha256(_SENTINEL_SEED_DOMAIN + payload).hexdigest()
    return int(digest[:12], 16)


def json_dumps_payload(fingerprint_items: list[tuple[str, int, int]], mode: str) -> bytes:
    return json.dumps(
        {"mode": mode, "frames": [list(item) for item in fingerprint_items]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def build_sentinel_groups(
    n_frames: int,
    weights: np.ndarray | None = None,
    *,
    mode: str = "random",
    seed: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Deal frames into two balanced half-groups (DESIGN 1c).

    Seeded random-balanced deal: a seeded permutation is dealt alternately
    to groups A and B, so group membership decorrelates any periodic frame
    structure (the period-16 deterministic virtual dither in particular —
    naive index-parity dealing would alias every dither offset into exactly
    one group and imprint a structured differential-FPN pattern on the
    sentinel map).  Odd N leaves the extra frame in A (n_A = ceil(N/2)).

    With ``mode="wbal"`` (weight-balanced) the shuffled frames are dealt
    greedily to the group with the lower current total weight (tie ->
    shorter group), which equalizes W_A and W_B for quality-weighted means
    (DESIGN 1a iv: SNR equality holds iff W_A = W_B).

    Frames with zero/non-finite weight are excluded (group 2) before the
    deal; the sentinel accumulators count finite samples per pixel per
    group anyway.  Returns ``(groups int8 (N,), info dict)``.
    """
    if mode not in {"random", "wbal"}:
        raise ValueError(f"Unknown sentinel grouping mode: {mode!r}")
    groups = np.full(n_frames, GROUP_EXCLUDED, dtype=np.int8)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n_frames,):
            raise ValueError(
                f"Sentinel weights need {n_frames} entries; got {weights.shape}."
            )
        active = np.isfinite(weights) & (weights > 0.0)
    else:
        active = np.ones(n_frames, dtype=bool)
        if mode == "wbal":
            # Without weights the greedy deal degenerates to the plain
            # random-alternating deal.
            mode = "random"
    active_indices = np.nonzero(active)[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(active_indices.size)
    order = active_indices[perm]
    if mode == "wbal":
        w_a = w_b = 0.0
        n_a = n_b = 0
        for frame_index in order:
            weight = float(weights[frame_index])
            if w_a < w_b or (w_a == w_b and n_a <= n_b):
                groups[frame_index] = GROUP_A
                w_a += weight
                n_a += 1
            else:
                groups[frame_index] = GROUP_B
                w_b += weight
                n_b += 1
    else:
        groups[order[0::2]] = GROUP_A
        groups[order[1::2]] = GROUP_B
    info = {
        "mode": mode,
        "seed": int(seed) if seed is not None else -1,
        "n_a": int(np.count_nonzero(groups == GROUP_A)),
        "n_b": int(np.count_nonzero(groups == GROUP_B)),
        "excluded": int(np.count_nonzero(groups == GROUP_EXCLUDED)),
    }
    return groups, info


class SentinelBandAccumulator:
    """Per-group (sum, sumsq, count[, weight-sum]) accumulators for one band.

    The sentinel is a pure observer on the prepared frame stream: the main
    combiner consumes frames unchanged while the accumulator keeps one
    (sum, sumsq, count) triple per group per pixel.  Frames are added in
    job (discovery) order one at a time, so the accumulation is independent
    of any upstream batching — batch-composition invariance holds by
    construction (Step-4 residual, RISK_AUDIT S4-1 tier i).

    With per-frame weights (weighted / weighted_sigma_clip combine), the
    accumulators hold (sum(w*x), sum(w*x^2), count, sum(w)) and the group
    moments use the weighted-variance approximation documented in
    DESIGN 2b (auto_weight clamps weights near-uniform, so the
    approximation error is small).
    """

    def __init__(
        self,
        band_shape: tuple[int, ...],
        group_of_frame: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> None:
        self.band_shape = tuple(band_shape)
        self.groups = np.asarray(group_of_frame, dtype=np.int8)
        if weights is None:
            self.weights = None
        else:
            self.weights = np.asarray(weights, dtype=np.float64)
        self._sum = [np.zeros(self.band_shape, dtype=np.float64) for _ in range(2)]
        self._sumsq = [np.zeros(self.band_shape, dtype=np.float64) for _ in range(2)]
        self._count = [np.zeros(self.band_shape, dtype=np.uint32) for _ in range(2)]
        self._wsum = (
            [np.zeros(self.band_shape, dtype=np.float64) for _ in range(2)]
            if self.weights is not None
            else None
        )

    def observe(self, frame_index: int, frame: np.ndarray) -> None:
        """Accumulate one prepared frame into its group's moments."""
        group = int(self.groups[frame_index])
        if group == GROUP_EXCLUDED:
            return
        values = np.asarray(frame, dtype=np.float64)
        valid = np.isfinite(values)
        if self.weights is not None:
            weight = np.float64(self.weights[frame_index])
            values = values * weight
            squares = np.asarray(frame, dtype=np.float64) ** 2 * weight
        else:
            squares = values * values
        np.add(self._sum[group], values, out=self._sum[group], where=valid)
        np.add(self._sumsq[group], squares, out=self._sumsq[group], where=valid)
        np.add(self._count[group], 1, out=self._count[group], where=valid, casting="unsafe")
        if self._wsum is not None:
            np.add(
                self._wsum[group],
                weight,
                out=self._wsum[group],
                where=valid,
            )

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Reduce the moments to the band's sentinel statistic planes.

        Returns ``(z_raw, sigma_frame, m_full, n_a, n_b, stats)``:

        - ``z_raw``: signed z of the channel with the largest |d|/sigma
          using the per-pixel moment sigma_pred — self-contaminated at
          artifact pixels (a single-frame artifact raises s2_A by ~A^2/n),
          which ``finalize_z`` undoes with the robust local scale + model
          floor (RISK_AUDIT S2-1: sigma_pred must not see the artifact);
        - ``sigma_frame``: pooled per-frame sample std across both groups
          (float32 (h, w) of the dominant channel);
        - ``m_full``: full-N mean reconstructed from the group pair —
          the level the noise-model floor is evaluated on;
        - ``n_a`` / ``n_b``: per-pixel finite-sample counts (uint16, min
          over channels) — NaN/saturation-aware;
        - ``stats``: trusted-pixel bookkeeping.

        NaN where either group sampled < MIN_GROUP_SAMPLES finite frames.
        """
        moments = []
        for group in range(2):
            count = self._count[group].astype(np.float64)
            if self._wsum is not None:
                wsum = self._wsum[group]
                safe = np.where(wsum > 0, wsum, 1.0)
                mean = self._sum[group] / safe
                # Weighted-variance approximation (DESIGN 2b): the quality
                # weights are MAD-clamped near-uniform by auto_weight.
                variance = self._sumsq[group] / safe - mean * mean
            else:
                safe = np.where(count > 0, count, 1.0)
                mean = self._sum[group] / safe
                variance = np.where(
                    count >= 2,
                    (self._sumsq[group] - count * mean * mean)
                    / np.maximum(count - 1.0, 1.0),
                    np.nan,
                )
            moments.append((mean, variance, count))
        # Prepared frame tiles are channels-LAST ((h, w, 3)) in fits_stack;
        # group_moments_to_z expects channels on axis 0 for 3-D inputs.
        if len(self.band_shape) == 3:
            moments = [
                (np.moveaxis(mean, -1, 0), np.moveaxis(variance, -1, 0),
                 np.moveaxis(count, -1, 0))
                for mean, variance, count in moments
            ]
        return group_moments_to_z(*moments[0], *moments[1])


def group_moments_to_z(
    mean_a: np.ndarray,
    variance_a: np.ndarray,
    count_a: np.ndarray,
    mean_b: np.ndarray,
    variance_b: np.ndarray,
    count_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Per-group moments -> raw band statistics (DESIGN 1a/1b, pure math).

    Inputs may be per-channel stacks ``(C, h, w)`` or single planes
    ``(h, w)``.  Returns ``(z_raw, sigma_frame, m_full, n_a, n_b, stats)``
    for the channel with the largest |d|/sigma_pred:

    - ``z_raw = (m_A - m_B)/sigma_pred_pixels`` (signed), with
      ``sigma_pred_pixels^2 = s2_A/n_A + s2_B/n_B`` (ddof=1 sample
      variances, ``n_g >= MIN_GROUP_SAMPLES`` required, else NaN);
    - ``sigma_frame``: the pooled per-frame std of that channel,
      ``sqrt(((n_A-1) s2_A + (n_B-1) s2_B)/(n_A + n_B - 2))``;
    - ``m_full``: the full-N mean ``(n_A m_A + n_B m_B)/(n_A + n_B)``;
    - ``n_a`` / ``n_b``: per-pixel finite counts (min over channels).

    ``finalize_z`` turns these into the final, self-masking-safe z map.
    """
    mean_a = np.asarray(mean_a, dtype=np.float64)
    mean_b = np.asarray(mean_b, dtype=np.float64)
    single = mean_a.ndim == 2
    if single:
        mean_a = mean_a[None]
        mean_b = mean_b[None]
        variance_a = np.asarray(variance_a, dtype=np.float64)[None]
        variance_b = np.asarray(variance_b, dtype=np.float64)[None]
        count_a = np.asarray(count_a, dtype=np.float64)[None]
        count_b = np.asarray(count_b, dtype=np.float64)[None]
    n_a = np.asarray(count_a, dtype=np.float64)
    n_b = np.asarray(count_b, dtype=np.float64)
    trusted = (n_a >= MIN_GROUP_SAMPLES) & (n_b >= MIN_GROUP_SAMPLES)
    safe_a = np.where(trusted, n_a, 1.0)
    safe_b = np.where(trusted, n_b, 1.0)
    diff = mean_a - mean_b
    with np.errstate(invalid="ignore", divide="ignore"):
        var_pred = variance_a / safe_a + variance_b / safe_b
        sigma_pred_pixels = np.sqrt(np.maximum(var_pred, SIGMA_EPS**2))
        sigma_pred_pixels = np.maximum(sigma_pred_pixels, SIGMA_EPS)
        sigma_pred_pixels = np.where(trusted, sigma_pred_pixels, np.nan)
        z_channels = diff / sigma_pred_pixels
    magnitude = np.abs(z_channels)
    magnitude = np.where(np.isfinite(magnitude), magnitude, -np.inf)
    dominant = np.argmax(magnitude, axis=0)
    dominant_i = dominant[None]
    z_raw = np.take_along_axis(z_channels, dominant_i, axis=0)[0]
    var_a_dom = np.take_along_axis(variance_a, dominant_i, axis=0)[0]
    var_b_dom = np.take_along_axis(variance_b, dominant_i, axis=0)[0]
    mean_a_dom = np.take_along_axis(mean_a, dominant_i, axis=0)[0]
    mean_b_dom = np.take_along_axis(mean_b, dominant_i, axis=0)[0]
    safe_a_dom = np.take_along_axis(safe_a, dominant_i, axis=0)[0]
    safe_b_dom = np.take_along_axis(safe_b, dominant_i, axis=0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        # All pooled statistics use the DOMINANT channel's per-pixel
        # counts (the channel whose z is reported) — mixing the per-channel
        # count maps here returned (C, H, W) planes for RGB stacks.
        n_total = safe_a_dom + safe_b_dom
        sigma_frame = np.sqrt(
            (safe_a_dom - 1.0) * var_a_dom + (safe_b_dom - 1.0) * var_b_dom
        ) / np.sqrt(np.maximum(n_total - 2.0, 1.0))
        mean_full = (safe_a_dom * mean_a_dom + safe_b_dom * mean_b_dom) / (
            np.maximum(n_total, 1.0)
        )
    trusted_dom = np.take_along_axis(trusted, dominant_i, axis=0)[0]
    sigma_frame = np.where(trusted_dom, sigma_frame, np.nan)
    mean_full = np.where(trusted_dom, mean_full, np.nan)
    n_a_map = np.min(count_a, axis=0).astype(np.uint16)
    n_b_map = np.min(count_b, axis=0).astype(np.uint16)
    z_raw = np.asarray(z_raw, dtype=np.float32)
    sigma_frame = np.asarray(sigma_frame, dtype=np.float32)
    mean_full = np.asarray(mean_full, dtype=np.float32)
    stats = {
        "trusted_pixels": int(np.count_nonzero(trusted_dom)),
        "nan_pixels": int(np.count_nonzero(~trusted_dom)),
    }
    return z_raw, sigma_frame, mean_full, n_a_map, n_b_map, stats


def _block_nanmedian(map_2d: np.ndarray, window: int) -> np.ndarray:
    """NaN-aware per-block median, broadcast back to the map shape."""
    height, width = map_2d.shape
    nh = -(-height // window)
    nw = -(-width // window)
    padded = np.full((nh * window, nw * window), np.nan, dtype=np.float64)
    padded[:height, :width] = map_2d
    blocks = padded.reshape(nh, window, nw, window)
    with np.errstate(invalid="ignore"):
        medians = np.nanmedian(blocks, axis=(1, 3))
    out = np.repeat(np.repeat(medians, window, axis=0), window, axis=1)
    return out[:height, :width]


def finalize_z(
    z_raw: np.ndarray,
    sigma_frame: np.ndarray,
    m_full: np.ndarray,
    n_a: np.ndarray,
    n_b: np.ndarray,
    *,
    gain: float = NOISE_GAIN,
    bias: float = NOISE_BIAS,
    read_noise: float = NOISE_READ_NOISE,
    window: int = DEFAULT_DETREND_BOX,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assemble the final sentinel z map (RISK_AUDIT S2-1/S2-2 sigma spec).

    The per-pixel moment sigma_pred is contaminated by any artifact larger
    than the local noise (a single-frame trail raises s2_A by ~A^2/n, so
    normalizing per pixel suppresses z exactly where the trail is
    strongest — the S2-1 self-masking failure).  The final sigma_pred
    therefore cannot see the artifact:

        sigma_frame_robust = block-median(sigma_frame, window)  # artifact-safe
        sigma_frame_final  = max(sigma_frame_robust,
                                 sqrt(read_noise^2 + gain*max(m_full - bias, 0)))
        sigma_pred(p)      = sigma_frame_final(p) * sqrt(1/n_A + 1/n_B)
        z(p)               = z_raw(p) * sigma_pred_pixels(p) / sigma_pred(p)

    The model floor is the calibrated photon-transfer line
    ``var = read_noise^2 + gain*(level - bias)`` (gain 19.4183 ADU/e-,
    bias 1018.3, read noise 0 — ``calibrate_noise_model.py``); below the
    pedestal it collapses to the read-noise term so the empirical moments
    dominate (the canary's stated per-pixel SNR A/(sigma*sqrt(N)) stays
    intact), and above it the floor rises with signal so registration
    residuals at bright cores normalize away (S2-2).

    Returns ``(z_final float32 (H, W), sigma_pred float32 (H, W), stats)``.
    """
    z_raw = np.asarray(z_raw, dtype=np.float32)
    sigma_frame = np.asarray(sigma_frame, dtype=np.float64)
    m_full = np.asarray(m_full, dtype=np.float64)
    n_a = np.asarray(n_a, dtype=np.float64)
    n_b = np.asarray(n_b, dtype=np.float64)
    trusted = np.isfinite(z_raw) & (n_a >= MIN_GROUP_SAMPLES) & (n_b >= MIN_GROUP_SAMPLES)
    safe_a = np.where(trusted, n_a, 1.0)
    safe_b = np.where(trusted, n_b, 1.0)
    sigma_pixels = sigma_frame * np.sqrt(1.0 / safe_a + 1.0 / safe_b)
    sigma_robust = _block_nanmedian(
        np.where(np.isfinite(sigma_frame), sigma_frame, np.nan), int(window)
    )
    var_model = read_noise**2 + gain * np.maximum(
        np.where(np.isfinite(m_full), m_full, 0.0) - bias, 0.0
    )
    sigma_frame_final = np.maximum(sigma_robust, np.sqrt(var_model))
    sigma_frame_final = np.maximum(sigma_frame_final, SIGMA_EPS)
    sigma_pred = sigma_frame_final * np.sqrt(1.0 / safe_a + 1.0 / safe_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_final = np.where(
            trusted,
            np.asarray(z_raw, dtype=np.float64) * sigma_pixels / sigma_pred,
            np.nan,
        )
    stats = {
        "sigma_frame_robust_median": float(
            np.nanmedian(sigma_robust[trusted]) if trusted.any() else float("nan")
        ),
        "model_floor_pixels": int(
            np.count_nonzero(trusted & (np.sqrt(var_model) > sigma_robust))
        ),
    }
    return z_final.astype(np.float32), sigma_pred.astype(np.float32), stats


@dataclass
class SentinelAnalysis:
    """Result of the trigger -> detrend -> Hough confirmation pipeline."""

    mask: np.ndarray                     # bool (H, W): confirmed repair mask (dilated)
    band_mask: np.ndarray                # bool (H, W): undilated geometric band
    segments: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _point_segment_metrics(
    px: np.ndarray,
    py: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance-to-segment and signed perpendicular offset (line frame)."""
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 0.0:
        dist = np.hypot(px - x1, py - y1)
        return dist, np.zeros_like(dist)
    along = ((px - x1) * dx + (py - y1) * dy) / length_sq
    t = np.clip(along, 0.0, 1.0)
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    dist = np.hypot(px - proj_x, py - proj_y)
    perp = (-(px - x1) * dy + (py - y1) * dx) / np.sqrt(length_sq)
    return dist, perp


def _width_density_contrast(
    trig_x: np.ndarray,
    trig_y: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    core: float = 1.0,
    wing: float = 2.5,
) -> float:
    """Perpendicular density contrast of the trigger pixels (width gate).

    The golden rule (width <= 3 px) at LOW trigger occupancy: a thin trail
    concentrates its trigger pixels in the |perp| <= 1 px core while the
    1-2.5 px wing holds only the uniform noise density, whereas noise-only
    candidates and wide blobs are flat across the band.  Returns
    ``(density_core + laplace) / (density_wing + laplace)`` — >= 3.0
    indicates the excess is concentrated in the core.  At high occupancy
    the MAD/std perpendicular-residual scale is the sharper test; this
    gate covers the sparse regime (canary A = 6-sigma: ~18 % occupancy)
    where per-pixel geometry alone is information-limited.
    """
    length = math_hypot(x2 - x1, y2 - y1)
    if length <= 0.0:
        return 0.0
    ux = (x2 - x1) / length
    uy = (y2 - y1) / length
    along = (trig_x - x1) * ux + (trig_y - y1) * uy
    perp = -(trig_x - x1) * uy + (trig_y - y1) * ux
    pad = 2.0
    span = (along >= -pad) & (along <= length + pad)
    abs_perp = np.abs(perp[span])
    in_core = abs_perp <= core
    in_wing = (abs_perp > core) & (abs_perp <= wing)
    n_core = int(np.count_nonzero(in_core))
    n_wing = int(np.count_nonzero(in_wing))
    # The trigger set is sparse, so the band areas come from the segment
    # geometry, not from pixel counts.
    area_core = max(2.0 * core * (length + 2 * pad), 1.0)
    area_wing = max(2.0 * (wing - core) * (length + 2 * pad), 1.0)
    laplace = 0.5
    return ((n_core + laplace) / area_core) / ((n_wing + laplace) / area_wing)


def _refit_segment(
    trig_x: np.ndarray,
    trig_y: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    tolerance: float = 2.5,
) -> dict | None:
    """Refine a Hough seed against the actual trigger-pixel geometry.

    HoughLinesP seeds are frequently tilted or truncated fragments of the
    real trail (votes of a 2-px trail spread across neighbouring (rho,
    theta) bins), and marching along a tilted seed drifts off the trail.
    The refit collects the trigger pixels within ``tolerance`` of the
    seed's line (and near its span), re-estimates the direction by total-
    least-squares (PCA) — dominated by trail pixels whenever a trail
    exists — and returns the refit direction, the full projected extent,
    and the perpendicular residuals about the refit line for the width
    test.
    """
    dx = x2 - x1
    dy = y2 - y1
    length = math_hypot(dx, dy)
    if length <= 0.0:
        return None
    ux0 = dx / length
    uy0 = dy / length
    along = (trig_x - x1) * ux0 + (trig_y - y1) * uy0
    perp0 = -(trig_x - x1) * uy0 + (trig_y - y1) * ux0
    pad = 3.0
    near = (np.abs(perp0) <= tolerance) & (along >= -pad) & (
        along <= length + pad
    )
    count = int(np.count_nonzero(near))
    if count < 6:
        return None
    px = trig_x[near]
    py = trig_y[near]
    cx = float(px.mean())
    cy = float(py.mean())
    xx = px - cx
    yy = py - cy
    cov = np.array(
        [
            [float(np.sum(xx * xx)), float(np.sum(xx * yy))],
            [float(np.sum(xx * yy)), float(np.sum(yy * yy))],
        ]
    )
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    ux, uy = eigenvectors[:, int(np.argmax(eigenvalues))]
    if ux * ux0 + uy * uy0 < 0:
        ux, uy = -ux, -uy
    t = xx * ux + yy * uy
    t_min = float(t.min())
    t_max = float(t.max())
    fx1 = cx + t_min * ux
    fy1 = cy + t_min * uy
    fx2 = cx + t_max * ux
    fy2 = cy + t_max * uy
    perp_refit = -xx * uy + yy * ux
    return {
        "x1": fx1,
        "y1": fy1,
        "x2": fx2,
        "y2": fy2,
        "ux": float(ux),
        "uy": float(uy),
        "length": float(t_max - t_min),
        "perp": perp_refit,
        "count": count,
    }


def _guided_extend(
    z_work: np.ndarray,
    x: float,
    y: float,
    ux: float,
    uy: float,
    polarity: float,
    *,
    z_ext: float,
    step: int = 8,
    half_width: float = 1.0,
    max_drift: float = 4.0,
    max_steps: int = 4096,
) -> tuple[float, float]:
    """March one endpoint outward along ``(ux, uy)`` with perpendicular
    re-aiming (DESIGN 1d step 6): at each 8 px step the probe band is
    evaluated at perpendicular offsets {-1, 0, +1} px and the offset with
    the largest same-polarity z-score is taken, so a slightly mis-aimed
    refit tracks the trail instead of drifting off it.  Total perpendicular
    drift is capped at ``max_drift`` px."""
    height, width = z_work.shape
    bx, by = float(x), float(y)
    drift = 0.0
    for _ in range(max_steps):
        probe_x = bx + step * ux
        probe_y = by + step * uy
        best_score = None
        best_offset = 0.0
        for offset in (-1.0, 0.0, 1.0):
            if abs(drift + offset) > max_drift:
                continue
            mean, count = _band_statistics(
                z_work,
                bx + offset * (-uy),
                by + offset * ux,
                probe_x + offset * (-uy),
                probe_y + offset * ux,
                half_width,
            )
            if count < 4:
                continue
            z_score = mean * np.sqrt(count)
            if polarity < 0:
                z_score = -z_score
            if best_score is None or z_score > best_score:
                best_score = z_score
                best_offset = offset
        if best_score is None or best_score < z_ext:
            break
        drift += best_offset
        bx = probe_x + best_offset * (-uy)
        by = probe_y + best_offset * ux
        if not (0 <= bx < width and 0 <= by < height):
            break
    return bx, by


def _band_statistics(
    z_signed: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    half_width: float,
) -> tuple[float, int]:
    """Signed mean of z and sample count over the segment's core band."""
    height, width = z_signed.shape
    pad = int(np.ceil(half_width)) + 2
    y0 = max(0, int(np.floor(min(y1, y2))) - pad)
    y1b = min(height, int(np.ceil(max(y1, y2))) + pad + 1)
    x0 = max(0, int(np.floor(min(x1, x2))) - pad)
    x1b = min(width, int(np.ceil(max(x1, x2))) + pad + 1)
    if y1b <= y0 or x1b <= x0:
        return 0.0, 0
    yy, xx = np.mgrid[y0:y1b, x0:x1b]
    dist, _ = _point_segment_metrics(
        xx.ravel().astype(np.float64),
        yy.ravel().astype(np.float64),
        x1,
        y1,
        x2,
        y2,
    )
    sel = dist <= half_width
    if not np.any(sel):
        return 0.0, 0
    window = z_signed[y0:y1b, x0:x1b].ravel()[sel]
    window = window[np.isfinite(window)]
    if window.size == 0:
        return 0.0, 0
    return float(window.mean()), int(window.size)


def _extend_segment(
    z_signed: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    polarity: float,
    z_ext: float,
    step: int = 8,
    half_width: float = 1.0,
    max_steps: int = 4096,
) -> tuple[float, float, float, float]:
    """March both endpoints outward while the signed core-band mean of the
    2px x 8px probe keeps the segment's polarity with z-score >= ``z_ext``
    (DESIGN 1d step 6 — band-integrated evidence grows as sqrt(samples), so
    the extension reaches far below the per-pixel binarization)."""
    height, width = z_signed.shape
    length = math_hypot(x2 - x1, y2 - y1)
    if length <= 0.0:
        return x1, y1, x2, y2
    ux = (x2 - x1) / length
    uy = (y2 - y1) / length
    ex1, ey1, ex2, ey2 = float(x1), float(y1), float(x2), float(y2)
    for direction in (-1.0, 1.0):
        # direction -1 extends the (x1, y1) end, direction +1 the (x2, y2)
        # end — each marches AWAY from the segment, never back through it.
        if direction < 0:
            bx, by = ex1, ey1
        else:
            bx, by = ex2, ey2
        for _ in range(max_steps):
            probe_bx = bx + direction * step * ux
            probe_by = by + direction * step * uy
            mean, count = _band_statistics(
                z_signed, bx, by, probe_bx, probe_by, half_width
            )
            if count < 4:
                break
            z_score = mean * np.sqrt(count)
            if polarity >= 0:
                if z_score < z_ext:
                    break
            else:
                if -z_score < z_ext:
                    break
            bx = probe_bx
            by = probe_by
            if not (0 <= bx < width and 0 <= by < height):
                break
        if direction < 0:
            ex1, ey1 = bx, by
        else:
            ex2, ey2 = bx, by
    return ex1, ey1, ex2, ey2


def math_hypot(a: float, b: float) -> float:
    return float(np.hypot(a, b))


def _width_scale(perp: np.ndarray, *, metric: str = "std") -> float:
    """Perpendicular width scale of a candidate segment's pixels.

    ``"std"`` is the design's verbatim perpendicular-residual standard
    deviation; ``"mad"`` uses the robust 1.4826*MAD scale, which resists
    the outlier pull of scattered noise trigger pixels around a faint
    trail (the canary's A = 6-sigma trail carries only ~18 % per-pixel
    trigger occupancy, so its within-2px pixel set mixes trail core and
    noise).  Both bound the same golden-rule quantity: scale <= 1.0 px
    => width <= 3 px.
    """
    if metric == "std":
        return float(np.std(perp))
    if metric == "mad":
        median = float(np.median(perp))
        return float(1.4826 * np.median(np.abs(perp - median)))
    raise ValueError(f"Unknown width metric: {metric!r}")


def analyze_sentinel(
    z_signed: np.ndarray,
    protected: np.ndarray | None,
    *,
    z_trig: float = DEFAULT_Z_TRIG,
    z_ext: float = DEFAULT_Z_EXT,
    coherence_min: float = DEFAULT_COHERENCE_MIN,
    seed_significance: float = DEFAULT_SEED_SIGNIFICANCE,
    min_length: int = DEFAULT_MIN_LENGTH,
    max_width_std: float = DEFAULT_MAX_WIDTH_STD,
    width_contrast_min: float = DEFAULT_WIDTH_CONTRAST_MIN,
    width_metric: str = "mad",
    max_line_gap: int = DEFAULT_MAX_LINE_GAP,
    cap_pixels: int | None = None,
    detrend_box: int = DEFAULT_DETREND_BOX,
    detrend_filter: int = DEFAULT_DETREND_FILTER,
    detrend: bool = True,
    seed_fallback: float = DEFAULT_SEED_FALLBACK,
    level_map: np.ndarray | None = None,
    sigma_map: np.ndarray | None = None,
) -> SentinelAnalysis:
    """Detrend -> trigger -> global Hough confirmation -> confirmed mask.

    Confirmation is ALWAYS the global Hough on the assembled full-frame
    sentinel map (RISK_AUDIT S2-5 — never per-tile geometry): length >=
    ``min_length`` px, width <= 3 px, polarity-coherent signed core-band
    mean (z-score >= ``coherence_min``), guided endpoint extension while
    the probe's signed core-band z-score stays >= ``z_ext``.  The confirmed
    mask is the geometric band within 1.5 px of the accepted (extended)
    segments, restricted to non-protected sampled pixels, then dilated once
    (3x3).  ``cap_pixels`` bounds the repair budget; the analysis reports
    ``budget_exceeded`` instead of silently masking less (the caller
    decides the flood policy).

    Seeding is the signed-amplitude Hough at ``seed_significance``; if
    nothing is confirmed the seeding significance is automatically retried
    at ``seed_fallback`` (a lower seeding floor only widens the candidate
    set — every candidate still faces the same width/coherence/extension
    confirmation), while the width test keeps its pixels at ``z_trig``.

    ``level_map`` (the full-N mean sky level) and ``sigma_map`` (the
    per-frame noise std) enable the registration-residual veto
    (RISK_AUDIT S2-2's per-tile residual floor): pixels where a <= 0.5 px
    alignment residual could shift the signal by more than the trigger
    threshold — star rims, galaxy edges — cannot be distinguished from
    real artifacts and are protected from voting AND repair.  Without
    them, only the blob gate (compact solid trigger cores) applies.
    """
    result = _analyze_pass(
        z_signed,
        protected,
        z_trig=z_trig,
        width_z=z_trig,
        z_ext=z_ext,
        coherence_min=coherence_min,
        seed_significance=seed_significance,
        min_length=min_length,
        max_width_std=max_width_std,
        width_contrast_min=width_contrast_min,
        width_metric=width_metric,
        max_line_gap=max_line_gap,
        cap_pixels=cap_pixels,
        detrend_box=detrend_box,
        detrend_filter=detrend_filter,
        detrend=detrend,
        level_map=level_map,
        sigma_map=sigma_map,
    )
    if result.stats.get("accepted", 0) == 0 and seed_fallback < seed_significance:
        fallback = _analyze_pass(
            z_signed,
            protected,
            z_trig=z_trig,
            width_z=z_trig,
            z_ext=z_ext,
            coherence_min=coherence_min,
            seed_significance=seed_fallback,
            min_length=min_length,
            max_width_std=max_width_std,
            width_contrast_min=width_contrast_min,
            width_metric=width_metric,
            # The sparse trail needs a wider along-trail gap bridge than
            # the primary pass; the width test stays on the z_trig pixel
            # set so this cannot loosen the golden rule.
            max_line_gap=max(max_line_gap, 12),
            cap_pixels=cap_pixels,
            detrend_box=detrend_box,
            detrend_filter=detrend_filter,
            detrend=detrend,
            level_map=level_map,
            sigma_map=sigma_map,
        )
        if fallback.stats.get("accepted", 0) > 0:
            fallback.stats["seed_fallback"] = True
            fallback.stats["z_trig"] = float(z_trig)
            return fallback
    return result


def _hough_seed_segments(
    z_signed: np.ndarray,
    shape: tuple[int, int],
    *,
    member_z: float = DEFAULT_Z_TRIG,
    theta_step_deg: float = 1.0,
    seed_significance: float = DEFAULT_SEED_SIGNIFICANCE,
    max_line_gap: int = DEFAULT_MAX_LINE_GAP,
    min_length: int = DEFAULT_MIN_LENGTH,
    half_width: float = 1.5,
    max_cells: int = 96,
    max_segments: int = 384,
) -> list[tuple[int, int, int, int]]:
    """Generalized (signed-amplitude) Hough accumulator + run extraction.

    cv2.HoughLinesP (Progressive Probabilistic Hough Transform) is
    unsuitable twice over: PPHT removes a line's pixels as it extracts
    segments (crossing diagonals eat a faint trail's pixels first), and a
    BINARY vote accumulator cannot see a faint trail at all — at the
    canary's A = 6-sigma single-frame trail the per-pixel sentinel SNR is
    ~1.0, so only ~9-18 % of trail pixels clear any useful trigger
    threshold and a 15-vote cell never fills (measured: 3/8 detection
    misses at A = 6).  This accumulator instead bins the SIGNED detrended
    z over (theta, rho) cells — the classic generalized Hough — so a
    cell's statistic ``|sum(z)| / sqrt(count)`` is exactly the design's
    band-coherence z-score (DESIGN 1d step 6's band-integrated evidence):
    a ~300-px trail at per-pixel SNR ~1 concentrates ~75 px per 1-px rho
    bin and reaches significance ~5-8 while noise cells sit at N(0, 1).
    Fully deterministic; O(thetas x pixels) — once per stack.

    For every significant cell (non-maximum-suppressed, top
    ``max_cells``): same-polarity TRIGGER pixels (``member_z`` — the same
    threshold the width test uses) within ``half_width`` of the line are
    projected onto the line direction and split into runs whose gaps stay
    <= ``max_line_gap``; each run's span must reach ``min_length`` and the
    SIGNED band integral over the run's span (all supporting pixels, not
    just members) must clear ``seed_significance`` — then the run's member
    extremes become a seed segment (endpoints, in (x, y)).  The endpoint
    extension stage (``_guided_extend``) grows the segment beyond its
    triggered extent afterwards.
    """
    height, width = shape
    work = np.asarray(z_signed, dtype=np.float64)
    if work.shape != (height, width):
        raise ValueError("z_signed shape must match the (H, W) shape.")
    flat = work.ravel()
    diag = int(np.ceil(math_hypot(width, height)))
    # rho = x*cos(theta) + y*sin(theta) with theta in [0, pi) ranges over
    # [-width, diag]; shift by the negative bound to bin non-negatively.
    rho_offset = width + 1
    n_bins = diag + rho_offset + 2
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    grid_y_f = grid_y.ravel().astype(np.float64)
    grid_x_f = grid_x.ravel().astype(np.float64)
    del grid_y, grid_x
    thetas = np.arange(0.0, 180.0, float(theta_step_deg)) * np.pi / 180.0
    cells: list[tuple[float, int, int]] = []
    for t_index, theta in enumerate(thetas):
        rho = grid_x_f * math_cos(theta) + grid_y_f * math_sin(theta)
        binned = np.rint(rho).astype(np.int64) + rho_offset
        totals = np.bincount(binned, weights=flat, minlength=n_bins)
        counts = np.bincount(binned, minlength=n_bins).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            significance = np.abs(totals) / np.sqrt(np.maximum(counts, 1.0))
        hits = np.nonzero(significance >= float(seed_significance))[0]
        for rho_bin in hits:
            cells.append(
                (float(significance[rho_bin]), t_index, int(rho_bin))
            )
    if not cells:
        return []
    cells.sort(key=lambda item: -item[0])
    # Non-maximum suppression: adjacent (theta, rho) cells see the same
    # pixels; keep the strongest of each cluster.
    kept: list[tuple[float, int, int]] = []
    theta_step_rad = float(theta_step_deg) * np.pi / 180.0
    for significance, t_index, rho_bin in cells:
        theta = thetas[t_index]
        rho0 = rho_bin - rho_offset
        duplicate = False
        for _sig2, t2, rho_bin2 in kept:
            theta2 = thetas[t2]
            dtheta = abs(theta - theta2)
            if dtheta > np.pi / 2:
                dtheta = np.pi - dtheta
            if (
                dtheta <= 2.0 * theta_step_rad
                and abs((rho_bin2 - rho_offset) - rho0) <= 2
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append((significance, t_index, rho_bin))
        if len(kept) >= int(max_cells):
            break
    segments: list[tuple[int, int, int, int]] = []
    for _significance, t_index, rho_bin in kept:
        theta = thetas[t_index]
        rho0 = rho_bin - rho_offset
        rho = grid_x_f * math_cos(theta) + grid_y_f * math_sin(theta)
        support = np.abs(rho - rho0) <= half_width
        support_count = int(np.count_nonzero(support))
        if support_count < 2:
            continue
        polarity = 1.0 if flat[support].sum() >= 0 else -1.0
        # Line direction (unit, along-image): (cos(theta+90), sin(theta+90)).
        ux = -math_sin(theta)
        uy = math_cos(theta)
        ys_s = grid_y_f[support]
        xs_s = grid_x_f[support]
        z_s = flat[support]
        proj = xs_s * ux + ys_s * uy
        order = np.argsort(proj)
        proj_sorted = proj[order]
        px_sorted = xs_s[order]
        py_sorted = ys_s[order]
        z_sorted = z_s[order]
        # Run STRUCTURE from trigger-level pixels (same threshold the
        # width test uses): at a faint trail's ~9-18 % occupancy the
        # trigger set is sparse enough that noise-only spans break up,
        # while the trail's own triggers hold a run together across
        # max_line_gap bridges.
        member = z_sorted * polarity >= float(member_z)
        member_indices = np.nonzero(member)[0]
        if member_indices.size < 2:
            continue
        breaks = np.nonzero(
            np.diff(proj_sorted[member_indices]) > float(max_line_gap)
        )[0]
        start = 0
        bounds = list(breaks) + [len(member_indices) - 1]
        for end in bounds:
            lo = member_indices[start]
            hi = member_indices[end]
            span = float(proj_sorted[hi] - proj_sorted[lo])
            if end - start + 1 < 2 or span < float(min_length):
                start = end + 1
                continue
            # Coherence over the run's FULL band (all supporting pixels in
            # the span, not just the sparse members): the amplitude
            # information the vote-based Hough discarded.
            in_run = (proj_sorted >= proj_sorted[lo]) & (
                proj_sorted <= proj_sorted[hi]
            )
            run_sum = float(z_sorted[in_run].sum())
            run_count = int(np.count_nonzero(in_run))
            run_coherence = abs(run_sum) / np.sqrt(max(run_count, 1))
            if run_coherence < float(seed_significance):
                start = end + 1
                continue
            x1 = float(px_sorted[lo])
            y1 = float(py_sorted[lo])
            x2 = float(px_sorted[hi])
            y2 = float(py_sorted[hi])
            segments.append(
                (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            )
            start = end + 1
            if len(segments) >= int(max_segments):
                return segments
    return segments


def math_cos(theta: float) -> float:
    return float(np.cos(theta))


def math_sin(theta: float) -> float:
    return float(np.sin(theta))


def _analyze_pass(
    z_signed: np.ndarray,
    protected: np.ndarray | None,
    *,
    z_trig: float,
    width_z: float,
    z_ext: float,
    coherence_min: float,
    seed_significance: float,
    min_length: int,
    max_width_std: float,
    width_contrast_min: float,
    width_metric: str,
    max_line_gap: int,
    cap_pixels: int | None,
    detrend_box: int,
    detrend_filter: int,
    detrend: bool,
    level_map: np.ndarray | None = None,
    sigma_map: np.ndarray | None = None,
) -> SentinelAnalysis:
    """One seeding pass of the trigger -> Hough -> confirm pipeline."""
    z = np.asarray(z_signed, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError("analyze_sentinel expects a 2-D (H, W) z map.")
    height, width = z.shape
    finite = np.isfinite(z)
    if protected is not None:
        protected = np.asarray(protected, dtype=bool)
        if protected.shape != z.shape:
            raise ValueError("protected mask shape must match the z map.")
    else:
        protected = np.zeros(z.shape, dtype=bool)

    work = np.where(finite, z, 0.0).astype(np.float64)
    if detrend and work.size:
        from astrostack.faint_detection import mesh_background

        background = mesh_background(
            work, box=detrend_box, filter_size=detrend_filter
        )
        work = work - background
    work[~finite] = 0.0
    # Registration-residual veto (RISK_AUDIT S2-2): a frame-to-frame
    # alignment residual of up to ~0.5 px displaces local signal by
    # |grad(level)| x 0.5 ADU; where that can exceed the trigger threshold
    # the excursion is indistinguishable from an artifact.  Star RIMS are
    # exactly this shape — a thin high-z annulus around a quiet core that
    # the blob gate cannot see (measured: a 900-ADU star produced 5
    # spurious Hough segments on its rim ring).
    if level_map is not None and sigma_map is not None:
        level = np.asarray(level_map, dtype=np.float64)
        sigma_frame = np.asarray(sigma_map, dtype=np.float64)
        if level.shape == z.shape and sigma_frame.shape == z.shape:
            grad_y, grad_x = np.gradient(np.nan_to_num(level, nan=0.0))
            grad_mag = np.hypot(grad_y, grad_x)
            residual_bound_px = 0.5
            with np.errstate(invalid="ignore", divide="ignore"):
                veto = grad_mag * residual_bound_px >= z_trig * np.maximum(
                    sigma_frame, SIGMA_EPS
                )
            veto &= np.isfinite(grad_mag)
            if veto.any():
                protected = protected | veto
    work[protected] = 0.0
    z_abs = np.abs(work).astype(np.float32)

    trigger = z_abs >= z_trig
    # Dynamic star-core gate (RISK_AUDIT S2-2): compact blobs of trigger
    # pixels are star cores / saturated cores (registration residuals
    # produce exactly that shape), while a trail is a THIN SPARSE line
    # along which no 7-px disk of trigger pixels fits.  Blob cores are
    # dilated into the protected mask: they never vote in the Hough and
    # are never repaired.  The protected mask CANNOT be built from the
    # stack's psf-FDR mask — the pre-repair stack still contains the
    # trail, and the matched filter smears it into a ~9-px-wide ridge the
    # FDR flags wholesale (measured on the canary: 100% trail
    # self-protection, detection impossible).  The trigger-blob gate uses
    # the raw z geometry instead: trail thin => unprotected; core round
    # and solid => protected.
    blob_cores = ndimage.binary_opening(
        trigger, structure=_disk_structure(DEFAULT_CORE_BLOB_RADIUS)
    )
    if blob_cores.any():
        blob_protected = ndimage.binary_dilation(
            blob_cores, structure=_disk_structure(DEFAULT_STAR_PROTECT_RADIUS)
        )
        work[blob_protected] = 0.0
        z_abs = np.abs(work).astype(np.float32)
        trigger = z_abs >= z_trig
        protected = protected | blob_protected
    stats = {
        "z_trig": float(z_trig),
        "z_ext": float(z_ext),
        "coherence_min": float(coherence_min),
        "trigger_pixels": int(np.count_nonzero(trigger)),
        "protected_pixels": int(np.count_nonzero(protected)),
    }
    band_mask = np.zeros(z.shape, dtype=bool)
    segments: list[dict] = []
    if not trigger.any():
        stats["candidates"] = 0
        stats["accepted"] = 0
        stats["confirmed_pixels"] = 0
        stats["budget_exceeded"] = False
        return SentinelAnalysis(
            mask=band_mask.copy(), band_mask=band_mask, segments=segments, stats=stats
        )

    # Width-test pixel set stays at the design's z_trig regardless of the
    # seeding significance: the width statistic measures the geometry of
    # the coherent structure and a denser (lower-threshold) pixel set
    # would dilute it with noise.
    width_yx = np.nonzero(z_abs >= width_z)
    trig_y = width_yx[0].astype(np.float64)
    trig_x = width_yx[1].astype(np.float64)
    seed_segments = _hough_seed_segments(
        work,
        z.shape,
        member_z=float(z_trig),
        seed_significance=float(seed_significance),
        max_line_gap=int(max_line_gap),
        min_length=int(min_length),
    )
    candidates = len(seed_segments)
    stats["candidates"] = candidates
    stats["seed_significance"] = float(seed_significance)

    accepted = 0
    if candidates:
        # Greedy extraction in coherence order (matching pursuit on lines):
        # a parasitic candidate that merely crosses a strong trail derives
        # its band mean from the trail's pixels, so after the trail itself
        # is accepted its band is zeroed and the parasite's re-verified
        # coherence collapses.  Candidates are pre-scored once on the
        # original map and re-verified (cheap band reductions) against the
        # progressively zeroed map before acceptance.
        entries = seed_segments
        scored: list[tuple[float, tuple[int, int, int, int]]] = []
        for entry in entries:
            x1, y1, x2, y2 = (float(v) for v in entry)
            mean, core_count = _band_statistics(work, x1, y1, x2, y2, 1.0)
            if core_count < 12:
                continue
            scored.append(
                (
                    abs(mean) * np.sqrt(core_count),
                    (int(entry[0]), int(entry[1]), int(entry[2]), int(entry[3])),
                )
            )
        scored.sort(key=lambda item: -item[0])
        for initial_coherence, (ix1, iy1, ix2, iy2) in scored:
            if initial_coherence < coherence_min:
                break
            x1, y1, x2, y2 = (float(v) for v in (ix1, iy1, ix2, iy2))
            refit = _refit_segment(trig_x, trig_y, x1, y1, x2, y2)
            if refit is None:
                continue
            width_scale = _width_scale(refit["perp"], metric=width_metric)
            contrast = _width_density_contrast(
                trig_x,
                trig_y,
                refit["x1"],
                refit["y1"],
                refit["x2"],
                refit["y2"],
            )
            if width_scale > max_width_std and contrast < width_contrast_min:
                continue
            # Coherence: a real trail is a polarity-coherent excursion of
            # the signed z map; noise band-means cancel.  Re-verified on the
            # map with previously accepted bands zeroed.
            mean, core_count = _band_statistics(
                work, refit["x1"], refit["y1"], refit["x2"], refit["y2"], 1.0
            )
            if core_count < 12:
                continue
            coherence = abs(mean) * np.sqrt(core_count)
            if coherence < coherence_min:
                continue
            polarity = 1.0 if mean >= 0 else -1.0
            ex1, ey1 = _guided_extend(
                work,
                refit["x1"],
                refit["y1"],
                -refit["ux"],
                -refit["uy"],
                polarity,
                z_ext=z_ext,
            )
            ex2, ey2 = _guided_extend(
                work,
                refit["x2"],
                refit["y2"],
                refit["ux"],
                refit["uy"],
                polarity,
                z_ext=z_ext,
            )
            seg_len = math_hypot(ex2 - ex1, ey2 - ey1)
            if seg_len < min_length:
                continue
            accepted += 1
            segments.append(
                {
                    "x1": ex1,
                    "y1": ey1,
                    "x2": ex2,
                    "y2": ey2,
                    "width_std": width_scale,
                    "width_contrast": float(contrast),
                    "coherence": float(coherence),
                    "length": seg_len,
                }
            )
            seg_band = _segment_band_mask(
                z.shape, ex1, ey1, ex2, ey2, half_width=1.5
            )
            band_mask |= seg_band
            # Remove the accepted band's evidence so parasitic candidates
            # that crossed it lose their borrowed coherence.
            work[seg_band] = 0.0

    band_mask &= ~protected
    band_mask &= finite
    confirmed = ndimage.binary_dilation(
        band_mask, structure=np.ones((3, 3), dtype=bool)
    )
    confirmed &= ~protected
    confirmed &= finite
    confirmed_px = int(np.count_nonzero(confirmed))
    stats["accepted"] = accepted
    stats["confirmed_pixels"] = confirmed_px
    stats["budget_exceeded"] = bool(
        cap_pixels is not None and confirmed_px > int(cap_pixels)
    )
    return SentinelAnalysis(
        mask=confirmed, band_mask=band_mask, segments=segments, stats=stats
    )


def _segment_band_mask(
    shape: tuple[int, int],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    half_width: float,
) -> np.ndarray:
    """Boolean mask of pixels within ``half_width`` of the segment."""
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    r = int(math_hypot(x2 - x1, y2 - y1) + half_width) + 2
    cx = int(round((x1 + x2) * 0.5))
    cy = int(round((y1 + y2) * 0.5))
    y0 = max(0, cy - r)
    y1b = min(height, cy + r + 1)
    x0 = max(0, cx - r)
    x1b = min(width, cx + r + 1)
    if y1b <= y0 or x1b <= x0:
        return mask
    yy, xx = np.mgrid[y0:y1b, x0:x1b]
    dist, _ = _point_segment_metrics(
        xx.ravel().astype(np.float64),
        yy.ravel().astype(np.float64),
        x1,
        y1,
        x2,
        y2,
    )
    mask[y0:y1b, x0:x1b] = (dist <= half_width).reshape(yy.shape)
    return mask


def build_protected_mask(
    stack: np.ndarray,
    sigma_map: np.ndarray | None = None,
    *,
    saturation_mask: np.ndarray | None = None,
    star_radius: int = DEFAULT_STAR_PROTECT_RADIUS,
    sat_radius: int = DEFAULT_SAT_PROTECT_RADIUS,
) -> np.ndarray:
    """Static protected science mask P (DESIGN 1b, golden rule).

    P = dilate(sat_mask, 2) | ~finite(coverage).  Star-core protection is
    DYNAMIC, computed inside :func:`analyze_sentinel` from the sentinel z
    geometry (compact trigger blobs), because the pre-repair stack still
    contains the trail: the matched-filtered psf-FDR star mask flags the
    trail itself as the strongest "sources" in the frame and would shield
    the artifact from its own detection (measured on the canary: a
    14-sigma final-stack trail was 100% self-protected under the FDR
    mask, detection impossible).  ``sigma_map`` is accepted for
    compatibility and ignored.  Protected pixels never vote in the Hough
    and are intersected out of the repair mask: a repair decision is
    never applied to a protected science pixel.
    """
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim == 3:
        with np.errstate(invalid="ignore"):
            luminance = np.nanmean(stack, axis=0)
    else:
        luminance = stack
    protected = ~np.isfinite(luminance)
    if saturation_mask is not None:
        saturation_mask = np.asarray(saturation_mask, dtype=bool)
        if saturation_mask.shape == luminance.shape and saturation_mask.any():
            protected |= ndimage.binary_dilation(
                saturation_mask, structure=_disk_structure(sat_radius)
            )
    return protected


def _disk_structure(radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def boxes_from_mask(
    mask: np.ndarray,
    *,
    pad: int = REPAIR_PAD_PX,
    dilate: int = REPAIR_DILATE_PX,
) -> list[tuple[int, int, int, int]]:
    """Merge the confirmed mask into padded bounding boxes (DESIGN 3 step 2).

    Components are computed on ``dilate(mask, disk(dilate))`` so adjacent
    trail pieces share a box; boxes are padded by ``pad`` px (>= FWHM +
    registration jitter + the 2-px cosmetic-correction neighbourhood) and
    clipped to the frame.  Returns (y0, y1, x0, x1) with exclusive ends.
    """
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    if not mask.any():
        return []
    work = mask
    if dilate > 0:
        work = ndimage.binary_dilation(mask, structure=_disk_structure(dilate))
    labels, count = ndimage.label(work)
    boxes: list[list[int]] = []
    for slice_y, slice_x in ndimage.find_objects(labels):
        y0 = max(0, slice_y.start - pad)
        y1 = min(height, slice_y.stop + pad)
        x0 = max(0, slice_x.start - pad)
        x1 = min(width, slice_x.stop + pad)
        boxes.append([y0, y1, x0, x1])
    # Merge overlapping/adjacent boxes (transitive).
    merged = True
    while merged:
        merged = False
        out: list[list[int]] = []
        for box in boxes:
            hit = None
            for other in out:
                if (
                    box[0] <= other[1] and box[1] >= other[0]
                    and box[2] <= other[3] and box[3] >= other[2]
                ):
                    hit = other
                    break
            if hit is None:
                out.append(box)
            else:
                hit[0] = min(hit[0], box[0])
                hit[1] = max(hit[1], box[1])
                hit[2] = min(hit[2], box[2])
                hit[3] = max(hit[3], box[3])
                merged = True
        boxes = out
    return [(b[0], b[1], b[2], b[3]) for b in boxes]


def offender_core_mask(
    tiles: np.ndarray,
    mask: np.ndarray,
    sigma_pred: np.ndarray | None,
) -> np.ndarray:
    """Trail-core subset of a repair box mask (DESIGN 3 step 4).

    ``tiles`` holds the N aligned box tiles; ``mask`` is the (h, w) repair
    mask restricted to the box.  Returns the bool (h, w) CORE: mask pixels
    where the max over frames of the per-pixel deviation
    ``d_i = |x_i - nanmedian_N|`` exceeds ``CORE_MAX_DEV_Z`` times the
    tiles' own robust per-pixel frame scatter (the MAD of ``d_i`` across
    frames, scaled to sigma — NOT the sentinel sigma_pred, whose unit is
    the standard error of a group-MEAN difference, ~sqrt(2/n) smaller, and
    would put every noise pixel over the gate).  A dilated+pad confirm
    mask is mostly clean sky; the core tightens the offender scoring AND
    the NaN-seeding onto the actual trail pixels, where the offender's
    deviation is huge (a canary 6-sigma single-frame trail gives d/sigma
    ~ 6; under the null the max of ~24 |N(0,1)| deviations stays below
    ~3).

    When ``sigma_pred`` is None (offender unit tests, callers without the
    sentinel sigma map) or the core covers >= ``CORE_NEAR_TOTAL_FRACTION``
    of the mask, the full mask is returned (nothing is gained by shaving
    the perimeter, and the plain full-mask scoring/seed path stays stable).
    """
    tiles = np.asarray(tiles, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if tiles.ndim not in (3, 4) or tiles.shape[1:] != mask.shape + tiles.shape[3:]:
        raise ValueError(
            "offender_core_mask expects tiles shaped (N, h, w) or (N, h, w, C)."
        )
    if not mask.any() or tiles.shape[0] == 0:
        return mask.copy()
    with np.errstate(invalid="ignore"):
        median_all = np.nanmedian(tiles, axis=0)
    deviation = np.abs(tiles - median_all)
    if tiles.ndim == 4:
        # Dominant-channel deviation magnitude (the same channel pick the
        # sentinel z map uses).  -inf for all-NaN channels so the max
        # stays finite without All-NaN warnings.
        dev_2d = np.max(
            np.where(np.isfinite(deviation), deviation, -np.inf), axis=-1
        )
    else:
        dev_2d = deviation
    with np.errstate(invalid="ignore"):
        scale = 1.4826 * np.nanmedian(dev_2d, axis=0)
    scale = np.maximum(scale, SIGMA_EPS)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_dev = dev_2d / scale[None, ...]
        max_z = np.nanmax(z_dev, axis=0)
    core = mask & np.isfinite(max_z) & (max_z > CORE_MAX_DEV_Z)
    if np.count_nonzero(core) < CORE_NEAR_TOTAL_FRACTION * np.count_nonzero(mask):
        return core
    return mask.copy()


def identify_offenders(
    tiles: np.ndarray,
    mask: np.ndarray,
    sigma_pred: np.ndarray | None,
    *,
    factor: float = 3.0,
) -> np.ndarray:
    """Frame-level offender identification (DESIGN 3 step 4).

    ``tiles`` holds the N aligned box tiles; ``mask`` is the (h, w) repair
    mask restricted to the box.  Per-frame score
    ``q_i = 75th percentile over the CORE subset of |x_i - nanmedian_N|``
    (see :func:`offender_core_mask`); the offender set is
    ``{i : q_i > max(factor*median_j q_j, factor*median sigma_pred in
    mask)}`` — a trail contaminates the core in exactly one frame (bursts
    flag 2-3 frames).  Returns
    ``(offender_frame_indices, per_frame_scores)``.

    The design's median statistic is diluted on the DILATED repair mask:
    for a 2-3 px trail only ~30-50% of the band's pixels are trail core,
    so the median deviation of the offender frame lands in the clean
    majority (measured: offender q = 21 vs clean median 13, threshold 39
    — missed).  Scoring over the core fixes the dilution: q_i is the P75
    over the trail pixels themselves (offender q ~ A, clean q ~ noise
    P75) while staying robust to a minority of hot pixels.
    """
    tiles = np.asarray(tiles, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if tiles.ndim not in (3, 4) or tiles.shape[1:] != mask.shape + tiles.shape[3:]:
        raise ValueError(
            "identify_offenders expects tiles shaped (N, h, w) or (N, h, w, C)."
        )
    n_frames = tiles.shape[0]
    empty_scores = np.zeros(n_frames, dtype=np.float64)
    if not mask.any() or n_frames == 0:
        return empty_scores.astype(int), empty_scores
    core = offender_core_mask(tiles, mask, sigma_pred)
    with np.errstate(invalid="ignore"):
        median_all = np.nanmedian(tiles, axis=0)
    deviation = np.abs(tiles - median_all)
    if tiles.ndim == 4:
        dev_masked = np.where(core[..., None], deviation, np.nan)
    else:
        dev_masked = np.where(core, deviation, np.nan)
    with np.errstate(invalid="ignore"):
        scores = np.nanquantile(
            dev_masked.reshape(n_frames, -1), 0.75, axis=1
        )
    scores = np.where(np.isfinite(scores), scores, 0.0)
    finite_scores = scores[np.isfinite(scores)]
    median_score = float(np.median(finite_scores)) if finite_scores.size else 0.0
    if sigma_pred is not None:
        sigma_values = np.asarray(sigma_pred, dtype=np.float64)[mask]
        sigma_values = sigma_values[np.isfinite(sigma_values)]
        median_sigma = float(np.median(sigma_values)) if sigma_values.size else 0.0
    else:
        median_sigma = 0.0
    threshold = max(factor * median_score, factor * median_sigma)
    offenders = np.nonzero(scores > threshold)[0]
    return offenders.astype(int), scores


def sentinel_sidecar_path(output_path) -> "Path":
    """Default sentinel sidecar path: ``<output stem>_sentinel.fits``.

    Mirrors ``_rejection_map_fits_path`` — the sidecar lives beside the
    stack output; collision checks against inputs/outputs are the caller's
    (fits_stack) responsibility.
    """
    from pathlib import Path as _Path

    output_path = _Path(output_path)
    return output_path.with_name(f"{output_path.stem}_sentinel.fits")


def write_sentinel_fits(
    path,
    z_map: np.ndarray,
    mask: np.ndarray,
    *,
    info: dict,
    groups: np.ndarray | None = None,
) -> None:
    """Write the sentinel sidecar: float32 z primary + uint8 mask extension.

    ``z_map`` is the finalized (H, W) float32 z map (NaN = never sampled,
    fewer than MIN_GROUP_SAMPLES finite frames in either group); ``mask``
    the (H, W) uint8 confirmed repair mask (1 = repaired).  Provenance
    header cards mirror the rejection-map convention (REJMAP/REJN/...):

    - ``SENTZ``    1 (sidecar format id)
    - ``SENTN``    total frames
    - ``SENTNA`` / ``SENTNB``  group A / B frame counts
    - ``SENTGRP``  grouping mode + seed (e.g. ``random/seed=12345``)
    - ``SENTK``    trigger threshold z_trig
    - ``SENTCAP``  repair budget cap (% of frame)
    - ``SENTFLR``  noise-model floor id
    - ``SENTDET``  detrend mesh box (0 = disabled)
    - ``SENTREP``  1 when a repair pass ran
    - ``SENTNPX``  repaired pixel count (repair runs)
    - ``SENTFRM``  offender frame indices (repair runs)
    - per-frame ``SGRP`` HISTORY cards ``<index> A|B|X``
    """
    import astropy.io.fits as fits

    z_map = np.asarray(z_map, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.shape != z_map.shape:
        raise ValueError(
            f"Sentinel mask shape {mask.shape} does not match the z map "
            f"{z_map.shape}."
        )
    header = fits.Header()
    header["SENTZ"] = ("1", "Sentinel z map (d/sigma_pred, NaN=never sampled)")
    header["SENTN"] = (int(info.get("n_frames", 0)), "Frames seen by the sentinel")
    header["SENTNA"] = (int(info.get("n_a", 0)), "Frames in group A")
    header["SENTNB"] = (int(info.get("n_b", 0)), "Frames in group B")
    header["SENTGRP"] = (
        str(info.get("grouping", "unknown")),
        "Grouping mode + seed",
    )
    header["SENTK"] = (float(info.get("z_trig", DEFAULT_Z_TRIG)), "Trigger threshold (z)")
    header["SENTCAP"] = (
        float(info.get("cap_percent", DEFAULT_CAP_PERCENT)),
        "Repair budget cap (% of frame)",
    )
    header["SENTFLR"] = (
        str(info.get("floor", "gain19.4183/bias1018.3")),
        "Noise-model floor (sigma_pred lower bound)",
    )
    header["SENTDET"] = (
        int(info.get("detrend_box", DEFAULT_DETREND_BOX)),
        "Detrend mesh box (0 = disabled)",
    )
    header["SENTREP"] = (
        1 if info.get("repaired") else 0,
        "Targeted repair pass ran",
    )
    if info.get("repaired"):
        header["SENTNPX"] = (
            int(info.get("repaired_pixels", 0)),
            "Repaired pixels",
        )
        header["SENTFRM"] = (
            str(info.get("offender_frames", ""))[:60],
            "Offender frame indices (repair)",
        )
    if groups is not None:
        for index, group in enumerate(np.asarray(groups).tolist()):
            marker = "X" if int(group) == GROUP_EXCLUDED else (
                "A" if int(group) == GROUP_A else "B"
            )
            header.add_history(f"SGRP {index} {marker}")
    primary = fits.PrimaryHDU(data=z_map, header=header)
    mask_hdu = fits.ImageHDU(data=mask, name="MASK")
    mask_hdu.header["SENTM"] = ("1", "Confirmed repair mask (1=repaired)")
    fits.HDUList([primary, mask_hdu]).writeto(path, overwrite=True, checksum=True)
