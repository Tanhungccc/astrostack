"""E25 dawn-ramp auto-exclusion gate (card 41 PART B, adjudication ruling 3).

A light series that runs into astronomical dawn carries a monotone sky
brightening in its trailing frames (digest 16, M45: stable medians 1245-1328
ADU vs a tail climbing to 28311).  Averaging those frames bakes a background
level shift - and, because the brightening is time-dependent, a residual
gradient - into the stack that no per-frame scalar normalization can remove
(adjudication 25 §3: "scalar add+scale cannot remove the spatial dawn-sky
gradient").  The gate therefore *excludes the frames*, before normalize and
before reference selection.

Frozen rule v1 (card 41 §B.2 - thresholds are calibration evidence, changing
any of them requires a new E25 + M45 ``--stats-only`` run):

* ``M*``  = median over all per-frame ``star_masked_median`` values (robust
  to <= 50% contaminated frames).
* **R1 (level)**      : exclude frame ``i`` iff
  ``star_masked_median_i > 10 x M*``.
* **R2 (monotone ramp)**: over the trailing ``W=12`` frames (minimum 8),
  fire iff ``spearmanr(frame_index, median_series).statistic >= 0.9`` AND
  ``p <= 0.05`` AND ``max(median over W) > 3 x M*``.  When R2 fires, the
  excluded set is the *monotone tail*: every frame after the last index with
  ``median <= 1.5 x M*`` (onset = that index + 1).
* Verdict per frame: ``KEEP`` | ``EXCL_R1_LEVEL`` | ``EXCL_R2_RAMP``.
* A gate that would exclude **every** frame (``M*`` NaN, or every frame
  above the R1 threshold) raises :class:`StackError` - never an empty stack.

Gate statistic (card 41 §B.1, frozen): ``star_masked_median`` is a one-pass
sigma-clipped median over the SAME 1/4-downsample full-frame read the
normalization pre-pass uses::

    med = median(x); mad = median(|x - med|)
    keep = x < med + 3 * 1.4826 * mad      (one pass, clip above only)
    return median(x_keep)

This is "median over star-masked samples" at 1/16 the I/O of true star
masking and needs no star detection: stars are the sparse positive outliers
the clip removes, while a dawn-ramp tail (the WHOLE frame bright) survives
the clip intact (M45 tail median 28311 stays ~28k).  The same pass caches
the raw 1/4-downsample medians (the R2 trend series) and the per-channel
median/MAD pairs the IKSS normalize pre-pass consumes, so normalize never
re-reads the set.

Module layout follows the clean-code doctrine (report 26): ``FrameStat``,
``ExclusionPolicy``, ``ExclusionVerdict`` and ``ExclusionDecision`` are
frozen dataclasses; :func:`decide_exclusions` is a pure numpy function (no
I/O, no logging); :func:`collect_ramp_stats` is the single bounded I/O pass
(reusing ``fits_io.read_tile``, the exact read pattern of
``fits_stack._estimate_frame_normalization``).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from astrostack.errors import StackError
from astrostack.fits_io import read_tile

# CAP-EXCEED(file>400): card 41 §B.7 file map keeps the frozen rule v1 —
# policy dataclass, the shared stats pass and the pure decision — in ONE
# module; splitting the decision from the stat container it adjudicates
# would fork the one-algorithm-one-implementation rule (doctrine 26 §7).

__all__ = [
    "ExclusionDecision",
    "ExclusionPolicy",
    "ExclusionVerdict",
    "FrameStat",
    "collect_ramp_stats",
    "decide_exclusions",
    "rolling_window_rho",
]

#: Consistent-Gaussian MAD->sigma factor (identical constant the IKSS
#: normalize pre-pass uses; also Siril's IKSS scale estimator).
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class ExclusionPolicy:
    """Frozen v1 thresholds (card 41 §B.2 - do not retune without a gate run).

    Attributes mirror the rule constants: ``window``/``min_window`` bound the
    R2 trailing window, ``level_ratio`` is the R1 10x factor, ``window_ratio``
    the R2 3x factor, ``onset_ratio`` the 1.5x tail anchor, ``rho_min``/
    ``p_max`` the Spearman acceptance band, ``clip_sigma`` the one-pass clip
    and ``min_samples`` the per-frame degenerate-sample floor (mirrors the
    normalize pre-pass guard).  ``policy_id`` is stamped verbatim into the
    ``EXCLPOL`` header card and telemetry so runs are auditable.
    """

    window: int = 12
    min_window: int = 8
    level_ratio: float = 10.0
    window_ratio: float = 3.0
    onset_ratio: float = 1.5
    rho_min: float = 0.9
    p_max: float = 0.05
    clip_sigma: float = 3.0
    mad_to_sigma: float = MAD_TO_SIGMA
    min_samples: int = 16
    policy_id: str = "ramp-v1"


@dataclass(frozen=True)
class FrameStat:
    """Per-frame gate statistics from one bounded 1/4-downsample read.

    ``raw_median`` is the plain median of the pooled downsample samples (the
    R2 trend series); ``star_masked_median`` the one-pass sigma-clipped
    median (the R1/M* level statistic).  ``locations``/``scales`` carry the
    per-channel (median, 1.4826*MAD) pairs in the exact format
    ``fits_stack._estimate_frame_normalization`` produces, so the normalize
    pre-pass can consume this pass instead of re-reading (they are single
    NaN entries when the read failed, mirroring that helper's contract).
    Both medians are NaN when fewer than ``min_samples`` finite samples were
    read.
    """

    name: str
    path: Path
    raw_median: float
    star_masked_median: float
    n_samples: int
    locations: tuple[float, ...]
    scales: tuple[float, ...]


@dataclass(frozen=True)
class ExclusionVerdict:
    """One frame's gate outcome (card 41 §B.2 verdict vocabulary)."""

    index: int
    name: str
    verdict: str  # "KEEP" | "EXCL_R1_LEVEL" | "EXCL_R2_RAMP"
    rule: str  # "R1_LEVEL" | "R2_RAMP" | ""
    median: float  # star_masked_median (NaN when degenerate)
    ratio_vs_ref: float  # median / M* (NaN when M* is NaN)
    trend_median: float  # raw 1/4-downsample median (R2 series)


@dataclass(frozen=True)
class ExclusionDecision:
    """Pure result of :func:`decide_exclusions` (no I/O, no logging)."""

    m_star: float
    verdicts: tuple[ExclusionVerdict, ...]
    excluded_indices: tuple[int, ...]
    kept_indices: tuple[int, ...]
    r2_fired: bool
    r2_onset: int | None
    window_rho: float | None
    window_p: float | None
    policy_id: str


def clipped_median(
    samples: np.ndarray,
    *,
    clip_sigma: float = 3.0,
    mad_to_sigma: float = MAD_TO_SIGMA,
) -> float:
    """One-pass sigma-clipped median ("star-masked" median, card 41 §B.1).

    Formula (frozen): ``med = median(x)``; ``mad = median(|x - med|)``;
    keep ``x < med + clip_sigma * mad_to_sigma * mad`` (clip ABOVE only -
    stars are sparse positive outliers, a dawn-ramp tail is a whole-frame
    level shift the clip cannot hide); return ``median(x_keep)``.  When the
    clip degenerates (``mad == 0`` keeps nothing - exact-integer synthetic
    frames) the plain median IS the star-masked median, so it is returned;
    this branch is part of the formula, not a fallback swallow.
    """
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return math.nan
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    threshold = med + clip_sigma * mad_to_sigma * mad
    kept = finite[finite < threshold]
    if kept.size == 0:
        return med
    return float(np.median(kept))


def mad_to_sigma_fallback(mad: float, finite: np.ndarray) -> float:
    """Normalize scale estimate: 1.4826*MAD, std when MAD degenerates.

    Bit-identical to the ``_frame_stats`` helper inside
    ``fits_stack._estimate_frame_normalization`` (its ``mad > 0 else std``
    branch) - the normalize pre-pass consumes these scales verbatim, so the
    two paths must agree sample-for-sample.
    """
    return 1.4826 * mad if mad > 0 else float(np.std(finite))


def _rust_frame_stats():
    """Return ``astrostack_core_rs.quality`` with ``frame_stats_2d_*`` unless disabled."""
    import sys as _sys

    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in (
        "1", "true", "yes",
    ):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None and hasattr(mod, "frame_stats_2d_u16"):
            return mod
    except Exception:
        pass
    rs_py = Path(__file__).resolve().parents[3] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "quality", None)
            if mod is not None and hasattr(mod, "frame_stats_2d_u16"):
                return mod
        except Exception:
            return None
    return None


def frame_stats_from_data(
    path: Path,
    data: np.ndarray,
    policy: ExclusionPolicy,
) -> FrameStat:
    """Pure: derive all gate/normalize stats from one pre-read frame (C1b).

    The statistics half of :func:`_frame_stat`, minus the read, so a caller
    that already holds the full frame (AP-21/C1b: the black/corrupt guard's
    shared contiguous read, card 56) computes the SAME numbers without a
    second traversal.  ``data`` is the full frame as ``read_tile`` returns
    it (float32, 2-D mosaic or 3-D RGB, or uint16 2-D raw).  Field-for-field
    identical to ``_frame_stat`` on the same pixels — pinned by
    ``tests/test_frame_stats_pass.py``.
    """
    if isinstance(data, np.ndarray) and data.ndim == 2 and data.size > 0:
        rs_mod = _rust_frame_stats()
        if rs_mod is not None:
            if data.dtype == np.uint16:
                n_samples, raw, masked, scale = rs_mod.frame_stats_2d_u16(
                    np.ascontiguousarray(data),
                    int(policy.min_samples),
                    float(policy.clip_sigma),
                    float(policy.mad_to_sigma),
                )
                return FrameStat(
                    name=path.name,
                    path=path,
                    raw_median=float(raw),
                    star_masked_median=float(masked),
                    n_samples=int(n_samples),
                    locations=(float(raw),),
                    scales=(float(scale),),
                )
            if data.dtype == np.float32:
                n_samples, raw, masked, scale = rs_mod.frame_stats_2d_f32(
                    np.ascontiguousarray(data),
                    int(policy.min_samples),
                    float(policy.clip_sigma),
                    float(policy.mad_to_sigma),
                )
                return FrameStat(
                    name=path.name,
                    path=path,
                    raw_median=float(raw),
                    star_masked_median=float(masked),
                    n_samples=int(n_samples),
                    locations=(float(raw),),
                    scales=(float(scale),),
                )
    if data.ndim == 3:
        sub = data[:, ::4, ::4]
        channels = [np.asarray(c).ravel() for c in sub]
    else:
        sub = data[::4, ::4]
        channels = [np.asarray(sub).ravel()]
    locations: list[float] = []
    scales: list[float] = []
    pooled: list[np.ndarray] = []
    for channel in channels:
        # Native float32 sample handling mirrors
        # fits_stack._estimate_frame_normalization._frame_stats exactly
        # (np.median on the float32 samples, MAD promoted via the float
        # subtract) so the normalize pre-pass can consume these numbers
        # bit-identically instead of re-reading (card 41 §B.1 dedup).
        finite = channel[np.isfinite(channel)]
        pooled.append(finite)
        if finite.size < policy.min_samples:
            locations.append(math.nan)
            scales.append(math.nan)
            continue
        med = float(np.median(finite))
        mad = float(np.median(np.abs(finite - med)))
        locations.append(med)
        scales.append(mad_to_sigma_fallback(mad, finite))
    samples = np.concatenate(pooled) if pooled else np.empty(0)
    if samples.size < policy.min_samples:
        raw = math.nan
        masked = math.nan
        n_samples = int(samples.size)
    else:
        raw = float(np.median(samples))
        masked = clipped_median(
            samples,
            clip_sigma=policy.clip_sigma,
            mad_to_sigma=policy.mad_to_sigma,
        )
        n_samples = int(samples.size)
    return FrameStat(
        name=path.name,
        path=path,
        raw_median=raw,
        star_masked_median=masked,
        n_samples=n_samples,
        locations=tuple(float(v) for v in locations),
        scales=tuple(float(v) for v in scales),
    )


def _frame_stat(
    path: Path,
    shape: tuple[int, int],
    policy: ExclusionPolicy,
) -> FrameStat:
    """Read one frame's 1/4 downsample and derive all gate/normalize stats.

    I/O pattern copied from ``fits_stack._estimate_frame_normalization``:
    one full-frame ``read_tile`` + stride-4 subsample (1/16 the samples),
    per-channel median + 1.4826*MAD with the identical degenerate guards.
    Any read failure yields NaN statistics (the frame stays; the upstream
    black/corrupt reject and the normalize fallback own that failure).
    """
    try:
        data = read_tile(path, 0, shape[0])
    except Exception:
        return FrameStat(
            name=path.name,
            path=path,
            raw_median=math.nan,
            star_masked_median=math.nan,
            n_samples=0,
            locations=(math.nan,),
            scales=(math.nan,),
        )
    return frame_stats_from_data(path, data, policy)


def collect_ramp_stats(
    paths: Sequence[Path],
    shape: tuple[int, int],
    *,
    policy: ExclusionPolicy | None = None,
    workers: int | None = None,
) -> list[FrameStat]:
    """One bounded 1/4-downsample read per frame (card 41 §B.1 pre-pass).

    Thread-pooled exactly like ``fits_stack._estimate_frame_normalization``
    (same worker count resolution, same per-frame read budget through the
    shared ``fits_io`` FD limiter).  Returns one :class:`FrameStat` per path
    in input order.  Deterministic: statistics are order-independent.
    """
    policy = policy or ExclusionPolicy()
    if workers is None or workers <= 0:
        # Mirror fits_stack._cpu_worker_count (module-local copy keeps this
        # importable without fits_stack; the formula is its docstring fact).
        workers = max(1, min(24, int(math.ceil((os.cpu_count() or 2) * 0.8))))
    frame_paths = [Path(path) for path in paths]
    if len(frame_paths) <= workers:
        return [_frame_stat(path, shape, policy) for path in frame_paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda p: _frame_stat(p, shape, policy), frame_paths))


def _spearman(
    indices: np.ndarray, values: np.ndarray
) -> tuple[float, float]:
    """Spearman rho + p for one window (NaN, NaN on degenerate input).

    scipy.stats.spearmanr is the frozen estimator (card 41 §B.2; scipy is
    already a dependency).  A constant window (all-equal medians) makes rho
    undefined - scipy emits a RuntimeWarning and returns NaN; that is a
    no-fire signal, so the warning is suppressed and NaN propagated.
    """
    import warnings

    from scipy.stats import spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spearmanr(indices, values)
    return float(result.statistic), float(result.pvalue)


def _window_rho_at(
    medians: np.ndarray, end: int, window: int
) -> tuple[float, float]:
    """Spearman (rho, p) of the ``window`` frames ending at ``end``."""
    start = end - window + 1
    indices = np.arange(start, end + 1, dtype=np.float64)
    return _spearman(indices, medians[start : end + 1])


def rolling_window_rho(
    stats: Sequence[FrameStat],
    *,
    policy: ExclusionPolicy | None = None,
) -> list[float | None]:
    """Per-frame trailing-window Spearman rho (``--stats-only`` diagnostics).

    Row ``i`` carries the rho of the ``policy.window``-frame window ending
    at ``i`` once ``policy.min_window`` frames exist, else ``None``.  This
    is display-only (the frozen rule uses the single trailing window); it
    exists so the M45 table shows WHERE the monotone trend starts.
    """
    policy = policy or ExclusionPolicy()
    medians = np.asarray([stat.raw_median for stat in stats], dtype=np.float64)
    out: list[float | None] = []
    for end in range(len(stats)):
        if end + 1 < policy.min_window:
            out.append(None)
            continue
        window = min(policy.window, end + 1)
        rho, _p = _window_rho_at(medians, end, window)
        out.append(rho)
    return out


def decide_exclusions(
    stats: Sequence[FrameStat],
    policy: ExclusionPolicy | None = None,
    *,
    apply: bool = True,
) -> ExclusionDecision:
    """Apply frozen rule v1 (card 41 §B.2) to per-frame stats. Pure.

    ``M*`` is the median of all finite ``star_masked_median`` values
    (nanmedian: unreadable frames must not poison the level anchor).  R1
    excludes frames whose star-masked median exceeds ``level_ratio * M*``.
    R2 evaluates the trailing ``min(window, N)`` frames of the RAW median
    series (card 41 §B.1: the raw 1/4-downsample medians are the trend
    series) once at least ``min_window`` frames exist; when it fires, the
    excluded set is the monotone tail after the last frame at or below
    ``onset_ratio * M*``.  A frame hit by both rules reports R1 (the stronger
    claim); verdict vocabulary is ``KEEP``/``EXCL_R1_LEVEL``/``EXCL_R2_RAMP``.

    ``apply=False`` is the auditable ``keep_ramp_frames`` override: verdicts
    are computed exactly the same but nothing is excluded and the
    empty-stack guard does not raise (the user explicitly asked to keep the
    ramp).  With ``apply=True`` a decision that would exclude every frame -
    ``M*`` NaN (no frame measurable), or the (mathematically unreachable
    with a finite ``M*`` but guarded) case of every frame above the R1
    threshold - raises ``StackError("auto-exclusion would reject every
    frame")``: never an empty stack.
    """
    policy = policy or ExclusionPolicy()
    masked = np.asarray(
        [stat.star_masked_median for stat in stats], dtype=np.float64
    )
    trend = np.asarray([stat.raw_median for stat in stats], dtype=np.float64)
    n = len(stats)
    finite_masked = masked[np.isfinite(masked)]
    m_star = float(np.median(finite_masked)) if finite_masked.size else math.nan

    # R2 (evaluated first so its tail can merge with R1 hits):
    r2_fired = False
    r2_onset: int | None = None
    window_rho: float | None = None
    window_p: float | None = None
    r2_indices: set[int] = set()
    if n >= policy.min_window:
        window = min(policy.window, n)
        rho, p = _window_rho_at(trend, n - 1, window)
        finite_window = trend[n - window :][np.isfinite(trend[n - window :])]
        if math.isfinite(rho) and math.isfinite(p) and finite_window.size:
            window_rho = rho
            window_p = p
            window_max = float(np.max(finite_window))
            if (
                rho >= policy.rho_min
                and p <= policy.p_max
                and math.isfinite(m_star)
                and window_max > policy.window_ratio * m_star
            ):
                r2_fired = True
                below = np.flatnonzero(trend <= policy.onset_ratio * m_star)
                if below.size:
                    # Onset = last frame still at/below 1.5x M*, +1 (B.2).
                    r2_onset = int(below[-1]) + 1
                    r2_indices = set(range(r2_onset, n))
                else:
                    # No frame at/below the onset anchor: the "tail" is the
                    # whole series; the empty-stack guard below raises in
                    # apply mode instead of silently stacking nothing.
                    r2_onset = 0
                    r2_indices = set(range(n))

    # R1 (level):
    r1_indices: set[int] = set()
    if math.isfinite(m_star):
        for index in range(n):
            median_i = masked[index]
            if math.isfinite(median_i) and median_i > policy.level_ratio * m_star:
                r1_indices.add(index)

    excluded = r1_indices | r2_indices
    verdicts = []
    for index, stat in enumerate(stats):
        median_i = float(masked[index])
        ratio = median_i / m_star if math.isfinite(m_star) and math.isfinite(median_i) else math.nan
        if index in r1_indices:
            verdict, rule = "EXCL_R1_LEVEL", "R1_LEVEL"
        elif index in r2_indices:
            verdict, rule = "EXCL_R2_RAMP", "R2_RAMP"
        else:
            verdict, rule = "KEEP", ""
        verdicts.append(
            ExclusionVerdict(
                index=index,
                name=stat.name,
                verdict=verdict,
                rule=rule,
                median=median_i,
                ratio_vs_ref=ratio,
                trend_median=float(trend[index]),
            )
        )

    if apply and (math.isnan(m_star) or len(excluded) == n):
        raise StackError(
            "auto-exclusion would reject every frame "
            f"(policy {policy.policy_id}, M*={m_star!r}, n={n})"
        )

    if not apply:
        # Auditable override (keep_ramp_frames): the verdicts above stay
        # exactly as computed, but the decision excludes nothing.
        excluded = set()

    kept = tuple(index for index in range(n) if index not in excluded)
    return ExclusionDecision(
        m_star=m_star,
        verdicts=tuple(verdicts),
        excluded_indices=tuple(sorted(excluded)),
        kept_indices=kept,
        r2_fired=r2_fired,
        r2_onset=r2_onset,
        window_rho=window_rho,
        window_p=window_p,
        policy_id=policy.policy_id,
    )
