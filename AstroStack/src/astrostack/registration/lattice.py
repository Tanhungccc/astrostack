"""Star-lattice translation estimation immune to fixed-pattern noise (D8).

Why this exists
---------------
On the real Seestar S30 frames the established phase-correlation path returns
``(0, 0)`` for **every** frame: an audit over 475 Eagle frames (2026-11-10)
found ``|app shift| < 0.05 px`` on 475/475 frames while the true dither had
p50 43.7 px, and 79 % of the frames were off by more than one pixel (p50 error
39 px, max 118 px).  Two causes, both structural rather than a tuning issue:

* The sensor carries a **static fixed-pattern** (per-pixel gain/offset, CFA
  residuals) that is *identical in every frame*, so it correlates at zero lag.
  Measured normalised correlation: zero-lag 0.253 versus 0.010 at the true
  shift, i.e. the zero-lag peak carries weight w = 0.253/(0.253+0.010) = 0.96
  and phase-only correlation therefore answers (0, 0) about 96 % of the time.
* The hierarchical search only refines inside a +/-8 px window around the
  coarse answer; once the coarse stage locked at zero, the true 15-80 px shift
  was not even in the hypothesis set.

Approach (paper trail in reports/research_20261110/PLAN_ALCYONE_FIRST.md §11)
---------------------------------------------------------------------------
1. Estimate the static pattern as a low quantile over time (20th percentile):
   stars and sky glow only ever *add* light, so the low quantile of a pixel's
   time series is the fixed pattern plus the darkest sky.  No alignment, no
   dark frame needed; N_s = 96 frames leaves a residual correlation of order
   (1.25/sqrt(N_s))^2 = 0.016, far below the 0.25 we must suppress.
2. Subtract it and work on green CFA superpixels (2x2 box average), which keeps
   the star flux and does not interpolate across colour sites.
3. Detect sources at 6 sigma on the *unblurred* image (any smoothing costs 40 %
   of a 2 px peak and destroys the sub-pixel centroid).
4. Match by voting: histogram all pairwise centroid offsets inside
   +/-max_shift, take the mode (the true shift collects many votes even when
   only a handful of stars are visible), then keep pairs that are mutual
   nearest neighbours under a ratio test d1/d2 <= 0.4 and refine with a Huber
   least-squares fit of a pure translation.
5. Accept only through explicit gates (votes, inliers, fraction, residual,
   ambiguity between the two best peaks).  A frame that fails is *rejected with
   a reason*, never silently given a made-up shift.

The module is pure numpy/scipy, deterministic, and independent of the FFT
registration path, so it can be used to audit that path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# gates (documented thresholds; change them only with a measurement)
# ---------------------------------------------------------------------------
MIN_SOURCES_REF = 12
MIN_SOURCES_MOV = 12
MIN_VOTES = 4
MIN_INLIERS = 8
MIN_INLIER_FRACTION = 0.5
# Real centroids carry ~0.1 px noise; with 10-13 matched stars a p50
# residual of 1.0-1.2 px is normal (measured on 39 Eagle frames where the
# true shift error was <=0.20 px).  Gate at 1.5 px: still 7x the real error.
MAX_RESIDUAL_P50_PX = 1.50
AMBIGUITY_RATIO = 0.80
DEFAULT_MAX_SHIFT_PX = 160.0
RATIO_TEST = 0.4
DETECT_K_SIGMA = 6.0


@dataclass(frozen=True)
class LatticeShift:
    """Result of one frame-to-reference match."""

    dx: float
    dy: float
    votes: int
    inliers: int
    inlier_fraction: float
    residual_p50: float
    n_ref: int
    n_mov: int
    ok: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def usable(self) -> bool:
        """Looser test for stacking: the value is trustworthy even if a gate
        failed on the *quality* side (residual/ambiguity).  A frame that is
        not usable must be dropped, never stacked at the phase answer."""
        return (self.votes >= MIN_VOTES
                and self.inliers >= MIN_VOTES
                and self.inlier_fraction >= 0.30
                and np.isfinite(self.residual_p50)
                and self.residual_p50 <= 3.0)

    def as_row(self) -> dict:
        return {
            "dx": self.dx, "dy": self.dy, "votes": self.votes,
            "inliers": self.inliers, "frac": self.inlier_fraction,
            "resid_p50": self.residual_p50, "n_ref": self.n_ref,
            "n_mov": self.n_mov, "ok": self.ok, "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# static pattern (fixed-pattern noise) estimation
# ---------------------------------------------------------------------------

def estimate_static_pattern(
    paths: list[Path],
    *,
    quantile: float = 0.2,
    tile: int = 256,
    max_frames: int = 96,
) -> np.ndarray:
    """Per-pixel low quantile over time = fixed pattern + darkest sky.

    ``paths`` must be raw frames of one sensor configuration (same gain, same
    pattern).  ``max_frames`` caps the cost: 96 frames already suppress the
    residual correlation to ~0.016 (1.25/sqrt(N))^2, which is 15x below the
    0.25 zero-lag amplitude that breaks the correlator.
    """
    from astropy.io import fits

    if not paths:
        raise ValueError("no frames given")
    step = max(1, len(paths) // max_frames)
    sample = paths[::step][:max_frames]
    # memmap must stay off: these frames carry BZERO (uint16 scaled), which
    # astropy refuses to map.  The per-tile stack keeps memory bounded instead.
    handles = [fits.open(p, memmap=False, do_not_scale_image_data=False)
               for p in sample]
    try:
        data0 = handles[0][0].data
        height, width = data0.shape[-2], data0.shape[-1]
        pattern = np.empty((height, width), dtype=np.float32)
        for y0 in range(0, height, tile):
            for x0 in range(0, width, tile):
                y1, x1 = min(y0 + tile, height), min(x0 + tile, width)
                stack = np.stack([
                    np.asarray(h[0].data[..., y0:y1, x0:x1], dtype=np.float32)
                    for h in handles
                ])
                pattern[y0:y1, x0:x1] = np.quantile(
                    stack, quantile, axis=0, overwrite_input=True
                )
    finally:
        for h in handles:
            h.close()
    return pattern


# ---------------------------------------------------------------------------
# source detection on a pattern-subtracted green plane
# ---------------------------------------------------------------------------

def green_plane(mosaic: np.ndarray, pattern: str = "GRBG") -> np.ndarray:
    """2x2 green superpixels (no debayer, no interpolation across colours)."""
    data = np.asarray(mosaic, dtype=np.float32)
    if data.ndim == 3:
        data = data[0]
    y0 = 0 if pattern.upper()[:2] in ("GR", "RG") else 1
    x0 = 0 if pattern.upper()[0] in ("G", "B") else 1
    plane = 0.5 * (data[y0::2, x0::2] + data[1 - y0::2, 1 - x0::2])
    return plane.astype(np.float32)


def detect_sources(
    image: np.ndarray,
    *,
    k_sigma: float = DETECT_K_SIGMA,
    max_sources: int = 400,
    box: int = 5,
) -> np.ndarray:
    """Sub-pixel centroids of compact sources, brightest first, as (N, 2) y/x.

    No smoothing: a sigma=1 blur costs 40 % of a 2 px peak and biases the
    centroid, which is exactly what the correlation path already suffers from.
    """
    from scipy.ndimage import maximum_filter

    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.empty((0, 2))
    work = np.where(finite, values, float(np.nanmedian(values)))
    sky = float(np.median(work))
    spread = 1.4826 * float(np.median(np.abs(work[finite] - sky))) or 1e-6
    peaks = (work == maximum_filter(work, box)) & (work > sky + k_sigma * spread)
    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        return np.empty((0, 2))
    order = np.argsort(work[ys, xs])[::-1][:max_sources]
    ys, xs = ys[order], xs[order]
    out = np.empty((ys.size, 2), dtype=np.float64)
    for index, (y, x) in enumerate(zip(ys, xs)):
        y0, y1 = max(y - 2, 0), min(y + 3, work.shape[0])
        x0, x1 = max(x - 2, 0), min(x + 3, work.shape[1])
        cut = work[y0:y1, x0:x1].astype(np.float64)
        weights = np.clip(cut - float(np.median(cut)), 0.0, None)
        total = float(weights.sum())
        if total <= 0:
            out[index] = (float(y), float(x))
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[index] = ((weights * yy).sum() / total, (weights * xx).sum() / total)
    return out


# ---------------------------------------------------------------------------
# matching: offset vote -> mutual NN + ratio test -> Huber fit
# ---------------------------------------------------------------------------

def _offset_vote(
    ref: np.ndarray, mov: np.ndarray, max_shift: float
) -> tuple[float, float, int, float]:
    """Mode of all pairwise offsets; returns (dx, dy, votes, runner_up)."""
    offsets = (mov[None, :, :] - ref[:, None, :]).reshape(-1, 2)
    keep = (np.abs(offsets[:, 0]) <= max_shift) & (np.abs(offsets[:, 1]) <= max_shift)
    offsets = offsets[keep]
    if offsets.shape[0] < MIN_VOTES:
        return 0.0, 0.0, 0, 0.0
    size = int(2 * np.ceil(max_shift) + 1)
    bins = np.rint(offsets).astype(np.int64) + int(np.ceil(max_shift))
    inside = ((bins[:, 0] >= 0) & (bins[:, 0] < size)
              & (bins[:, 1] >= 0) & (bins[:, 1] < size))
    bins, offsets = bins[inside], offsets[inside]
    if offsets.shape[0] < MIN_VOTES:
        return 0.0, 0.0, 0, 0.0
    histogram = np.zeros((size, size), dtype=np.float32)
    np.add.at(histogram, (bins[:, 0], bins[:, 1]), 1.0)
    from scipy.ndimage import uniform_filter
    smoothed = uniform_filter(histogram, size=3, mode="constant")
    flat = smoothed.ravel()
    best = int(np.argmax(flat))
    best_y, best_x = np.unravel_index(best, smoothed.shape)
    peak = float(smoothed[best_y, best_x])
    # second peak at least 5 px away, for the ambiguity gate
    mask = np.ones_like(flat, dtype=bool)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            yy = np.clip(np.arange(size) + dy, 0, size - 1)
            xx = np.clip(np.arange(size) + dx, 0, size - 1)
            mask[(yy[:, None] * size + xx[None, :]).ravel()] = False
    runner_up = float(flat[mask].max()) if mask.any() else 0.0
    centre = np.array([best_y, best_x], dtype=np.float64) - int(np.ceil(max_shift))
    near = np.abs(offsets - centre).max(axis=1) <= 2.0
    if int(near.sum()) < MIN_VOTES:
        return 0.0, 0.0, 0, 0.0
    dy, dx = np.median(offsets[near], axis=0)
    ambiguity = runner_up / peak if peak > 0 else 0.0
    return float(dx), float(dy), int(near.sum()), float(ambiguity)


def _pair_with_ratio_test(
    ref: np.ndarray, mov: np.ndarray, dx: float, dy: float,
    *, search: float = 6.0, ratio: float = RATIO_TEST,
) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours under a Lowe-style ratio test."""
    tree = cKDTree(mov)
    predicted = ref + np.array([[dy, dx]])
    distances, index = tree.query(predicted, k=2)
    if distances.ndim != 2:
        return np.empty((0, 2)), np.empty((0, 2))
    d1, d2 = distances[:, 0], distances[:, 1]
    good = (d1 <= search) & (d2 > 0) & (d1 / np.maximum(d2, 1e-9) <= ratio)
    if good.sum() < MIN_INLIERS:
        return np.empty((0, 2)), np.empty((0, 2))
    return ref[good], mov[index[good, 0]]


def _huber_translation(
    ref_pts: np.ndarray, mov_pts: np.ndarray, *, delta: float = 0.5,
    iterations: int = 12,
) -> tuple[float, float, np.ndarray, float]:
    """Robust 2-DOF translation (Huber IRLS); returns dx, dy, residual|., p50."""
    offsets = mov_pts - ref_pts
    dx, dy = np.median(offsets, axis=0)
    weights = np.ones(ref_pts.shape[0])
    residual = np.zeros(ref_pts.shape[0])
    for _ in range(iterations):
        residual = np.hypot(offsets[:, 0] - dy, offsets[:, 1] - dx)
        weights = np.where(residual <= delta, 1.0, delta / np.maximum(residual, 1e-9))
        total = weights.sum()
        if total <= 0:
            break
        dy = float((weights * offsets[:, 0]).sum() / total)
        dx = float((weights * offsets[:, 1]).sum() / total)
    residual = np.hypot(offsets[:, 0] - dy, offsets[:, 1] - dx)
    return dx, dy, residual, float(np.median(residual))


def match_to_reference(
    ref_image: np.ndarray,
    mov_image: np.ndarray,
    *,
    max_shift: float = DEFAULT_MAX_SHIFT_PX,
) -> LatticeShift:
    """Full pipeline for one frame against the reference.

    IMPORTANT: the returned shift is expressed in **the units of the arrays
    passed in**.  When those are green superpixels (2x2 binned), one unit is
    two sensor pixels; ``estimate_translation_lattice`` below already converts
    to sensor pixels, and callers that bin must scale by 2 themselves.
    """
    ref_pts = detect_sources(ref_image)
    mov_pts = detect_sources(mov_image)
    reasons: list[str] = []
    if ref_pts.shape[0] < MIN_SOURCES_REF:
        reasons.append(f"reference has {ref_pts.shape[0]} sources (<{MIN_SOURCES_REF})")
    if mov_pts.shape[0] < MIN_SOURCES_MOV:
        reasons.append(f"frame has {mov_pts.shape[0]} sources (<{MIN_SOURCES_MOV})")
    if reasons:
        return LatticeShift(0.0, 0.0, 0, 0, 0.0, float("nan"),
                            ref_pts.shape[0], mov_pts.shape[0], False,
                            tuple(reasons))
    dx, dy, votes, runner_up = _offset_vote(ref_pts, mov_pts, max_shift)
    # runner_up is already expressed as a fraction of the peak
    if votes < MIN_VOTES:
        reasons.append(f"offset vote found {votes} pairs (<{MIN_VOTES})")
        return LatticeShift(dx, dy, votes, 0, 0.0, float("nan"),
                            ref_pts.shape[0], mov_pts.shape[0], False,
                            tuple(reasons))
    # A second, nearly as popular offset means the star pattern repeats under
    # this displacement (dense field / grid): refuse rather than guess.
    if runner_up >= AMBIGUITY_RATIO:
        reasons.append(
            f"ambiguous shift: runner-up peak is {runner_up:.2f} of the best")
    ref_in, mov_in = _pair_with_ratio_test(ref_pts, mov_pts, dx, dy)
    if ref_in.shape[0] < MIN_INLIERS:
        reasons.append(
            f"only {ref_in.shape[0]} mutual matches after ratio test (<{MIN_INLIERS})")
        return LatticeShift(dx, dy, votes, ref_in.shape[0], 0.0, float("nan"),
                            ref_pts.shape[0], mov_pts.shape[0], False,
                            tuple(reasons))
    dx, dy, _residual, resid_p50 = _huber_translation(ref_in, mov_in)
    fraction = ref_in.shape[0] / float(ref_pts.shape[0])
    if resid_p50 > MAX_RESIDUAL_P50_PX:
        reasons.append(f"residual p50 {resid_p50:.2f} px > {MAX_RESIDUAL_P50_PX}")
    if fraction < MIN_INLIER_FRACTION:
        reasons.append(
            f"inlier fraction {fraction:.2f} < {MIN_INLIER_FRACTION}")
    if max(abs(dx), abs(dy)) > max_shift:
        reasons.append(f"shift ({dx:.1f},{dy:.1f}) exceeds {max_shift:.0f} px")
    return LatticeShift(dx, dy, votes, ref_in.shape[0], fraction, resid_p50,
                        ref_pts.shape[0], mov_pts.shape[0], not reasons,
                        tuple(reasons))


def estimate_translation_lattice(
    reference_mosaic: np.ndarray,
    moving_mosaic: np.ndarray,
    *,
    static_pattern: np.ndarray | None = None,
    pattern: str = "GRBG",
    max_shift: float = DEFAULT_MAX_SHIFT_PX,
) -> LatticeShift:
    """Convenience wrapper: mosaics in, static pattern optionally supplied."""
    ref = green_plane(reference_mosaic, pattern)
    mov = green_plane(moving_mosaic, pattern)
    if static_pattern is not None:
        ref = ref - green_plane(static_pattern, pattern)
        mov = mov - green_plane(static_pattern, pattern)
    # match_to_reference works in superpixel units; one superpixel is two
    # sensor pixels, so scale the answer back to mosaic pixels.
    result = match_to_reference(ref, mov, max_shift=max_shift / 2.0)
    return LatticeShift(
        dx=result.dx * 2.0, dy=result.dy * 2.0, votes=result.votes,
        inliers=result.inliers, inlier_fraction=result.inlier_fraction,
        residual_p50=result.residual_p50 * 2.0, n_ref=result.n_ref,
        n_mov=result.n_mov, ok=result.ok, reasons=result.reasons,
    )
