"""Per-op cost model: linear (with quadratic reserve) fit + size-class
bucketing (card 33 §4.2, §6).

Pure math, no I/O, no numpy — usable from the registry hot path and trivially
golden-testable.  The model estimates t(n) per op per device from the 2-3
microbench samples (microbench.SIZES) and predicts at the actual element
count with O(1) arithmetic (card 33 §3(a): cuDNN/oneDNN dispatch heuristics,
Triton per-shape autotune keys, AutoTVM task keys — measure few points,
predict everywhere, never measure per call).

Models (card 33 §4.2):
- linear   : ``t(n) = max(t0, m*n)`` — elementwise / reduction / FFT /
             combine (t0 = fixed overhead floor, m = per-element slope).
- quadratic: ``t(n) = t0 + m*n + k*n^2`` with ``m, k >= 0`` — superlinear
             reserve for stencil/interp (median is n log n-ish); chosen only
             when 3+ distinct sizes were probed AND it strictly fits better
             than the linear model (params table, card 33 §7).

Size classes (card 33 §4.2): bucket ``n`` by ``2^ceil(log2(n))`` clamped to
[2^18, 2^24] — the 512^2 … 2048^2 tile-element span — so decisions repeat
across tiles of equal class and the memoized hot path is a pure dict lookup.
"""

from __future__ import annotations

import math

__all__ = [
    "SIZE_CLASS_MIN",
    "SIZE_CLASS_MAX",
    "size_class",
    "fit_linear",
    "fit_quadratic",
    "fit_best",
    "predict",
    "predict_quad",
]

# Card 33 §4.2/§7: clamp covers the 512^2 (262144) … 2048^2 (4194304) tile
# element span probed by microbench.SIZES, with headroom for 4096^2 tiles.
SIZE_CLASS_MIN = 2**18
SIZE_CLASS_MAX = 2**24


def size_class(n_elements: int) -> int:
    """``2^ceil(log2(n))`` clamped to ``[SIZE_CLASS_MIN, SIZE_CLASS_MAX]``.

    Exact powers of two map to themselves (``2^ceil(log2(2^k)) == 2^k``);
    anything below the low clamp or at/above the high clamp saturates.
    """
    n = int(n_elements)
    if n <= SIZE_CLASS_MIN:
        return SIZE_CLASS_MIN
    if n >= SIZE_CLASS_MAX:
        return SIZE_CLASS_MAX
    return 1 << (n - 1).bit_length()


def _validate(samples: dict[int, float]) -> dict[int, float]:
    """Reject empty/invalid samples loudly — the caller sanitizes probe Nones."""
    clean: dict[int, float] = {}
    for size, seconds in samples.items():
        n, t = int(size), float(seconds)
        if n <= 0 or not math.isfinite(t) or t <= 0.0:
            raise ValueError(f"invalid sample ({size!r}, {seconds!r})")
        clean[n] = t
    if not clean:
        raise ValueError("at least one sample is required")
    return clean


def _det3(m: list[list[float]]) -> float:
    """Determinant of a 3x3 row-major matrix (cofactor expansion, row 0)."""

    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _cramer3(m: list[list[float]], rhs: list[float], col: int) -> float:
    """Cramer's rule: unknown ``col`` of the 3x3 system ``m * x = rhs``."""
    replaced = [row[:] for row in m]
    for row_idx in range(3):
        replaced[row_idx][col] = rhs[row_idx]
    return _det3(replaced) / _det3(m)


def _sse(samples: dict[int, float], model) -> float:
    return sum((t - model(n)) ** 2 for n, t in samples.items())


def fit_linear(samples: dict[int, float]) -> tuple[float, float]:
    """Least-squares ``t(n) = max(t0, m*n)``; returns ``(t0, m)`` seconds.

    With one sample the fit degenerates to the through-origin line
    ``m = t/n, t0 = 0`` so the probed size predicts itself exactly.  A
    negative slope is clamped to 0 (a compute cost never decreases with n).
    """
    pts = _validate(samples)
    if len(pts) == 1:
        (n, t), = pts.items()
        return 0.0, t / n
    n_bar = sum(pts) / len(pts)
    t_bar = sum(pts.values()) / len(pts)
    var = sum((n - n_bar) ** 2 for n in pts)
    slope = sum((n - n_bar) * (t - t_bar) for n, t in pts.items()) / var
    if slope < 0.0:
        slope = 0.0
    intercept = max(0.0, t_bar - slope * n_bar)
    return intercept, slope


def fit_quadratic(samples: dict[int, float]) -> tuple[float, float, float]:
    """Least-squares ``t(n) = t0 + m*n + k*n^2``; requires >= 3 distinct sizes.

    Solved via the 3x3 normal equations in unknown order ``(t0, m, k)``
    (Cramer's rule).  ``m`` and ``k`` are clamped at 0: the quadratic is a
    superlinear *reserve* (card 33 §4.2) — a negative k would under-predict
    large n.
    """
    pts = _validate(samples)
    if len(set(pts)) < 3:
        raise ValueError("quadratic fit needs 3 distinct sizes")
    # Normal equations for min sum (t - t0 - m*n - k*n^2)^2, unknowns (t0, m, k).
    s = [sum(n**p for n in pts) for p in range(5)]  # S0..S4
    matrix = [
        [s[0], s[1], s[2]],
        [s[1], s[2], s[3]],
        [s[2], s[3], s[4]],
    ]
    rhs = [
        sum(t for t in pts.values()),
        sum(n * t for n, t in pts.items()),
        sum(n * n * t for n, t in pts.items()),
    ]
    if _det3(matrix) == 0.0:
        raise ValueError("degenerate sample sizes for quadratic fit")
    t0 = _cramer3(matrix, rhs, 0)
    m = _cramer3(matrix, rhs, 1)
    k = _cramer3(matrix, rhs, 2)
    return max(0.0, t0), max(0.0, m), max(0.0, k)


def fit_best(samples: dict[int, float]) -> tuple[float, float, float]:
    """Linear by default; quadratic only with 3+ sizes and strictly better
    SSE (card 33 §4.2/§7 fit order).  Returns ``(t0, m, k)`` — ``k == 0``
    means the linear model won.
    """
    pts = _validate(samples)
    t0, m = fit_linear(pts)
    best = (t0, m, 0.0)
    best_sse = _sse(pts, lambda n: max(t0, m * n))
    if len(set(pts)) >= 3:
        try:
            q0, qm, qk = fit_quadratic(pts)
        except ValueError:
            q0 = qm = qk = 0.0
        if qk > 0.0:
            quad_sse = _sse(pts, lambda n: q0 + qm * n + qk * n * n)
            if quad_sse < best_sse:
                best = (q0, qm, qk)
    return best


def predict(t0: float, m: float, n: int) -> float:
    """Linear prediction ``max(t0, m*n)`` seconds (card 33 §6 interface)."""
    return max(t0, m * int(n))


def predict_quad(t0: float, m: float, k: float, n: int) -> float:
    """Quadratic-reserve prediction ``t0 + m*n + k*n^2`` seconds.

    The ``t0`` floor still applies: with ``m, k >= 0`` the max only matters
    when the fit degenerated to the pure floor.
    """
    n = int(n)
    return max(t0, t0 + m * n + k * n * n)
