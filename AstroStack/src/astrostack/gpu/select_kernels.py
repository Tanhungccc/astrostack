"""Exact per-row median on the device without CUB.

``ndarray.sort`` routes through CUB, whose device code is built at run time on
**every process**: measured 3.4 s for the first ``sort`` of the fused prep's
``(8, 2073600)`` batch, 0.03 s afterwards.  That single call was the largest
cold-run cost in the fused stack (P5 card §8), and it reappeared in the phase
prep's ``cp.nanmedian`` once the cosmetic chain stopped sorting.

This module replaces the sort with a radix *select* — the same two order
statistics, found in four byte passes over a 256-bin histogram per row: O(N)
instead of O(N log N), no external device code.

Two null-handling modes, because the two callers differ and the difference is
observable:

``nan_only=False`` (cosmetic chain)
    Every non-finite value (NaN, +Inf, -Inf) maps to the top of the key space,
    matching the reference's ``where(isfinite, x, +inf)`` sort trick.  The
    first ``count`` order statistics are then the finite values.
``nan_only=True`` (phase prep)
    Only NaN maps to the top, matching ``cp.nanmedian``: +-Inf stay at their
    natural extremes (``-inf`` is below ``-FLT_MAX``, ``+inf`` above
    ``FLT_MAX``) and can be selected as the median exactly as numpy would.

Contract for both: ``k_lo = max((count - 1) // 2, 0)``, ``k_hi = count // 2``,
result ``0.5 * (lo + hi)`` in float32, NaN when no value qualifies.

References: CUDA "efficient radix select" pattern (byte-slice histograms with a
running prefix) and the monotonic float->uint key used by radix sorts (flip the
sign bit for non-negatives, invert all bits for negatives).
"""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError

__all__ = [
    "argmax_lastaxis_device",
    "median_lastaxis_device",
    "sum_and_sq_lastaxis_device",
    "sum_lastaxis_device",
]

_SELECT_CUDA = r"""
__device__ __forceinline__ unsigned int f2key(float f, int nan_only) {
    // Monotonic map: unsigned order == float order.
    if (nan_only) {
        if (isnan(f)) { return 0xFFFFFFFFu; }
    } else if (!isfinite(f)) {
        return 0xFFFFFFFFu;
    }
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ bool counts(float f, int nan_only) {
    return nan_only ? !isnan(f) : (isfinite(f) != 0);
}

extern "C" __global__ void count_valid_k(
    const float* __restrict__ d, long long n, int nan_only, int* __restrict__ out)
{
    const float* row = d + (long long)blockIdx.y * n;
    int local = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        if (counts(row[i], nan_only)) { ++local; }
    }
    __shared__ int sm[256];
    const int tid = threadIdx.x;
    sm[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sm[tid] += sm[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && sm[0] > 0) { atomicAdd(&out[blockIdx.y], sm[0]); }
}

extern "C" __global__ void sum_rows_k(
    const float* __restrict__ d, long long n, double* __restrict__ out)
{
    __shared__ double sm[256];
    const int tid = threadIdx.x;
    const float* row = d + (long long)blockIdx.y * n;
    double local = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        local += (double)row[i];
    }
    sm[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sm[tid] += sm[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && sm[0] != 0.0) { atomicAdd(&out[blockIdx.y], sm[0]); }
}

__device__ __forceinline__ unsigned long long argmax_key(float v, long long i) {
    // Pack (ordered float bits, inverted index) so one atomicMax keeps the
    // largest value and, among equal values, the FIRST index -- numpy
    // argmax tie-breaking.
    unsigned int u = __float_as_uint(v);
    unsigned int ordered = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)ordered << 32) |
           (unsigned long long)(0xFFFFFFFFu - (unsigned int)i);
}

extern "C" __global__ void sum_sq_rows_k(
    const float* __restrict__ d, long long n, double* __restrict__ out)
{
    // out[2*row] = sum, out[2*row+1] = sum of squares: one pass, so the
    // caller can take mean and spread without materialising x-mean or x*x.
    __shared__ double s1[256];
    __shared__ double s2[256];
    const int tid = threadIdx.x;
    const float* row = d + (long long)blockIdx.y * n;
    double a = 0.0, b = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        double v = (double)row[i];
        a += v;
        b += v * v;
    }
    s1[tid] = a;
    s2[tid] = b;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { s1[tid] += s1[tid + s]; s2[tid] += s2[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        if (s1[0] != 0.0) { atomicAdd(&out[2 * blockIdx.y], s1[0]); }
        if (s2[0] != 0.0) { atomicAdd(&out[2 * blockIdx.y + 1], s2[0]); }
    }
}

extern "C" __global__ void argmax_rows_k(
    const float* __restrict__ d, long long n,
    unsigned long long* __restrict__ out)
{
    __shared__ unsigned long long sm[256];
    const int tid = threadIdx.x;
    const float* row = d + (long long)blockIdx.y * n;
    unsigned long long best = 0ull;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        unsigned long long key = argmax_key(row[i], i);
        if (key > best) { best = key; }
    }
    sm[tid] = best;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && sm[tid + s] > sm[tid]) { sm[tid] = sm[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && sm[0] != 0ull) { atomicMax(&out[blockIdx.y], sm[0]); }
}

extern "C" __global__ void radix_hist_k(
    const float* __restrict__ d, long long n, int nan_only,
    const unsigned int* __restrict__ prefix, int shift,
    unsigned int* __restrict__ hist)
{
    __shared__ unsigned int sm[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) { sm[i] = 0u; }
    __syncthreads();
    const unsigned int p = prefix[blockIdx.y];
    const unsigned int mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
    const float* row = d + (long long)blockIdx.y * n;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        unsigned int key = f2key(row[i], nan_only);
        if ((key & mask) != (p & mask)) { continue; }
        atomicAdd(&sm[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) {
        if (sm[i]) { atomicAdd(&hist[blockIdx.y * 256 + i], sm[i]); }
    }
}
"""


def _get_module(cp):
    """Compile/memoise the select ``RawModule`` (one NVRTC build per process)."""
    module = getattr(_get_module, "_module", None)
    if module is not None:
        return module
    try:
        from astrostack.gpu import _patch_nvrtc_cxx17

        _patch_nvrtc_cxx17(cp)
        module = cp.RawModule(code=_SELECT_CUDA)
        module.get_function("count_valid_k")
        module.get_function("sum_rows_k")
        module.get_function("sum_sq_rows_k")
        module.get_function("argmax_rows_k")
        module.get_function("radix_hist_k")
    except Exception as exc:  # NVRTC raises a zoo of types
        raise StackError(
            f"select kernel compile failed (nvrtc_compile_failed): {exc}"
        ) from exc
    _get_module._module = module
    return module


def _key_to_float(key) -> np.float32:
    """Inverse of ``f2key`` for one 32-bit key."""
    k = np.uint32(key)
    if k & np.uint32(0x80000000):
        raw = np.uint32(k & np.uint32(0x7FFFFFFF))
    else:
        raw = np.uint32(0xFFFFFFFF) ^ k
    return np.frombuffer(raw.tobytes(), dtype=np.float32)[0]


def _select(cp, module, data, n_rows: int, n_cols: int, rank_np, blocks: int,
            nan_only: int):
    """Return the ``uint32`` key of the ``rank``-th smallest element per row."""
    keys = np.zeros(n_rows, dtype=np.uint32)
    hist_k = module.get_function("radix_hist_k")
    for shift in (24, 16, 8, 0):
        prefix = cp.asarray(keys)
        hist = cp.zeros((n_rows, 256), dtype=cp.uint32)
        hist_k(
            (blocks, n_rows),
            (256,),
            (data, np.int64(n_cols), np.int32(nan_only), prefix, np.int32(shift),
             hist),
        )
        h = cp.asnumpy(hist).astype(np.int64)
        for row in range(n_rows):
            remaining = int(rank_np[row])
            acc = 0
            bucket = 0
            for bucket in range(256):
                nxt = acc + int(h[row, bucket])
                if nxt > remaining:
                    break
                acc = nxt
            else:  # pragma: no cover - rank is always < count
                raise StackError("radix select ran past the histogram")
            keys[row] = np.uint32(int(keys[row]) | (bucket << shift))
            rank_np[row] = remaining - acc
    return keys


def sum_lastaxis_device(cp, rows) -> "cp.ndarray":
    """Per-row sum of a ``(rows, n)`` device array in float64.

    Replacement for ``cp.sum``/``cp.mean`` on the hot path: CuPy routes the
    first full reduction in a process through CUB, which builds device code
    at run time — measured 2.2 s for the zero-mean step of the phase prep
    (P7 probe 2026-11-12).  Accumulating in float64 is not bit-identical to
    CuPy's float32 partial sums; the contract that matters is the
    registration estimate, pinned by
    ``tests/test_select_reductions.py::test_one_pass_moments_match_cupy_mean_and_std``.
    """
    if rows.ndim != 2:
        raise StackError(f"sum_lastaxis_device expects 2-D, got {rows.shape}")
    n_rows, n_cols = int(rows.shape[0]), int(rows.shape[1])
    if n_cols == 0:
        raise StackError("sum_lastaxis_device needs at least one column")
    data = cp.ascontiguousarray(rows, dtype=cp.float32)
    module = _get_module(cp)
    out = cp.zeros(n_rows, dtype=cp.float64)
    blocks = max(1, min(256, -(-n_cols // (256 * 8))))
    module.get_function("sum_rows_k")(
        (blocks, n_rows), (256,), (data, np.int64(n_cols), out)
    )
    return out


def sum_and_sq_lastaxis_device(cp, rows):
    """Per-row ``(sum, sum of squares)`` in float64, one pass, no temporaries.

    Used for the phase-correlation spread: computing it from a two-pass
    ``x - mean`` cost two full-size temporaries per stage and measurably
    slowed the steady state, so the second moment rides along with the sum.
    """
    if rows.ndim != 2:
        raise StackError("sum_and_sq_lastaxis_device expects 2-D")
    n_rows, n_cols = int(rows.shape[0]), int(rows.shape[1])
    if n_cols == 0:
        raise StackError("sum_and_sq_lastaxis_device needs at least one column")
    data = cp.ascontiguousarray(rows, dtype=cp.float32)
    module = _get_module(cp)
    out = cp.zeros(2 * n_rows, dtype=cp.float64)
    blocks = max(1, min(256, -(-n_cols // (256 * 8))))
    module.get_function("sum_sq_rows_k")(
        (blocks, n_rows), (256,), (data, np.int64(n_cols), out)
    )
    flat = cp.asnumpy(out)
    return flat[0::2], flat[1::2]


def argmax_lastaxis_device(cp, rows) -> "cp.ndarray":
    """Per-row argmax of a ``(rows, n)`` device array (int64, first on ties).

    Replacement for ``cp.argmax(axis=1)``: CuPy's axis reduction is another
    CUB entry point and cost 2.5 s of device-code build on the first call of
    every process (P7 probe 2026-11-12).  Ties resolve to the lowest index,
    matching numpy/CuPy, via the inverted-index half of the packed key.
    """
    if rows.ndim != 2:
        raise StackError(f"argmax_lastaxis_device expects 2-D, got {rows.shape}")
    n_rows, n_cols = int(rows.shape[0]), int(rows.shape[1])
    if n_cols == 0:
        raise StackError("argmax_lastaxis_device needs at least one column")
    data = cp.ascontiguousarray(rows, dtype=cp.float32)
    module = _get_module(cp)
    packed = cp.zeros(n_rows, dtype=cp.uint64)
    blocks = max(1, min(256, -(-n_cols // (256 * 8))))
    module.get_function("argmax_rows_k")(
        (blocks, n_rows), (256,), (data, np.int64(n_cols), packed)
    )
    cut = cp.asnumpy(packed).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    return cp.asarray(np.uint64(0xFFFFFFFF) - cut, dtype=cp.int64)


def median_lastaxis_device(cp, rows, *, nan_only: bool = False) -> "cp.ndarray":
    """Per-row null-aware median of a ``(rows, n)`` device float32 array.

    Bit-identical to the sorted formulation it replaces — see the module
    docstring for the two null modes.  Raises when ``rows`` is not 2-D.
    """
    if rows.ndim != 2:
        raise StackError(f"median_lastaxis_device expects 2-D, got {rows.shape}")
    n_rows, n_cols = int(rows.shape[0]), int(rows.shape[1])
    if n_cols == 0:
        raise StackError("median_lastaxis_device needs at least one column")
    data = cp.ascontiguousarray(rows, dtype=cp.float32)
    module = _get_module(cp)
    flag = 1 if nan_only else 0

    counts = cp.zeros(n_rows, dtype=cp.int32)
    blocks = max(1, min(256, -(-n_cols // (256 * 8))))
    module.get_function("count_valid_k")(
        (blocks, n_rows), (256,), (data, np.int64(n_cols), np.int32(flag), counts)
    )
    counts_np = cp.asnumpy(counts).astype(np.int64)

    out = np.full(n_rows, np.nan, dtype=np.float32)
    live = counts_np > 0
    if not live.any():
        return cp.asarray(out)

    rank_lo = np.maximum((counts_np - 1) // 2, 0)
    rank_hi = counts_np // 2
    k_lo = _select(cp, module, data, n_rows, n_cols, rank_lo.copy(), blocks, flag)
    k_hi = _select(cp, module, data, n_rows, n_cols, rank_hi.copy(), blocks, flag)

    for row in range(n_rows):
        if not live[row]:
            continue
        a = _key_to_float(k_lo[row])
        b = _key_to_float(k_hi[row])
        out[row] = np.float32(0.5) * (a + b)
    return cp.asarray(out)
