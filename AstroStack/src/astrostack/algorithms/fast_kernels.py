"""CPU-only hot kernels via Numba.

Provides Numba-compiled implementations of the slowest CPU paths in the
stacking pipeline:

- ``fast_median_filter``: sliding-window histogram median (Huang 1979 /
  Perreault-Hebert 2007 style, O(1) amortized per pixel).  Exact for
  uint16 (native 65536-bin histogram); for float32 a fixed adaptive bin
  grid is used with bin width <= 1 ADU, so the output error vs. the exact
  median is bounded by ~0.5 ADU (within the accepted 1.0 ADU tolerance).
- ``fast_atrous_decompose``: separable B3-spline a-trous starlet
  transform, fused into two strided 1-D passes per scale; bit-close to
  ``astrostack.wavelets.atrous_decompose``.
- ``fused_rejection_stats``: one fused pass computing per-pixel median,
  robust MAD scale, winsorized rejection counts and the winsorized
  weighted mean (the _OptWMeanTileCombiner arithmetic).
- ``fast_psf_fit``: damped Gauss-Newton Moffat fit over star patches.

All kernels are compiled once (``cache=True``) and parallelize over image
rows/columns with ``parallel=True``.  ``recommend_threads()`` reports the
physical-core count for callers that want to size their thread pool.
"""

from __future__ import annotations

import os

import numpy as np
from dataclasses import dataclass

try:
    from numba import njit, prange

    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - environments without numba
    _NUMBA_AVAILABLE = False
    njit = None  # type: ignore[assignment]
    prange = None  # type: ignore[assignment]


def recommend_threads() -> int:
    """Number of worker threads to use (physical cores when measurable).

    Uses ``psutil`` when available, else falls back to half the logical
    CPU count (hyper-thread aware estimate).
    """
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        if physical and physical >= 1:
            return int(physical)
    except Exception:
        pass
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


if _NUMBA_AVAILABLE:

    @njit(inline="always")
    def _reflect_index(i: int, n: int) -> int:
        """numpy 'reflect' index mapping (pads mirrored, edge not repeated)."""
        if n <= 1:
            return 0
        p = 2 * n - 2
        t = i % p
        if t < 0:
            t += p
        if t >= n:
            t = p - t
        return t

    @njit(inline="always")
    def _symmetric_index(i: int, n: int) -> int:
        """scipy 'reflect' (numpy 'symmetric') index mapping: repeats the edge.

        scipy.ndimage's mode="reflect" mirrors *including* the edge pixel,
        i.e. it is numpy's 'symmetric', not numpy's 'reflect'.
        """
        if n <= 1:
            return 0
        p = 2 * n
        t = i % p
        if t < 0:
            t += p
        if t >= n:
            t = p - 1 - t
        return t

    # ------------------------------------------------------------------
    # Median filter (sliding-window histogram, O(1) amortized per pixel)
    # ------------------------------------------------------------------

    @njit(inline="always")
    def _seek_median_low(hist, tlo):
        """Smallest bin with cumulative count >= tlo; returns (bin, cum)."""
        nb = hist.shape[0]
        m = 0
        tot = hist[0]
        while tot < tlo and m + 1 < nb:
            m += 1
            tot += hist[m]
        return m, tot

    @njit(inline="always")
    def _normalize_median(hist, m, tot, tlo):
        """Reposition (m, tot) so m is the smallest bin with cum >= tlo."""
        nb = hist.shape[0]
        while m > 0 and tot - hist[m] >= tlo:
            tot -= hist[m]
            m -= 1
        while tot < tlo and m + 1 < nb:
            m += 1
            tot += hist[m]
        return m, tot

    @njit(cache=True, parallel=True)
    def _median_kernel_u16(img, out, size):
        """Exact uint16 median filter, reflect borders.

        scipy's rank semantics: the median is the ``size*size//2``-th
        smallest window sample (0-based) for every parity, i.e. smallest
        bin with cumulative count >= (nf+2)//2.
        """
        h, w = img.shape
        lo = -(size // 2)
        tlo = (size * size + 2) // 2
        for c in prange(w):
            hist = np.zeros(65536, dtype=np.int32)
            nf = 0
            for t in range(size):
                row = _symmetric_index(lo + t, h)
                for tt in range(size):
                    col = _symmetric_index(c + lo + tt, w)
                    b = img[row, col]
                    hist[b] += 1
                    nf += 1
            m, tot = _seek_median_low(hist, tlo)
            out[0, c] = m
            for y0 in range(1, h):
                rem_row = _symmetric_index(y0 - 1 + lo, h)
                add_row = _symmetric_index(y0 + lo + size - 1, h)
                for tt in range(size):
                    col = _symmetric_index(c + lo + tt, w)
                    b_rm = img[rem_row, col]
                    b_add = img[add_row, col]
                    hist[b_rm] -= 1
                    hist[b_add] += 1
                    if b_rm <= m:
                        tot -= 1
                    if b_add <= m:
                        tot += 1
                m, tot = _normalize_median(hist, m, tot, tlo)
                out[y0, c] = m

    @njit(cache=True, parallel=True)
    def _nanmedian_axis0_kernel(stack, out):
        """NaN-aware median along axis 0 of a (K, H, W) float32 stack.

        K must be <= 16: each output pixel is the median of at most K
        finite neighbours.  Parallel over rows with a per-thread scratch
        buffer (no heap churn inside the per-pixel loop).  Bit-identical to
        the numpy sort-with-+inf-placeholder path in
        ``cosmetic._nanmedian_axis0`` for float32 input: middle order
        statistics of the finite values, averaged in float32 (even count),
        NaN where no finite value exists.
        """
        k, h, w = stack.shape
        for y in prange(h):
            buf = np.empty(16, dtype=np.float32)
            for x in range(w):
                nf = 0
                for f in range(k):
                    v = stack[f, y, x]
                    if np.isfinite(v):
                        buf[nf] = v
                        nf += 1
                if nf == 0:
                    out[y, x] = np.nan
                    continue
                # insertion sort of the finite values (ascending)
                for a in range(1, nf):
                    key = buf[a]
                    b = a - 1
                    while b >= 0 and buf[b] > key:
                        buf[b + 1] = buf[b]
                        b -= 1
                    buf[b + 1] = key
                if nf & 1:
                    out[y, x] = buf[nf >> 1]
                else:
                    out[y, x] = np.float32(0.5) * (
                        buf[(nf >> 1) - 1] + buf[nf >> 1]
                    )

    @njit(cache=True, parallel=True)
    def _median_kernel_f32(img, out, size, lo, w, nb):
        """Float median filter via adaptive fixed bin grid (NaN ignored)."""
        h, ww = img.shape
        lo_off = -(size // 2)
        for c in prange(ww):
            hist = np.zeros(nb, dtype=np.int32)
            nf = 0
            for t in range(size):
                row = _symmetric_index(lo_off + t, h)
                for tt in range(size):
                    col = _symmetric_index(c + lo_off + tt, ww)
                    v = img[row, col]
                    if np.isnan(v):
                        continue
                    b = int((v - lo) / w)
                    if b < 0:
                        b = 0
                    elif b >= nb:
                        b = nb - 1
                    hist[b] += 1
                    nf += 1
            if nf == 0:
                out[0, c] = np.nan
            else:
                tlo = (nf + 2) // 2
                m, tot = _seek_median_low(hist, tlo)
                out[0, c] = lo + (m + 0.5) * w
            for y0 in range(1, h):
                rem_row = _symmetric_index(y0 - 1 + lo_off, h)
                add_row = _symmetric_index(y0 + lo_off + size - 1, h)
                for tt in range(size):
                    col = _symmetric_index(c + lo_off + tt, ww)
                    v_rm = img[rem_row, col]
                    v_add = img[add_row, col]
                    rm_nan = np.isnan(v_rm)
                    add_nan = np.isnan(v_add)
                    if not rm_nan:
                        b = int((v_rm - lo) / w)
                        if b < 0:
                            b = 0
                        elif b >= nb:
                            b = nb - 1
                        hist[b] -= 1
                        nf -= 1
                        if b <= m:
                            tot -= 1
                    if not add_nan:
                        b = int((v_add - lo) / w)
                        if b < 0:
                            b = 0
                        elif b >= nb:
                            b = nb - 1
                        hist[b] += 1
                        nf += 1
                        if b <= m:
                            tot += 1
                if nf == 0:
                    out[y0, c] = np.nan
                    continue
                tlo = (nf + 2) // 2
                m, tot = _normalize_median(hist, m, tot, tlo)
                out[y0, c] = lo + (m + 0.5) * w

    # ------------------------------------------------------------------
    # A-trous starlet decomposition (separable B3-spline, fused passes)
    # ------------------------------------------------------------------

    _B3_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0

    @njit(cache=True, parallel=True)
    def _atrous_h_pass(img, stride, k, out):
        h, w = img.shape
        for y in prange(h):
            for x in range(w):
                acc = 0.0
                for i in range(5):
                    col = _reflect_index(x + (i - 2) * stride, w)
                    acc += k[i] * img[y, col]
                out[y, x] = acc

    @njit(cache=True, parallel=True)
    def _atrous_v_pass(hm, stride, k, out):
        h, w = hm.shape
        for y in prange(h):
            for x in range(w):
                acc = 0.0
                for j in range(5):
                    row = _reflect_index(y + (j - 2) * stride, h)
                    acc += k[j] * hm[row, x]
                out[y, x] = acc

    # ------------------------------------------------------------------
    # Fused per-pixel rejection statistics (opt_wmean arithmetic)
    # ------------------------------------------------------------------

    @njit(cache=True, parallel=True)
    def _fused_rejection_stats_kernel(stack, kappa, gain, bias, rn,
                                      out_med, out_scale, out_rej,
                                      out_wmean):
        n, h, w = stack.shape
        for y in prange(h):
            vals = np.empty(n, dtype=np.float64)
            devs = np.empty(n, dtype=np.float64)
            for x in range(w):
                nf = 0
                for f in range(n):
                    v = stack[f, y, x]
                    if not np.isnan(v):
                        vals[nf] = v
                        nf += 1
                if nf == 0:
                    out_med[y, x] = np.nan
                    out_scale[y, x] = np.nan
                    out_rej[y, x] = 0
                    out_wmean[y, x] = np.nan
                    continue
                s = np.sort(vals[:nf])
                if nf % 2 == 1:
                    med = s[nf // 2]
                else:
                    med = 0.5 * (s[nf // 2 - 1] + s[nf // 2])
                for i in range(nf):
                    devs[i] = np.abs(s[i] - med)
                ds = np.sort(devs[:nf])
                if nf % 2 == 1:
                    md = ds[nf // 2]
                else:
                    md = 0.5 * (ds[nf // 2 - 1] + ds[nf // 2])
                scale = 1.4826 * md
                low = med - kappa * scale
                high = med + kappa * scale
                rej = 0
                for i in range(nf):
                    if vals[i] < low:
                        vals[i] = low
                        rej += 1
                    elif vals[i] > high:
                        vals[i] = high
                        rej += 1
                s2 = np.sort(vals[:nf])
                if nf % 2 == 1:
                    level = s2[nf // 2]
                else:
                    level = 0.5 * (s2[nf // 2 - 1] + s2[nf // 2])
                raw_var = rn * rn + gain * np.maximum(level + bias, 0.0)
                floor_v = rn * rn
                if gain * 1e-6 > floor_v:
                    floor_v = gain * 1e-6
                var = raw_var
                if var < floor_v:
                    var = floor_v
                if gain == 0.0 and rn == 0.0:
                    wgt = 1.0
                else:
                    wgt = 1.0 / var
                total = 0.0
                for i in range(nf):
                    total += wgt * vals[i]
                out_med[y, x] = med
                out_scale[y, x] = scale
                out_rej[y, x] = rej
                out_wmean[y, x] = total / (nf * wgt)

    @njit(cache=True)
    def _mad_1d_kernel(vals, med):
        """MAD (sigma-scaled, x1.4826) of a 1-D array.

        ``med`` NaN -> compute the median from the data (mirrors
        numpy's np.median incl. NaN handling).
        """
        n = vals.size
        if n == 0:
            return np.nan
        s = np.sort(vals)
        if np.isnan(med):
            if n % 2 == 1:
                med = s[n // 2]
            else:
                med = 0.5 * (s[n // 2 - 1] + s[n // 2])
        devs = np.empty(n)
        for i in range(n):
            devs[i] = abs(s[i] - med)
        ds = np.sort(devs)
        if n % 2 == 1:
            md = ds[n // 2]
        else:
            md = 0.5 * (ds[n // 2 - 1] + ds[n // 2])
        return md * 1.4826

    @njit(cache=True)
    def _ikss_lite_1d_kernel(vals):
        """IKSS-lite (single 6-sigma clip + BWMV scale) on a 1-D array."""
        n = vals.size
        if n == 0:
            return np.nan, np.nan, 0
        s0 = np.sort(vals)
        if n % 2 == 1:
            med = s0[n // 2]
        else:
            med = 0.5 * (s0[n // 2 - 1] + s0[n // 2])
        md = 0.0
        if n > 0:
            devs = np.empty(n)
            for i in range(n):
                devs[i] = abs(vals[i] - med)
            ds = np.sort(devs)
            if n % 2 == 1:
                md = ds[n // 2]
            else:
                md = 0.5 * (ds[n // 2 - 1] + ds[n // 2])
        threshold = md * 6.0
        cnt = 0
        for i in range(n):
            if abs(vals[i] - med) <= threshold:
                cnt += 1
        if cnt < 3:
            return med, md * 1.4826, cnt
        clipped = np.empty(cnt)
        k = 0
        for i in range(n):
            if abs(vals[i] - med) <= threshold:
                clipped[k] = vals[i]
                k += 1
        s1 = np.sort(clipped)
        if cnt % 2 == 1:
            nmed = s1[cnt // 2]
        else:
            nmed = 0.5 * (s1[cnt // 2 - 1] + s1[cnt // 2])
        devs2 = np.empty(cnt)
        for i in range(cnt):
            devs2[i] = abs(clipped[i] - nmed)
        ds2 = np.sort(devs2)
        if cnt % 2 == 1:
            md2 = ds2[cnt // 2]
        else:
            md2 = 0.5 * (ds2[cnt // 2 - 1] + ds2[cnt // 2])
        if md2 < np.finfo(np.float64).eps:
            bwmv = 0.0
        else:
            c9 = 9.0
            numer = 0.0
            denom = 0.0
            for i in range(cnt):
                u = (clipped[i] - nmed) / (c9 * md2)
                if abs(u) < 1.0:
                    u2 = u * u
                    wgt = 1.0 - u2
                    numer += (clipped[i] - nmed) ** 2 * wgt ** 4
                    denom += wgt * (1.0 - 5.0 * u2)
            if abs(denom) < np.finfo(np.float64).eps:
                bwmv = np.nan
            else:
                bwmv = np.sqrt(cnt * numer / (denom ** 2))
        return nmed, bwmv * 0.991, cnt

    # ------------------------------------------------------------------
    # Moffat PSF fit (damped Gauss-Newton over finite patch pixels)
    # ------------------------------------------------------------------

    @njit(cache=True)
    def _moffat_model(params, x, y):
        A, x0, y0, alpha, beta, bg = params
        dx = x - x0
        dy = y - y0
        r2 = dx * dx + dy * dy
        q = 1.0 + r2 / (alpha * alpha)
        return bg + A / (q ** beta)

    @njit(cache=True)
    def _moffat_eval_res(params, xs, ys, d, cnt, out):
        for i in range(cnt):
            out[i] = _moffat_model(params, xs[i], ys[i]) - d[i]

    @njit(cache=True)
    def _moffat_sse(out, cnt):
        acc = 0.0
        for i in range(cnt):
            acc += out[i] * out[i]
        return acc

    @njit(cache=True)
    def _moffat_build_jtj(params, xs, ys, d, cnt, jac, jtj, jtr, res):
        eps = 1e-4
        for i in range(cnt):
            base = _moffat_model(params, xs[i], ys[i])
            for p in range(6):
                h = eps * max(1.0, abs(params[p]))
                saved = params[p]
                params[p] = saved + h
                jac[i, p] = (_moffat_model(params, xs[i], ys[i]) - base) / h
                params[p] = saved
        for a in range(6):
            jtr[a] = 0.0
            for b in range(6):
                acc = 0.0
                for i in range(cnt):
                    acc += jac[i, a] * jac[i, b]
                jtj[a, b] = acc
            for i in range(cnt):
                jtr[a] += jac[i, a] * res[i]

    @njit(cache=True)
    def _moffat_solve6(mat, rhs, sol):
        # Gaussian elimination with partial pivoting
        a = np.copy(mat)
        bvec = np.copy(rhs)
        for col in range(6):
            piv = col
            best = abs(a[col, col])
            for rrow in range(col + 1, 6):
                av = abs(a[rrow, col])
                if av > best:
                    best = av
                    piv = rrow
            if best < 1e-14:
                return False
            if piv != col:
                for cc in range(6):
                    a[col, cc], a[piv, cc] = a[piv, cc], a[col, cc]
                bvec[col], bvec[piv] = bvec[piv], bvec[col]
            for rrow in range(col + 1, 6):
                f = a[rrow, col] / a[col, col]
                if f == 0.0:
                    continue
                for cc in range(col, 6):
                    a[rrow, cc] -= f * a[col, cc]
                bvec[rrow] -= f * bvec[col]
        for rrow in range(5, -1, -1):
            acc = bvec[rrow]
            for cc in range(rrow + 1, 6):
                acc -= a[rrow, cc] * sol[cc]
            sol[rrow] = acc / a[rrow, rrow]
        return True

    @njit(cache=True)
    def _moffat_fit_patch(patch, iters):
        """Fit 6-parameter circular Moffat; returns params array."""
        rows, cols = patch.shape
        params = np.zeros(6, dtype=np.float64)
        # background: median of the 1-px border
        border_vals = np.empty(2 * (rows + cols), dtype=np.float64)
        nb = 0
        for i in range(rows):
            border_vals[nb] = patch[i, 0]
            nb += 1
            border_vals[nb] = patch[i, cols - 1]
            nb += 1
        for j in range(1, cols - 1):
            border_vals[nb] = patch[0, j]
            nb += 1
            border_vals[nb] = patch[rows - 1, j]
            nb += 1
        bs = np.sort(border_vals[:nb])
        bg = bs[nb // 2]
        A = float(np.max(patch)) - bg
        if A <= 1e-9:
            A = 1.0
        params[0] = A
        params[1] = cols * 0.5
        params[2] = rows * 0.5
        params[3] = max(rows, cols) / 6.0
        params[4] = 2.0
        params[5] = bg
        # gather finite pixel data
        n = rows * cols
        xs = np.empty(n, dtype=np.float64)
        ys = np.empty(n, dtype=np.float64)
        d = np.empty(n, dtype=np.float64)
        cnt = 0
        for y in range(rows):
            for x in range(cols):
                v = patch[y, x]
                if not np.isnan(v):
                    xs[cnt] = x
                    ys[cnt] = y
                    d[cnt] = v
                    cnt += 1
        if cnt < 9:
            return params
        xs = xs[:cnt]
        ys = ys[:cnt]
        d = d[:cnt]
        res = np.empty(cnt, dtype=np.float64)
        jac = np.empty((cnt, 6), dtype=np.float64)
        jtj = np.empty((6, 6), dtype=np.float64)
        jtr = np.empty(6, dtype=np.float64)
        delta = np.empty(6, dtype=np.float64)
        trial = np.empty(6, dtype=np.float64)
        num = np.empty(6, dtype=np.float64)

        _moffat_eval_res(params, xs, ys, d, cnt, res)
        best_sse = _moffat_sse(res, cnt)
        lam = 1e-3
        for it in range(iters):
            _moffat_build_jtj(params, xs, ys, d, cnt, jac, jtj, jtr, res)
            for i in range(6):
                num[i] = jtj[i, i]
                if num[i] < 1e-12:
                    num[i] = 1e-12
            # solve (JtJ + lam*diag(num)) delta = -Jt r
            a2 = np.empty((6, 6), dtype=np.float64)
            for i in range(6):
                for j in range(6):
                    a2[i, j] = jtj[i, j] + (lam * num[i] if i == j else 0.0)
            ok = _moffat_solve6(a2, -jtr, delta)
            if not ok:
                lam *= 10.0
                continue
            accepted = False
            for i in range(6):
                trial[i] = params[i] + delta[i]
            # clamp physical ranges
            if trial[0] < 1e-6:
                trial[0] = 1e-6
            if trial[3] < 0.25:
                trial[3] = 0.25
            if trial[4] < 0.5:
                trial[4] = 0.5
            elif trial[4] > 20.0:
                trial[4] = 20.0
            if trial[5] < 0.0:
                trial[5] = 0.0
            _moffat_eval_res(trial, xs, ys, d, cnt, res)
            candidate_sse = _moffat_sse(res, cnt)
            if candidate_sse < best_sse:
                for i in range(6):
                    params[i] = trial[i]
                best_sse = candidate_sse
                lam = max(lam / 3.0, 1e-12)
                accepted = True
            else:
                lam *= 10.0
            if accepted:
                norm = 0.0
                for i in range(6):
                    norm += delta[i] * delta[i]
                if norm < 1e-12:
                    break
        return params


# ----------------------------------------------------------------------
# Public Python-facing functions
# ----------------------------------------------------------------------


def fast_median_filter(img: np.ndarray, size: int, *, mode: str = "reflect") -> np.ndarray:
    """Sliding-window median filter (Numba histogram kernel).

    Matches ``scipy.ndimage.median_filter`` (mode="reflect") for odd
    window sizes: exact for uint16, within ~0.5 ADU for float32 (adaptive
    bin grid, bin width <= 1 ADU).  Even sizes are supported but may not
    reproduce scipy's (quirky) even-size ranking exactly; they are within
    half a bin of the true window median.  NaNs are ignored (median over
    finite window pixels); a window with no finite pixel yields NaN.
    """
    if not _NUMBA_AVAILABLE:
        raise ImportError("fast_median_filter requires numba")
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"fast_median_filter needs 2D input, got {img.shape}.")
    size = int(size)
    if size < 1:
        raise ValueError("size must be >= 1.")
    if mode != "reflect":
        raise ValueError("fast_median_filter supports mode='reflect' only.")
    if img.dtype == np.uint16:
        out = np.empty_like(img)
        _median_kernel_u16(img, out, size)
        return out
    if img.dtype in (np.float32, np.float64):
        out = np.empty(img.shape, dtype=np.float32)
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            out[...] = np.nan
            return out
        lo = float(finite.min())
        hi = float(finite.max())
        rng = hi - lo
        max_bins = 1 << 19
        nb = min(max(int(np.ceil(rng)) + 1, 2), max_bins)
        w = rng / nb if rng > 0 else 1.0
        _median_kernel_f32(img, out, size, lo, w, nb)
        return out
    # Other integer dtypes: upcast through uint16 where representable.
    if np.issubdtype(img.dtype, np.integer):
        v = img.astype(np.uint16)
        return fast_median_filter(v, size, mode=mode).astype(img.dtype)
    raise TypeError(f"fast_median_filter unsupported dtype {img.dtype}.")


def fast_nanmedian_axis0(stack: np.ndarray) -> np.ndarray | None:
    """NaN-aware median along axis 0 via Numba (bit-identical CPU speedup).

    ``stack`` is (K, H, W) float32 with K <= 16 (the cosmetic neighbour
    stacks in the registration hot path).  Returns an (H, W) float32
    array; returns None when numba is unavailable or the input is not
    eligible, so callers keep their numpy fallback unchanged.
    """
    if not _NUMBA_AVAILABLE:
        return None
    stack = np.asarray(stack)
    if stack.ndim != 3 or stack.dtype != np.float32 or stack.shape[0] > 16:
        return None
    out = np.empty((stack.shape[1], stack.shape[2]), dtype=np.float32)
    _nanmedian_axis0_kernel(stack, out)
    return out


def fast_atrous_decompose(
    image: np.ndarray, n_scales: int = 5
) -> tuple[list[np.ndarray], np.ndarray]:
    """Starlet decomposition; returns (detail_layers[w_1..w_N], residual c_N).

    Mirrors ``astrostack.wavelets.atrous_decompose`` output (float32
    layers/residual, float64 accumulation), reconstructing the image
    exactly: image = sum(details) + residual.
    """
    if not _NUMBA_AVAILABLE:
        raise ImportError("fast_atrous_decompose requires numba")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"fast_atrous_decompose needs 2D, got {img.shape}.")
    if n_scales < 1:
        raise ValueError("n_scales must be >= 1.")
    h, w = img.shape
    k = _B3_KERNEL
    smooth = img.copy()
    hbuf = np.empty_like(smooth)
    vbuf = np.empty_like(smooth)
    layers: list[np.ndarray] = []
    for scale in range(n_scales):
        stride = 2 ** scale
        pad = 2 * stride
        if h < 2 * pad + 1 or w < 2 * pad + 1:
            raise ValueError(
                f"Image {img.shape} too small for scale {scale} "
                f"(needs >= {2 * pad + 1} per axis)."
            )
        _atrous_h_pass(smooth, stride, k, hbuf)
        _atrous_v_pass(hbuf, stride, k, vbuf)
        layers.append((smooth - vbuf).astype(np.float32))
        # ping-pong: vbuf becomes the next smooth; the old smooth buffer is
        # reused as the next scale's vertical target (written before read).
        smooth, vbuf = vbuf, smooth
    return layers, smooth.astype(np.float32)


@dataclass
class FusedRejectionStats:
    """Per-pixel rejection statistics from one fused pass.

    median: robust center (nanmedian); scale: 1.4826 x MAD; rejected_count:
    finite samples winsorized (outside median ± kappa*scale); weighted_mean:
    winsorized inverse-variance weighted mean (opt_wmean arithmetic).
    """

    median: np.ndarray
    scale: np.ndarray
    rejected_count: np.ndarray
    weighted_mean: np.ndarray


def fused_rejection_stats(
    stack: np.ndarray,
    *,
    kappa: float = 4.0,
    gain: float = 1.0,
    bias: float = 0.0,
    read_noise: float = 0.0,
) -> FusedRejectionStats:
    """One-pass per-pixel median/MAD/winsorize/weighted-mean statistics.

    ``stack`` is (N, H, W) float32/64.  Reproduces the
    ``_OptWMeanTileCombiner`` arithmetic (nanmedian, 1.4826*MAD scale,
    kappa-sigma winsorization, inverse-variance weights from the robust
    winsorized median level, read-noise floor).
    """
    if not _NUMBA_AVAILABLE:
        raise ImportError("fused_rejection_stats requires numba")
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError(f"fused_rejection_stats needs 3D stack, got {stack.shape}.")
    if stack.shape[0] < 1:
        raise ValueError("stack must have at least one frame.")
    n, h, w = stack.shape
    f32 = stack.astype(np.float32) if stack.dtype != np.float32 else stack
    out_med = np.empty((h, w), dtype=np.float32)
    out_scale = np.empty((h, w), dtype=np.float32)
    out_rej = np.empty((h, w), dtype=np.int32)
    out_wmean = np.empty((h, w), dtype=np.float32)
    _fused_rejection_stats_kernel(
        f32, float(kappa), float(gain), float(bias), float(read_noise),
        out_med, out_scale, out_rej, out_wmean,
    )
    return FusedRejectionStats(out_med, out_scale, out_rej, out_wmean)


def fast_mad_1d(data: np.ndarray, median: float | None = None) -> float:
    """MAD (x1.4826 sigma scale) of a 1-D array via Numba.

    Mirrors ``statistics.compute_mad`` (median from data when None).
    """
    if not _NUMBA_AVAILABLE:
        raise ImportError("fast_mad_1d requires numba")
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError(f"fast_mad_1d needs 1D input, got {data.ndim}D.")
    med = np.nan if median is None else float(median)
    return float(_mad_1d_kernel(data.astype(np.float64), med))


def fast_ikss_lite_1d(data: np.ndarray) -> tuple[float, float, int]:
    """IKSS-lite via Numba: (location, scale, n_clipped)."""
    if not _NUMBA_AVAILABLE:
        raise ImportError("fast_ikss_lite_1d requires numba")
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError(f"fast_ikss_lite_1d needs 1D input, got {data.ndim}D.")
    loc, scale, n = _ikss_lite_1d_kernel(data.astype(np.float64))
    return float(loc), float(scale), int(n)


def fast_psf_fit(patches: np.ndarray, iterations: int = 15) -> np.ndarray:
    """Fit a circular Moffat PSF to each patch.

    ``patches`` is (P, H, W); returns (P, 6) float64 params in order
    (A, x0, y0, alpha, beta, bg) with I(r) = bg + A / (1 + (r/alpha)^2)^beta.
    Damped Gauss-Newton, finite-difference Jacobian.
    """
    if not _NUMBA_AVAILABLE:
        raise ImportError("fast_psf_fit requires numba")
    patches = np.asarray(patches)
    if patches.ndim != 3:
        raise ValueError(f"fast_psf_fit needs (P, H, W), got {patches.shape}.")
    out = np.empty((patches.shape[0], 6), dtype=np.float64)
    for p in range(patches.shape[0]):
        out[p] = _moffat_fit_patch(patches[p], int(iterations))
    return out


__all__ = [
    "recommend_threads",
    "fast_median_filter",
    "fast_nanmedian_axis0",
    "fast_atrous_decompose",
    "fused_rejection_stats",
    "FusedRejectionStats",
    "fast_psf_fit",
    "fast_mad_1d",
    "fast_ikss_lite_1d",
    "_NUMBA_AVAILABLE",
]
