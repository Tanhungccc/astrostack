"""Tiled background extraction (Siril-style) for AstroStack.

Card 35 (C35, ``reports/research_20261107/35_research_card_background_extraction.md``)
adds the sample-based engines on top of the legacy tiled interpolator:

- ``poly_2d_surface``   — Siril ``computeBackground_Polynom`` (order 1-4),
- ``rbf_tps_surface``   — Siril ``computeBackground_RBF`` thin-plate spline,
- ``sample_grid`` / ``sample_random_quadrants`` — Siril sample placement,
- ``gradient_descent_to_dim_spot`` — Siril ``gradient_descent_to_dim_spot``,
- ``extract_background`` — dispatcher returning ``(bg, meta)``.

All new code is pure NumPy (xp-compatible in dtype/device intent: no I/O,
no backend globals, deterministic given ``seed``).  The legacy
``tiled_background`` path is untouched (postprocess.py depends on it).
"""
# CAP-EXCEED(card 35 §4 file map mandates co-locating the Siril-style engines
# (poly/RBF/sampling/dispatcher) with the legacy tiled path in this module;
# splitting would scatter the §5 frozen interfaces).
from __future__ import annotations

import time
from typing import Callable

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from astrostack.errors import StackError


def tiled_background(image: np.ndarray, tile_size: int = 64,
                     sigma_clip: float = 3.0, order: int = 3,
                     mask: np.ndarray | None = None) -> np.ndarray:
    """Estimate a smooth background surface via tiled median + interpolation.

    Returns a 2D float32 background map with the same shape as image.

    Card 151 (the user's two regressions on the tiled BE):

    * **Full coverage.**  The tile grid used to run ``h // tile_size`` tiles
      from y=0, leaving the ``h % tile_size`` residual strip at the bottom /
      right OUTSIDE the grid and therefore extrapolated -- measured as a
      strip of blue/red spots down the right edge (2080 % 64 = 32 px).  The
      grid now covers every pixel (ceil, partial last tile included).
    * **Extended-object mask + tile rejection.**  With small tiles the
      nebula's core IS the tile median and gets subtracted as "local sky"
      (the [O III] core was eaten hollow at tile 64).  ``mask`` (True =
      signal) excludes those pixels from the tile statistic, and any tile
      whose value stays > ``sigma_clip`` robust sigmas above the tile-value
      median (or has too few unmasked pixels) is REJECTED and filled from
      its valid neighbours before the smooth interpolation -- a background
      fit never samples the inside of an extended object.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Expected 2D image")
    h, w = img.shape
    mask_arr = None if mask is None else np.asarray(mask, dtype=bool)
    if mask_arr is not None and mask_arr.shape != img.shape:
        raise ValueError(f"mask must match the image, got {mask_arr.shape}")
    # FULL coverage: include the partial bottom/right tile (card 151).
    nty = max(1, -(-h // tile_size))
    ntx = max(1, -(-w // tile_size))
    ty = np.zeros(nty, dtype=np.float64)
    tx = np.zeros(ntx, dtype=np.float64)
    grid = np.zeros((nty, ntx), dtype=np.float64)
    valid = np.zeros((nty, ntx), dtype=bool)
    min_pixels = max(16, (tile_size * tile_size) // 20)   # >=5 % unmasked
    for iy in range(nty):
        y0, y1 = iy * tile_size, min(h, (iy + 1) * tile_size)
        ty[iy] = (y0 + y1 - 1) / 2.0
    for ix in range(ntx):
        x0, x1 = ix * tile_size, min(w, (ix + 1) * tile_size)
        tx[ix] = (x0 + x1 - 1) / 2.0

    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None:
        grid_rs, valid_rs = _rs.tiled_bg_medians_rs(
            np.ascontiguousarray(img, dtype=np.float64),
            None if mask_arr is None else np.ascontiguousarray(mask_arr, dtype=bool),
            int(tile_size),
            float(sigma_clip),
        )
        grid = np.array(grid_rs, dtype=np.float64, copy=True)
        valid = np.array(valid_rs, dtype=bool, copy=True)
    else:
        nty_f, ntx_f = h // tile_size, w // tile_size
        if nty_f >= 1 and ntx_f >= 1:
            h_f, w_f = nty_f * tile_size, ntx_f * tile_size
            blk = (
                img[:h_f, :w_f]
                .reshape(nty_f, tile_size, ntx_f, tile_size)
                .transpose(0, 2, 1, 3)
                .reshape(nty_f, ntx_f, tile_size * tile_size)
            )
            keep_blk = np.isfinite(blk)
            if mask_arr is not None:
                m_blk = (
                    mask_arr[:h_f, :w_f]
                    .reshape(nty_f, tile_size, ntx_f, tile_size)
                    .transpose(0, 2, 1, 3)
                    .reshape(nty_f, ntx_f, tile_size * tile_size)
                )
                keep_blk &= ~m_blk
            cnt = keep_blk.sum(axis=2)
            good = cnt >= min_pixels
            grid[:nty_f, :ntx_f] = np.nan
            if good.any():
                wg = np.where(keep_blk[good], blk[good], np.nan)
                med_g = np.nanmedian(wg, axis=1)
                sd_g = np.nanstd(wg, axis=1) + 1e-12
                inl_mask = np.isfinite(wg) & (
                    np.abs(wg - med_g[:, None]) < sigma_clip * sd_g[:, None]
                )
                has_inl = inl_mask.any(axis=1)
                out_g = med_g.copy()
                if has_inl.any():
                    wg_inl = np.where(inl_mask[has_inl], wg[has_inl], np.nan)
                    out_g[has_inl] = np.nanmedian(wg_inl, axis=1)
                grid[:nty_f, :ntx_f][good] = out_g
                valid[:nty_f, :ntx_f][good] = True

        edge_coords = [
            (iy, ix)
            for iy in range(nty)
            for ix in range(ntx)
            if iy >= nty_f or ix >= ntx_f
        ]
        for iy, ix in edge_coords:
            y0, y1 = iy * tile_size, min(h, (iy + 1) * tile_size)
            x0, x1 = ix * tile_size, min(w, (ix + 1) * tile_size)
            patch = img[y0:y1, x0:x1]
            keep = np.isfinite(patch)
            if mask_arr is not None:
                keep &= ~mask_arr[y0:y1, x0:x1]
            vals = patch[keep]
            if vals.size < min_pixels:
                valid[iy, ix] = False
                grid[iy, ix] = np.nan
                continue
            med = np.median(vals)
            sd = np.std(vals) + 1e-12
            inl = vals[np.abs(vals - med) < sigma_clip * sd]
            grid[iy, ix] = float(np.median(inl)) if inl.size else float(med)
            valid[iy, ix] = True
    # Reject outlier tiles (an extended object the mask missed): >3 robust
    # sigmas from a smooth robust cubic/quadratic sky trend (or median when
    # too few tiles exist), so genuine steep corner vignetting (cubic radial
    # rise at extreme corners) is preserved rather than clipped away as
    # "object" while isolated nebula tiles still get dropped.
    if valid.sum() >= 9:
        ny_g = (ty / max(h - 1, 1)) * 2.0 - 1.0
        nx_g = (tx / max(w - 1, 1)) * 2.0 - 1.0
        YY, XX = np.meshgrid(ny_g, nx_g, indexing="ij")
        use_cubic = int(valid.sum()) >= 16 and nty >= 4 and ntx >= 4
        terms_t = [np.ones_like(XX), XX, YY, XX * XX, XX * YY, YY * YY]
        if use_cubic:
            terms_t += [
                XX ** 3, (XX * XX) * YY, XX * (YY * YY), YY ** 3,
            ]
        A_t = np.stack(terms_t, axis=-1)[valid]
        yv = grid[valid]
        coef_t = np.zeros(len(terms_t), dtype=np.float64)
        coef_t[0] = float(np.median(yv))
        for _ in range(10):
            r_t = yv - A_t @ coef_t
            c_t = float(np.median(r_t))
            sc_t = 1.4826 * float(np.median(np.abs(r_t - c_t)))
            if not np.isfinite(sc_t) or sc_t <= 0:
                break
            u_t = (r_t - c_t) / (4.685 * sc_t)
            w_t = np.where(np.abs(u_t) < 1.0, (1.0 - u_t * u_t) ** 2, 0.0)
            if w_t.sum() < len(terms_t):
                break
            sw_t = np.sqrt(w_t)
            coef_t, *_ = np.linalg.lstsq(
                A_t * sw_t[:, None], yv * sw_t, rcond=None
            )
        resid_t = yv - A_t @ coef_t
        rmed_t = float(np.median(resid_t))
        rs_t = float(np.median(np.abs(resid_t - rmed_t))) * 1.4826
        if rs_t > 0:
            v_coords = np.argwhere(valid)
            is_border = (
                (v_coords[:, 0] == 0)
                | (v_coords[:, 0] == nty - 1)
                | (v_coords[:, 1] == 0)
                | (v_coords[:, 1] == ntx - 1)
            )
            thr_t = np.where(is_border, sigma_clip * 1.5, sigma_clip) * rs_t
            for iy, ix in v_coords[np.abs(resid_t - rmed_t) > thr_t]:
                valid[iy, ix] = False
                grid[iy, ix] = np.nan
    elif valid.sum() >= 3:
        tv = grid[valid]
        med = float(np.median(tv))
        rs = float(np.median(np.abs(tv - med))) * 1.4826
        if rs > 0:
            out = valid & (np.abs(grid - med) > sigma_clip * rs)
            valid &= ~out
            grid[valid & ~np.isfinite(grid)] = med
    for _ in range(8):
        holes = ~valid
        if not holes.any():
            break
        filled = np.where(valid, grid, np.nan)
        for iy, ix in zip(*np.where(holes)):
            y0, y1 = max(iy - 1, 0), min(iy + 2, nty)
            x0, x1 = max(ix - 1, 0), min(ix + 2, ntx)
            nb = filled[y0:y1, x0:x1]
            nb = nb[np.isfinite(nb)]
            if nb.size:
                grid[iy, ix] = float(np.median(nb))
                valid[iy, ix] = True
    if not valid.any():
        return np.zeros((h, w), dtype=np.float32)
    grid = np.where(valid, grid, float(np.nanmedian(grid[valid])))
    if order >= 3:
        method = "cubic"
    elif order >= 1:
        method = "linear"
    else:
        method = "nearest"
    # Downgrade if not enough points for the requested order.
    if method == "cubic" and (nty < 4 or ntx < 4):
        method = "linear"
    if method in ("cubic", "linear") and nty >= 2 and ntx >= 2:
        from scipy.interpolate import RectBivariateSpline

        # Boundary strip anchors for large images with coarse tiles (>=128 px):
        # preserves 256-px interior grid untouched (protects large nebulae like
        # Helix [O III] core) while anchoring the outer ~48 px rim so steep edge
        # curvature at TR/BL/BR corners does not overshoot spline extrapolation.
        if (
            nty >= 4
            and ntx >= 4
            and tile_size >= 128
            and h >= 4 * tile_size
            and w >= 4 * tile_size
        ):
            band = min(48, tile_size // 4)
            y_top_c = (band - 1) / 2.0
            y_bot_c = h - 1 - (band - 1) / 2.0
            x_lft_c = (band - 1) / 2.0
            x_rgt_c = w - 1 - (band - 1) / 2.0
            if y_top_c < ty[0] - 8.0 and y_bot_c > ty[-1] + 8.0 and x_lft_c < tx[0] - 8.0 and x_rgt_c > tx[-1] + 8.0:
                min_strip = max(32, min_pixels // 6)

                def _strip_med(patch_arr: np.ndarray, m_patch: np.ndarray | None, fallback: float) -> float:
                    k_s = np.isfinite(patch_arr)
                    if m_patch is not None:
                        k_s &= ~m_patch
                    v_s = patch_arr[k_s]
                    if v_s.size < min_strip:
                        return fallback
                    med_s = float(np.median(v_s))
                    sd_s = float(np.std(v_s)) + 1e-12
                    inl_s = v_s[np.abs(v_s - med_s) < sigma_clip * sd_s]
                    return float(np.median(inl_s)) if inl_s.size else med_s

                g_ext = np.empty((nty + 2, ntx + 2), dtype=np.float64)
                g_ext[1:-1, 1:-1] = grid
                for ix in range(ntx):
                    x0, x1 = ix * tile_size, min(w, (ix + 1) * tile_size)
                    g_ext[0, ix + 1] = _strip_med(
                        img[:band, x0:x1],
                        None if mask_arr is None else mask_arr[:band, x0:x1],
                        float(grid[0, ix]),
                    )
                    g_ext[-1, ix + 1] = _strip_med(
                        img[h - band :, x0:x1],
                        None if mask_arr is None else mask_arr[h - band :, x0:x1],
                        float(grid[-1, ix]),
                    )
                for iy in range(nty):
                    y0, y1 = iy * tile_size, min(h, (iy + 1) * tile_size)
                    g_ext[iy + 1, 0] = _strip_med(
                        img[y0:y1, :band],
                        None if mask_arr is None else mask_arr[y0:y1, :band],
                        float(grid[iy, 0]),
                    )
                    g_ext[iy + 1, -1] = _strip_med(
                        img[y0:y1, w - band :],
                        None if mask_arr is None else mask_arr[y0:y1, w - band :],
                        float(grid[iy, -1]),
                    )
                for cy_i, cx_i, y_sl, x_sl, fb_v in (
                    (0, 0, slice(0, band), slice(0, band), float(0.5 * (g_ext[0, 1] + g_ext[1, 0]))),
                    (0, -1, slice(0, band), slice(w - band, w), float(0.5 * (g_ext[0, -2] + g_ext[1, -1]))),
                    (-1, 0, slice(h - band, h), slice(0, band), float(0.5 * (g_ext[-1, 1] + g_ext[-2, 0]))),
                    (-1, -1, slice(h - band, h), slice(w - band, w), float(0.5 * (g_ext[-1, -2] + g_ext[-2, -1]))),
                ):
                    g_ext[cy_i, cx_i] = _strip_med(
                        img[y_sl, x_sl],
                        None if mask_arr is None else mask_arr[y_sl, x_sl],
                        fb_v,
                    )
                ty = np.concatenate([[y_top_c], ty, [y_bot_c]])
                tx = np.concatenate([[x_lft_c], tx, [x_rgt_c]])
                grid = g_ext

        kx = 3 if (method == "cubic" and len(ty) >= 4) else 1
        ky = 3 if (method == "cubic" and len(tx) >= 4) else 1
        spline = RectBivariateSpline(ty, tx, grid, kx=kx, ky=ky)
        bg = spline(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            grid=True,
        )
    else:
        try:
            interp = RegularGridInterpolator((ty, tx), grid, method=method,
                                             bounds_error=False, fill_value=None)
        except ValueError:
            interp = RegularGridInterpolator((ty, tx), grid, method="linear",
                                             bounds_error=False, fill_value=None)
        yy, xx = np.mgrid[0:h, 0:w]
        pts = np.column_stack([yy.ravel(), xx.ravel()])
        bg = interp(pts).reshape(h, w)
    bg = np.nan_to_num(bg, nan=0.0)
    return bg.astype(np.float32)


def remove_tiled_background(image: np.ndarray, tile_size: int = 64,
                             sigma_clip: float = 3.0) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    bg = tiled_background(img, tile_size=tile_size, sigma_clip=sigma_clip)
    return (img - bg).astype(np.float32)


# ---------------------------------------------------------------------------
# Card 35 (C35): sample-based background extraction (Siril port).
# Primary source: Siril src/algos/background_extraction.c (+.h), read in full
# for the research card; file:line cites below refer to that file unless the
# name says otherwise.  All functions are pure (no I/O) and deterministic
# given ``seed``.
# ---------------------------------------------------------------------------

#: Siril ``SAMPLE_SIZE`` (background_extraction.h:68) — square patch side for
#: one sample; patch value = median of the patch (get_sample_median 461-485).
SAMPLE_SIZE = 25

#: Kernel zero threshold: k(r) = 0 when r^2 <= 1e-5 (Siril :185-186).
_RBF_R2_EPS = 1e-5

#: Validated correction modes for :func:`extract_background`.
_CORRECTIONS = ("none", "subtract", "divide")


def _patch_median(img: np.ndarray, x: float, y: float, size: int) -> float:
    """Median of the ``size``-sized patch centred on (x, y), finite pixels
    only (Siril ``get_sample``/``get_sample_median`` 417-485).  Returns NaN
    when the patch holds no finite pixel."""
    half = size // 2
    h, w = img.shape
    y0 = int(np.clip(round(y) - half, 0, max(h - 1, 0)))
    y1 = min(h, y0 + size)
    x0 = int(np.clip(round(x) - half, 0, max(w - 1, 0)))
    x1 = min(w, x0 + size)
    patch = img[y0:y1, x0:x1]
    finite = patch[np.isfinite(patch)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def _tolerance_mask(values: np.ndarray, tolerance: float,
                    mad: float | None = None) -> np.ndarray:
    """Siril grid tolerance rejection (``generate_samples`` 961-976).

    A sample is kept when its patch median is > 0 and below
    ``median + 1.4826*MAD*tolerance`` over all candidate medians (MAD scaled
    to a sigma-equivalent like the rest of the codebase).  When the medians
    are perfectly flat (MAD == 0, e.g. synthetic/flat frames) the threshold
    degenerates to the median and would reject everything, so MAD <= 0
    disables the upper rejection (only the median > 0 rule applies).
    """
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    mask = finite & (values > 0.0)
    if not finite.any():
        return mask
    med = float(np.median(values[finite]))
    if mad is None:
        mad_eff = float(np.median(np.abs(values[finite] - med))) * 1.4826
    else:
        mad_eff = float(mad)
    if mad_eff > 0.0:
        threshold = med + mad_eff * float(tolerance)
        mask &= values < threshold
    return mask


def _dedupe_positions(pos: np.ndarray, size: int) -> np.ndarray:
    """Drop samples closer than ``size`` px to an already-kept sample
    (Siril ``check_samples_distance`` 612-631: keep the first).  Keeps the
    augmented RBF kernel matrix non-singular (card §7)."""
    if pos.shape[0] <= 1:
        return pos
    kept: list[np.ndarray] = []
    for p in pos:
        if kept:
            arr = np.stack(kept)
            if np.min(np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1])) < size:
                continue
        kept.append(p)
    return np.stack(kept)


def _grid_candidates(h: int, w: int, n_per_line: int, size: int,
                     border: int = 0) -> np.ndarray:
    """Even ``n_per_line`` x ``n_per_line`` grid of patch-centre candidates
    (Siril ``generate_samples`` 894-986).  Every candidate keeps its
    ``size`` patch fully in-bounds and at least ``border`` px away from the
    frame edge (Siril ``compute_border_bbox`` 1917-1930).  Returns (m, 2)
    float64 rows of (x, y)."""
    half = size // 2
    lo_y, hi_y = half + max(0, int(border)), h - 1 - half - max(0, int(border))
    lo_x, hi_x = half + max(0, int(border)), w - 1 - half - max(0, int(border))
    if hi_y < lo_y or hi_x < lo_x:
        return np.empty((0, 2), dtype=np.float64)
    npl = max(2, int(n_per_line))
    ys = np.linspace(lo_y, hi_y, npl)
    xs = np.linspace(lo_x, hi_x, npl)
    xx, yy = np.meshgrid(xs, ys)  # row-major: y outer, x inner (Siril order)
    return np.column_stack([xx.ravel(), yy.ravel()])


def sample_grid(h: int, w: int, n_per_line: int = 5, size: int = SAMPLE_SIZE,
                tolerance: float = 2.0, mad: float | None = None,
                seed: int | None = None,
                values: np.ndarray | None = None) -> np.ndarray:
    """Grid sample placement (Siril ``generate_samples`` 894-986).

    Returns an (n, 2) float64 array of ``(x, y)`` patch centres on an even
    ``n_per_line`` x ``n_per_line`` grid, deduplicated within ``size`` px.

    ``values`` (optional, one patch median per candidate in row-major grid
    order — see :func:`generate_background_samples`) enables the Siril
    tolerance rejection: candidates with median <= 0 or
    ``>= median + 1.4826*MAD*tolerance`` are dropped (stars/nebulosity).
    ``mad`` overrides the MAD computed from ``values``.  ``seed`` is accepted
    for interface parity with :func:`sample_random_quadrants` but unused:
    grid placement is deterministic.
    """
    del seed  # deterministic by construction (documented above)
    pos = _grid_candidates(h, w, n_per_line, size)
    if values is not None and pos.shape[0]:
        values = np.asarray(values, dtype=np.float64)
        if values.shape[0] != pos.shape[0]:
            raise ValueError(
                f"values length {values.shape[0]} does not match the "
                f"{pos.shape[0]}-candidate grid"
            )
        pos = pos[_tolerance_mask(values, tolerance, mad)]
    return _dedupe_positions(pos, size)


def gradient_descent_to_dim_spot(img_lum: np.ndarray, x: float, y: float,
                                 size: int = SAMPLE_SIZE,
                                 max_iter: int = 100) -> tuple[int, int]:
    """Walk (x, y) downhill on the patch-median surface, 1 px per step to the
    darkest 8-connected neighbour, at most ``max_iter`` steps, clamped so the
    patch stays in-bounds (Siril ``gradient_descent_to_dim_spot`` 633-687;
    inspired by SetiAstro AutoDBE, Franklin Marek GPLv3+, attribution per
    Siril :653-655).  Returns the final integer (x, y).

    The descent metric is the *patch median* (not the centre pixel), which
    makes the walk robust to single hot pixels and cosmic rays.
    """
    lum = np.asarray(img_lum, dtype=np.float64)
    h, w = lum.shape
    half = size // 2
    cx = int(np.clip(round(x), half, max(w - 1 - half, half)))
    cy = int(np.clip(round(y), half, max(h - 1 - half, half)))
    best = _patch_median(lum, cx, cy, size)
    for _ in range(int(max_iter)):
        step: tuple[int, int] | None = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = int(np.clip(cx + dx, half, max(w - 1 - half, half)))
                ny = int(np.clip(cy + dy, half, max(h - 1 - half, half)))
                if nx == cx and ny == cy:
                    continue
                val = _patch_median(lum, nx, ny, size)
                if np.isfinite(val) and val < best:
                    best = val
                    step = (nx, ny)
        if step is None:
            break  # local minimum of the patch-median surface
        cx, cy = step
    return cx, cy


def sample_random_quadrants(img_lum: np.ndarray, n: int = 20,
                            size: int = SAMPLE_SIZE, grad_descent: bool = False,
                            seed: int | None = None,
                            border: int = 0) -> np.ndarray:
    """Random "dusk" sample placement (Siril ``generate_samples_random``
    697-892, simplified to the sampling core): four corner anchors, edge and
    centre anchors, then interior candidates drawn from a seeded RNG that are
    accepted only when their patch median is > 0 (Siril 746-752) and at or
    below the running per-quadrant median of candidate medians (Siril
    per-quadrant 50th-percentile rejection 839-882).  Deterministic given
    ``seed``; returns (n, 2) float64 (x, y), deduplicated within ``size``.

    ``grad_descent`` snaps every accepted sample to its local dark spot via
    :func:`gradient_descent_to_dim_spot` (Siril 653-687).  ``border`` keeps
    samples ``border`` px away from the frame edge.
    """
    lum = np.asarray(img_lum, dtype=np.float64)
    h, w = lum.shape
    half = size // 2
    rng = np.random.default_rng(seed)
    b = max(0, int(border))
    lo_y, hi_y = half + b, h - 1 - half - b
    lo_x, hi_x = half + b, w - 1 - half - b

    anchors: list[tuple[float, float]] = []
    if hi_y >= lo_y and hi_x >= lo_x:
        anchors = [
            (lo_x, lo_y), (hi_x, lo_y), (lo_x, hi_y), (hi_x, hi_y),
            (0.5 * (lo_x + hi_x), lo_y), (0.5 * (lo_x + hi_x), hi_y),
            (lo_x, 0.5 * (lo_y + hi_y)), (hi_x, 0.5 * (lo_y + hi_y)),
            (0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)),
        ]

    target = max(1, int(n))
    positions: list[tuple[float, float]] = []
    if anchors:
        for ax, ay in anchors:
            positions.append((float(ax), float(ay)))

    # Interior rejection sampling: candidate accepted when its patch median
    # is > 0 and <= the median of the medians seen so far in ITS quadrant
    # (running per-quadrant 50th-percentile threshold, Siril 839-882).
    quad_medians: dict[int, list[float]] = {}
    max_attempts = 200 * target
    attempts = 0
    while len(positions) < target and attempts < max_attempts:
        attempts += 1
        cx = float(rng.uniform(lo_x, hi_x)) if hi_x > lo_x else float(lo_x)
        cy = float(rng.uniform(lo_y, hi_y)) if hi_y > lo_y else float(lo_y)
        val = _patch_median(lum, cx, cy, size)
        if not np.isfinite(val) or val <= 0.0:
            continue
        q = (0 if cx < w / 2 else 1) + 2 * (0 if cy < h / 2 else 1)
        seen = quad_medians.setdefault(q, [])
        if seen:
            threshold = float(np.median(seen))
            if val > threshold:
                continue
        seen.append(val)
        positions.append((cx, cy))

    pos = np.array(positions, dtype=np.float64).reshape(-1, 2)
    if grad_descent and pos.shape[0]:
        snapped = [
            gradient_descent_to_dim_spot(lum, px, py, size=size)
            for px, py in pos
        ]
        pos = np.array(snapped, dtype=np.float64).reshape(-1, 2)
    return _dedupe_positions(pos, size)


def generate_background_samples(
    img_lum: np.ndarray, mode: str = "grid", n: int = 20,
    size: int = SAMPLE_SIZE, tolerance: float = 2.0, grad_descent: bool = False,
    border: int = 0, seed: int | None = None, mad: float | None = None,
) -> np.ndarray:
    """Sample-placement dispatcher (card §5): ``mode="grid"`` uses
    :func:`sample_grid` with ``ceil(sqrt(n))`` lines per side (so the
    candidate pool has >= n positions, Siril UI: samples 5-100), and
    ``mode="random"`` uses :func:`sample_random_quadrants`.  Both reject
    bright outliers with the Siril tolerance rule (median + 1.4826*MAD*tol)
    and dedupe within ``size``.  Returns (n_kept, 2) float64 (x, y).
    """
    lum = np.asarray(img_lum, dtype=np.float64)
    if lum.ndim != 2:
        raise ValueError("generate_background_samples expects a 2-D "
                         "luminance image")
    h, w = lum.shape
    if mode == "random":
        return sample_random_quadrants(
            lum, n=n, size=size, grad_descent=grad_descent, seed=seed,
            border=border,
        )
    if mode != "grid":
        raise ValueError(f"Unknown sample mode {mode!r}; expected "
                         "'grid' or 'random'")
    npl = max(2, int(np.ceil(np.sqrt(max(int(n), 4)))))
    cands = _grid_candidates(h, w, npl, size, border)
    if cands.shape[0] == 0:
        return cands
    values = np.array(
        [_patch_median(lum, px, py, size) for px, py in cands],
        dtype=np.float64,
    )
    pos = cands[_tolerance_mask(values, tolerance, mad)]
    if grad_descent and pos.shape[0]:
        pos = np.array(
            [gradient_descent_to_dim_spot(lum, px, py, size=size)
             for px, py in pos],
            dtype=np.float64,
        ).reshape(-1, 2)
    return _dedupe_positions(pos, size)


def poly_2d_surface(xs, ys, values, weights, order: int = 2):
    """Siril ``computeBackground_Polynom`` (background_extraction.c:288-415).

    Weighted least-squares fit of the monomial basis ``x^i * y^j`` with
    ``i + j <= order`` (Siril 67-96; degrees 1-4 -> {3, 6, 10, 15} params,
    Siril 59-62) on mean-centred, max-abs-scaled coordinates (the v4 ABE
    normalisation — keeps the Vandermonde condition number small on pixel
    coordinates).  Solves ``lstsq(A * sqrt(w), v * sqrt(w))``.

    Returns an evaluator ``f(xx, yy) -> ndarray`` (xx = x/column coords,
    yy = y/row coords, equal shape) or ``None`` when the fit degenerates:
    fewer samples than parameters (Siril 313-317 "not enough samples"),
    ill-conditioned design (cond > 1e12, the v4 ABE guard), or a non-finite
    solution.  The caller falls back to a global per-channel median
    (card §7 / §10 — v4 pattern, auto_optimize.py:352).

    Note: this is a fresh Siril-faithful implementation, deliberately NOT a
    move of ``auto_optimize._fit_surface`` — ABE's cell-weighted sampler and
    its pinned tests (tests/test_auto_optimize.py) stay byte-identical
    (card §4: "giữ ABE"; parity proof in tests/test_background_rbf.py).
    """
    n = len(values)
    nparam = (order + 1) * (order + 2) // 2
    if n < nparam:
        return None
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    V = np.asarray(values, dtype=np.float64)
    W = np.asarray(weights, dtype=np.float64)
    if not (X.shape == Y.shape == V.shape == W.shape == (n,)):
        raise ValueError("xs/ys/values/weights must be equal-length 1-D")
    x0, y0 = float(np.mean(X)), float(np.mean(Y))
    sx = float(np.max(np.abs(X - x0))) or 1.0
    sy = float(np.max(np.abs(Y - y0))) or 1.0
    Xn = (X - x0) / sx
    Yn = (Y - y0) / sy

    cols = [np.ones(n)]
    for i in range(order + 1):
        for j in range(order + 1 - i):
            if i + j == 0:
                continue
            cols.append(Xn ** i * Yn ** j)
    A = np.column_stack(cols)
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > 1e12:
        return None
    w_sqrt = np.sqrt(np.maximum(W, 1e-6))
    sol, *_ = np.linalg.lstsq(A * w_sqrt[:, None], V * w_sqrt, rcond=None)
    if not np.all(np.isfinite(sol)):
        return None

    def evaluate(xx, yy):
        xxn = (np.asarray(xx, dtype=np.float64) - x0) / sx
        yyn = (np.asarray(yy, dtype=np.float64) - y0) / sy
        res = np.full(xxn.shape, sol[0], dtype=np.float64)
        k = 1
        for i in range(order + 1):
            for j in range(order + 1 - i):
                if i + j == 0:
                    continue
                res = res + sol[k] * xxn ** i * yyn ** j
                k += 1
        return res

    return evaluate


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin-plate-spline kernel on squared distances: ``k = 0.5*r^2*log(r^2)``
    for ``r^2 > 1e-5``, else 0 (Siril ``computeBackground_RBF`` 185-186,
    "direct r^2").  ``0.5*r^2*log(r^2)`` is identically ``r^2*log(r)`` —
    exactly SciPy's ``thin_plate_spline`` kernel, which the parity test in
    tests/test_background_rbf.py pins (Siril ported the kernel from SciPy
    interpolate/rbf.py v1.1.0, per the Siril docstring 120-136)."""
    r2 = np.asarray(r2, dtype=np.float64)
    out = np.zeros_like(r2)
    live = r2 > _RBF_R2_EPS
    out[live] = 0.5 * r2[live] * np.log(r2[live])
    return out


def _bilinear_upscale(coarse: np.ndarray, out_shape: tuple[int, int],
                      row_pos: np.ndarray, col_pos: np.ndarray) -> np.ndarray:
    """Bilinear upsample of a coarse grid sampled at ``row_pos``/``col_pos``
    (pixel coordinates) onto ``out_shape`` — Siril's ``cvResizeArray``
    downscale-eval trick (:151-159, bilinear upscale :276).  Evaluated via
    ``ndimage.map_coordinates(order=1)``, which reproduces the coarse node
    value exactly at node coordinates (the parity and near-exactness tests
    rely on this).  Degenerate one-row/one-column coarse grids are tiled
    (constant along the degenerate axis)."""
    gy, gx = coarse.shape
    out_h, out_w = out_shape
    if gy < 2 or gx < 2:
        return _broadcast_small(coarse, out_shape)
    # Fractional index of each output coordinate inside the coarse grid.
    iy = np.interp(np.arange(out_h, dtype=np.float64), row_pos,
                   np.arange(gy, dtype=np.float64))
    ix = np.interp(np.arange(out_w, dtype=np.float64), col_pos,
                   np.arange(gx, dtype=np.float64))
    coords = np.empty((2, out_h, out_w), dtype=np.float64)
    coords[0] = iy[:, None]
    coords[1] = ix[None, :]
    return ndimage.map_coordinates(
        coarse, coords, order=1, mode="nearest"
    )


def _broadcast_small(coarse: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Degenerate coarse grids (one row or one column): tile to out_shape."""
    gy, gx = coarse.shape
    out_h, out_w = out_shape
    if gy == 1 and gx == 1:
        return np.full(out_shape, float(coarse[0, 0]), dtype=np.float64)
    if gy == 1:
        return np.repeat(coarse, out_h, axis=0)[:, :out_w]
    return np.repeat(coarse, out_w, axis=1)[:out_h, :]


def rbf_tps_surface(xs, ys, values, smoothing: float = 0.5,
                    scale_eval: int = 4) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Siril ``computeBackground_RBF`` (background_extraction.c:119-286).

    Thin-plate-spline RBF through the samples, solved as the augmented
    (n+1)x(n+1) linear system with the affine tail [1, x, y] (Siril 178-233,
    LU solve; Wright 2003 PhD numerics; Rippa 1999 shape/regularisation)::

        [K + s*I   P] [w]   [v]        K_ij = k(||p_i - p_j||)
        [P^T       0] [a] = [0]        P    = [1, x, y]  (raw coords)

    with the Siril smoothing mapping (Siril 197-201; UI 0-1, default 0.5)::

        s = 1e-4 * 10^((smoothing - 0.5) * 3) * mean_kernel
        mean_kernel = mean(K) over the full n x n kernel matrix

    so the default smoothing adds only 1e-4*mean(K) to the diagonal — the
    surface stays near-exact at the samples (pinned by test).

    Returns an evaluator ``f(xx, yy) -> ndarray`` for full-resolution
    coordinate grids: the surface is evaluated on the ``1/scale_eval``
    sub-grid (Siril ``scaling_factor`` 4, :151-159) and bilinearly upscaled
    (Siril :276), cutting evaluation cost ~16x; at sub-grid nodes the
    upscaling is exact.  Raises :class:`StackError` loudly on a singular or
    non-finite system (duplicate/insufficient samples, NaN values) — never a
    silent fallback to poly (doctrine 5 / card §10; the CLI suggests
    ``--bg-model poly`` in that case).
    """
    X = np.asarray(xs, dtype=np.float64).ravel()
    Y = np.asarray(ys, dtype=np.float64).ravel()
    V = np.asarray(values, dtype=np.float64).ravel()
    n = V.shape[0]
    if not (X.shape == (n,) and Y.shape == (n,)):
        raise ValueError("xs/ys/values must be equal-length 1-D")
    if n < 1:
        raise StackError(
            "RBF background: no samples to fit (sampling rejected every "
            "candidate).  Use --bg-model poly, lower --bg-samples, or a "
            "larger frame."
        )
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))
            and np.all(np.isfinite(V))):
        raise StackError(
            "RBF background: non-finite sample coordinates/values cannot be "
            "fitted.  Use --bg-model poly."
        )

    d2 = (X[:, None] - X[None, :]) ** 2 + (Y[:, None] - Y[None, :]) ** 2
    K_pairs = _tps_kernel(d2)
    mean_kernel = float(np.mean(K_pairs))
    s = 1e-4 * 10.0 ** ((float(smoothing) - 0.5) * 3.0) * mean_kernel
    # Augmented (n+3)x(n+3) system with the affine tail [1, x, y] on raw
    # coordinates (Siril 178-233; matches SciPy's degree-1 polynomial tail):
    #   [K + s*I   1  x  y] [w ]   [v]
    #   [1         0  0  0] [a0]   [0]
    #   [x         0  0  0] [ax] = [0]
    #   [y         0  0  0] [ay]   [0]
    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = K_pairs
    A[np.diag_indices(n)] += s
    P = np.column_stack([np.ones(n), X, Y])
    A[:n, n:] = P
    A[n:, :n] = P.T
    rhs = np.concatenate([V, np.zeros(3)])
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError as exc:
        raise StackError(
            f"RBF background: singular linear system ({exc}); samples are "
            "duplicated or degenerate.  Use --bg-model poly."
        ) from exc
    value_scale = max(1.0, float(np.max(np.abs(V))))
    if not np.all(np.isfinite(sol)) or float(np.max(np.abs(sol))) > 1e8 * value_scale:
        # Near-singular systems (duplicate samples at ~zero smoothing,
        # collinear/too-few points for the affine tail) can "solve" to
        # astronomically large garbage weights — LAPACK only raises on an
        # exact zero pivot.  A solution norm > 1e8x the value scale is never
        # a legitimate TPS weight vector (healthy fits are ~1e-3..1e1).
        raise StackError(
            "RBF background: singular/ill-conditioned linear system "
            "(solution norm blew up); samples are duplicated or degenerate. "
            "Use --bg-model poly."
        )
    w_coef, (a0, ax, ay) = sol[:n], sol[n:]

    def _eval_exact(xx, yy):
        xx = np.asarray(xx, dtype=np.float64)
        yy = np.asarray(yy, dtype=np.float64)
        d2q = ((xx[..., None] - X) ** 2 + (yy[..., None] - Y) ** 2)
        surf = _tps_kernel(d2q) @ w_coef
        return surf + a0 + ax * xx + ay * yy

    def evaluate(xx, yy):
        xx = np.asarray(xx, dtype=np.float64)
        yy = np.asarray(yy, dtype=np.float64)
        if xx.ndim == 0:
            return float(_eval_exact(xx, yy))
        out_h, out_w = xx.shape
        step = max(1, int(scale_eval))
        row_pos = np.arange(0, out_h, step, dtype=np.float64)
        col_pos = np.arange(0, out_w, step, dtype=np.float64)
        if row_pos[-1] != out_h - 1:
            row_pos = np.append(row_pos, out_h - 1)
        if col_pos[-1] != out_w - 1:
            col_pos = np.append(col_pos, out_w - 1)
        yy_c, xx_c = np.meshgrid(row_pos, col_pos, indexing="ij")
        coarse = _eval_exact(xx_c, yy_c)
        return _bilinear_upscale(coarse, (out_h, out_w), row_pos, col_pos)

    return evaluate


def subtract_background(img: np.ndarray, bg: np.ndarray,
                        bg_mean) -> np.ndarray:
    """Siril ``remove_gradient`` SUBTRACT mode (1013-1039):
    ``img - bg + bg_mean`` (bg_mean = mean of the sample medians, restoring
    the sky pedestal), clipped at 0 (card §3).  ``bg_mean`` must broadcast
    against ``img`` (scalar, per-channel ``(3,1,1)``/``(3,)``).
    """
    out = np.asarray(img, dtype=np.float32) - np.asarray(bg, dtype=np.float32)
    out = out + np.asarray(bg_mean, dtype=np.float32)
    np.clip(out, 0.0, None, out=out)
    return out.astype(np.float32, copy=False)


def divide_background(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Siril ``remove_gradient`` DIVIDE mode (1013-1039): ``img / bg``
    rescaled by the per-channel mean of the *input* image (flux-level
    restoration), with the Siril guard :1687-1688: pixels whose |bg| is
    <= 1e-6 are left unchanged instead of dividing by ~0.  Clipped at 0
    (card §3)."""
    arr = np.asarray(img, dtype=np.float32)
    bgv = np.asarray(bg, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        mean_img = np.nanmean(
            np.where(np.isfinite(arr), arr, np.nan), axis=(1, 2), keepdims=True
        ).astype(np.float32)
        mean_img = np.nan_to_num(mean_img, nan=0.0)
    elif arr.ndim == 3 and arr.shape[-1] == 3 and arr.shape[0] != 3:
        mean_img = np.nanmean(
            np.where(np.isfinite(arr), arr, np.nan), axis=(0, 1), keepdims=True
        ).astype(np.float32)
        mean_img = np.nan_to_num(mean_img, nan=0.0)
    else:
        finite = arr[np.isfinite(arr)]
        mean_img = np.float32(np.mean(finite) if finite.size else 0.0)
    safe = np.abs(bgv) > 1e-6
    ratio = arr / np.where(safe, bgv, np.float32(1.0)) * mean_img
    out = np.where(safe, ratio, arr)
    np.clip(out, 0.0, None, out=out)
    return out.astype(np.float32, copy=False)


def _layout_planes(arr: np.ndarray) -> tuple[list[np.ndarray], str]:
    """Split an image into per-channel 2-D planes; returns (planes, layout)
    with layout in {"mono", "channels_first", "channels_last"} (card §3:
    (3,H,W) CLI / (H,W,3) GUI pipeline / mono tolerated)."""
    a = np.asarray(arr)
    if a.ndim == 2:
        return [a], "mono"
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        return [a[c] for c in range(3)], "channels_first"
    if a.ndim == 3 and a.shape[-1] == 3 and a.shape[0] != 3:
        return [a[..., c] for c in range(3)], "channels_last"
    raise ValueError(
        f"Unsupported image layout {a.shape}; expected (3,H,W), (H,W,3) or "
        "(H,W)"
    )


def _stack_planes(planes: list[np.ndarray], layout: str) -> np.ndarray:
    if layout == "mono":
        return planes[0]
    if layout == "channels_first":
        return np.stack(planes, axis=0)
    return np.stack(planes, axis=-1)


def _channel_means(planes: list[np.ndarray], layout: str) -> np.ndarray:
    """Per-channel mean of the finite surface pixels, shaped to broadcast
    against the original layout (bg_mean for SUBTRACT correction, Siril
    ``remove_gradient`` :1013-1039)."""
    means = []
    for p in planes:
        finite = np.asarray(p, dtype=np.float64)[np.isfinite(p)]
        means.append(float(np.mean(finite)) if finite.size else 0.0)
    m = np.asarray(means, dtype=np.float32)
    if layout == "channels_first":
        return m.reshape(3, 1, 1)
    if layout == "channels_last":
        return m.reshape(3)
    return m.reshape(())


def extract_background(
    img: np.ndarray, model: str = "poly", order: int = 2, samples: int = 20,
    smoothing: float = 0.5, correction: str = "subtract", *,
    random: bool = False, grad_descent: bool = False, border: int = 0,
    tolerance: float = 2.0, seed: int | None = None, scale_eval: int = 4,
) -> tuple[np.ndarray | None, dict]:
    """Background-extraction dispatcher (card §5): sample the luminance, fit
    a background surface per channel, return ``(bg, meta)``.

    ``bg`` is the background *surface* in the input's layout (float32) —
    apply it with :func:`subtract_background` (needs ``meta["bg_mean"]``) or
    :func:`divide_background`.  ``correction`` selects which mode the caller
    intends and is recorded in ``meta`` (validated against
    ``{"none", "subtract", "divide"}``).

    - ``model="poly"``: :func:`poly_2d_surface` per channel (order 1-4).
      Degenerate fit (too few samples / ill-conditioned) -> ``bg is None``
      and ``meta["reason"]`` set; the CALLER falls back to a global
      per-channel median (card §7/§10, v4 pattern).  Never raises.
    - ``model="rbf"``: :func:`rbf_tps_surface` per channel.  Failure raises
      :class:`StackError` loudly with the reason — NO silent fallback to
      poly (doctrine 5; the message suggests ``--bg-model poly``).

    ``meta`` carries: model, order, smoothing (+ ``s`` for rbf), correction,
    samples requested/used, per-channel valid sample counts, border, seed,
    tolerance, ``bg_mean`` (broadcast-shaped) and stage timings in ms.

    Sampling: luminance = per-pixel mean of the channel planes (Siril
    :532-579 uses 1/3-sum), positions shared across channels (Siril
    ``update_median_samples`` 988-1011), per-channel values = 25x25 patch
    medians.
    """
    if correction not in _CORRECTIONS:
        raise ValueError(
            f"Unknown correction {correction!r}; expected one of "
            f"{_CORRECTIONS}"
        )
    if model not in ("poly", "rbf"):
        raise ValueError(f"Unknown background model {model!r}; expected "
                         "'poly' or 'rbf'")
    arr = np.asarray(img)
    planes, layout = _layout_planes(arr)
    h, w = planes[0].shape
    t0 = time.perf_counter()

    # Luminance prep for sampling (Siril 532-579): per-pixel channel mean.
    lum = np.nanmean(
        np.stack([np.where(np.isfinite(p), p, np.nan) for p in planes], 0),
        axis=0,
    )
    lum = np.nan_to_num(lum, nan=0.0)
    positions = generate_background_samples(
        lum, mode="random" if random else "grid", n=samples,
        size=SAMPLE_SIZE, tolerance=tolerance, grad_descent=grad_descent,
        border=border, seed=seed,
    )
    t_sample = time.perf_counter()

    meta: dict = {
        "model": model,
        "order": int(order) if model == "poly" else None,
        "smoothing": float(smoothing) if model == "rbf" else None,
        "correction": correction,
        "n_samples_requested": int(samples),
        "n_samples": int(positions.shape[0]),
        "border": int(border),
        "seed": seed,
        "tolerance": float(tolerance),
        "random": bool(random),
        "grad_descent": bool(grad_descent),
        "layout": layout,
        "shape": (h, w),
    }
    if positions.shape[0] == 0:
        if model == "poly":
            meta["reason"] = "no valid sample positions (patch larger than frame?)"
            meta["time_ms"] = (time.perf_counter() - t0) * 1000.0
            return None, meta
        raise StackError(
            "RBF background: no valid sample positions (patch larger than "
            "frame, or every candidate rejected).  Use --bg-model poly."
        )

    xs = positions[:, 0]
    ys = positions[:, 1]
    nparam_poly = (int(order) + 1) * (int(order) + 2) // 2
    if model == "poly" and positions.shape[0] < nparam_poly:
        meta["reason"] = (
            f"not enough samples for poly order {order}: "
            f"{positions.shape[0]} < {nparam_poly} (Siril 313-317)"
        )
        meta["time_ms"] = (time.perf_counter() - t0) * 1000.0
        return None, meta

    yy, xx = np.mgrid[0:h, 0:w]
    bg_planes: list[np.ndarray] = []
    valid_counts: list[int] = []
    if model == "poly":
        for plane in planes:
            vals = np.array(
                [_patch_median(plane, px, py, SAMPLE_SIZE) for px, py in positions],
                dtype=np.float64,
            )
            keep = np.isfinite(vals)
            valid_counts.append(int(keep.sum()))
            evaluator = poly_2d_surface(
                xs[keep], ys[keep], vals[keep], np.ones(int(keep.sum())),
                order=int(order),
            )
            if evaluator is None:
                meta["reason"] = (
                    "poly fit degenerate (ill-conditioned or non-finite)"
                )
                meta["n_valid_per_channel"] = valid_counts
                meta["time_ms"] = (time.perf_counter() - t0) * 1000.0
                return None, meta
            bg_planes.append(evaluator(xx, yy).astype(np.float32))
    else:  # rbf
        smoothing = float(smoothing)
        for ci, plane in enumerate(planes):
            vals = np.array(
                [_patch_median(plane, px, py, SAMPLE_SIZE) for px, py in positions],
                dtype=np.float64,
            )
            keep = np.isfinite(vals)
            valid_counts.append(int(keep.sum()))
            if keep.sum() < 1:
                raise StackError(
                    "RBF background: every patch median of channel "
                    f"{ci} is non-finite.  Use --bg-model poly."
                )
            evaluator = rbf_tps_surface(
                xs[keep], ys[keep], vals[keep], smoothing=smoothing,
                scale_eval=scale_eval,
            )
            bg_planes.append(evaluator(xx, yy).astype(np.float32))
        # Record the effective diagonal addition for telemetry/parity.
        d2 = (xs[:, None] - xs[None, :]) ** 2 + (ys[:, None] - ys[None, :]) ** 2
        meta["s"] = float(
            1e-4 * 10.0 ** ((smoothing - 0.5) * 3.0)
            * float(np.mean(_tps_kernel(d2)))
        )
    t_fit = time.perf_counter()

    bg = _stack_planes(bg_planes, layout).astype(np.float32, copy=False)
    meta["n_valid_per_channel"] = valid_counts
    meta["bg_mean"] = _channel_means(bg_planes, layout)
    meta["sample_ms"] = (t_sample - t0) * 1000.0
    meta["fit_eval_ms"] = (t_fit - t_sample) * 1000.0
    meta["time_ms"] = (t_fit - t0) * 1000.0
    return bg, meta


__all__ = [
    "tiled_background",
    "remove_tiled_background",
    "SAMPLE_SIZE",
    "sample_grid",
    "sample_random_quadrants",
    "gradient_descent_to_dim_spot",
    "generate_background_samples",
    "poly_2d_surface",
    "rbf_tps_surface",
    "subtract_background",
    "divide_background",
    "extract_background",
]