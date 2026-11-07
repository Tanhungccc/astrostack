"""Diagnostic: which intermediate diverges between the prep-path cosmetic
(backends.py:994-1076 recipe) and registration_gpu._cosmetic_mosaic_batch_device
at the differing pixels found by probe_pr1b_cosmetic_attribution.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from astrostack.fits_stack import _read_image  # noqa: E402
from astrostack.gpu import get_cupy  # noqa: E402
from astrostack.gpu.registration_gpu import _cosmetic_mosaic_batch_device  # noqa: E402

CANARY = REPO / "reports" / "acceptance_825" / "canary_work" / "frames30"


def prep_intermediates(cp, values, warm_fraction=0.0):
    height, width = values.shape[1:]
    finite = cp.isfinite(values)
    padded = cp.pad(cp.where(finite, values, cp.nan), ((0, 0), (2, 2), (2, 2)),
                    mode="constant", constant_values=cp.nan)
    same_neighbours = cp.stack(
        [padded[:, 2 + dy:2 + dy + height, 2 + dx:2 + dx + width]
         for dy, dx in ((-2, -2), (-2, 0), (-2, 2), (0, -2),
                        (0, 2), (2, -2), (2, 0), (2, 2))],
        axis=1,
    )
    same_median = cp.nanmedian(same_neighbours, axis=1)
    same_mad = cp.nanmedian(cp.abs(same_neighbours - same_median[:, None, ...]),
                            axis=1) * 1.4826
    class_mads = cp.empty((values.shape[0], 2, 2), dtype=cp.float32)
    for row in (0, 1):
        for col in (0, 1):
            sub = values[:, row::2, col::2].reshape(values.shape[0], -1)
            class_median = cp.nanmedian(sub, axis=1)
            class_mad = cp.nanmedian(cp.abs(sub - class_median[:, None]), axis=1)
            class_mads[:, row, col] = class_mad * 1.4826
    class_mads = cp.nan_to_num(class_mads, nan=0.0)
    row_grid = cp.arange(height)[:, None] % 2
    col_grid = cp.arange(width)[None, :] % 2
    class_floor = class_mads[:, row_grid, col_grid]
    same_mad = cp.where(cp.isfinite(same_mad), same_mad, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)
    cross_neighbours = cp.stack(
        [padded[:, 1:1 + height, 2:2 + width], padded[:, 3:3 + height, 2:2 + width],
         padded[:, 2:2 + height, 1:1 + width], padded[:, 2:2 + height, 3:3 + width]],
        axis=1,
    )
    cross_median = cp.nanmedian(cross_neighbours, axis=1)
    scale = cp.maximum(same_mad, cp.float32(1e-6))
    same_max = cp.nanmax(same_neighbours, axis=1)
    suspect = (finite & cp.isfinite(same_median) & cp.isfinite(cross_median)
               & (cp.abs(values - same_median) > 8.0 * scale)
               & (cp.abs(values - cross_median) > 8.0 * scale)
               & (values > same_median) & (values > cross_median)
               & (values > same_max))
    out = cp.where(suspect, cp.where(cp.isfinite(same_median), same_median, values),
                   values)
    return {"out": out, "same_median": same_median, "same_mad": same_mad,
            "class_floor": class_floor, "cross_median": cross_median,
            "same_max": same_max, "suspect": suspect}


def mosaic_intermediates(cp, mosaics, warm_fraction=0.0, fixed=False):
    """Re-run _cosmetic_mosaic_batch_device step-by-step (verbatim from
    registration_gpu.py:268-371) keeping intermediates.  ``fixed=True``
    applies the proposed reshape-order correction (card 42 §2)."""
    from astrostack.gpu.registration_gpu import _network_nanmedian, _SORT8, _SORT4
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis

    sigma = 8.0
    batch, height, width = mosaics.shape
    finite = cp.isfinite(mosaics)
    centre = cp.where(finite, mosaics, cp.nan)
    padded = cp.pad(centre, ((0, 0), (2, 2), (2, 2)), mode="constant",
                    constant_values=cp.nan)
    neighbours = [padded[:, 2 + dy:2 + dy + height, 2 + dx:2 + dx + width]
                  for dy, dx in ((-2, -2), (-2, 0), (-2, 2),
                                 (0, -2), (0, 2),
                                 (2, -2), (2, 0), (2, 2))]
    same_median = _network_nanmedian(cp, neighbours, _SORT8)
    same_mad = _network_nanmedian(cp, [cp.abs(n - same_median) for n in neighbours],
                                  _SORT8)
    classes = cp.stack([centre[:, 0::2, 0::2], centre[:, 0::2, 1::2],
                        centre[:, 1::2, 0::2], centre[:, 1::2, 1::2]]
                       ).reshape(4 * batch, -1)
    class_median = _gpu_nanmedian_lastaxis(classes)
    class_mad = _gpu_nanmedian_lastaxis(cp.abs(classes - class_median[:, None])) * 1.4826
    if fixed:
        # (4, B, ...) flatten order is class-major, frame-minor:
        # reshape(batch, 4) re-reads it frame-major -> cross-frame scramble.
        class_mads = cp.nan_to_num(class_mad.reshape(4, batch).T,
                                   nan=cp.float32(0.0))
    else:
        class_mads = cp.nan_to_num(class_mad.reshape(batch, 4),
                                   nan=cp.float32(0.0))
    row_grid = cp.arange(height)[:, None] % 2
    col_grid = cp.arange(width)[None, :] % 2
    class_floor = class_mads[:, row_grid * 2 + col_grid]
    same_mad = cp.where(cp.isfinite(same_mad), same_mad * 1.4826, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)
    cross = [padded[:, 1:1 + height, 2:2 + width], padded[:, 3:3 + height, 2:2 + width],
             padded[:, 2:2 + height, 1:1 + width], padded[:, 2:2 + height, 3:3 + width]]
    cross_median = _network_nanmedian(cp, cross, _SORT4)
    scale = cp.maximum(same_mad, cp.float32(1e-6))
    maxes = [cp.where(cp.isfinite(n), n, -cp.inf) for n in neighbours]
    same_max = maxes[0]
    for n in maxes[1:]:
        same_max = cp.maximum(same_max, n)
    suspect = (finite & cp.isfinite(same_median) & cp.isfinite(cross_median)
               & (cp.abs(centre - same_median) > sigma * scale)
               & (cp.abs(centre - cross_median) > sigma * scale)
               & (centre > same_median) & (centre > cross_median)
               & (centre > same_max))
    out = cp.where(suspect, cp.where(cp.isfinite(same_median), same_median, centre),
                   centre).astype(cp.float32, copy=False)
    return {"out": out, "same_median": same_median, "same_mad": same_mad,
            "class_floor": class_floor, "cross_median": cross_median,
            "same_max": same_max, "suspect": suspect}


def main() -> int:
    from astrostack.backends import CudaBackend

    CudaBackend()  # lifts the 512 MiB import-time pool cap, as in production
    cp = get_cupy()
    frames = sorted(CANARY.glob("*.fit*"))[:3]
    mosaics = np.stack([_read_image(p, (2160, 3840)) for p in frames],
                       axis=0).astype(np.float32)
    values = cp.asarray(mosaics, dtype=cp.float32)
    a = prep_intermediates(cp, values)
    b = mosaic_intermediates(cp, values)
    f = mosaic_intermediates(cp, values, fixed=True)
    cp.cuda.Device().synchronize()

    print("=== FIXED reshape variant vs prep segment ===")
    for name in ("class_floor", "suspect", "out"):
        x = cp.asnumpy(a[name])
        z = cp.asnumpy(f[name])
        if x.dtype == bool:
            print(f"  {name}: bool-diff {int((x != z).sum())}")
        else:
            both = np.isnan(x) & np.isnan(z)
            print(f"  {name}: value-diff {int(((x != z) & ~both).sum())} "
                  f"nan-diff {int((np.isnan(x) != np.isnan(z)).sum())}")
    print("=== UNFIXED (current repo state) vs prep segment ===")
    for name in ("same_median", "same_mad", "class_floor", "cross_median",
                 "same_max", "suspect", "out"):
        x = cp.asnumpy(a[name])
        y = cp.asnumpy(b[name])
        if x.dtype == bool:
            n = int((x != y).sum())
            print(f"{name:14s} bool-diff: {n}")
        else:
            both_nan = np.isnan(x) & np.isnan(y)
            d = (x != y) & ~both_nan
            n = int(d.sum())
            print(f"{name:14s} value-diff: {n}  nan-pattern-diff: "
                  f"{int((np.isnan(x) != np.isnan(y)).sum())}")
            if n and name != "out":
                dims = d.ndim
                loc = np.argwhere(d)[0]
                if dims == 4:
                    _, fr, yy, xx = loc
                else:
                    fr, yy, xx = loc
                print(f"   first at frame {fr} y={yy} x={xx}: "
                      f"prep={x[tuple(loc)]!r} mosaic={y[tuple(loc)]!r}")
    # suspect decision diffs and out diffs -> positions
    sp = cp.asnumpy(a["suspect"]) != cp.asnumpy(b["suspect"])
    out_d = (cp.asnumpy(a["out"]) != cp.asnumpy(b["out"])) & ~(
        np.isnan(cp.asnumpy(a["out"])) & np.isnan(cp.asnumpy(b["out"])))
    print("suspect decision diffs:", int(sp.sum()),
          "out value diffs:", int(out_d.sum()))
    for fr, yy, xx in np.argwhere(out_d)[:5]:
        print(f"  out-diff frame {fr} (y={yy},x={xx}): prep="
              f"{cp.asnumpy(a['out'])[fr, yy, xx]!r} "
              f"mosaic={cp.asnumpy(b['out'])[fr, yy, xx]!r} "
              f"raw={mosaics[fr, yy, xx]!r} "
              f"suspect prep={cp.asnumpy(a['suspect'])[fr, yy, xx]} "
              f"mosaic={cp.asnumpy(b['suspect'])[fr, yy, xx]}")

    # --- class-row multiset + median head-to-head (frame 0, class (0,0)) ---
    print("mosaic inf count:", int(np.isinf(mosaics).sum()),
          "nan count:", int(np.isnan(mosaics).sum()))
    raw_row = values[0, 0::2, 0::2].reshape(-1).get()
    msk_row = cp.where(cp.isfinite(values[0, 0::2, 0::2]),
                       values[0, 0::2, 0::2], cp.nan).reshape(-1).get()
    print("class row multisets equal:",
          bool(np.array_equal(raw_row, msk_row, equal_nan=True)))
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis
    for label, row in (("raw", raw_row), ("masked", msk_row)):
        rowd = cp.asarray(np.ascontiguousarray(row).reshape(1, -1))
        m_cp = cp.nanmedian(rowd, axis=1)
        m_last = _gpu_nanmedian_lastaxis(rowd)
        dev_cp = float(cp.nanmedian(cp.abs(rowd - m_cp[:, None]), axis=1)[0])
        dev_last = float(_gpu_nanmedian_lastaxis(
            cp.abs(rowd - m_last[:, None]))[0])
        print(f"  {label}: median cp={float(m_cp[0])!r} last={float(m_last[0])!r}"
              f"  mad cp={dev_cp!r} last={dev_last!r}")

    # --- micro-dump: one same_mad-differing pixel, all three median routes ---
    x_mad = cp.asnumpy(a["same_mad"])
    y_mad = cp.asnumpy(b["same_mad"])
    d_mad = (x_mad != y_mad) & ~(np.isnan(x_mad) & np.isnan(y_mad))
    if d_mad.any():
        loc = tuple(np.argwhere(d_mad)[0])
        fr, yy, xx = loc if x_mad.ndim == 3 else loc[1:]
        offsets = ((-2, -2), (-2, 0), (-2, 2), (0, -2),
                   (0, 2), (2, -2), (2, 0), (2, 2))
        nb = np.array([
            mosaics[fr, min(max(yy + dy, 0), mosaics.shape[1] - 1),
                    min(max(xx + dx, 0), mosaics.shape[2] - 1)]
            if 0 <= yy + dy < mosaics.shape[1] and 0 <= xx + dx < mosaics.shape[2]
            else np.nan
            for dy, dx in offsets
        ], dtype=np.float32)
        med = cp.asnumpy(a["same_median"])[fr, yy, xx]
        devs = np.abs(nb - med)
        # route 1: cp.nanmedian over the (8,) stack (what the prep path does)
        cp_med = float(cp.nanmedian(cp.asarray(devs), axis=0))
        # route 2: numpy sentinel sort
        w = np.where(np.isfinite(devs), devs, np.inf)
        w.sort()
        c = int(np.isfinite(devs).sum())
        np_med = 0.5 * (w[max((c - 1) // 2, 0)] + w[c // 2])
        # route 3: python sorting network on the same 8 values
        work = [float(v) if np.isfinite(v) else float("inf") for v in devs]
        for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2),
                     (4, 5), (6, 7), (4, 6), (5, 7), (5, 6),
                     (0, 4), (2, 6), (2, 4), (1, 5), (3, 7), (3, 5),
                     (1, 2), (3, 4), (5, 6)):
            lo, hi = min(work[i], work[j]), max(work[i], work[j])
            work[i], work[j] = lo, hi
        net_med = 0.5 * (work[max((c - 1) // 2, 0)] + work[c // 2])
        print(f"\nmicro-dump frame {fr} (y={yy},x={xx}): same_median={med!r}")
        print("  neighbours:", [f"{v!r}" for v in nb])
        print("  deviations:", [f"{v!r}" for v in devs])
        print(f"  cp.nanmedian={cp_med!r} numpy_sort={np_med!r} "
              f"py_network={net_med!r}")
        print(f"  prep_same_mad={x_mad[fr, yy, xx]!r} "
              f"mosaic_same_mad={y_mad[fr, yy, xx]!r}")

    # --- per-class mad/median, prep-route vs mosaic-route ---
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis as _gnml
    centre = cp.where(cp.isfinite(values), values, cp.nan)
    print("per-class (prep-route vs mosaic-route):")
    for fr in range(mosaics.shape[0]):
        cells = []
        for r in (0, 1):
            for c in (0, 1):
                row_p = values[fr, r::2, c::2].reshape(1, -1)
                med_p = cp.nanmedian(row_p, axis=1)
                mad_p = cp.nanmedian(
                    cp.abs(row_p - med_p[:, None]), axis=1) * 1.4826
                cells.append((float(med_p[0]), float(mad_p[0])))
        classes = cp.stack([centre[fr, 0::2, 0::2], centre[fr, 0::2, 1::2],
                            centre[fr, 1::2, 0::2], centre[fr, 1::2, 1::2]]
                           ).reshape(4, -1)
        med_m = _gnml(classes)
        mad_m = _gnml(cp.abs(classes - med_m[:, None])) * 1.4826
        mm = [float(v) for v in med_m]
        dm = [float(v) for v in mad_m]
        for k, (mp, dp) in enumerate(cells):
            flag = "" if (mp, dp) == (mm[k], dm[k]) else "  <-- DIFF"
            print(f"  frame {fr} class {k}: prep med={mp!r} mad={dp!r} | "
                  f"mosaic med={mm[k]!r} mad={dm[k]!r}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
