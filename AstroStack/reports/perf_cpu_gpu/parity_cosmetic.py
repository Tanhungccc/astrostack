"""PARITY proof for the Numba axis-0 nanmedian kernel (Phase 1).

End-to-end and kernel-level comparison of the NEW cosmetic median path vs
the OLD numpy sort-based path, on the real 5-frame set plus synthetic edge
cases.  CPU only (cupy blocked; GPU entry points fail fast).

Checks (all must be EXACT bit equality, no tolerances):
  1. ``fast_nanmedian_axis0`` vs old ``_nanmedian_axis0`` on the real
     neighbour stacks (8,2160,2160) and (4,2160,2160) from frame 0.
  2. kernel-level synthetic stacks: random with NaNs, all-NaN columns,
     single-finite columns, +/-inf, one-element K.
  3. full ``cosmetic_correction`` (sigma=8, warm=0) on all 5 real frames:
     corrected array AND mask bit-identical old vs new.

Exit code 0 = all parity checks pass.  Run from repo root:
    py -3.13 reports/perf_cpu_gpu/parity_cosmetic.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
SRC = REPO / "src"
FRAMES_DIR = REPO / "reports" / "acceptance_825" / "frames50"
SHAPE = (2160, 3840)

os.environ["ASTROSTACK_GPU"] = "0"
os.environ.pop("OPENBLAS_NUM_THREADS", None)

import importlib.abc


class _BlockCuPy(importlib.abc.MetaPathFinder):
    _blocked = ("cupy", "cupyx")

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in self._blocked:
            raise ModuleNotFoundError(
                f"{fullname} blocked: CPU-only probe", name=fullname
            )
        return None


sys.meta_path.insert(0, _BlockCuPy())
sys.path.insert(0, str(SRC))

import numpy as np

import astrostack.cosmetic as _cosmetic
from astrostack.algorithms.fast_kernels import fast_nanmedian_axis0


def _no_gpu(*_a, **_k):
    raise RuntimeError("GPU disabled for CPU-only probe")


_cosmetic._cosmetic_gpu = _no_gpu
_cosmetic._gpu_nanmedian_axis0 = lambda *a, **k: None

from astrostack.cfa import convert_pattern_to_grbg
from astrostack.cosmetic import cosmetic_correction
from astrostack.fits_stack import _bayer_pattern, _read_image


def _ref_nanmedian_axis0(stack: np.ndarray) -> np.ndarray:
    """EXACT pre-Phase-1 implementation (sort + +inf placeholder)."""
    finite = np.isfinite(stack)
    work = np.where(finite, stack, np.inf).astype(np.float32, copy=False)
    work.sort(axis=0)
    counts = finite.sum(axis=0)
    idx_lo = np.maximum((counts - 1) // 2, 0)[None].astype(np.intp)
    idx_hi = (counts // 2)[None].astype(np.intp)
    lo = np.take_along_axis(work, idx_lo, axis=0)[0]
    hi = np.take_along_axis(work, idx_hi, axis=0)[0]
    out = 0.5 * (lo + hi)
    return np.where(counts > 0, out, np.nan).astype(np.float32)


def _assert_exact(name: str, a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise AssertionError(f"{name}: shape {a.shape} != {b.shape}")
    if not np.array_equal(a, b, equal_nan=True):
        n_diff = int(np.count_nonzero(~(
            (a == b) | (np.isnan(a) & np.isnan(b))
        )))
        bad = np.argwhere(~((a == b) | (np.isnan(a) & np.isnan(b))))[:5]
        raise AssertionError(
            f"{name}: {n_diff} differing elements, e.g. {bad.tolist()} "
            f"(a={a[tuple(bad[0])] if len(bad) else None}, "
            f"b={b[tuple(bad[0])] if len(bad) else None})"
        )
    print(f"  PASS {name}")


def main() -> int:
    paths = sorted(FRAMES_DIR.glob("*.fit"))[:5]
    cfa_patterns = {p: _bayer_pattern(p, None) for p in paths}

    # ---- kernel-level: real neighbour stacks from frame 0 ----------------
    mosaic = convert_pattern_to_grbg(
        _read_image(paths[0], SHAPE), cfa_patterns[paths[0]]
    )
    padded = np.pad(np.where(np.isfinite(mosaic), mosaic, np.nan), 2,
                    mode="constant", constant_values=np.nan)
    neigh8 = np.stack(
        [padded[2 + dy: 2 + dy + 2160, 2 + dx: 2 + dx + 2160]
         for dy, dx in ((-2, -2), (-2, 0), (-2, 2), (0, -2),
                        (0, 2), (2, -2), (2, 0), (2, 2))],
        axis=0,
    )  # (8, 2160, 2160) float32, NaN border
    neigh4 = np.stack(
        [padded[1: 2161, 2: 2162], padded[3: 2163, 2: 2162],
         padded[2: 2162, 1: 2161], padded[2: 2162, 3: 2163]],
        axis=0,
    )
    _assert_exact(
        "real (8,H,W) kernel vs old",
        fast_nanmedian_axis0(neigh8),
        _ref_nanmedian_axis0(neigh8),
    )
    _assert_exact(
        "real (4,H,W) kernel vs old",
        fast_nanmedian_axis0(neigh4),
        _ref_nanmedian_axis0(neigh4),
    )

    # ---- kernel-level: synthetic edge cases ------------------------------
    rng = np.random.default_rng(20261106)
    H, W = 2160, 2160
    for K in (2, 4, 8, 16):
        st = rng.normal(100, 20, (K, H, W)).astype(np.float32)
        # sprinkle NaN at borders and random sites
        st[:, :2, :] = np.nan
        st[:, :, :2] = np.nan
        st[rng.integers(0, K, 4000), rng.integers(0, H, 4000),
           rng.integers(0, W, 4000)] = np.nan
        st[rng.integers(0, K, 8), 0, 0] = np.nan  # full-NaN column
        st[0, 1, 1] = 5.0  # single-finite column
        st[min(1, K - 1), 1, 1] = np.inf
        st[min(2, K - 1), 1, 1] = -np.inf
        _assert_exact(
            f"synthetic K={K} kernel vs old",
            fast_nanmedian_axis0(st),
            _ref_nanmedian_axis0(st),
        )

    # ---- end-to-end cosmetic on the 5 real frames ------------------------
    old_impl = _cosmetic._nanmedian_axis0
    try:
        _cosmetic._nanmedian_axis0 = _ref_nanmedian_axis0
        old_results = []
        for p in paths:
            m = convert_pattern_to_grbg(_read_image(p, SHAPE), cfa_patterns[p])
            fixed, mask = cosmetic_correction(m, sigma=8.0, warm_fraction=0.0)
            old_results.append((fixed, mask))
        _cosmetic._nanmedian_axis0 = old_impl
        new_results = []
        for p in paths:
            m = convert_pattern_to_grbg(_read_image(p, SHAPE), cfa_patterns[p])
            fixed, mask = cosmetic_correction(m, sigma=8.0, warm_fraction=0.0)
            new_results.append((fixed, mask))
    finally:
        _cosmetic._nanmedian_axis0 = old_impl

    for i, (old, new) in enumerate(zip(old_results, new_results)):
        _assert_exact(f"frame {i} corrected array", old[0], new[0])
        _assert_exact(f"frame {i} mask", old[1], new[1])
        print(f"    frame {i}: {int(new[1].sum())} repaired pixels")

    print("ALL PARITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
