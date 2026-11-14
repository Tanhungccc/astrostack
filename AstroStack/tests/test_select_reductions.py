"""The CUB-free reductions: same answers as CuPy, to floating-point tolerance.

Unlike the radix-select median (bit-identical by construction), these replace
*reductions*, where the summation order is CuPy's business.  The contract is
therefore numerical, not bitwise:

* ``sum_lastaxis_device``   ~ ``cp.sum(axis=1)``       (float64 accumulation)
* ``sum_and_sq_lastaxis_device`` ~ mean/std            (same moments, one pass)
* ``argmax_lastaxis_device`` == ``cp.argmax(axis=1)``  (exact; ties -> lowest)

They exist because the first CUB reduce in a process builds device code for
2.2-2.6 s (P7 probe 2026-11-12), and the phase prep hits several of them.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def test_sum_matches_cupy_sum():
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.gpu.select_kernels import sum_lastaxis_device

    rng = np.random.default_rng(11)
    data = rng.normal(1e3, 50.0, (6, 5000)).astype(np.float32)
    dev = cp.asarray(data)
    ref = cp.asnumpy(cp.sum(dev, axis=1))
    got = cp.asnumpy(sum_lastaxis_device(cp, dev))
    assert got.shape == ref.shape
    assert np.allclose(got, ref, rtol=1e-6, atol=1e-3)


def test_one_pass_moments_match_cupy_mean_and_std():
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.gpu.select_kernels import sum_and_sq_lastaxis_device

    rng = np.random.default_rng(12)
    data = rng.normal(2.5e-2, 3e-3, (5, 8192)).astype(np.float32)
    dev = cp.asarray(data)
    total, sq = sum_and_sq_lastaxis_device(cp, dev)
    n = float(data.shape[1])
    mean = total / n
    spread = np.sqrt(np.maximum(sq / n - mean**2, 0.0))

    assert np.allclose(mean, cp.asnumpy(cp.mean(dev, axis=1)), rtol=1e-9)
    assert np.allclose(
        spread, cp.asnumpy(cp.std(dev, axis=1)), rtol=1e-4, atol=1e-9
    )


@pytest.mark.parametrize("case", ["random", "ties", "all-equal", "negatives"])
def test_argmax_matches_cupy_including_ties(case):
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.gpu.select_kernels import argmax_lastaxis_device

    rng = np.random.default_rng(13)
    if case == "random":
        data = rng.normal(0.0, 1.0, (5, 4096)).astype(np.float32)
    elif case == "ties":
        data = np.zeros((4, 1000), dtype=np.float32)
        data[:, 700] = 5.0
        data[:, 300] = 5.0  # equal maximum, earlier index must win
    elif case == "all-equal":
        data = np.full((3, 512), 2.0, dtype=np.float32)
    else:
        data = rng.normal(-100.0, 5.0, (4, 2048)).astype(np.float32)

    dev = cp.asarray(data)
    ref = cp.asnumpy(cp.argmax(dev, axis=1)).astype(np.int64)
    got = cp.asnumpy(argmax_lastaxis_device(cp, dev)).astype(np.int64)
    assert np.array_equal(got, ref), (got, ref)


def test_reductions_reject_non_2d():
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.errors import StackError
    from astrostack.gpu.select_kernels import (
        argmax_lastaxis_device,
        sum_and_sq_lastaxis_device,
        sum_lastaxis_device,
    )

    cube = cp.zeros((2, 2, 2), dtype=cp.float32)
    for fn in (sum_lastaxis_device, sum_and_sq_lastaxis_device, argmax_lastaxis_device):
        with pytest.raises(StackError, match="2-D"):
            fn(cp, cube)
