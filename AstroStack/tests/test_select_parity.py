"""Radix select vs the sorted median it replaced: bit-for-bit, both null modes.

Why this file exists: ``ndarray.sort`` and ``cp.nanmedian`` are CUB-backed and
build device code at run time on **every** process (3.4 s for one (8, 2073600)
sort).  The fused stack now takes its order statistics from
``gpu/select_kernels.py`` instead, which is O(N) and CUB-free.  "Faster" is
only admissible if the numbers did not move, so the sorted formulation is kept
in production as ``_gpu_nanmedian_lastaxis_sorted`` purely as this oracle.

The GPU tests skip when CuPy/CUDA is unavailable, the same pattern as
``tests/test_gpu_drizzle_wsc.py``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from astrostack.cosmetic import (
    _gpu_nanmedian_lastaxis,
    _gpu_nanmedian_lastaxis_sorted,
)


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _bits(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a.view(np.uint32)


def _assert_bit_identical(ref, got) -> None:
    ref = np.asarray(ref, dtype=np.float32)
    got = np.asarray(got, dtype=np.float32)
    assert ref.shape == got.shape
    ref_nan, got_nan = np.isnan(ref), np.isnan(got)
    assert np.array_equal(ref_nan, got_nan), "NaN pattern differs"
    assert np.array_equal(_bits(ref)[~ref_nan], _bits(got)[~got_nan])


@pytest.mark.parametrize(
    "name,rows",
    [
        ("gaussian", (8, 4096)),
        ("odd-count", (3, 4095)),
        ("even-count", (3, 4096)),
        ("negatives", (4, 1024)),
        ("tiny-magnitudes", (2, 999)),
        ("integer-adu", (4, 8192)),
        ("ties", (2, 1000)),
    ],
)
def test_radix_select_matches_sorted_median(name, rows):
    _cuda_usable_or_skip()
    import cupy as cp

    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    n_rows, n_cols = rows
    if name == "negatives":
        data = rng.normal(-500.0, 50.0, rows).astype(np.float32)
    elif name == "tiny-magnitudes":
        data = rng.normal(0.0, 1e-30, rows).astype(np.float32)
    elif name == "integer-adu":
        data = rng.integers(0, 65536, rows).astype(np.float32)
    elif name == "ties":
        data = np.zeros(rows, dtype=np.float32)
        data[:, ::2] = 3.25
    else:
        data = rng.normal(100.0, 10.0, rows).astype(np.float32)

    dev = cp.asarray(data)
    _assert_bit_identical(
        cp.asnumpy(_gpu_nanmedian_lastaxis_sorted(dev)),
        cp.asnumpy(_gpu_nanmedian_lastaxis(dev)),
    )


def test_radix_select_handles_nan_inf_and_empty_rows():
    _cuda_usable_or_skip()
    import cupy as cp

    rng = np.random.default_rng(20261112)
    data = rng.normal(100.0, 10.0, (5, 2048)).astype(np.float32)
    data[0, :100] = np.nan
    data[1, :] = np.nan  # no finite value -> NaN out
    data[2, 0] = np.inf
    data[2, 1] = -np.inf
    data[3, :] = 7.5  # constant row
    dev = cp.asarray(data)
    _assert_bit_identical(
        cp.asnumpy(_gpu_nanmedian_lastaxis_sorted(dev)),
        cp.asnumpy(_gpu_nanmedian_lastaxis(dev)),
    )


@pytest.mark.parametrize("case", ["plain", "with-nan", "with-inf", "odd"])
def test_nan_only_mode_matches_cupy_nanmedian(case):
    """The phase prep wants ``nanmedian`` semantics: +-Inf stay real values."""
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.gpu.select_kernels import median_lastaxis_device

    rng = np.random.default_rng(7)
    base = rng.normal(50.0, 5.0, 4096).astype(np.float32)
    if case == "with-nan":
        base[::7] = np.nan
    elif case == "with-inf":
        base[:5] = np.inf
        base[5:10] = -np.inf
    elif case == "odd":
        base = base[:4095]
    dev = cp.asarray(base)
    ref = float(cp.asnumpy(cp.nanmedian(dev)))
    got = float(
        cp.asnumpy(median_lastaxis_device(cp, dev.reshape(1, -1), nan_only=True))[0]
    )
    assert np.float32(ref).view(np.uint32) == np.float32(got).view(np.uint32)


def test_select_rejects_non_2d():
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.errors import StackError
    from astrostack.gpu.select_kernels import median_lastaxis_device

    with pytest.raises(StackError, match="expects 2-D"):
        median_lastaxis_device(cp, cp.zeros((2, 2, 2), dtype=cp.float32))
