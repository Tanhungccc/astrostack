"""R1 — pinned-staging upload parity + pool behaviour (no GPU in CI).

Doctrine rule 8 (measure-first): the pinned-vs-pageable H2D bench was
measured BEFORE this module landed (see module docstring of
``astrostack.gpu.staging``). Here we pin the CONTRACT, not the wall
clock: byte-identical uploads, f64→f32 narrowing parity, NaN/Inf
preserved, non-contiguous input handled, and the pool's drop-and-
reallocate path when the 2 GiB cap would be exceeded.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.gpu.staging import (
    _MAX_STAGED_BYTES,
    _pool,
    staged_upload,
)

cp = pytest.importorskip("cupy")
cuda_ok = cp.cuda.runtime.getDeviceCount() > 0
pytestmark = pytest.mark.skipif(not cuda_ok, reason="no CUDA device")


def _free_all():
    cp.get_default_memory_pool().free_all_blocks()


def test_upload_is_byte_identical_for_float32():
    rng = np.random.default_rng(3)
    for shape in [(4, 512, 640), (3, 2048, 2560), (8, 300, 400)]:
        host = rng.normal(1000.0, 40.0, shape).astype(np.float32)
        cp.testing.assert_array_equal(cp.asarray(host), staged_upload(cp, host))
        _free_all()


def test_nan_inf_preserved():
    host = np.array([np.nan, np.inf, -np.inf, 5.0], dtype=np.float32)
    cp.testing.assert_array_equal(cp.asarray(host), staged_upload(cp, host))


def test_float64_narrowing_matches_asarray_dtype():
    rng = np.random.default_rng(9)
    host = rng.normal(1000.0, 40.0, (2, 100, 120))
    a = cp.asarray(host, dtype=cp.float32)
    b = staged_upload(cp, host, dtype=cp.float32)
    cp.testing.assert_array_equal(a, b)
    _free_all()


def test_non_contiguous_input_is_handled():
    rng = np.random.default_rng(11)
    base = rng.normal(1000.0, 40.0, (8, 200, 200)).astype(np.float32)
    host = base[:, ::2, ::2]  # non-contiguous view
    expected = cp.asarray(np.ascontiguousarray(host))
    got = staged_upload(cp, host)
    cp.testing.assert_array_equal(expected, got)
    _free_all()


def test_pool_drops_when_cap_would_be_exceeded(monkeypatch):
    import astrostack.gpu.staging as staging

    monkeypatch.setattr(staging, "_MAX_STAGED_BYTES", 1)
    _pool.clear()
    host = np.zeros((2, 16, 16), dtype=np.float32)
    staged_upload(cp, host)  # first alloc fills the pool
    assert len(_pool) == 1
    bigger = np.zeros((3, 32, 32), dtype=np.float32)
    staged_upload(cp, bigger)  # would exceed the 1-byte cap → pool reset
    assert len(_pool) == 1  # old entry dropped, only the new one remains
    _pool.clear()


def test_cap_is_sane():
    assert _MAX_STAGED_BYTES >= 256 * 1024 * 1024


def test_uint16_staged_upload_casts_to_float32_on_device():
    """Card 165 Tap 4: uint16 H2D transfer casts to float32 bit-exactly."""
    rng = np.random.default_rng(17)
    host_u16 = rng.integers(0, 65535, size=(4, 128, 128), dtype=np.uint16)
    expected = cp.asarray(host_u16, dtype=cp.float32)
    got = staged_upload(cp, host_u16, dtype=cp.float32, copy=True)
    assert got.dtype == cp.float32
    cp.testing.assert_array_equal(expected, got)
    _free_all()
