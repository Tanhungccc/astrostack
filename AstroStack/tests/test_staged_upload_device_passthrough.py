"""S23 — ``staged_upload`` must never hand a device array to NumPy.

Regression pin, written to run **without a GPU on purpose**.  R1 (pinned-staging
upload pool, commit ``4a275d6``) routed the card-39 device twins
(``CudaBackend.add_frame_batch_device`` / ``add_moment_batch_device`` /
``calibrate_batch_device``) through ``np.ascontiguousarray``, and a CuPy array
refuses that::

    TypeError: Implicit conversion to a NumPy array is not allowed.
    Please use `.get()` to construct a NumPy array explicitly.

Every tiled-GPU device-warp stack died on it (measured 2026-11-16, NGC 7293 LP
frames, ``--engine tiled --register --registration-model translation``).  The
suite never saw the breakage because the only test covering those twins --
``tests/test_fused_warp_parity.py`` -- skips itself while any other process
holds the GPU (here: ``steam.exe``).  So the contract below is pinned against a
stub ``cp`` that needs no CUDA device and cannot be skipped by a busy GPU.

What is pinned is the *device* branch only; the pinned-pool host branch keeps
its byte-identity tests in ``tests/test_gpu_staging.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.gpu.staging import staged_upload

F32 = np.dtype("float32")
F64 = np.dtype("float64")


class DeviceArray:
    """The slice of ``cupy.ndarray`` that ``staged_upload`` touches."""

    def __init__(self, data, dtype=F32):
        self._data = np.asarray(data)
        self.dtype = np.dtype(dtype)
        self.shape = self._data.shape
        self.asts = 0
        self.copies = 0

    def __array__(self, dtype=None, copy=None):  # cupy's refusal, faithfully
        raise TypeError(
            "Implicit conversion to a NumPy array is not allowed. "
            "Please use `.get()` to construct a NumPy array explicitly."
        )

    def astype(self, dtype):
        self.asts += 1
        out = DeviceArray(self._data, dtype)
        out.asts = self.asts
        return out

    def copy(self):
        out = DeviceArray(self._data, self.dtype)
        out.copies = self.copies + 1
        return out


class FakeCp:
    ndarray = DeviceArray
    float32 = F32


def test_the_stub_reproduces_the_failure_it_pins():
    """Without this, the test below could pass for the wrong reason."""
    with pytest.raises(TypeError, match="Implicit conversion"):
        np.ascontiguousarray(DeviceArray(np.zeros((2, 4), np.float32)))


def test_device_array_is_returned_without_any_numpy_contact():
    arr = DeviceArray(np.zeros((2, 4), np.float32))
    assert staged_upload(FakeCp, arr, dtype=F32) is arr
    assert arr.asts == 0 and arr.copies == 0


def test_device_dtype_narrowing_mirrors_the_host_path():
    arr = DeviceArray(np.zeros((2, 4), np.float64), dtype=F64)
    out = staged_upload(FakeCp, arr, dtype=F32)
    assert out is not arr and out.dtype == F32 and arr.asts == 1


def test_device_copy_contract_holds_for_callers_that_mutate():
    """``calibrate_batch_device`` passes ``copy=True`` and then writes in place."""
    arr = DeviceArray(np.ones((2, 4), np.float32))
    out = staged_upload(FakeCp, arr, dtype=F32, copy=True)
    assert out is not arr and out.copies == 1


def test_no_dtype_requested_leaves_the_array_alone():
    arr = DeviceArray(np.zeros((2, 4), np.float32), dtype=F64)
    assert staged_upload(FakeCp, arr) is arr
