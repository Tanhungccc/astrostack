"""Card 75: batch partitioning must not change pixels.

The CUDA batched accumulators used ``cp.sum(..., axis=0)`` over the batch
axis: the float64 summation GROUPING followed the batch partition, and
the partition follows free VRAM (`recommended_batch_size` docstring says
so).  Measured consequence (card 74 s4): runs separated by hours differ
50676 px of 24.9 M (0.2 %), max 99.76 ADU — sigma-clip's clip windows
feed on the previous pass's moments, so last-decimal grouping changes
flip borderline rejections.

Contract pinned here: for any partition of the same frame sequence the
accumulated result is ELEMENTWISE EQUAL, and the batch API equals the
per-frame API.  CPU-runnable via a numpy-backed shim (S23: a device twin
whose contract gates production output needs a CPU-runnable pin).
"""
from __future__ import annotations

import numpy as np

from astrostack.backends import CudaBackend


class _CpShim:
    """numpy standing in for cupy: same ops, no device."""

    float32 = np.float32
    float64 = np.float64
    uint32 = np.uint32
    ndarray = np.ndarray

    def __getattr__(self, name):
        return getattr(np, name)

    asnumpy = staticmethod(np.asarray)


class _ShimBackend:
    def __init__(self):
        self._cp = _CpShim()

    finish_moments_device = CudaBackend.finish_moments_device

    def _clamp_nonnegative(self, array):
        if array is not None:
            np.maximum(array, 0.0, out=array)


def _frames(n=8, h=9, w=7, seed=5):
    rng = np.random.default_rng(seed)
    f = (1000.0 + rng.normal(0.0, 30.0, (n, h, w))).astype(np.float32)
    f[1, 2, 3] = np.nan
    f[4, 5, 6] = 5000.0   # an outlier the clip must see identically
    f[6, 0, 0] = -2000.0
    return f


def _run_frame_batch(batches):
    b = _ShimBackend()
    acc = CudaBackend.create_accumulator(b, (9, 7))
    for batch in batches:
        CudaBackend.add_frame_batch(b, acc, batch)
    return acc


def _run_moment_batch(batches, *, center=None, spread=None):
    b = _ShimBackend()
    acc = CudaBackend.create_moment_accumulator(b, (9, 7))
    for batch in batches:
        CudaBackend.add_moment_batch(
            b, acc, batch, center=center, spread=spread,
            sigma_low=3.0, sigma_high=3.0,
        )
    return CudaBackend.finish_moments(b, acc)


def _assert_acc_equal(a, b):
    for x, y in zip(a, b):
        assert np.array_equal(x, y, equal_nan=True), (
            f"partition changed the accumulator: max |delta| = "
            f"{np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))}")


def test_frame_batch_is_partition_invariant():
    frames = _frames()
    whole = _run_frame_batch([frames])
    split3 = _run_frame_batch([frames[:3], frames[3:6], frames[6:]])
    split1 = _run_frame_batch([frames[i:i + 1] for i in range(len(frames))])
    _assert_acc_equal(whole, split3)
    _assert_acc_equal(whole, split1)


def test_moment_batch_is_partition_invariant():
    frames = _frames()
    whole = _run_moment_batch([frames])
    split3 = _run_moment_batch([frames[:3], frames[3:6], frames[6:]])
    split1 = _run_moment_batch([frames[i:i + 1] for i in range(len(frames))])
    for a, b in ((whole, split3), (whole, split1)):
        for x, y in zip(a, b):
            assert np.array_equal(x, y, equal_nan=True), (
                "moment partition changed the result")


def test_moment_batch_with_clip_bounds_is_partition_invariant():
    frames = _frames()
    center = np.full((9, 7), 1000.0, dtype=np.float32)
    spread = np.full((9, 7), 30.0, dtype=np.float32)
    whole = _run_moment_batch([frames], center=center, spread=spread)
    split = _run_moment_batch([frames[:2], frames[2:5], frames[5:]],
                              center=center, spread=spread)
    for x, y in zip(whole, split):
        assert np.array_equal(x, y, equal_nan=True)


def test_batch_api_equals_per_frame_api():
    """The batch methods must accumulate exactly what the per-frame
    methods accumulate — one protocol, not three."""
    frames = _frames()
    b = _ShimBackend()
    acc = CudaBackend.create_moment_accumulator(b, (9, 7))
    for f in frames:
        CudaBackend.add_moment_frame(
            b, acc, f, center=None, spread=None,
            sigma_low=3.0, sigma_high=3.0,
        )
    per_frame = CudaBackend.finish_moments(b, acc)
    batched = _run_moment_batch([frames])
    for x, y in zip(per_frame, batched):
        assert np.array_equal(x, y, equal_nan=True), (
            "add_moment_batch != add_moment_frame")
