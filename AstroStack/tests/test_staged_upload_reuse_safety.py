"""Card 75 root cause — the pinned-staging pool must not overwrite a
buffer whose DMA copy is still in flight.

`staged_upload` copies the host batch into a POOLED pinned buffer and
enqueues `device.set(staged)` — an ASYNC DMA.  The pool is keyed by byte
size, so the next same-size upload reuses the buffer and overwrites it
while the previous copy may still be queued behind other stream work
(the 31-thread producer's warp kernels).  Measured on the real GPU:
5/5 repros corrupted (0.5-67 M wrong px in the first upload's device
copy).  This is the cross-state master corruption (card 75 s8: 2 of 22
streaming runs, ~160-row windows, buffered path immune because it
uploads once per band).

The stub below SIMULATES DMA semantics faithfully: a copy reads the
pinned buffer at FLUSH time, so overwriting the buffer before the copy
executes tears the upload — deterministically, on CPU, no GPU needed
(S23: device-twin contracts gate production output, so their pins must
run without a device).
"""
from __future__ import annotations

import numpy as np

from astrostack.gpu.staging import staged_upload

F32 = np.dtype("float32")


class _FakeEvent:
    def __init__(self, stream, disable_timing=True):
        self._stream = stream
        self._mark = None

    def record(self):
        # mark the point in the pending queue AFTER the last enqueued copy
        self._mark = len(self._stream.pending)

    def synchronize(self):
        self._stream.flush_up_to(self._mark if self._mark is not None
                                 else len(self._stream.pending))


class _FakeStream:
    """Deferred copies: each `set()` enqueues a lambda that reads the
    pinned buffer AT EXECUTION TIME (what a DMA does)."""

    def __init__(self):
        self.pending = []

    def enqueue_copy(self, device_array, pinned_view):
        self.pending.append(lambda: np.copyto(device_array._data,
                                              np.asarray(pinned_view)))

    def flush_up_to(self, n=None):
        n = len(self.pending) if n is None else min(n, len(self.pending))
        for _ in range(n):
            self.pending.pop(0)()

    def flush_all(self):
        while self.pending:
            self.pending.pop(0)()


class _FakeDeviceArray:
    def __init__(self, shape, dtype):
        self._data = np.zeros(shape, dtype=dtype)
        self.dtype = np.dtype(dtype)
        self.shape = shape

    def set(self, staged):
        _STREAM.enqueue_copy(self, staged)


def _FakePinnedBuffer(nbytes):
    # a writable buffer object, like cupy's pinned memory pointer
    return np.zeros(nbytes, dtype=np.uint8)


class _FakeCuda:
    class _EventCls:
        def __new__(cls, disable_timing=True):
            return _FakeEvent(_STREAM, disable_timing)

    Event = _EventCls

    @staticmethod
    def alloc_pinned_memory(nbytes):
        return _FakePinnedBuffer(nbytes)


class _FakeCp:
    ndarray = _FakeDeviceArray  # numpy hosts are NOT instances -> host branch
    float32 = F32
    cuda = _FakeCuda()

    @staticmethod
    def empty(shape, dtype):
        return _FakeDeviceArray(shape, dtype)


_STREAM = _FakeStream()


def _reset():
    _STREAM.pending.clear()
    from astrostack.gpu import staging
    staging._pool.clear()


def _asnumpy(device_array):
    return device_array._data.copy()


def test_pinned_buffer_reuse_waits_for_the_inflight_dma():
    _reset()
    a = np.full((4096,), 1.0, dtype=F32)
    b = np.full((4096,), 2.0, dtype=F32)
    da = staged_upload(_FakeCp, a)   # enqueues an async copy of `a`
    db = staged_upload(_FakeCp, b)   # SAME size -> SAME pool buffer
    _STREAM.flush_all()              # the queued DMAs execute now
    assert np.array_equal(_asnumpy(da), a), (
        "the first upload's DMA read a REUSED buffer - torn upload")
    assert np.array_equal(_asnumpy(db), b)


def test_the_stub_reproduces_the_race_it_pins():
    """Without the wait, the stub shows the corruption (test above must
    not pass for the wrong reason)."""
    _reset()
    from astrostack.gpu import staging

    a = np.full((4096,), 1.0, dtype=F32)
    b = np.full((4096,), 2.0, dtype=F32)
    # simulate the unfixed behaviour: upload twice with a manual overwrite
    # and no wait in between
    buffer = staging._pinned_buffer_for(a.nbytes, _FakeCp)
    pinned = np.frombuffer(_pinned_view(buffer), dtype=F32, count=a.size)
    pinned[...] = a
    dev_a = _FakeCp.empty(a.shape, F32)
    dev_a.set(pinned)          # async copy of `a`
    pinned[...] = b            # overwrite BEFORE the copy executes (the race)
    dev_b = _FakeCp.empty(b.shape, F32)
    dev_b.set(pinned)
    _STREAM.flush_all()
    assert not np.array_equal(_asnumpy(dev_a), a), (
        "the stub must demonstrate the race when no wait is performed")


def _pinned_view(entry):
    buf = getattr(entry, "buffer", entry)
    return memoryview(buf)


def test_reuse_after_flush_is_correct_and_needs_no_wait():
    _reset()
    a = np.full((4096,), 3.0, dtype=F32)
    b = np.full((4096,), 4.0, dtype=F32)
    da = staged_upload(_FakeCp, a)
    _STREAM.flush_all()          # caller-level sync: the copy has executed
    db = staged_upload(_FakeCp, b)
    _STREAM.flush_all()
    assert np.array_equal(_asnumpy(da), a)
    assert np.array_equal(_asnumpy(db), b)
