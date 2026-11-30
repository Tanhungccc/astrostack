"""R1: pinned-staging upload pool for CudaBackend (measure-first refactor).

The pinned-memory bench (2026-11-13, RTX 5060):
    60×(2048,2560) fp32 — pageable ``cp.asarray`` 2.785 s vs
    pinned-staged ``set()`` 0.479 s → **5.8× on the H2D upload**, well
    above the ADR's ≥2× gate, so a staging pool is wired for the batch
    upload paths (``cp.asarray(host_batch, float32)`` call sites in
    :mod:`astrostack.backends`).

Design: a small module-level pool of pinned host buffers. Each
``_staged_upload`` call: (1) copy the host batch into the pinned buffer
(pageable↔pinned is a DMA copy), (2) ``array.set(staged)`` (device copy
through pinned memory, driver-async friendly). Pool keyed by exact byte
size; a miss allocates a new buffer and remembers it. Buffers are
process-lifetime — VRAM is untouched, this is host pinned RAM.

Bit-exactness: the copy is a plain float32 memcpy — the device array is
byte-identical to ``cp.asarray(host)``.

Reuse safety (card 75 root cause, 2026-11-19): ``device.set(staged)`` is
an ASYNC DMA, and the pool hands the SAME pinned buffer to the next
same-size upload.  Overwriting the buffer while the previous copy is
still queued behind other stream work tore the upload — measured 5/5
repros on the real GPU (0.5-67 M wrong px in the first upload's device
copy) and it was the cross-state master corruption (2 of 22 streaming
runs; the buffered combine path uploads once per band and was immune).
Each pool entry therefore carries a last-use CUDA event; a reuse
synchronises on it BEFORE overwriting the buffer.
"""

from __future__ import annotations

import threading
from typing import Any, Dict

import numpy as np

_MAX_STAGED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB pinned pool cap
_pool: Dict[int, Any] = {}
_pool_lock = threading.Lock()


class _StagedEntry:
    """One pinned buffer plus the event marking its last DMA completion."""

    __slots__ = ("buffer", "event")

    def __init__(self, buffer: Any, event: Any) -> None:
        self.buffer = buffer
        self.event = event


def _pinned_buffer_for(nbytes: int, cp: Any) -> _StagedEntry:
    """Return the pooled pinned entry for ``nbytes``, safe to overwrite."""
    with _pool_lock:
        entry = _pool.get(nbytes)
        if entry is None:
            if sum(_pool) + nbytes > _MAX_STAGED_BYTES:
                # Drop the whole pool rather than leak pinned memory: the
                # upload still works pageable (this is only a fast path).
                _pool.clear()
            entry = _StagedEntry(
                cp.cuda.alloc_pinned_memory(nbytes),
                cp.cuda.Event(disable_timing=True),
            )
            _pool[nbytes] = entry
        else:
            # The previous upload's DMA from this buffer must have COMPLETED
            # before we overwrite it (card 75): the copy is enqueued, not
            # executed — a busy stream (the threaded producer's warp kernels)
            # can still be holding it when this call wants the buffer back.
            entry.event.synchronize()
        return entry


def staged_upload(
    cp: Any,
    host: np.ndarray,
    *,
    dtype: Any | None = None,
    copy: bool = False,
) -> Any:
    """Upload a host batch through the pinned-staging pool.

    Semantics: byte-identical to ``cp.asarray(host, dtype=dtype)`` for
    float32 input (pinned copy is a memcpy). Returns a NEW device array
    (never the pool's pinned buffer itself).

    A *device* ``host`` is the semi-fused case -- the card-39 device twins
    (``CudaBackend.add_frame_batch_device`` / ``add_moment_batch_device`` /
    ``calibrate_batch_device``) delegate here because the accumulation body must
    stay bit-identical to the host path and only the H2D should disappear.  Such
    an array is returned after the same dtype cast, without any numpy contact:
    ``np.ascontiguousarray`` on a CuPy array raises ``TypeError: Implicit
    conversion to a NumPy array is not allowed. Please use .get()``, which is
    exactly what killed every tiled-GPU device-warp stack when this module
    landed (measured 2026-11-16, NGC 7293 LP frames, ``--engine tiled --register``;
    invisible to the suite because its only coverage,
    ``tests/test_fused_warp_parity.py``, skips itself while another process holds
    the GPU).
    """
    if isinstance(host, cp.ndarray):
        device = host if dtype is None or host.dtype == dtype else host.astype(dtype)
        return device.copy() if copy else device
    array = np.ascontiguousarray(host)
    if array.dtype == np.float64:
        # Preserve the historical float64→float32 narrowing semantics of
        # the asarray call sites instead of staging 2× the bytes.
        array = array.astype(np.float32)
    nbytes = array.nbytes
    entry = _pinned_buffer_for(nbytes, cp)
    staged = np.frombuffer(entry.buffer, dtype=array.dtype, count=array.size)
    staged = staged.reshape(array.shape)
    staged[...] = array
    device = cp.empty(array.shape, dtype=array.dtype)
    device.set(staged)
    entry.event.record()
    if dtype is not None and device.dtype != cp.dtype(dtype):
        # Cast on GPU (e.g. uint16 -> float32 after half-byte PCIe transfer);
        # astype() already returns a fresh device array.
        return device.astype(dtype)
    if copy:
        device = device.copy()
    return device
