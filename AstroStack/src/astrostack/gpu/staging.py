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
"""

from __future__ import annotations

import threading
from typing import Any, Dict

import numpy as np

_MAX_STAGED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB pinned pool cap
_pool: Dict[int, Any] = {}
_pool_lock = threading.Lock()


def _pinned_buffer_for(nbytes: int, cp: Any) -> Any:
    """Return a pinned host buffer of exactly ``nbytes`` bytes (pool)."""
    with _pool_lock:
        buffer = _pool.get(nbytes)
        if buffer is None:
            if sum(_pool) + nbytes > _MAX_STAGED_BYTES:
                # Drop the whole pool rather than leak pinned memory: the
                # upload still works pageable (this is only a fast path).
                _pool.clear()
            buffer = cp.cuda.alloc_pinned_memory(nbytes)
            _pool[nbytes] = buffer
        return buffer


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
    buffer = _pinned_buffer_for(nbytes, cp)
    staged = np.frombuffer(buffer, dtype=array.dtype, count=array.size)
    staged = staged.reshape(array.shape)
    staged[...] = array
    device = cp.empty(array.shape, dtype=array.dtype)
    device.set(staged)
    if copy:
        device = device.copy()
    return device
