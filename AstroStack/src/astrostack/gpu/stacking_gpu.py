"""GPU accelerated, memory-bounded stacking.

475 4K float32 frames need ~16 GB, more than this machine's RAM, so the
stacking is driven by streaming accumulators (passes over the input files)
instead of holding the cube in memory. Accumulation runs on the GPU when
available and on the CPU otherwise.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from . import get_cupy, gpu_available, to_cpu

logger = logging.getLogger(__name__)


def max_frames_for_gpu(shape: Tuple[int, int], reserve_mb: int = 1536, copies: int = 4) -> int:
    """How many frames fit in free VRAM (rough)."""
    from . import free_memory_mb

    free = free_memory_mb()
    bytes_per = int(np.prod(shape)) * 4 * copies
    if bytes_per <= 0:
        return 1
    usable = max(free - reserve_mb, 256)
    return max(1, int(usable * 1024 * 1024 / bytes_per))


class StreamingStack:
    """Streaming stack accumulator with per-pixel sigma clipping.

    Usage for ``sigma_clip``::

        stack = StreamingStack(shape, method="sigma_clip", sigma=4.0)
        for frame in pass_one:          # statistics pass
            stack.add(frame)
        stack.finalize_stats()
        for frame in pass_two:          # clipping pass
            stack.add_pass2(frame)
        image = stack.result()

    ``mean`` and ``weighted`` finish in a single pass.

    Note: this GUI accumulator's ``sigma_clip`` is its own simplified
    two-pass estimator (symmetric sigma, no ``count >= 3`` gate, per-frame
    quality weights dropped). It intentionally does not claim parity with
    the CLI streaming sigma-clip (``TileStacker`` + backend moment
    accumulators), which is the reference implementation.
    """

    SUPPORTED = ("sigma_clip", "mean", "average", "weighted")

    def __init__(
        self,
        shape: Tuple[int, int],
        method: str = "sigma_clip",
        sigma: float = 4.0,
        use_gpu: Optional[bool] = None,
        protected_mask: Optional[np.ndarray] = None,
    ):
        method = method.lower()
        if method == "average":
            method = "mean"
        if method not in ("sigma_clip", "mean", "weighted"):
            raise ValueError(f"Unsupported streaming method: {method}")
        self.method = method
        self.sigma = float(sigma)
        if use_gpu is None:
            use_gpu = gpu_available()
        self.use_gpu = bool(use_gpu and gpu_available())
        self.xp = get_cupy() if self.use_gpu else np
        self.shape = tuple(shape)
        if protected_mask is None:
            self._protected_mask = None
        else:
            mask = np.asarray(protected_mask, dtype=bool)
            if mask.shape == self.shape[:2] and len(self.shape) == 3:
                mask = np.broadcast_to(mask[..., None], self.shape)
            if mask.shape != self.shape:
                raise ValueError(
                    f"protected_mask shape {mask.shape} does not match stack shape {self.shape}"
                )
            self._protected_mask = self.xp.asarray(mask)

        xp = self.xp
        self._sum = xp.zeros(self.shape, dtype=xp.float64)
        self._sumsq = xp.zeros(self.shape, dtype=xp.float64)
        self._weight = xp.zeros(self.shape, dtype=xp.float64)
        self._count = xp.zeros(self.shape, dtype=xp.float64)
        self._mean = None
        self._std = None
        self._csum = None
        self._ccount = None
        self._n = 0

    def add(self, frame: np.ndarray, weight: float = 1.0) -> None:
        """Statistics pass (or only pass for mean/weighted)."""
        xp = self.xp
        f = xp.asarray(frame, dtype=xp.float64)
        finite = xp.isfinite(f)
        if self.method == "weighted":
            self._sum += xp.where(finite, f * weight, 0.0)
            self._weight += xp.where(finite, weight, 0.0)
        else:
            self._sum += xp.where(finite, f, 0.0)
            self._weight += finite
            if self.method == "sigma_clip":
                self._sumsq += xp.where(finite, f * f, 0.0)
        self._count += finite
        self._n += 1

    def finalize_stats(self) -> None:
        xp = self.xp
        count = xp.maximum(self._count, 1.0)
        mean = self._sum / count
        if self.method == "weighted":
            mean = self._sum / xp.maximum(self._weight, 1e-12)
        if self.method == "sigma_clip":
            var = self._sumsq / count - mean * mean
            var = xp.maximum(var, 0.0)
            self._mean = mean
            self._std = xp.sqrt(var)
            self._csum = xp.zeros(self.shape, dtype=xp.float64)
            self._ccount = xp.zeros(self.shape, dtype=xp.float64)
            del self._sum, self._sumsq
            self._sum = None
            self._sumsq = None
        else:
            self._mean = mean

    def add_pass2(self, frame: np.ndarray, weight: float = 1.0) -> None:
        """Clipping pass for ``sigma_clip``."""
        if self.method != "sigma_clip" or self._mean is None:
            raise RuntimeError("add_pass2 requires sigma_clip after finalize_stats()")
        xp = self.xp
        f = xp.asarray(frame, dtype=xp.float64)
        keep = xp.isfinite(f) & (xp.abs(f - self._mean) <= self.sigma * self._std)
        if self._protected_mask is not None:
            keep = keep | (xp.isfinite(f) & self._protected_mask)
        self._csum += xp.where(keep, f, 0.0)
        self._ccount += keep

    @property
    def frames_added(self) -> int:
        return self._n

    def result(self) -> np.ndarray:
        xp = self.xp
        if self.method == "sigma_clip":
            out = self._csum / xp.where(self._ccount > 0, self._ccount, 1.0)
            out = xp.where(self._ccount > 0, out, xp.nan)
        else:
            out = xp.where(self._count > 0, self._mean, xp.nan)
        return np.asarray(to_cpu(out)).astype(np.float32)

    def release(self) -> None:
        for name in (
            "_sum", "_sumsq", "_weight", "_count", "_csum", "_ccount",
            "_mean", "_std", "_protected_mask",
        ):
            setattr(self, name, None)
        try:
            self.xp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


__all__ = ["StreamingStack", "max_frames_for_gpu"]
