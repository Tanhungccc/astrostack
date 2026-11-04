"""Atomic memmap helper for crash-safe FITS output writes."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


class AtomicMemmap:
    """Context manager that owns a memmap and flushes/closes it on exit."""

    def __init__(self, path, *, dtype, shape, mode: str = "w+", order: str = "C"):
        self.path = Path(path)
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape)
        self.mode = mode
        self.order = order
        self._memmap = None

    @property
    def array(self):
        if self._memmap is None:
            raise RuntimeError("AtomicMemmap has not been opened")
        return self._memmap

    def __enter__(self):
        self._memmap = np.memmap(
            self.path, dtype=self.dtype, mode=self.mode, shape=self.shape, order=self.order
        )
        return self._memmap

    def __exit__(self, exc_type, exc, tb):
        mm = self._memmap
        self._memmap = None
        if mm is not None:
            try:
                mm.flush()
            except Exception:
                pass
            del mm
        if exc_type is not None:
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass
        return False

    def publish(self, destination):
        if self._memmap is not None:
            self._memmap.flush()
            del self._memmap
            self._memmap = None
        os.replace(self.path, destination)


@contextmanager
def atomic_memmap(path, *, dtype, shape, mode: str = "w+", order: str = "C"):
    with AtomicMemmap(path, dtype=dtype, shape=shape, mode=mode, order=order) as mm:
        yield mm
