"""Atomic memmap helper for crash-safe FITS output writes."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


class AtomicMemmap:
    """Context manager that owns a memmap and flushes/closes it on exit."""

    def __init__(
        self,
        path,
        *,
        dtype,
        shape,
        mode: str = "w+",
        order: str = "C",
        cleanup_on_error: bool = True,
    ):
        self.path = Path(path)
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape)
        self.mode = mode
        self.order = order
        # When False the backing file survives an exception in the body
        # (used for checkpoint-resumable work memmaps, which must persist
        # for --resume even if a stack run is interrupted).
        self.cleanup_on_error = cleanup_on_error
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
            try:
                mm._mmap.close()  # release the OS file handle (Windows)
            except Exception:
                pass
            del mm
        if exc_type is not None and self.cleanup_on_error:
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass
        return False

    def publish(self, destination):
        if self._memmap is not None:
            try:
                self._memmap.flush()
            except Exception:
                pass
            try:
                self._memmap._mmap.close()
            except Exception:
                pass
            del self._memmap
            self._memmap = None
        os.replace(self.path, destination)


@contextmanager
def atomic_memmap(
    path,
    *,
    dtype,
    shape,
    mode: str = "w+",
    order: str = "C",
    cleanup_on_error: bool = True,
):
    with AtomicMemmap(
        path,
        dtype=dtype,
        shape=shape,
        mode=mode,
        order=order,
        cleanup_on_error=cleanup_on_error,
    ) as mm:
        yield mm
