"""Atomic memmap helper for crash-safe FITS output writes."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from astrostack.errors import StackError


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
        offset: int = 0,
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
        # Byte offset into the backing file for offset-view memmaps (the
        # sentinel sentinel_z/n planes live in ONE work file: float32
        # planes then uint16 counts).  0 keeps the classic behaviour.
        self.offset = int(offset)
        self._memmap = None

    @property
    def array(self):
        if self._memmap is None:
            raise RuntimeError("AtomicMemmap has not been opened")
        return self._memmap

    def __enter__(self):
        self._memmap = np.memmap(
            self.path, dtype=self.dtype, mode=self.mode, shape=self.shape,
            order=self.order, offset=self.offset,
        )
        return self._memmap

    def __exit__(self, exc_type, exc, tb):
        mm = self._memmap
        self._memmap = None
        flush_error = None
        if mm is not None:
            try:
                mm.flush()
            except Exception as exc:  # noqa: BLE001 - re-raised below
                flush_error = exc
            try:
                mm._mmap.close()  # release the OS file handle (Windows)
            except Exception:
                pass
            del mm
        if exc_type is not None:
            # The body already failed; keep its exception as the one that
            # reaches the caller, but still honour cleanup_on_error.
            if self.cleanup_on_error:
                self._unlink_quietly()
            return False
        if flush_error is not None:
            if self.cleanup_on_error:
                self._unlink_quietly()
            raise StackError(
                f"AtomicMemmap: flush failed for {self.path}: {flush_error}; " 
                "refusing to leave a partially written file."
            ) from flush_error
        return False

    def _unlink_quietly(self):
        try:
            if self.path.exists():
                self.path.unlink()
        except OSError:
            pass

    def publish(self, destination):
        if self._memmap is not None:
            mm = self._memmap
            self._memmap = None
            try:
                mm.flush()
            except Exception as exc:  # noqa: BLE001 - re-raised below
                try:
                    mm._mmap.close()
                except Exception:
                    pass
                del mm
                raise StackError(
                    f"AtomicMemmap: flush failed for {self.path}: {exc}; " 
                    "refusing to publish an incomplete file."
                ) from exc
            try:
                mm._mmap.close()
            except Exception:
                pass
            del mm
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
