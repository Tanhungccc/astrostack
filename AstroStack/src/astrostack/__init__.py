"""Astronomical image processing tools."""

__version__ = "0.1.0"

from .atomic_memmap import AtomicMemmap, atomic_memmap  # noqa: E402

__all__ = ["AtomicMemmap", "atomic_memmap"]
