"""Astronomical image processing tools."""

from pathlib import Path as _Path
import sys as _sys

_rs_py_dir = _Path(__file__).resolve().parents[2] / "rust" / "astrostack_core_rs" / "python"
if _rs_py_dir.is_dir():
    _rs_py_str = str(_rs_py_dir)
    if _rs_py_str not in _sys.path:
        _sys.path.append(_rs_py_str)
del _Path, _sys, _rs_py_dir

__version__ = "0.1.0"

from .atomic_memmap import AtomicMemmap, atomic_memmap  # noqa: E402

__all__ = ["AtomicMemmap", "atomic_memmap"]
