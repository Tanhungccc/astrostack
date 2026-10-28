"""GPU acceleration for AstroStack using CuPy (CUDA).

The module is entirely optional: every helper reports availability and the
callers fall back to the CPU implementation when CUDA is not present.

Environment variable ``ASTROSTACK_GPU``:
    * ``auto`` (default) -- use the GPU when CuPy and a CUDA device exist
    * ``0``             -- force CPU execution
    * ``1``             -- require the GPU (raises if unavailable)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_cp = None
_device_info: Optional[dict] = None
_import_error: Optional[str] = None
_import_tried = False


def _mode() -> str:
    return os.environ.get("ASTROSTACK_GPU", "auto").strip().lower()


def _register_cuda_dlls() -> None:
    """Make bundled/pip CUDA DLLs discoverable before CuPy imports.

    Works both from a normal install (site-packages/nvidia/*/bin) and from a
    PyInstaller bundle (DLLs next to the executable / in _internal).
    """
    import glob
    import site
    import sys

    roots = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        roots.extend([exe_dir, exe_dir / "_internal"])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
    try:
        roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    user_site = site.getusersitepackages() if hasattr(site, "getusersitepackages") else None
    if user_site:
        roots.append(Path(user_site))

    patterns = (
        "nvidia/*/bin",
        "nvidia/*/lib/x64",
        "nvidia/*/lib",
        "cuda/*/bin",
        "cuda/bin",
    )
    for root in roots:
        for pattern in patterns:
            for path in glob.glob(str(Path(root) / pattern)):
                if not Path(path).is_dir():
                    continue
                try:
                    os.add_dll_directory(path)
                except (AttributeError, OSError):
                    pass
                os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
                pkg_dir = Path(path).parent          # nvidia/<pkg>
                if pkg_dir.parent.name == "nvidia":
                    os.environ.setdefault("CUDA_PATH", str(pkg_dir))
                else:
                    os.environ.setdefault("CUDA_PATH", str(pkg_dir))


def _try_import() -> Any:
    """Import CuPy lazily, once. Returns the module or None."""
    global _cp, _device_info, _import_error, _import_tried
    if _import_tried:
        return _cp
    _import_tried = True

    if _mode() in ("0", "false", "off", "no", "cpu"):
        _import_error = "disabled by ASTROSTACK_GPU"
        return None

    _register_cuda_dlls()
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*CUDA path could not be detected.*")
            import cupy as cp  # type: ignore

        count = cp.cuda.runtime.getDeviceCount()
        if count <= 0:
            raise RuntimeError("no CUDA device found")
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        total = cp.cuda.runtime.memGetInfo()
        _device_info = {
            "name": name,
            "device_id": int(cp.cuda.runtime.getDevice()),
            "total_mb": total[1] / (1024 * 1024),
            "free_mb": total[0] / (1024 * 1024),
            "compute_capability": f"{props['major']}.{props['minor']}",
            "cupy_version": cp.__version__,
        }
        _cp = cp
        logger.info("GPU acceleration enabled: %s (%s)", name, _device_info["compute_capability"])
    except Exception as exc:  # pragma: no cover - hardware dependent
        _import_error = str(exc)
        logger.info("GPU unavailable, using CPU: %s", exc)

    if _mode() in ("1", "true", "on", "yes", "gpu") and _cp is None:
        raise RuntimeError(f"ASTROSTACK_GPU=1 but CUDA is unavailable: {_import_error}")
    return _cp


def gpu_available() -> bool:
    """True when CuPy loaded and at least one CUDA device is usable."""
    return _try_import() is not None


def get_cupy() -> Any:
    """Return the CuPy module (raises when unavailable)."""
    cp = _try_import()
    if cp is None:
        raise RuntimeError(f"CUDA not available: {_import_error}")
    return cp


def get_device_info() -> dict:
    """Human readable device info (empty dict when no GPU)."""
    _try_import()
    return dict(_device_info) if _device_info else {}


def gpu_unavailable_reason() -> Optional[str]:
    _try_import()
    return _import_error


def device_summary() -> str:
    """One-line description used by the GUI status bar / CLI info."""
    info = get_device_info()
    if not info:
        return f"CPU only ({_import_error or 'CUDA unavailable'})"
    return (
        f"GPU: {info['name']} "
        f"({info['total_mb']:.0f} MB, CC {info['compute_capability']}, "
        f"CuPy {info['cupy_version']})"
    )


def backend_status() -> dict[str, object]:
    """Report native and CuPy paths without implying either is verified."""
    cupy_info = get_device_info()
    native_available = False
    native_reason = "native extension is not importable"
    try:
        import astrostack_native as native  # type: ignore

        checker = getattr(native, "has_cuda", None)
        if checker is None:
            checker = getattr(native, "cuda_available", None)
        native_available = bool(checker()) if checker is not None else False
        native_reason = None if native_available else "native CUDA reports unavailable"
    except (ImportError, AttributeError, RuntimeError) as exc:
        native_reason = str(exc)
    return {
        "cupy_available": bool(cupy_info),
        "cupy": cupy_info,
        "native_available": native_available,
        "native_reason": native_reason,
        "selected": "cupy" if cupy_info else "cpu",
    }


def free_memory_mb() -> float:
    cp = _try_import()
    if cp is None:
        return 0.0
    free, _total = cp.cuda.runtime.memGetInfo()
    return free / (1024 * 1024)


def to_cpu(array: Any):
    """Copy a CuPy array to host memory (no-op for numpy)."""
    try:
        import cupy as cp  # type: ignore

        if isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
    except Exception:
        pass
    return array


__all__ = [
    "gpu_available",
    "get_cupy",
    "get_device_info",
    "gpu_unavailable_reason",
    "device_summary",
    "backend_status",
    "free_memory_mb",
    "to_cpu",
]

# Import GPU debayer if available
try:
    from astrostack.gpu.debayer_gpu import debayer_gpu
    __all__.append("debayer_gpu")
except ImportError:
    pass
