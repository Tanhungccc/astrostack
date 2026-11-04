"""GPU acceleration for AstroStack using CuPy (CUDA).

The module is entirely optional: every helper reports availability and the
callers fall back to the CPU implementation when CUDA is not present.

Environment variable ``ASTROSTACK_GPU``:
    * ``auto`` (default) -- use the GPU when CuPy and a CUDA device exist
    * ``0``             -- force CPU execution
    * ``1``             -- require the GPU (raises if unavailable)
"""

from __future__ import annotations

import contextlib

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
    # torch ships a complete CUDA 12.x runtime; register its lib dir so CuPy
    # can find cufft/cudart even when the system CUDA toolkit is newer.
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            roots.append(torch_lib)
    except Exception:
        pass
    # Common pip torch install location fallback.
    for site_root in list(roots):
        candidate = site_root / "torch" / "lib"
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)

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
    # Register torch's bundled CUDA runtime directly (it contains cufft/cudart
    # DLLs that cupy-cuda12x needs when the system toolkit is newer).
    for root in roots:
        if root.name == "lib" and (root / "libcudart").exists() is False:
            # best-effort: register any lib dir that looks like a CUDA runtime
            pass
        if root.name == "lib":
            try:
                os.add_dll_directory(str(root))
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = str(root) + os.pathsep + os.environ.get("PATH", "")


def estimate_memory_cap_bytes(tile_mb: int, total_mb: float, headroom_mb: int = 256) -> int:
    """Memory pool cap: min(90% of total VRAM, tile estimate + headroom).

    The default pool cap of 90% of total VRAM is too aggressive when the
    stacker deliberately keeps the tile small: the pool could still grow
    past the working set and thrash the GPU. Capping the pool at the
    tile-based estimate plus a fixed headroom leaves VRAM for the OS,
    the desktop and the H2D/D2H staging buffers.
    """
    total_bytes = int(total_mb * 1024 * 1024)
    estimate_bytes = int((tile_mb + headroom_mb) * 1024 * 1024)
    return min(int(total_bytes * 0.90), estimate_bytes)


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
        # CuPy 12.x is only compatible with CUDA 12.x toolkits. If the only
        # installed toolkit is newer (e.g. 13.4), kernel compilation can fail
        # at runtime even though the module imports, so disable GPU there.
        import glob as _glob

        _toolkits = _glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*")
        if not _toolkits:
            # Fall back to whatever CUDA_PATH points at; if it is 13.x, disable.
            _cuda_path = os.environ.get("CUDA_PATH", "")
            if "v13." in _cuda_path or "CUDA\\v13" in _cuda_path:
                raise RuntimeError("CUDA 12.x toolkit not found (only 13.x present)")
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
        # Cap the pool at min(90% total, tile estimate + headroom). The tile
        # estimate mirrors the VRAM-aware sizing in device.optimal_tile_mb.
        try:
            pool = cp.get_default_memory_pool()
            tile_mb = 256  # default working-set estimate; CLI re-tunes later
            cap_bytes = estimate_memory_cap_bytes(tile_mb, _device_info["total_mb"])
            pool.set_limit(size=cap_bytes)
        except Exception:
            pass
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


def set_memory_limit(byte_count: int) -> None:
    """Re-tune the CuPy default memory pool cap.

    The stacker calls this after VRAM probing so the pool stops being
    capped at the initial (tile-estimate based) value and matches the
    final, measured working set. Requires the GPU to be available.
    """
    cp = _try_import()
    if cp is None:
        raise RuntimeError(f"CUDA not available: {_import_error}")
    if byte_count < 1:
        raise ValueError("memory limit must be positive")
    cp.get_default_memory_pool().set_limit(size=int(byte_count))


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


def pool_used_mb() -> float:
    """CuPy default-pool bytes in use, in MiB (0.0 when no GPU)."""
    cp = _try_import()
    if cp is None:
        return 0.0
    try:
        return float(cp.get_default_memory_pool().used_bytes()) / (1024 * 1024)
    except Exception:
        return 0.0


@contextlib.contextmanager
def pool_guard(label: str = "", threshold: float = 0.9):
    """Measure CuPy pool growth around one tile and drain it when too large.

    The pool is capped at import (``estimate_memory_cap_bytes``), but tiles
    allocate and release in a loop; without this guard a leak or heavy
    fragmentation only shows up as a late OutOfMemoryError. Yields a stats
    dict so the caller can emit telemetry (``freed`` = pool was drained).
    """
    stats = {"label": label, "used_mb": 0.0, "freed": False}
    cp = _try_import()
    if cp is None:
        yield stats
        return
    before = pool_used_mb()
    try:
        yield stats
    finally:
        after = pool_used_mb()
        stats["used_mb"] = round(after, 1)
        try:
            cap = int(cp.get_default_memory_pool().limit() or 0)
        except Exception:
            cap = 0
        if cap and after > threshold * (cap / (1024 * 1024)) and after > before:
            cp.get_default_memory_pool().free_all_blocks()
            stats["freed"] = True


__all__ = [
    "gpu_available",
    "pool_guard",
    "pool_used_mb",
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
