"""Device capability detection and adaptive configuration for AstroStack."""
from __future__ import annotations

import os
import multiprocessing
from typing import Dict, Any


def gpu_available() -> bool:
    """Return True when a usable CUDA GPU is available."""
    try:
        from astrostack.gpu import gpu_available as _gpu_available

        return bool(_gpu_available())
    except Exception:
        return False


def prefer_gpu() -> bool:
    """Whether callers should prefer the CUDA backend by default."""
    return gpu_available()


def best_device() -> str:
    """Return the preferred compute device name ('cuda' or 'cpu')."""
    return "cuda" if prefer_gpu() else "cpu"


def detect_device() -> Dict[str, Any]:
    """Detect best available compute device."""
    info = {
        "device": "cpu",
        "gpu_name": None,
        "vram_mb": 0,
        "vram_free_mb": 0,
        "ram_mb": 0,
        "cores": multiprocessing.cpu_count(),
    }
    # RAM
    try:
        import psutil
        info["ram_mb"] = int(psutil.virtual_memory().total / (1024 * 1024))
    except Exception:
        pass
    # GPU (CUDA via CuPy, honoring ASTROSTACK_GPU and DLL discovery)
    if prefer_gpu():
        try:
            from astrostack.gpu import get_device_info

            dev = get_device_info()
            info["device"] = "cuda"
            info["gpu_name"] = dev.get("name")
            info["vram_mb"] = int(dev.get("total_mb", 0))
            info["vram_free_mb"] = int(dev.get("free_mb", 0))
        except Exception:
            # Fallback to a direct CuPy probe.
            try:
                import cupy as cp

                if cp.cuda.is_available():
                    dev = cp.cuda.Device(0)
                    info["device"] = "cuda"
                    props = cp.cuda.runtime.getDeviceProperties(0)
                    name = props["name"]
                    if isinstance(name, (bytes, bytearray)):
                        name = name.decode(errors="replace")
                    info["gpu_name"] = str(name)
                    mem = cp.cuda.runtime.memGetInfo()
                    info["vram_mb"] = int(mem[1] / (1024 * 1024))
                    info["vram_free_mb"] = int(mem[0] / (1024 * 1024))
            except Exception:
                info["device"] = "cpu"
    # iGPU detection (best-effort, platform-specific)
    if info["device"] == "cpu":
        try:
            import platform
            if platform.system() == "Windows":
                import subprocess
                out = subprocess.check_output(
                    ["wmic", "path", "win32_VideoController", "get", "Name"],
                    text=True, stderr=subprocess.DEVNULL, timeout=5)
                if "Intel" in out or "AMD" in out or "Radeon" in out:
                    info["igpu"] = True
            elif platform.system() == "Linux":
                try:
                    import subprocess
                    out = subprocess.check_output(["lspci"], text=True, stderr=subprocess.DEVNULL, timeout=5)
                    if "VGA" in out or "3D" in out:
                        info["igpu"] = True
                except Exception:
                    pass
        except Exception:
            pass
    return info


def _cuda_vram_tile_mb(info: Dict[str, Any]) -> int | None:
    """Size the accumulator tile from free VRAM, or None when it cannot.

    The tile accumulator is kept at ~25% of the currently free VRAM and
    clamped to [32, 1024] MiB. A fresh device query (``free_memory_mb``)
    is preferred so a transient consumer is seen; ``vram_free_mb`` from an
    earlier ``detect_device`` call is the next fallback, and when no free
    figure is known at all 60% of total VRAM is assumed usable.
    """
    free_mb: float | None = None
    try:
        from astrostack.gpu import free_memory_mb

        queried = float(free_memory_mb() or 0.0)
        if queried > 0:
            free_mb = queried
    except Exception:
        free_mb = None
    if free_mb is None:
        free_mb = float(info.get("vram_free_mb", 0) or 0)
    if free_mb <= 0:
        # Last resort: no fresh query and no recorded free figure — assume
        # 60% of the total VRAM is usable and size the tile from that.
        total_mb = float(info.get("vram_mb", 0) or 0)
        if total_mb > 0:
            free_mb = total_mb * 0.60
    if free_mb <= 0:
        return None
    return max(32, min(1024, int(free_mb // 4)))


def optimal_tile_mb(info: Dict[str, Any] = None) -> int:
    """Pick the tile size in MiB for out-of-core accumulation.

    On a CUDA device the tile is sized from *free* VRAM (fresh query via
    ``free_memory_mb``, then ``vram_free_mb`` from ``info``, then 60% of
    total VRAM; ~25% of the free pool, clamped to [32, 1024] MiB) so the
    accumulator plus temporaries fit without OOM.
    On CPU the RAM-based heuristic (~1/16 of RAM, clamped to [64, 512]
    MiB) is kept.
    """
    if info is None:
        info = detect_device()
    if info.get("device") == "cuda" and "vram_mb" in info:
        tile = _cuda_vram_tile_mb(info)
        if tile is not None:
            return tile
    ram = info.get("ram_mb", 8192)
    # use ~1/16 of RAM, clamped 64-512
    tile = max(64, min(512, ram // 16))
    return tile


def optimal_threads(info: Dict[str, Any] = None) -> int:
    """Thread count for CPU processing (cores - 1, minimum 1).

    This value is what the OOM fallback path uses when a CUDA run hits
    a CudaOutOfMemoryError and the stack re-runs on the CPU backend: one
    thread per core keeps the host parallel while reserving one core for
    I/O and the OS.
    """
    if info is None:
        info = detect_device()
    cores = info.get("cores", 4)
    return max(1, cores - 1)


def adaptive_config(info: Dict[str, Any] = None) -> Dict[str, Any]:
    if info is None:
        info = detect_device()
    return {
        "device": info["device"],
        "tile_mb": optimal_tile_mb(info),
        "threads": optimal_threads(info),
        "gpu_name": info.get("gpu_name"),
        "vram_mb": info.get("vram_mb", 0),
        "vram_free_mb": info.get("vram_free_mb", 0),
        "recommended_tile_mb": optimal_tile_mb(info),
        "ram_mb": info.get("ram_mb", 0),
        "cores": info.get("cores", 4),
        "oom_fallback": False,
    }


__all__ = [
    "detect_device",
    "gpu_available",
    "prefer_gpu",
    "best_device",
    "optimal_tile_mb",
    "optimal_threads",
    "adaptive_config",
]
