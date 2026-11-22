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


def _nvml_info():
    """``(name, total_mb, free_mb)`` through NVML ctypes — cupy-FREE
    (card 110, the card-109 spearhead's tail: the analysis flow still
    dragged ~290 cupy/cuda modules here for a memory number).

    NVML is the NVIDIA management library the driver ships; the probe
    is ``nvmlInit_v2`` -> ``nvmlDeviceGetHandleByIndex_v2`` ->
    ``nvmlDeviceGetMemoryInfo`` over ctypes.  Returns ``None`` when the
    library or the call chain is absent/broken — the callers then use
    the existing cupy path, whose loud fallback contracts are unchanged
    (doctrine #5).
    """
    import ctypes
    import sys as _sys

    try:
        lib = (
            ctypes.cdll.LoadLibrary("nvml.dll")  # noqa: S311
            if _sys.platform == "win32"
            else ctypes.CDLL("libnvidia-ml.so")  # noqa: S311
        )
    except Exception:
        return None

    class _MemInfo(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    try:
        if int(lib.nvmlInit_v2()) != 0:
            return None
        handle = ctypes.c_void_p()
        if int(lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))) != 0:
            return None
        mem = _MemInfo()
        if int(lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))) != 0:
            return None
        name_buf = ctypes.create_string_buffer(96)
        name = ""
        if int(lib.nvmlDeviceGetName(handle, name_buf, 96)) == 0:
            name = name_buf.value.decode(errors="replace")
        try:
            lib.nvmlShutdown()
        except Exception:
            pass
        return (name, float(mem.total) / (1024.0 * 1024.0),
                float(mem.free) / (1024.0 * 1024.0))
    except Exception:
        return None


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
        # Card 110: NVML first (cupy-free), the cupy path is the fallback.
        nvml = _nvml_info()
        if nvml is not None:
            info["device"] = "cuda"
            info["gpu_name"] = nvml[0] or None
            info["vram_mb"] = int(nvml[1])
            info["vram_free_mb"] = int(nvml[2])
        else:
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


def _free_vram_mb() -> float:
    """Currently free VRAM in MiB, 0.0 when no CUDA device is usable.

    Prefers the shared :mod:`astrostack.gpu` probe (which honours the
    ASTROSTACK_GPU toggle and DLL discovery) and falls back to a direct
    CuPy ``mem_get_info`` query.
    """
    # Card 110: NVML first — a memory number must not cost the cupy
    # import (~290 modules) in flows that only size tiles.
    nvml = _nvml_info()
    if nvml is not None and nvml[2] > 0:
        return float(nvml[2])
    try:
        from astrostack.gpu import free_memory_mb

        queried = float(free_memory_mb() or 0.0)
        if queried > 0:
            return queried
    except Exception:
        pass
    try:
        import cupy as cp

        free, _total = cp.cuda.Device().mem_get_info()
        return max(0.0, float(free) / (1024.0 * 1024.0))
    except Exception:
        return 0.0


def _free_ram_mb(info: Dict[str, Any] = None) -> float:
    """Currently available host RAM in MiB, 0.0 when it cannot be measured."""
    try:
        import psutil

        return max(0.0, float(psutil.virtual_memory().available) / (1024.0 * 1024.0))
    except Exception:
        pass
    if info:
        # Only the total is known without psutil; assume half is usable.
        total = float(info.get("ram_mb", 0) or 0)
        if total > 0:
            return total * 0.5
    return 0.0


# Working-set weight of each pipeline stage, in multiples of the tile
# accumulator itself.  The 90% memory target is divided by the summed
# weight so the whole working set — not just the accumulator — fits.
#
# - wsc / sigma / median: robust combiners buffer one sample per frame
#   (float32 cube + rejection mask; bytes_per_sample 8 on CUDA / 6 on CPU
#   in ``_stack_tile_shape``).  The exact factor scales with frame count,
#   which is unknown at auto-tune time, so a conservative 2x stand-in is
#   used (``_stack_tile_shape`` still shrinks tiles by frame count).
# - drizzle: two float64 output buffers of tile * scale**2 pixels
#   (scale defaults to 2.0 -> 2 * 8 bytes / 4-byte nominal sample *
#   scale**2 = 4 * scale**2 = 16x the tile).
# - cfa: debayer expands one mosaic sample to three colour channels.
# - register: warp coordinate maps and the resampled frame temporary.
_STAGE_WEIGHTS: Dict[str, float] = {
    "wsc": 2.0,
    "sigma": 2.0,
    "median": 2.0,
    "drizzle": 4.0 * 2.0 * 2.0,  # 2 buffers * scale**2 (scale=2) * 8B/4B
    "cfa": 2.0,
    "register": 1.0,
}

_TILE_MB_MIN = 64
_TILE_MB_MAX = 2048


def calculate_optimal_tile_size(
    image_shape: tuple[int, int] | None,
    pipeline_stages,
    info: Dict[str, Any] = None,
    *,
    n_frames: int | None = None,
) -> int:
    """Size the tile in MiB to use ~90% of the currently free memory.

    Probes free VRAM (CuPy) and free RAM (psutil), both fully guarded, and
    targets 90% of whichever pool is usable (VRAM when a CUDA device is
    present, otherwise system RAM; 1024 MiB assumed when neither probe
    works).  The target is divided by the summed working-set weight of
    *pipeline_stages* — stage names from {"wsc", "sigma", "median",
    "drizzle", "cfa", "register"}; unknown names are ignored — so every
    buffer the current pipeline keeps live fits inside the target, then
    the result is clamped to [64, 2048] MiB.

    ``image_shape`` (H, W) is accepted for per-frame footprint accounting
    and validated when given; the tile clamp already bounds the useful
    size, so it does not further shrink the result.

    ``n_frames`` (card 54 / item 25): buffered combiners (median,
    opt_wmean, linear-fit, winsorized/mad/sigma-clip families) hold the
    ENTIRE aligned frame cube per tile — ``n_frames × tile`` float32
    samples — so the working-set weight alone underestimates the live
    footprint by N (measured: F50 opt_wmean at tile 2048 MiB → ~36 GB
    cube → swapping → 6.3× wall vs tile 256).  When a buffered stage is
    present and ``n_frames`` is given, the target is divided by
    ``n_frames`` so the cube fits the memory pool.
    """
    if image_shape is not None:
        try:
            height, width = (int(image_shape[0]), int(image_shape[1]))
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                "image_shape must be a (height, width) pair, got "
                f"{image_shape!r}."
            ) from exc
        if height <= 0 or width <= 0:
            raise ValueError(
                "image_shape must be positive, got "
                f"{(height, width)!r}."
            )
    stages = {str(name) for name in (pipeline_stages or ())}
    weight = 1.0
    for name, stage_weight in _STAGE_WEIGHTS.items():
        if name in stages:
            weight += stage_weight

    vram_free_mb = _free_vram_mb()
    if vram_free_mb > 0:
        available_mb = vram_free_mb
    else:
        available_mb = _free_ram_mb(info)
    if available_mb <= 0:
        available_mb = 1024.0

    target_mb = 0.90 * available_mb / weight
    # Buffered-combiner cube (card 54 / item 25): the tile accumulator is
    # not the live footprint for combiners that buffer every aligned frame
    # of the tile — divide by N so the full cube fits the pool.
    if n_frames is not None and int(n_frames) > 1 and "median" in stages:
        target_mb /= float(n_frames)
    return max(_TILE_MB_MIN, min(_TILE_MB_MAX, int(target_mb)))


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
    "calculate_optimal_tile_size",
    "optimal_threads",
    "adaptive_config",
]
