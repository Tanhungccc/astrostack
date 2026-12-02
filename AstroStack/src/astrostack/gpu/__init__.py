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
import glob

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
    # Card 85: DISCOVER BY PATH FIRST — `import torch` costs ~2.4 s of every
    # run's startup (torch.__init__ loads its CUDA DLLs) while the pip,
    # conda, user-site and frozen layouts are all covered by the
    # site-packages glob below.  The import runs only as a last resort when
    # no torch/lib directory was found by path (exotic non-site-packages
    # installs) — loud cost, rare path.
    found_torch_lib = False
    for site_root in list(roots):
        candidate = site_root / "torch" / "lib"
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
            found_torch_lib = True
    if not found_torch_lib:
        try:
            import torch

            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            if torch_lib.is_dir():
                roots.append(torch_lib)
        except Exception:
            pass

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


def _patch_nvrtc_cxx17(cp) -> None:
    """Ensure NVRTC compiles with C++17 (idempotent).

    CUDA 13.x ships ``cuda_fp4/6/8.hpp`` headers that fail to parse under
    NVRTC's default C++11 dialect (``error: this declaration has no storage
    class or type specifier``).  CuPy exposes no knob for the ``-std``
    flag, so we wrap the NVRTC program compile entry point and inject
    ``--std=c++17`` when no std flag is present.  Harmless on toolkits
    where the default dialect is fine; the wrapper is installed once per
    process.
    """
    try:
        from cupy.cuda.compiler import _NVRTCProgram
    except ImportError:
        return
    if getattr(_NVRTCProgram, "_astrostack_cxx17_patched", False):
        return
    _original = _NVRTCProgram.compile

    _CXX17_FLAG = "--std=c++17"
    # CUB (cccl) pulls in cuda_fp4/6/8.hpp, which fail to parse under
    # NVRTC on CUDA 13.x (the headers only decorate host/device functions
    # when __CUDACC__ is defined, which NVRTC never is).  CuPy ships
    # CUB_DISABLE_BF16_SUPPORT but not the FP4/6/8 equivalents, so disable
    # them explicitly — AstroStack never uses FP4/6/8 device math.
    _CUB_FP_DISABLE = (
        "-DCUB_DISABLE_FP8_SUPPORT",
        "-DCUB_DISABLE_FP6_SUPPORT",
        "-DCUB_DISABLE_FP4_SUPPORT",
    )

    def _compile_with_cxx17(self, options=(), log_stream=None):
        opts = tuple(options)
        if not any(str(o).startswith("--std=c") for o in opts):
            opts = (_CXX17_FLAG,) + opts
        if not any("CUB_DISABLE_FP" in str(o) for o in opts):
            opts = opts + _CUB_FP_DISABLE
        return _original(self, opts, log_stream)

    _NVRTCProgram.compile = _compile_with_cxx17
    _NVRTCProgram._astrostack_cxx17_patched = True
    logger.info("Patched CuPy NVRTC to compile with --std=c++17")


def _probe_cupy_kernel(cp) -> str | None:
    """Return None when CuPy can compile+run kernels, else a reason.

    CuPy 12.x wheels require a CUDA 12.x toolkit: if only a newer toolkit
    (e.g. 13.4) is installed, importing cupy succeeds but kernel compilation
    fails at runtime with a CompileException.  Version sniffing is brittle
    (cupy-cuda13x wheels exist too, and work with 13.x toolkits), so the
    honest probe is to compile and run a tiny elementwise kernel once.  The
    compiled kernel lands in CuPy's on-disk cache, so later full stacks pay
    the compile cost only once per unique kernel.

    CUDA 13.x additionally breaks NVRTC compilation of CUB-style kernels
    that pull in ``cuda_fp4/6/8.hpp`` (those headers decorate host/device
    functions only when ``__CUDACC__`` is defined, which NVRTC never is).
    Probe that case explicitly too so the app disables GPU with a clear
    reason instead of crashing mid-stack on a later kernel compile.
    """
    try:
        x = cp.array([1.0, 2.0], dtype=cp.float32)
        y = cp.empty_like(x)
        z = x + y  # triggers JIT compilation of an elementwise kernel
        cp.cuda.Stream.null.synchronize()
        if not z.any():
            raise RuntimeError("kernel returned non-finite/empty result")
        del x, y, z
        cp.get_default_memory_pool().free_all_blocks()
    except Exception as exc:  # CompileException, CUDARuntimeError, ...
        return f"CuPy kernel probe failed: {exc}"
    # FP-header probe: catches the CUDA 13.x + NVRTC header bug.
    try:
        import site as _site
        from cupy.cuda.compiler import _NVRTCProgram

        cu_includes = []
        # Prefer the nvidia pip-package toolkit (CUDA 12.x) headers when
        # present: NVRTC loads a 12.x nvrtc.dll from those packages and
        # would otherwise fall back to a 13.x system-toolkit include dir.
        # The full headers live in cuda_runtime/include (cuda_nvcc/include
        # only ships a few compiler stubs).
        for _root in [*_site.getsitepackages(), _site.getusersitepackages()]:
            if _root is None:
                continue
            for _rel in ("cuda_runtime", "cuda_nvcc"):
                cand = Path(_root) / "nvidia" / _rel / "include"
                if cand.is_dir() and (cand / "cuda_fp8.h").exists():
                    cu_includes.append(str(cand))
                    break
        if not cu_includes:
            cu_includes.extend(
                glob.glob(
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\include"
                )
            )
        if cu_includes:
            src = (
                "#include <cuda_fp8.h>\n"
                "__global__ void _astrostack_probe(float* a) {"
                " a[threadIdx.x] += 1.0f; }"
            )
            program = _NVRTCProgram(src, "_astrostack_probe")
            program.compile(
                (
                    "--std=c++17",
                    *[f"-I{inc}" for inc in cu_includes],
                )
            )
        return None
    except Exception as exc:  # CompileException / NVRTCError
        return (
            "CuPy FP-header kernel probe failed (CUDA 13.x NVRTC headers "
            f"incompatible with CuPy): {exc}"
        )


# Card 109: _try_import is called from the analysis's parallel quality
# workers — the probe (which answers without importing) let two threads
# race on the real import: the loser saw ``_import_tried=True`` with
# ``_cp=None`` and got a spurious "CUDA not available: None".  One lock
# around the body; the double-check keeps the hot path lock-free.
_IMPORT_LOCK = __import__("threading").Lock()


def _try_import() -> Any:
    """Import CuPy lazily, once. Returns the module or None."""
    global _cp, _device_info, _import_error, _import_tried
    if _import_tried:
        return _cp
    with _IMPORT_LOCK:
        if _import_tried:
            return _cp
        return _try_import_locked()


def _try_import_locked():
    global _cp, _device_info, _import_error, _import_tried
    # Set _import_tried only after _cp / _import_error are published so
    # lock-free readers in _try_import never observe (_import_tried=True, _cp=None).
    try:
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
            # CUDA 13.x headers need C++17; apply the NVRTC patch before the
            # probe so the probe runs under the same dialect as later kernels.
            _patch_nvrtc_cxx17(cp)
            # CuPy wheels must be able to *compile* kernels for the installed
            # toolkit.  A 12.x wheel with only a 13.x toolkit imports fine but
            # fails at compile time; rather than sniff versions, probe a tiny
            # kernel.  This also covers cupy-cuda13x wheels on 13.x toolkits,
            # which are valid and must keep working.
            kernel_reason = _probe_cupy_kernel(cp)
            if kernel_reason is not None:
                raise RuntimeError(kernel_reason)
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
            # NOTE: only apply this import-time cap when the pool is still
            # unlimited (limit 0) or configured smaller — a caller that already
            # set a larger cap (e.g. CudaBackend re-tuned to measured free VRAM,
            # which imports cupy directly and runs before our lazy init) must not
            # be shrunk by this default, or the first late GPU touch silently
            # starves the pool and the CPU fallback takes over.
            try:
                pool = cp.get_default_memory_pool()
                tile_mb = 256  # default working-set estimate; CLI re-tunes later
                cap_bytes = estimate_memory_cap_bytes(tile_mb, _device_info["total_mb"])
                current_limit = pool.get_limit() or 0
                if current_limit == 0 or current_limit < cap_bytes:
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
    finally:
        _import_tried = True


_probe_result: "tuple[bool, str] | None" = None


def _driver_probe() -> "tuple[bool, str]":
    """A cupy-FREE availability probe (card 109).

    ``find_spec("cupy")`` for the package and a ctypes ``nvcuda.dll``
    ``cuInit``/``cuDeviceGetCount`` call for the driver — roughly 300
    cupy/cuda/cupyx modules (1.2-1.5 s) stay out of ``sys.modules``.
    The HONEST full check (import cupy, the NVRTC patch, the tiny-kernel
    compile probe) still runs on first real use through ``_try_import``;
    a broken cupy/driver surfaces there under the existing loud-fallback
    contracts (doctrine #5) — this probe only answers "is it worth
    trying".
    """
    import importlib.util
    import sys as _sys

    global _probe_result
    if _probe_result is not None:
        return _probe_result
    try:
        if importlib.util.find_spec("cupy") is None:
            _probe_result = (False, "cupy is not installed")
            return _probe_result
        import ctypes

        if _sys.platform == "win32":
            lib = ctypes.windll.LoadLibrary("nvcuda.dll")  # noqa: S311
        else:
            lib = ctypes.CDLL("libcuda.so.1")  # noqa: S311
        if int(lib.cuInit(0)) != 0:
            _probe_result = (False, "the NVIDIA driver did not initialise")
            return _probe_result
        count = ctypes.c_int(0)
        if int(lib.cuDeviceGetCount(ctypes.byref(count))) != 0 or count.value <= 0:
            _probe_result = (False, "no CUDA device reported by the driver")
            return _probe_result
    except Exception as exc:  # a missing driver/library is a clean False
        _probe_result = (False, f"the CUDA driver probe failed: {exc}")
        return _probe_result
    _probe_result = (True, "")
    return _probe_result


def gpu_available() -> bool:
    """True when a CUDA device and the cupy package are AVAILABLE.

    Card 109: answers from the DRIVER-level probe without importing
    cupy (~300 modules).  The full verify (import + the kernel-compile
    probe) happens on first real use; a broken install surfaces there
    under the loud-fallback contracts, never silently here.
    """
    if _mode() in ("0", "false", "off", "no", "cpu"):
        return False
    if _cp is not None:
        return True
    if _import_tried:
        return False
    ok, reason = _driver_probe()
    if not ok:
        if _mode() in ("1", "true", "on", "yes", "gpu"):
            raise RuntimeError(f"ASTROSTACK_GPU=1 but CUDA is unavailable: {reason}")
        return False
    return True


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


_ADAPTIVE_DEFAULTS = {
    "crossover": 4_000_000,  # elements; below this CPU wins even on GPU boxes
    "enabled": True,
}
_adaptive_params = dict(_ADAPTIVE_DEFAULTS)


def _adaptive_env() -> dict[str, object]:
    """Layer the environment over the adaptive defaults.

    ``ASTROSTACK_ADAPTIVE`` (0/1) toggles size-based CPU/GPU selection and
    ``ASTROSTACK_BACKEND_CROSSOVER`` sets the element-count crossover; both
    are consumed at call time so CLI wiring (``--adaptive`` /
    ``--backend-crossover``) only has to set environment variables.
    """
    params = dict(_adaptive_params)
    env_adaptive = os.environ.get("ASTROSTACK_ADAPTIVE")
    if env_adaptive is not None:
        params["enabled"] = env_adaptive.strip().lower() not in ("0", "false", "off", "no")
    env_crossover = os.environ.get("ASTROSTACK_BACKEND_CROSSOVER")
    if env_crossover is not None:
        try:
            params["crossover"] = max(1, int(env_crossover))
        except ValueError:
            logger.warning("Ignoring non-integer ASTROSTACK_BACKEND_CROSSOVER=%r", env_crossover)
    return params


def set_adaptive_params(*, crossover: int | None = None, enabled: bool | None = None) -> dict:
    """Tune the adaptive backend policy (process-wide defaults).

    ``crossover`` is the minimum element count for which the GPU is chosen
    when CuPy is available and the policy is enabled; ``enabled=False``
    disables size-based selection entirely (GPU whenever available).
    Returns the current parameter dict.
    """
    global _adaptive_params
    if crossover is not None:
        if not isinstance(crossover, int) or crossover < 1:
            raise ValueError("crossover must be a positive integer")
        _adaptive_params["crossover"] = crossover
    if enabled is not None:
        _adaptive_params["enabled"] = bool(enabled)
    return dict(_adaptive_params)


def adaptive_backend(shape: tuple[int, ...], mode: str = "auto") -> str:
    """Choose "cupy" or "cpu" for an operation on an array of ``shape``.

    ``mode`` is ``"auto"`` (policy), ``"cpu"`` or ``"cupy"`` (forced).
    Precedence: explicit mode > ``ASTROSTACK_GPU`` env override > adaptive
    policy (available CuPy + element count >= crossover) > CPU fallback.
    The policy only ever selects the GPU when CuPy is actually usable; it
    avoids the transfer/launch overhead on small arrays.
    """
    mode = str(mode).strip().lower()
    if mode not in ("auto", "cpu", "cupy"):
        raise ValueError("mode must be 'auto', 'cpu' or 'cupy'")
    if mode == "cpu":
        return "cpu"
    # Environment override (ASTROSTACK_GPU=0/1/auto) always wins.
    env_mode = _mode()
    if env_mode in ("0", "false", "off", "no", "cpu"):
        return "cpu"
    if env_mode in ("1", "true", "on", "yes", "gpu"):
        return "cupy" if gpu_available() else "cpu"
    if mode == "cupy":
        return "cupy" if gpu_available() else "cpu"
    # Adaptive default: prefer CPU for small workloads even when CUDA exists.
    if not gpu_available():
        return "cpu"
    params = _adaptive_env()
    count = 1
    for dim in shape:
        count *= int(dim)
    if not params["enabled"] or count >= params["crossover"]:
        backend = "cupy"
        logger.debug(
            "adaptive_backend: choosing cupy (elements=%d, crossover=%d, enabled=%s)",
            count, params["crossover"], params["enabled"],
        )
        return backend
    logger.debug(
        "adaptive_backend: choosing cpu (elements=%d < crossover=%d)",
        count, params["crossover"],
    )
    return "cpu"


def recommend_threads() -> int:
    """Recommend a CPU thread count (physical cores, best effort).

    ``ASTROSTACK_THREADS`` overrides when set.  Without psutil the count
    falls back to physical-core discovery via ``/proc/cpuinfo`` (Linux),
    then to ``os.cpu_count()`` (logical cores).
    """
    env_threads = os.environ.get("ASTROSTACK_THREADS")
    if env_threads is not None:
        try:
            return max(1, int(env_threads))
        except ValueError:
            pass
    try:
        import psutil  # type: ignore

        physical = psutil.cpu_count(logical=False)
        if physical:
            return max(1, int(physical))
    except Exception:
        pass
    try:
        physical_ids: set[tuple[str, str]] = set()
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            phys_id: str | None = None
            core_id: str | None = None
            for line in handle:
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                if key == "physical id":
                    phys_id = value
                elif key == "core id":
                    core_id = value
                elif key == "processor" and phys_id is not None and core_id is not None:
                    physical_ids.add((phys_id, core_id))
        if physical_ids:
            return max(1, len(physical_ids))
    except OSError:
        pass
    return max(1, os.cpu_count() or 1)


def backend_status() -> dict[str, object]:
    """Report available backends (CuPy GPU or CPU) plus adaptive policy."""
    cupy_info = get_device_info()
    params = _adaptive_env()
    return {
        "cupy_available": bool(cupy_info),
        "cupy": cupy_info,
        "selected": "cupy" if cupy_info else "cpu",
        "adaptive": {
            "enabled": params["enabled"],
            "crossover": params["crossover"],
            "recommended_threads": recommend_threads(),
        },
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
    allocate and release in a loop; without this guard fragmented free blocks
    stay cached in ``total_bytes()`` and starve CUDA ``memGetInfo()``. Yields a
    stats dict so the caller can emit telemetry (``freed`` = pool was drained).
    """
    stats = {"label": label, "used_mb": 0.0, "total_mb": 0.0, "freed": False}
    cp = _try_import()
    if cp is None:
        yield stats
        return
    pool = cp.get_default_memory_pool()
    before_used = float(pool.used_bytes()) / (1024 * 1024)
    before_total = float(pool.total_bytes()) / (1024 * 1024)
    try:
        yield stats
    finally:
        after_used = float(pool.used_bytes()) / (1024 * 1024)
        after_total = float(pool.total_bytes()) / (1024 * 1024)
        stats["used_mb"] = round(after_used, 1)
        stats["total_mb"] = round(after_total, 1)
        try:
            limit_fn = getattr(pool, "get_limit", None) or getattr(pool, "limit", None)
            cap = int((limit_fn() if limit_fn is not None else 0) or 0)
        except Exception:
            cap = 0
        free_cached_mb = max(0.0, after_total - after_used)
        over_cap = bool(cap and after_total > threshold * (cap / (1024 * 1024)) and after_total > before_total)
        over_used = bool(cap and after_used > threshold * (cap / (1024 * 1024)) and after_used > before_used)
        fragmented = free_cached_mb > 256.0 and after_total > 1024.0
        if over_cap or over_used or fragmented:
            pool.free_all_blocks()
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
    "adaptive_backend",
    "set_adaptive_params",
    "recommend_threads",
]

# Import GPU debayer if available
try:
    from astrostack.gpu.debayer_gpu import debayer_gpu
    __all__.append("debayer_gpu")
except ImportError:
    pass
