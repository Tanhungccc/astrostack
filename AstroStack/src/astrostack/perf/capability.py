"""Hardware/software capability fingerprint for the perf subsystem (card 40 §2.1).

Every probe is individually guarded: a failing probe degrades that one field
(``None`` / ``"unknown"``) and never raises.  The fingerprint is the cache key
for microbench results and the input to ``policy.resolve_tier``.

DIMM probe order (measured 2026-11-07, Windows build 26300): the ``wmi`` PyPI
module is not installed, ``wmic.exe`` was removed from this OS, and PowerShell
``Get-CimInstance Win32_PhysicalMemory`` works.  So: ``wmi`` pkg (if a user
installs it) -> PowerShell CIM subprocess -> unknown.  No hard dependency is
added; psutil is already a project dependency.

Sources reused (never duplicated): ``device.detect_device`` for RAM, the
``gpu`` package for the GPU payload / unavailable reason, and the
``gpu.recommend_threads`` physical-core trick as a psutil fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass

__all__ = ["Fingerprint", "collect_fingerprint", "fingerprint_key", "disk_kind"]

# Environment captured verbatim into the fingerprint: the BLAS/Numba pins plus
# every ASTROSTACK knob that can change scheduling decisions (existing knobs
# keep their semantics; ASTROSTACK_IMPL_* per-op overrides are added below).
_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "ASTROSTACK_GPU",
    "ASTROSTACK_CUDA_BATCH",
    "ASTROSTACK_ADAPTIVE",
    "ASTROSTACK_BACKEND_CROSSOVER",
    "ASTROSTACK_THREADS",
    "ASTROSTACK_MAX_OPEN",
    "ASTROSTACK_FFT",
    "ASTROSTACK_PERF_AUTO",
    "ASTROSTACK_PERF_DIR",
)

_LIB_NAMES = ("numpy", "numba", "cupy", "onnxruntime")

# Volatile gpu-payload fields excluded from fingerprint_key (card 33 §4.6):
# free_mb is a live metric (changes with any other CUDA process or a prior
# pool init), not machine identity — hashing it guaranteed cache misses.
_VOLATILE_GPU_KEYS = frozenset({"free_mb"})


@dataclass(frozen=True)
class Fingerprint:
    """Immutable capability snapshot; the microbench/planner cache key."""

    cpu_model: str
    cores_physical: int
    cores_logical: int
    ram_total_mb: int
    dimm_count: int | None
    dimm_speed_mts: int | None
    channel_estimate: str  # "single" | "dual" | "unknown"
    gpu: dict | None  # gpu.get_device_info() payload, None when CPU-only
    gpu_unavailable_reason: str | None
    libs: dict  # numpy/numba/cupy/onnxruntime versions + ORT providers
    env: dict  # BLAS/OMP/NUMBA pins + ASTROSTACK_* knobs (see _ENV_KEYS)


def _probe_cpu_model() -> str:
    try:
        model = platform.processor() or ""
    except Exception:
        model = ""
    return model or platform.machine() or "unknown"


def _probe_cores_physical() -> int:
    # psutil first (authoritative); fall back to the gpu.recommend_threads
    # physical-core trick (psutil -> /proc/cpuinfo -> os.cpu_count, gpu/
    # __init__.py:440-480).  NOTE: recommend_threads also honours the
    # ASTROSTACK_THREADS env override, which is acceptable here because the
    # env vars are fingerprinted separately so the key stays consistent.
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        if physical:
            return max(1, int(physical))
    except Exception:
        pass
    try:
        from astrostack.gpu import recommend_threads

        return max(1, int(recommend_threads()))
    except Exception:
        pass
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:
        return 1


def _probe_ram_total_mb() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total / (1024 * 1024))
    except Exception:
        pass
    try:
        from astrostack.device import detect_device

        return int(detect_device().get("ram_mb") or 0)
    except Exception:
        return 0


def _probe_dimms_wmi() -> tuple[int | None, int | None]:
    """DIMM count/speed via the optional ``wmi`` PyPI package."""
    import wmi  # noqa: F401  (optional dependency; ImportError is expected)

    rows = wmi.WMI().Win32_PhysicalMemory()
    speeds = [int(r.Speed) for r in rows if r.Speed and int(r.Speed) > 0]
    return len(rows), (min(speeds) if speeds else None)


def _probe_dimms_powershell() -> tuple[int | None, int | None]:
    """DIMM count/speed via PowerShell CIM (wmic is gone on build 26300)."""
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_PhysicalMemory | "
        "Select-Object Capacity,Speed | ConvertTo-Json -Compress",
    ]
    out = subprocess.run(  # noqa: S603 - fixed argv, no shell
        cmd, capture_output=True, text=True, timeout=15, check=False
    )
    text = (out.stdout or "").strip()
    if not text or out.returncode != 0:
        return None, None
    data = json.loads(text)
    rows = data if isinstance(data, list) else [data]
    speeds = []
    for row in rows:
        try:
            speed = int(row.get("Speed") or 0)
        except (TypeError, ValueError):
            continue
        if speed > 0:
            speeds.append(speed)
    return len(rows), (min(speeds) if speeds else None)


def _probe_dimms() -> tuple[int | None, int | None, str]:
    """(count, speed_mts, channel_estimate); every failure degrades to None."""
    for probe in (_probe_dimms_wmi, _probe_dimms_powershell):
        try:
            count, speed = probe()
        except Exception:
            continue
        if count:
            channel = "single" if count == 1 else ("dual" if count == 2 else "unknown")
            return count, speed, channel
    return None, None, "unknown"


def _probe_gpu() -> tuple[dict | None, str | None]:
    """GPU payload + unavailable reason; None-safe on CPU-only hosts.

    ``gpu_unavailable_reason()`` is the authoritative reason (it carries the
    gpu package's internal import error); the exception string is only used
    when that accessor itself fails.
    """
    try:
        from astrostack import gpu
    except Exception as exc:
        return None, str(exc)
    info: dict | None = None
    info_error: str | None = None
    try:
        info = dict(gpu.get_device_info()) or None
    except Exception as exc:
        info_error = str(exc)
    try:
        reason = gpu.gpu_unavailable_reason()
    except Exception as exc:
        reason = info_error or str(exc)
    if info is None and not reason:
        reason = info_error
    return info, reason


def _probe_libs() -> dict:
    libs: dict = {}
    for name in _LIB_NAMES:
        try:
            from importlib.metadata import version

            libs[name] = version(name)
        except Exception:
            libs[name] = None
    libs["onnxruntime_providers"] = None
    try:
        import onnxruntime

        libs["onnxruntime_providers"] = list(onnxruntime.get_available_providers())
    except Exception:
        pass
    return libs


def _probe_env() -> dict:
    env = {key: os.environ.get(key) for key in _ENV_KEYS}
    for key, value in os.environ.items():
        if key.startswith("ASTROSTACK_IMPL_"):
            env[key] = value
    return env


def collect_fingerprint() -> Fingerprint:
    """Collect the fully guarded capability snapshot (never raises).

    Every probe is wrapped so a missing psutil / wmi package, a removed
    wmic.exe, an unavailable GPU or a failing PowerShell CIM call degrades
    that single field instead of failing the collection.
    """
    dimm_count, dimm_speed, channel = _probe_dimms()
    gpu, gpu_reason = _probe_gpu()
    return Fingerprint(
        cpu_model=_probe_cpu_model(),
        cores_physical=_probe_cores_physical(),
        cores_logical=max(1, os.cpu_count() or 1),
        ram_total_mb=_probe_ram_total_mb(),
        dimm_count=dimm_count,
        dimm_speed_mts=dimm_speed,
        channel_estimate=channel,
        gpu=gpu,
        gpu_unavailable_reason=gpu_reason,
        libs=_probe_libs(),
        env=_probe_env(),
    )


def fingerprint_key(fp: Fingerprint) -> str:
    """sha256 of the canonical keyed payload — the microbench/planner cache key.

    Card 33 §4.6 (critical cache-key fix): the key must use STABLE identity
    only.  Two fingerprint fields are volatile live state, not machine
    identity, and must never enter the key:

    - ``gpu.free_mb`` — captured at probe time (gpu/__init__.py memGetInfo);
      any other CUDA process or a prior pool init changes it, so hashing it
      churned the key on every tick and guaranteed microbench cache misses.
    - ``gpu_unavailable_reason`` — a free-form string that may embed runtime
      error text (cupy import tracebacks).  GPU presence itself stays keyed
      through the ``gpu`` payload being ``None`` vs a populated dict.

    Both are still stored on the Fingerprint (and in the microbench cache
    record) for display/telemetry; they are simply excluded from the keyed
    payload.  What remains keyed is stable identity: CPU model/cores, RAM,
    DIMM layout, the gpu dict minus ``free_mb`` (name, total_mb, CC, cupy
    version), library versions and the pinned env vars.
    """
    payload = asdict(fp)
    gpu = payload.get("gpu")
    if isinstance(gpu, dict):
        payload["gpu"] = {
            key: value for key, value in gpu.items() if key not in _VOLATILE_GPU_KEYS
        }
    payload.pop("gpu_unavailable_reason", None)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_DISK_KIND_CACHE: dict[str, str] = {}


def disk_kind(path: str | None = None) -> str:
    """"ssd"|"unknown" for the drive hosting ``path`` (default: cwd), cached.

    Windows: PowerShell Get-Partition/Get-Disk/Get-PhysicalDisk MediaType;
    POSIX: /sys/block/*/queue/rotational == 0.  Anything else -> "unknown".
    """
    target = os.path.abspath(path or os.getcwd())
    drive = os.path.splitdrive(target)[0].upper() or "?"
    if drive in _DISK_KIND_CACHE:
        return _DISK_KIND_CACHE[drive]
    kind = "unknown"
    try:
        if os.name == "nt":
            if drive:
                letter = drive.rstrip(":").lower()
                cmd = [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-PhysicalDisk | Where-Object DeviceId -eq "
                    f"(Get-Partition -DriveLetter {letter} | Get-Disk).Number"
                    ").MediaType",
                ]
                out = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    cmd, capture_output=True, text=True, timeout=15, check=False
                )
                if "ssd" in (out.stdout or "").strip().lower():
                    kind = "ssd"
        else:
            import glob

            for candidate in glob.glob("/sys/block/*/queue/rotational"):
                with open(candidate, encoding="ascii") as handle:
                    if handle.read().strip() == "0":
                        kind = "ssd"
                        break
    except Exception:
        kind = "unknown"
    _DISK_KIND_CACHE[drive] = kind
    return kind
