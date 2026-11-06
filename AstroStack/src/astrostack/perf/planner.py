"""Run planner: frozen tile/batch/worker plan per tier (card 40 §2.4).

v1 is **log-only**: ``plan()`` output is recorded (decision log + bench
harness header) but ``stack_fits`` keeps its ``adaptive_config`` resolution
(fits_stack.py:4321-4339) until the P1-P7 scheduler item (digest 37 item 9).

The base tile mirrors ``device.calculate_optimal_tile_size`` (device.py:217-265)
— same 0.90-of-available target, same ``_STAGE_WEIGHTS`` working-set weights
(read via getattr at call time), same [64, 2048] MiB clamp — but computed from
the *fingerprint's* RAM/VRAM numbers instead of a live probe, so a plan is
reproducible from the fingerprint alone (frozen-grid requirement: same inputs
-> identical grid, no wall-clock or free-memory jitter).  The live-probing
original remains the production sizing path.

Tier adjustments (digest 05 §4.7):
- gpu-full   : tile rows clamped to [1024, 2048] px, batch <= 8 (the pinned
               ``ASTROSTACK_CUDA_BATCH`` ceiling, backends.py:651-653);
- gpu-lowmem : batch <= 4, smaller rows clamped to [512, 1024] px;
- cpu-multi  : workers = min(8, physical-1), OPENBLAS pinned to 1 upstream;
- cpu-small  : tile clamped to [64, 256] MiB, workers = logical cores.

Row-byte model: a combine tile accumulator holds sum + sumsq + count planes,
i.e. 12 B/sample for float32 data (sentinel/extra buffers are covered by the
stage weights, mirroring device.py's weight comments).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from astrostack.perf import policy
from astrostack.perf.capability import Fingerprint

__all__ = ["Plan", "plan"]

_TILE_MB_MIN, _TILE_MB_MAX = 64, 2048  # device.py:213-214 clamps
_CPU_SMALL_TILE_MB_MAX = 256
_GPU_FULL_ROWS = (1024, 2048)
_GPU_LOWMEM_ROWS = (512, 1024)
_BYTES_PER_SAMPLE = 4  # float32
_ACC_PLANES = 3  # sum + sumsq + count


@dataclass(frozen=True)
class Plan:
    """Frozen run plan; the CPU fallback grid is precomputed for --resume."""

    device_mode: str  # "cuda" | "cpu"
    tile_mb: int
    batch: int
    workers: int
    pinned_slab_bytes: int
    grid: tuple[int, int]  # (rows_per_tile, cols_per_tile)
    cpu_fallback_grid: tuple[int, int]


def _stage_weight(stages: tuple[str, ...]) -> float:
    """Summed working-set weight from device._STAGE_WEIGHTS (call-time read)."""
    try:
        from astrostack import device as _device

        weights = getattr(_device, "_STAGE_WEIGHTS", {})
    except Exception:
        weights = {}
    return 1.0 + sum(float(weights.get(str(s), 0.0)) for s in stages)


def _tile_bytes(tile_mb: float) -> int:
    return int(tile_mb * 1024 * 1024)


def _rows_for(tile_mb: float, width: int, height: int, clamp: tuple[int, int] | None) -> int:
    row_bytes = max(1, width * _BYTES_PER_SAMPLE * _ACC_PLANES)
    rows = max(1, _tile_bytes(tile_mb) // row_bytes)
    if rows > height:
        rows = height
    if clamp is not None:
        rows = max(clamp[0], min(clamp[1], rows))
    return rows


def _base_tile_mb(fp: Fingerprint, tier: str, stages: tuple[str, ...]) -> float:
    """Fingerprint-mirror of calculate_optimal_tile_size (0.9 * avail / weight)."""
    if tier.startswith("gpu"):
        gpu = fp.gpu or {}
        available = float(gpu.get("free_mb") or 0.0)
        if available <= 0:
            available = float(gpu.get("total_mb") or 0.0) * 0.60
    else:
        available = float(fp.ram_total_mb or 0)
    if available <= 0:
        available = 1024.0
    target = 0.90 * available / _stage_weight(stages)
    return float(max(_TILE_MB_MIN, min(_TILE_MB_MAX, int(target))))


def plan(
    frame_shape: tuple[int, int],
    n_frames: int,
    stages: tuple[str, ...],
    fp: Fingerprint,
    bench: dict | None = None,
) -> Plan:
    """Build the frozen plan for one run (log-only in v1; never enforced)."""
    del bench  # reserved for the P1+ scheduler's probed tile/batch model
    try:
        height, width = (int(frame_shape[0]), int(frame_shape[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(
            f"frame_shape must be a (height, width) pair, got {frame_shape!r}."
        ) from exc
    if height <= 0 or width <= 0:
        raise ValueError(f"frame_shape must be positive, got {(height, width)!r}.")
    if int(n_frames) < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames!r}.")

    tier = policy.resolve_tier(fp)
    tile_mb = _base_tile_mb(fp, tier, stages)
    logical = max(1, int(fp.cores_logical or 1))
    physical = max(1, int(fp.cores_physical or logical))

    if tier == "gpu-full":
        device_mode, batch = "cuda", 8
        workers = min(8, max(1, logical - 1))  # GPU batch reader cap (:4423)
        grid_rows = _rows_for(tile_mb, width, height, _GPU_FULL_ROWS)
    elif tier == "gpu-lowmem":
        device_mode, batch = "cuda", 4
        workers = min(8, max(1, logical - 1))
        grid_rows = _rows_for(tile_mb, width, height, _GPU_LOWMEM_ROWS)
    elif tier == "cpu-multi":
        device_mode, batch = "cpu", 1
        workers = min(8, max(1, physical - 1))
        grid_rows = _rows_for(tile_mb, width, height, None)
        tile_mb = float(min(_TILE_MB_MAX, max(_TILE_MB_MIN, int(tile_mb))))
    else:  # cpu-small
        device_mode, batch = "cpu", 1
        workers = logical
        tile_mb = float(min(_CPU_SMALL_TILE_MB_MAX, max(_TILE_MB_MIN, int(tile_mb))))
        grid_rows = _rows_for(tile_mb, width, height, None)

    # CPU fallback grid: RAM-derived tile under the CPU-tier rules, always
    # present so --resume across a device switch keeps tile ownership (R13).
    ram_available = float(fp.ram_total_mb or 0) or 1024.0
    cpu_tile_mb = max(
        _TILE_MB_MIN,
        min(
            _CPU_SMALL_TILE_MB_MAX if tier == "cpu-small" else _TILE_MB_MAX,
            int(0.90 * ram_available / _stage_weight(stages)),
        ),
    )
    fallback_rows = _rows_for(cpu_tile_mb, width, height, None)

    pinned = (
        batch * grid_rows * width * _BYTES_PER_SAMPLE * _ACC_PLANES
        if device_mode == "cuda"
        else 0
    )
    plan_obj = Plan(
        device_mode=device_mode,
        tile_mb=int(tile_mb),
        batch=batch,
        workers=workers,
        pinned_slab_bytes=int(pinned),
        grid=(grid_rows, width),
        cpu_fallback_grid=(fallback_rows, width),
    )
    policy.log_decision(
        {
            "event": "perf_plan",
            "tier": tier,
            "n_frames": int(n_frames),
            "stages": list(stages),
            **asdict(plan_obj),
        }
    )
    return plan_obj
