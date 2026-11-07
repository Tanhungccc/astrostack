"""Microbenchmark of the six op classes across the tile-size span (card 40 §2.2).

Protocol (digest 05 §4.4): warmup 1, GC off during timing, min-of-3, outputs
discarded, hard ``budget_s`` deadline checked between ops — over-budget ops
return ``None`` and never block startup.

GPU side is guarded by ``gpu.gpu_available()`` plus one throwaway
``CudaBackend()`` init before measuring: the import-time ~512 MiB pool cap
starves the batched prep unless production-style init re-tunes it to measured
free VRAM (probe_f50_parity.py:43-51 lesson).

Sizes span [tile_min, tile_max] elements: 512*512 (a 1 MiB f32 tile),
1024*1024 (a 4 MiB f32 tile — card 33 §4.2/§12.2 third probe size, sits
inside the 4M crossover band to sharpen the fit around the decision
boundary) and 2048*2048 (a 16 MiB f32 tile), matching the device.py tile
clamp [64, 2048] MiB at 4 B/sample.  The hard ``budget_s`` deadline is
checked between (op, size) probes, so the extra size can only truncate
later probes (which then stay ``None`` -> static crossover), never exceed
the budget.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np

from astrostack.perf import policy
from astrostack.perf.capability import Fingerprint, fingerprint_key

__all__ = [
    "OP_CLASSES",
    "SIZES",
    "CACHE_TTL_S",
    "DEFAULT_BUDGET_S",
    "bench_op",
    "run_all",
    "cache_path",
    "cache_fresh",
    "load_cache",
    "save_cache",
]

OP_CLASSES = (
    "elementwise",
    "reduction",
    "stencil_median",
    "fft_phase",
    "interp_warp",
    "combine_accum",
)
# Card 33 §4.2: third probe size 1024^2 (1,048,576 elements) — inside the 4M
# crossover band, sharpens the per-op linear/quadratic fit around the
# decision boundary at ~0.5 s of the 2 s probe budget (§12.2 gate: the hard
# deadline below keeps worst-case cost identical).
SIZES = (512 * 512, 1024 * 1024, 2048 * 2048)
CACHE_TTL_S = 7 * 24 * 3600.0
DEFAULT_BUDGET_S = 2.0
_CACHE_SCHEMA = 1


def _side(size: int) -> int:
    """Square side length for an element count (sizes are perfect squares)."""
    return max(1, int(round(size**0.5)))


def _cpu_op(op: str, a: np.ndarray) -> np.ndarray | float:
    """CPU (numpy) implementation; mirrors the migrated micro_prep.py ops."""
    if op == "elementwise":
        out = a * a
        out += 1.0
        return out
    if op == "reduction":
        return float(a.sum())
    if op == "stencil_median":
        # Cosmetic hot-pixel median stand-in: median of three shifted planes.
        return np.median(
            np.stack([a[:-2, :-2], a[1:-1, 1:-1], a[2:, 2:]]), axis=0
        )
    if op == "fft_phase":
        return np.fft.rfft2(a)
    if op == "interp_warp":
        # Bilinear half-pixel shift (registration warp's inner kernel).
        return 0.25 * (
            a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]
        )
    if op == "combine_accum":
        # Streaming tile accumulate: sum + sumsq planes, three frames.
        total = np.zeros_like(a)
        sumsq = np.zeros_like(a)
        for _ in range(3):
            total += a
            sumsq += a * a
        return total
    raise ValueError(f"unknown op {op!r}")


def _gpu_op(op: str, a, cp) -> object:
    """CuPy mirror of :func:`_cpu_op` (same math, device memory)."""
    if op == "elementwise":
        out = a * a
        out += 1.0
        return out
    if op == "reduction":
        return cp.asnumpy(a.sum())
    if op == "stencil_median":
        import cupy

        return cupy.median(
            cupy.stack([a[:-2, :-2], a[1:-1, 1:-1], a[2:, 2:]]), axis=0
        )
    if op == "fft_phase":
        return cp.fft.rfft2(a)
    if op == "interp_warp":
        return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
    if op == "combine_accum":
        total = cp.zeros_like(a)
        sumsq = cp.zeros_like(a)
        for _ in range(3):
            total += a
            sumsq += a * a
        return total
    raise ValueError(f"unknown op {op!r}")


def _min_of_3(fn, synchronize) -> float:
    """Warmup 1 + min-of-3 with GC off (digest 05 §4.4 protocol)."""
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        best = float("inf")
        for attempt in range(4):
            synchronize()
            start = time.perf_counter()
            fn()
            synchronize()
            elapsed = time.perf_counter() - start
            if attempt > 0:
                best = min(best, elapsed)
        return best
    finally:
        if gc_enabled:
            gc.enable()


def _gpu_ready() -> bool:
    try:
        from astrostack import gpu

        return bool(gpu.gpu_available())
    except Exception:
        return False


def _gpu_warm_pool() -> float:
    """Throwaway CudaBackend() init re-tunes the CuPy pool to free VRAM.

    Returns seconds spent (warmup, never counted as measurement).
    """
    start = time.perf_counter()
    try:
        from astrostack.backends import CudaBackend

        backend = CudaBackend()
        del backend
    except Exception:
        pass
    return time.perf_counter() - start


def bench_op(op: str, size: int, device: str) -> float | None:
    """Time one op/size/device; seconds, or None when skipped/unavailable."""
    if op not in OP_CLASSES:
        raise ValueError(f"unknown op {op!r}")
    side = _side(size)
    rng = np.random.default_rng(0)
    host = rng.standard_normal((side, side)).astype(np.float32)
    try:
        if device == "cpu":
            return _min_of_3(lambda: _cpu_op(op, host), lambda: None)
        if device in ("cuda", "gpu"):
            from astrostack.gpu import get_cupy

            cp = get_cupy()
            dev = cp.asarray(host)
            return _min_of_3(
                lambda: _gpu_op(op, dev, cp),
                lambda: cp.cuda.get_current_stream().synchronize(),
            )
    except Exception:
        return None
    raise ValueError(f"unknown device {device!r}")


def cache_path() -> Path:
    """Microbench cache location: ``<perf_dir>/microbench.json`` (card 40 §5)."""
    return policy.perf_dir() / "microbench.json"


def cache_fresh() -> bool:
    """True when a cache file exists and is within TTL (fingerprint-agnostic).

    Used by :func:`policy.auto_enabled` when no fingerprint is supplied (the
    CLI's zero-arg ``auto`` telemetry line): it cannot verify the fingerprint
    key match, so it is an optimistic approximation — real routing decisions
    always go through :func:`load_cache`, which checks the key.
    """
    path = cache_path()
    try:
        return path.is_file() and (time.time() - path.stat().st_mtime) <= CACHE_TTL_S
    except Exception:
        return False


def load_cache(fp: Fingerprint) -> dict | None:
    """Fresh (TTL 7 d) results for this exact fingerprint, else None.

    Corrupt JSON, a stale mtime, or a different fingerprint is a miss — never
    an exception.
    """
    path = cache_path()
    try:
        if not path.is_file():
            return None
        if time.time() - path.stat().st_mtime > CACHE_TTL_S:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("schema") != _CACHE_SCHEMA:
        return None
    if data.get("key") != fingerprint_key(fp):
        return None
    results = data.get("results")
    return results if isinstance(results, dict) else None


def save_cache(fp: Fingerprint, results: dict) -> None:
    """Persist results atomically; best-effort (read-only perf_dir is a miss)."""
    path = cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": _CACHE_SCHEMA,
            "key": fingerprint_key(fp),
            "saved_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "results": results,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def run_all(fp: Fingerprint, budget_s: float = DEFAULT_BUDGET_S) -> dict:
    """Bench every op x size on both devices under ``budget_s``.

    Cache-aware: a fresh cache for this fingerprint short-circuits to the
    stored results (no probe runs).  Over-budget ops stay ``None``.
    """
    cached = load_cache(fp)
    if cached is not None:
        return cached
    results: dict = {
        op: {str(size): {"cpu_s": None, "gpu_s": None} for size in SIZES}
        for op in OP_CLASSES
    }
    gpu_ok = _gpu_ready()
    if gpu_ok:
        _gpu_warm_pool()  # pool re-tune counted as warmup, not measurement
    deadline = time.perf_counter() + max(0.0, float(budget_s))
    for op in OP_CLASSES:
        for size in SIZES:
            if time.perf_counter() >= deadline:
                break
            results[op][str(size)]["cpu_s"] = bench_op(op, size, "cpu")
            if gpu_ok and time.perf_counter() < deadline:
                results[op][str(size)]["gpu_s"] = bench_op(op, size, "cuda")
    save_cache(fp, results)
    return results
