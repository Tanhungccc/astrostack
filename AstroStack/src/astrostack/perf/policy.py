"""Performance policy: tier resolution + decision log (card 40 §2.5).

Tier thresholds are frozen from digest 05 §4.7:

- ``gpu-full``    : GPU probe passed AND free VRAM >= 6144 MB.
- ``gpu-lowmem``  : GPU probe passed with free VRAM < 6144 MB (the "<4 GB or
                    >=2 OOM halvings" signal is runtime state; in v1 the
                    fingerprint-only resolver treats every non-full GPU as
                    lowmem, which is the conservative direction — mid-run OOM
                    halvings stay inside fits_stack's existing adaptive path).
- ``cpu-multi``   : no GPU, >= 8 physical cores AND >= 8 GB RAM.
- ``cpu-small``   : everything else (<=4 cores / RAM < 8 GB / the 5-7-core gap,
                    resolved conservatively to cpu-small).

A forced-but-unavailable backend raises :class:`PolicyError` (no silent
fallback) — mirroring the existing ``ASTROSTACK_GPU=1`` RuntimeError in
``gpu/__init__.py`` ("ASTROSTACK_GPU=1 but CUDA is unavailable").
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

__all__ = ["PolicyError", "resolve_tier", "perf_dir", "auto_enabled", "log_decision"]

_TIER_GPU_FULL_FREE_MB = 6144
_TIER_CPU_MULTI_PHYS_CORES = 8
_TIER_MIN_RAM_MB = 8192

TIERS = ("gpu-full", "gpu-lowmem", "cpu-multi", "cpu-small")


class PolicyError(RuntimeError):
    """A forced backend/impl is unavailable — never silently degraded."""


def resolve_tier(fp) -> str:
    """Map a capability fingerprint to one of the four frozen tiers."""
    gpu = fp.gpu or {}
    if gpu:
        free_mb = int(gpu.get("free_mb") or 0)
        return "gpu-full" if free_mb >= _TIER_GPU_FULL_FREE_MB else "gpu-lowmem"
    physical = int(fp.cores_physical or fp.cores_logical or 1)
    if physical >= _TIER_CPU_MULTI_PHYS_CORES and int(fp.ram_total_mb or 0) >= _TIER_MIN_RAM_MB:
        return "cpu-multi"
    return "cpu-small"


def perf_dir() -> Path:
    """Perf state directory (microbench cache, decision log).

    ``ASTROSTACK_PERF_DIR`` wins; default ``~/.astrostack/perf`` with the
    Windows convention ``%LOCALAPPDATA%\\astrostack\\perf`` (card 40 §5).
    """
    env = os.environ.get("ASTROSTACK_PERF_DIR")
    if env:
        return Path(env)
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / "astrostack" / "perf"
    return Path.home() / ".astrostack" / "perf"


def auto_enabled() -> bool:
    """True only when ``ASTROSTACK_PERF_AUTO=1`` (auto-routing is OFF by default)."""
    return os.environ.get("ASTROSTACK_PERF_AUTO", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def log_decision(event: dict, decision_dir: Path | None = None) -> None:
    """Append one JSON line per decision to ``<perf_dir>/decisions.jsonl``.

    Best-effort like ``fits_stack._telemetry``: a read-only disk must never
    fail a stack.  The decision itself is always returned/raised in-band by
    the caller, so a dropped log line cannot create a silent fallback — it
    only loses observability.
    """
    try:
        directory = Path(decision_dir) if decision_dir is not None else perf_dir()
        directory.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
        with (directory / "decisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass
