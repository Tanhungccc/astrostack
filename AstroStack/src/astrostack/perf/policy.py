"""Performance policy: tier resolution + auto-routing gate + decision log.

Auto-routing gate (plan v5 item 9 rollout, card 33 §4.1/§8 safe semantics):

- ``ASTROSTACK_PERF_AUTO=1``  — forced ON (explicit opt-in; probe runs on a
  cold cache exactly as card 33 §4.1 preflight prescribes).
- ``ASTROSTACK_PERF_AUTO=0``  — hard OFF; routing stays at the static
  crossover rules; env per-op overrides are still honoured.
- unset (default)             — **cache-gated auto**: ON only when a valid
  microbench cache already exists for this fingerprint.  The first run for a
  fingerprint COLLECTS the probe (bounded ``budget_s=2.0``, card 33 §4.1)
  and logs it, but routing is NOT flipped for that run ("first run = collect
  + log, no behavior flip"); the switch applies from the next run, so no
  backend ever changes mid-run (card 33 §3(e)).

A forced-but-unavailable backend raises :class:`PolicyError` (no silent
fallback) — mirroring the existing ``ASTROSTACK_GPU=1`` RuntimeError in
``gpu/__init__.py`` ("ASTROSTACK_GPU=1 but CUDA is unavailable").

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
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

__all__ = [
    "PolicyError",
    "resolve_tier",
    "perf_dir",
    "auto_mode",
    "auto_enabled",
    "reset_auto_collect",
    "log_decision",
]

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


_AUTO_ON_WORDS = ("1", "true", "on", "yes")
_AUTO_OFF_WORDS = ("0", "false", "off", "no")

# Fingerprints whose first-run probe was already collected in this process:
# the collect must happen once, and routing must NOT flip on for the rest of
# that run (card 33 §3(e): decisions resolved once per run; a mid-run flip
# would invalidate --resume tile ownership).  Cleared between runs by
# :func:`reset_auto_collect` (called from registry.begin_run).
_AUTO_COLLECTED: set[str] = set()


def auto_mode() -> str:
    """``"on" | "off" | "auto"`` from ``ASTROSTACK_PERF_AUTO`` (unset = auto)."""
    raw = (os.environ.get("ASTROSTACK_PERF_AUTO") or "").strip().lower()
    if raw in _AUTO_ON_WORDS:
        return "on"
    if raw in _AUTO_OFF_WORDS:
        return "off"
    return "auto"


def auto_enabled(fp=None) -> bool:
    """May probe-gated auto-routing run?  (Safe default-ON semantics.)

    ``ASTROSTACK_PERF_AUTO`` wins over everything (plan item 9, T4): ``0``
    disables unconditionally, ``1`` forces on.  Unset means cache-gated auto:
    on only when a valid microbench cache already exists for this
    fingerprint; a cold cache triggers the bounded first-run collect (card 33
    §4.1, ``budget_s=2.0``) and returns False so the current run's routing is
    untouched ("first run = collect + log, no behavior flip") — the probe
    results are consumed from the next run on.

    With ``fp=None`` (the CLI's zero-arg telemetry call) the cache is checked
    by TTL only — an approximation that cannot verify the fingerprint key;
    real routing decisions always pass a fingerprint.
    """
    mode = auto_mode()
    if mode == "off":
        return False
    if mode == "on":
        return True
    # env unset — cache-gated auto (never probe-route a first run).
    if fp is None:
        from astrostack.perf import microbench  # lazy: microbench imports policy

        return microbench.cache_fresh()
    from astrostack.perf.capability import fingerprint_key
    from astrostack.perf import microbench

    key = fingerprint_key(fp)
    if key in _AUTO_COLLECTED:
        return False
    if microbench.load_cache(fp) is not None:
        return True
    # First run for this fingerprint: collect + log, no behavior flip.
    _AUTO_COLLECTED.add(key)
    try:
        microbench.run_all(fp, budget_s=microbench.DEFAULT_BUDGET_S)
        result = "collected"
    except Exception as exc:  # probe failures must never fail a stack
        result = f"collect_failed: {exc}"
    log_decision(
        {
            "event": "perf_auto_collect",
            "result": result,
            "routing": "deferred to next run (first-run no-flip)",
        }
    )
    return False


def reset_auto_collect() -> None:
    """Forget this process's first-run collects (call at each run start).

    After a run scoped by ``registry.begin_run()`` the freshly collected
    cache is valid, so the NEXT run may route from it (card 33 §8 "decision
    flapping: hysteresis + per-run freeze => at most one switch per pair of
    runs").
    """
    _AUTO_COLLECTED.clear()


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
