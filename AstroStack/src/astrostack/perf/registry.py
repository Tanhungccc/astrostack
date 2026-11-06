"""Implementation registry: CPU/GPU decision per op id (card 40 §2.3).

Frozen precedence (digest 05 §4.5):

1. explicit env override — per-op ``ASTROSTACK_IMPL_<OP>`` then the global
   ``ASTROSTACK_GPU`` — always wins;
2. per-op registry override (:func:`set_override`);
3. probed model — GPU iff ``t_gpu(n) + transfer(n) < t_cpu(n) / 1.2`` with
   ``transfer(n) = n * 4 B * 2 / 10 GB/s`` (PCIe 3.0 x16 round trip, both
   directions);
4. static 4M-element crossover (the existing ``adaptive_backend`` default,
   ``gpu/__init__.py`` ``_ADAPTIVE_DEFAULTS["crossover"]``; env
   ``ASTROSTACK_BACKEND_CROSSOVER`` still overrides — semantics untouched);
5. CPU numpy default.

Auto-routing is OFF by default: rules 3-4 only run when
``ASTROSTACK_PERF_AUTO=1`` (:func:`policy.auto_enabled`); rules 1-2 are
explicit user overrides and stay honoured.  Small ops (< crossover, 4M
elements by default) are never routed to GPU from policy.  Every decision is
logged via :func:`policy.log_decision`.  A forced-but-unavailable backend
raises :class:`policy.PolicyError` — no silent fallback.

Hysteresis: re-evaluation happens only between runs; a switch away from the
recorded current backend requires the challenger to win >1.2x in two
consecutive recorded results (persisted in ``<perf_dir>/hysteresis.json``).
``ASTROSTACK_CUDA_BATCH`` is untouched — batch partitioning stays the
reproducibility contract.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

from astrostack.perf import policy
from astrostack.perf.capability import Fingerprint

__all__ = ["Decision", "select_impl", "set_override", "clear_overrides", "record_run_result"]

# transfer model: float32 (4 B) x 2 directions over a conservative 10 GB/s
# PCIe 3.0 x16 link.
_PCIE_BYTES_PER_ELEMENT = 4 * 2
_PCIE_BYTES_PER_SECOND = 10.0e9
_PROBE_WIN_MARGIN = 1.2
_HYSTERESIS_WINS_REQUIRED = 2
_DEFAULT_CROSSOVER = 4_000_000  # gpu/_ADAPTIVE_DEFAULTS["crossover"]

_GPU_WORDS = {"gpu", "cuda", "cupy", "1", "true", "on", "yes"}
_CPU_WORDS = {"cpu", "numpy", "0", "false", "off", "no"}


@dataclass(frozen=True)
class Decision:
    """One routing decision: what to use and which rule decided it."""

    op_id: str
    impl: str  # concrete implementation id ("numpy" | "cupy")
    backend: str  # "cpu" | "gpu"
    rule: str  # env | override | probe | crossover | default
    reason: str


_OVERRIDES: dict[str, str] = {}


def set_override(op_id: str, backend: str) -> None:
    """Register a per-op backend override (precedence 2)."""
    _OVERRIDES[op_id] = _normalize_backend(backend, f"override for {op_id!r}")


def clear_overrides() -> None:
    _OVERRIDES.clear()


def _normalize_backend(word: str, context: str) -> str:
    value = str(word).strip().lower()
    if value in _GPU_WORDS:
        return "gpu"
    if value in _CPU_WORDS:
        return "cpu"
    raise policy.PolicyError(f"unknown backend {word!r} for {context}")


def _env_key(op_id: str) -> str:
    return "ASTROSTACK_IMPL_" + re.sub(r"[^A-Za-z0-9]", "_", op_id).upper()


def _crossover() -> int:
    raw = os.environ.get("ASTROSTACK_BACKEND_CROSSOVER")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _DEFAULT_CROSSOVER


def _pick_timing(op_id: str, n_elements: int, bench: dict) -> tuple | None:
    """(cpu_s, gpu_s) at the smallest recorded size >= n (else the largest)."""
    entry = (bench or {}).get(op_id)
    if not isinstance(entry, dict):
        return None
    sizes = []
    for key, value in entry.items():
        try:
            sizes.append((int(key), value))
        except (TypeError, ValueError):
            continue
    if not sizes:
        return None
    sizes.sort()
    for _size, value in sizes:
        if _size >= n_elements:
            chosen = value
            break
    else:
        chosen = sizes[-1][1]
    if not isinstance(chosen, dict):
        return None
    return chosen.get("cpu_s"), chosen.get("gpu_s")


def _proposed_by_probe(op_id: str, n_elements: int, bench: dict) -> str | None:
    timings = _pick_timing(op_id, n_elements, bench)
    if not timings:
        return None
    cpu_s, gpu_s = timings
    if not cpu_s or not gpu_s or cpu_s <= 0 or gpu_s <= 0:
        return None
    transfer_s = n_elements * _PCIE_BYTES_PER_ELEMENT / _PCIE_BYTES_PER_SECOND
    return "gpu" if (gpu_s + transfer_s) < cpu_s / _PROBE_WIN_MARGIN else "cpu"


def _hys_path():
    return policy.perf_dir() / "hysteresis.json"


def _load_hys() -> dict:
    try:
        return json.loads(_hys_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_hys(state: dict) -> None:
    try:
        _hys_path().parent.mkdir(parents=True, exist_ok=True)
        _hys_path().write_text(json.dumps(state), encoding="utf-8")
    except Exception:
        pass


def record_run_result(op_id: str, backend: str, seconds: float) -> None:
    """Record one measured result; maintains the hysteresis win counters."""
    which = _normalize_backend(backend, "record_run_result")
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return
    if seconds <= 0:
        return
    state = _load_hys()
    entry = state.get(op_id) if isinstance(state.get(op_id), dict) else {}
    last = entry.get("last") if isinstance(entry.get("last"), dict) else {}
    other = "cpu" if which == "gpu" else "gpu"
    other_s = last.get(other)
    if which == entry.get("challenger") or entry.get("challenger") is None:
        if other_s and other_s > 0 and other_s / seconds > _PROBE_WIN_MARGIN:
            entry["wins"] = int(entry.get("wins") or 0) + 1
        else:
            entry["wins"] = 0
        entry["challenger"] = which
    last[which] = seconds
    entry["last"] = last
    if int(entry.get("wins") or 0) >= _HYSTERESIS_WINS_REQUIRED:
        entry["current"] = which
        entry["wins"] = 0
        entry["challenger"] = None
    state[op_id] = entry
    _save_hys(state)


def _hysteresis_gate(op_id: str, proposed: str) -> str:
    """Block a switch away from the recorded current backend until it wins."""
    entry = _load_hys().get(op_id)
    if isinstance(entry, dict) and entry.get("current") in ("cpu", "gpu"):
        return str(entry["current"])
    return proposed


def select_impl(op_id: str, n_elements: int, fp: Fingerprint, bench: dict | None = None) -> Decision:
    """Resolve the backend for one op; never silent, always logged."""
    gpu_present = bool(fp.gpu)
    backend: str | None = None
    rule = "default"
    reason = ""

    env_impl = os.environ.get(_env_key(op_id))
    env_gpu = (os.environ.get("ASTROSTACK_GPU") or "").strip().lower()
    if env_impl:
        backend = _normalize_backend(env_impl, _env_key(op_id))
        rule, reason = "env", f"{_env_key(op_id)}={env_impl}"
    elif env_gpu:
        backend = _normalize_backend(env_gpu, "ASTROSTACK_GPU")
        rule, reason = "env", f"ASTROSTACK_GPU={env_gpu}"
    elif op_id in _OVERRIDES:
        backend = _OVERRIDES[op_id]
        rule, reason = "override", f"registry override -> {backend}"
    elif policy.auto_enabled():
        backend = _proposed_by_probe(op_id, int(n_elements), bench or {})
        if backend is not None:
            gated = _hysteresis_gate(op_id, backend)
            rule = "probe"
            reason = f"probed model -> {backend}"
            if gated != backend:
                reason += f" (hysteresis holds current {gated})"
            backend = gated
        elif int(n_elements) >= _crossover() and gpu_present:
            backend, rule = "gpu", "crossover"
            reason = f"n={n_elements} >= crossover {_crossover()}"
        else:
            backend = "cpu"
            rule = "default" if not gpu_present else "crossover"
            reason = (
                "no GPU available"
                if not gpu_present
                else f"n={n_elements} < crossover {_crossover()}"
            )
    else:
        backend = "cpu"
        rule = "default"
        reason = "ASTROSTACK_PERF_AUTO not set (auto-routing off)"

    if backend == "gpu" and not gpu_present:
        raise policy.PolicyError(
            f"op {op_id!r}: backend 'gpu' forced ({rule}: {reason}) but CUDA "
            "is unavailable — refusing to silently fall back to CPU"
        )
    decision = Decision(
        op_id=op_id,
        impl="cupy" if backend == "gpu" else "numpy",
        backend=backend,
        rule=rule,
        reason=reason,
    )
    policy.log_decision(
        {"event": "impl_decision", "n_elements": int(n_elements), **asdict(decision)}
    )
    return decision
