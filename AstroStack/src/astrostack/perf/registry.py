"""Implementation registry: CPU/GPU decision per op id (card 40 §2.3 + 33).

Frozen precedence (digest 05 §4.5):

1. explicit env override — per-op ``ASTROSTACK_IMPL_<OP>`` then the global
   ``ASTROSTACK_GPU`` — always wins;
2. per-op registry override (:func:`set_override`);
3. probed cost model — GPU iff ``t_gpu(n) + transfer(n) < t_cpu(n) / 1.2`` with
   ``transfer(n) = n * 4 B * 2 / 10 GB/s`` (PCIe 3.0 x16 round trip, both
   directions); timings come from the per-op linear/quadratic fit
   (``cost_model``, card 33 §4.2) predicted at the actual ``n``;
4. static 4M-element crossover (the existing ``adaptive_backend`` default,
   ``gpu/__init__.py`` ``_ADAPTIVE_DEFAULTS["crossover"]``; env
   ``ASTROSTACK_BACKEND_CROSSOVER`` still overrides — semantics untouched);
5. CPU numpy default.

Auto-routing gate (plan item 9 safe rollout): rules 3-4 run when
``ASTROSTACK_PERF_AUTO=1`` OR — when the env var is unset — when a valid
microbench cache already exists for this fingerprint (cache-gated auto; the
first run only collects + logs and does NOT flip routing).  ``=0`` disables.
Rules 1-2 are explicit user overrides and stay honoured.  Small ops
(< crossover, 4M elements by default) are never routed to GPU from policy.
Every decision is logged via :func:`policy.log_decision`.  A
forced-but-unavailable backend raises :class:`policy.PolicyError` — no
silent fallback.

Runtime-switching prohibition (card 33 §3(e)): a backend is NEVER flipped
mid-run — the checkpoint hash embeds tile/backend and batch partitioning is
the reproducibility contract.  Decisions are resolved once per run through
:func:`resolve` inside a :func:`run_scope`: memoized per
``(op_id, size_class)``, logged once per class, with the hysteresis state
snapshotted at ``begin_run`` so mid-run ``record_run_result`` calls can
accumulate wins but the switch itself applies only BETWEEN runs.

Hysteresis: a switch away from the recorded current backend requires the
challenger to win >1.2x in two consecutive recorded results (persisted in
``<perf_dir>/hysteresis.json``).  ``ASTROSTACK_CUDA_BATCH`` is untouched —
batch partitioning stays the reproducibility contract.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass

from astrostack.perf import cost_model, policy
from astrostack.perf.capability import Fingerprint

__all__ = [
    "Decision",
    "select_impl",
    "resolve",
    "begin_run",
    "end_run",
    "run_scope",
    "set_override",
    "clear_overrides",
    "record_run_result",
]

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
    """Predicted ``(cpu_s, gpu_s)`` at the actual ``n`` via the cost model.

    Card 33 §4.2 upgrade over the card-40 raw-sample pick ("smallest recorded
    size >= n"): fit ``t(n) = max(t0, m*n)`` per device from the 2-3 probed
    sizes (quadratic reserve ``t0 + m*n + k*n^2`` only when 3 distinct sizes
    fit strictly better), then predict at the ACTUAL element count in O(1).
    Probe Nones / non-positive timings are skipped; unusable samples -> None
    (probe abstains, static crossover applies).
    """
    entry = (bench or {}).get(op_id)
    if not isinstance(entry, dict):
        return None
    cpu_samples: dict[int, float] = {}
    gpu_samples: dict[int, float] = {}
    for key, value in entry.items():
        try:
            size = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        cpu_s, gpu_s = value.get("cpu_s"), value.get("gpu_s")
        if isinstance(cpu_s, (int, float)) and cpu_s > 0:
            cpu_samples[size] = float(cpu_s)
        if isinstance(gpu_s, (int, float)) and gpu_s > 0:
            gpu_samples[size] = float(gpu_s)
    if not cpu_samples or not gpu_samples:
        return None
    try:
        cpu_t0, cpu_m, cpu_k = cost_model.fit_best(cpu_samples)
        gpu_t0, gpu_m, gpu_k = cost_model.fit_best(gpu_samples)
    except ValueError:
        return None
    n = int(n_elements)
    cpu_pred = (
        cost_model.predict(cpu_t0, cpu_m, n)
        if cpu_k <= 0.0
        else cost_model.predict_quad(cpu_t0, cpu_m, cpu_k, n)
    )
    gpu_pred = (
        cost_model.predict(gpu_t0, gpu_m, n)
        if gpu_k <= 0.0
        else cost_model.predict_quad(gpu_t0, gpu_m, gpu_k, n)
    )
    if cpu_pred <= 0.0 or gpu_pred <= 0.0:
        return None
    return cpu_pred, gpu_pred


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


# Run scope state (card 33 §3(e)/§4.5): decisions resolved once per run.
# _HYS_SNAPSHOT freezes the hysteresis record at begin_run so a mid-run
# record_run_result can accumulate wins but never flip the in-run gate.
_RUN_ACTIVE = False
_RUN_MEMO: dict[tuple[str, int], Decision] = {}
_HYS_SNAPSHOT: dict | None = None


def begin_run() -> None:
    """Open a run scope: freeze decisions + hysteresis for one stack run."""
    global _RUN_ACTIVE, _HYS_SNAPSHOT
    _RUN_ACTIVE = True
    _RUN_MEMO.clear()
    _HYS_SNAPSHOT = _load_hys()
    policy.reset_auto_collect()


def end_run() -> None:
    """Close the run scope; the next run may apply between-runs switches."""
    global _RUN_ACTIVE, _HYS_SNAPSHOT
    _RUN_ACTIVE = False
    _RUN_MEMO.clear()
    _HYS_SNAPSHOT = None


@contextmanager
def run_scope():
    """Bracket one stack run (card 33 §4.1 lifecycle).

    Inside the scope, :func:`resolve` memoizes per ``(op_id, size_class)`` —
    the hot path is a pure dict lookup with zero re-evaluation, zero I/O and
    zero additional log lines on repeats (§4.5 guarantees 2-4).
    """
    begin_run()
    try:
        yield
    finally:
        end_run()


def resolve(
    op_id: str, n_elements: int, fp: Fingerprint, bench: dict | None = None
) -> Decision:
    """Memoized :func:`select_impl` — the O(1) hot-path decision lookup.

    Keyed by ``(op_id, size_class(n))`` (card 33 §4.2 bucketing): a bucketed
    hit returns the frozen Decision with no math, no I/O and no extra
    ``log_decision`` call.  Memoization is active ONLY inside a run scope —
    outside one, every call re-resolves (and logs), so a stale decision can
    never leak across runs.
    """
    if not _RUN_ACTIVE:
        return select_impl(op_id, n_elements, fp, bench)
    key = (op_id, cost_model.size_class(int(n_elements)))
    decision = _RUN_MEMO.get(key)
    if decision is None:
        decision = select_impl(op_id, n_elements, fp, bench)
        _RUN_MEMO[key] = decision
    return decision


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
    """Block a switch away from the recorded current backend until it wins.

    Mid-run the gate reads the snapshot taken at ``begin_run``:
    ``record_run_result`` may accumulate wins during a run, but the recorded
    current only changes BETWEEN runs (card 33 §3(e) — the only mid-run
    backend changes allowed are the existing loud OOM-halving ladder).
    """
    state = _HYS_SNAPSHOT if _RUN_ACTIVE else _load_hys()
    entry = state.get(op_id)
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
    elif policy.auto_enabled(fp):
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
        reason = (
            "ASTROSTACK_PERF_AUTO=0 (auto-routing disabled)"
            if policy.auto_mode() == "off"
            else "auto-routing deferred until a valid probe cache exists "
            "(first-run collect logged, no behavior flip)"
        )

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
