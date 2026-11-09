"""Multi-seed aggregation of the Alcyone battery (conference D7 discipline).

D7 (2026-11-09): report **every** seed, median ± std, never best-of-k.
This module is the executable form of that rule: a single lucky seed can
never buy an aggregate pass.

Formulas (parity contract — pinned by ``tests/test_battery_report.py``):

- For a metric ``m`` with non-None values ``x_1..x_N`` (``N >= 1``)::

      median(m) = numpy.median(x)                # linear interpolation
      std(m)    = numpy.std(x, ddof=1)  if N > 1 # Bessel-corrected sample std
                = 0.0                  if N == 1

  Seeds are treated as a sample of the run-to-run distribution, so the
  sample standard deviation estimates spread; with one seed spread is
  undefined and reported as ``0.0`` while ``n`` records the evidence.

- A gate ``g`` is *pass* for a seed when ``verdict[g] is True``, *fail*
  when ``False`` and *pending* when ``None`` (G7 before the holdout ran).
- ``aggregate_pass`` is True only when every gate is decided in every
  seed **and** every value is True.  Pending gates are listed in
  ``gates_pending`` and fail the aggregate (no silent promotion).

Sources: conference resolution D7 (``reports/research_20261109/
RESEARCH_ALCYONE_CONFERENCE_RESOLUTION.md``) and the lab-discipline note
(``PLAN_LEARNINGS_BIG_LAB.md`` #5, #13).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

GATE_KEYS: tuple[str, ...] = (
    "G1_fpr_ok",
    "G2_null_ok",
    "G3_whiteness_ok",
    "G4_completeness_ok",
    "G5_fluxratio_ok",
    "G6_psf_ok",
    "G7_holdout_ok",
    "holdout_flux_ok",
    "holdout_psf_ok",
    "holdout_noise_ok",
    "holdout_phantom_ok",
)

_METRIC_PREFIX_BLOCKLIST: tuple[str, ...] = ()


def _is_number(value: Any) -> bool:
    """True for finite int/float (``bool`` excluded: it is a verdict)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def numeric_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Flatten one report to ``{metric: value}``.

    Top-level numbers are kept as-is; one level of nested mappings is
    flattened with a ``parent.child`` key (e.g. ``holdout_g7.
    flux_ratio_median``).  Non-finite values are dropped — a NaN is
    missing evidence, not a measurement.
    """
    out: dict[str, float] = {}
    for key, value in report.items():
        if _is_number(value):
            out[str(key)] = float(value)
        elif isinstance(value, Mapping):
            for sub_key, sub_value in value.items():
                if _is_number(sub_value):
                    out[f"{key}.{sub_key}"] = float(sub_value)
    return out


def _summarize_metric(values: Sequence[float]) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    return {
        "n": n,
        "median": float(np.median(arr)) if n else None,
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0 if n else None,
        "min": float(arr.min()) if n else None,
        "max": float(arr.max()) if n else None,
    }


def summarize(
    reports: Sequence[Mapping[str, Any]],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-seed battery reports (pure; no I/O, no printing)."""
    if not reports:
        raise ValueError("summarize() needs at least one battery report")
    if labels is not None and len(labels) != len(reports):
        raise ValueError("labels length must match reports length")

    per_seed: list[dict[str, Any]] = []
    metric_values: dict[str, list[float]] = {}
    gate_values: dict[str, list[bool | None]] = {}

    for index, report in enumerate(reports):
        label = labels[index] if labels is not None else f"seed{index}"
        metrics = numeric_metrics(report)
        verdict = report.get("verdict")
        verdict_map = dict(verdict) if isinstance(verdict, Mapping) else {}
        per_seed.append({"label": label, "metrics": metrics,
                         "verdict": verdict_map})
        for key, value in metrics.items():
            metric_values.setdefault(key, []).append(value)
        for key, value in verdict_map.items():
            gate_values.setdefault(str(key), []).append(
                None if value is None else bool(value)
            )

    metrics_summary = {
        key: _summarize_metric(values)
        for key, values in sorted(metric_values.items())
    }

    gates: dict[str, dict[str, Any]] = {}
    pending_gates: list[str] = []
    for key, values in sorted(gate_values.items()):
        n_pass = sum(1 for v in values if v is True)
        n_fail = sum(1 for v in values if v is False)
        n_pending = sum(1 for v in values if v is None)
        if n_pending:
            pending_gates.append(key)
        gates[key] = {
            "n": len(values),
            "pass": n_pass,
            "fail": n_fail,
            "pending": n_pending,
            "all_pass": n_pending == 0 and n_fail == 0 and n_pass == len(values),
        }

    decided = [g for g in gates.values() if not g["pending"]]
    aggregate_pass = bool(gates) and all(g["all_pass"] for g in decided) and not pending_gates
    decided_pass = bool(decided) and all(g["all_pass"] for g in decided)

    return {
        "n_seeds": len(reports),
        "seeds": per_seed,
        "metrics": metrics_summary,
        "gates": gates,
        "gates_pending": pending_gates,
        "aggregate_pass": aggregate_pass,
        "decided_pass": decided_pass,
    }
