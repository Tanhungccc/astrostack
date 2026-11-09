"""Early-warning tripwires for the Alcyone trainer (card 56 §17).

The trainer already aborts on non-finite loss/grad; this module covers the
failure modes that otherwise need a human reading ``status.jsonl``: a dead
process (stale heartbeat), a stalled loss, a gradient spike (the 2026-11-09
aperture-term poison showed up as grad ≈ 1035), a throughput collapse
(GPU contention / OOM tile-halving) and canary over-amplification.

Threshold sources (measured, not guessed):

- heartbeat: status cadence observed at 50 steps / ~4 step/s = 12.5 s;
  ``max(120 s, 10× cadence)`` gives one order of magnitude of slack.
- grad spike 1000: B-run pre-fix reached 1035 while healthy runs peak
  ≈ 280 (seed-1 fresh run, 2026-11-09).
- loss plateau: windows of 20 status rows (~1000 steps); B-run improved
  ≥ 5% per window until ~step 20000.
- rate drop 0.8×: OOM halving and co-tenant GPU load both show up as a
  sustained throughput drop before loss moves.
- canary: measured B-run#2 trajectory (runB/telemetry.json, 30 rows):
  8 ADU rises 1.58 → 2.58 and PLATEAUS (final 2.53); 32 ADU drifts
  0.986 → 0.889; 64 stays 1.02.  A rising 8-band is therefore baseline
  behaviour of this loss, not a regression (independent cross-check
  2026-11-09).  Thresholds = plateau + margin: >3.0 at 8 ADU,
  <0.80 at 32 ADU, <0.95 at 64 ADU.
- loss values are NOT comparable across runs whose loss definition
  changed (aperture term removed in a590e7a); every tripwire here is
  within-run only.  Never compare run_s1 loss to runB loss.

Pure functions only: the caller reads ``status.jsonl`` (no I/O here).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

OK, WARN, CRITICAL = "ok", "warn", "critical"


@dataclass(frozen=True)
class GuardThresholds:
    """Tripwire thresholds (frozen: changing them is a review event)."""

    window: int = 20
    min_step_for_plateau: int = 1000
    plateau_improve: float = 0.01
    grad_spike: float = 1000.0
    rate_drop: float = 0.8
    canary_overamp_8: float = 3.0
    canary_floor_32: float = 0.80
    canary_floor_64: float = 0.95
    heartbeat_slack: float = 120.0
    heartbeat_factor: float = 10.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _heartbeat_age(row: Mapping, now: datetime) -> float | None:
    stamp = row.get("updated")
    if not isinstance(stamp, str):
        return None
    try:
        return (now - datetime.fromisoformat(stamp)).total_seconds()
    except ValueError:
        return None


def diagnose(history: Sequence[Mapping], now: datetime | None = None,
             thresholds: GuardThresholds | None = None) -> dict:
    """Return ``{state, alerts, summary}`` for one run's status history."""
    th = thresholds or GuardThresholds()
    now = now or datetime.now()
    alerts: list[dict] = []

    if not history:
        return {"state": CRITICAL,
                "alerts": [{"level": CRITICAL, "code": "no_history",
                            "message": "status.jsonl rỗng — trainer chưa ghi gì"}],
                "summary": {}}

    # Resume boundary: --resume appends a segment that starts at the
    # checkpoint step, so step numbers go BACKWARDS.  Windowed tripwires
    # (plateau / rate / grad) are only meaningful within the current
    # segment; mixing segments compares a different model state.
    start = 0
    restarts = 0
    for index in range(1, len(history)):
        previous = int(history[index - 1].get("step") or 0)
        current = int(history[index].get("step") or 0)
        if current < previous:
            start = index
            restarts += 1
    segment = history[start:]

    last = segment[-1]
    step = int(last.get("step") or 0)
    loss_values = [float(r["loss"]) for r in segment
                   if r.get("loss") is not None]
    grad_values = [float(r["grad_norm"]) for r in segment
                   if r.get("grad_norm") is not None]
    rate_values = [float(r["steps_per_sec"]) for r in segment
                   if r.get("steps_per_sec")]

    if not math.isfinite(loss_values[-1] if loss_values else math.nan):
        alerts.append({"level": CRITICAL, "code": "nonfinite_loss",
                       "message": f"loss non-finite ở step {step}"})
    if grad_values and not math.isfinite(grad_values[-1]):
        alerts.append({"level": CRITICAL, "code": "nonfinite_grad",
                       "message": f"grad non-finite ở step {step}"})

    age = _heartbeat_age(last, now)
    if age is not None and age > th.heartbeat_slack:
        alerts.append({"level": CRITICAL, "code": "stale_heartbeat",
                       "message": f"không cập nhật {age:.0f}s — process có thể đã chết"})

    plateau_delta = None
    total = last.get("steps_total")
    # A flat loss near the end of the cosine schedule is CONVERGENCE, not a
    # stuck run (measured: run_s1 1.08@5k -> 0.65@26k, last 1k steps flat).
    # Only flag a plateau while there is still >20% of the schedule left.
    late = isinstance(total, (int, float)) and total > 0 and step >= 0.8 * total
    if (len(loss_values) >= 2 * th.window
            and step >= th.min_step_for_plateau and not late):
        recent = _mean(loss_values[-th.window:])
        previous = _mean(loss_values[-2 * th.window:-th.window])
        if previous > 0:
            plateau_delta = (recent - previous) / previous
            if plateau_delta > -th.plateau_improve:
                alerts.append({
                    "level": WARN, "code": "loss_plateau",
                    "message": (f"cải thiện chỉ {100 * -plateau_delta:.1f}% trong "
                                f"{th.window} dòng cuối (ngưỡng "
                                f"{100 * th.plateau_improve:.0f}%)"),
                })

    grad_window = grad_values[-th.window:] if grad_values else []
    grad_max = max(grad_window) if grad_window else None
    if grad_max is not None and grad_max > th.grad_spike:
        alerts.append({"level": WARN, "code": "grad_spike",
                       "message": f"grad max {grad_max:.0f} > {th.grad_spike:.0f} "
                                  f"trong {len(grad_window)} dòng cuối"})

    rate_ratio = None
    if len(rate_values) >= th.window:
        median_rate = _median(rate_values)
        if median_rate > 0:
            rate_ratio = rate_values[-1] / median_rate
            if rate_ratio < th.rate_drop:
                alerts.append({
                    "level": WARN, "code": "rate_drop",
                    "message": (f"tốc độ {rate_values[-1]:.2f} step/s = "
                                f"{100 * rate_ratio:.0f}% median của run"),
                })

    canary = last.get("canary") or {}
    canary = {str(k): v for k, v in canary.items() if v is not None}
    if "8" in canary and float(canary["8"]) > th.canary_overamp_8:
        alerts.append({"level": WARN, "code": "canary_overamp",
                       "message": f"canary 8 ADU = {float(canary['8']):.2f} "
                                  f"> {th.canary_overamp_8} (khuếch đại sao mờ)"})
    if "32" in canary and float(canary["32"]) < th.canary_floor_32:
        alerts.append({"level": WARN, "code": "canary_suppress_32",
                       "message": (f"canary 32 ADU = {float(canary['32']):.2f} "
                                   f"< {th.canary_floor_32} (nén sao)")})
    if "64" in canary and float(canary["64"]) < th.canary_floor_64:
        alerts.append({"level": WARN, "code": "canary_suppress_64",
                       "message": f"canary 64 ADU = {float(canary['64']):.2f} "
                                  f"< {th.canary_floor_64}"})

    if any(a["level"] == CRITICAL for a in alerts):
        state = CRITICAL
    elif alerts:
        state = WARN
    else:
        state = OK

    return {
        "state": state,
        "alerts": alerts,
        "summary": {
            "step": step,
            "pct": last.get("pct"),
            "loss": loss_values[-1] if loss_values else None,
            "loss_plateau_delta": plateau_delta,
            "grad_max_window": grad_max,
            "rate_last": rate_values[-1] if rate_values else None,
            "rate_ratio": rate_ratio,
            "heartbeat_age_s": age,
            "canary": canary,
            "eta_s": last.get("eta_s"),
            "resume_restarts": restarts,
            "segment_rows": len(segment),
        },
    }
