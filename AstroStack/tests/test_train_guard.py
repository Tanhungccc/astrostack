"""Tests for the trainer early-warning tripwires (card 56 §17)."""

from __future__ import annotations

from datetime import datetime, timedelta

from astrostack.ai.train_guard import CRITICAL, OK, WARN, diagnose

NOW = datetime(2026, 11, 9, 22, 0, 0)


def _row(step, loss, grad=20.0, rate=4.0, canary=None, age_s=5.0,
         steps_total=30000):
    return {
        "step": step,
        "steps_total": steps_total,
        "loss": loss,
        "grad_norm": grad,
        "steps_per_sec": rate,
        "pct": step / 300.0,
        "eta_s": 600,
        "updated": (NOW - timedelta(seconds=age_s)).isoformat(),
        "canary": canary or {"8": 1.5, "16": 1.05, "32": 0.96, "64": 1.02},
    }


def _healthy(n=60):
    return [_row(50 * i, 2.0 * (0.98 ** i)) for i in range(1, n + 1)]


def _codes(result):
    return {alert["code"] for alert in result["alerts"]}


def test_healthy_run_is_ok():
    result = diagnose(_healthy(), now=NOW)
    assert result["state"] == OK
    assert result["alerts"] == []


def test_empty_history_is_critical():
    result = diagnose([], now=NOW)
    assert result["state"] == CRITICAL
    assert "no_history" in _codes(result)


def test_stale_heartbeat_is_critical():
    history = _healthy()
    history[-1]["updated"] = (NOW - timedelta(seconds=600)).isoformat()
    result = diagnose(history, now=NOW)
    assert result["state"] == CRITICAL
    assert "stale_heartbeat" in _codes(result)


def test_non_finite_loss_is_critical():
    history = _healthy()
    history[-1]["loss"] = float("nan")
    result = diagnose(history, now=NOW)
    assert result["state"] == CRITICAL
    assert "nonfinite_loss" in _codes(result)


def test_plateau_is_warn_not_critical():
    history = [_row(50 * i, 1.0) for i in range(1, 61)]
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert "loss_plateau" in _codes(result)


def test_early_steps_do_not_trigger_plateau():
    history = [_row(50 * i, 1.0) for i in range(1, 20)]  # step < 1000
    result = diagnose(history, now=NOW)
    assert "loss_plateau" not in _codes(result)


def test_grad_spike_is_warn():
    history = _healthy()
    history[-1]["grad_norm"] = 1035.0
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert "grad_spike" in _codes(result)


def test_throughput_collapse_is_warn():
    history = _healthy()
    history[-1]["steps_per_sec"] = 1.0  # 25% of the 4.0 median
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert "rate_drop" in _codes(result)


def test_canary_over_amplification_is_warn():
    history = _healthy()
    history[-1]["canary"] = {"8": 3.4, "16": 1.07, "32": 0.93, "64": 1.03}
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert "canary_overamp" in _codes(result)


def test_run_s1_early_canary_is_not_a_warning():
    """2.4 at step 6k is baseline: runB#2 measured 1.58@1k → 2.58 plateau."""
    history = _healthy()
    history[-1]["canary"] = {"8": 2.39, "16": 1.07, "32": 0.94, "64": 1.03}
    assert diagnose(history, now=NOW)["state"] == OK


def test_canary_star_suppression_is_warn():
    history = _healthy()
    history[-1]["canary"] = {"8": 1.2, "16": 1.0, "32": 0.78, "64": 0.90}
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert {"canary_suppress_32", "canary_suppress_64"} <= _codes(result)


def test_resume_segment_does_not_fake_plateau_or_rate_drop():
    """--resume appends rows starting at the ckpt step; windows must not
    straddle the boundary (step 10750 -> 10000)."""
    before = [_row(50 * i, 0.9 + 0.001 * (i % 3)) for i in range(190, 216)]
    after = [_row(10000 + 50 * i, 2.0 * (0.98 ** i)) for i in range(1, 25)]
    result = diagnose(before + after, now=NOW)
    assert result["summary"]["resume_restarts"] == 1
    assert result["state"] == OK, result["alerts"]
    assert result["summary"]["segment_rows"] == len(after)


def test_b_run_full_trajectory_never_trips():
    """Measured B-run#2 canary (runB/telemetry.json) must stay silent."""
    trajectory = [
        {"8": 1.582, "16": 1.063, "32": 0.986, "64": 1.062},
        {"8": 2.079, "16": 1.097, "32": 0.943, "64": 1.032},
        {"8": 2.573, "16": 1.044, "32": 0.902, "64": 1.022},
        {"8": 2.532, "16": 1.020, "32": 0.889, "64": 1.020},
    ]
    for canary in trajectory:
        history = _healthy()
        history[-1]["canary"] = canary
        assert diagnose(history, now=NOW)["state"] == OK, canary


def test_flat_loss_at_end_of_schedule_is_convergence_not_plateau():
    history = [_row(50 * i, 1.0) for i in range(1, 61)]
    history[-1]["step"] = 29000          # > 80% of 30000
    assert "loss_plateau" not in _codes(diagnose(history, now=NOW))
