"""Tests for the trainer early-warning tripwires (card 56 §17)."""

from __future__ import annotations

from datetime import datetime, timedelta

from astrostack.ai.train_guard import CRITICAL, OK, WARN, diagnose

NOW = datetime(2026, 11, 9, 22, 0, 0)


def _row(step, loss, grad=20.0, rate=4.0, canary=None, age_s=5.0):
    return {
        "step": step,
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
    history[-1]["canary"] = {"8": 2.16, "16": 1.07, "32": 0.93, "64": 1.03}
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert "canary_overamp" in _codes(result)


def test_canary_star_suppression_is_warn():
    history = _healthy()
    history[-1]["canary"] = {"8": 1.2, "16": 1.0, "32": 0.80, "64": 0.90}
    result = diagnose(history, now=NOW)
    assert result["state"] == WARN
    assert {"canary_suppress_32", "canary_suppress_64"} <= _codes(result)


def test_b_run_reference_canary_is_ok():
    """B-run final canary (1.36/0.963/1.02) must not fire a tripwire."""
    history = _healthy()
    history[-1]["canary"] = {"8": 1.36, "16": 1.02, "32": 0.963, "64": 1.02}
    assert diagnose(history, now=NOW)["state"] == OK
