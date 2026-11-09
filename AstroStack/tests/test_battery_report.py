"""Golden tests for multi-seed battery aggregation (conference D7).

Pins: median, Bessel-corrected std, None handling, nested flattening and
the no-best-of-k rule (a single passing seed can never buy a pass).
"""

from __future__ import annotations

import pytest

from astrostack.ai.battery_report import numeric_metrics, summarize


def _report(**kw):
    base = {"fpr_calibration": 0.01, "verdict": {"G1_fpr_ok": True}}
    base.update(kw)
    return base


def test_median_and_bessel_std_golden():
    reports = [_report(whiteness_rho1=v) for v in (-0.1, 0.0, 0.1, 0.2)]
    stats = summarize(reports)["metrics"]["whiteness_rho1"]
    assert stats["n"] == 4
    assert stats["median"] == pytest.approx(0.05)
    # ddof=1: variance = 0.05/3 → std = sqrt(0.016666...)
    assert stats["std"] == pytest.approx(0.12909944487358055, rel=1e-12)
    assert (stats["min"], stats["max"]) == (-0.1, 0.2)


def test_single_seed_has_zero_spread_and_n_one():
    stats = summarize([_report(completeness_64=1.0)])["metrics"]["completeness_64"]
    assert stats["n"] == 1
    assert stats["median"] == pytest.approx(1.0)
    assert stats["std"] == 0.0


def test_none_is_missing_evidence_not_zero():
    reports = [
        _report(flux_ratio_median=None),
        _report(flux_ratio_median=1.02),
        _report(flux_ratio_median=0.98),
    ]
    stats = summarize(reports)["metrics"]["flux_ratio_median"]
    assert stats["n"] == 2
    assert stats["median"] == pytest.approx(1.0)
    assert stats["min"] == pytest.approx(0.98)


def test_best_of_k_is_forbidden():
    """One great seed among failures must not pass the aggregate (D7)."""
    reports = [
        _report(verdict={"G1_fpr_ok": True, "G4_completeness_ok": True}),
        _report(verdict={"G1_fpr_ok": False, "G4_completeness_ok": True}),
        _report(verdict={"G1_fpr_ok": False, "G4_completeness_ok": True}),
    ]
    summary = summarize(reports)
    assert summary["gates"]["G1_fpr_ok"]["pass"] == 1
    assert summary["gates"]["G1_fpr_ok"]["all_pass"] is False
    assert summary["gates"]["G4_completeness_ok"]["all_pass"] is True
    assert summary["aggregate_pass"] is False


def test_pending_gate_blocks_aggregate_pass():
    reports = [
        _report(verdict={"G1_fpr_ok": True, "G7_holdout_ok": None}),
        _report(verdict={"G1_fpr_ok": True, "G7_holdout_ok": None}),
    ]
    summary = summarize(reports)
    assert summary["gates_pending"] == ["G7_holdout_ok"]
    assert summary["aggregate_pass"] is False
    assert summary["decided_pass"] is True


def test_all_gates_pass_in_all_seeds():
    reports = [
        _report(verdict={"G1_fpr_ok": True, "G5_fluxratio_ok": True}),
        _report(verdict={"G1_fpr_ok": True, "G5_fluxratio_ok": True}),
    ]
    summary = summarize(reports)
    assert summary["aggregate_pass"] is True
    assert summary["gates_pending"] == []


def test_nested_holdout_is_flattened():
    report = _report(holdout_g7={"flux_ratio_median": 0.99, "flux_ratio_n": 60})
    metrics = numeric_metrics(report)
    assert metrics["holdout_g7.flux_ratio_median"] == pytest.approx(0.99)
    assert metrics["holdout_g7.flux_ratio_n"] == pytest.approx(60)


def test_labels_and_per_seed_rows():
    reports = [_report(), _report()]
    summary = summarize(reports, labels=["seed1", "seed2"])
    assert [row["label"] for row in summary["seeds"]] == ["seed1", "seed2"]
    assert summary["seeds"][0]["verdict"] == {"G1_fpr_ok": True}


def test_errors_are_loud():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([_report()], labels=["a", "b"])
