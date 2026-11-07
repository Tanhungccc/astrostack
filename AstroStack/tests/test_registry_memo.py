"""Registry memo + run-scope freeze tests (card 33 §4.5, §9).

Covers:
- T2: NO mid-run backend switch — decisions are frozen per run scope, the
  hysteresis gate reads a begin_run snapshot, and record_run_result during a
  run can only apply its flip BETWEEN runs;
- zero-overhead guarantee 4: a same-class resolve repeats with ZERO extra
  ``log_decision`` calls;
- hysteresis rule (task item 5): >1.2x margin, twice, before a switch;
- env/override precedence intact inside a run scope.

The perf dir is redirected into tmp_path; AUTO is forced on per-test; the
GPU fingerprint is fabricated (no hardware probe).
"""

from __future__ import annotations

import json

import pytest

from astrostack.perf import policy, registry
from astrostack.perf.capability import Fingerprint


@pytest.fixture(autouse=True)
def _isolated_perf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "log_decision", _counting_log(policy.log_decision))
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    registry.clear_overrides()
    policy.reset_auto_collect()
    registry.end_run()  # ensure a clean, scope-less state
    yield
    registry.end_run()


_LOG_CALLS = {"n": 0}


def _counting_log(real):
    def wrapper(event, *args, **kwargs):
        _LOG_CALLS["n"] += 1
        return real(event, *args, **kwargs)

    return wrapper


def _gpu_fp() -> Fingerprint:
    return Fingerprint(
        cpu_model="test-cpu",
        cores_physical=8,
        cores_logical=16,
        ram_total_mb=32768,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu={"name": "RTX 5060", "total_mb": 16384, "free_mb": 8192},
        gpu_unavailable_reason=None,
        libs={},
        env={},
    )


def _bench_gpu_wins(op: str) -> dict:
    """Two probed sizes where GPU + transfer clearly beats CPU/1.2."""
    return {
        op: {
            "262144": {"cpu_s": 0.001, "gpu_s": 0.0005},
            "4194304": {"cpu_s": 0.016, "gpu_s": 0.004},
        }
    }


def _seed_current(op: str, backend: str) -> None:
    registry._save_hys(
        {
            op: {
                "current": backend,
                "wins": 0,
                "challenger": None,
                "last": {backend: 1.0},
            }
        }
    )


def _hys_file_current(op: str) -> str | None:
    data = json.loads((policy.perf_dir() / "hysteresis.json").read_text("utf-8"))
    entry = data.get(op)
    return entry.get("current") if isinstance(entry, dict) else None


# ---------------------------------------------------------------------------
# T2 — no mid-run switch (registry frozen per run)
# ---------------------------------------------------------------------------

def test_no_midrun_backend_switch(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    op = "combine_accum"
    _seed_current(op, "cpu")  # recorded current between runs
    fp = _gpu_fp()
    bench = _bench_gpu_wins(op)
    with registry.run_scope():
        # Probe proposes gpu; the (frozen) hysteresis current holds cpu.
        first = registry.resolve(op, 8_000_000, fp, bench)
        assert first.backend == "cpu"
        assert first.rule == "probe"
        assert "hysteresis holds current cpu" in first.reason
        # Mid-run, the challenger records two dominant wins: the persisted
        # current flips in the FILE, but the in-run gate must not move.
        registry.record_run_result(op, "gpu", 0.1)
        registry.record_run_result(op, "gpu", 0.1)
        assert _hys_file_current(op) == "gpu"
        # Same class: pure memo hit — same frozen Decision object.
        assert registry.resolve(op, 8_000_000, fp, bench) is first
        # A fresh class re-resolves mid-run and STILL sees the frozen
        # snapshot (direct select_impl, bypassing the memo).
        direct = registry.select_impl(op, 2_000_000, fp, bench)
        assert direct.backend == "cpu"
    # Between runs: begin_run reloads the persisted state — switch applies.
    # (Gate and proposal now agree, so no hysteresis suffix on the reason.)
    after = registry.resolve(op, 8_000_000, fp, bench)
    assert after.backend == "gpu"
    assert after.rule == "probe"


def test_decisions_do_not_leak_across_run_scopes(monkeypatch):
    """A memoized decision from run 1 must not freeze run 2."""
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    op = "combine_accum"
    _seed_current(op, "cpu")
    fp = _gpu_fp()
    bench = _bench_gpu_wins(op)
    with registry.run_scope():
        first = registry.resolve(op, 8_000_000, fp, bench)
        assert first.backend == "cpu"
        registry.record_run_result(op, "gpu", 0.1)
        registry.record_run_result(op, "gpu", 0.1)
    with registry.run_scope():
        second = registry.resolve(op, 8_000_000, fp, bench)
    assert second.backend == "gpu"  # re-resolved, not the frozen cpu decision
    assert second is not first


# ---------------------------------------------------------------------------
# Zero-overhead guarantee 4 (card 33 §4.5): once-per-(op, class) logging
# ---------------------------------------------------------------------------

def test_resolve_memo_hit_logs_zero_extra_lines(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    op = "elementwise"
    fp = _gpu_fp()
    bench = _bench_gpu_wins(op)
    _LOG_CALLS["n"] = 0
    with registry.run_scope():
        registry.resolve(op, 1_000_000, fp, bench)  # class 2^20: logs once
        after_first = _LOG_CALLS["n"]
        assert after_first >= 1
        # Two more same-class "tiles": pure dict hits, zero added log lines.
        registry.resolve(op, 1_048_575, fp, bench)
        registry.resolve(op, 900_000, fp, bench)
        assert _LOG_CALLS["n"] == after_first
        # A different size class resolves (and logs) exactly once more.
        registry.resolve(op, 2_000_000, fp, bench)  # class 2^21
        assert _LOG_CALLS["n"] == after_first + 1
    # Outside a run scope there is no run contract: each call re-resolves.
    registry.resolve(op, 1_000_000, fp, bench)
    assert _LOG_CALLS["n"] == after_first + 2


# ---------------------------------------------------------------------------
# Hysteresis rule (task item 5): >1.2x margin, twice, between runs
# ---------------------------------------------------------------------------

def test_hysteresis_requires_margin_and_two_wins():
    op = "elementwise"
    _seed_current(op, "cpu")
    # One dominant win: challenger recorded, current unchanged.
    registry.record_run_result(op, "gpu", 0.5)  # 1.0/0.5 = 2.0 > 1.2
    assert _hys_file_current(op) == "cpu"
    # Second CONSECUTIVE dominant win -> exactly now the current flips.
    registry.record_run_result(op, "gpu", 0.5)
    assert _hys_file_current(op) == "gpu"


def test_hysteresis_single_win_never_flips():
    op = "elementwise"
    _seed_current(op, "cpu")
    registry.record_run_result(op, "gpu", 0.5)
    registry.record_run_result(op, "cpu", 0.9)  # interleaved own result
    registry.record_run_result(op, "gpu", 0.9)  # margin 1.0/0.9 < 1.2 -> reset
    registry.record_run_result(op, "gpu", 0.5)  # only one consecutive win
    assert _hys_file_current(op) == "cpu"


def test_hysteresis_margin_is_strictly_greater_than_1_2():
    op = "elementwise"
    _seed_current(op, "cpu")
    # Exactly-1.2x (to float precision) must NOT count as a win.
    registry.record_run_result(op, "gpu", 1.0 / 1.2)
    registry.record_run_result(op, "gpu", 1.0 / 1.2)
    assert _hys_file_current(op) == "cpu"


def test_hysteresis_rejects_invalid_results():
    op = "elementwise"
    _seed_current(op, "cpu")
    registry.record_run_result(op, "gpu", 0.0)  # non-positive: ignored
    with pytest.raises(policy.PolicyError):
        registry.record_run_result(op, "quantum", 0.5)  # unknown backend
    assert _hys_file_current(op) == "cpu"


# ---------------------------------------------------------------------------
# Precedence inside a run scope (rules 1-2 always win)
# ---------------------------------------------------------------------------

def test_env_override_wins_inside_run_scope(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    monkeypatch.setenv("ASTROSTACK_IMPL_ELEMENTWISE", "cpu")
    op = "elementwise"
    fp = _gpu_fp()
    bench = _bench_gpu_wins(op)
    with registry.run_scope():
        decision = registry.resolve(op, 8_000_000, fp, bench)
    assert decision.backend == "cpu"
    assert decision.rule == "env"


def test_registry_override_wins_over_probe(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    registry.set_override("elementwise", "cpu")
    fp = _gpu_fp()
    bench = _bench_gpu_wins("elementwise")
    with registry.run_scope():
        decision = registry.resolve("elementwise", 8_000_000, fp, bench)
    assert decision.backend == "cpu"
    assert decision.rule == "override"


def test_forced_gpu_without_cuda_raises_policyerror(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    monkeypatch.setenv("ASTROSTACK_IMPL_ELEMENTWISE", "gpu")
    fp = Fingerprint(
        **{**_gpu_fp().__dict__, "gpu": None, "gpu_unavailable_reason": "no CUDA"}
    )
    with registry.run_scope():
        with pytest.raises(policy.PolicyError):
            registry.resolve("elementwise", 8_000_000, fp, {})


def test_probe_uses_cost_model_prediction_across_sizes(monkeypatch):
    """The fit must predict at the ACTUAL n, not pick a raw sample (card 33
    §4.2).

    Bench crafted so the two rules DISAGREE: at the largest probed size
    (4194304) the raw card-40 pick says CPU (0.005 + 3.36 ms transfer >
    0.00839/1.2), but the fitted lines extrapolate to n=8388608 where GPU's
    slower growth amortizes the fixed overhead: 0.0064 + 6.71 ms transfer <
    0.01678/1.2 -> GPU.  (Verified numerically against cost_model.fit_linear.)
    """
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    op = "elementwise"
    fp = _gpu_fp()
    bench = {
        op: {
            "262144": {"cpu_s": 0.000524, "gpu_s": 0.002},
            "4194304": {"cpu_s": 0.00839, "gpu_s": 0.005},
        }
    }
    with registry.run_scope():
        decision = registry.resolve(op, 8_388_608, fp, bench)
    assert decision.rule == "probe"
    assert decision.backend == "gpu"
