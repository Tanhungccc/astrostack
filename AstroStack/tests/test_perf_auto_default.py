"""Auto-routing default-semantics tests (plan item 9 safe rollout; T3 + T4).

Frozen semantics (card 33 §4.1/§8, task item 3):

- ``ASTROSTACK_PERF_AUTO=0``  — hard OFF, even with a valid cache (T4);
- ``ASTROSTACK_PERF_AUTO=1``  — forced ON, no cache needed;
- unset (default)             — cache-gated auto: the FIRST run for a
  fingerprint collects the probe (bounded 2 s) and logs it but does NOT flip
  routing ("first run = collect + log, no behavior flip"); the switch
  applies from the next run scope on.  No backend ever flips mid-run.

The perf dir is redirected into tmp_path and bench_op is stubbed, so no
test touches the user's real cache or initializes CuPy.
"""

from __future__ import annotations

import json
import os

import pytest

from astrostack.perf import microbench, policy, registry
from astrostack.perf.capability import Fingerprint


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    monkeypatch.setattr(microbench, "_gpu_ready", lambda: False)
    monkeypatch.setattr(
        microbench, "bench_op", lambda op, size, device: 0.001
    )
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO", raising=False)
    monkeypatch.delenv("ASTROSTACK_GPU", raising=False)
    for key in [k for k in os.environ if k.startswith("ASTROSTACK_IMPL_")]:
        monkeypatch.delenv(key, raising=False)
    registry.clear_overrides()
    policy.reset_auto_collect()
    registry.end_run()
    yield
    registry.end_run()


def _gpu_fp(free_mb: float = 8192.0) -> Fingerprint:
    return Fingerprint(
        cpu_model="test-cpu",
        cores_physical=8,
        cores_logical=16,
        ram_total_mb=32768,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu={"name": "RTX 5060", "total_mb": 16384, "free_mb": free_mb},
        gpu_unavailable_reason=None,
        libs={},
        env={},
    )


def _decision_log_events() -> list[str]:
    path = policy.perf_dir() / "decisions.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line).get("event", ""))
        except json.JSONDecodeError:
            continue
    return events


# ---------------------------------------------------------------------------
# T3 — default (env unset): first run collects + logs, routing NOT flipped
# ---------------------------------------------------------------------------

def test_auto_default_first_run_collects_and_defers():
    fp = _gpu_fp()
    with registry.run_scope():
        first = registry.resolve("elementwise", 8_388_608, fp, None)
        assert first.backend == "cpu"
        assert first.rule == "default"
        assert "deferred" in first.reason
        # The probe ran and the cache now exists (collect happened).
        assert microbench.cache_path().is_file()
        assert microbench.load_cache(fp) is not None
        assert "perf_auto_collect" in _decision_log_events()
        # A second decision in the SAME run must not flip mid-run even
        # though the cache became valid during it (card 33 §3(e)).
        second = registry.resolve("combine_accum", 8_388_608, fp, None)
        assert second.backend == "cpu"
        assert second.rule == "default"
    # Same process, but no new run scope opened: still no flip (conservative
    # single-run CLI semantics — the collect is consumed by the NEXT run).
    direct = registry.select_impl("elementwise", 8_388_608, fp, None)
    assert direct.backend == "cpu"


def test_auto_default_second_run_routes():
    fp = _gpu_fp()
    with registry.run_scope():
        registry.resolve("elementwise", 8_388_608, fp, None)  # first-run collect
    with registry.run_scope():  # begin_run resets the collect latch
        bench = microbench.load_cache(fp)
        routed = registry.resolve("elementwise", 8_388_608, fp, bench)
    # Stubbed probe has gpu_s=None, so the probe abstains and the static
    # crossover rule fires — routing IS live now (vs cpu above).
    assert routed.backend == "gpu"
    assert routed.rule == "crossover"


def test_auto_enabled_zero_arg_tracks_cache_presence():
    fp = _gpu_fp()
    # Telemetry path (no fingerprint): TTL-only approximation.
    assert policy.auto_enabled() is False
    assert policy.auto_enabled(fp) is False  # and triggers the first collect
    assert microbench.cache_path().is_file()
    assert policy.auto_enabled() is True  # fresh cache file exists now
    assert policy.auto_enabled(fp) is False  # collect latch: this run stays off


def test_auto_mode_parsing(monkeypatch):
    for word in ("1", "true", "ON", "Yes"):
        monkeypatch.setenv("ASTROSTACK_PERF_AUTO", word)
        assert policy.auto_mode() == "on"
    for word in ("0", "false", "OFF", "No"):
        monkeypatch.setenv("ASTROSTACK_PERF_AUTO", word)
        assert policy.auto_mode() == "off"
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO")
    assert policy.auto_mode() == "auto"
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "banana")
    assert policy.auto_mode() == "auto"  # unknown -> safe cache-gated default


def test_first_run_collect_respects_probe_budget(monkeypatch):
    """The first-run collect must stay within the 2 s budget (card 33 §4.1)."""
    import time

    def slow(op, size, device):
        time.sleep(0.05)
        return 0.05

    monkeypatch.setattr(microbench, "bench_op", slow)
    fp = _gpu_fp()
    start = time.perf_counter()
    with registry.run_scope():
        registry.resolve("elementwise", 8_388_608, fp, None)
    elapsed = time.perf_counter() - start
    assert microbench.cache_path().is_file()
    assert elapsed < microbench.DEFAULT_BUDGET_S + 1.0  # deadline + slack


# ---------------------------------------------------------------------------
# T4 — env override wins
# ---------------------------------------------------------------------------

def test_perf_auto_zero_disables_even_with_valid_cache(monkeypatch):
    fp = _gpu_fp()
    # Seed a valid, probe-rich cache.
    microbench.save_cache(
        fp,
        {
            "elementwise": {
                "262144": {"cpu_s": 0.001, "gpu_s": 0.0002},
                "4194304": {"cpu_s": 0.016, "gpu_s": 0.003},
            }
        },
    )
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "0")
    assert policy.auto_enabled(fp) is False
    with registry.run_scope():
        decision = registry.resolve("elementwise", 8_388_608, fp, None)
    assert decision.backend == "cpu"
    assert decision.rule == "default"
    assert "ASTROSTACK_PERF_AUTO=0" in decision.reason


def test_perf_auto_one_forces_on_without_cache(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    fp = _gpu_fp()
    assert not microbench.cache_path().exists()
    with registry.run_scope():
        decision = registry.resolve("elementwise", 8_388_608, fp, None)
    # Forced mode routes immediately (no deferred first run)...
    assert decision.backend == "gpu"
    assert decision.rule == "crossover"
    # ...and never triggered a collect (cache still absent).
    assert not microbench.cache_path().exists()


def test_per_op_env_override_beats_valid_cache(monkeypatch):
    fp = _gpu_fp()
    microbench.save_cache(
        fp,
        {
            "elementwise": {
                "262144": {"cpu_s": 0.001, "gpu_s": 0.0002},
                "4194304": {"cpu_s": 0.016, "gpu_s": 0.003},
            }
        },
    )
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    monkeypatch.setenv("ASTROSTACK_IMPL_ELEMENTWISE", "cpu")
    with registry.run_scope():
        decision = registry.resolve("elementwise", 8_388_608, fp, None)
    assert decision.backend == "cpu"
    assert decision.rule == "env"


def test_global_gpu_env_override_beats_probe(monkeypatch):
    fp = _gpu_fp()
    microbench.save_cache(
        fp,
        {
            "elementwise": {
                "262144": {"cpu_s": 0.001, "gpu_s": 0.0002},
                "4194304": {"cpu_s": 0.016, "gpu_s": 0.003},
            }
        },
    )
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "1")
    monkeypatch.setenv("ASTROSTACK_GPU", "cpu")
    with registry.run_scope():
        decision = registry.resolve("elementwise", 8_388_608, fp, None)
    assert decision.backend == "cpu"
    assert decision.rule == "env"
    assert decision.reason.startswith("ASTROSTACK_GPU=")
