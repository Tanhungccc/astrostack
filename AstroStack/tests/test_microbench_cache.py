"""Microbench cache tests (card 40 §4): miss->run->save->hit, TTL, budget.

The perf dir is redirected into tmp_path so the user's real
``%LOCALAPPDATA%\\astrostack\\perf`` cache is never touched, and the GPU is
stubbed off so no test initializes CuPy.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from astrostack.perf import microbench as micro
from astrostack.perf import policy
from astrostack.perf.capability import Fingerprint


def _fingerprint(batch: str = "8") -> Fingerprint:
    return Fingerprint(
        cpu_model="test-cpu",
        cores_physical=8,
        cores_logical=16,
        ram_total_mb=32768,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu=None,
        gpu_unavailable_reason=None,
        libs={"numpy": "test"},
        env={"ASTROSTACK_CUDA_BATCH": batch},
    )


@pytest.fixture(autouse=True)
def _isolated_perf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    monkeypatch.setattr(micro, "_gpu_ready", lambda: False)
    yield


def test_cache_miss_run_save_hit(monkeypatch):
    calls = {"n": 0}

    def fake_bench_op(op, size, device):
        calls["n"] += 1
        return 0.001

    monkeypatch.setattr(micro, "bench_op", fake_bench_op)
    fp = _fingerprint()
    first = micro.run_all(fp, budget_s=5.0)
    assert calls["n"] == len(micro.OP_CLASSES) * len(micro.SIZES)
    assert micro.cache_path().is_file()
    second = micro.run_all(fp, budget_s=5.0)
    assert calls["n"] == len(micro.OP_CLASSES) * len(micro.SIZES)  # cache hit
    assert first == second
    for op in micro.OP_CLASSES:
        for size in micro.SIZES:
            assert second[op][str(size)]["cpu_s"] == 0.001
            assert second[op][str(size)]["gpu_s"] is None


def test_ttl_expiry_forces_reprobe(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(micro, "bench_op", lambda *a: (calls.__setitem__("n", calls["n"] + 1), 0.001)[1])
    fp = _fingerprint()
    micro.run_all(fp, budget_s=5.0)
    assert calls["n"] > 0
    after_save = calls["n"]
    # Backdate the cache file 8 days (TTL is 7).
    stale = time.time() - 8 * 24 * 3600
    os.utime(micro.cache_path(), (stale, stale))
    micro.run_all(fp, budget_s=5.0)
    assert calls["n"] > after_save


def test_fingerprint_change_is_a_miss(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(micro, "bench_op", lambda *a: (calls.__setitem__("n", calls["n"] + 1), 0.001)[1])
    micro.run_all(_fingerprint(batch="8"), budget_s=5.0)
    after_save = calls["n"]
    micro.run_all(_fingerprint(batch="4"), budget_s=5.0)  # different env -> new key
    assert calls["n"] > after_save


def _gpu_fingerprint(free_mb: float) -> Fingerprint:
    """GPU-bearing fingerprint; free_mb is the ONLY field that varies."""
    return Fingerprint(
        cpu_model="test-cpu",
        cores_physical=8,
        cores_logical=16,
        ram_total_mb=32768,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu={
            "name": "RTX 5060",
            "device_id": 0,
            "total_mb": 16384,
            "free_mb": free_mb,
            "compute_capability": "12.0",
            "cupy_version": "14.2",
        },
        gpu_unavailable_reason=None,
        libs={"numpy": "test", "cupy": "14.2"},
        env={"OPENBLAS_NUM_THREADS": "1"},
    )


def test_cache_hit_across_volatile_free_mb_drift(monkeypatch):
    """T1 (card 33 §4.6 headline fix): two collections whose ONLY difference is
    the live free_mb reading must share one cache entry — the second run_all
    must be a pure cache hit with zero re-probes.

    Pre-fix the key embedded free_mb, so this failed: the second collection
    re-ran every probe (guaranteed miss every tick free VRAM moved).
    """
    calls = {"n": 0}

    def fake_bench_op(op, size, device):
        calls["n"] += 1
        return 0.001

    monkeypatch.setattr(micro, "bench_op", fake_bench_op)
    first = micro.run_all(_gpu_fingerprint(free_mb=7168.0), budget_s=5.0)
    assert calls["n"] == len(micro.OP_CLASSES) * len(micro.SIZES)
    # Live free VRAM moved between runs (another app grabbed 6 GB, say).
    second = micro.run_all(_gpu_fingerprint(free_mb=1024.0), budget_s=5.0)
    assert calls["n"] == len(micro.OP_CLASSES) * len(micro.SIZES)  # cache hit
    assert first == second


def test_corrupt_cache_is_a_miss_never_a_crash(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(micro, "bench_op", lambda *a: (calls.__setitem__("n", calls["n"] + 1), 0.001)[1])
    micro.cache_path().parent.mkdir(parents=True, exist_ok=True)
    micro.cache_path().write_text("{not json at all", encoding="utf-8")
    results = micro.run_all(_fingerprint(), budget_s=5.0)
    assert calls["n"] == len(micro.OP_CLASSES) * len(micro.SIZES)
    assert isinstance(results, dict)


def test_budget_respected_and_remaining_ops_none(monkeypatch):
    def slow_bench_op(op, size, device):
        time.sleep(0.05)
        return 0.05

    monkeypatch.setattr(micro, "bench_op", slow_bench_op)
    results = micro.run_all(_fingerprint(), budget_s=0.12)
    timed = [
        results[op][str(size)]["cpu_s"]
        for op in micro.OP_CLASSES
        for size in micro.SIZES
    ]
    assert any(value is None for value in timed), "budget should truncate the op list"
    assert any(value is not None for value in timed), "at least one op must run"
    # Entries recorded before the deadline are real timings, not sentinels.
    assert all(value == 0.05 for value in timed if value is not None)


def test_bench_op_rejects_unknown_op_and_device():
    with pytest.raises(ValueError):
        micro.bench_op("nope", 512 * 512, "cpu")
    with pytest.raises(ValueError):
        micro.bench_op("reduction", 512 * 512, "tpu")


def test_cache_payload_schema_roundtrip():
    fp = _fingerprint()
    micro.save_cache(fp, {"elementwise": {"262144": {"cpu_s": 0.5, "gpu_s": None}}})
    data = json.loads(micro.cache_path().read_text(encoding="utf-8"))
    assert data["schema"] == 1
    assert data["results"]["elementwise"]["262144"]["cpu_s"] == 0.5
    assert micro.load_cache(fp) == {"elementwise": {"262144": {"cpu_s": 0.5, "gpu_s": None}}}
