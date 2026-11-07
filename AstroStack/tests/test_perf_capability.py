"""Capability fingerprint tests (card 40 §4): determinism, guard, None-safety.

All probes in ``perf.capability`` are individually guarded; these tests
simulate missing psutil/wmi and a broken GPU probe via monkeypatching and
assert degraded ("unknown"/None) fields instead of exceptions.
"""

from __future__ import annotations

import sys

import pytest

from astrostack.perf import capability as cap
from astrostack.perf.capability import Fingerprint, collect_fingerprint, fingerprint_key


def test_fingerprint_key_is_deterministic():
    first = fingerprint_key(collect_fingerprint())
    second = fingerprint_key(collect_fingerprint())
    assert first == second
    assert len(first) == 64  # sha256 hex


def test_fingerprint_key_changes_when_env_changes(monkeypatch):
    baseline = fingerprint_key(collect_fingerprint())
    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", "3")
    changed = fingerprint_key(collect_fingerprint())
    assert changed != baseline


def _gpu_fingerprint(free_mb: float, total_mb: float = 16384.0) -> Fingerprint:
    """Fingerprint with a GPU payload whose only varying field is free_mb."""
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
            "total_mb": total_mb,
            "free_mb": free_mb,
            "compute_capability": "12.0",
            "cupy_version": "14.2",
        },
        gpu_unavailable_reason=None,
        libs={"numpy": "test", "cupy": "14.2"},
        env={"OPENBLAS_NUM_THREADS": "1"},
    )


def test_fingerprint_key_ignores_volatile_free_mb():
    """T1a (card 33 §4.6): free_mb drift must NOT churn the cache key.

    Pre-fix, fingerprint_key hashed the whole gpu dict including ``free_mb``
    (a live metric captured at probe time) so every changed free-VRAM reading
    produced a new key -> guaranteed microbench cache misses.
    """
    key_low = fingerprint_key(_gpu_fingerprint(free_mb=1024.0))
    key_high = fingerprint_key(_gpu_fingerprint(free_mb=7168.0))
    assert key_low == key_high


def test_fingerprint_key_ignores_unavailable_reason_text():
    """The unavailable-reason string may embed runtime error text (card 33
    §4.6); keying on it would churn.  GPU presence itself must still matter."""
    fp_a = _gpu_fingerprint(free_mb=1024.0)
    fp_no_gpu_reason_a = Fingerprint(
        **{**fp_a.__dict__, "gpu": None, "gpu_unavailable_reason": "no CUDA"}
    )
    fp_no_gpu_reason_b = Fingerprint(
        **{
            **fp_a.__dict__,
            "gpu": None,
            "gpu_unavailable_reason": "cupy import exploded: traceback...",
        }
    )
    assert fingerprint_key(fp_no_gpu_reason_a) == fingerprint_key(fp_no_gpu_reason_b)
    # GPU presence is stable identity and must still change the key.
    assert fingerprint_key(fp_a) != fingerprint_key(fp_no_gpu_reason_a)


def test_fingerprint_key_still_sensitive_to_stable_gpu_identity():
    """Stable identity (total_mb, name, CC, cupy version) must keep mattering
    (card 33 §4.6: key on stable identity, not live metrics)."""
    base = fingerprint_key(_gpu_fingerprint(free_mb=1024.0))
    assert fingerprint_key(_gpu_fingerprint(free_mb=1024.0, total_mb=8192.0)) != base
    other_gpu = _gpu_fingerprint(free_mb=1024.0)
    other_gpu.gpu["name"] = "RTX 4090"
    assert fingerprint_key(other_gpu) != base


def test_every_probe_guarded_when_psutil_missing(monkeypatch):
    # Simulate a host without psutil: every lazy "import psutil" raises.
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(sys.modules, "wmi", None)
    fp = collect_fingerprint()  # must not raise
    assert isinstance(fp.ram_total_mb, int)
    assert fp.cores_physical >= 1
    assert fp.cores_logical >= 1


def test_dimm_probe_failure_degrades_to_unknown(monkeypatch):
    def boom():
        raise FileNotFoundError("wmic removed on build 26300")

    monkeypatch.setattr(cap, "_probe_dimms_wmi", boom)
    monkeypatch.setattr(cap, "_probe_dimms_powershell", boom)
    monkeypatch.setattr(cap, "_probe_gpu", lambda: (None, "simulated outage"))
    fp = collect_fingerprint()
    assert fp.dimm_count is None
    assert fp.dimm_speed_mts is None
    assert fp.channel_estimate == "unknown"
    assert fp.gpu is None
    assert fp.gpu_unavailable_reason == "simulated outage"


def test_gpu_fields_none_safe_on_cpu_only(monkeypatch):
    def broken_gpu_info():
        raise RuntimeError("cupy import exploded")

    monkeypatch.setattr("astrostack.gpu.get_device_info", broken_gpu_info)
    monkeypatch.setattr("astrostack.gpu.gpu_unavailable_reason", lambda: "no CUDA")
    fp = collect_fingerprint()
    assert fp.gpu is None
    assert fp.gpu_unavailable_reason == "no CUDA"


def test_channel_estimate_is_one_of_the_literals():
    fp = collect_fingerprint()
    assert fp.channel_estimate in {"single", "dual", "unknown"}


def test_disk_kind_is_bounded_literal():
    assert cap.disk_kind() in {"ssd", "unknown"}
    # Cached: a second call returns the same verdict for the same drive.
    assert cap.disk_kind() == cap.disk_kind()


def test_fingerprint_captures_pinned_env(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("ASTROSTACK_IMPL_STENCIL", "gpu")
    fp = collect_fingerprint()
    assert fp.env["OPENBLAS_NUM_THREADS"] == "1"
    assert fp.env["ASTROSTACK_IMPL_STENCIL"] == "gpu"


@pytest.mark.parametrize(
    "count,expected",
    [(1, "single"), (2, "dual"), (4, "unknown")],
)
def test_channel_estimate_from_dimm_count(monkeypatch, count, expected):
    monkeypatch.setattr(cap, "_probe_dimms_wmi", lambda: (count, 3200))
    monkeypatch.setattr(cap, "_probe_dimms_powershell", lambda: (_ for _ in ()).throw(OSError))
    count_, speed, channel = cap._probe_dimms()
    assert (count_, channel) == (count, expected)
    assert speed == 3200
