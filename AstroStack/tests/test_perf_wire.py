"""Production-wiring tests for the perf item-9 scheduler (card 33 §4.1).

The wiring under test: the CLI perf preflight (cli.main, ``auto_enabled(fp)``
kick) + the fits_stack planner-grid gate (``_perf_resolve_plan_grid``) + the
one run scope bracketing the tile loop.

Frozen semantics asserted here:

T1  default (env unset, cold cache) — the first run collects the probe and
    stays legacy: stack output byte-identical (data sha256, the bench-canary
    determinism convention) to the ``ASTROSTACK_PERF_AUTO=0`` run, and no
    ``perf_plan_applied`` telemetry event.
T2  warm cache + env unset — ``perf_plan_applied{source: cached}`` is
    emitted, the plan tile actually reaches the dispatch telemetry, and the
    stack succeeds.
T3  ``ASTROSTACK_PERF_AUTO=0`` — identical to T1 even with a warm cache.
T4  OOM-halving still engages with a plan applied (fake-CUDA pattern of
    test_fallback_g_hardening): the ``oom_fallback`` attempt reports the
    PLAN tile halved, i.e. halving overrides the plan and is logged.

The perf dir is redirected into tmp_path, the fingerprint is a fixed fake
and bench_op is stubbed, so no test touches the user's real cache, collects
a real probe or initializes CuPy.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import CpuBackend, CudaOutOfMemoryError
import astrostack.device as device_module
import astrostack.fits_stack as fits_stack_module
from astrostack.fits_stack import stack_fits
from astrostack.perf import microbench, policy, registry
from astrostack.perf.capability import Fingerprint
from astrostack.perf.planner import plan as build_plan


# ---------------------------------------------------------------------------
# Isolation + fakes
# ---------------------------------------------------------------------------


def _cpu_small_fp() -> Fingerprint:
    """CPU-only, low-RAM fingerprint -> cpu-small tier (tile clamps at 256)."""
    return Fingerprint(
        cpu_model="test-cpu",
        cores_physical=4,
        cores_logical=8,
        ram_total_mb=2048,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu=None,
        gpu_unavailable_reason=None,
        libs={},
        env={},
    )


def _gpu_full_fp(free_mb: float = 8192.0) -> Fingerprint:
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


@pytest.fixture(autouse=True)
def _isolated_perf(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    monkeypatch.setattr(microbench, "_gpu_ready", lambda: False)
    monkeypatch.setattr(microbench, "bench_op", lambda op, size, device: 0.001)
    monkeypatch.setattr(
        "astrostack.perf.capability.collect_fingerprint", _cpu_small_fp
    )
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO", raising=False)
    monkeypatch.delenv("ASTROSTACK_CUDA_BATCH", raising=False)
    registry.clear_overrides()
    policy.reset_auto_collect()
    registry.end_run()
    yield
    registry.end_run()


def _write_mono_frames(
    directory: Path, n: int = 3, shape: tuple[int, int] = (64, 64), seed: int = 11
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = (500.0 + rng.normal(0, 8, shape)).astype(np.float32)
    paths: list[Path] = []
    for index in range(n):
        arr = base + rng.normal(0, 3, shape).astype(np.float32)
        fits.PrimaryHDU(data=arr).writeto(
            directory / f"f{index}.fit", overwrite=True
        )
        paths.append(directory / f"f{index}.fit")
    return paths


def _write_grbg_frames(
    directory: Path, n: int = 3, side: int = 128, seed: int = 7
) -> list[Path]:
    """Bayer super-pixel fixture (the OOM-halving drizzle fixture shape).

    uint16 like test_fallback_g_hardening: ``reject_saturated`` only
    accepts 8/16-bit integer FITS.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    half = side // 2
    paths: list[Path] = []
    for index in range(n):
        base = 100.0 + rng.normal(0, 5, (half, half, 4))
        mosaic = (
            base.reshape(half, half, 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(side, side)
        )
        hdu = fits.PrimaryHDU(
            data=np.clip(mosaic, 0, 65535).astype(np.uint16)
        )
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["XBAYROFF"] = 0
        hdu.header["YBAYROFF"] = 0
        hdu.writeto(directory / f"f{index}.fit", overwrite=True)
        paths.append(directory / f"f{index}.fit")
    return paths


def _data_sha256(path: Path) -> str:
    """sha256 of the stack's float32 data array (bench-canary convention).

    Byte-identity is asserted at the DATA level on purpose: the stack
    header stamps ``HISTORY elapsed time: ...`` (wall clock), so whole-file
    bytes can never match across runs — the repo's bitwise determinism
    contract (scripts/bench_canary.py) is the data array.
    """
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is not None:
                arr = np.ascontiguousarray(data, dtype=np.float32)
                return hashlib.sha256(arr.tobytes()).hexdigest()
    raise AssertionError(f"no data HDU in {path}")


def _telemetry_events(out_path: Path) -> list[dict]:
    log = Path(out_path).parent / ".astrostack-telemetry.jsonl"
    if not log.is_file():
        return []
    events = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def _decision_events() -> list[dict]:
    path = policy.perf_dir() / "decisions.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


# ---------------------------------------------------------------------------
# T1 — default (env unset, cold cache): collect + no flip, byte-identical
# ---------------------------------------------------------------------------


def test_t1_cold_cache_first_run_is_byte_identical_legacy(tmp_path, monkeypatch):
    frames = _write_mono_frames(tmp_path / "frames")

    # Legacy baseline: the hard-off gate is exactly the pre-wiring behavior.
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "0")
    out_legacy = tmp_path / "legacy" / "stack.fits"
    stack_fits(frames, out_legacy, device="cpu", overwrite=True)

    # Default run (env unset, cold cache): the gate collects + stays legacy.
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO", raising=False)
    assert not microbench.cache_path().is_file()
    out_default = tmp_path / "default" / "stack.fits"
    stack_fits(frames, out_default, device="cpu", overwrite=True)

    assert _data_sha256(out_default) == _data_sha256(out_legacy)
    events = _telemetry_events(out_default)
    assert not [e for e in events if e.get("event") == "perf_plan_applied"]
    # The probe ran exactly once through the policy's own event + cache.
    assert microbench.cache_path().is_file()
    collect = [
        e for e in _decision_events() if e.get("event") == "perf_auto_collect"
    ]
    assert len(collect) == 1
    assert collect[0]["result"] == "collected"


def test_t1b_cli_preflight_kicks_probe_once_and_stays_legacy(tmp_path, monkeypatch):
    """The CLI preflight reuses policy's perf_auto_collect event exactly once.

    Drives cli.main() in-process: the perf_tier + auto_enabled(fp) kick must
    collect on a cold cache, and the SAME run must not flip (no
    perf_plan_applied) — the first-run latch armed by the preflight holds
    through the stack's planner gate.
    """
    from astrostack.cli import main

    frames_dir = tmp_path / "frames"
    frames = _write_mono_frames(frames_dir)
    out = tmp_path / "cli" / "stack.fits"
    assert main(["stack", str(frames_dir), str(out), "--overwrite"]) == 0
    assert microbench.cache_path().is_file()
    collect = [
        e for e in _decision_events() if e.get("event") == "perf_auto_collect"
    ]
    assert len(collect) == 1
    events = _telemetry_events(out)
    assert not [e for e in events if e.get("event") == "perf_plan_applied"]


# ---------------------------------------------------------------------------
# T2 — warm cache + env unset: plan applied from the cache
# ---------------------------------------------------------------------------


def test_t2_warm_cache_applies_frozen_plan(tmp_path, monkeypatch):
    frames = _write_mono_frames(tmp_path / "frames")
    # Deterministic legacy reference (2048) that differs from the fake
    # cpu-small plan tile (256): the frozen grid genuinely disagrees.
    monkeypatch.setattr(
        device_module, "calculate_optimal_tile_size", lambda *a, **k: 2048
    )
    fp = _cpu_small_fp()
    microbench.run_all(fp, budget_s=0.5)  # warm cache (the preflight's job)
    out = tmp_path / "planned" / "stack.fits"

    stack_fits(frames, out, device="cpu", overwrite=True)

    events = _telemetry_events(out)
    applied = [e for e in events if e.get("event") == "perf_plan_applied"]
    assert len(applied) == 1
    assert applied[0]["source"] == "cached"
    assert applied[0]["tile"] == 256
    assert applied[0]["batch"] == 1
    # The plan tile actually reached the run's dispatch, not just the event.
    dispatch = [e for e in events if e.get("event") == "dispatch"]
    assert dispatch and dispatch[-1]["tile_mb"] == 256
    # The stack itself succeeded.
    data = fits.getdata(out)
    assert np.isfinite(data).mean() > 0.5


# ---------------------------------------------------------------------------
# T3 — ASTROSTACK_PERF_AUTO=0: identical to T1 even with a warm cache
# ---------------------------------------------------------------------------


def test_t3_perf_auto_zero_disables_plan_byte_identical(tmp_path, monkeypatch):
    frames = _write_mono_frames(tmp_path / "frames")
    monkeypatch.setattr(
        device_module, "calculate_optimal_tile_size", lambda *a, **k: 2048
    )
    microbench.run_all(_cpu_small_fp(), budget_s=0.5)  # warm cache present
    monkeypatch.setenv("ASTROSTACK_PERF_AUTO", "0")

    out_off = tmp_path / "off" / "stack.fits"
    stack_fits(frames, out_off, device="cpu", overwrite=True)
    out_legacy = tmp_path / "legacy" / "stack.fits"
    stack_fits(frames, out_legacy, device="cpu", overwrite=True)

    assert _data_sha256(out_off) == _data_sha256(out_legacy)
    events = _telemetry_events(out_off)
    assert not [e for e in events if e.get("event") == "perf_plan_applied"]


# ---------------------------------------------------------------------------
# T4 — OOM-halving still engages with a plan present (halving overrides)
# ---------------------------------------------------------------------------


class _FakeCudaBackend(CpuBackend):
    """CpuBackend that satisfies ``isinstance(backend, CudaBackend)``."""

    def __init__(self) -> None:
        CpuBackend.__init__(self)

    def available_memory(self) -> int:
        return 8 * 1024 * 1024 * 1024

    def recommended_batch_size(self, _shape: tuple[int, ...]) -> int:
        return 1


def test_t4_oom_halving_overrides_plan_and_is_logged(tmp_path, monkeypatch):
    frames = _write_grbg_frames(tmp_path / "frames")
    out = tmp_path / "plan_oom" / "stack.fits"

    def fake_create_backend(name: str):
        return _FakeCudaBackend() if name == "cuda" else CpuBackend()

    # The gate must see the SAME fingerprint the cache was warmed with:
    # re-patch the (autouse) fake fingerprint to the GPU-full one.
    monkeypatch.setattr(
        "astrostack.perf.capability.collect_fingerprint", _gpu_full_fp
    )
    monkeypatch.setattr(fits_stack_module, "create_backend", fake_create_backend)
    monkeypatch.setattr(fits_stack_module, "CudaBackend", _FakeCudaBackend)
    # Legacy reference (1024) differs from the gpu-full drizzle plan tile.
    monkeypatch.setattr(
        device_module, "calculate_optimal_tile_size", lambda *a, **k: 1024
    )
    microbench.run_all(_gpu_full_fp(), budget_s=0.5)  # warm cache

    real_drizzle_tile = fits_stack_module._drizzle_tile
    state = {"calls": 0}

    def flaky_drizzle_tile(**kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            raise CudaOutOfMemoryError("simulated tile OOM")
        return real_drizzle_tile(**kwargs)

    monkeypatch.setattr(
        fits_stack_module, "_drizzle_tile", flaky_drizzle_tile
    )

    stack_fits(
        frames,
        out,
        device="cuda",
        register_grbg=True,
        drizzle=True,
        reject_saturated=True,
        overwrite=True,
    )

    events = _telemetry_events(out)
    applied = [e for e in events if e.get("event") == "perf_plan_applied"]
    assert len(applied) == 1, "the plan was not applied on the warm cache"
    plan_tile = int(applied[0]["tile"])
    expected_plan = build_plan((128, 128), len(frames), ("register", "drizzle"), _gpu_full_fp())
    assert plan_tile == int(expected_plan.tile_mb)
    # Halving engaged and reported the PLAN tile halved (attempt 1).
    ooms = [e for e in events if e.get("event") == "oom_fallback"]
    assert ooms, "OOM halving did not engage with a plan present"
    assert ooms[0]["attempt"] == 1
    assert ooms[0]["tile_mb"] == plan_tile >> 1
    assert state["calls"] >= 2, "the tile was not retried after halving"
    # The run completed and the pinned batch env was restored afterwards.
    assert out.is_file()
    data = fits.getdata(out)
    assert np.isfinite(data).mean() > 0.5
    assert "ASTROSTACK_CUDA_BATCH" not in os.environ
