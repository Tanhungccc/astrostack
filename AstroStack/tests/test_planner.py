"""Planner tests (card 40 §4): four synthetic tiers, frozen grid, fallback grid.

Every fingerprint is fabricated (no hardware probe); the perf dir is
redirected into tmp_path so plan()'s decision log cannot touch the user's
real ``%LOCALAPPDATA%\\astrostack\\perf``.
"""

from __future__ import annotations

import pytest

from astrostack.perf import planner
from astrostack.perf import policy
from astrostack.perf.capability import Fingerprint

CANARY_SHAPE = (2160, 3840)  # real canary frame shape


def _fp(
    *,
    gpu_free_mb: int | None = None,
    cores_physical: int = 16,
    cores_logical: int = 32,
    ram_mb: int = 32768,
) -> Fingerprint:
    gpu = (
        {"name": "RTX 5060", "total_mb": 16384, "free_mb": gpu_free_mb}
        if gpu_free_mb is not None
        else None
    )
    return Fingerprint(
        cpu_model="synthetic",
        cores_physical=cores_physical,
        cores_logical=cores_logical,
        ram_total_mb=ram_mb,
        dimm_count=2,
        dimm_speed_mts=3200,
        channel_estimate="dual",
        gpu=gpu,
        gpu_unavailable_reason=None if gpu else "no CUDA",
        libs={},
        env={"OPENBLAS_NUM_THREADS": "1"},
    )


@pytest.fixture(autouse=True)
def _isolated_perf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    yield


def test_gpu_full_tier_caps_batch_and_rows():
    plan = planner.plan(CANARY_SHAPE, 30, (), _fp(gpu_free_mb=8192))
    assert policy.resolve_tier(_fp(gpu_free_mb=8192)) == "gpu-full"
    assert plan.device_mode == "cuda"
    assert 1 <= plan.batch <= 8
    rows, cols = plan.grid
    assert 1024 <= rows <= 2048  # GPU-full tile rows clamp (digest 05 §4.7)
    assert cols == CANARY_SHAPE[1]


def test_gpu_lowmem_tier_batch_capped_at_4():
    fp = _fp(gpu_free_mb=3072)
    assert policy.resolve_tier(fp) == "gpu-lowmem"
    plan = planner.plan(CANARY_SHAPE, 30, (), fp)
    assert plan.device_mode == "cuda"
    assert 1 <= plan.batch <= 4
    rows, _cols = plan.grid
    assert 512 <= rows <= 1024


def test_cpu_multi_tier_workers_capped_and_ob1_expected():
    fp = _fp(gpu_free_mb=None, cores_physical=16, cores_logical=32, ram_mb=32768)
    assert policy.resolve_tier(fp) == "cpu-multi"
    plan = planner.plan(CANARY_SHAPE, 30, (), fp)
    assert plan.device_mode == "cpu"
    assert plan.workers == min(8, 16 - 1)  # min(8, physical-1)
    assert plan.workers <= 8
    assert plan.batch == 1
    # The tier expects OPENBLAS_NUM_THREADS=1 upstream (env captured in fp).
    assert fp.env["OPENBLAS_NUM_THREADS"] == "1"


def test_cpu_small_tile_clamped_64_256():
    fp = _fp(gpu_free_mb=None, cores_physical=4, cores_logical=4, ram_mb=6144)
    assert policy.resolve_tier(fp) == "cpu-small"
    plan = planner.plan(CANARY_SHAPE, 30, (), fp)
    assert 64 <= plan.tile_mb <= 256
    assert plan.workers == 4  # workers = cores
    assert plan.batch == 1


def test_grid_is_frozen_identical_for_identical_inputs():
    fp = _fp(gpu_free_mb=8192)
    first = planner.plan(CANARY_SHAPE, 30, ("wsc",), fp)
    second = planner.plan(CANARY_SHAPE, 30, ("wsc",), fp)
    assert first == second  # frozen dataclass equality => identical grid


def test_cpu_fallback_grid_present_and_differs_on_vram_driven_tile():
    fp = _fp(gpu_free_mb=8192, ram_mb=32768)
    plan = planner.plan(CANARY_SHAPE, 30, (), fp)
    assert isinstance(plan.cpu_fallback_grid, tuple) and len(plan.cpu_fallback_grid) == 2
    # GPU rows are clamped to <= 2048 while the RAM-derived CPU rows reach the
    # full frame height (2160): the VRAM-driven tile must differ from CPU.
    assert plan.grid[0] <= 2048
    assert plan.cpu_fallback_grid[0] == CANARY_SHAPE[0]
    assert plan.cpu_fallback_grid != plan.grid


def test_stage_weights_influence_tile(monkeypatch):
    from astrostack import device as device_mod

    monkeypatch.setattr(device_mod, "_STAGE_WEIGHTS", {"wsc": 100.0})
    fp = _fp(gpu_free_mb=None, cores_physical=16, cores_logical=32, ram_mb=32768)
    light = planner.plan(CANARY_SHAPE, 30, (), fp)
    heavy = planner.plan(CANARY_SHAPE, 30, ("wsc",), fp)
    assert heavy.tile_mb < light.tile_mb
    # And the clamps still hold.
    assert 64 <= heavy.tile_mb <= 2048


def test_plan_validates_inputs():
    fp = _fp(gpu_free_mb=None)
    with pytest.raises(ValueError):
        planner.plan((0, 100), 5, (), fp)
    with pytest.raises(ValueError):
        planner.plan("bad", 5, (), fp)
    with pytest.raises(ValueError):
        planner.plan(CANARY_SHAPE, 0, (), fp)


def test_pinned_slab_zero_on_cpu_positive_on_gpu():
    cpu_plan = planner.plan(CANARY_SHAPE, 30, (), _fp(gpu_free_mb=None))
    gpu_plan = planner.plan(CANARY_SHAPE, 30, (), _fp(gpu_free_mb=8192))
    assert cpu_plan.pinned_slab_bytes == 0
    assert gpu_plan.pinned_slab_bytes > 0


def test_plan_is_frozen_no_midrun_mutation():
    """Card 33 §3(e): the plan grid is frozen for the whole run — mutating a
    consumed Plan must raise, so a mid-run backend/tile flip is impossible
    through the plan object."""
    import dataclasses

    plan = planner.plan(CANARY_SHAPE, 30, (), _fp(gpu_free_mb=8192))
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.batch = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.grid = (64, 64)
