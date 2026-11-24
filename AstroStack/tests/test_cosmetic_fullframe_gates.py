"""Card 127 — the full-frame cosmetic gates, the named GPU->CPU fallback
and the class-MAD fold that keeps the warm-flag pass off its slow path.

What happened (2026-11-23, measured): the screening's warm-flag pass
(``warm_excess_flags``) received ``class_mads=None`` because the call
site gated the floors on ``register_grbg``, so ``cosmetic_correction``
re-derived them internally; under the 31-thread screening pool the
device route OOM'd (19 calls x 1303 MB measured peak) and silently fell
back to the CPU reference (37x the mosaic each = the machine's RAM-full
incident), turning 0.44 s/frame into 21-33 s/frame.

All pins here are CPU-runnable (S23): the GPU route is stubbed, the
memory probes are monkeypatched, and the arrays are tiny (the full-frame
threshold is lowered so the small fixtures exercise the same code).
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

import astrostack.cosmetic as cs


def _mosaic(h: int = 64, w: int = 64, *, spike: bool = True,
            nan_px: bool = True) -> np.ndarray:
    """Small CFA-ish mosaic: sky pedestal, a 1-site spike, one NaN."""
    rng = np.random.default_rng(20261123)
    m = rng.normal(1000.0, 10.0, size=(h, w)).astype(np.float32)
    if spike:
        m[h // 2, w // 2] = 1500.0
    if nan_px:
        m[4, 4] = np.nan
    return m


def _reset_gates(monkeypatch, *, ram_mb: float, vram_mb: float) -> None:
    monkeypatch.setattr(cs, "_GATES", None)
    import astrostack.device as device

    monkeypatch.setattr(device, "_free_ram_mb", lambda *a, **k: ram_mb)
    monkeypatch.setattr(device, "_free_vram_mb", lambda *a, **k: vram_mb)


# ---------------------------------------------------------------- sizing


def test_gates_size_from_this_machines_free_memory(monkeypatch):
    # 39x37 MB/call at a 1 MB frame: a big box gets several slots ...
    _reset_gates(monkeypatch, ram_mb=16_000, vram_mb=8_000)
    dev, cpu = cs._fullframe_cosmetic_gates(1_000_000)
    assert dev is not None
    # 8000*0.5 // 39 = 102 -> clamped to 8
    assert dev._initial_value == 8
    # 16000*0.5 // 37 = 216 -> clamped to 8
    assert cpu._initial_value == 8


def test_gates_shrink_on_a_small_machine(monkeypatch):
    _reset_gates(monkeypatch, ram_mb=2_000, vram_mb=1_500)
    dev, cpu = cs._fullframe_cosmetic_gates(1_000_000)
    # 1500*0.5 // 39 = 19 -> 8 (clamped) but the RAM story is the point:
    # 2000*0.5 // 37 = 27 -> 8; use a bigger frame to see the shrink
    _reset_gates(monkeypatch, ram_mb=2_000, vram_mb=1_500)
    dev, cpu = cs._fullframe_cosmetic_gates(64_000_000)
    assert dev is None                       # 750 MB < one 2.5 GB call
    assert cpu._initial_value == 1           # serialised, but it runs


def test_pool_cap_is_lifted_to_hold_the_device_slots():
    """card 130: the import-time ~512 MiB CuPy pool cap must not starve
    the full-frame device route (the product OOM'd 19/19 calls AT THE
    CAP and silently became the 37x-mosaic CPU path)."""

    class _FakePool:
        def __init__(self, limit):
            self.limit = limit

        def get_limit(self):
            return self.limit

        def set_limit(self, size=None):
            self.limit = size

    class _FakeRuntime:
        free = 8_000_000_000

        @classmethod
        def memGetInfo(cls):
            return (cls.free, 8_500_000_000)

    class _FakeCp:
        def __init__(self):
            self.pool = _FakePool(512 * 1024**2)

        class cuda:
            runtime = _FakeRuntime

        def get_default_memory_pool(self):
            return self.pool

    fake = _FakeCp()
    cap = cs._lift_pool_cap_mb(1300, cp=fake)
    assert fake.pool.limit == int(1300 * 1e6 * 1.1)      # one call + 10 %
    assert cap >= 1300
    # never shrinks a larger cap (registration_gpu's rule)
    cs._lift_pool_cap_mb(10, cp=fake)
    assert fake.pool.limit == int(1300 * 1e6 * 1.1)
    # an UNLIMITED pool (limit 0) is left alone — "lifting" it to a
    # finite cap would be a shrink (the bug this pin exists for)
    unlimited = _FakeCp()
    unlimited.pool.limit = 0
    assert cs._lift_pool_cap_mb(1300, cp=unlimited) == 0.0
    assert unlimited.pool.limit == 0
    # bounded by 0.9 x free VRAM (the no-overflow directive)
    _FakeRuntime.free = 1_000_000_000
    tiny = _FakeCp()
    cs._lift_pool_cap_mb(1300, cp=tiny)
    assert tiny.pool.limit == int(1_000_000_000 * 0.9)
    _FakeRuntime.free = 8_000_000_000


def test_no_gpu_means_the_device_route_is_never_attempted(monkeypatch):
    _reset_gates(monkeypatch, ram_mb=8_000, vram_mb=0)
    dev, cpu = cs._fullframe_cosmetic_gates(1_000_000)
    assert dev is None
    assert cpu._initial_value >= 1
    # the route is not merely gated — it is never CALLED (no cupy import
    # cost, no OOM surface)
    calls = []
    monkeypatch.setattr(cs, "_cosmetic_gpu", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(cs, "_FULLFRAME_BYTES", 1024)
    cs.cosmetic_correction(
        _mosaic(32, 32), sigma=8.0, warm_fraction=0.0, mask_only=True)
    assert calls == []


# ------------------------------------------------- named loud fallback


def test_gpu_fallback_is_named_loud_and_bit_exact(monkeypatch, caplog):
    m = _mosaic()
    mads = cs._class_mads_from(m)

    def boom(*a, **k):
        raise RuntimeError("forced device failure")

    monkeypatch.setattr(cs, "_cosmetic_gpu", boom)
    cs.FALLBACK_NOTICES.clear()
    with caplog.at_level(logging.WARNING, logger="astrostack.cosmetic"):
        out, mask = cs.cosmetic_correction(
            m, sigma=8.0, warm_fraction=1e-9, class_mads=mads, mask_only=True,
            use_gpu=True,   # force the device route on a small fixture
        )
    # named + loud: recorded, and the reason is in the message
    assert any("forced device failure" in key for key in cs.FALLBACK_NOTICES)
    assert "forced device failure" in caplog.text
    # and the CPU result is the reference recipe, bit for bit
    ref, ref_mask = cs._cosmetic_cpu_reference(
        m, sigma=8.0, warm_fraction=1e-9, class_mads=mads, mask_only=True,
    )
    assert np.array_equal(mask, ref_mask, equal_nan=True)
    assert out is None and ref is None


def test_fallback_notice_counts_every_occurrence_but_prints_once(monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("same reason")

    monkeypatch.setattr(cs, "_cosmetic_gpu", boom)
    cs.FALLBACK_NOTICES.clear()
    for _ in range(3):
        cs._cosmetic_fallback_notice("gpu", RuntimeError("same reason"))
    key = "gpu:RuntimeError: same reason"
    assert cs.FALLBACK_NOTICES[key] == 3
    assert capsys.readouterr().err.count("same reason") == 1


# ------------------------------------------------------- RAM/VRAM bound


def test_cpu_gate_bounds_concurrent_fullframe_work(monkeypatch):
    """N threads inside the full-frame path never exceed the gate's slots.

    Proves the RAM bound directly: the per-call peak is 37x the mosaic,
    so `slots` concurrent calls is the run's worst case (the 2026-11-23
    incident was 19 calls x 37x with NO gate).
    """
    _reset_gates(monkeypatch, ram_mb=200, vram_mb=0)     # 100 MB // 28.5 MB = 3
    monkeypatch.setattr(cs, "_FULLFRAME_BYTES", 1024)
    real = cs._cosmetic_cpu_reference
    live = [0, 0]
    lock = threading.Lock()

    def counted(*a, **k):
        with lock:
            live[0] += 1
            live[1] = max(live[1], live[0])
        time.sleep(0.02)
        try:
            return real(*a, **k)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(cs, "_cosmetic_cpu_reference", counted)
    m = _mosaic(512, 512)   # 1 MB -> the gate sizes against 37 MB/call
    threads = [threading.Thread(
        target=cs.cosmetic_correction,
        args=(m,), kwargs=dict(sigma=8.0, warm_fraction=0.0, mask_only=True),
    ) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    dev, cpu = cs._fullframe_cosmetic_gates(m.nbytes)
    assert cpu._initial_value == 3
    assert live[1] <= cpu._initial_value, (
        f"{live[1]} concurrent full-frame calls with a "
        f"{cpu._initial_value}-slot gate")


def test_gate_math_tracks_the_card132_footprint():
    """The sizing constants are the MEASURED footprints (doctrine #9):
    28.5x the mosaic for both routes since card 132 (was 39x/37x)."""
    assert cs._FULLFRAME_DEVICE_X == 28.5
    assert cs._FULLFRAME_CPU_X == 28.5


# ----------------------------------------------- the class-MAD fold


def test_class_mads_do_not_change_the_flags():
    """given vs None: identical masks (the fold is value-neutral)."""
    m = _mosaic()
    mads = cs._class_mads_from(m)
    a = cs.warm_excess_flags(m, sigma=8.0, class_mads=None)
    b = cs.warm_excess_flags(m, sigma=8.0, class_mads=mads)
    assert np.array_equal(a, b)


def test_screening_computes_class_mads_once_for_the_flag_pass(monkeypatch):
    """Card 129: ONE device pass per frame computes flags AND floors.

    Before card 127 the floors were computed only for cosmetic_mads_out
    (the flag pass re-derived them internally = the wall/RAM bomb); card
    127 computed them twice (once for the cache, once shared); card 129
    folds them INTO the flag pass itself — the standalone
    ``_class_mads_from`` call is gone and the values are the shared
    core's (bit-identical, card 89/105 pins).
    """
    from astrostack.fits_stack import _screen_frames
    from astrostack.quality.auto_exclusion import ExclusionPolicy

    import tempfile
    from pathlib import Path
    from astropy.io import fits

    from astrostack.fits_io import read_tile

    m = _mosaic(64, 64)
    calls = []
    real_values = cs._class_mads_values
    real_from = cs._class_mads_from
    standalone = []

    def counted_values(grid, cp=None):
        calls.append(getattr(grid, "shape", None))
        return real_values(grid, cp=cp)

    def counted_from(values, **k):
        standalone.append(1)
        return real_from(values, **k)

    monkeypatch.setattr(cs, "_class_mads_values", counted_values)
    monkeypatch.setattr(cs, "_class_mads_from", counted_from)
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i in range(3):
            p = Path(td) / f"f{i}.fits"
            fits.PrimaryHDU(np.where(np.isfinite(m), m, 0).astype(np.float32)
                            ).writeto(p)
            paths.append(p)
        flags_out: dict = {}
        mads_out: dict = {}
        rejected, stats = _screen_frames(
            paths, m.shape,
            stat_policy=ExclusionPolicy(),
            workers=1,
            cosmetic_mads_out=mads_out,      # also requested: shared once
            warm_flags_out=flags_out,
        )
        kept = set(paths) - {p for p, _ in rejected}
        # ONE shared-core computation per kept frame; the standalone
        # lock-guarded entry is never called on the flag route
        assert len(calls) == len(kept)
        assert standalone == []
        assert set(flags_out) == kept
        assert set(mads_out) == kept
        # the cached floors are the standalone values, bit for bit
        for p in kept:
            expected = real_from(
                np.asarray(read_tile(p, 0, m.shape[0]), dtype=np.float32))
            assert np.array_equal(mads_out[p], expected), p

        # a flags-only pass computes the floors once per frame too (they
        # are the flags' own threshold floors) and yields the same flags
        calls.clear()
        standalone.clear()
        flags_only: dict = {}
        _screen_frames(
            paths, m.shape,
            stat_policy=ExclusionPolicy(),
            workers=1,
            warm_flags_out=flags_only,
        )
        assert len(calls) == len(kept)
        assert standalone == []
        for p, flags in flags_only.items():
            assert np.array_equal(flags, flags_out[p])


def test_flag_pass_returns_the_standalone_floors_bit_identical():
    """``class_mads_out`` from the flag pass == ``_class_mads_from``."""
    m = _mosaic()
    holder: dict = {}
    flags = cs.warm_excess_flags(m, sigma=8.0, class_mads=None,
                                 class_mads_out=holder)
    expected = cs._class_mads_from(m)
    assert "class_mads" in holder
    assert np.array_equal(holder["class_mads"], expected)
    # and the flags are the "floors given" flags (same values inside)
    given = cs.warm_excess_flags(m, sigma=8.0, class_mads=expected)
    assert np.array_equal(flags, given)


def test_class_mads_values_host_device_bit_identical():
    """The shared core (card 129) keeps card 105's parity contract."""
    m = _mosaic()
    host = cs._class_mads_values(m)
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        import pytest
        pytest.skip("no device for the twin")
    dev = cs._class_mads_values(cp.asarray(m), cp=cp)
    assert np.array_equal(host, dev)