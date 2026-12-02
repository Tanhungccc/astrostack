"""Regression & parity tests for Chronos Đ1/Đ4 I/O pool, Rust class_mads, and GPU moments."""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
import pytest

from astrostack.cosmetic import _class_mads_from, _class_mads_values
from astrostack.raw_frame_pool import RawFramePool


def test_rust_class_mads_bit_exact_parity(monkeypatch):
    """Rust u16/f32 class_mads_cfa matches NumPy reference bit-for-bit."""
    rng = np.random.default_rng(20261202)
    u16_mosaic = rng.integers(800, 1800, size=(31, 42), dtype=np.uint16)
    f32_mosaic = u16_mosaic.astype(np.float32) + rng.normal(
        0.0, 0.25, size=(31, 42)
    ).astype(np.float32)
    f32_mosaic[0, 0] = np.nan
    f32_mosaic[5, 7] = np.inf

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    ref_u16 = _class_mads_from(u16_mosaic)
    ref_f32 = _class_mads_values(f32_mosaic)

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    rs_u16 = _class_mads_from(u16_mosaic)
    rs_f32 = _class_mads_values(f32_mosaic)

    np.testing.assert_array_equal(rs_u16, ref_u16)
    np.testing.assert_array_equal(rs_f32, ref_f32)


def test_rust_class_mads_concurrent_threads():
    """Concurrent host threads compute identical u16 floors without lock or GIL issues."""
    rng = np.random.default_rng(7)
    arr = rng.integers(1000, 2500, size=(128, 128), dtype=np.uint16)
    expected = _class_mads_from(arr)
    results: list[np.ndarray] = []
    lock = threading.Lock()

    def worker():
        out = _class_mads_from(arr)
        with lock:
            results.append(out)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_raw_frame_pool_single_read_and_memmap_spill(tmp_path):
    """D1+D4: read each frame at most once, obey strict RAM cap, spill rest, unlink cleanly."""
    rng = np.random.default_rng(42)
    h, w = 64, 80
    frame_bytes = h * w * 2  # 10,240 bytes
    paths = [tmp_path / f"f_{i:02d}.fits" for i in range(10)]
    ground = {
        p: rng.integers(100, 5000, size=(h, w), dtype=np.uint16)
        for p in paths
    }
    read_calls: dict[Path, int] = {p: 0 for p in paths}
    call_lock = threading.Lock()

    def fake_reader(path, ys, ye, xs=0, xe=None, *, preserve_uint16=False):
        xe = w if xe is None else xe
        with call_lock:
            read_calls[Path(path)] += 1
        sub = ground[Path(path)][ys:ye, xs:xe]
        return sub.copy() if preserve_uint16 else sub.astype(np.float32)

    spill_dir = tmp_path / "spill"
    # Budget allows exactly 3 uint16 frames in RAM; remaining 7 must spill to memmap.
    pool = RawFramePool(
        paths,
        (h, w),
        fake_reader,
        ram_budget_bytes=3 * frame_bytes,
        spill_dir=spill_dir,
        disk_reserve_bytes=0,
    )
    try:
        # First populate full frames (simulates registration pass)
        for p in paths:
            got = pool.get_full(p, preserve_uint16=True)
            np.testing.assert_array_equal(got, ground[p])
        # Second pass reads 5 bands per frame across all 10 frames (50 region reads)
        for ys, ye in ((0, 16), (12, 32), (28, 48), (44, 60), (50, 64)):
            for p in paths:
                got_u16 = pool.read_region(p, ys, ye, 4, 70, preserve_uint16=True)
                np.testing.assert_array_equal(got_u16, ground[p][ys:ye, 4:70])
                got_f32 = pool.read_region(p, ys, ye, 4, 70, preserve_uint16=False)
                np.testing.assert_array_equal(
                    got_f32, ground[p][ys:ye, 4:70].astype(np.float32)
                )

        # Every frame was read ONCE (not 1 + 10 = 11 times)
        assert all(c == 1 for c in read_calls.values()), read_calls
        st = pool.stats()
        assert st["ram_frames"] == 3
        assert st["spill_frames"] == 7
        assert st["spill_mode"] == "mmap"
        assert pool.all_cached(paths)
        assert list(spill_dir.glob("astrostack-rawpool-*.dat")), "expected active spill file"
    finally:
        pool.close()

    # Deterministic cleanup: zero leftover spill files on disk
    assert list(spill_dir.glob("astrostack-rawpool-*.dat")) == []


def test_raw_frame_pool_readinto_mode_for_extreme_stacks(tmp_path):
    """When spill size exceeds mmap budget (e.g. 1,000x4K), auto-select readinto stream."""
    rng = np.random.default_rng(123)
    h, w = 48, 64
    frame_bytes = h * w * 2
    paths = [tmp_path / f"big_{i:02d}.fits" for i in range(6)]
    ground = {p: rng.integers(500, 4000, size=(h, w), dtype=np.uint16) for p in paths}
    reads = {p: 0 for p in paths}

    def fake_reader(path, ys, ye, xs=0, xe=None, *, preserve_uint16=False):
        xe = w if xe is None else xe
        reads[Path(path)] += 1
        sub = ground[Path(path)][ys:ye, xs:xe]
        return sub.copy() if preserve_uint16 else sub.astype(np.float32)

    pool = RawFramePool(
        paths,
        (h, w),
        fake_reader,
        ram_budget_bytes=2 * frame_bytes,
        mmap_budget_bytes=0,
        spill_dir=tmp_path / "spill",
        disk_reserve_bytes=0,
    )
    try:
        for p in paths:
            np.testing.assert_array_equal(pool.get_full(p, preserve_uint16=True), ground[p])
        batch_u16 = pool.read_regions_batch(paths, 8, 32, 0, w, preserve_uint16=True)
        for p, got in zip(paths, batch_u16):
            np.testing.assert_array_equal(got, ground[p][8:32, :])
        batch_crop = pool.read_regions_batch(paths, 4, 20, 10, 50, preserve_uint16=False)
        for p, got in zip(paths, batch_crop):
            np.testing.assert_array_equal(got, ground[p][4:20, 10:50].astype(np.float32))
        assert all(v == 1 for v in reads.values()), reads
        st = pool.stats()
        assert st["spill_mode"] == "readinto"
        assert st["ram_frames"] == 2
        assert st["spill_frames"] == 4
    finally:
        pool.close()
    assert list((tmp_path / "spill").glob("astrostack-rawpool-*.dat")) == []


def test_raw_frame_pool_tight_disk_fallback(tmp_path):
    """When spill disk headroom is tight (e.g. 1,000x4K), degrade to streaming without RAM OOM."""
    h, w = 32, 32
    frame_bytes = h * w * 2
    paths = [tmp_path / f"f_{i:02d}.fits" for i in range(6)]
    ground = {
        p: np.full((h, w), 100 + i, dtype=np.uint16)
        for i, p in enumerate(paths)
    }

    def fake_reader(path, ys, ye, xs=0, xe=None, *, preserve_uint16=False):
        xe = w if xe is None else xe
        sub = ground[Path(path)][ys:ye, xs:xe]
        return sub.copy() if preserve_uint16 else sub.astype(np.float32)

    pool = RawFramePool(
        paths,
        (h, w),
        fake_reader,
        ram_budget_bytes=2 * frame_bytes,
        spill_dir=tmp_path / "spill",
        # Huge reserve forces spill refusal cleanly
        disk_reserve_bytes=10 * 1024**5,
    )
    try:
        for p in paths:
            sub = pool.read_region(p, 0, 16, 0, 16, preserve_uint16=True)
            np.testing.assert_array_equal(sub, ground[p][:16, :16])
        st = pool.stats()
        assert st["ram_frames"] == 2
        assert st["spill_frames"] == 0
    finally:
        pool.close()


def test_cuda_finish_moments_device_bit_exact():
    """CUDA device-resident sigma-clip moment loop matches finish_moments bitwise."""
    try:
        import cupy as cp
        from astrostack.backends import CudaBackend

        backend = CudaBackend()
    except Exception:
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(99)
    frames = rng.normal(1000.0, 20.0, size=(12, 16, 16, 3)).astype(np.float32)
    frames[3, 4:7, 4:7, :] += 500.0  # synthetic cosmic ray / satellite streak
    frames_dev = cp.asarray(frames)

    # Reference host-roundtrip path
    c_ref = s_ref = None
    for _pass in range(3):
        acc = backend.create_moment_accumulator((16, 16, 3))
        for i0 in range(0, 12, 4):
            backend.add_moment_batch_device(
                acc, frames_dev[i0:i0 + 4], center=c_ref, spread=s_ref,
                sigma_low=3.0, sigma_high=3.0,
            )
        c_ref, s_ref = backend.finish_moments(acc)

    # Device-resident path
    c_dev = s_dev = None
    c_fast = None
    for _pass in range(3):
        acc = backend.create_moment_accumulator((16, 16, 3))
        can_clip = lower = upper = None
        if c_dev is not None and s_dev is not None:
            can_clip, lower, upper = backend.clip_bounds_device(
                c_dev, s_dev, 3.0, 3.0
            )
        for i0 in range(0, 12, 4):
            backend.add_moment_batch_device(
                acc, frames_dev[i0:i0 + 4], center=None, spread=None,
                sigma_low=3.0, sigma_high=3.0,
                can_clip=can_clip, lower=lower, upper=upper,
            )
        if _pass < 2:
            c_dev, s_dev, _ = backend.finish_moments_device(acc)
        else:
            c_fast, _ = backend.finish_moments(acc)

    np.testing.assert_array_equal(c_fast, c_ref)


def test_phase_b2_rust_screening_stats_parity(monkeypatch, tmp_path):
    """Rust cfa_class_medians, frame_stats_from_data, and screening_stats_from_data match Python."""
    from astrostack.fits_stack import _cfa_class_medians, screening_stats_from_data
    from astrostack.quality.auto_exclusion import ExclusionPolicy, frame_stats_from_data

    rng = np.random.default_rng(20261203)
    h, w = 64, 80
    u16_mosaic = rng.integers(900, 1600, size=(h, w), dtype=np.uint16)
    u16_mosaic[8:12, 12:16] += 4000  # synthetic star
    f32_mosaic = u16_mosaic.astype(np.float32)
    f32_mosaic[1, 2] = np.nan
    policy = ExclusionPolicy()
    dummy_path = tmp_path / "frame_001.fit"

    # 1. Disable Rust -> Python reference
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    py_meds_u16 = {
        pat: _cfa_class_medians(u16_mosaic, pat)
        for pat in ("GRBG", "RGGB", "BGGR", "GBRG")
    }
    py_meds_f32 = _cfa_class_medians(f32_mosaic, "GRBG")
    py_stat_f32 = frame_stats_from_data(dummy_path, f32_mosaic, policy)
    py_screen = screening_stats_from_data(
        u16_mosaic.astype(np.float32),
        dummy_path,
        (h, w),
        stat_policy=policy,
        cfa_pattern="GRBG",
        want_medians=True,
        want_class_mads=True,
        raw=u16_mosaic,
    )

    # 2. Enable Rust -> compare
    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    for pat, ref_map in py_meds_u16.items():
        got = _cfa_class_medians(u16_mosaic, pat)
        for k, rv in ref_map.items():
            assert abs(got[k] - rv) == 0.0, f"{pat} {k}: {got[k]} vs {rv}"

    got_f32 = _cfa_class_medians(f32_mosaic, "GRBG")
    for k, rv in py_meds_f32.items():
        assert abs(got_f32[k] - rv) <= 1e-5, f"f32 {k}: {got_f32[k]} vs {rv}"

    rs_stat_f32 = frame_stats_from_data(dummy_path, f32_mosaic, policy)
    assert rs_stat_f32.n_samples == py_stat_f32.n_samples
    assert abs(rs_stat_f32.raw_median - py_stat_f32.raw_median) <= 1e-5
    assert abs(rs_stat_f32.star_masked_median - py_stat_f32.star_masked_median) <= 1e-5
    assert abs(rs_stat_f32.scales[0] - py_stat_f32.scales[0]) <= 1e-5

    rs_screen = screening_stats_from_data(
        u16_mosaic.astype(np.float32),
        dummy_path,
        (h, w),
        stat_policy=policy,
        cfa_pattern="GRBG",
        want_medians=True,
        want_class_mads=True,
        raw=u16_mosaic,
    )
    assert rs_screen[0] == py_screen[0]  # reason
    assert rs_screen[1].n_samples == py_screen[1].n_samples
    assert abs(rs_screen[1].raw_median - py_screen[1].raw_median) == 0.0
    assert abs(rs_screen[1].star_masked_median - py_screen[1].star_masked_median) == 0.0
    assert abs(rs_screen[1].scales[0] - py_screen[1].scales[0]) <= 1e-5
    for k, rv in py_screen[2].items():
        assert abs(rs_screen[2][k] - rv) == 0.0
    np.testing.assert_array_equal(rs_screen[3], py_screen[3])


def test_phase_b2_rust_clean_green_superpixels_parity():
    """Rust grbg_clean_green_superpixels matches convert_pattern_to_grbg + _cosmetic_tile + grbg_green_superpixels."""
    import astrostack_core_rs
    from astrostack.cfa import convert_pattern_to_grbg, grbg_green_superpixels
    from astrostack.cosmetic import _class_mads_from
    from astrostack.fits_stack import _cosmetic_tile

    rs_q = astrostack_core_rs.quality
    rng = np.random.default_rng(77)
    h, w = 48, 64
    base = rng.normal(1100.0, 12.0, size=(h, w))
    # Star at (24, 32) plus isolated hot pixel at (10, 11) and (20, 20)
    yy, xx = np.mgrid[0:h, 0:w]
    base += 3000.0 * np.exp(-((yy - 24.0) ** 2 + (xx - 32.0) ** 2) / (2 * 1.8**2))
    base[10, 11] = 28000.0
    base[20, 20] = 29000.0
    u16_mosaic = np.clip(np.round(base), 0, 65535).astype(np.uint16)

    mads = _class_mads_from(u16_mosaic)
    mads4 = [float(v) for v in mads.ravel()]

    for pat in ("GRBG", "RGGB", "BGGR", "GBRG"):
        for warm_fraction in (0.0, 0.25):
            for sat_lim in (None, 25000.0):
                # Python reference path
                py_grbg = convert_pattern_to_grbg(u16_mosaic.astype(np.float32), pat)
                py_clean = _cosmetic_tile(py_grbg, None, warm_fraction, cp=None, class_mads=mads)
                if sat_lim is not None:
                    valid = np.isfinite(py_clean) & (py_clean < sat_lim)
                    py_green = grbg_green_superpixels(py_clean, valid)
                else:
                    py_green = grbg_green_superpixels(py_clean)

                # Rust zero-GPU path (u16 and f32)
                rs_u16 = rs_q.grbg_clean_green_superpixels_u16(
                    u16_mosaic, pat, mads4, warm_fraction, sat_lim
                )
                rs_f32 = rs_q.grbg_clean_green_superpixels_f32(
                    u16_mosaic.astype(np.float32), pat, mads4, warm_fraction, sat_lim
                )
                np.testing.assert_array_equal(np.isnan(rs_u16), np.isnan(py_green))
                np.testing.assert_array_equal(np.isnan(rs_f32), np.isnan(py_green))
                fin = np.isfinite(py_green)
                assert np.max(np.abs(rs_u16[fin] - py_green[fin])) <= 1e-4
                assert np.max(np.abs(rs_f32[fin] - py_green[fin])) <= 1e-4


def test_phase_b2_drizzle_tile_via_raw_frame_pool(tmp_path):
    """_drizzle_tile routed through RawFramePool reads each frame once and matches direct reads bitwise."""
    from astropy.io import fits
    from astrostack.backends import CpuBackend
    from astrostack.cfa import RegistrationEstimate
    from astrostack.fits_io import read_tile
    from astrostack.fits_stack import _drizzle_tile

    rng = np.random.default_rng(1234)
    h, w = 64, 64
    paths: list[Path] = []
    for i in range(4):
        p = tmp_path / f"sub_{i}.fits"
        data = rng.integers(900, 1500, size=(h, w), dtype=np.uint16)
        data[28:35, 28:35] += 1500
        hdu = fits.PrimaryHDU(data)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(p, overwrite=True)
        paths.append(p)

    jobs = [
        (
            p,
            RegistrationEstimate(
                source_map=((1.0, 0.0, float(i * 0.25)), (0.0, 1.0, float(i * -0.15))),
                response=0.95,
                method="PHASE",
                dx=float(i * 0.25),
                dy=float(i * -0.15),
            ),
            "GRBG",
        )
        for i, p in enumerate(paths)
    ]

    backend = CpuBackend()
    masters = {"bias": None, "dark": None, "flat": None}
    regions = [(0, 32, 0, 64), (32, 64, 0, 64)]

    # Direct reference output across 2 tiles (each frame read per tile)
    ref_blocks = [
        _drizzle_tile(
            region=reg,
            jobs=jobs,
            shape=(h, w),
            backend=backend,
            masters=masters,
            dark_bias_subtracted=False,
            flat_mean=None,
            reject_saturated=False,
            saturation_limits={},
            warm_fraction=0.0,
            dark_scale=1.0,
            frame_weights=None,
            rejection_map=None,
            scale=2.0,
            pixfrac=0.7,
        )
        for reg in regions
    ]

    # Pooled output through RawFramePool
    read_counts = {p: 0 for p in paths}

    def counted_reader(path, ys, ye, xs=0, xe=None, *, preserve_uint16=False):
        read_counts[Path(path)] += 1
        return read_tile(path, ys, ye, xs, xe, preserve_uint16=preserve_uint16)

    pool = RawFramePool(paths, (h, w), counted_reader)
    try:
        pool_blocks = [
            _drizzle_tile(
                region=reg,
                jobs=jobs,
                shape=(h, w),
                backend=backend,
                masters=masters,
                dark_bias_subtracted=False,
                flat_mean=None,
                reject_saturated=False,
                saturation_limits={},
                warm_fraction=0.0,
                dark_scale=1.0,
                frame_weights=None,
                rejection_map=None,
                scale=2.0,
                pixfrac=0.7,
                region_reader=pool.read_region,
            )
            for reg in regions
        ]
    finally:
        pool.close()

    assert all(c == 1 for c in read_counts.values()), read_counts
    for ref_b, pool_b in zip(ref_blocks, pool_blocks):
        np.testing.assert_array_equal(np.isnan(pool_b), np.isnan(ref_b))
        fin = np.isfinite(ref_b)
        assert float(np.max(np.abs(pool_b[fin] - ref_b[fin]))) <= 1e-6
