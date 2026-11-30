"""AP-30 acceptance & regression tests for large-session and Dwarf/Seestar edge cases.

Covers the three AP-30 deliverables:
1. Raw dark group with < 3 frames stacks cleanly *without* dark with named
   provenance (never silently skips the whole session or injects 1 noisy dark);
   sessions without flat/bias also succeed cleanly.
2. Compressed FITS (``.fits.fz`` CompImageHDU & ``.fits.gz``) discovery,
   pre-flight free disk space check BEFORE unpacking (loud ``StackError``
   named stop), stale ``.tmp`` cleanup and cache reuse on resume after cancel.
3. Large-session (1,000 frames) streamed execution honoring the 3/4 free-RAM
   budget cleanly without scaling RAM proportionally to N_frames.
"""
from __future__ import annotations

import gzip
import shutil
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.fits_io import (
    discover_fits_files,
    find_fits_files,
    unpack_compressed_fits_to_cache,
)
from astrostack.pilot.plan import DECISION_FIELDS, EngineChoice, Plan
from astrostack.pilot.run import (
    MIN_DARK_FRAMES,
    plan_for,
    resolve_calibration_groups,
    run,
)


def _write_grbg_frame(
    path: Path,
    *,
    shape: tuple[int, int] = (96, 96),
    dy: int = 0,
    dx: int = 0,
    seed: int = 0,
    imagetyp: str = "LIGHT",
    compressed_kind: str | None = None,
) -> Path:
    h, w = shape
    mosaic = np.full((h, w), 120.0, dtype=np.float32)
    if imagetyp == "LIGHT":
        stars = [(24, 30), (48, 60), (70, 20), (36, 78), (60, 44)]
        for y, x in stars:
            yy, xx = y + dy, x + dx
            if 1 <= yy < h - 1 and 1 <= xx < w - 1:
                mosaic[yy - 1 : yy + 2, xx - 1 : xx + 2] += 4000.0
                mosaic[yy, xx] += 12000.0
    rng = np.random.default_rng(1000 + seed)
    mosaic += rng.normal(0.0, 3.0, size=mosaic.shape).astype(np.float32)

    hdr = fits.Header()
    hdr["BAYERPAT"] = "GRBG"
    hdr["EXPTIME"] = 10.0
    hdr["IMAGETYP"] = imagetyp

    if compressed_kind == "fz":
        hdu = fits.CompImageHDU(data=mosaic, header=hdr, compression_type="RICE_1")
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    elif compressed_kind == "gz":
        raw_tmp = path.with_suffix(".raw_tmp.fits")
        fits.PrimaryHDU(data=mosaic, header=hdr).writeto(raw_tmp, overwrite=True)
        with open(raw_tmp, "rb") as src, gzip.open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        raw_tmp.unlink()
    else:
        fits.PrimaryHDU(data=mosaic, header=hdr).writeto(path, overwrite=True)
    return path


def _test_plan(frames: list[Path], shape=(96, 96)) -> Plan:
    from dataclasses import replace
    from astrostack.ai.agent import recommend_config

    an = _fast_analysis(frames, shape=shape)
    rec = dict(recommend_config(an))
    rec["quality_threshold"] = 0.0
    rec["drizzle"] = False
    rec["equalize_cfa"] = False
    rec["device"] = "cpu"
    p = plan_for(
        an,
        recommendation=rec,
        pinned={"quality_threshold", "drizzle", "equalize_cfa", "device"},
    )
    return replace(
        p,
        registration_model=EngineChoice("translation", "test", "pinned", "test"),
    )


def _fast_analysis(paths: list[Path], shape=(96, 96)) -> dict:
    return {
        "n_files": len(paths),
        "n_lights": len(paths),
        "mean_star_count": 5,
        "median_snr": 20.0,
        "mean_quality": 60.0,
        "quality_scores": [60.0] * len(paths),
        "files": [{"path": str(p), "type": "light", "filter": ""} for p in paths],
        "dithered": True,
        "dtype": "float32",
        "exposures": [10.0],
        "shape": list(shape),
        "has_lights": True,
        "has_bias": False,
        "has_dark": False,
        "has_flat": False,
    }


def test_fewer_than_3_raw_darks_stacks_without_dark_loudly(tmp_path: Path, capsys):
    """Dwarf/Seestar session with 1-2 raw darks proceeds stack-without-dark with provenance."""
    assert MIN_DARK_FRAMES == 3
    darks = [
        _write_grbg_frame(tmp_path / f"dark_{i}.fits", seed=50 + i, imagetyp="DARK")
        for i in range(2)
    ]
    calib, skipped = resolve_calibration_groups({"dark": darks}, tmp_path / "cal_out")
    assert "dark_path" not in calib
    assert len(skipped) == 1
    assert skipped[0]["kind"] == "dark"
    assert skipped[0]["reason"] == "fewer_than_3_darks"
    assert skipped[0]["policy"] == "stack-without-dark"
    assert "stack-without-dark" in capsys.readouterr().err

    # Declining interactive prompt refuses loudly instead of continuing silently
    with pytest.raises(StackError, match="declined"):
        resolve_calibration_groups(
            {"dark": darks},
            tmp_path / "cal_out",
            on_insufficient_dark=lambda n, m: False,
        )

    # >= 3 darks builds master_dark.fits cleanly
    darks.append(_write_grbg_frame(tmp_path / "dark_2.fits", seed=52, imagetyp="DARK"))
    calib_ok, skipped_ok = resolve_calibration_groups({"dark": darks}, tmp_path / "cal_out")
    assert Path(calib_ok["dark_path"]).is_file()
    assert skipped_ok == []

    # End-to-end through pilot.run with < 3 darks (no flat, no bias)
    lights = [
        _write_grbg_frame(tmp_path / f"light_{i}.fits", dy=(i % 3), dx=-(i % 2), seed=i)
        for i in range(4)
    ]
    out = tmp_path / "master_nodark.fits"
    res = run(
        lights,
        out,
        plan=_test_plan(lights),
        analysis=_fast_analysis(lights),
        calib={"dark_frames": darks[:2]},
        on_self_check="record",
    )
    assert res.master.is_file()
    assert "dark_path" not in res.kwargs
    dark_skips = [s for s in res.engine_facts.get("calib_skipped", []) if s["kind"] == "dark"]
    assert dark_skips and dark_skips[0]["reason"] == "fewer_than_3_darks"
    with fits.open(res.master) as hd:
        assert hd[0].header.get("DARKSKIP") == "fewer_than_3_darks"


def test_agent_auto_process_handles_fewer_than_3_darks_without_flat_bias(
    tmp_path: Path, monkeypatch
):
    """AstroStackAgent.auto_process discovers darks, skips <3 darks loudly, and finishes."""
    from astrostack.ai.agent import AstroStackAgent

    in_dir = tmp_path / "session"
    in_dir.mkdir()
    for i in range(4):
        _write_grbg_frame(in_dir / f"light_{i:02d}.fit", dy=i % 2, dx=0, seed=i)
    for i in range(2):
        _write_grbg_frame(in_dir / f"dark_{i:02d}.fit", seed=100 + i, imagetyp="DARK")

    import astrostack.pilot.plan as pplan

    orig_pp = pplan.recommend_postprocess
    monkeypatch.setattr(
        pplan,
        "recommend_postprocess",
        lambda rec: {
            **orig_pp(rec),
            "colour": ("off", "test"),
            "rl": (0, "test"),
            "finish": ("off", "test"),
        },
    )

    out_dir = tmp_path / "out"
    summary = AstroStackAgent(max_quality_files=4).auto_process(
        in_dir, out_dir, on_self_check="record"
    )
    assert summary["status"] == "ok"
    assert Path(summary["output"]).is_file()
    assert not (out_dir / "master_dark.fits").exists()
    assert any(s.get("reason") == "fewer_than_3_darks" for s in summary["calib_skipped"])


def test_compressed_fits_discovery_and_insufficient_disk_named_stop(
    tmp_path: Path, monkeypatch
):
    """Discover .fits.fz/.fits.gz and refuse loudly BEFORE unpacking if disk lacks space."""
    in_dir = tmp_path / "compressed_in"
    in_dir.mkdir()
    f_fz = _write_grbg_frame(in_dir / "frame_01.fits.fz", seed=1, compressed_kind="fz")
    f_gz = _write_grbg_frame(in_dir / "frame_02.fits.gz", seed=2, compressed_kind="gz")

    found = find_fits_files(in_dir)
    disc = discover_fits_files(in_dir)
    assert [p.name for p in found] == ["frame_01.fits.fz", "frame_02.fits.gz"]
    assert found == disc

    cache_dir = tmp_path / "unpack_cache"
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _p: SimpleNamespace(total=10_000_000, used=9_999_000, free=1000),
    )
    with pytest.raises(StackError, match="Insufficient disk space to unpack"):
        unpack_compressed_fits_to_cache([f_fz, f_gz], cache_dir)
    assert not list(cache_dir.glob("*.fits"))

    with pytest.raises(StackError, match="Insufficient disk space to unpack"):
        run([f_fz, f_gz], tmp_path / "out.fits", plan=_test_plan([f_fz, f_gz]))


def test_compressed_fits_unpack_cache_reuse_on_resume_after_cancel(tmp_path: Path):
    """Cancelled run leaving partial cache + .tmp resumes cleanly reusing cached .fits."""
    in_dir = tmp_path / "fz_session"
    in_dir.mkdir()
    frames = [
        _write_grbg_frame(
            in_dir / f"light_{i:02d}.fits.fz", dy=i % 2, dx=-(i % 2), seed=10 + i,
            compressed_kind="fz",
        )
        for i in range(4)
    ]
    out = tmp_path / "master_fz.fits"
    cache_dir = out.parent / f".{out.stem}_unpack_cache"

    # Simulate partial unpack before cancel: first 2 unpacked, plus a stale .tmp
    resolved_2, info_2 = unpack_compressed_fits_to_cache(frames[:2], cache_dir)
    assert info_2["unpacked"] == 2
    assert info_2["reused"] == 0
    stale_tmp = cache_dir / "interrupted_frame.fits.tmp"
    stale_tmp.write_bytes(b"partial")

    # Resumed run must clean stale .tmp, reuse the 2 intact frames, unpack remaining 2
    res = run(
        in_dir,
        out,
        plan=_test_plan(frames),
        analysis=_fast_analysis(frames),
        on_self_check="record",
    )
    assert not stale_tmp.exists()
    assert res.master.is_file()
    assert res.engine_facts["unpack_cache"]["compressed"] == 4
    assert res.engine_facts["unpack_cache"]["reused"] == 2
    assert res.engine_facts["unpack_cache"]["unpacked"] == 2
    assert res.frames_kept == 4


def test_large_session_1000_frames_streamed_ram_budget(tmp_path: Path, monkeypatch):
    """1,000-frame session triggers streamed mode when > 3/4 free RAM and keeps RAM bounded."""
    import astrostack.pilot.estimate as pest

    in_dir = tmp_path / "session_1000"
    in_dir.mkdir()
    n_frames = 1000
    base = np.full((64, 64), 120.0, dtype=np.float32)
    for y, x in ((16, 20), (32, 40), (48, 16), (22, 48), (40, 30)):
        base[y - 1 : y + 2, x - 1 : x + 2] += 4000.0
        base[y, x] += 12000.0
    hdr = fits.Header({"BAYERPAT": "GRBG", "EXPTIME": 10.0, "IMAGETYP": "LIGHT"})
    frames: list[Path] = []
    for i in range(n_frames):
        p = in_dir / f"f_{i:04d}.fit"
        # Tiny deterministic scatter so every file is a valid standalone FITS frame
        arr = base if i % 2 == 0 else (base + np.float32(0.5))
        fits.PrimaryHDU(data=arr, header=hdr).writeto(p, overwrite=True)
        frames.append(p)

    # Simulate tight host free RAM (300 MB -> 3/4 = 225 MB) vs 4K-sized estimate
    # so estimate_run sets streamed=True, while real RSS growth stays << 225 MB.
    real_free_bytes = 512 * 1024 * 1024
    monkeypatch.setattr(pest, "_free_ram_bytes", lambda: real_free_bytes)

    # Also test 1000-frame pilot.run executes streaming sigma-clip cleanly
    # and clamps tile_mb well within 3/4 free RAM.
    from astrostack.pilot.estimate import FREE_RAM_SHARE, estimate_run

    est_4k = estimate_run(n_frames, 3840 * 2160, 3840 * 2160)
    assert est_4k.streamed is True

    # Force streamed=True inside pilot.run (need_ram_bytes(64x64) = ~2.34 MB > 0.75 * 2.0 MB)
    monkeypatch.setattr(pest, "_free_ram_bytes", lambda: 2_000_000)
    out = tmp_path / "master_1000.fits"

    tracemalloc.start()
    try:
        res = run(
            frames,
            out,
            plan=_test_plan(frames, shape=(64, 64)),
            analysis=_fast_analysis(frames, shape=(64, 64)),
            on_self_check="record",
        )
        _, py_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.master.is_file()
    assert res.frames_kept == n_frames
    assert res.engine_facts.get("streamed") is True
    assert res.kwargs["tile_mb"] <= 128
    # Python allocation peak for 1,000 frames must stay strictly bounded (<< 3/4 of 512 MB)
    assert py_peak < FREE_RAM_SHARE * real_free_bytes
