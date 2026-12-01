"""AP-34: Photometric FITS timing (DATE-AVG/MJD-AVG, real EXPTIME), gap-aware grouping,
and uninterpolated CFA photometry channel extraction tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

from astrostack.errors import StackError
from astrostack.fits_meta import (
    compute_exposure_metadata,
    extract_cfa_photometry_channel,
    parse_iso_utc_timestamp,
    resolve_header_timing,
    split_sessions_gap_aware,
    stamp_photometric_timing_header,
    summarize_fits_files_timing,
    unix_to_mjd,
)


def test_resolve_header_timing_all_three_conventions() -> None:
    # 1. DATE-OBS + DATE-EXP consistent with EXPTIME
    t1 = resolve_header_timing(
        {
            "DATE-OBS": "2026-11-20T01:00:00.000Z",
            "DATE-EXP": "2026-11-20T01:00:10.000Z",
            "EXPTIME": 10.0,
        },
        name="modern.fits",
    )
    assert t1.timing_source == "date_obs_date_exp"
    assert t1.warning is None
    assert t1.end_unix_s - t1.start_unix_s == pytest.approx(10.0)

    # 1b. DATE-EXP diverges > max(1.0, 1% EXPTIME) -> warn, trust DATE-OBS + EXPTIME
    t1_bad = resolve_header_timing(
        {
            "DATE-OBS": "2026-11-20T01:00:00.000Z",
            "DATE-EXP": "2026-11-20T01:00:25.000Z",
            "EXPTIME": 10.0,
        },
        name="drift.fits",
    )
    assert t1_bad.warning is not None and "differs from EXPTIME" in t1_bad.warning
    assert t1_bad.end_unix_s - t1_bad.start_unix_s == pytest.approx(10.0)

    # 2. DATE-OBS + DATE-END
    t2 = resolve_header_timing(
        {
            "DATE-OBS": "2026-11-20T01:00:00.000Z",
            "DATE-END": "2026-11-20T01:00:15.000Z",
            "EXPTIME": 15.0,
        },
        name="date_end.fits",
    )
    assert t2.timing_source == "normalized_date_end"
    assert t2.midpoint_unix_s - t2.start_unix_s == pytest.approx(7.5)

    # 3. Legacy DATE-OBS as exposure end
    t3 = resolve_header_timing(
        {"DATE-OBS": "2026-11-20T01:00:30.000Z", "EXPTIME": 20.0},
        name="legacy.fits",
    )
    assert t3.timing_source == "legacy_date_obs_end"
    assert t3.end_unix_s == pytest.approx(parse_iso_utc_timestamp("2026-11-20T01:00:30.000Z"))
    assert t3.start_unix_s == pytest.approx(t3.end_unix_s - 20.0)


def test_weighted_date_avg_mjd_avg_and_real_exptime_exclude_dead_gaps() -> None:
    t0 = datetime(2026, 11, 20, 2, 0, 0, tzinfo=timezone.utc)
    # 3 x 10s early frames + 1800s cloud gap + 1 x 30s late frame -> total EXPTIME = 60s
    timings = [
        resolve_header_timing(
            {"DATE-OBS": t0.isoformat().replace("+00:00", "Z"), "DATE-EXP": (t0 + timedelta(seconds=10)).isoformat().replace("+00:00", "Z"), "EXPTIME": 10.0}
        ),
        resolve_header_timing(
            {"DATE-OBS": (t0 + timedelta(seconds=12)).isoformat().replace("+00:00", "Z"), "DATE-EXP": (t0 + timedelta(seconds=22)).isoformat().replace("+00:00", "Z"), "EXPTIME": 10.0}
        ),
        resolve_header_timing(
            {"DATE-OBS": (t0 + timedelta(seconds=24)).isoformat().replace("+00:00", "Z"), "DATE-EXP": (t0 + timedelta(seconds=34)).isoformat().replace("+00:00", "Z"), "EXPTIME": 10.0}
        ),
        resolve_header_timing(
            {"DATE-OBS": (t0 + timedelta(seconds=1820)).isoformat().replace("+00:00", "Z"), "DATE-EXP": (t0 + timedelta(seconds=1850)).isoformat().replace("+00:00", "Z"), "EXPTIME": 30.0}
        ),
    ]
    meta = compute_exposure_metadata(timings, gap_multiplier=3.0)
    assert meta.total_exptime_s == pytest.approx(60.0)
    assert meta.n_frames == 4

    expected_mids = [t0.timestamp() + 5.0, t0.timestamp() + 17.0, t0.timestamp() + 29.0, t0.timestamp() + 1835.0]
    expected_avg_ts = (10.0 * expected_mids[0] + 10.0 * expected_mids[1] + 10.0 * expected_mids[2] + 30.0 * expected_mids[3]) / 60.0
    expected_mjd = float(Time(expected_avg_ts, format="unix", scale="utc").mjd)
    assert meta.mjd_avg == pytest.approx(expected_mjd, abs=1e-8)
    assert unix_to_mjd(expected_avg_ts) == pytest.approx(expected_mjd, abs=1e-9)

    assert len(meta.segments) == 2
    assert meta.segments[0] == (0, 1, 2)
    assert meta.segments[1] == (3,)
    assert meta.gap_indices == (3,)

    hdr = fits.Header()
    stamp_photometric_timing_header(hdr, meta)
    assert hdr["EXPTIME"] == pytest.approx(60.0)
    assert hdr["MJD-AVG"] == pytest.approx(expected_mjd, abs=1e-8)
    assert hdr["DATE-AVG"] == meta.date_avg


def test_split_sessions_gap_aware_3x_median_cadence() -> None:
    # Regular 10s cadence with a single 45s pause (> 3 * 10s = 30s)
    mids = [0.0, 10.0, 20.0, 30.0, 75.0, 85.0, 95.0]
    res = split_sessions_gap_aware(mids, gap_multiplier=3.0)
    assert res["median_cadence_s"] == pytest.approx(10.0)
    assert res["threshold_s"] == pytest.approx(30.0)
    assert res["segments"] == [[0, 1, 2, 3], [4, 5, 6]]
    assert res["gap_indices"] == [4]
    assert res["gap_seconds"] == pytest.approx([45.0])


def test_cfa_l_and_cfa_g_uninterpolated_flux_conservation() -> None:
    # Exact RGGB mosaic of 4 super-pixels (4x4): R=100, G1=200, G2=300, B=400
    cfa = np.array(
        [
            [100.0, 200.0, 100.0, 200.0],
            [300.0, 400.0, 300.0, 400.0],
            [10.0, 20.0, 10.0, 20.0],
            [30.0, 40.0, 30.0, 40.0],
        ],
        dtype=np.float32,
    )
    out_l = extract_cfa_photometry_channel(cfa, "RGGB", "CFA_L")
    out_g = extract_cfa_photometry_channel(cfa, "RGGB", "CFA_G")
    assert out_l.shape == cfa.shape and out_g.shape == cfa.shape
    np.testing.assert_allclose(out_l[:2, :], 250.0, atol=1e-5)
    np.testing.assert_allclose(out_l[2:, :], 25.0, atol=1e-5)
    np.testing.assert_allclose(out_g[:2, :], 250.0, atol=1e-5)
    np.testing.assert_allclose(out_g[2:, :], 25.0, atol=1e-5)
    # Sum across whole array equals original photon sum on CFA_L
    assert float(out_l.sum()) == pytest.approx(float(cfa.sum()), rel=1e-6)

    with pytest.raises(StackError, match="Unknown Bayer pattern"):
        extract_cfa_photometry_channel(cfa, "XXXX", "CFA_L")


def test_summarize_fits_files_and_pilot_estimate_gap_warning(tmp_path: Path) -> None:
    from astrostack.pilot.run import estimate_for_files

    t0 = datetime(2026, 11, 21, 0, 0, 0, tzinfo=timezone.utc)
    offsets = [0, 15, 30, 300, 315]
    paths = []
    for idx, off in enumerate(offsets):
        p = tmp_path / f"f{idx}.fits"
        hdu = fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32))
        ts = (t0 + timedelta(seconds=off)).isoformat().replace("+00:00", "Z")
        te = (t0 + timedelta(seconds=off + 10)).isoformat().replace("+00:00", "Z")
        hdu.header["DATE-OBS"] = ts
        hdu.header["DATE-EXP"] = te
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(p, overwrite=True)
        paths.append(p)

    meta = summarize_fits_files_timing(paths)
    assert meta is not None
    assert meta.total_exptime_s == pytest.approx(50.0)
    assert len(meta.segments) == 2

    _, est = estimate_for_files(paths)
    assert "multi_session_warning" in est
    assert est["timing"]["n_sessions"] == 2


def test_ap34_rust_vs_python_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rust PyO3 (`astrostack_core_rs.fits_meta`) and Python fallback must be bit-identical / <1e-12."""
    from astrostack.fits_meta import _rust_fits_meta

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    rs_mod = _rust_fits_meta()
    assert rs_mod is not None, "astrostack_core_rs.fits_meta extension must be built and importable"

    # 1. Gap-aware splitting parity (multi-session + zero-cadence edge)
    midpoints = [1700000000.0 + i * 10.0 for i in range(40)] + [
        1700000000.0 + 900.0 + i * 10.0 for i in range(25)
    ]
    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    split_rs = split_sessions_gap_aware(midpoints)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    assert _rust_fits_meta() is None
    split_py = split_sessions_gap_aware(midpoints)

    assert split_rs["segments"] == split_py["segments"]
    assert split_rs["gap_indices"] == split_py["gap_indices"]
    assert split_rs["threshold_s"] == pytest.approx(split_py["threshold_s"], rel=1e-12, abs=1e-12)
    assert split_rs["median_cadence_s"] == pytest.approx(
        split_py["median_cadence_s"], rel=1e-12, abs=1e-12
    )

    # 2. Weighted exposure metadata parity
    timings = [
        resolve_header_timing(
            {
                "DATE-OBS": f"2026-11-21T00:0{i // 6}:{(i % 6) * 10:02d}Z",
                "DATE-EXP": f"2026-11-21T00:0{i // 6}:{(i % 6) * 10 + 8:02d}Z",
                "EXPTIME": 8.0 + (i % 3) * 2.0,
            }
        )
        for i in range(12)
    ]
    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    meta_rs = compute_exposure_metadata(timings)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    meta_py = compute_exposure_metadata(timings)
    assert meta_rs.total_exptime_s == pytest.approx(meta_py.total_exptime_s, rel=1e-12, abs=1e-12)
    assert meta_rs.mjd_avg == pytest.approx(meta_py.mjd_avg, rel=1e-12, abs=1e-12)
    assert meta_rs.date_obs == meta_py.date_obs
    assert meta_rs.date_avg == meta_py.date_avg
    assert meta_rs.date_end == meta_py.date_end

    # 3. CFA_L / CFA_G / CFA_R / CFA_B parity across patterns (direct Rust vs NumPy zero-copy)
    rng = np.random.default_rng(77)
    cfa = rng.uniform(100.0, 5000.0, size=(35, 49)).astype(np.float32)
    h, w = cfa.shape
    raw_bytes = np.ascontiguousarray(cfa, dtype="<f4").tobytes()
    for pattern in ("RGGB", "GRBG", "BGGR", "GBRG"):
        for channel in ("CFA_L", "CFA_G", "CFA_R", "CFA_B"):
            out_rs_bytes = rs_mod.extract_cfa_channel_rs(raw_bytes, h, w, pattern, channel)
            out_rs = np.frombuffer(out_rs_bytes, dtype="<f4").reshape(h, w).astype(np.float32, copy=True)
            out_py = extract_cfa_photometry_channel(cfa, pattern, channel=channel)
            assert out_rs.shape == cfa.shape
            assert out_rs.dtype == np.float32
            np.testing.assert_allclose(out_rs, out_py, rtol=1e-6, atol=1e-5)
