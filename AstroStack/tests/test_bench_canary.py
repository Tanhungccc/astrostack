"""Bench canary harness tests (card 40 §4).

Synthetic 5-frame 64x64 GRBG fixture in tmp_path (CI-safe, no real FITS):
the frozen canary command shape requires >=32 Bayer superpixels per axis, so
64x64 is the smallest fixture the real CLI accepts with ``--register-grbg``
(32x32 is rejected by the registration gate — documented deviation).
CPU leg always runs; GPU leg is importorskip("cupy") + idle-gated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

REPO = Path(__file__).resolve().parents[1]
_HARNESS = REPO / "scripts" / "bench_canary.py"
_spec = importlib.util.spec_from_file_location("bench_canary", _HARNESS)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)


def _write_grbg_fixture(directory: Path, n: int = 5, side: int = 64, seed: int = 7) -> Path:
    from astrostack.fits_io import detect_cfa_pattern

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    half = side // 2
    for index in range(n):
        base = 100.0 + rng.normal(0, 5, (half, half, 4)).astype(np.float32)
        mosaic = base.reshape(half, half, 2, 2).transpose(0, 2, 1, 3).reshape(side, side)
        hdu = fits.PrimaryHDU(data=mosaic)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["XBAYROFF"] = 0
        hdu.header["YBAYROFF"] = 0
        hdu.writeto(directory / f"f{index}.fit", overwrite=True)
    with fits.open(directory / "f0.fit") as hdul:
        assert detect_cfa_pattern(hdul[0].header) == "GRBG"
    return directory


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    return _write_grbg_fixture(tmp_path_factory.mktemp("canary") / "frames")


def test_run_single_cpu_schema(frames, tmp_path):
    row = harness.run_single("cpu", frames, tmp_path / "out", "r1")
    assert row["ok"] is True, row.get("error")
    required = {
        "device", "tag", "wall_s", "phases", "combine_write_s", "dispatch",
        "peak_ram_mb", "peak_vram_mb", "fallback_events", "checksum_sha256", "ok",
    }
    assert required <= set(row)
    assert row["wall_s"] > 0
    for key in harness.PHASE_KEYS:
        assert key in row["phases"]
        assert row["phases"][key] >= 0.0
    # The new combine timer is reported via the done event (pre-dispatch
    # "phases" event fires before the tile loop).
    assert row["phases"]["phase_combine_s"] is not None
    assert row["phases"]["phase_combine_s"] > 0.0
    assert row["combine_write_s"] > 0  # done.elapsed_s bucket
    assert row["checksum_sha256"]
    assert row["fallback_events"] == []
    assert row["dispatch"]["tile_mb"] == 64
    assert (tmp_path / "out" / "cpu_r1" / "stack.fits").is_file()


def test_cpu_determinism_two_runs_bitwise(frames, tmp_path):
    r1 = harness.run_single("cpu", frames, tmp_path / "out", "r1")
    r2 = harness.run_single("cpu", frames, tmp_path / "out", "r2")
    assert r1["ok"] and r2["ok"]
    assert r1["checksum_sha256"] == r2["checksum_sha256"]
    assert harness.determinism_match([r1, r2]) is True
    assert harness.determinism_match([r1]) is None  # <2 runs: undetermined


def test_verdict_paths():
    thresholds = dict(harness.THRESHOLDS)
    cpu_row = {
        "device": "cpu", "ok": True, "wall_s": 1.0, "phases": {},
        "fallback_events": [], "checksum_sha256": "a" * 64,
    }
    cuda_row = {
        "device": "cuda", "ok": True, "wall_s": 40.0,
        "phases": {"phase_registration_s": 5.0}, "fallback_events": [],
        "checksum_sha256": "b" * 64,
    }
    good = {
        "runs": [cpu_row], "determinism": {"cpu_match": True},
        "thresholds": thresholds, "gpu_busy": False,
    }
    assert harness.decide_verdict(good) == "PASS"

    # Broken GPU wall threshold -> FAIL.
    bad_wall = {**good, "runs": [{**cuda_row, "wall_s": 100.0}],
                "determinism": {"cuda_match": True}}
    assert harness.decide_verdict(bad_wall) == "FAIL"
    # Broken GPU registration threshold -> FAIL.
    bad_reg = {**good, "runs": [{**cuda_row,
                                 "phases": {"phase_registration_s": 99.0}}],
               "determinism": {"cuda_match": True}}
    assert harness.decide_verdict(bad_reg) == "FAIL"
    # Any fallback event -> FAIL (R01: zero fallback events).
    bad_fallback = {**good, "runs": [{**cuda_row,
                                      "fallback_events": [{"event": "oom_fallback"}]}],
                    "determinism": {"cuda_match": True}}
    assert harness.decide_verdict(bad_fallback) == "FAIL"
    # Determinism mismatch / missing -> FAIL (bitwise mandatory).
    assert harness.decide_verdict({**good, "determinism": {"cpu_match": False}}) == "FAIL"
    assert harness.decide_verdict({**good, "determinism": {}}) == "FAIL"
    # GPU busy -> SKIP, not FAIL.
    assert harness.decide_verdict({**good, "gpu_busy": True}) == "SKIP(GPU busy)"
    # Failed run -> FAIL.
    assert harness.decide_verdict(
        {**good, "runs": [{**cpu_row, "ok": False, "error": "boom"}]}
    ) == "FAIL"


def test_telemetry_parser_captures_fallbacks_and_first_events(tmp_path):
    log = tmp_path / ".astrostack-telemetry.jsonl"
    log.write_text(
        "\n".join(
            [
                '{"event": "phases", "phase_registration_s": 1.5}',
                '{"event": "phases", "phase_registration_s": 9.9}',
                '{"event": "dispatch", "tile_mb": 64, "workers": 4}',
                '{"event": "method_fallback", "requested": "x", "used": "y"}',
                '{"event": "oom_fallback", "attempt": 1}',
                '{"event": "sentinel_budget_skip", "n": 2}',
                "not json",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    events = harness.telemetry(tmp_path)
    assert events["phases"]["phase_registration_s"] == 1.5  # first wins
    assert events["dispatch"]["tile_mb"] == 64
    names = sorted(ev["event"] for ev in events["fallback_events"])
    assert names == ["method_fallback", "oom_fallback", "sentinel_budget_skip"]


def test_rotate_results_keeps_five_newest(tmp_path):
    out = tmp_path / "canary30_results.json"
    for stamp in (f"2026010{i}_0000" for i in range(1, 8)):
        (tmp_path / f"canary30_results_{stamp}.json").write_text("{}", encoding="utf-8")
    out.write_text("{}", encoding="utf-8")
    harness.rotate_results(out)
    assert not out.exists()  # moved to archive
    archives = sorted(tmp_path.glob("canary30_results_*.json"))
    assert len(archives) == 5  # 8 total -> 5 newest kept
    assert all("20260103" <= a.stem.split("_")[-2][:8] for a in archives)


def test_parse_args_rejects_single_run(capsys):
    with pytest.raises(SystemExit):
        harness.parse_args(["--runs", "1"])
    assert harness.parse_args([]).runs == 2


def test_list_checks_reports_readiness(capsys):
    assert harness.list_checks(harness.parse_args(["--list-checks"])) == 0
    text = capsys.readouterr().out
    assert "frames_present" in text
    assert "numba_pin" in text
    assert "thresholds" in text


def test_gpu_leg_schema(frames, tmp_path):
    pytest.importorskip("cupy")
    idle, reason = harness.gpu_idle()
    if not idle:
        pytest.skip(f"GPU busy: {reason}")
    row = harness.run_single("cuda", frames, tmp_path / "out", "r1")
    assert row["ok"] is True, row.get("error")
    assert row["wall_s"] > 0
    assert row["checksum_sha256"]
