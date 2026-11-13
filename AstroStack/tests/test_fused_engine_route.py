"""N6/ADR 33 — engine routing: auto / fused / tiled (plan item 11).

The routing contract:
*   ``--engine fused`` (and the legacy ``--fused-engine`` alias) forces the
    frame-major fused GPU engine and LOUDLY refuses every flag it cannot
    honor — the refusal happens before a single frame is read.
*   ``--engine auto`` (default) routes fused only when the invocation is
    fused-eligible AND CUDA is usable; everything else tiles.  A CPU-only
    machine or an unsupported flag is a silent route to tiled — never a
    refusal — except one stderr notice when the ONLY blocker is missing
    CUDA (ADR-32 loud-fallback posture).
*   ``--engine tiled`` always tiles.

Discriminators: the fused master stamps ``ENGINE=FUSED`` + ``NSTACK``;
the tiled master stamps ``NFRAMES`` and never ``ENGINE``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.perf import microbench, policy, registry
from astrostack.perf.capability import Fingerprint


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "perf_dir", lambda: tmp_path / "perf")
    monkeypatch.setattr(microbench, "_gpu_ready", lambda: False)
    monkeypatch.setattr(microbench, "bench_op", lambda op, size, device: 0.001)
    monkeypatch.setattr(
        "astrostack.perf.capability.collect_fingerprint",
        lambda: Fingerprint(
            cpu_model="test-cpu",
            cores_physical=4,
            cores_logical=8,
            ram_total_mb=2048,
            dimm_count=None,
            dimm_speed_mts=None,
            channel_estimate="unknown",
            gpu=None,
            gpu_unavailable_reason=None,
            libs={},
            env={},
        ),
    )
    monkeypatch.delenv("ASTROSTACK_PERF_AUTO", raising=False)
    registry.clear_overrides()
    policy.reset_auto_collect()
    registry.end_run()
    yield
    registry.end_run()


def _write_cfa_frames(tmp_path: Path, n: int = 3, size: int = 128) -> Path:
    """CFA GRBG frames with a structure block (phase-FFT needs edges)."""
    frames = tmp_path / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for index in range(n):
        data = (100.0 + rng.normal(0.0, 3.0, (size, size))).astype(np.float32)
        data[12:16, 12:16] += 10.0
        hdu = fits.PrimaryHDU(data=data)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["DATE-OBS"] = "2026-11-12T00:00:00"
        hdu.writeto(frames / f"f{index}.fit", overwrite=True)
    return frames


# ---------------------------------------------------------------------------
# Forced fused: loud refusal of ineligible flags
# ---------------------------------------------------------------------------


def test_engine_fused_forced_refuses_ineligible_combine(
    tmp_path, capsys
):
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    rc = main([
        "stack", str(frames), str(out), "--engine", "fused",
        "--combine", "winsorized-sigma", "--overwrite",
    ])
    assert rc != 0
    assert "fused engine does not support" in capsys.readouterr().err
    assert not out.exists()


def test_fused_engine_legacy_alias_forces_fused(tmp_path):
    """--fused-engine is the legacy alias of --engine fused."""
    _cuda_usable_or_skip()
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--fused-engine", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert header["ENGINE"] == "FUSED"
    assert "NSTACK" in header


def test_engine_fused_forced_refuses_device_cpu(tmp_path, capsys):
    frames = _write_cfa_frames(tmp_path)
    rc = main([
        "stack", str(frames), str(tmp_path / "out.fits"),
        "--engine", "fused", "--device", "cpu", "--overwrite",
    ])
    assert rc != 0
    assert "--device cpu" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Auto: fused when eligible + CUDA, tiled otherwise
# ---------------------------------------------------------------------------


def test_engine_auto_eligible_routes_fused(tmp_path):
    _cuda_usable_or_skip()
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main(["stack", str(frames), str(out), "--overwrite"]) == 0
    header = fits.getheader(out)
    assert header["ENGINE"] == "FUSED"
    assert header["NSTACK"] == 3


def test_engine_auto_ineligible_combine_silently_tiles(tmp_path):
    """The golden default (winsorized-sigma) is fused-ineligible: tiled."""
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--combine", "winsorized-sigma", "--register-grbg",
        "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert "ENGINE" not in header
    assert "NFRAMES" in header


def test_engine_auto_sigma_clip_routes_fused(tmp_path):
    """ADR 33 amendment (2026-11-13): kappa sigma-clip is auto-eligible.

    Cross-field P0.4 evidence: fused kappa vs tiled winsorized is
    verdict-neutral on two independent fields (NGC7293 / NGC7023) while
    4-10x faster — the golden default (winsorized-sigma) stays tiled.
    """
    _cuda_usable_or_skip()
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--combine", "sigma-clip",
        "--register-grbg", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert header["ENGINE"] == "FUSED"
    assert header["STACKMTH"] == "SIGMA"
    assert header["NSTACK"] == 3


def test_engine_auto_sigma_clip_non_default_iterations_tiles(tmp_path):
    """Fused kappa pins the tiled 3/3 schedule: other iteration counts
    must silently tile (same estimator contract as --engine fused)."""
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--combine", "sigma-clip",
        "--register-grbg", "--sigma-iterations", "5", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert "ENGINE" not in header
    assert "NFRAMES" in header


def test_engine_auto_no_cuda_falls_back_to_tiled_with_notice(
    tmp_path, monkeypatch, capsys
):
    _cuda_usable_or_skip()
    frames = _write_cfa_frames(tmp_path)
    monkeypatch.setattr("astrostack.device.gpu_available", lambda: False)
    out = tmp_path / "out.fits"
    assert main(["stack", str(frames), str(out), "--register-grbg",
                 "--overwrite"]) == 0
    err = capsys.readouterr().err
    assert "engine auto" in err and "tiled" in err
    header = fits.getheader(out)
    assert "ENGINE" not in header
    assert "NFRAMES" in header


def test_engine_auto_device_cpu_never_routes_fused(tmp_path):
    """--device cpu is an explicit choice: auto must tile, not refuse."""
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--device", "cpu",
        "--register-grbg", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert "ENGINE" not in header
    assert "NFRAMES" in header


def test_engine_tiled_always_tiles_even_when_fused_eligible(tmp_path):
    _cuda_usable_or_skip()
    frames = _write_cfa_frames(tmp_path)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out), "--engine", "tiled",
        "--register-grbg", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert "ENGINE" not in header
    assert "NFRAMES" in header


def test_engine_fused_similarity_stamps_honest_regmodel(tmp_path):
    """R6 provenance: REGMODEL must record the model actually used."""
    _cuda_usable_or_skip()
    from scipy import ndimage

    frames = tmp_path / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:96, 0:96]
    texture = (
        100.0
        + 40.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
        + 15.0 * np.exp(-((xx - 60) ** 2 + (yy - 40) ** 2) / 30.0)
    ).astype(np.float32)
    for index in range(3):
        rotated = ndimage.rotate(texture, 1.5, reshape=False, order=3,
                                 mode="constant", cval=100.0)
        hdu = fits.PrimaryHDU(data=rotated)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["DATE-OBS"] = "2026-11-12T00:00:00"
        hdu.writeto(frames / f"f{index}.fit", overwrite=True)
    out = tmp_path / "out.fits"
    assert main([
        "stack", str(frames), str(out),
        "--registration-model", "similarity", "--register-grbg",
        "--no-auto-exclude", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert header["ENGINE"] == "FUSED"
    assert header["REGMODEL"] == "SIMILARITY"
