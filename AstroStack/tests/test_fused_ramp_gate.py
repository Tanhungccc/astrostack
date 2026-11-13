"""Fused stack: the E25 dawn-ramp gate (card 41 §B) on the frame-major line.

The gate core is shared with the tiled path (one-algorithm-one-implementation);
these tests pin the fused routing: trailing bright frames are excluded before
pass 1 (so the master stays on the clean level), the auditable
``--keep-ramp-frames`` override keeps them while still stamping EXCLPOL, the
guard combination fails loudly, and the checkpoint hash is computed on the
POST-splice frame list (resume after a gate splice stays bit-exact).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.stacking import fused_gpu
from astrostack.stacking.fused_gpu import stack_fused_gpu


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _write(path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=header).writeto(
        path, overwrite=True
    )


def _ramp_frames(tmp_path, n=8, ramp=3, level=100.0, size=64, seed=9):
    """``n`` clean frames then ``ramp`` trailing dawn frames at ~20x sky.

    The frozen rule v1 (do not retune) fires R1 at >10x the series median,
    so the synthetic ramp sits at 20x — the real "dawn started" case the
    gate is designed for, not a borderline one.
    """
    rng = np.random.default_rng(seed)
    paths = []
    total = n + ramp
    for i in range(total):
        path = tmp_path / f"f{i:03d}.fits"
        data = (level + rng.normal(0.0, 3.0, (size, size))).astype(np.float32)
        data[3:5, 3:5] += 10.0  # structure for the phase FFTs
        if i >= n:
            data += 19.0 * level  # dawn ramp: ~20x the sky level
        _write(path, data)
        paths.append(path)
    return paths


def test_ramp_gate_excludes_trailing_frames_from_the_master(tmp_path):
    _cuda_usable_or_skip()
    paths = _ramp_frames(tmp_path)
    out = stack_fused_gpu(paths, tmp_path / "gated.fits", combine="mean")

    header = fits.getheader(out)
    assert header["NEXCL"] == 3
    assert header["EXCLPOL"]
    assert header["NSTACK"] == 8
    data = np.asarray(fits.getdata(out), dtype=np.float64)
    interior = data[:, 4:-4, 4:-4]
    # the master must sit on the CLEAN level, not the ramp-contaminated mix
    assert float(np.nanmedian(interior)) == pytest.approx(100.0, abs=2.0)

    # control: same frames with the gate off are contaminated
    ungated = stack_fused_gpu(
        paths, tmp_path / "ungated.fits", combine="mean", auto_exclude=False
    )
    ungated_data = np.asarray(fits.getdata(ungated), dtype=np.float64)
    ungated_med = float(np.nanmedian(ungated_data[:, 4:-4, 4:-4]))
    assert ungated_med > 400.0  # 3/11 frames at ~20x dominate the mean
    assert float(np.nanmedian(interior)) < ungated_med - 100.0


def test_keep_ramp_frames_flags_but_keeps_every_frame(tmp_path):
    _cuda_usable_or_skip()
    paths = _ramp_frames(tmp_path)
    out = stack_fused_gpu(
        paths,
        tmp_path / "kept.fits",
        combine="mean",
        keep_ramp_frames=True,
    )
    header = fits.getheader(out)
    assert header["EXCLPOL"]
    assert "NEXCL" not in header
    assert header["NSTACK"] == 11
    histories = " ".join(str(v) for v in header["HISTORY"])
    assert "keep-ramp-frames" in histories
    data = np.asarray(fits.getdata(out), dtype=np.float64)
    assert float(np.nanmedian(data[:, 4:-4, 4:-4])) > 400.0


def test_keep_ramp_frames_without_the_gate_is_loud(tmp_path):
    _cuda_usable_or_skip()
    paths = _ramp_frames(tmp_path)
    with pytest.raises(StackError, match="keep-ramp-frames requires"):
        stack_fused_gpu(
            paths,
            tmp_path / "out.fits",
            combine="mean",
            auto_exclude=False,
            keep_ramp_frames=True,
        )


def test_resume_after_a_gate_splice_stays_bit_exact(tmp_path):
    """The checkpoint hash is computed on the POST-splice frame list."""
    _cuda_usable_or_skip()
    paths = _ramp_frames(tmp_path)
    reference = stack_fused_gpu(
        paths, tmp_path / "reference.fits", combine="mean", batch=2
    )
    ref_header = fits.getheader(reference)
    assert ref_header["NEXCL"] == 3

    # fresh interrupted run with the same gate: crash after 2 warps, resume
    real_warp = fused_gpu.CudaBackend.warp_device_batch
    state = {"calls": 0}

    class Crash(Exception):
        pass

    def crashing_warp(self, *args, **kwargs):
        if state["calls"] >= 2:
            raise Crash
        state["calls"] += 1
        return real_warp(self, *args, **kwargs)

    fused_gpu.CudaBackend.warp_device_batch = crashing_warp
    saved_interval = fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S
    fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S = 0.0
    out = tmp_path / "interrupted.fits"
    try:
        stack_fused_gpu(paths, out, combine="mean", batch=2)
    except Crash:
        pass
    else:  # pragma: no cover
        raise AssertionError("the interruption hook did not fire")
    finally:
        fused_gpu.CudaBackend.warp_device_batch = real_warp
        fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S = saved_interval

    assert fused_gpu._fused_work_path(out).is_file()
    resumed = stack_fused_gpu(
        paths, out, combine="mean", batch=2, resume=True
    )
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(resumed)), np.asarray(fits.getdata(reference))
    )
    assert fits.getheader(resumed)["NEXCL"] == 3
