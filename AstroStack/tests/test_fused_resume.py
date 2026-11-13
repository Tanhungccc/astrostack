"""Fused stack: checkpoint/resume contract.

The checkpoint must make an interrupted run produce the SAME output as an
uninterrupted one: accumulators are float64/float32 values restored
bit-exactly, affine rows are replayed from the checkpoint, and the frame
accumulation order is identical, so "resume" is a bit-level contract, not
an approximation.  Any input/settings mismatch must fail loudly before a
single frame is read.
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


def _frames(tmp_path, n=9, size=32, seed=5):
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        path = tmp_path / f"f{i:03d}.fits"
        data = (100.0 + rng.normal(0.0, 3.0, (size, size))).astype(np.float32)
        data[3:5, 3:5] += 10.0  # structure for the phase FFTs
        if i == 4:
            data[10, 10] += 4000.0  # one outlier for the sigma path
        _write(path, data)
        paths.append(path)
    return paths


class _CrashAfterFrames(Exception):
    """Simulated crash raised by the patched warp once k frames streamed."""


def _run_interrupted(
    tmp_path, paths, combine, stop_after_frames, batch=2, **kwargs
):
    """Run stack_fused_gpu, crashing after ``stop_after_frames`` warps.

    Checkpoint throttling is disabled (interval 0) so every finished batch
    is persisted — the crash then leaves a checkpoint at the last batch
    boundary, exactly like a real interruption.
    """
    out = tmp_path / "interrupted.fits"
    real_warp = fused_gpu.CudaBackend.warp_device_batch
    state = {"calls": 0}

    def crashing_warp(self, *args, **kwargs):
        if state["calls"] >= stop_after_frames:
            raise _CrashAfterFrames
        state["calls"] += 1
        return real_warp(self, *args, **kwargs)

    fused_gpu.CudaBackend.warp_device_batch = crashing_warp
    saved_interval = fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S
    fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S = 0.0
    try:
        stack_fused_gpu(paths, out, batch=batch, combine=combine, **kwargs)
    except _CrashAfterFrames:
        pass
    else:  # pragma: no cover - the crash hook must fire
        raise AssertionError("the interruption hook did not fire")
    finally:
        fused_gpu.CudaBackend.warp_device_batch = real_warp
        fused_gpu._FUSED_CHECKPOINT_MIN_INTERVAL_S = saved_interval
    return out


@pytest.mark.parametrize("combine", ["mean", "sigma"])
def test_resume_reproduces_the_uninterrupted_master_bit_exact(
    tmp_path, combine
):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    reference = stack_fused_gpu(
        paths, tmp_path / "reference.fits", combine=combine, batch=2
    )

    out = _run_interrupted(tmp_path, paths, combine, stop_after_frames=4)
    work = fused_gpu._fused_work_path(out)
    assert work.is_file(), "the interrupted run must leave a checkpoint"
    assert not out.exists()

    resumed = stack_fused_gpu(paths, out, combine=combine, batch=2, resume=True)
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(resumed)), np.asarray(fits.getdata(reference))
    )
    ref_header = fits.getheader(reference)
    got_header = fits.getheader(resumed)
    assert got_header["NSTACK"] == ref_header["NSTACK"]
    assert got_header["STACKMTH"] == ref_header["STACKMTH"]
    if combine == "sigma":
        assert got_header["NREJPIX"] == ref_header["NREJPIX"]
    # The published output cleans up its sidecar.
    assert not work.exists()


def test_resume_rejects_a_tampered_frame_loudly(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    out = _run_interrupted(tmp_path, paths, "mean", stop_after_frames=2)
    assert fused_gpu._fused_work_path(out).is_file()

    # change one frame's content -> mtime/size fingerprint changes
    data = np.asarray(fits.getdata(paths[2]), dtype=np.float32)
    data[0, 0] += 1.0
    _write(paths[2], data)
    with pytest.raises(StackError, match="differ from this run"):
        stack_fused_gpu(paths, out, combine="mean", batch=2, resume=True)


def test_resume_without_a_checkpoint_is_loud(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    out = tmp_path / "never_started.fits"
    with pytest.raises(StackError, match="No resumable fused checkpoint"):
        stack_fused_gpu(paths, out, combine="mean", batch=2, resume=True)


def test_resume_refuses_a_changed_setting(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    out = _run_interrupted(tmp_path, paths, "mean", stop_after_frames=2)
    with pytest.raises(StackError, match="differ from this run"):
        stack_fused_gpu(
            paths, out, combine="mean", batch=2, sigma_low=4.0, resume=True
        )


def test_resume_refuses_when_the_output_already_exists(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    out = _run_interrupted(tmp_path, paths, "mean", stop_after_frames=2)
    out.write_bytes(b"")
    with pytest.raises(StackError, match="--overwrite"):
        stack_fused_gpu(paths, out, combine="mean", batch=2, resume=True)


def test_resume_with_affine_maps_is_bit_exact(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    maps = [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) for _ in paths
    ]
    reference = stack_fused_gpu(
        paths,
        tmp_path / "affine_reference.fits",
        combine="mean",
        batch=2,
        affine_maps=maps,
        auto_exclude=False,
    )
    out = _run_interrupted(
        tmp_path,
        paths,
        "mean",
        stop_after_frames=4,
        batch=2,
        affine_maps=maps,
        auto_exclude=False,
    )
    resumed = stack_fused_gpu(
        paths,
        out,
        combine="mean",
        batch=2,
        resume=True,
        affine_maps=maps,
        auto_exclude=False,
    )
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(resumed)), np.asarray(fits.getdata(reference))
    )


def test_resume_refuses_changed_affine_maps(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    maps = [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) for _ in paths
    ]
    out = _run_interrupted(
        tmp_path,
        paths,
        "mean",
        stop_after_frames=2,
        batch=2,
        affine_maps=maps,
        auto_exclude=False,
    )
    changed = [m.copy() for m in maps]
    changed[1][0, 2] = 1.0
    with pytest.raises(StackError, match="differ from this run"):
        stack_fused_gpu(
            paths,
            out,
            combine="mean",
            batch=2,
            resume=True,
            affine_maps=changed,
            auto_exclude=False,
        )
