"""Fused stack: per-frame IKSS normalization (tiled-path contract parity).

The 2.9 ADU gap between fused and the tiled path (card S3 §12) came from
fused lacking the ``--normalize addscale`` step.  These tests pin:

1. the pure ``(k, b)`` coefficient contract of ``frame_norm_scale_offset``
   against hand-computed values for every mode;
2. the loud failure when the reference frame is degenerate (no silent
   unnormalized stack — doctrine 26 rule 5);
3. end-to-end behaviour on synthetic frames whose offsets/scales are known
   by construction: with normalization the master lands on the reference
   frame's level, without it the injected offset survives.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.stacking.fused_gpu import (
    frame_norm_scale_offset,
    stack_fused_gpu,
)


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


def _shifted_frames(tmp_path, n=5, base=100.0, offset=30.0, size=32):
    """Frame 0 at ``base``, the rest at ``base + offset`` (pure pedestal)."""
    paths = []
    for i in range(n):
        path = tmp_path / f"f{i:03d}.fits"
        data = np.full((size, size), base if i == 0 else base + offset)
        data[3:5, 3:5] += 10.0  # structure for the phase FFTs
        _write(path, data)
        paths.append(path)
    return paths


def test_norm_scale_offset_matches_the_tiled_formula_per_mode():
    # fits_stack._apply_frame_normalization, folded into x * k + b:
    assert frame_norm_scale_offset("add", 120.0, 4.0, 100.0, 4.0) == (
        1.0,
        -20.0,
    )
    assert frame_norm_scale_offset("mul", 100.0, 2.0, 100.0, 4.0) == (2.0, 0.0)
    assert frame_norm_scale_offset("mulscale", 100.0, 2.0, 100.0, 4.0) == (
        2.0,
        0.0,
    )
    # addscale: (x - 120) * 2 + 100  ==  x * 2 - 140
    k, b = frame_norm_scale_offset("addscale", 120.0, 2.0, 100.0, 4.0)
    assert (k, b) == (2.0, -140.0)
    for mode, loc, scl in (
        ("add", 0.0, 1.0),
        ("mul", 0.0, 1.0),
        ("addscale", 0.0, 1.0),
        ("mulscale", 0.0, 1.0),
    ):
        x = np.float32(37.0)
        kk, bb = frame_norm_scale_offset(mode, loc, scl, loc, scl)
        assert np.float32(x * kk + bb) == x  # identity on the reference frame


def test_norm_scale_offset_refuses_unknown_mode():
    with pytest.raises(StackError, match="normalize must be one of"):
        frame_norm_scale_offset("walrus", 0.0, 1.0, 0.0, 1.0)


def test_stack_fused_gpu_refuses_unknown_normalize_mode(tmp_path):
    _cuda_usable_or_skip()
    paths = _shifted_frames(tmp_path)
    with pytest.raises(StackError, match="normalize must be one of"):
        stack_fused_gpu(paths, tmp_path / "out.fits", normalize="bogus")


def test_stack_fused_gpu_refuses_a_degenerate_reference_frame(tmp_path):
    """All-NaN reference -> IKSS stats unavailable -> loud abort, no stack."""
    _cuda_usable_or_skip()
    paths = _shifted_frames(tmp_path)
    nan_path = tmp_path / "f000.fits"
    _write(nan_path, np.full((32, 32), np.nan))
    with pytest.raises(StackError, match="not computable"):
        stack_fused_gpu(
            paths, tmp_path / "out.fits", normalize="addscale", overwrite=True
        )
    assert not (tmp_path / "out.fits").exists()


@pytest.mark.parametrize("mode,offset", [("addscale", 30.0), ("mul", 0.0)])
def test_fused_normalize_removes_the_injected_frame_offset(tmp_path, mode, offset):
    """With normalization the master sits on the reference level."""
    _cuda_usable_or_skip()
    if mode == "mul":
        # mul divides by the per-frame IKSS scale: inject a true gain by
        # scaling the WHOLE frame (structure included), otherwise the
        # scale statistic does not see the gain.
        base, gain = 100.0, 2.0
        ref = np.full((32, 32), base)
        ref[3:5, 3:5] = 110.0
        paths = []
        for i in range(5):
            path = tmp_path / f"g{i:03d}.fits"
            _write(path, ref if i == 0 else ref * gain)
            paths.append(path)
        raw_level, norm_level = 180.0, 100.0  # mean of (100, 200 x4)
    else:
        paths = _shifted_frames(tmp_path, offset=offset)
        raw_level = 100.0 + 4.0 * offset / 5.0  # mean of (100, 130 x4)
        norm_level = 100.0

    out_norm = stack_fused_gpu(
        paths, tmp_path / "norm.fits", combine="mean", normalize=mode
    )
    out_raw = stack_fused_gpu(
        paths, tmp_path / "raw.fits", combine="mean", normalize="none"
    )

    norm_data = np.asarray(fits.getdata(out_norm), dtype=np.float64)
    raw_data = np.asarray(fits.getdata(out_raw), dtype=np.float64)
    interior = (slice(4, -4), slice(4, -4))
    norm_med = float(np.nanmedian(norm_data[:, interior[0], interior[1]]))
    raw_med = float(np.nanmedian(raw_data[:, interior[0], interior[1]]))
    assert norm_med == pytest.approx(norm_level, abs=1.5)
    assert raw_med == pytest.approx(raw_level, abs=1.5)
    # The mode is recorded so the header can prove which contract produced
    # the file.
    assert fits.getheader(out_norm)["NORM"] == mode
    assert "NORM" not in fits.getheader(out_raw)
