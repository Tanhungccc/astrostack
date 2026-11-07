"""Smart debayer routing + NaN robustness regressions.

Covers:
- ``--cfa-split`` combined with ``--drizzle``: instead of raising
  ``StackError``, stack_fits prints a routing notice and transparently
  proceeds down the full-resolution registered debayer path, producing the
  drizzle-supersampled output shape.
- ``--cfa-split`` alone still stacks super-pixel planes; ``--drizzle``
  alone still requires ``--register-grbg`` (behaviour preserved).
- An all-NaN frame in a batch must not poison the stack output: the GPU
  batch kernels (``calibrate_batch`` / the fused prep + Keys device warp
  / drizzle scatter) and the CPU accumulators all skip non-finite
  samples, so the stacked master stays finite wherever the healthy
  frames have data.  (PR4+5 warp-contract unification: the former
  B-spline ``fused_grbg_batch`` wrapper was retired — every warp route
  now runs the master Keys a=-0.75 contract.)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.fits_stack import StackError, stack_fits

ROUTING_NOTICE = (
    "astrostack: notice: --cfa-split is incompatible with --drizzle; "
    "routing to full-resolution registered debayer path "
    "(VNG-equivalent linear)"
)


def _cuda_usable_or_skip() -> None:
    """Skip a CUDA test when the CUDA backend cannot be constructed."""
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")


def _write_grbg_starfield(
    directory: Path,
    count: int = 4,
    size: int = 64,
) -> Path:
    """GRBG mosaics with a small star field and sub-pixel dither."""
    directory.mkdir(parents=True, exist_ok=True)
    height = width = size
    y, x = np.indices((height, width), dtype=np.float32)
    reference = np.full((height, width), 0.1, dtype=np.float32)
    for sx, sy, amplitude in ((30, 30, 50.0), (14, 48, 25.0), (50, 12, 18.0)):
        reference += amplitude * np.exp(
            -((x - sx) ** 2 + (y - sy) ** 2) / (2 * 2.0**2)
        )
    shifts = [(0.0, 0.0), (1.0, -0.5), (-0.5, 1.0), (0.5, 0.5)]
    for index, (dx, dy) in enumerate(shifts[:count]):
        data = reference
        if dx or dy:
            shifted = reference.copy()
            shifted[:, : width - 1] = reference[:, 1:]
            shifted[:, width - 1] = 0.1
            data = shifted
        if dy:
            shifted = data.copy()
            shifted[:-1, :] = data[1:, :]
            shifted[-1, :] = 0.1
            data = shifted
        hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(directory / f"frame-{index:02d}.fits")
    return directory


# ---------------------------------------------------------------------------
# Smart routing: --cfa-split + --drizzle
# ---------------------------------------------------------------------------


def test_cfa_split_with_drizzle_routes_to_registered_path(
    tmp_path: Path,
) -> None:
    input_dir = _write_grbg_starfield(tmp_path / "frames")
    output = tmp_path / "routed.fits"

    exit_code = main(
        [
            "stack", str(input_dir), str(output),
            "--device", "cpu",
            "--cfa-split",
            "--drizzle",
            "--drizzle-scale", "2.0",
            "--overwrite",
        ]
    )

    assert exit_code == 0
    with fits.open(output, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
        header = hdus[0].header
    # The drizzle-supersampled grid: 64x64 input at scale 2 -> 128x128 RGB.
    assert data.shape == (3, 128, 128)
    assert header["DRIZZLE"] is True
    assert header["DRIZSC"] == pytest.approx(2.0)
    assert header["STACKMTH"] == "DRIZZLE"
    # The star field survives the routed run.
    assert np.isfinite(data).mean() > 0.9
    assert np.nanmax(data) > 5.0


def test_routing_notice_is_printed_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = _write_grbg_starfield(tmp_path / "frames", count=1)
    output = tmp_path / "notice.fits"

    stack_fits(
        sorted(input_dir.glob("*.fits")),
        output,
        device="cpu",
        cfa_split=True,
        drizzle=True,
        drizzle_scale=2.0,
    )

    err = capsys.readouterr().err
    assert ROUTING_NOTICE in err
    assert err.count(ROUTING_NOTICE) == 1
    assert output.exists()


def test_cfa_split_without_drizzle_keeps_superpixel_planes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = _write_grbg_starfield(tmp_path / "frames", count=2)
    output = tmp_path / "planes.fits"

    exit_code = main(
        [
            "stack", str(input_dir), str(output),
            "--device", "cpu",
            "--cfa-split",
            "--overwrite",
        ]
    )

    assert exit_code == 0
    with fits.open(output, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
    # Half-resolution super-pixel planes, channels-first.
    assert data.shape == (3, 32, 32)
    assert ROUTING_NOTICE not in capsys.readouterr().err


def test_drizzle_without_cfa_split_still_requires_registration(
    tmp_path: Path,
) -> None:
    """The existing guard is preserved when only --drizzle is given."""
    input_dir = _write_grbg_starfield(tmp_path / "frames", count=1)
    output = tmp_path / "no-register.fits"

    with pytest.raises(StackError, match="--drizzle requires --register"):
        stack_fits(
            sorted(input_dir.glob("*.fits")),
            output,
            device="cpu",
            drizzle=True,
            drizzle_scale=2.0,
        )


# ---------------------------------------------------------------------------
# NaN robustness: an all-NaN frame must not poison the stack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_all_nan_frame_does_not_poison_stack_output(
    tmp_path: Path,
    device: str,
) -> None:
    if device == "cuda":
        _cuda_usable_or_skip()

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    # 30x30 (900 px) stays under the 1024-px black/corrupt pre-filter
    # threshold, so the all-NaN frame is NOT dropped up front and really
    # reaches the batched calibrate/accumulate kernels.
    for index in range(4):
        if index == 1:
            data = np.full((30, 30), np.nan, dtype=np.float32)
        else:
            data = np.full((30, 30), 10.0, dtype=np.float32)
        hdu = fits.PrimaryHDU(data=data)
        hdu.writeto(input_dir / f"frame-{index:02d}.fits")
    output = tmp_path / "nan-stack.fits"

    assert (
        main(
            [
                "stack", str(input_dir), str(output),
                "--device", device,
                "--overwrite",
            ]
        )
        == 0
    )

    with fits.open(output, memmap=False) as hdus:
        stacked = np.asarray(hdus[0].data, dtype=np.float32)
    # The all-NaN frame contributed nothing; the healthy frames' data is
    # intact everywhere (no NaN/inf leakage, no garbage).
    assert np.isfinite(stacked).all()
    np.testing.assert_allclose(stacked, 10.0, atol=1e-5)
    assert int(hdus[0].header["NSTACK"]) == 4
