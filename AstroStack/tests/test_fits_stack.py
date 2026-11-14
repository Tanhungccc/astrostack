import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import BackendError
from astrostack.cfa import (
    debayer_grbg_bilinear,
    estimate_similarity,
    estimate_translation,
    grbg_green_superpixels,
)
from astrostack.cli import main
from astrostack.fits_stack import StackError, stack_fits


def _cuda_usable_or_skip() -> None:
    """Skip a CUDA test when the CUDA backend cannot be constructed.

    Delegates to CudaBackend.__init__, which performs CuPy availability,
    device-count and NVRTC kernel-compile probes; a BackendError there
    (e.g. CUDA 13.x toolkit headers incompatible with the installed CuPy
    wheel) means CUDA is not usable on this machine.
    """
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")

def test_cuda_backend_pool_cap_tracks_free_vram() -> None:
    """A CUDA backend must let a run allocate past the old 512 MiB cap.

    Regression: the constructor-time tile-based cap (frequently 512 MiB)
    made the CuPy *pool* raise OutOfMemoryError while the device still had
    gigabytes free, silently forcing the CPU fallback on real stacks.
    """
    _cuda_usable_or_skip()
    from astrostack.backends import CudaBackend
    from astrostack.gpu import get_device_info

    free_mb = float(get_device_info().get("free_mb", 0) or 0)
    if free_mb < 3000:
        pytest.skip(f"too little free VRAM for the probe ({free_mb:.0f} MiB)")

    backend = CudaBackend()
    assert backend.available_memory() > 512 * 1024 * 1024
    cp = pytest.importorskip("cupy")
    # One allocation well above the old 512 MiB pool cap must succeed.
    big = cp.zeros((128, 2048, 1024), dtype=cp.float32)  # 1 GiB
    assert big.nbytes // (1024**2) > 512
    del big
    cp.get_default_memory_pool().free_all_blocks()


def _write_frame(path: Path, data: np.ndarray) -> None:
    fits.PrimaryHDU(data=data).writeto(path)


def _write_grbg_frame(path: Path, data: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def test_grbg_bilinear_debayer_preserves_constant_rgb_channels() -> None:
    mosaic = np.empty((16, 18), dtype=np.float32)
    mosaic[0::2, 0::2] = 100
    mosaic[0::2, 1::2] = 200
    mosaic[1::2, 0::2] = 20
    mosaic[1::2, 1::2] = 100

    rgb = debayer_grbg_bilinear(mosaic)

    np.testing.assert_array_equal(
        rgb,
        np.broadcast_to(np.array([200, 100, 20], dtype=np.float32), rgb.shape),
    )


def test_grbg_bilinear_mask_does_not_spread_invalid_samples() -> None:
    mosaic = np.full((8, 8), 100, dtype=np.float32)
    mosaic[0::2, 1::2] = 200
    mosaic[1::2, 0::2] = 20
    valid = np.ones(mosaic.shape, dtype=bool)
    valid[2, 3] = False

    rgb = debayer_grbg_bilinear(mosaic, valid_mask=valid)

    assert np.isnan(rgb[2, 3, 0])
    assert rgb[2, 2, 0] == 200
    assert np.isfinite(rgb[2, 3, 1:]).all()


def test_grbg_registration_estimates_known_subpixel_translation() -> None:
    import cv2

    height, width = 256, 320
    reference = np.random.default_rng(42).normal(
        0, 0.1, (height, width)
    ).astype(np.float32)
    for y, x, amplitude in ((40, 50, 10), (90, 180, 20), (150, 90, 15), (210, 260, 25)):
        cv2.circle(reference, (x, y), 3, amplitude, -1, lineType=cv2.LINE_AA)
    moving = cv2.warpAffine(
        reference,
        np.array([[1, 0, 2.5], [0, 1, -1.5]], dtype=np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR,
    )

    estimate = estimate_translation(reference, moving)

    # The image content was shifted by (2.5, -1.5) pixels; a shift estimate
    # reports sensor pixels, not twice the sensor pixels (audit finding A2).
    assert estimate.dx == pytest.approx(2.5, abs=0.5)
    assert estimate.dy == pytest.approx(-1.5, abs=0.5)
    assert estimate.response > 0


def test_grbg_similarity_registration_recovers_rotation_scale_and_masked_samples() -> None:
    import cv2

    height, width = 256, 320
    y, x = np.indices((height, width), dtype=np.float32)
    reference = np.full((height, width), 0.1, dtype=np.float32)
    rng = np.random.default_rng(7)
    for sx, sy, amplitude, sigma in zip(
        rng.integers(30, width - 30, 100),
        rng.integers(30, height - 30, 100),
        rng.uniform(1, 10, 100),
        rng.uniform(1, 2.5, 100),
    ):
        reference += amplitude * np.exp(
            -((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2)
        )
    reference += rng.normal(0, 0.02, reference.shape).astype(np.float32)

    expected_map = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        1.2,
        1.01,
    )
    expected_map[:, 2] += (3, -2)
    moving = cv2.warpAffine(reference, expected_map, (width, height))
    moving_valid = np.ones(moving.shape, dtype=bool)
    moving_valid[80:100, 120:140] = False
    moving[~moving_valid] = np.nan

    estimate = estimate_similarity(
        reference,
        moving,
        moving_valid=moving_valid,
    )
    actual_map = np.asarray(estimate.source_map, dtype=np.float32)

    np.testing.assert_allclose(actual_map[:, :2], expected_map[:, :2], atol=0.003)
    np.testing.assert_allclose(actual_map[:, 2], expected_map[:, 2] * 2, atol=1.0)
    assert estimate.method == "ECC"
    assert estimate.response > 0.9


def test_grbg_green_superpixels_average_the_green_cfa_sites() -> None:
    mosaic = np.array(
        [[10, 200, 30, 210], [40, 20, 50, 22], [60, 220, 70, 230], [80, 24, 90, 26]],
        dtype=np.uint16,
    )

    green = grbg_green_superpixels(mosaic)

    np.testing.assert_array_equal(
        green,
        np.array([[15, 26], [42, 48]], dtype=np.float32),
    )


def test_mean_stack_is_tiled_and_ignores_non_finite_pixels(tmp_path: Path) -> None:
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    _write_frame(first, np.array([[1, 2], [np.nan, 8]], dtype=np.float32))
    _write_frame(second, np.array([[3, 4], [np.inf, 12]], dtype=np.float32))

    stack_fits([first, second], output, tile_rows=1)

    with fits.open(output) as hdus:
        np.testing.assert_allclose(
            hdus[0].data,
            np.array([[2, 3], [np.nan, 10]], dtype=np.float32),
            equal_nan=True,
        )
        assert hdus[0].header["NSTACK"] == 2
        assert hdus[0].header["STACKMTH"] == "MEAN"
        assert hdus[0].header["STACKDEV"] == "CPU"


def test_cli_reports_unicode_paths_on_legacy_console(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import sys

    input_dir = tmp_path / "lights"
    input_dir.mkdir()
    _write_frame(input_dir / "frame.fit", np.ones((2, 2), dtype=np.float32))
    output = tmp_path / "tập output" / "stack.fits"
    output_stream = io.BytesIO()
    console = io.TextIOWrapper(output_stream, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)

    assert main(["stack", str(input_dir), str(output)]) == 0

    console.flush()
    assert output.exists()
    assert r"\u1eadp output" in output_stream.getvalue().decode("cp1252")


def test_stack_rejects_insufficient_output_disk_space(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import astrostack.fits_stack as fits_stack_module

    source = tmp_path / "source.fits"
    output = tmp_path / "stack.fits"
    _write_frame(source, np.ones((8, 8), dtype=np.float32))
    monkeypatch.setattr(
        fits_stack_module.shutil,
        "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 0})(),
    )

    with pytest.raises(StackError, match="Insufficient free space"):
        stack_fits([source], output, tile_rows=4)

    work_path, state_path, _ = fits_stack_module._checkpoint_paths(output.resolve())
    assert not work_path.exists()
    assert not state_path.exists()


def test_stack_resumes_after_last_committed_tile(tmp_path: Path, monkeypatch) -> None:
    import astrostack.fits_stack as fits_stack_module

    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    first_data = np.arange(8, dtype=np.uint16).reshape(4, 2)
    second_data = first_data + 2
    first_data[0, 0] = np.iinfo(np.uint16).max
    second_data[3, 1] = np.iinfo(np.uint16).max
    _write_frame(first, first_data)
    _write_frame(second, second_data)
    prepare_tile = fits_stack_module._prepare_aligned_tile

    def fail_on_second_tile(*args, **kwargs):
        if args[2] == 2:
            raise RuntimeError("simulated interruption")
        return prepare_tile(*args, **kwargs)

    monkeypatch.setattr(
        fits_stack_module, "_prepare_aligned_tile", fail_on_second_tile
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        stack_fits([first, second], output, tile_rows=2, reject_saturated=True)

    work_path, state_path, _ = fits_stack_module._checkpoint_paths(output.resolve())
    assert work_path.is_file()
    assert state_path.is_file()
    monkeypatch.setattr(fits_stack_module, "_prepare_aligned_tile", prepare_tile)

    with pytest.raises(StackError, match="settings differ"):
        stack_fits(
            [first, second],
            output,
            tile_rows=1,
            reject_saturated=True,
            resume=True,
        )

    assert main(
        [
            "stack",
            str(tmp_path),
            str(output),
            "--device",
            "cpu",
            "--tile-rows",
            "2",
            "--reject-saturated",
            "--resume",
        ]
    ) == 0

    with fits.open(output) as hdus:
        expected = (
            first_data.astype(np.float32) + second_data.astype(np.float32)
        ) / 2
        expected[0, 0] = second_data[0, 0]
        expected[3, 1] = first_data[3, 1]
        np.testing.assert_allclose(
            hdus[0].data, expected,
        )
        assert hdus[0].header["NSTACK"] == 2
        assert hdus[0].header["SATPIX"] == 2
    assert not work_path.exists()
    assert not state_path.exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sigma_clipping_rejects_high_and_low_outliers(
    tmp_path: Path,
    device: str,
) -> None:
    if device == "cuda":
        _cuda_usable_or_skip()

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for index in range(50):
        data = np.full((2, 2), 10, dtype=np.float32)
        if index == 0:
            data[0, 0] = 100
        elif index == 1:
            data[0, 0] = -50
        _write_frame(input_dir / f"frame-{index:03d}.fits", data)
    output = tmp_path / "sigma-stack.fits"

    assert main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--combine",
            "sigma-clip",
            "--sigma-low",
            "3",
            "--sigma-high",
            "3",
            "--sigma-iterations",
            "3",
            "--device",
            device,
            "--tile-rows",
            "1",
        ]
    ) == 0

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_allclose(hdus[0].data, np.full((2, 2), 10), atol=1e-5)
        assert hdus[0].header["STACKMTH"] == "SIGMA-CLIP"
        assert hdus[0].header["SIGLOW"] == 3
        assert hdus[0].header["SIGHIGH"] == 3
        assert hdus[0].header["SIGITER"] == 3
        assert any(
            "no frame cube scratch file was created" in value
            for value in hdus[0].header["HISTORY"]
        )


def test_sigma_clipping_requires_at_least_three_frames(tmp_path: Path) -> None:
    source = tmp_path / "only-frame.fits"
    output = tmp_path / "stack.fits"
    _write_frame(source, np.ones((2, 2), dtype=np.float32))

    with pytest.raises(StackError, match="at least 3 input frames"):
        stack_fits([source], output, combine="sigma-clip")

    assert not output.exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_winsorized_sigma_uses_exact_medians_and_two_dimensional_tiles(
    tmp_path: Path,
    device: str,
) -> None:
    from astrostack.backends import CpuBackend
    from astrostack.fits_stack import _stack_tile_shape

    tile_height, tile_width = _stack_tile_shape(
        (540, 540),
        None,
        1,
        CpuBackend(),
        channels=1,
        frame_count=6,
        robust=True,
    )
    assert tile_height < 540
    assert tile_width == 540
    assert tile_height * tile_width * 6 * 6 <= 1024 * 1024

    narrow_height, narrow_width = _stack_tile_shape(
        (54, 54),
        None,
        1,
        CpuBackend(),
        channels=1,
        frame_count=100000,
        robust=True,
    )
    assert narrow_height == 1
    assert narrow_width < 54
    assert narrow_height * narrow_width * 100000 * 6 <= 1024 * 1024

    if device == "cuda":
        _cuda_usable_or_skip()

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for index in range(6):
        data = np.full((54, 54), 10, dtype=np.float32)
        _write_frame(input_dir / f"frame-{index:02d}.fits", data)
    output = tmp_path / "winsor-stack.fits"

    assert main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--combine",
            "winsorized-sigma",
            "--sigma-low",
            "3",
            "--sigma-high",
            "3",
            "--tile-mb",
            "1",
            "--device",
            device,
        ]
    ) == 0

    with fits.open(output, memmap=False) as hdus:
        result = hdus[0].data
        np.testing.assert_allclose(result, np.full((54, 54), 10), atol=1e-5)
        assert hdus[0].header["STACKMTH"] == "WINSOR"
        assert hdus[0].header["WINSOR"]
        assert hdus[0].header["WITMAX"] == 1000
        assert hdus[0].header["SIGLOW"] == 3
        assert hdus[0].header["SIGHIGH"] == 3
        assert any(
            "exact per-pixel medians" in value
            for value in hdus[0].header["HISTORY"]
        )


def test_stack_records_total_exposure_and_preserves_per_frame_exposure(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    for path in (first, second):
        hdu = fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32))
        hdu.header["EXPTIME"] = 10.0
        hdu.header["EXPOSURE"] = 10.0
        hdu.header["TOTALEXP"] = 10.0
        hdu.writeto(path)

    stack_fits([first, second], output)

    with fits.open(output) as hdus:
        assert hdus[0].header["EXPTIME"] == 10.0
        assert hdus[0].header["EXPOSURE"] == 10.0
        assert hdus[0].header["TOTALEXP"] == 20.0
        assert any(
            "pixel values retain per-frame" in line
            for line in hdus[0].header["HISTORY"]
        )


def test_stack_rejects_mismatched_light_exposures_before_output(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    for path, exposure in ((first, 10.0), (second, 20.0)):
        hdu = fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32))
        hdu.header["EXPTIME"] = exposure
        hdu.writeto(path)

    with pytest.raises(StackError, match="Light exposure mismatch"):
        stack_fits([first, second], output)

    assert not output.exists()


def test_unsigned_16_bit_fits_scaling_is_preserved_while_reading_tiles(
    tmp_path: Path,
) -> None:
    first = tmp_path / "unsigned-first.fits"
    second = tmp_path / "unsigned-second.fits"
    output = tmp_path / "unsigned-stack.fits"
    expected_first = np.array([[0, 1], [32768, 65535]], dtype=np.uint16)
    expected_second = np.array([[2, 3], [32766, 65533]], dtype=np.uint16)
    fits.PrimaryHDU(data=expected_first).writeto(first)
    fits.PrimaryHDU(data=expected_second).writeto(second)

    with fits.open(first, memmap=False) as hdus:
        assert hdus[0].header["BITPIX"] == 16
        assert hdus[0].header["BZERO"] == 32768
        np.testing.assert_array_equal(hdus[0].data, expected_first)

    stack_fits([first, second], output, tile_rows=1)

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(
            hdus[0].data,
            np.array([[1, 2], [32767, 65534]], dtype=np.float32),
        )


def test_saturated_unsigned_pixels_are_excluded_per_frame(tmp_path: Path) -> None:
    first = tmp_path / "saturated.fits"
    second = tmp_path / "normal.fits"
    output = tmp_path / "stack.fits"
    fits.PrimaryHDU(
        data=np.array([[65535, 1], [2, 3]], dtype=np.uint16)
    ).writeto(first)
    fits.PrimaryHDU(
        data=np.array([[10, 3], [4, 5]], dtype=np.uint16)
    ).writeto(second)

    stack_fits([first, second], output, reject_saturated=True, tile_rows=1)

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(
            hdus[0].data,
            np.array([[10, 2], [3, 4]], dtype=np.float32),
        )
        assert hdus[0].header["SATREJ"]
        assert hdus[0].header["SATPIX"] == 1


def test_all_saturated_samples_produce_nan(tmp_path: Path) -> None:
    source = tmp_path / "saturated.fits"
    output = tmp_path / "stack.fits"
    fits.PrimaryHDU(data=np.full((2, 2), 65535, dtype=np.uint16)).writeto(source)

    stack_fits([source], output, reject_saturated=True)

    with fits.open(output, memmap=False) as hdus:
        assert np.isnan(hdus[0].data).all()


def test_saturation_rejection_is_wired_through_cli(tmp_path: Path) -> None:
    fits.PrimaryHDU(
        data=np.array([[65535, 1]], dtype=np.uint16)
    ).writeto(tmp_path / "saturated.fit")
    fits.PrimaryHDU(
        data=np.array([[10, 3]], dtype=np.uint16)
    ).writeto(tmp_path / "normal.fit")
    output = tmp_path / "stack.fits"

    assert main(
        ["stack", str(tmp_path), str(output), "--reject-saturated"]
    ) == 0

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, np.array([[10, 2]], dtype=np.float32))


def test_saturation_rejection_rejects_float_fits_explicitly(
    tmp_path: Path,
) -> None:
    source = tmp_path / "float.fits"
    output = tmp_path / "stack.fits"
    _write_frame(source, np.ones((2, 2), dtype=np.float32))

    with pytest.raises(StackError, match="only 8-bit and 16-bit integer"):
        stack_fits([source], output, reject_saturated=True)

    assert not output.exists()


def test_mismatched_dimensions_fail_without_creating_output(tmp_path: Path) -> None:
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    _write_frame(first, np.ones((2, 2), dtype=np.float32))
    _write_frame(second, np.ones((3, 2), dtype=np.float32))

    with pytest.raises(StackError, match="dimensions do not match"):
        stack_fits([first, second], output)

    assert not output.exists()


def test_existing_output_is_not_replaced_without_opt_in(tmp_path: Path) -> None:
    source = tmp_path / "source.fits"
    output = tmp_path / "stack.fits"
    _write_frame(source, np.ones((2, 2), dtype=np.float32))
    output.write_bytes(b"keep this file")

    with pytest.raises(StackError, match="already exists"):
        stack_fits([source], output)

    assert output.read_bytes() == b"keep this file"


def test_cli_stacks_fits_directory(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    _write_frame(input_dir / "a.fits", np.full((2, 3), 2, dtype=np.float32))
    _write_frame(input_dir / "b.FIT", np.full((2, 3), 6, dtype=np.float32))
    output = tmp_path / "stack.fits"

    exit_code = main([
        "stack", str(input_dir), str(output), "--device", "cpu", "--tile-rows", "1"
    ])

    assert exit_code == 0
    with fits.open(output) as hdus:
        np.testing.assert_array_equal(hdus[0].data, np.full((2, 3), 4, dtype=np.float32))


def test_bayer_mosaic_is_not_silently_stacked_as_monochrome(tmp_path: Path) -> None:
    source = tmp_path / "mosaic.fits"
    output = tmp_path / "stack.fits"
    _write_grbg_frame(source, np.full((32, 32), 100, dtype=np.uint16))

    with pytest.raises(StackError, match="cannot be stacked as monochrome"):
        stack_fits([source], output)

    assert not output.exists()


def test_saturated_grbg_samples_are_masked_before_debayering(tmp_path: Path) -> None:
    source = tmp_path / "mosaic.fit"
    output = tmp_path / "stack.fits"
    mosaic = np.full((64, 64), 100, dtype=np.uint16)
    mosaic[0::2, 1::2] = 200
    mosaic[1::2, 0::2] = 20
    mosaic[10, 11] = 65535
    _write_grbg_frame(source, mosaic)

    stack_fits(
        [source],
        output,
        register_grbg=True,
        reject_saturated=True,
        tile_rows=32,
        # This test pins the saturation mask at the exact site; the
        # FPN-mixing virtual dither would sample neighbours instead.
        virtual_dither=False,
    )

    with fits.open(output, memmap=False) as hdus:
        assert np.isnan(hdus[0].data[0, 10, 11])
        assert np.isfinite(hdus[0].data[0, 10, 10])
        assert np.isfinite(hdus[0].data[1:, 10, 11]).all()


def test_grbg_registration_is_consistent_across_tile_boundaries(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mosaic.fit"
    full_output = tmp_path / "full-stack.fits"
    tiled_output = tmp_path / "tiled-stack.fits"
    mosaic = np.random.default_rng(71).uniform(
        100, 1000, (64, 48)
    ).astype(np.float32)
    _write_grbg_frame(source, mosaic)

    stack_fits([source], full_output, register_grbg=True, tile_rows=64)
    stack_fits([source], tiled_output, register_grbg=True, tile_rows=16)

    with fits.open(full_output, memmap=False) as full_hdus:
        with fits.open(tiled_output, memmap=False) as tiled_hdus:
            np.testing.assert_allclose(
                tiled_hdus[0].data,
                full_hdus[0].data,
                rtol=0,
                atol=1e-5,
                equal_nan=True,
            )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grbg_registration_outputs_rgb_fits_and_records_transform(
    tmp_path: Path,
    device: str,
) -> None:
    import cv2

    if device == "cuda":
        _cuda_usable_or_skip()

    height, width = 96, 128
    y, x = np.indices((height, width), dtype=np.float32)
    scene = np.full((height, width, 3), 100, dtype=np.float32)
    for sx, sy, amplitude in ((25, 20, 1200), (70, 35, 1800), (100, 75, 900)):
        star = amplitude * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * 1.6**2))
        scene += star[:, :, None]
    shifted = cv2.warpAffine(
        scene,
        np.array([[1, 0, 2], [0, 1, 0]], dtype=np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=100,
    )

    def mosaic_rgb(rgb: np.ndarray) -> np.ndarray:
        result = np.empty((height, width), dtype=np.uint16)
        result[0::2, 0::2] = rgb[0::2, 0::2, 1]
        result[0::2, 1::2] = rgb[0::2, 1::2, 0]
        result[1::2, 0::2] = rgb[1::2, 0::2, 2]
        result[1::2, 1::2] = rgb[1::2, 1::2, 1]
        return result

    first = tmp_path / "first.fit"
    second = tmp_path / "second.fit"
    output = tmp_path / "rgb-stack.fits"
    _write_grbg_frame(first, mosaic_rgb(scene))
    _write_grbg_frame(second, mosaic_rgb(shifted))

    arguments = [
        "stack",
        str(tmp_path),
        str(output),
        "--register",
        "--device",
        device,
        "--tile-rows",
        "24",
        "--no-virtual-dither",
    ]
    assert main(arguments) == 0

    with fits.open(output, memmap=False) as hdus:
        assert hdus[0].data.shape == (3, height, width)
        assert hdus[0].header["COLORORD"] == "RGB"
        assert hdus[0].header["REGMETH"] == "PHASE"
        assert hdus[0].header["REGMODEL"] == "TRANSLATION"
        assert hdus[0].header["DEBAYER"] == "BILINEAR"
        assert "BAYERPAT" not in hdus[0].header
        history = hdus[0].header["HISTORY"]
        transform_record = next(value for value in history if "REG 0001 method=" in value)
        dx_text = transform_record.split("dx=")[1].split()[0]
        # The frame content moved by 1 sensor pixel (green superpixel
        # registration), so the recorded dx is 1.0 (audit finding A2).
        assert float(dx_text) == pytest.approx(1.0, abs=0.5)
        assert any("REG 0001 map0=" in value for value in history)
        assert any("REGFILE 0001 second.fit" in value for value in history)
        assert all(len(value) <= 72 for value in history if value.startswith("REG "))
        assert all(len(value) <= 72 for value in history if value.startswith("REGFILE "))
        assert np.isfinite(hdus[0].data[:, 20:75, 20:105]).all()
        if device == "cuda":
            cpu_output = tmp_path / "cpu-reference.fits"
            stack_fits(
                [first, second],
                cpu_output,
                register_grbg=True,
                device="cpu",
                tile_rows=24,
                virtual_dither=False,
            )
            with fits.open(cpu_output, memmap=False) as cpu_hdus:
                # Cubic warp: OpenCV INTER_CUBIC and CuPy map_coordinates
                # order=3 are both cubic but not bit-identical
                # (measured ~0.07 ADU on 100 ADU content); tolerance reflects
                # same-order interpolation, not exactness.
                np.testing.assert_allclose(
                    hdus[0].data,
                    cpu_hdus[0].data,
                    rtol=1e-4,
                    atol=0.1,
                    equal_nan=True,
                )


def test_similarity_registration_stacks_grbg_frames_through_cli(
    tmp_path: Path,
) -> None:
    import cv2

    height, width = 128, 160
    y, x = np.indices((height, width), dtype=np.float32)
    scene = np.full((height, width, 3), 100, dtype=np.float32)
    rng = np.random.default_rng(23)
    for sx, sy, amplitude, sigma in zip(
        rng.integers(15, width - 15, 40),
        rng.integers(15, height - 15, 40),
        rng.uniform(300, 1800, 40),
        rng.uniform(1, 2, 40),
    ):
        star = amplitude * np.exp(
            -((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2)
        )
        scene += star[:, :, None]
    transformed = cv2.warpAffine(
        scene,
        cv2.getRotationMatrix2D((width / 2, height / 2), 0.7, 1.005),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=100,
    )

    def mosaic_rgb(rgb: np.ndarray) -> np.ndarray:
        mosaic = np.empty((height, width), dtype=np.uint16)
        mosaic[0::2, 0::2] = rgb[0::2, 0::2, 1]
        mosaic[0::2, 1::2] = rgb[0::2, 1::2, 0]
        mosaic[1::2, 0::2] = rgb[1::2, 0::2, 2]
        mosaic[1::2, 1::2] = rgb[1::2, 1::2, 1]
        return mosaic

    _write_grbg_frame(tmp_path / "a.fit", mosaic_rgb(scene))
    _write_grbg_frame(tmp_path / "b.fit", mosaic_rgb(transformed))
    output = tmp_path / "similarity.fits"

    assert main(
        [
            "stack",
            str(tmp_path),
            str(output),
            "--register",
            "--registration-model",
            "similarity",
            "--tile-rows",
            "32",
        ]
    ) == 0

    with fits.open(output, memmap=False) as hdus:
        assert hdus[0].header["REGMETH"] == "ECC"
        assert hdus[0].header["REGMODEL"] == "SIMILARITY"
        assert hdus[0].data.shape == (3, height, width)
        assert np.isfinite(hdus[0].data[:, 20:-20, 20:-20]).all()


def test_bias_and_flat_calibration_is_applied_by_tile(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    bias = tmp_path / "bias.fits"
    flat = tmp_path / "flat.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.array([[12, 22], [32, 42]], dtype=np.float32))
    _write_frame(bias, np.full((2, 2), 2, dtype=np.float32))
    _write_frame(flat, np.array([[4, 6], [0, np.nan]], dtype=np.float32))

    stack_fits([light], output, bias_path=bias, flat_path=flat, tile_rows=1)

    with fits.open(output) as hdus:
        np.testing.assert_allclose(
            hdus[0].data,
            np.array([[15, 15], [np.nan, np.nan]], dtype=np.float32),
            equal_nan=True,
        )
        assert hdus[0].header["BIASCOR"]
        assert hdus[0].header["FLATCOR"]
        assert not hdus[0].header["DARKCOR"]


@pytest.mark.parametrize(
    ("dark_bias_subtracted", "expected"),
    [(False, 15), (True, 14)],
)
def test_dark_calibration_has_explicit_bias_semantics(
    tmp_path: Path,
    dark_bias_subtracted: bool,
    expected: int,
) -> None:
    light = tmp_path / "light.fits"
    bias = tmp_path / "bias.fits"
    dark = tmp_path / "dark.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.full((2, 2), 20, dtype=np.float32))
    _write_frame(bias, np.full((2, 2), 2, dtype=np.float32))
    _write_frame(
        dark,
        np.full((2, 2), 4 if dark_bias_subtracted else 5, dtype=np.float32),
    )

    stack_fits(
        [light],
        output,
        bias_path=bias,
        dark_path=dark,
        dark_bias_subtracted=dark_bias_subtracted,
        tile_rows=1,
    )

    with fits.open(output) as hdus:
        np.testing.assert_array_equal(
            hdus[0].data, np.full((2, 2), expected, dtype=np.float32)
        )
        assert hdus[0].header["DARKCOR"]


def test_calibration_master_dimensions_must_match(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    bias = tmp_path / "bias.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32))
    _write_frame(bias, np.ones((3, 2), dtype=np.float32))

    with pytest.raises(StackError, match="Calibration master dimensions"):
        stack_fits([light], output, bias_path=bias)

    assert not output.exists()


def test_dark_bias_subtracted_flag_requires_dark_master(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32))

    with pytest.raises(StackError, match="requires a dark master"):
        stack_fits([light], output, dark_bias_subtracted=True)


def test_flat_without_valid_positive_pixels_fails_before_output(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    flat = tmp_path / "flat.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32))
    _write_frame(flat, np.array([[0, -1], [np.nan, np.inf]], dtype=np.float32))

    with pytest.raises(StackError, match="no finite positive pixels"):
        stack_fits([light], output, flat_path=flat, tile_rows=1)

    assert not output.exists()


def test_cuda_calibration_stack_matches_cpu_when_available(tmp_path: Path) -> None:
    _cuda_usable_or_skip()

    light_a = tmp_path / "light-a.fits"
    light_b = tmp_path / "light-b.fits"
    bias = tmp_path / "bias.fits"
    dark = tmp_path / "dark.fits"
    flat = tmp_path / "flat.fits"
    cpu_output = tmp_path / "cpu.fits"
    cuda_output = tmp_path / "cuda.fits"
    _write_frame(light_a, np.array([[12, 22], [32, 42]], dtype=np.float32))
    _write_frame(light_b, np.array([[14, 24], [34, 44]], dtype=np.float32))
    _write_frame(bias, np.full((2, 2), 2, dtype=np.float32))
    _write_frame(dark, np.full((2, 2), 5, dtype=np.float32))
    _write_frame(flat, np.array([[4, 6], [8, 10]], dtype=np.float32))

    stack_fits(
        [light_a, light_b],
        cpu_output,
        bias_path=bias,
        dark_path=dark,
        flat_path=flat,
    )
    try:
        stack_fits(
            [light_a, light_b],
            cuda_output,
            device="cuda",
            bias_path=bias,
            dark_path=dark,
            flat_path=flat,
            tile_rows=1,
        )
    except BackendError as exc:
        if "CUDA headers are unavailable" in str(exc):
            pytest.skip(str(exc))
        raise

    with fits.open(cpu_output) as cpu_hdus, fits.open(cuda_output) as cuda_hdus:
        np.testing.assert_allclose(
            cuda_hdus[0].data, cpu_hdus[0].data, rtol=1e-6, atol=1e-6
        )
        assert cuda_hdus[0].header["STACKDEV"] == "CUDA"
