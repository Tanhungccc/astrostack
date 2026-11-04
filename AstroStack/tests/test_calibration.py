import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.calibration import create_master
from astrostack.cli import main
from astrostack.fits_stack import StackError, stack_fits


def _write_frame(
    path: Path,
    data: np.ndarray,
    *,
    exposure: float | None = None,
    bayer: str | None = None,
) -> None:
    hdu = fits.PrimaryHDU(data=data)
    if exposure is not None:
        hdu.header["EXPTIME"] = exposure
    if bayer is not None:
        hdu.header["BAYERPAT"] = bayer
    hdu.writeto(path)


def test_median_master_tiles_prefer_full_width_strips_when_budget_allows() -> None:
    from astrostack.backends import CpuBackend
    from astrostack.calibration import _master_tile_shape

    tile_height, tile_width = _master_tile_shape(
        (384, 384),
        6,
        tile_mb=1,
        tile_rows=None,
        backend=CpuBackend(),
    )
    assert tile_height < 384
    assert tile_width == 384
    assert tile_height * tile_width * 6 * 12 <= 1024 * 1024

    narrow_height, narrow_width = _master_tile_shape(
        (384, 384),
        1000,
        tile_mb=1,
        tile_rows=None,
        backend=CpuBackend(),
    )
    assert narrow_height == 1
    assert narrow_width < 384
    assert narrow_height * narrow_width * 1000 * 12 <= 1024 * 1024


def test_median_master_rejects_transient_outliers_and_records_metadata(
    tmp_path: Path,
) -> None:
    inputs = [
        tmp_path / "bias-a.fits",
        tmp_path / "bias-b.fits",
        tmp_path / "bias-c.fits",
    ]
    _write_frame(inputs[0], np.array([[10, 20], [30, np.nan]], dtype=np.float32))
    _write_frame(inputs[1], np.array([[11, 21], [300, np.nan]], dtype=np.float32))
    _write_frame(inputs[2], np.array([[9, 19], [31, np.nan]], dtype=np.float32))
    output = tmp_path / "master-bias.fits"

    create_master(inputs, output, kind="bias", tile_mb=1, tile_rows=1)

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_allclose(
            hdus[0].data,
            np.array([[10, 20], [31, np.nan]], dtype=np.float32),
            equal_nan=True,
        )
        assert hdus[0].header["CALTYPE"] == "BIAS"
        assert hdus[0].header["CALMETH"] == "MEDIAN"
        assert hdus[0].header["NCOMBINE"] == 3
        assert hdus[0].header["CALDEV"] == "CPU"


def test_mean_master_is_tiled_and_ignores_non_finite_samples(
    tmp_path: Path,
) -> None:
    inputs = [tmp_path / "flat-a.fit", tmp_path / "flat-b.fit"]
    _write_frame(inputs[0], np.array([[1, np.nan], [3, 5]], dtype=np.float32))
    _write_frame(inputs[1], np.array([[3, np.nan], [5, 7]], dtype=np.float32))
    output = tmp_path / "master-flat.fits"

    create_master(
        inputs,
        output,
        kind="flat",
        combine="mean",
        tile_mb=1,
        tile_rows=1,
    )

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_allclose(
            hdus[0].data,
            np.array([[2, np.nan], [4, 6]], dtype=np.float32),
            equal_nan=True,
        )
        assert hdus[0].header["CALMETH"] == "MEAN"


def test_median_master_can_reject_saturated_samples(tmp_path: Path) -> None:
    inputs = [tmp_path / "flat-a.fit", tmp_path / "flat-b.fit"]
    _write_frame(inputs[0], np.array([[65535, 10]], dtype=np.uint16))
    _write_frame(inputs[1], np.array([[20, 12]], dtype=np.uint16))
    output = tmp_path / "master-flat.fits"

    create_master(
        inputs,
        output,
        kind="flat",
        reject_saturated=True,
        tile_rows=1,
    )

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(
            hdus[0].data,
            np.array([[20, 11]], dtype=np.float32),
        )
        assert hdus[0].header["SATREJ"]


def test_master_cli_excludes_existing_output_from_input_directory(
    tmp_path: Path,
) -> None:
    _write_frame(tmp_path / "a.fit", np.full((2, 3), 10, dtype=np.uint16))
    _write_frame(tmp_path / "b.fit", np.full((2, 3), 12, dtype=np.uint16))
    output = tmp_path / "master-bias.fits"

    assert main(
        [
            "master",
            "bias",
            str(tmp_path),
            str(output),
            "--combine",
            "median",
            "--reject-saturated",
        ]
    ) == 0

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, np.full((2, 3), 11, dtype=np.float32))
        assert hdus[0].header["NCOMBINE"] == 2


def test_dark_master_requires_matching_exposure_metadata(tmp_path: Path) -> None:
    first = tmp_path / "dark-a.fit"
    second = tmp_path / "dark-b.fit"
    _write_frame(first, np.ones((4, 4), dtype=np.uint16), exposure=10)
    _write_frame(second, np.ones((4, 4), dtype=np.uint16), exposure=20)
    output = tmp_path / "master-dark.fits"

    with pytest.raises(StackError, match="Dark exposure mismatch"):
        create_master([first, second], output, kind="dark")

    assert not output.exists()


def test_flat_master_requires_matching_exposure_metadata(tmp_path: Path) -> None:
    first = tmp_path / "flat-a.fit"
    second = tmp_path / "flat-b.fit"
    _write_frame(first, np.ones((4, 4), dtype=np.uint16), exposure=1)
    _write_frame(second, np.ones((4, 4), dtype=np.uint16), exposure=2)

    with pytest.raises(StackError, match="Flat exposure mismatch"):
        create_master([first, second], tmp_path / "master-flat.fits", kind="flat")


def test_dark_master_records_bias_subtraction_semantics(tmp_path: Path) -> None:
    inputs = [tmp_path / "dark-a.fits", tmp_path / "dark-b.fits"]
    _write_frame(inputs[0], np.full((4, 4), 5, dtype=np.uint16), exposure=10)
    _write_frame(inputs[1], np.full((4, 4), 6, dtype=np.uint16), exposure=10)
    output = tmp_path / "master-dark.fits"

    create_master(
        inputs,
        output,
        kind="dark",
        dark_bias_subtracted=True,
        tile_rows=2,
    )

    with fits.open(output, memmap=False) as hdus:
        assert hdus[0].header["DBIASINC"] is False

    light = tmp_path / "light.fits"
    _write_frame(light, np.full((4, 4), 20, dtype=np.float32), exposure=10)
    with pytest.raises(StackError, match="requests bias-inclusive semantics"):
        stack_fits([light], tmp_path / "stack-fail.fits", dark_path=output)


def test_calibration_inputs_must_have_matching_cfa_metadata(
    tmp_path: Path,
) -> None:
    first = tmp_path / "bias-a.fit"
    second = tmp_path / "bias-b.fit"
    _write_frame(first, np.ones((4, 4), dtype=np.uint16), bayer="GRBG")
    _write_frame(second, np.ones((4, 4), dtype=np.uint16), bayer="RGGB")

    with pytest.raises(StackError, match="inconsistent BAYERPAT"):
        create_master([first, second], tmp_path / "master.fits", kind="bias")


def test_master_generation_rejects_existing_masters_as_raw_inputs(
    tmp_path: Path,
) -> None:
    first = tmp_path / "bias-a.fits"
    second = tmp_path / "bias-b.fits"
    _write_frame(first, np.ones((4, 4), dtype=np.float32))
    hdu = fits.PrimaryHDU(data=np.ones((4, 4), dtype=np.float32))
    hdu.header["CALTYPE"] = "BIAS"
    hdu.writeto(second)

    with pytest.raises(StackError, match="already marked as a BIAS master"):
        create_master([first, second], tmp_path / "master-bias.fits", kind="bias")


def test_stack_rejects_calibration_master_of_wrong_type(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    dark = tmp_path / "master-dark.fits"
    output = tmp_path / "stack.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32))
    hdu = fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32))
    hdu.header["CALTYPE"] = "DARK"
    hdu.writeto(dark)

    with pytest.raises(StackError, match="points to a DARK master"):
        stack_fits([light], output, bias_path=dark)

    assert not output.exists()


def test_generated_dark_master_metadata_integrates_with_stack(
    tmp_path: Path,
) -> None:
    dark_frames = [tmp_path / "dark-a.fits", tmp_path / "dark-b.fits"]
    _write_frame(dark_frames[0], np.full((2, 2), 5, dtype=np.uint16), exposure=10)
    _write_frame(dark_frames[1], np.full((2, 2), 7, dtype=np.uint16), exposure=10)
    master_dark = tmp_path / "master-dark.fits"
    create_master(dark_frames, master_dark, kind="dark", tile_rows=1)

    light = tmp_path / "light.fits"
    output = tmp_path / "calibrated.fits"
    _write_frame(light, np.full((2, 2), 30, dtype=np.float32), exposure=10)

    stack_fits([light], output, dark_path=master_dark, tile_rows=1)

    with fits.open(output, memmap=False) as hdus:
        np.testing.assert_array_equal(
            hdus[0].data,
            np.full((2, 2), 24, dtype=np.float32),
        )


def test_dark_master_bias_semantics_are_checked(tmp_path: Path) -> None:
    light = tmp_path / "light.fits"
    dark = tmp_path / "master-dark.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32))
    hdu = fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32))
    hdu.header["CALTYPE"] = "DARK"
    hdu.header["DBIASINC"] = True
    hdu.writeto(dark)

    with pytest.raises(StackError, match="bias-inclusive"):
        stack_fits(
            [light],
            tmp_path / "stack.fits",
            dark_path=dark,
            dark_bias_subtracted=True,
        )


def test_stack_checks_dark_exposure_against_light_when_metadata_exists(
    tmp_path: Path,
) -> None:
    light = tmp_path / "light.fits"
    dark = tmp_path / "master-dark.fits"
    _write_frame(light, np.ones((2, 2), dtype=np.float32), exposure=20)
    hdu = fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32))
    hdu.header["CALTYPE"] = "DARK"
    hdu.header["DBIASINC"] = True
    hdu.header["EXPTIME"] = 10
    hdu.writeto(dark)

    stack_fits([light], tmp_path / "stack.fits", dark_path=dark)
    assert (tmp_path / "stack.fits").is_file()


def test_cuda_median_master_matches_cpu_when_available(tmp_path: Path) -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")

    inputs = []
    for index, value in enumerate((4, 5, 100)):
        path = tmp_path / f"dark-{index}.fits"
        _write_frame(path, np.full((8, 10), value, dtype=np.float32))
        inputs.append(path)

    cpu_output = tmp_path / "cpu-master.fits"
    cuda_output = tmp_path / "cuda-master.fits"
    create_master(inputs, cpu_output, kind="dark", tile_mb=1, tile_rows=4)
    create_master(
        inputs,
        cuda_output,
        kind="dark",
        device="cuda",
        tile_mb=1,
        tile_rows=4,
    )

    with fits.open(cpu_output, memmap=False) as cpu_hdus, fits.open(
        cuda_output,
        memmap=False,
    ) as cuda_hdus:
        np.testing.assert_allclose(cuda_hdus[0].data, cpu_hdus[0].data)
        assert cuda_hdus[0].header["CALDEV"] == "CUDA"
