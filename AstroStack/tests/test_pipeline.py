import numpy as np
import pytest

from astrostack.errors import StackError
from astrostack.backends import CpuBackend
from astrostack.pipeline import TileOperation, TilePipeline, TileRegion, TileStacker


def test_tile_pipeline_composes_same_shape_and_channel_expansion_operations() -> None:
    region = TileRegion(image_shape=(8, 6), y_start=2, y_end=5)
    source = np.full(region.shape, 10, dtype=np.float32)
    pipeline = TilePipeline(
        (
            TileOperation("subtract offset", lambda data, _region: data - 2),
            TileOperation(
                "replicate into channels",
                lambda data, _region: np.repeat(data[:, :, None], 3, axis=2),
            ),
        )
    )

    result = pipeline.run(source, region, expected_shape=(3, 6, 3))

    np.testing.assert_array_equal(result, np.full((3, 6, 3), 8, dtype=np.float32))


def test_tile_pipeline_allows_registered_output_region() -> None:
    source_region = TileRegion(image_shape=(12, 8), y_start=2, y_end=8)
    output_region = TileRegion(image_shape=(12, 8), y_start=4, y_end=6)
    pipeline = TilePipeline(
        (
            TileOperation(
                "registration",
                lambda data, _region: data[2:4],
                output_region=output_region,
            ),
        )
    )

    result = pipeline.run(
        np.ones((6, 8, 3), dtype=np.float32),
        source_region,
        expected_shape=(2, 8, 3),
    )

    assert result.shape == (2, 8, 3)


def test_tile_pipeline_preserves_nonfinite_values_for_stack_rejection() -> None:
    region = TileRegion(image_shape=(2, 2), y_start=0, y_end=2)
    source = np.array([[1, np.nan], [np.inf, 4]], dtype=np.float32)
    pipeline = TilePipeline(
        (TileOperation("identity", lambda data, _region: data),)
    )

    result = pipeline.run(source, region, expected_shape=(2, 2))

    assert result[0, 0] == 1
    assert np.isnan(result[0, 1])
    assert np.isinf(result[1, 0])
    assert result[1, 1] == 4


def test_tile_pipeline_rejects_wrong_spatial_shape() -> None:
    region = TileRegion(image_shape=(4, 4), y_start=1, y_end=3)
    pipeline = TilePipeline(
        (
            TileOperation(
                "broken crop",
                lambda data, _region: data[:-1],
            ),
        )
    )

    with pytest.raises(StackError, match="changed the tile's spatial shape"):
        pipeline.run(np.ones((2, 4), dtype=np.float32), region, expected_shape=(2, 4))


def test_tile_pipeline_rejects_non_float_operation_output() -> None:
    region = TileRegion(image_shape=(2, 2), y_start=0, y_end=2)
    pipeline = TilePipeline(
        (TileOperation("integer conversion", lambda data, _region: data.astype(np.uint16)),)
    )

    with pytest.raises(StackError, match="returned non-floating data"):
        pipeline.run(
            np.ones((2, 2), dtype=np.float32),
            region,
            expected_shape=(2, 2),
        )


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (2, 2), (0, 5)],
)
def test_tile_region_rejects_bounds_outside_image(start: int, end: int) -> None:
    with pytest.raises(StackError, match="outside image height"):
        TileRegion(image_shape=(4, 4), y_start=start, y_end=end)


def test_tile_region_supports_bounded_columns() -> None:
    region = TileRegion(
        image_shape=(10, 12),
        y_start=2,
        y_end=7,
        x_start=3,
        x_end=8,
    )

    assert region.shape == (5, 5)


def test_winsorized_sigma_ignores_nonfinite_but_preserves_zero_samples() -> None:
    frames = np.full((6, 1, 3), 10, dtype=np.float32)
    frames[0, 0, 0] = 100
    frames[2:, 0, 1] = np.nan
    frames[:, 0, 2] = 0
    frames[0, 0, 2] = 100

    result = CpuBackend().winsorized_sigma_stack(
        frames,
        sigma_low=3,
        sigma_high=3,
    )

    assert result[0, 0] == pytest.approx(10)
    assert np.isnan(result[0, 1])
    assert result[0, 2] == pytest.approx(0)


def test_winsorized_sigma_keeps_rejection_that_would_leave_only_four_samples() -> None:
    frames = np.array([10, 10, 10, 10, 100], dtype=np.float32)[:, None, None]

    result = CpuBackend().winsorized_sigma_stack(
        frames,
        sigma_low=3,
        sigma_high=3,
    )

    assert result[0, 0] == pytest.approx(28)
