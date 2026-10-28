import numpy as np
import pytest

from astrostack.representation import to_channels_first, to_channels_last


def test_rgb_layout_adapters_round_trip() -> None:
    image = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    first = to_channels_first(image, layout="channels-last")
    assert first.shape == (3, 2, 3)
    np.testing.assert_array_equal(
        to_channels_last(first, layout="channels-first"),
        image,
    )


def test_ambiguous_rgb_layout_requires_explicit_layout() -> None:
    with pytest.raises(ValueError, match="Ambiguous"):
        to_channels_first(np.zeros((3, 3, 3), dtype=np.float32))
