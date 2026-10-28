"""Canonical image layout helpers.

AstroStack uses channels-first arrays at file/stack boundaries:
``(height, width)`` for mono and ``(channels, height, width)`` for RGB.
GUI and registration code may use channels-last arrays, so conversions are
explicit and validated rather than inferred from arbitrary dimensions.
"""

from __future__ import annotations

from enum import Enum

import numpy as np


class ImageLayout(str, Enum):
    MONO = "mono"
    CHANNELS_FIRST = "channels-first"
    CHANNELS_LAST = "channels-last"


def to_channels_first(
    image: np.ndarray,
    *,
    layout: ImageLayout | str = "auto",
) -> np.ndarray:
    """Return a float32 mono or channels-first image."""
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float32, copy=False)
    if array.ndim != 3:
        raise ValueError(f"Expected a 2D mono or 3D RGB image, got {array.shape}.")
    if layout == ImageLayout.CHANNELS_FIRST or layout == "channels-first":
        if array.shape[0] != 3:
            raise ValueError("Channels-first RGB images must have shape (3, H, W).")
        return array.astype(np.float32, copy=False)
    if layout == ImageLayout.CHANNELS_LAST or layout == "channels-last":
        if array.shape[2] != 3:
            raise ValueError("Channels-last RGB images must have shape (H, W, 3).")
        return np.moveaxis(array, -1, 0).astype(np.float32, copy=False)
    if array.shape[0] == 3 and array.shape[2] != 3:
        return array.astype(np.float32, copy=False)
    if array.shape[2] == 3 and array.shape[0] != 3:
        return np.moveaxis(array, -1, 0).astype(np.float32, copy=False)
    raise ValueError(
        "Ambiguous 3D image layout; pass layout='channels-first' or "
        "layout='channels-last'."
    )


def to_channels_last(
    image: np.ndarray,
    *,
    layout: ImageLayout | str = "auto",
) -> np.ndarray:
    """Return a float32 mono or channels-last image."""
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float32, copy=False)
    first = to_channels_first(array, layout=layout)
    return np.moveaxis(first, 0, -1)


def convert_layout(
    image: np.ndarray,
    *,
    source: ImageLayout | str,
    target: ImageLayout | str,
) -> np.ndarray:
    """Convert between the two explicit RGB layouts."""
    if source == target or (source == "mono" and target == "mono"):
        return np.asarray(image, dtype=np.float32)
    if target in (ImageLayout.CHANNELS_FIRST, "channels-first"):
        return to_channels_first(image, layout=source)
    if target in (ImageLayout.CHANNELS_LAST, "channels-last"):
        return to_channels_last(image, layout=source)
    raise ValueError(f"Unsupported target image layout: {target!r}.")


__all__ = ["ImageLayout", "to_channels_first", "to_channels_last", "convert_layout"]
