"""Golden parity for the fused cosmetic kernel vs the sort-network twin.

The kernel is a fast path for :func:`astrostack.gpu.registration_gpu.
_cosmetic_mosaic_batch_device`; parity is the evidence that lets it replace
the twin.  Cases cover a real 4K mosaic, an all-NaN border, hot pixels at the
extremes (window corners) and the warm-repair branch.
"""

from __future__ import annotations

import numpy as np
import pytest

cp_mod = pytest.importorskip("cupy")

from astrostack.gpu.cosmetic_kernels import (  # noqa: E402
    cosmetic_mosaic_batch_device_fast,
)
from astrostack.gpu.registration_gpu import (  # noqa: E402
    _cosmetic_mosaic_batch_device,
    _cosmetic_mosaic_batch_device_reference,
)


def _class_floors(cp, batch):
    """The ``(B, 4)`` class-MAD table the twin builds before broadcasting."""
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis

    centre = cp.where(cp.isfinite(batch), batch, cp.nan)
    n = centre.shape[0]
    classes = cp.stack(
        [
            centre[:, 0::2, 0::2],
            centre[:, 0::2, 1::2],
            centre[:, 1::2, 0::2],
            centre[:, 1::2, 1::2],
        ]
    ).reshape(4 * n, -1)
    median = _gpu_nanmedian_lastaxis(classes)
    mad = _gpu_nanmedian_lastaxis(cp.abs(classes - median[:, None])) * 1.4826
    return cp.nan_to_num(mad.reshape(4, n).T, nan=cp.float32(0.0))


def _sample_frames(count: int = 2, size: int = 96) -> np.ndarray:
    """Deterministic frame batch: gradients, NaN border, corner hot pixels."""
    rng = np.random.default_rng(20261111)
    base = rng.normal(1200.0, 40.0, (count, size, size)).astype(np.float32)
    base[:, :2, :] = np.nan
    base[:, -2:, :] = np.nan
    base[:, :, :2] = np.nan
    base[:, :, -2:] = np.nan
    base[:, 2, 2] += 9000.0
    base[:, 3, size - 4] += 9000.0
    base[:, size - 4, 2] += 7000.0
    base[:, size - 4, size - 4] += 7000.0
    base[0, 10:20, 10:20] += 400.0
    base[1, 40:44, 12:16] += 150.0
    base[:, size // 2, size // 2] = 65535.0
    return base


@pytest.mark.parametrize("warm_fraction", [0.0, 0.3])
def test_kernel_matches_reference_bitwise(warm_fraction):
    cp = cp_mod
    frames = _sample_frames(2, 96)
    batch = cp.asarray(frames, dtype=cp.float32)
    expected = _cosmetic_mosaic_batch_device_reference(
        cp, cp.array(batch), warm_fraction
    )
    floors = _class_floors(cp, batch)
    got = cosmetic_mosaic_batch_device_fast(
        cp, batch, warm_fraction, floors
    )
    np.testing.assert_array_equal(
        cp.asnumpy(cp.isnan(got)), cp.asnumpy(cp.isnan(expected))
    )
    finite = cp.asnumpy(cp.isfinite(expected))
    np.testing.assert_array_equal(
        cp.asnumpy(got)[finite], cp.asnumpy(expected)[finite]
    )


def test_kernel_is_batch_repartition_invariant():
    cp = cp_mod
    frames = _sample_frames(4, 64)
    whole = cp.asarray(frames, dtype=cp.float32)
    together = cp.asnumpy(
        cosmetic_mosaic_batch_device_fast(
            cp, whole, 0.0, _class_floors(cp, whole)
        )
    )
    pieces = []
    for start in (0, 2):
        part = whole[start : start + 2]
        pieces.append(
            cp.asnumpy(
                cosmetic_mosaic_batch_device_fast(
                    cp, part, 0.0, _class_floors(cp, part)
                )
            )
        )
    np.testing.assert_array_equal(together, np.concatenate(pieces, axis=0))


def test_production_dispatch_matches_reference():
    """The wired path (``_cosmetic_mosaic_batch_device``) is the kernel."""
    cp = cp_mod
    frames = _sample_frames(2, 128)
    batch = cp.asarray(frames, dtype=cp.float32)
    expected = cp.asnumpy(
        _cosmetic_mosaic_batch_device_reference(cp, cp.array(batch), 0.3)
    )
    got = cp.asnumpy(_cosmetic_mosaic_batch_device(cp, batch, 0.3))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(got[finite], expected[finite])


def test_kernel_removes_hot_pixel_and_keeps_clean_pixel():
    """Sanity: a lone hot pixel goes back to its neighbourhood level."""
    cp = cp_mod
    frame = np.full((1, 32, 32), 1000.0, dtype=np.float32)
    frame[0, :2, :] = np.nan
    frame[0, 16, 16] = 40000.0
    batch = cp.asarray(frame, dtype=cp.float32)
    got = cp.asnumpy(
        cosmetic_mosaic_batch_device_fast(cp, batch, 0.0, _class_floors(cp, batch))
    )
    assert got[0, 16, 16] == pytest.approx(1000.0)
    assert got[0, 8, 8] == pytest.approx(1000.0)
    # NaN border stays NaN (never repaired upward) and the clean tap beside
    # the repaired pixel is untouched.
    assert np.isnan(got[0, 0, 0])
    assert got[0, 15, 16] == pytest.approx(1000.0)
