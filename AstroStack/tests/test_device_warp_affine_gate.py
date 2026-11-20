"""Card 86 — the device warp gate for affine registration models.

The NVRTC warp kernel (`fused_warp_rgb`) consumes backward-affine rows
``[a0..a5, fdx, fdy]`` — matrix-generic — yet the tiled engine's device
warp gate required `registration_model == "translation"` while the
product default is the STAR model (card 52/66).  The gate is relaxed to
any affine-producing model, guarded by what the kernel genuinely needs:
every job must carry a finite 2x3 output->source map.

Pinned here (CPU-runnable, S23):
- `_all_source_maps_usable` accepts good translation-style and
  star-style maps and refuses None / wrong-shape / non-finite maps;
- the acoeffs row convention: `source_map.reshape(6)` is row-major
  ``[m00, m01, m02, m10, m11, m12]`` — the exact backward-affine the CPU
  canonical map applies (`resample_registered_rgb` map_x/map_y), so the
  device row and the host map are the same transform by construction.
"""
from __future__ import annotations

import numpy as np

import astrostack.fits_stack as fs
from astrostack.registration.pipeline import correction_matrix_to_source_map


class _Est:
    def __init__(self, source_map):
        self.source_map = source_map


def _jobs(maps):
    return [(_NonePath(), _Est(m), "GRBG") for m in maps]


class _NonePath:
    def __repr__(self):
        return "<path>"


GOOD_TRANSLATION = ((1.0, 0.0, -3.5), (0.0, 1.0, 12.25))
GOOD_AFFINE = ((0.9998, -0.0175, 4.0), (0.0175, 0.9998, -7.5))


def test_all_source_maps_usable_accepts_translation_and_affine():
    assert fs._all_source_maps_usable(_jobs([GOOD_TRANSLATION, GOOD_AFFINE]))
    assert fs._all_source_maps_usable(_jobs([np.array(GOOD_AFFINE)]))


def test_all_source_maps_usable_refuses_missing_or_broken_maps():
    assert not fs._all_source_maps_usable(_jobs([GOOD_TRANSLATION, None]))
    assert not fs._all_source_maps_usable(_jobs([np.zeros((3, 3))]))
    bad = ((1.0, 0.0, np.nan), (0.0, 1.0, 0.0))
    assert not fs._all_source_maps_usable(_jobs([bad]))
    inf = ((1.0, 0.0, np.inf), (0.0, 1.0, 0.0))
    assert not fs._all_source_maps_usable(_jobs([inf]))


def test_acoeffs_row_convention_is_the_cpu_map():
    """`source_map.reshape(6)` must reproduce the host map transform.

    The CPU canonical warp samples source at
    ``map_x = m00*x + m01*y + m02`` (global output coords, minus origin
    applied afterwards on both routes).  The device kernel interprets the
    row [a0..a5] the same way — pinned here as the reshape contract so a
    transposed or column-major change cannot slip through.
    """
    # a star-style correction matrix -> the sampling map the estimates carry
    correction = np.array(
        [[0.9998, -0.0175, 3.25], [0.0175, 0.9998, -6.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    source_map = np.asarray(
        correction_matrix_to_source_map(correction, scale=1.0), dtype=np.float64
    )
    row = source_map.astype(np.float32).reshape(6)
    a0, a1, a2, a3, a4, a5 = (float(v) for v in row)

    rng = np.random.default_rng(11)
    # small coordinates: this test pins the ROW CONVENTION, not float32
    # precision (the kernel and the host both compute in fp32; at 500-px
    # magnitudes the two roundings legitimately differ by ~1e-5).
    xs = rng.uniform(0, 50, 64)
    ys = rng.uniform(0, 30, 64)
    # host-map semantics
    map_x = source_map[0, 0] * xs + source_map[0, 1] * ys + source_map[0, 2]
    map_y = source_map[1, 0] * xs + source_map[1, 1] * ys + source_map[1, 2]
    # device-row semantics
    dev_x = a0 * xs + a1 * ys + a2
    dev_y = a3 * xs + a4 * ys + a5
    assert np.allclose(dev_x, map_x, rtol=0, atol=1e-5)
    assert np.allclose(dev_y, map_y, rtol=0, atol=1e-5)


def test_fused_source_bounds_covers_taps_halo_and_dither():
    """Card 88 (S27-remainder): the band/fused source window must cover
    every sample's taps (2) + the virtual-dither margin (<=1.125 px) + the
    cosmetic median support (_COSMETIC_HALO) — the same policy as
    `_prepare_aligned_tile`.  The old 2/3-only pad made the cosmetic repair
    depend on band geometry (46.7k px of 24.9M between tile_mb 64 and 16).
    """
    import math

    maps = [
        np.array([[1.0, 0.0, -3.5], [0.0, 1.0, 12.25]]),
        np.array([[0.9998, -0.0175, 4.0], [0.0175, 0.9998, -7.5]]),
    ]
    shape = (1000, 1000)
    x0, x1, y0, y1 = fs._fused_source_bounds(maps, 100, 200, 300, 400, shape)

    corners = np.array(
        [[100, 300, 1], [199, 300, 1], [100, 399, 1], [199, 399, 1]],
        dtype=np.float64,
    )
    src = np.concatenate([corners @ m.T for m in maps])
    need_lo_x = math.floor(src[:, 0].min() - 1.125) - 2 - fs._COSMETIC_HALO
    need_hi_x = math.ceil(src[:, 0].max() + 1.125) + 2 + fs._COSMETIC_HALO
    need_lo_y = math.floor(src[:, 1].min() - 1.125) - 2 - fs._COSMETIC_HALO
    need_hi_y = math.ceil(src[:, 1].max() + 1.125) + 2 + fs._COSMETIC_HALO
    assert x0 <= need_lo_x, (x0, need_lo_x)
    assert x1 >= need_hi_x, (x1, need_hi_x)
    assert y0 <= need_lo_y, (y0, need_lo_y)
    assert y1 >= need_hi_y, (y1, need_hi_y)
    # even snapping (CFA class rows) is preserved
    assert x0 % 2 == 0 and y0 % 2 == 0
