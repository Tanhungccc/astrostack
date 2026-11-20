"""Card 88 — canonical sample-position decomposition (the S27-remainder fix).

The device warp kernel used to fold the source-tile origin into the fp32
sample position (`fl32(g - off)`) and decompose floor/frac AFTERWARDS —
the rounding depended on the window origin, so taps and weights moved
with the tile geometry (measured: 46.7k px of 24.9 M between `tile_mb` 64
and 16 on the star path, max 48.6 ADU).  The kernel now decomposes the
GLOBAL position (identical for every geometry) and subtracts the origin
from the INTEGER part in exact integer math.

`fused_warp_rgb_reference` is the CPU twin of that pipeline (S23: a
device-twin contract that gates production output needs a CPU-runnable
pin).  What is pinned here:

- the twin is tile-geometry invariant EXACTLY (max |Δ| = 0): the same
  global output pixel samples the same taps with the same weights for
  any window-origin pair;
- the tap semantics match the frozen golden taps (KEYS_GOLDEN_TAPS) on a
  half-pixel ramp;
- where the old contract was measured (translations, off=0 — the domain
  of `tests/test_fused_warp_parity.py`), the twin agrees with the legacy
  cv2 chain within rel <= 1e-5.
"""
from __future__ import annotations

import numpy as np

from astrostack.gpu.warp_kernels import (
    KEYS_GOLDEN_TAPS,
    fused_warp_rgb_reference,
)


def _mosaic(h=96, w=96, seed=5):
    rng = np.random.default_rng(seed)
    img = (1000.0 + rng.normal(0.0, 30.0, (h, w, 3))).astype(np.float32)
    # a little structure so interpolation is non-trivial
    yy, xx = np.mgrid[0:h, 0:w]
    img += (60.0 * np.sin(xx / 7.0) + 40.0 * np.cos(yy / 5.0))[:, :, None]
    return img


def test_twin_is_tile_geometry_invariant_exactly():
    """The same global pixels, two window origins -> max |Δ| = 0 (S27)."""
    mosaic = _mosaic()
    # star-like backward affine (small rotation + translation)
    rows = np.array(
        [[0.9998, -0.0175, 1.25, 0.0175, 0.9998, -2.5, 0.0, 0.0]],
        dtype=np.float32,
    )
    out_shape = (32, 32)
    # window A: origin (10, 12); window B: origin (0, 0)
    src_a = mosaic[12:12 + 72, 10:10 + 72]
    src_b = mosaic[0:72, 0:72]
    got_a = fused_warp_rgb_reference(
        src_a[None], rows, out_shape=out_shape,
        x_start=16, y_start=16, off_x=10.0, off_y=12.0,
    )
    got_b = fused_warp_rgb_reference(
        src_b[None], rows, out_shape=out_shape,
        x_start=16, y_start=16, off_x=0.0, off_y=0.0,
    )
    assert np.array_equal(got_a, got_b, equal_nan=True), (
        "canonical decomposition must be tile-geometry invariant exactly"
    )


def test_twin_identity_integer_positions_return_source_exactly():
    mosaic = _mosaic(h=48, w=48)
    rows = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], np.float32)
    got = fused_warp_rgb_reference(
        mosaic[None], rows, out_shape=(24, 24),
        x_start=4, y_start=4, off_x=0.0, off_y=0.0,
    )
    np.testing.assert_array_equal(got[0], mosaic[4:28, 4:28])


def test_twin_half_pixel_ramp_matches_golden_taps():
    """A pure x-shift of 0.5 px must apply KEYS_GOLDEN_TAPS[0.5]."""
    h, w = 32, 32
    ramp = np.tile(
        (np.arange(w, dtype=np.float32) * 10.0)[None, :, None], (h, 1, 3)
    )
    rows = np.array([[1.0, 0.0, -0.5, 0.0, 1.0, 0.0, 0.0, 0.0]], np.float32)
    got = fused_warp_rgb_reference(
        ramp[None], rows, out_shape=(1, 16),
        x_start=8, y_start=8, off_x=0.0, off_y=0.0,
    )
    w0, w1, w2, w3 = KEYS_GOLDEN_TAPS[0.50]
    for i in range(16):
        x = 8 + i
        # position x - 0.5 -> floor = x-1 -> taps x-2..x+1 with
        # (W(1+t), W(t), W(1-t), W(2-t)) at t = 0.5
        expected = (
            w0 * (x - 2) * 10.0 + w1 * (x - 1) * 10.0
            + w2 * x * 10.0 + w3 * (x + 1) * 10.0
        )
        np.testing.assert_allclose(
            got[0, 0, i, 0], expected, rtol=0, atol=1e-3,
            err_msg=f"tap semantics at x={x}",
        )


def test_twin_matches_legacy_cv2_chain_where_the_old_contract_was_measured():
    """Translations with off=0: the domain of the card-39 parity tests —
    there the canonical pipeline must agree with the cv2 chain within the
    established rel <= 1e-5 (the kernel change is a no-op there)."""
    import cv2

    mosaic = _mosaic(h=64, w=64)
    dx, dy = 0.37, 0.5
    rows = np.array([[1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0]], np.float32)
    got = fused_warp_rgb_reference(
        mosaic[None], rows, out_shape=(32, 32),
        x_start=16, y_start=16, off_x=0.0, off_y=0.0,
    )[0]
    # legacy chain: float32 local maps + cv2 INTER_CUBIC + finite-mask den
    output_x, output_y = np.meshgrid(
        np.arange(16, 48, dtype=np.float32),
        np.arange(16, 48, dtype=np.float32),
    )
    map_x = (output_x + np.float32(dx)).astype(np.float32)
    map_y = (output_y + np.float32(dy)).astype(np.float32)
    finite = np.isfinite(mosaic)
    num = cv2.remap(
        np.where(finite, mosaic, 0.0), map_x, map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    den = cv2.remap(
        finite.astype(np.float32), map_x, map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    ref = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    both = np.isfinite(got) & np.isfinite(ref)
    rel = np.abs(got[both] - ref[both]) / np.maximum(np.abs(ref[both]), 1e-9)
    assert float(rel.max()) <= 1e-5, f"twin vs cv2: rel={rel.max()}"