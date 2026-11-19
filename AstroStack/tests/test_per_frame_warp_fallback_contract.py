"""Card 75 s3: the per-frame warp fallback must BE the canonical contract.

The loud host fallback of `_warp_tile_rgb_keys` used to be a plain
`cv2.remap(INTER_CUBIC)` — a third warp implementation outside the
pinned 1e-5 contract (measured vs the device route: every pixel differs,
median 1.9 ADU, max 1259.9 ADU at star cores) and it zero-filled
out-of-bounds where the kernel produces NaN.  It now routes through
`_cpu_keys_warp_batch` (the exact `_host_cv2_reference` chain the parity
tests pin).  These tests run on CPU (the fallback's own territory).
"""
from __future__ import annotations

import numpy as np

from astrostack.fits_stack import (
    _cpu_keys_warp_batch,
    _warp_tile_rgb_keys,
)


class _HostOnlyBackend:
    """Forces `_warp_tile_rgb_keys` down the loud host fallback."""

    _cp = None


def _scene(h=64, w=80):
    rng = np.random.default_rng(23)
    img = (3000.0 + rng.normal(0.0, 20.0, (h, w, 3))).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for (cy, cx, amp) in ((20.0, 30.0, 20000.0), (40.0, 55.0, 15000.0)):
        for c in range(3):
            img[..., c] += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
    img[10:13, 10:13] = np.nan   # a hole the two-remap must handle
    return img


def _affine(dx=1.7, dy=-0.9, theta=0.01):
    c, s = np.cos(theta), np.sin(theta)
    # source_map maps output -> source: [a b tx; d e ty]
    return np.array([[c, -s, dx], [s, c, dy]], dtype=np.float32)


def test_fallback_is_the_canonical_two_remap_chain():
    src = _scene()
    sm = _affine()
    out_h, out_w = 60, 76
    got = _warp_tile_rgb_keys(
        _HostOnlyBackend(), src, sm,
        np.zeros((out_h, out_w), np.float32),   # maps only size the output
        np.zeros((out_h, out_w), np.float32),
        x_start=2, y_start=2, off_x=0, off_y=0,
    )
    acoeffs = np.zeros((1, 8), dtype=np.float32)
    acoeffs[0, :6] = sm.reshape(6)
    want = _cpu_keys_warp_batch(
        np.ascontiguousarray(src[None]), acoeffs,
        out_shape=(out_h, out_w), x_start=2, y_start=2, off_x=0, off_y=0,
        clamp_bounds=None,
    )[0]
    assert np.array_equal(got, want, equal_nan=True), (
        "the per-frame fallback must be the canonical chain, bit-exact")


def test_fallback_out_of_bounds_is_nan_like_the_kernel():
    src = _scene()
    sm = _affine(dx=-20.0, dy=-20.0)   # bottom-right stays in, top-left goes out
    out = _warp_tile_rgb_keys(
        _HostOnlyBackend(), src, sm,
        np.zeros((32, 32), np.float32), np.zeros((32, 32), np.float32),
        x_start=0, y_start=0, off_x=0, off_y=0,
    )
    # the old cv2.remap fallback zero-filled these; the kernel contract is NaN
    assert np.isnan(out[0, 0]).all(), "out-of-bounds must be NaN, not 0"
    assert np.isnan(out[5, 5]).all()
    assert np.isfinite(out[-5, -5]).all(), "the in-bounds part must survive"  # (26,26) is clean sky


def test_fallback_handles_nan_holes_by_weighted_remap():
    src = _scene()
    sm = _affine()
    out = _warp_tile_rgb_keys(
        _HostOnlyBackend(), src, sm,
        np.zeros((60, 76), np.float32), np.zeros((60, 76), np.float32),
        x_start=2, y_start=2, off_x=0, off_y=0,
    )
    # finite sky survives the NaN hole (weighted two-remap), no zeros invented
    assert np.nanmin(out[np.isfinite(out)]) > 1000.0
