"""Card 164: the device fold must equal the host normalisation, forever.

The device-combine path SKIPPED the global normalisation entirely (a +3 %
production bug found by the aperture-flux discriminator, card 163d).  This
pins the shared affine against the host formula with deliberately unequal
per-channel coefficients, and pins the cv2-vs-Keys question that the same
investigation raised (the card-39 contract's reference is the float32 Keys
kernel, not cv2's tabulated INTER_CUBIC).
"""
from __future__ import annotations

import numpy as np

from astrostack.fits_stack import (
    _apply_frame_normalization,
    normalization_affine,
)


def test_normalization_affine_matches_the_host_combiner_per_channel():
    """scale = 1.15, offset = 50.0, DIFFERENT per channel (user's spec)."""
    rng = np.random.default_rng(7)
    frames = rng.normal(900.0, 30.0, size=(4, 8, 8, 3)).astype(np.float32)
    locations = np.array([[900.0, 910.0, 920.0],
                          [880.0, 905.0, 930.0],
                          [905.0, 895.0, 915.0],
                          [895.0, 920.0, 925.0]])
    scales = np.array([[10.0, 11.0, 12.0],
                       [11.5, 10.5, 13.0],     # -> ratio 1.15-ish per channel
                       [9.5, 12.0, 11.0],
                       [10.5, 10.0, 12.5]])
    for mode in ("add", "mul", "addscale", "mulscale", "addscale-rgb"):
        # the host mutates its tiles in place -- hand it copies
        host = np.stack(
            list(_apply_frame_normalization(
                (f.copy() for f in frames), locations, scales, mode)))
        s, t = normalization_affine(locations, scales, mode)
        dev = frames * s[:, None, None, :] + t[:, None, None, :]
        assert np.allclose(dev, host, rtol=0, atol=1e-4), (
            f"device fold != host combiner for {mode}: "
            f"max|Δ| = {np.abs(dev - host).max()}")


def test_normalization_affine_scalar_1d_broadcasts_over_rgb_batch():
    """1-D (N,) locations/scales must broadcast over (N, H, W, 3) batches."""
    rng = np.random.default_rng(11)
    frames = rng.normal(900.0, 30.0, size=(4, 8, 8, 3)).astype(np.float32)
    locations = np.array([900.0, 880.0, 905.0, 895.0])
    scales = np.array([10.0, 11.5, 9.5, 10.5])
    for mode in ("add", "mul", "addscale", "mulscale"):
        host = np.stack(
            list(_apply_frame_normalization(
                (f.copy() for f in frames), locations, scales, mode)))
        s, t = normalization_affine(locations, scales, mode)
        assert s.ndim == 1 and t.ndim == 1
        dev = frames * s[:, None, None, None] + t[:, None, None, None]
        assert np.allclose(dev, host, rtol=0, atol=1e-4)


def test_warp_tile_rgb_keys_honors_frame_dither():
    """Card 165 anomaly: per-frame CPU warp must apply frame_dither identically."""
    from astrostack.backends import CpuBackend
    from astrostack.fits_stack import _cpu_keys_warp_batch, _warp_tile_rgb_keys

    rng = np.random.default_rng(23)
    rgb = rng.uniform(500.0, 20000.0, size=(32, 32, 3)).astype(np.float32)
    sm = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    dither = (-1.125, -1.125)
    clamp = (np.float32(0.0), np.float32(31.0), np.float32(0.0), np.float32(31.0))
    got = _warp_tile_rgb_keys(
        CpuBackend(),
        rgb,
        sm,
        xx + dither[0],
        yy + dither[1],
        x_start=0,
        y_start=0,
        off_x=0,
        off_y=0,
        frame_dither=dither,
        clamp_bounds=clamp,
    )
    acoeffs = np.array([[1, 0, 0, 0, 1, 0, dither[0], dither[1]]], dtype=np.float32)
    expected = _cpu_keys_warp_batch(
        rgb[None, ...],
        acoeffs,
        out_shape=(32, 32),
        x_start=0,
        y_start=0,
        off_x=0,
        off_y=0,
        clamp_bounds=clamp,
    )[0]
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5, equal_nan=True)


def test_sigma_clip_warp_buffer_cap_is_768_mib():
    """Card 167: sigma-clip warp_buffer cap stays <= 768 MiB for 8 GB GPU headroom."""
    from pathlib import Path
    import astrostack.fits_stack as fs

    src = Path(fs.__file__).read_text(encoding="utf-8")
    assert "768 * 1024 * 1024" in src
    assert "1_536 * 1024 * 1024" not in src


def test_keys_float32_reference_vs_cv2_inter_cubic_on_a_gaussian_star():
    """The card-39 contract's reference is the float32 Keys kernel.

    cv2.INTER_CUBIC quantises the sub-pixel position to 1/32 px; on a
    FWHM = 3.5 px star shifted by (0.5, 0.5) the difference is small but
    NONZERO, which is why the contract is written against Keys-float32.
    """
    import cv2

    from astrostack.gpu.warp_kernels import _keys_cubic_taps

    yy, xx = np.mgrid[0:24, 0:24]
    star = np.exp(-(((xx - 12.0) ** 2 + (yy - 12.0) ** 2)
                    / (2 * 1.4865 ** 2))).astype(np.float32)
    dx = dy = 0.5
    taps_x = _keys_cubic_taps(dx)
    taps_y = _keys_cubic_taps(dy)
    ref = np.zeros_like(star)
    for j, wy in enumerate(taps_y):
        for i, wx in enumerate(taps_x):
            ref += wx * wy * np.roll(np.roll(star, 1 - j, axis=0), 1 - i, axis=1)
    cv = cv2.remap(star, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                   interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    diff = float(np.abs(cv[8:16, 8:16] - ref[8:16, 8:16]).max())
    assert diff < 0.02 * float(ref.max()), (
        f"cv2 vs Keys-float32 differ by {diff:.4f} on the star core "
        "(beyond the tabulation tolerance)")
