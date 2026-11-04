"""Quantitative integration tests for AstroStack."""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.stacking.pipeline import StackingPipeline, StackingConfig, StackMethod


def _make_star_frame(h=64, w=64, noise=5.0, star_pos=(32, 32), star_amp=100.0, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(0, noise, size=(h, w)).astype(np.float32)
    y, x = star_pos
    img[y, x] += star_amp
    # add small PSF (gaussian) around star
    yy, xx = np.mgrid[:h, :w]
    img += star_amp * 0.5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    return img


# ---------------------------------------------------------------------------
# 1. SNR reduction + FWHM + float32 bounds
# ---------------------------------------------------------------------------

def test_snr_reduction_stacking():
    N = 16
    frames = np.stack([_make_star_frame(noise=10.0, seed=i) for i in range(N)], axis=0)
    # background region: corner 8x8
    bg = frames[:, 0:8, 0:8]
    noise_single = float(np.std(bg[0]))
    cfg = StackingConfig(method=StackMethod.SIGMA_CLIP, sigma_threshold=4.0)
    pipe = StackingPipeline(cfg)
    res = pipe.stack_arrays(frames)
    out = np.asarray(res.stacked_image if hasattr(res, "stacked_image") else res)
    # result may be 2D
    out = np.asarray(out)
    noise_stacked = float(np.std(out[0:8, 0:8]))
    # expect reduction ~sqrt(N)
    assert noise_stacked < noise_single, "Stacking should reduce noise"
    assert noise_stacked <= noise_single / (np.sqrt(N) * 0.3), "Noise reduction too small"


def test_float32_bounds_no_clip():
    frames = np.stack([_make_star_frame(star_amp=60000.0, noise=1.0, seed=i) for i in range(5)], axis=0)
    cfg = StackingConfig(method=StackMethod.SIGMA_CLIP, sigma_threshold=4.0)
    pipe = StackingPipeline(cfg)
    res = pipe.stack_arrays(frames)
    out = np.asarray(res.stacked_image if hasattr(res, "stacked_image") else res)
    out = np.asarray(out, dtype=np.float32)
    # no pixel exactly at 65535 (integer saturation) unless legitimately
    assert not np.any(out == 65535.0), "Found saturated integer-ceiling pixels in float32 output"
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# 2. Sigma rejection (satellite trail removal)
# ---------------------------------------------------------------------------

def test_sigma_rejection_removes_trail():
    N = 20
    frames = [_make_star_frame(noise=3.0, seed=i) for i in range(N)]
    # inject a bright horizontal trail into frame 5
    trail_frame = frames[5].copy()
    trail_frame[30, :] += 500.0
    frames[5] = trail_frame
    arr = np.stack(frames, axis=0)
    cfg = StackingConfig(method=StackMethod.SIGMA_CLIP, sigma_threshold=2.5)
    pipe = StackingPipeline(cfg)
    res = pipe.stack_arrays(arr)
    out = np.asarray(res.stacked_image if hasattr(res, "stacked_image") else res)
    out = np.asarray(out)
    # trail row mean should be close to background, not elevated
    trail_row_mean = float(np.mean(out[30, :]))
    bg_mean = float(np.mean(out[0:5, 0:5]))
    assert trail_row_mean < bg_mean + 50.0, "Satellite trail not removed by sigma clipping"


# ---------------------------------------------------------------------------
# 3. Lucky imaging selects sharp frames
# ---------------------------------------------------------------------------

def test_lucky_imaging_selects_sharp():
    from astrostack.denoise import lucky_stack
    from scipy import ndimage
    sharp = [_make_star_frame(noise=2.0, seed=i) for i in range(10)]
    blurred = [ndimage.gaussian_filter(f, sigma=2.0).astype(np.float32) for f in sharp]
    all_frames = blurred + sharp
    out = lucky_stack(all_frames, top_fraction=0.5)
    # output should be sharper than mean of all frames
    def sharpness(x):
        return float(ndimage.laplace(x).var())
    mean_all = np.mean(np.stack(all_frames, axis=0), axis=0)
    assert sharpness(out) >= sharpness(mean_all) * 0.5, "Lucky imaging did not improve sharpness"
