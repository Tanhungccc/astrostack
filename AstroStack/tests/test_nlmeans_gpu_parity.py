"""CPU/GPU parity and loud-fallback tests for GPU-accelerated nlmeans_denoise."""
from __future__ import annotations

import logging
import numpy as np
import pytest

from astrostack.postprocess import _try_nlmeans_gpu, nlmeans_denoise


def _noisy_frame(h: int = 512, w: int = 512, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 1200.0 + 300.0 * np.exp(-(((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (2 * 30.0 ** 2)))
    for cy, cx in ((96, 120), (180, 340), (390, 210), (410, 420)):
        base = base + 4000.0 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 2.2 ** 2)))
    rgb = np.stack([
        base + rng.normal(0.0, 25.0, (h, w)),
        base + rng.normal(0.0, 25.0, (h, w)),
        base + rng.normal(0.0, 25.0, (h, w)),
    ], axis=-1).astype(np.float32)
    rgb[:4, :4, :] = np.nan
    return rgb


def test_nlmeans_gpu_matches_cpu_reference():
    try:
        import cupy as cp
        if not cp.cuda.is_available():
            pytest.skip("CUDA device unavailable")
    except Exception:
        pytest.skip("CuPy CUDA unavailable")

    rgb = _noisy_frame(512, 512)
    gpu_out = nlmeans_denoise(rgb, protect_stars=False)

    # Compare directly against pure CPU skimage reference on smaller bypass view
    import astrostack.postprocess as pp
    orig_gpu = pp._try_nlmeans_gpu
    pp._try_nlmeans_gpu = lambda *a, **k: None
    try:
        cpu_out = nlmeans_denoise(rgb, protect_stars=False)
    finally:
        pp._try_nlmeans_gpu = orig_gpu

    assert np.isnan(gpu_out[:4, :4]).all(), "NaN state must be preserved"
    sl = (slice(16, -16), slice(16, -16))
    a = cpu_out[sl].ravel()
    b = gpu_out[sl].ravel()
    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr >= 0.9995
    med_rel = float(np.median(np.abs(a - b)) / max(float(np.median(a)), 1.0))
    assert med_rel < 5e-4

    # With protect_stars=True, star cores are protected equally by the mask.
    gpu_prot = nlmeans_denoise(rgb, protect_stars=True)
    assert np.isfinite(gpu_prot[4:, 4:]).all()


def test_nlmeans_gpu_skips_loudly_on_insufficient_vram(caplog, monkeypatch):
    try:
        import cupy as cp
        if not cp.cuda.is_available():
            pytest.skip("CUDA device unavailable")
    except Exception:
        pytest.skip("CuPy CUDA unavailable")

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (16 << 20, 8192 << 20))
    stack = np.ones((1, 512, 512), dtype=np.float32)
    with caplog.at_level(logging.WARNING, logger="astrostack.postprocess"):
        res = _try_nlmeans_gpu(
            stack,
            lambda p: (np.isfinite(p), p, 0.0, 1.0, 0.01),
            lambda c, p, v, l, s: c,
            patch_size=3,
            patch_distance=10,
        )
    assert res is None
    assert "NLM-GPU-SKIP" in caplog.text
