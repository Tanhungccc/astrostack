"""Luma-only N2V mode: chroma differences must pass through EXACTLY.

The MSE-trained net collapses chroma at low SNR; denoise_tiled(mode="luma")
denoises the luminance plane and adds the raw chroma back, so pairwise
channel differences (R-G, R-B) are preserved by construction regardless of
what the net does to luma.  Tested with an identity stub session — no real
ONNX model needed.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.ai.onnx_denoise import OnnxDenoiser


class _IdentitySession:
    """Stub ONNX session: returns its input unchanged."""

    input_name = "input"
    output_name = "output"

    def run(self, output_names, feeds):
        return [feeds[self.input_name].copy()]


@pytest.fixture
def identity_denoiser():
    d = object.__new__(OnnxDenoiser)
    d.session = _IdentitySession()
    d.input_name = "input"
    d.output_name = "output"
    d.model_path = "<stub>"
    return d


class TestLumaMode:
    def test_luma_preserves_channel_differences(self, identity_denoiser):
        rng = np.random.default_rng(0)
        arr = rng.normal(100, 20, (40, 48, 3)).astype(np.float32)
        out = identity_denoiser.denoise_tiled(
            arr, tile=16, overlap=4, mode="luma", chroma_sigma=0.0,
            chroma_subsample=0,  # raw chroma passthrough -> exact differences
        )
        for a, b in ((0, 1), (0, 2)):
            np.testing.assert_allclose(
                out[..., a] - out[..., b], arr[..., a] - arr[..., b], atol=1e-3
            )

    def test_luma_with_scale_roundtrips(self, identity_denoiser):
        rng = np.random.default_rng(1)
        arr = rng.normal(0.5, 0.1, (40, 48, 3)).astype(np.float32)
        out = identity_denoiser.denoise_tiled(
            arr, tile=16, overlap=4, scale=7.0, mode="luma", chroma_sigma=0.0,
            chroma_subsample=0,
        )
        np.testing.assert_allclose(out, arr, atol=1e-3)

    def test_chroma_subsample_smooths_speckle(self, identity_denoiser):
        rng = np.random.default_rng(4)
        arr = rng.normal(0.5, 0.05, (64, 64, 3)).astype(np.float32)
        raw = self._mad(arr[..., 0] - arr[..., 1])
        out = identity_denoiser.denoise_tiled(
            arr, tile=64, overlap=0, mode="luma", chroma_subsample=4,
            chroma_sigma=0.0,
        )
        assert self._mad(out[..., 0] - out[..., 1]) < 0.6 * raw

    def test_rgb_mode_identity_with_identity_session(self, identity_denoiser):
        rng = np.random.default_rng(2)
        arr = rng.normal(0.5, 0.1, (40, 48, 3)).astype(np.float32)
        out = identity_denoiser.denoise_tiled(arr, tile=16, overlap=4)
        np.testing.assert_allclose(out, arr, atol=1e-4)

    @staticmethod
    def _mad(x):
        x = x - np.median(x)
        return 1.4826 * float(np.median(np.abs(x)))

    def test_chroma_sigma_smooths_chroma_only(self, identity_denoiser):
        rng = np.random.default_rng(3)
        arr = rng.normal(0.5, 0.1, (40, 48, 3)).astype(np.float32)
        out = identity_denoiser.denoise_tiled(
            arr, tile=16, overlap=4, mode="luma", chroma_sigma=2.0
        )
        # wavelet shrinkage kills the BULK chroma fluctuation (MAD) while
        # >k-sigma excursions survive by design — compare MAD, not std
        assert self._mad(out[..., 0] - out[..., 1]) < self._mad(
            arr[..., 0] - arr[..., 1]
        )
