"""AP-36: Gamut-Ceiling Wavelet HDR (AP-36a) + NAFNet Starless ONNX Runtime (AP-36b) Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator, separate_stars_nafnet
from astrostack.hdr_wavelet import (
    atrous_b3_decompose,
    gamut_ceiling_wavelet_hdr,
    should_engage_wavelet_hdr,
)


def test_ap36a_gamut_ceiling_wavelet_hdr_zero_oob_and_preserves_nan() -> None:
    rng = np.random.default_rng(36)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (xx - 64.0) ** 2 + (yy - 64.0) ** 2
    # Bright saturated pink/orange M42-like Trapezium core (>=1% core area) + dim background
    core = 0.96 * np.exp(-r2 / 340.0)
    outer = 0.08 * np.exp(-r2 / 1800.0)
    img = np.zeros((3, h, w), dtype=np.float32)
    img[0] = np.clip(0.03 + core * 1.0 + outer * 0.9 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[1] = np.clip(0.03 + core * 0.55 + outer * 0.45 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[2] = np.clip(0.04 + core * 0.72 + outer * 0.60 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[:, 0, 0] = np.nan

    # Verify à-trous B3 perfect reconstruction property
    details, residual = atrous_b3_decompose(img[0, 1:, 1:], n_scales=4)
    reconstructed = residual + np.sum(details, axis=0)
    np.testing.assert_allclose(reconstructed, img[0, 1:, 1:], atol=1e-5, rtol=1e-5)

    engage, _ = should_engage_wavelet_hdr(np.moveaxis(img, 0, -1))
    assert engage is True

    res = gamut_ceiling_wavelet_hdr(img, strength=0.8, auto_only=True)
    assert res.engaged is True
    assert res.image.shape == img.shape
    assert res.out_of_gamut_fraction == 0.0
    assert np.all(np.isnan(res.image[:, 0, 0]))
    fin = np.isfinite(res.image)
    assert float(np.min(res.image[fin])) >= 0.0
    assert float(np.max(res.image[fin])) <= 1.0

    # Flat / dim planetary nebula scene (e.g. NGC 7293 without saturated HDR core) must NOT auto-engage
    flat = np.full((64, 64, 3), 0.12, dtype=np.float32)
    res_skip = gamut_ceiling_wavelet_hdr(flat, auto_only=True)
    assert res_skip.engaged is False
    assert res_skip.reason == "hdr_not_needed"

    neb_dim = np.full((128, 128, 3), 0.04, dtype=np.float32)
    neb_dim[50:78, 50:78, 0] = 0.45
    neb_dim[54:74, 54:74, 1] = 0.30
    neb_dim[0:4, 0:4, :] = 0.90  # tiny bright stars (<0.001 area)
    res_neb = gamut_ceiling_wavelet_hdr(neb_dim, auto_only=True)
    assert res_neb.engaged is False

    # Open cluster of many disconnected bright stars (total core_frac >= 0.01, e.g. M45)
    # must NOT falsely engage Wavelet HDR because no single connected core reaches threshold.
    cluster = np.full((160, 160, 3), 0.04, dtype=np.float32)
    for y_s in range(16, 150, 22):
        for x_s in range(16, 150, 22):
            cluster[y_s - 2 : y_s + 3, x_s - 2 : x_s + 3, :] = 0.94
    res_cluster = gamut_ceiling_wavelet_hdr(cluster, auto_only=True)
    assert res_cluster.engaged is False


def test_ap36b_nafnet_starless_toggle_and_cuda_cpu_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(360)
    rgb = rng.uniform(0.05, 0.35, size=(3, 96, 112)).astype(np.float32)
    rgb[:, 0, 0] = np.nan

    # Disabled toggle is a zero-cost pass-through
    off_res = separate_stars_nafnet(rgb, enabled=False)
    assert off_res.used is False
    assert off_res.reason == "disabled"
    np.testing.assert_allclose(off_res.starless, rgb, equal_nan=True)

    # Export a tiny deterministic Conv2d ONNX graph sharing runtime with Alcyone v10
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    class TinyStarlessNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
            with torch.no_grad():
                self.conv.weight.zero_()
                for c in range(3):
                    self.conv.weight[c, c] = 1.0 / 9.0

        def forward(self, x):
            return self.conv(x)

    onnx_path = tmp_path / "nafnet_starless_tiny.onnx"
    dummy = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    torch.onnx.export(
        TinyStarlessNet().eval(),
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )

    cpu_sep = NAFNetStarlessSeparator(onnx_path, use_gpu=False)
    res_cpu = cpu_sep.separate_tiled(rgb, tile=64, overlap=16)
    assert res_cpu.used is True
    assert np.all(np.isnan(res_cpu.starless[:, 0, 0]))
    assert np.all(np.isnan(res_cpu.stars[:, 0, 0]))
    fin = np.isfinite(rgb)
    np.testing.assert_allclose(res_cpu.starless[fin] + res_cpu.stars[fin], rgb[fin], atol=1e-5)

    if "CUDAExecutionProvider" in ort.get_available_providers():
        res_gpu = separate_stars_nafnet(rgb, enabled=True, model_path=onnx_path, use_gpu=True)
        assert res_gpu.device == "cuda"
        np.testing.assert_allclose(res_gpu.starless[fin], res_cpu.starless[fin], atol=5e-3, rtol=2e-2)
