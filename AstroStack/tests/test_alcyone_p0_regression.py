"""Regression tests for the two P0 Alcyone bugs found on 2026-11-09.

Bug A (augmentation): ``_batch_from_crops`` flipped the image but not the
weight map, so masked anomaly pixels entered the loss and clean pixels were
dropped, on ~50% of crops.

Bug B (normalisation): training standardises with ``(x - median) / sigma``
while the shipping path (``OnnxDenoiser.denoise_tiled``) divided by the N2V
``scale`` (99.9th percentile) without subtracting the sky.  Measured on a real
master: -154.4 ADU of bias and a x5 increase in high-frequency noise.

Both tests are cheap and CPU-only.  They are written to FAIL on the pre-patch
code and PASS after ``patches/0001-alcyone-p0.patch`` is applied.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts" / "train_alcyone.py"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_alcyone_under_test", TRAINER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Crop:
    """Minimal stand-in for astrostack.ai.synth_noise.SynthCrop."""

    def __init__(self, crop: int = 16) -> None:
        noisy = np.full((crop, crop, 3), 100.0, np.float32)
        clean = noisy.copy()
        weight = np.ones((crop, crop, 3), np.float32)
        # a cosmic ray at the top-left 2x2, masked out in the weight map
        noisy[0:2, 0:2] += 3000.0
        clean[0:2, 0:2] += 3000.0
        weight[0:2, 0:2] = 0.0
        self.noisy, self.clean, self.weight = noisy, clean, weight
        self.meta: dict = {}
        self.scale = 1.0


@pytest.mark.parametrize("rot_k", [0, 1, 2, 3])
def test_weight_mask_follows_every_augmentation(monkeypatch, rot_k):
    """No anomaly pixel may survive into the loss after rot90 + flip."""
    trainer = _load_trainer()
    crop = 16

    monkeypatch.setattr(np.random, "randint", lambda *a, **k: rot_k)
    monkeypatch.setattr(np.random, "rand", lambda *a, **k: 0.1)  # force flip

    x, _y, w = trainer._batch_from_crops([_Crop(crop)], crop, 1.0, "cpu", sigma=2.8)
    image = x[0, 0].numpy()
    weight = w[0, 0].numpy()

    anomaly = np.argwhere(image > 100.0)          # where the cosmic ray landed
    assert anomaly.size > 0, "fixture lost its anomaly"
    leaked = [tuple(p) for p in anomaly if weight[p[0], p[1]] != 0.0]
    assert not leaked, f"anomaly pixels leaked into the loss: {leaked}"


def test_denoise_tiled_uses_the_training_normalisation(tmp_path):
    """Production inference must not bias the image or amplify its noise."""
    model = Path("D:/tapcode/astro_models/run_s1/alcyone.onnx")
    if not model.exists():
        pytest.skip("no exported Alcyone model on this machine")

    from astrostack.ai.onnx_denoise import OnnxDenoiser

    rng = np.random.default_rng(0)
    sigma = 3.0
    sky = 1200.0
    patch = np.full((128, 128, 3), sky, np.float32)
    patch += rng.normal(0.0, sigma, patch.shape).astype(np.float32)
    patch[60:64, 60:64] += 400.0                  # a bright core

    dn = OnnxDenoiser(str(model), use_gpu=False)
    out = dn.denoise_tiled(patch, tile=128, overlap=0, sigma=sigma)
    out_legacy = dn.denoise_tiled(patch, tile=128, overlap=0, scale=2769.47)

    def hp(a):
        from scipy import ndimage
        r = a[..., 0] - ndimage.median_filter(a[..., 0], 5)
        return float(1.4826 * np.median(np.abs(r - np.median(r))))

    bias = float(np.median((out - patch)[..., 0]))
    assert abs(bias) < 0.5, f"sigma contract biases the image by {bias:.2f} ADU"
    assert hp(out) <= 1.05 * hp(patch), "denoiser amplified high-frequency noise"

    # The legacy divisor must stay visibly wrong — this is the regression the
    # patch removes from the shipping path.
    legacy_bias = float(np.median((out_legacy - patch)[..., 0]))
    assert abs(legacy_bias) > 10.0, (
        "expected the legacy 'scale' path to bias the image; if it no longer "
        "does, this test's premise changed and must be reviewed"
    )
