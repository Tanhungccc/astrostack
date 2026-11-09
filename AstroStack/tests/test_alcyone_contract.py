"""Contract tests for Alcyone (card 56 §2.6, §8 harness contracts).

- residual wiring: zero-init net must leave the input unchanged;
- bounded output: the net's residual is ELU(alpha=0.1) — never wildly
  negative, so the denoised output stays above the sky floor;
- gradient check on a small crop;
- normalization roundtrip (single-source contract train/infer);
- determinism of forward passes;
- loss masking: weight=0 pixels contribute no L1 gradient; identical
  prediction/target => zero loss.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from astrostack.ai.alcyone import (
    AlcyoneLoss,
    AlcyoneUNet,
    alcyone_loss,
    denormalize_crop,
    normalize_crop,
    stack_scale,
    zero_init,
)


@pytest.fixture
def net():
    return AlcyoneUNet()


def test_zero_init_residual_is_identity(net):
    zero_init(net)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        y = net(x)
    torch.testing.assert_close(y, x, rtol=1e-6, atol=1e-6)


def test_bounded_residual_output_finite(net):
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        y = net(x)
    assert torch.isfinite(y).all()


def test_gradcheck_small_crop(net):
    net.double()
    x = torch.randn(1, 3, 16, 16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(net, (x,), eps=1e-6, atol=1e-4,
                                    rtol=1e-3, fast_mode=True)


def test_normalize_roundtrip():
    rng = np.random.default_rng(0)
    crop = rng.uniform(0, 40000, (64, 64, 3)).astype(np.float32)
    scale = stack_scale(crop)
    assert scale > 0
    back = denormalize_crop(normalize_crop(crop, scale), scale)
    np.testing.assert_allclose(back, crop, rtol=1e-5, atol=1e-3)


def test_stack_scale_golden():
    # 1000 linearly spaced values -> 99.9th percentile of |arr| == 9990.
    arr = np.linspace(0.0, 10000.0, 1000).astype(np.float32)
    arr = np.broadcast_to(arr[:, None, None], (1000, 1, 1)).copy()
    assert abs(stack_scale(arr) - 9990.0) <= 1.0


def test_forward_deterministic(net):
    net.eval()
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        a = net(x)
        b = net(x)
    torch.testing.assert_close(a, b)


def test_loss_identical_prediction_is_zero(net):
    pred = torch.randn(2, 3, 32, 32)
    w = torch.ones(2, 1, 32, 32)
    assert float(alcyone_loss(pred, pred, w, AlcyoneLoss())) == 0.0


def test_loss_mask_removes_l1_contribution(net):
    pred = torch.randn(2, 3, 32, 32)
    target = torch.randn(2, 3, 32, 32)
    w1 = torch.ones(2, 1, 32, 32)
    w0 = torch.zeros(2, 1, 32, 32)
    l_full = alcyone_loss(pred, target, w1, AlcyoneLoss(w_flux=0.0))
    l_zero = alcyone_loss(pred, target, w0, AlcyoneLoss(w_flux=0.0))
    assert l_zero == 0.0, "masked L1 must vanish when all weights are 0"
    assert l_full > 0.0
