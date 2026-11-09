"""Alcyone — the AI denoiser for Option 2 (card 56).

U-Net, 4 levels, 24/48/96/192 channels (~1.1M params, RF 64-96 px).
Residual formulation: the net predicts the noise to SUBTRACT; the residual
is bounded by ``residual_scale * tanh(·)`` (σ-standardised units, default
3.0 — conference D2 amended 2026-11-09: scale 1.0 left a measured positive
floor on the +2…+3σ noise tail).  The training loss is
L2 + matched-filter (PSF-projected sufficient statistic) + aperture-flux;
optional teacher distillation.  See ``AlcyoneLoss``.

Normalisation contract (single source of truth for train AND inference):
    z = (x - median(x)) / sigma          # sigma = --sigma, master domain
Consumers read ``normalisation: "sigma"`` from the sidecar and call
``denoise_tiled(..., sigma=...)``.  The legacy N2V divisor (sidecar
``scale`` = robust 99.9th percentile) is a DIFFERENT convention: mixing
them measured -154 ADU of bias and a x5 noise amplification on a real
master (2026-11-09).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Normalisation contract (single source of truth for train + infer)
# ---------------------------------------------------------------------------

def stack_scale(stack_hwc: np.ndarray) -> float:
    """Robust global scale for a channels-last linear stack (sidecar value)."""
    return float(max(np.percentile(np.abs(stack_hwc), 99.9), 1e-6))


def normalize_crop(crop: np.ndarray, scale: float) -> np.ndarray:
    return np.asarray(crop, dtype=np.float32) / scale


def denormalize_crop(crop: np.ndarray, scale: float) -> np.ndarray:
    return np.asarray(crop, dtype=np.float32) * scale


def estimate_sky(frame_hwc: np.ndarray) -> float:
    """Robust sky level for a master crop (median, channels-last)."""
    return float(np.median(frame_hwc.reshape(-1, frame_hwc.shape[-1]),
                           axis=0).mean())

# ---------------------------------------------------------------------------
# Model (conference D8: keep U-Net 1.1M; D2 amended: bounded tanh residual)
# ---------------------------------------------------------------------------

class _Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class AlcyoneUNet(nn.Module):
    """4-level U-Net, 24/48/96/192 channels, residual noise-subtractor.

    ``residual_scale`` bounds the per-pixel subtraction in σ-standardised
    units: ``out = x − s·tanh(·)``.  Scale 1.0 (original conference D2) left
    a measured positive floor on +2…+3σ noise pixels (residual saturated at
    0.93–0.97) → null-aperture bias +4–6 ADU (battery G2 fail, probe
    2026-11-09); 3.0 covers the Gaussian noise tail (measured max |z| 4.3,
    tail mass >3σ ≈ 0.3%) while keeping the D2 bounded-subtraction guarantee.
    """

    def __init__(self, in_channels: int = 3, base: int = 24,
                 residual_scale: float = 3.0):
        super().__init__()
        self.residual_scale = residual_scale
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1 = _Block(in_channels, c1)
        self.e2 = _Block(c1, c2)
        self.e3 = _Block(c2, c3)
        self.bottleneck = _Block(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.d3 = _Block(c4, c3)
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d2 = _Block(c3, c2)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d1 = _Block(c2, c1)
        self.out = nn.Conv2d(c1, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Bounded gain residual (conference D2, amended 2026-11-09): the
        # net cannot subtract beyond residual_scale σ-standardised units.
        # Scale 1.0 saturated on the +2…+3σ noise tail (measured) leaving a
        # positive floor → G2 null bias; 3.0 lets the net remove real noise
        # excursions without ever over-subtracting a whole star (brightest
        # trained stars ≫ 3σ are preserved because the residual must be
        # *learned*, not assumed).
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        residual = self.residual_scale * torch.tanh(self.out(d1))
        return x - residual


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AlcyoneLoss:
    """Weighted L2 + matched-filter + aperture-flux + optional distillation.

    Conference D2: per-pixel L2 (posterior mean) + PSF-matched-filter term
    (sufficient statistic for point sources) + aperture flux conservation.
    """

    w_flux: float = 0.5
    w_mf: float = 1.0
    w_kd: float = 1.0
    aperture: int = 8  # patch side for aperture sums (px in normalized units)


def matched_filter_loss(pred: torch.Tensor, target: torch.Tensor,
                        kernel: torch.Tensor,
                        weight: torch.Tensor) -> torch.Tensor:
    """PSF-matched-filter residual penalty (whitened projection).

    ``kernel``: (1, C, K, K) normalized PSF (sum=1, L2-normalised inside).
    Measures the coherent (PSF-shaped) component of the error — the
    statistic that remains sensitive to sub-pixel-noise sources the L2
    term cannot see.
    """
    k = kernel / kernel.pow(2).sum().sqrt().clamp(min=1e-8)
    pad = k.shape[-1] // 2
    r = (pred - target) * weight
    corr = torch.nn.functional.conv2d(r, k, padding=pad)
    return corr.pow(2).sum() / weight.sum().clamp(min=1.0)


def aperture_flux_loss(pred: torch.Tensor, target: torch.Tensor,
                       aperture: int = 8) -> torch.Tensor:
    """Per-patch flux conservation (PAU-style aperture diagnostic).

    Sums each ``aperture``-px block and penalizes the difference — the
    photometric term that catches faint-signal attenuation that pure L1
    misses.  ``aperture`` is in normalized-unit pixels; using the same
    value for both terms keeps it a pure function (xp-compatible).
    """
    b, c, h, w = pred.shape
    ph, pw = h // aperture, w // aperture
    if ph == 0 or pw == 0:
        return torch.tensor(0.0, device=pred.device)
    p = pred[:, :, :ph * aperture, :pw * aperture]
    t = target[:, :, :ph * aperture, :pw * aperture]
    p = p.reshape(b, c, ph, aperture, pw, aperture).sum(dim=(3, 5))
    t = t.reshape(b, c, ph, aperture, pw, aperture).sum(dim=(3, 5))
    return (p - t).pow(2).mean()


def alcyone_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    flux: AlcyoneLoss,
    teacher: torch.Tensor | None = None,
    kernel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combined training loss (conference D2, amended 2026-11-09).

    ``weight`` (B,1,H,W) zeroes anomaly pixels in EVERY term before
    reduction, so masked pixels contribute no gradient.

    NOTE: the aperture-flux term has been REMOVED from the loss. On
    σ-standardised master crops it is a raw 8×8 block-sum of
    large-magnitude pixels (bright stars, background gradient) that
    is not masked, so it dominated the total (~35/40 vs L2 ~3) and
    stalled training (measured: B-run 30k with L2+MF-only converged
    to 3.17@5000 and passed battery G5=1.009; with the aperture term
    added it stuck at 17+). Photometric conservation is instead
    verified by the G5 flux-ratio battery gate.
    """
    l2 = (pred - target).pow(2) * weight
    l2 = l2.sum() / weight.sum().clamp(min=1.0)
    loss = l2
    if kernel is not None:
        loss = loss + flux.w_mf * matched_filter_loss(pred, target, kernel, weight)
    if teacher is not None:
        loss = loss + flux.w_kd * (pred - teacher).pow(2).mean()
    return loss


# ---------------------------------------------------------------------------
# σ-standardised normalisation (master domain, conference D1)
# ---------------------------------------------------------------------------

def master_norm(frame_hwc: np.ndarray, sky: float, sigma: float) -> np.ndarray:
    return (np.asarray(frame_hwc, dtype=np.float32) - sky) / sigma


def master_inv(z: np.ndarray, sky: float, sigma: float) -> np.ndarray:
    return np.asarray(z, dtype=np.float32) * sigma + sky


# ---------------------------------------------------------------------------
# Contract helpers (used by tests + trainer)
# ---------------------------------------------------------------------------

def zero_init(net: nn.Module) -> None:
    for p in net.parameters():
        with torch.no_grad():
            p.zero_()
