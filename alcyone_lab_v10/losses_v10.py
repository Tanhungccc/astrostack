"""Multi-objective loss suite for Alcyone v10 (Research Card 166).

All losses operate in normalized sky-centered coordinates ``(x - med) / sigma``:
  1. Charbonnier base reconstruction against clean / deep target
  2. Asymmetric Faint-Band Loss (D9, 1.5s-5s): penalizes erasing weak dust/halo
  3. Bright-Star Anti-Moat Loss (3-7 px annulus around >20 sigma cores)
  4. Opponent-Chroma Sky Smoothness Loss (suppresses R-G / B-G RGB confetti)
  5. Anti-Plastic Sky PSD Floor Loss (keeps natural high-freq grain 0.22..0.35)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


def faint_band_d9_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    lo_sigma: float = 1.5,
    hi_sigma: float = 5.5,
    erase_penalty: float = 2.0,
) -> torch.Tensor:
    """Protect faint 1.5s-5.5s non-star nebulosity/shells/dust against target B (v10.3c).

    Uses 9x9/15x15 smoothed masks so 4-6px residual sky fluctuations never trigger
    false faint-band boosting (popcorn clumps) or truncation bias on quiet sky.
    """
    tgt_lum = 0.2126 * target[:, 0:1] + 0.7152 * target[:, 1:2] + 0.0722 * target[:, 2:3]
    pred_lum = 0.2126 * pred[:, 0:1] + 0.7152 * pred[:, 1:2] + 0.0722 * pred[:, 2:3]
    star_cores = (tgt_lum > 10.0).float()
    star_halo = (F.max_pool2d(star_cores, kernel_size=17, stride=1, padding=8) > 0).float()

    tgt_smooth9 = F.avg_pool2d(tgt_lum, kernel_size=9, stride=1, padding=4)
    faint_mask = (
        (tgt_smooth9 >= lo_sigma) & (tgt_smooth9 <= hi_sigma) & (star_halo < 0.5)
    ).float()
    denom = faint_mask.sum().clamp_min(1.0)

    # Unbiased quiet-sky zero-point anchor using 15x15 smoothed target (zero truncation bias)
    tgt_smooth15 = F.avg_pool2d(tgt_lum, kernel_size=15, stride=1, padding=7)
    sky_mask = ((tgt_smooth15 <= 0.55) & (star_halo < 0.5)).float()
    sky_counts = sky_mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    sky_bias_rgb = ((pred - target) * sky_mask).sum(dim=(2, 3), keepdim=True) / sky_counts
    sky_bias_lum = (
        0.2126 * sky_bias_rgb[:, 0:1]
        + 0.7152 * sky_bias_rgb[:, 1:2]
        + 0.0722 * sky_bias_rgb[:, 2:3]
    )
    sky_zero_pen = 3.0 * sky_bias_rgb.abs().mean() + 2.5 * sky_bias_lum.abs().mean()

    # Zero-point-aligned smooth 9x9 reconstruction on diffuse 1.5s-5.5s structures
    diff_rgb = pred - target
    charb = torch.sqrt(diff_rgb * diff_rgb + 1e-6).mean(dim=1, keepdim=True) * faint_mask
    pred_aligned = pred_lum - sky_bias_lum
    pred_smooth9 = F.avg_pool2d(pred_aligned, kernel_size=9, stride=1, padding=4)
    under_local = F.relu(tgt_smooth9 - pred_smooth9) * faint_mask

    # Gentle per-sample D9 flux band [0.99, 1.02] over diffuse faint_mask
    sky_b = (tgt_lum * sky_mask).sum(dim=(2, 3), keepdim=True) / sky_counts
    sky_p = (pred_lum * sky_mask).sum(dim=(2, 3), keepdim=True) / sky_counts
    f_counts = faint_mask.sum(dim=(2, 3), keepdim=True)
    valid_f = ((f_counts >= 128.0) & (sky_mask.sum(dim=(2, 3), keepdim=True) >= 128.0)).float()
    mp = ((pred_lum - sky_p) * faint_mask).sum(dim=(2, 3), keepdim=True) / f_counts.clamp_min(1.0)
    mb = ((tgt_lum - sky_b) * faint_mask).sum(dim=(2, 3), keepdim=True) / f_counts.clamp_min(1.0)
    d9_sample = mp / mb.clamp_min(0.5)
    d9_hinge = (
        (F.relu(0.99 - d9_sample) + F.relu(d9_sample - 1.02)) * valid_f
    ).sum() / valid_f.sum().clamp_min(1.0)

    # Wide-area 16x16 regional flux conservation directly against unblurred target
    if pred_lum.shape[-2] >= 16 and pred_lum.shape[-1] >= 16:
        p16 = F.avg_pool2d(pred_aligned, kernel_size=16, stride=16)
        t16 = F.avg_pool2d(tgt_lum, kernel_size=16, stride=16)
        f16 = F.avg_pool2d(faint_mask, kernel_size=16, stride=16)
        d16 = f16.sum().clamp_min(0.25)
        reg_under = (F.relu(t16 - p16) * f16).sum() / d16
        reg_over = (F.relu(p16 - t16 * 1.02) * f16).sum() / d16
        reg_sym = (torch.abs(p16 - t16) * f16).sum() / d16
        reg_term = 3.0 * reg_under + 2.5 * reg_over + 1.5 * reg_sym
    else:
        reg_term = pred.new_tensor(0.0)

    return (
        1.5 * charb.sum() + erase_penalty * under_local.sum()
    ) / denom + reg_term + 1.5 * d9_hinge + sky_zero_pen


def bright_star_moat_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    core_thr_sigma: float = 16.0,
) -> torch.Tensor:
    """Unbiased radial flux conservation on 3-7px moat & 8-12px outer bg around bright stars.

    Avoids pixelwise asymmetric pinball penalties (which create a +0.6s pedestal ring on sky);
    enforces symmetric L1 + matched per-ring mean flux so neither dark moats nor bright rings form.
    """
    tgt_lum = 0.2126 * target[:, 0:1] + 0.7152 * target[:, 1:2] + 0.0722 * target[:, 2:3]
    pred_lum = 0.2126 * pred[:, 0:1] + 0.7152 * pred[:, 1:2] + 0.0722 * pred[:, 2:3]

    cores = (tgt_lum >= core_thr_sigma).float()
    if cores.sum() < 1.0:
        return pred.new_tensor(0.0)

    r2 = (F.max_pool2d(cores, kernel_size=5, stride=1, padding=2) > 0).float()
    r7 = (F.max_pool2d(cores, kernel_size=15, stride=1, padding=7) > 0).float()
    r12 = (F.max_pool2d(cores, kernel_size=25, stride=1, padding=12) > 0).float()
    ann_moat = (r7 - r2).clamp(0.0, 1.0)
    ann_bg = (r12 - r7).clamp(0.0, 1.0)

    d_moat = ann_moat.sum().clamp_min(1.0)
    d_bg = ann_bg.sum().clamp_min(1.0)

    # Pixelwise symmetric accuracy across wing + surrounding sky
    l1_moat = (torch.abs(pred_lum - tgt_lum) * ann_moat).sum() / d_moat
    l1_bg = (torch.abs(pred_lum - tgt_lum) * ann_bg).sum() / d_bg

    # Per-box mean contrast conservation: (pred_moat - pred_bg) == (tgt_moat - tgt_bg)
    # Matching the exact S35 pinned-star moat contrast prevents both dark dips & +0.6s pedestals!
    diff = pred_lum - tgt_lum
    mean_moat = (diff * ann_moat).sum(dim=(1, 2, 3)) / ann_moat.sum(dim=(1, 2, 3)).clamp_min(1.0)
    mean_bg = (diff * ann_bg).sum(dim=(1, 2, 3)) / ann_bg.sum(dim=(1, 2, 3)).clamp_min(1.0)
    contrast_err = torch.abs(mean_moat - mean_bg).mean()
    ring_pedestal_err = (torch.abs(mean_moat) + torch.abs(mean_bg)).mean()

    return 0.6 * l1_moat + 0.4 * l1_bg + 2.5 * contrast_err + 1.5 * ring_pedestal_err


def opponent_chroma_sky_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    sky_max_sigma: float = 1.8,
) -> torch.Tensor:
    """Suppress chroma speckle AND 4x4/8x8 mid-freq color blotches on sky (<=1.8s)."""
    tgt_lum = 0.2126 * target[:, 0:1] + 0.7152 * target[:, 1:2] + 0.0722 * target[:, 2:3]
    tgt_sm = F.avg_pool2d(tgt_lum, kernel_size=5, stride=1, padding=2)
    sky = (tgt_sm <= sky_max_sigma).float()
    quiet_sky = (tgt_sm <= 1.25).float()

    rg = pred[:, 0:1] - pred[:, 1:2]
    bg = pred[:, 2:3] - pred[:, 1:2]
    t_rg = target[:, 0:1] - target[:, 1:2]
    t_bg = target[:, 2:3] - target[:, 1:2]

    # 1px chroma smoothness + anchor
    dx_rg = torch.abs((rg[:, :, :, 1:] - rg[:, :, :, :-1]) * sky[:, :, :, 1:]).mean()
    dy_rg = torch.abs((rg[:, :, 1:, :] - rg[:, :, :-1, :]) * sky[:, :, 1:, :]).mean()
    dx_bg = torch.abs((bg[:, :, :, 1:] - bg[:, :, :, :-1]) * sky[:, :, :, 1:]).mean()
    dy_bg = torch.abs((bg[:, :, 1:, :] - bg[:, :, :-1, :]) * sky[:, :, 1:, :]).mean()
    anchor_1x = (torch.abs(rg - t_rg) * sky).mean() + (torch.abs(bg - t_bg) * sky).mean()

    # Multi-scale 4x4 and 8x8 chroma blotch suppression (kills 4-8px confetti islands!)
    sky4 = F.avg_pool2d(sky, kernel_size=4, stride=4)
    sky4_mask = (sky4 > 0.85).float()
    rg4 = F.avg_pool2d(rg, kernel_size=4, stride=4)
    bg4 = F.avg_pool2d(bg, kernel_size=4, stride=4)
    trg4 = F.avg_pool2d(t_rg, kernel_size=4, stride=4)
    tbg4 = F.avg_pool2d(t_bg, kernel_size=4, stride=4)
    blotch4 = ((torch.abs(rg4 - trg4) + torch.abs(bg4 - tbg4)) * sky4_mask).sum() / sky4_mask.sum().clamp_min(1.0)

    sky8 = F.avg_pool2d(sky, kernel_size=8, stride=8)
    sky8_mask = (sky8 > 0.85).float()
    rg8 = F.avg_pool2d(rg, kernel_size=8, stride=8)
    bg8 = F.avg_pool2d(bg, kernel_size=8, stride=8)
    trg8 = F.avg_pool2d(t_rg, kernel_size=8, stride=8)
    tbg8 = F.avg_pool2d(t_bg, kernel_size=8, stride=8)
    blotch8 = ((torch.abs(rg8 - trg8) + torch.abs(bg8 - tbg8)) * sky8_mask).sum() / sky8_mask.sum().clamp_min(1.0)

    # Suppress 4x4 luminance blotches strictly on quiet sky (<=1.2s) so 1.5s+ faint dust stays intact
    qsky4_mask = (F.avg_pool2d(quiet_sky, kernel_size=4, stride=4) > 0.85).float()
    p_lum = 0.2126 * pred[:, 0:1] + 0.7152 * pred[:, 1:2] + 0.0722 * pred[:, 2:3]
    lum4_p = F.avg_pool2d(p_lum, kernel_size=4, stride=4)
    lum4_t = F.avg_pool2d(tgt_lum, kernel_size=4, stride=4)
    luma_blotch4 = (torch.abs(lum4_p - lum4_t) * qsky4_mask).sum() / qsky4_mask.sum().clamp_min(1.0)

    return 0.35 * (dx_rg + dy_rg + dx_bg + dy_bg) + 0.35 * anchor_1x + 1.25 * blotch4 + 1.25 * blotch8 + 0.75 * luma_blotch4


def anti_plastic_grain_loss(
    pred: torch.Tensor,
    inp_rgb: torch.Tensor,
    target: torch.Tensor,
    *,
    target_noise_ratio: float = 0.27,
) -> torch.Tensor:
    """Preserve natural low-level sky grain (~0.25-0.30 of input) instead of plastic 0-grain."""
    tgt_lum = 0.2126 * target[:, 0:1] + 0.7152 * target[:, 1:2] + 0.0722 * target[:, 2:3]
    sky = (tgt_lum <= 1.5).float()
    if sky.mean() < 0.05:
        return pred.new_tensor(0.0)

    # High-pass 3x3 difference energy proxy on luminance
    p_lum = 0.2126 * pred[:, 0:1] + 0.7152 * pred[:, 1:2] + 0.0722 * pred[:, 2:3]
    x_lum = 0.2126 * inp_rgb[:, 0:1] + 0.7152 * inp_rgb[:, 1:2] + 0.0722 * inp_rgb[:, 2:3]

    hp_p = p_lum - F.avg_pool2d(p_lum, kernel_size=3, stride=1, padding=1)
    hp_x = x_lum - F.avg_pool2d(x_lum, kernel_size=3, stride=1, padding=1)

    denom = sky.sum().clamp_min(1.0)
    rms_p = torch.sqrt((hp_p * hp_p * sky).sum() / denom + 1e-8)
    rms_x = torch.sqrt((hp_x * hp_x * sky).sum() / denom + 1e-8).detach()
    ratio = rms_p / rms_x.clamp_min(1e-3)
    # Penalize deviation from natural grain band [0.22, 0.34]
    low_pen = F.relu(0.22 - ratio)
    high_pen = F.relu(ratio - 0.34)
    center_pen = torch.abs(ratio - target_noise_ratio)
    return 2.0 * (low_pen + high_pen) + 0.35 * center_pen


class AlcyoneV10Loss(nn.Module):
    """Combined Card 166 physics-informed loss."""

    def __init__(
        self,
        w_base: float = 1.0,
        w_d9: float = 1.15,
        w_moat: float = 0.85,
        w_chroma: float = 0.55,
        w_grain: float = 0.25,
    ) -> None:
        super().__init__()
        self.w_base = float(w_base)
        self.w_d9 = float(w_d9)
        self.w_moat = float(w_moat)
        self.w_chroma = float(w_chroma)
        self.w_grain = float(w_grain)

    def forward(
        self, pred: torch.Tensor, inp6: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_base = charbonnier_loss(pred, target)
        l_d9 = faint_band_d9_loss(pred, target)
        l_moat = bright_star_moat_loss(pred, target)
        l_chroma = opponent_chroma_sky_loss(pred, target)
        l_grain = anti_plastic_grain_loss(pred, inp6[:, 0:3], target)

        total = (
            self.w_base * l_base
            + self.w_d9 * l_d9
            + self.w_moat * l_moat
            + self.w_chroma * l_chroma
            + self.w_grain * l_grain
        )
        terms = {
            "base": float(l_base.detach()),
            "d9": float(l_d9.detach()),
            "moat": float(l_moat.detach()),
            "chroma": float(l_chroma.detach()),
            "grain": float(l_grain.detach()),
        }
        return total, terms
