"""4-component Loss Function for AP-36b Starless Separation:

1. ``L_charbonnier`` : weighted Charbonnier pixel reconstruction (boosted on stars & hard negs)
2. ``L_ms_grad``     : multi-scale spatial gradient fidelity (smooth inpainted nebula grain)
3. ``L_chroma``      : opponent (L, R-G, B-G) color consistency (prevents grey/pink star scars)
4. ``L_zero_neg``    : strict Hard-Negative & non-star identity loss (0 false cuts on galaxy nuclei)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _charbonnier(diff: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return torch.sqrt(diff * diff + eps * eps)


def _grad_xy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


def _rgb_to_opponent(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    rg = r - g
    bg = b - g
    return torch.cat([lum, rg, bg], dim=1)


def _rgb_to_cbcr(x: torch.Tensor) -> torch.Tensor:
    """BT.601 YCbCr chromaticity components (Cb, Cr) isolating hue flips on H-alpha/OIII."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b
    cr = 0.500000 * r - 0.418688 * g - 0.081312 * b
    return torch.cat([cb, cr], dim=1)


def _local_std_7x7(x: torch.Tensor) -> torch.Tensor:
    mu = F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)
    mu2 = F.avg_pool2d(x * x, kernel_size=7, stride=1, padding=3)
    return torch.sqrt(torch.clamp(mu2 - mu * mu, min=1e-8))


def _display_stretch_asinh(x: torch.Tensor, gain: float = 28.0) -> torch.Tensor:
    """High-gain display-like stretch amplifying faint [0.04..0.20] errors (simulates AutoGHS 15-25x)."""
    k = float(gain)
    denom = float(torch.asinh(torch.tensor(k, dtype=torch.float32)).item())
    return torch.asinh(torch.clamp(x, min=0.0) * k) / denom


class StarlessFourLoss(nn.Module):
    """Balanced physical + Display-Stretched loss eliminating faint r=3-7 px keyhole rings."""

    def __init__(
        self,
        *,
        w_charb: float = 1.0,
        w_grad: float = 0.50,
        w_chroma: float = 0.35,
        w_zero_neg: float = 0.80,
        w_tex: float = 0.30,
        w_display: float = 0.75,
        w_core: float = 16.0,
        w_apron: float = 20.0,
        w_hn: float = 8.0,
    ) -> None:
        super().__init__()
        self.w_charb = float(w_charb)
        self.w_grad = float(w_grad)
        self.w_chroma = float(w_chroma)
        self.w_zero_neg = float(w_zero_neg)
        self.w_tex = float(w_tex)
        self.w_display = float(w_display)
        self.w_core = float(w_core)
        self.w_apron = float(w_apron)
        self.w_hn = float(w_hn)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        inp: torch.Tensor,
        star_mask: torch.Tensor,
        hard_neg_mask: torch.Tensor,
        star_apron_mask: torch.Tensor | None = None,
        sat_donut_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if star_apron_mask is None:
            dilated = F.max_pool2d(star_mask, kernel_size=9, stride=1, padding=4)
            apron = torch.clamp(dilated - star_mask, min=0.0, max=1.0)
        else:
            apron = torch.clamp(star_apron_mask, min=0.0, max=1.0)
        donut = (
            torch.clamp(sat_donut_mask, min=0.0, max=1.0)
            if sat_donut_mask is not None
            else apron.new_zeros(apron.shape)
        )
        star_union = torch.clamp(torch.maximum(star_mask, apron), min=0.0, max=1.0)
        core_only = torch.clamp(star_mask - apron * 0.5, min=0.0, max=1.0)
        non_star = torch.clamp(1.0 - star_union, min=0.0, max=1.0)

        # 1. Core vs Apron-weighted Charbonnier loss (strictly balanced with Hard Negative weight)
        w_pix = (
            1.0
            + self.w_core * core_only
            + self.w_apron * apron
            + self.w_hn * hard_neg_mask * non_star
        )
        l_charb = (_charbonnier(pred - target) * w_pix).mean()

        # 2. Multi-scale gradient loss with extra apron weighting at 1x/2x
        l_grad = pred.new_zeros(())
        p_s, t_s, u_s = pred, target, star_union
        for idx_s, scale_w in enumerate((0.55, 0.30, 0.15)):
            pdx, pdy = _grad_xy(p_s)
            tdx, tdy = _grad_xy(t_s)
            if idx_s == 0:
                wx = 1.0 + 6.0 * torch.maximum(u_s[:, :, :, 1:], u_s[:, :, :, :-1])
                wy = 1.0 + 6.0 * torch.maximum(u_s[:, :, 1:, :], u_s[:, :, :-1, :])
            elif idx_s == 1:
                wx = 1.0 + 3.0 * torch.maximum(u_s[:, :, :, 1:], u_s[:, :, :, :-1])
                wy = 1.0 + 3.0 * torch.maximum(u_s[:, :, 1:, :], u_s[:, :, :-1, :])
            else:
                wx = 1.0
                wy = 1.0
            l_grad = l_grad + scale_w * (
                (_charbonnier(pdx - tdx) * wx).mean() + (_charbonnier(pdy - tdy) * wy).mean()
            )
            p_s = F.avg_pool2d(p_s, 2, stride=2)
            t_s = F.avg_pool2d(t_s, 2, stride=2)
            u_s = F.avg_pool2d(u_s, 2, stride=2)

        # 3. Opponent + BT.601 CbCr Chromaticity-Continuity loss (prevents Trapezium holes & 52 Cygni red rings)
        opp_p = _rgb_to_opponent(pred)
        opp_t = _rgb_to_opponent(target)
        cbcr_p = _rgb_to_cbcr(pred)
        cbcr_t = _rgb_to_cbcr(target)
        chroma_sat = torch.clamp(cbcr_t.abs().sum(dim=1, keepdim=True), min=0.0, max=0.5)
        w_chr = 1.0 + 3.0 * star_union + 24.0 * donut
        w_cbcr = (1.0 + 12.0 * star_union + 18.0 * donut) * (1.0 + 3.0 * chroma_sat)
        l_chroma = (
            (_charbonnier(opp_p[:, 1:3] - opp_t[:, 1:3]) * w_chr).mean()
            + 0.25 * (_charbonnier(opp_p[:, 0:1] - opp_t[:, 0:1]) * w_chr).mean()
            + 1.50 * (_charbonnier(cbcr_p - cbcr_t) * w_cbcr).mean()
        )

        # Donut Chroma-Consistency vs outer reference annulus (r ~ 36..48 px)
        outer_ref = torch.clamp(
            F.max_pool2d(donut, kernel_size=25, stride=1, padding=12) - torch.clamp(donut + star_mask, 0.0, 1.0),
            min=0.0,
            max=1.0,
        )
        d_sum = donut.sum(dim=(2, 3), keepdim=True)
        o_sum = outer_ref.sum(dim=(2, 3), keepdim=True)
        valid_ring = ((d_sum > 16.0) & (o_sum > 16.0)).to(pred.dtype)
        d_chr_p = (opp_p[:, 1:3] * donut).sum(dim=(2, 3), keepdim=True) / torch.clamp(d_sum, min=1.0)
        d_chr_t = (opp_t[:, 1:3] * donut).sum(dim=(2, 3), keepdim=True) / torch.clamp(d_sum, min=1.0)
        o_chr_p = (opp_p[:, 1:3] * outer_ref).sum(dim=(2, 3), keepdim=True) / torch.clamp(o_sum, min=1.0)
        o_chr_t = (opp_t[:, 1:3] * outer_ref).sum(dim=(2, 3), keepdim=True) / torch.clamp(o_sum, min=1.0)
        l_donut_chroma = (_charbonnier((d_chr_p - o_chr_p) - (d_chr_t - o_chr_t)) * valid_ring).mean()

        # Core-Floor Continuity Loss (r=0..10 px strictly inside saturated-star holes surrounded by donut):
        # prevents dark bull's-eye / donut core over-carving without lifting non-star galaxy nuclei.
        near_donut = (F.max_pool2d(donut, kernel_size=9, stride=1, padding=4) > 0.1).to(pred.dtype)
        core_sat = torch.clamp(star_mask - apron, min=0.0, max=1.0) * near_donut
        l_core_floor = (_charbonnier(F.relu(target - pred)) * (36.0 * core_sat)).mean()

        # 4. Zero-negative identity loss strictly outside stars+apron (protects M87/Iris/Trapezium)
        inp_base = inp[:, : pred.shape[1], :, :]
        w_hn = non_star * (1.0 + self.w_hn * hard_neg_mask)
        l_zero = (_charbonnier(pred - inp_base) * w_hn).mean()

        # 5. Texture / Variance Match
        std_p = _local_std_7x7(opp_p[:, 0:1])
        std_t = _local_std_7x7(opp_t[:, 0:1])
        l_tex = (_charbonnier(std_p - std_t) * star_union).mean()

        # 6. Display-Stretched Loss + Display CbCr Continuity
        disp_p = _display_stretch_asinh(pred)
        disp_t = _display_stretch_asinh(target)
        disp_cbcr_p = _rgb_to_cbcr(disp_p)
        disp_cbcr_t = _rgb_to_cbcr(disp_t)
        w_disp = 1.0 + 16.0 * apron + 6.0 * core_only + 5.0 * hard_neg_mask * non_star
        l_disp_pix = (_charbonnier(disp_p - disp_t) * w_disp).mean()
        # Asymmetric positive-ridge penalty (focused on apron r=4..25 px + sat_donut_mask r=8..36 px):
        # blocks Sl_lin ridges above true nebula/sky around bright saturated stars (52 Cygni / Alcyone).
        ridge_w = self.w_apron * apron + 24.0 * donut
        disp_ridge_w = 16.0 * apron + 28.0 * donut
        l_ridge = 0.90 * (_charbonnier(F.relu(pred - target)) * ridge_w).mean()
        l_disp_ridge = 0.90 * (_charbonnier(F.relu(disp_p - disp_t)) * disp_ridge_w).mean()
        l_disp_cbcr = (_charbonnier(disp_cbcr_p - disp_cbcr_t) * w_cbcr).mean()
        d_disp_p = (_rgb_to_opponent(disp_p)[:, 1:3] * donut).sum(dim=(2, 3), keepdim=True) / torch.clamp(d_sum, min=1.0)
        d_disp_t = (_rgb_to_opponent(disp_t)[:, 1:3] * donut).sum(dim=(2, 3), keepdim=True) / torch.clamp(d_sum, min=1.0)
        o_disp_p = (_rgb_to_opponent(disp_p)[:, 1:3] * outer_ref).sum(dim=(2, 3), keepdim=True) / torch.clamp(o_sum, min=1.0)
        o_disp_t = (_rgb_to_opponent(disp_t)[:, 1:3] * outer_ref).sum(dim=(2, 3), keepdim=True) / torch.clamp(o_sum, min=1.0)
        l_disp_donut_chr = (_charbonnier((d_disp_p - o_disp_p) - (d_disp_t - o_disp_t)) * valid_ring).mean()
        l_disp_core_floor = (_charbonnier(F.relu(disp_t - disp_p)) * (24.0 * core_sat)).mean()
        dpdx, dpdy = _grad_xy(disp_p)
        dtdx, dtdy = _grad_xy(disp_t)
        wdx = 1.0 + 8.0 * torch.maximum(apron[:, :, :, 1:], apron[:, :, :, :-1])
        wdy = 1.0 + 8.0 * torch.maximum(apron[:, :, 1:, :], apron[:, :, :-1, :])
        l_disp_grad = 0.5 * (
            (_charbonnier(dpdx - dtdx) * wdx).mean() + (_charbonnier(dpdy - dtdy) * wdy).mean()
        )
        l_display = (
            l_disp_pix
            + l_disp_ridge
            + l_disp_grad
            + 1.25 * l_disp_cbcr
            + 2.50 * l_disp_donut_chr
            + l_disp_core_floor
        )

        total = (
            self.w_charb * (l_charb + l_ridge + l_core_floor)
            + self.w_grad * l_grad
            + self.w_chroma * (l_chroma + 4.0 * l_donut_chroma)
            + self.w_zero_neg * l_zero
            + self.w_tex * l_tex
            + self.w_display * l_display
        )
        terms = {
            "charb": float(l_charb.detach().item()),
            "grad": float(l_grad.detach().item()),
            "chroma": float((l_chroma + 4.0 * l_donut_chroma).detach().item()),
            "zero_neg": float(l_zero.detach().item()),
            "tex": float(l_tex.detach().item()),
            "display": float(l_display.detach().item()),
            "ridge": float((l_ridge + l_disp_ridge).detach().item()),
            "core_floor": float((l_core_floor + l_disp_core_floor).detach().item()),
            "total": float(total.detach().item()),
        }
        return total, terms
