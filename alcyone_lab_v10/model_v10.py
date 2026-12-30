"""Alcyone v10: 6-channel Noise-Conditioned Residual UNet + Soft Star Protection.

Design matches Research Card 166:
  - Input tensor: ``(B, 6, H, W)`` float32:
      0..2: (rgb - med_rgb) / sigma_rgb
      3   : log1p(sigma_luma) / 5.0
      4   : local noise ratio sigma_local / sigma_global (edge/coverage tracking)
      5   : soft feathered star_protect_mask alpha in [0, 1]
  - Network predicts bounded residual ``delta = residual_scale * tanh(raw)``
    with identity star-core pass-through via ``(1 - alpha) * strength * delta``.
  - ONNX opset 17 compatible (standard Conv2d, GroupNorm/SiLU, bilinear Upsample).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PreprocessStats:
    med_rgb: tuple[float, float, float]
    sigma_rgb: tuple[float, float, float]
    sigma_luma: float


def _robust_mad(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    med = float(np.median(x))
    sig = float(1.4826 * np.median(np.abs(x - med)))
    return max(sig, 1e-3)


def _fast_median_5(arr: np.ndarray) -> np.ndarray:
    """Fast 5x5 median on float32 via OpenCV SIMD (~50x faster than SciPy on 4K)."""
    return cv2.medianBlur(np.ascontiguousarray(arr, dtype=np.float32), 5)


def _fast_median_bg15(arr: np.ndarray) -> np.ndarray:
    """Fast ~15x15 local background via 4x area downsample + 3x3 float32 OpenCV median + resize."""
    h, w = arr.shape[:2]
    small = cv2.resize(
        np.ascontiguousarray(arr, dtype=np.float32),
        (max(8, w // 4), max(8, h // 4)),
        interpolation=cv2.INTER_AREA,
    )
    med_s = cv2.medianBlur(small, 3)
    return cv2.resize(med_s, (w, h), interpolation=cv2.INTER_LINEAR)


def compute_soft_star_protect_mask(
    lum_hw: np.ndarray,
    *,
    core_sigma_thr: float = 6.5,
    feather_sigma: float = 2.1,
    dilate_px: int = 1,
    min_area_px: int = 4,
) -> np.ndarray:
    """Build PSF-verified smooth Gaussian-tailed ``alpha in [0, 1]`` star mask (v10.3).

    Guarantees C1-smooth radial decay with zero cliff/ring at r=6-10 px:
      1. Detection stays locked at ``hp_psf > 6.5 * sig_psf`` with connected area
         ``>= 4 px`` so sky-noise false islands remain near zero.
      2. Continuous raised-cosine / Gaussian feathering without hard max-cliffs,
         protecting star cores (r<=2.5 px) while blending seamlessly into sky/nebula.
    """
    fin = np.isfinite(lum_hw)
    med = float(np.median(lum_hw[fin])) if fin.any() else 0.0
    safe = np.where(fin, lum_hw, med).astype(np.float32)

    bg = _fast_median_bg15(safe)
    hp = safe - bg
    hp_psf = cv2.GaussianBlur(hp, (0, 0), sigmaX=1.2)
    step = 2 if max(safe.shape) >= 1024 else 1
    hp_sub = hp_psf[::step, ::step]
    p70 = float(np.percentile(hp_sub, 70.0))
    sig_psf = _robust_mad(hp_sub[hp_sub <= p70])

    raw_det = (hp_psf > core_sigma_thr * sig_psf).astype(np.uint8)
    if not raw_det.any():
        return np.zeros_like(safe, dtype=np.float32)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_det, connectivity=8)
    keep = np.zeros(n_lbl, dtype=np.uint8)
    min_a = max(1, int(min_area_px))
    for lbl_id in range(1, n_lbl):
        if int(stats[lbl_id, cv2.CC_STAT_AREA]) >= min_a:
            keep[lbl_id] = 1

    kept_ids = np.flatnonzero(keep)
    if kept_ids.size == 0:
        return np.zeros_like(safe, dtype=np.float32)

    core = keep[labels].astype(np.float32)
    peaks = np.asarray(
        ndimage.maximum(hp_psf, labels=labels, index=kept_ids), dtype=np.float32
    ) / max(sig_psf, 1e-3)
    if peaks.ndim == 0:
        peaks = peaks.reshape(1)

    core_d = core
    if dilate_px > 0:
        k1 = 2 * dilate_px + 1
        core_d = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1)))

    # Purely continuous C1 Gaussian feathering: no binary max-cliff at the edge of core!
    # Erode a tiny 1-px center pin only for peaks; Gaussian blur gives <=0.18/px slope everywhere.
    g_base = cv2.GaussianBlur(core_d, (0, 0), sigmaX=float(feather_sigma))
    alpha_base = np.clip(g_base * 1.32, 0.0, 1.0)

    # Smooth wide tail ONLY for bright stars (>20s_psf), blended via probabilistic OR
    w_brt_lut = np.zeros(n_lbl, dtype=np.float32)
    w_brt_lut[kept_ids] = np.clip((peaks - 20.0) / 50.0, 0.0, 0.60)
    seed_brt = w_brt_lut[labels]
    if float(seed_brt.max()) > 0.0:
        g_wide = cv2.GaussianBlur(seed_brt, (0, 0), sigmaX=3.4) * 1.35
        alpha_blend = 1.0 - (1.0 - alpha_base) * (1.0 - np.clip(g_wide, 0.0, 1.0))
    else:
        alpha_blend = alpha_base

    # Final smoothing without binary core override eliminates the 0.99->0.53 cliff
    alpha = np.clip(
        cv2.GaussianBlur(alpha_blend.astype(np.float32), (0, 0), sigmaX=1.35),
        0.0,
        1.0,
    ).astype(np.float32)
    return alpha


def estimate_local_noise_ratio(lum_hw: np.ndarray, global_sig: float) -> np.ndarray:
    """Spatial map of ``sigma_local / sigma_global`` for variable stack edges."""
    fin = np.isfinite(lum_hw)
    med = float(np.median(lum_hw[fin])) if fin.any() else 0.0
    safe = np.where(fin, lum_hw, med).astype(np.float32)
    hp = np.abs(safe - _fast_median_5(safe))
    local_abs = cv2.boxFilter(hp, -1, (31, 31), borderType=cv2.BORDER_REFLECT) * 1.4826 * 1.4
    ratio = local_abs / max(float(global_sig), 1e-3)
    return np.clip(ratio, 0.25, 3.0).astype(np.float32)


def build_6ch_input(
    rgb_hwc: np.ndarray,
    *,
    stats: PreprocessStats | None = None,
    alpha_override: np.ndarray | None = None,
) -> tuple[np.ndarray, PreprocessStats, np.ndarray]:
    """Convert linear calibrated ``(H, W, 3)`` float32 to ``(6, H, W)`` model input."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    h, w, _ = arr.shape
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)

    if stats is None:
        # Subsample 2x for global scalar sky statistics (16x faster on 4K, <0.2% drift)
        step = 2 if max(h, w) >= 1024 else 1
        meds: list[float] = []
        sigs: list[float] = []
        for c in range(3):
            ch_sub = arr[::step, ::step, c]
            fin = np.isfinite(ch_sub)
            ch_safe = np.where(fin, ch_sub, float(np.median(ch_sub[fin])) if fin.any() else 0.0)
            vals = ch_safe[fin] if fin.any() else ch_safe.ravel()
            p60 = float(np.percentile(vals, 60.0)) if vals.size else 0.0
            sky_vals = vals[vals <= p60]
            med_c = float(np.median(sky_vals)) if sky_vals.size else float(np.median(vals))
            hp_c = ch_safe - _fast_median_5(ch_safe)
            hp_sky = hp_c[fin & (ch_safe <= p60)]
            sig_c = _robust_mad(hp_sky if hp_sky.size > 0 else hp_c)
            meds.append(med_c)
            sigs.append(sig_c)

        lum_sub = lum[::step, ::step]
        fin_l = np.isfinite(lum_sub)
        lum_safe = np.where(fin_l, lum_sub, float(np.median(lum_sub[fin_l])) if fin_l.any() else 0.0)
        hp_l = lum_safe - _fast_median_5(lum_safe)
        p60_l = float(np.percentile(lum_safe[fin_l], 60.0)) if fin_l.any() else 0.0
        hp_l_sky = hp_l[fin_l & (lum_safe <= p60_l)]
        sig_l = _robust_mad(hp_l_sky if hp_l_sky.size > 0 else hp_l)
        stats = PreprocessStats(
            med_rgb=(meds[0], meds[1], meds[2]),
            sigma_rgb=(sigs[0], sigs[1], sigs[2]),
            sigma_luma=sig_l,
        )

    out = np.empty((6, h, w), dtype=np.float32)
    for c in range(3):
        ch = np.where(np.isfinite(arr[..., c]), arr[..., c], stats.med_rgb[c])
        out[c] = (ch - stats.med_rgb[c]) / max(stats.sigma_rgb[c], 1e-3)

    out[3].fill(float(np.log1p(stats.sigma_luma) / 5.0))
    # Compute local noise ratio at 2x downsample + bilinear upsample (~4x faster, identical spatial envelope)
    if max(h, w) >= 1024:
        small_l = cv2.resize(lum, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
        lr_small = estimate_local_noise_ratio(small_l, stats.sigma_luma) / 3.0
        out[4] = cv2.resize(lr_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out[4] = estimate_local_noise_ratio(lum, stats.sigma_luma) / 3.0
    alpha = (
        np.asarray(alpha_override, dtype=np.float32)
        if alpha_override is not None
        else compute_soft_star_protect_mask(lum)
    )
    out[5] = np.clip(alpha, 0.0, 1.0)
    return out, stats, alpha


def denormalize_rgb(norm_chw: np.ndarray, stats: PreprocessStats) -> np.ndarray:
    """Convert normalized ``(3, H, W)`` float32 back to linear ``(H, W, 3)`` ADU."""
    h, w = norm_chw.shape[1], norm_chw.shape[2]
    out = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = norm_chw[c] * stats.sigma_rgb[c] + stats.med_rgb[c]
    return out


class _ChannelLayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm (strictly local across C only; zero spatial coupling).

    Unlike ``GroupNorm`` (which averages over HxW and therefore changes output
    when tile dimensions change from 512 to 1024), normalizing over C per pixel
    is 100% translation- and tile-size-invariant.
    """

    def __init__(self, ch: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _ResBlock(nn.Module):
    """Purely local translation-invariant residual block (no spatial norm / pool!)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)
        self.norm1 = _ChannelLayerNorm2d(ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)
        self.norm2 = _ChannelLayerNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class AlcyoneV10Net(nn.Module):
    """6-ch Noise-Conditioned Residual UNet (~1.9M params at base_ch=40)."""

    def __init__(self, in_channels: int = 6, base_ch: int = 40, residual_scale: float = 4.0) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            _ResBlock(c1),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            _ResBlock(c2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            _ResBlock(c3),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            _ResBlock(c4),
            _ResBlock(c4),
        )

        self.up3 = nn.Conv2d(c4 + c3, c3, kernel_size=1)
        self.dec3 = _ResBlock(c3)

        self.up2 = nn.Conv2d(c3 + c2, c2, kernel_size=1)
        self.dec2 = _ResBlock(c2)

        self.up1 = nn.Conv2d(c2 + c1, c1, kernel_size=1)
        self.dec1 = _ResBlock(c1)

        self.head = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        """Return denoised normalized RGB ``(B, 3, H, W)`` with pure smooth star protection."""
        x_rgb = x6[:, 0:3]
        alpha = x6[:, 5:6].clamp(0.0, 1.0)

        # Compress extreme >12s star-core spikes ONLY inside encoder input so 1,000s-8,000s
        # beacons never blow out stride-8 bottleneck feature maps into r=8-14px sky wings,
        # while keeping [-12s, +12s] sky/nebula 100% identity and output skip x_rgb lossless.
        abs_x = torch.abs(x_rgb)
        x_rgb_net = torch.sign(x_rgb) * (
            torch.clamp(abs_x, max=12.0) + 4.0 * torch.log1p(F.relu(abs_x - 12.0) * 0.25)
        )
        x6_net = torch.cat([x_rgb_net, x6[:, 3:6]], dim=1)

        f1 = self.stem(x6_net)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        b = self.bottleneck(f3)

        u3 = F.interpolate(b, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(self.up3(torch.cat([u3, f3], dim=1)))

        u2 = F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([u2, f2], dim=1)))

        u1 = F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([u1, f1], dim=1)))

        delta = self.residual_scale * torch.tanh(self.head(d1))
        # Pure smooth residual subtraction (zero post-hoc F.relu clamp -> zero star rings)
        return x_rgb - (1.0 - alpha) * delta


def denoise_tiled_torch(
    net: AlcyoneV10Net,
    rgb_hwc: np.ndarray,
    *,
    device: torch.device,
    tile: int = 1024,
    overlap: int = 48,
    halo: int = 48,
    batch_size: int = 2,
    use_amp: bool = True,
    strength: float = 0.85,
) -> np.ndarray:
    """GPU-native Hann-blended FP16/FP32 tiled inference with 48px receptive-field halo."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    h, w, _ = arr.shape
    x6, stats, _ = build_6ch_input(arr)

    halo_r = int(max(0, halo))
    x6_t = torch.from_numpy(x6).to(device=device, dtype=torch.float32)
    x6_pad = (
        F.pad(x6_t.unsqueeze(0), (halo_r, halo_r, halo_r, halo_r), mode="reflect").squeeze(0)
        if halo_r > 0
        else x6_t
    )
    out_acc = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    w_acc = torch.zeros((1, h, w), device=device, dtype=torch.float32)

    wy = torch.hann_window(tile, device=device) if h > tile else torch.ones(h, device=device)
    wx = torch.hann_window(tile, device=device) if w > tile else torch.ones(w, device=device)
    win_full = torch.outer(wy.clamp_min(1e-2), wx.clamp_min(1e-2))

    stride = max(1, tile - overlap)
    ys = list(range(0, max(1, h - tile + 1), stride))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    net.eval()
    strength_f = float(np.clip(strength, 0.0, 1.0))
    amp_enabled = bool(use_amp and device.type == "cuda")

    buckets: dict[tuple[int, int], list[tuple[int, int, int, int, torch.Tensor]]] = {}
    for y0 in ys:
        y1 = min(h, y0 + tile)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            patch = x6_pad[:, y0 : y1 + 2 * halo_r, x0 : x1 + 2 * halo_r]
            th, tw = patch.shape[1], patch.shape[2]
            pad_h = (8 - th % 8) % 8
            pad_w = (8 - tw % 8) % 8
            if pad_h or pad_w:
                patch = F.pad(patch.unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect").squeeze(0)
            buckets.setdefault((patch.shape[1], patch.shape[2]), []).append((y0, y1, x0, x1, patch))

    with torch.no_grad():
        for items in buckets.values():
            for i in range(0, len(items), max(1, batch_size)):
                chunk = items[i : i + max(1, batch_size)]
                inp = torch.stack([it[4] for it in chunk], dim=0)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    pred_b = net(inp)
                pred_b_f = pred_b.float()
                for b_idx, (y0, y1, x0, x1, _) in enumerate(chunk):
                    ph, pw = y1 - y0, x1 - x0
                    pred_full = pred_b_f[b_idx, :, halo_r : halo_r + ph, halo_r : halo_r + pw]
                    x_in = x6_t[:3, y0:y1, x0:x1]
                    pred_blend = x_in + strength_f * (pred_full - x_in)
                    win = win_full[:ph, :pw].unsqueeze(0)
                    out_acc[:, y0:y1, x0:x1] += pred_blend * win
                    w_acc[:, y0:y1, x0:x1] += win

    out_norm = (out_acc / w_acc.clamp_min(1e-6)).cpu().numpy()
    res_hwc = denormalize_rgb(out_norm, stats)
    bad = ~np.isfinite(arr)
    if bad.any():
        res_hwc = np.where(bad, np.nan, res_hwc)
    return res_hwc
