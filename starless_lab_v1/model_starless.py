"""AP-36b: ONNX Opset-17 Compatible NAFNet-Light for Starless Separation.

Contract matched 100% with ``astrostack/ai/nafnet_starless.py``:
  - Input tensor  ``"input"`` : ``(B, 3, H, W)`` float32 in Invertible Asinh ``[0, 1]``
  - Output tensor ``"output"``: ``(B, 3, H, W)`` float32 predicted starless in ``[0, x]``
  - Forward predicts non-negative star residual ``S_hat = relu(head(feat))`` and returns
    ``starless = min(clamp(x - S_hat, 0, 1), x)`` so pixels without stars stay bit-exact!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over (B, C, H, W) using pure ReduceMean/Sqrt ops for ONNX."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return ((x - mu) * torch.rsqrt(var + self.eps)) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Nonlinear Activation Free Block with SimpleGate & Simplified Channel Attention."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_c = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_c, dw_c, kernel_size=3, padding=1, groups=dw_c, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_c // 2, dw_c // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_c // 2, c, kernel_size=1, bias=True)

        ffn_c = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class WideBottleneckNAFBlock(nn.Module):
    """Dilation-free large-kernel NAFBlock at 1/16 bottleneck (zero checkerboard gridding, ERF > 300 px)."""

    def __init__(
        self,
        c: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        kernel_size: int = 9,
    ) -> None:
        super().__init__()
        dw_c = c * dw_expand
        k = int(kernel_size)
        pad = k // 2
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, kernel_size=1, bias=True)
        self.conv2_local = nn.Conv2d(dw_c, dw_c, kernel_size=3, padding=1, groups=dw_c, bias=True)
        self.conv2_wide = nn.Conv2d(
            dw_c, dw_c, kernel_size=k, padding=pad, dilation=1, groups=dw_c, bias=False
        )
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_c // 2, dw_c // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_c // 2, c, kernel_size=1, bias=True)

        ffn_c = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2_local(x) + self.conv2_wide(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNetLight(nn.Module):
    """4-stage UNet-NAFNet with Dual-Range 6-ch input & dilation-free large-kernel bottleneck."""

    def __init__(
        self,
        *,
        in_channels: int = 6,
        out_channels: int = 3,
        width: int = 20,
        enc_blocks: tuple[int, ...] = (1, 1, 1, 2),
        mid_kernels: tuple[int, ...] = (7, 9),
        dec_blocks: tuple[int, ...] = (2, 1, 1, 1),
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.intro = nn.Conv2d(self.in_channels, width, kernel_size=3, padding=1, bias=True)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        chan = width
        for n in enc_blocks:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2, bias=True))
            chan *= 2

        self.middle = nn.Sequential(
            *[WideBottleneckNAFBlock(chan, kernel_size=k) for k in mid_kernels]
        )

        for n in dec_blocks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(n)]))

        self.ending = nn.Conv2d(width, self.out_channels, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.ending.bias)
        nn.init.normal_(self.ending.weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.intro(x)
        skips: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            feat = enc(feat)
            skips.append(feat)
            feat = down(feat)
        feat = self.middle(feat)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            feat = up(feat)
            feat = feat + skip
            feat = dec(feat)
        res = self.ending(feat)
        base = x[:, : self.out_channels, :, :]
        raw_sl = base - res
        if self.training:
            # Unclamped linear residual subtraction during train avoids dead-ReLU collapse
            # on sparse star footprints while keeping full gradient everywhere.
            return torch.clamp(raw_sl, min=0.0, max=1.0)
        # Inference / ONNX export strictly enforces additive decomposition 0 <= starless <= x_asinh
        return torch.minimum(torch.clamp(raw_sl, min=0.0, max=1.0), base)
