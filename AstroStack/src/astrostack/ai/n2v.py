"""Self-supervised Noise2Void denoiser for AstroStack.

No ground truth needed: the model trains on the user's OWN stack — Noise2Void
blind-spot masking (replace the centre pixel of each patch with a random
neighbour, predict the original) makes the network learn noise statistics
instead of copying signal.  Exported to ONNX so inference needs no torch.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = Path.home() / ".astrostack" / "models"
MODEL_NAME = "noise2astro_n2v.onnx"


def _tiny_unet():
    """3-level U-Net, 16/32/64 channels — small enough for CPU training."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class TinyUNet(nn.Module):
        def __init__(self, ch=3):
            super().__init__()
            self.e1 = Block(ch, 16)
            self.e2 = Block(16, 32)
            self.e3 = Block(32, 64)
            self.pool = nn.MaxPool2d(2)
            self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.d2 = Block(64, 32)
            self.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.d1 = Block(32, 16)
            self.out = nn.Conv2d(16, ch, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            b = self.e3(self.pool(e2))
            d2 = self.d2(torch.cat([self.u2(b), e2], dim=1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
            return self.out(d1)

    return TinyUNet()


def train_n2v(
    stack_path: Path,
    out_path: Path | None = None,
    iterations: int = 400,
    batch: int = 8,
    crop: int = 128,
    seed: int = 0,
) -> Path:
    """Train N2V on crops of a linear stack and export ONNX.

    The stack is channels-first (3, H, W) float32; crops are normalised by
    a robust per-crop scale so the network sees unit-order inputs.
    """
    import time as _time

    import torch
    from astropy.io import fits

    data = fits.getdata(stack_path).astype(np.float32)
    if data.ndim == 3 and data.shape[0] == 3:
        data = np.moveaxis(data, 0, -1)
    # Stage-0 guard: mono/2D stacks used to crash at the blind-spot
    # broadcast (`shifted[my, mx] = pn[ny, nx]` with 2-D patches).
    # Reject loud — N2V is an RGB-only denoiser.
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(
            "N2V training requires an RGB stack (3, H, W) or (H, W, 3); "
            f"got shape {data.shape}"
        )
    n_nonfinite = int(
        np.isnan(data).sum() + np.isposinf(data).sum() + np.isneginf(data).sum()
    )
    if n_nonfinite:
        logger.warning(
            "N2V training stack contains %d non-finite pixels — zero-filled",
            n_nonfinite,
        )
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = data.shape[:2]
    rng = np.random.default_rng(seed)
    # FIXED global scale — inference must normalise identically, so it is
    # stored in a sidecar JSON next to the ONNX model.
    scale = max(float(np.percentile(np.abs(data), 99.9)), 1e-6)

    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    except Exception:  # pragma: no cover - platform-dependent
        logger.warning("N2V deterministic algorithms unavailable on this build")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = _tiny_unet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    losses = []
    t0 = _time.time()
    logger.info("N2V training on %s", device)

    for it in range(iterations):
        imgs = np.empty((batch, 3, crop, crop), dtype=np.float32)
        targets = np.empty_like(imgs)
        for b in range(batch):
            y = rng.integers(0, h - crop)
            x = rng.integers(0, w - crop)
            patch = data[y:y + crop, x:x + crop]
            pn = patch / scale
            # Noise2Void blind spot: mask a scatter of pixels, replace each
            # with a random neighbour's value, target = original.
            mask = rng.random((crop, crop)) < 0.02
            shifted = pn.copy()
            my, mx_ = np.nonzero(mask)
            dy = rng.integers(-2, 3, size=len(my))
            dx = rng.integers(-2, 3, size=len(my))
            for k in range(len(my)):
                ny = int(np.clip(my[k] + dy[k], 0, crop - 1))
                nx = int(np.clip(mx_[k] + dx[k], 0, crop - 1))
                shifted[my[k], mx_[k]] = pn[ny, nx]
            imgs[b] = np.moveaxis(shifted, -1, 0)
            targets[b] = np.moveaxis(pn, -1, 0)

        x = torch.from_numpy(imgs).to(device)
        y_true = torch.from_numpy(targets).to(device)
        # loss only on the blind spots (the network could otherwise copy)
        blind = (x != y_true).any(dim=1, keepdim=True)
        pred = net(x)
        loss = ((pred - y_true) ** 2 * blind.float()).sum() / blind.float().sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if (it + 1) % 100 == 0:
            logger.info("N2V iter %d/%d loss %.4f (%.0fs)",
                        it + 1, iterations, float(loss), _time.time() - t0)

    out_path = Path(out_path) if out_path else MODEL_DIR / MODEL_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    Path(out_path).with_suffix(".json").write_text(
        json.dumps({"scale": scale, "iterations": iterations,
                    "source": str(stack_path), "seed": seed,
                    "device": device, "non_finite_replaced": n_nonfinite,
                    "opset": 17}), encoding="utf-8"
    )
    dummy = torch.zeros(1, 3, 256, 256, device=next(net.parameters()).device)
    torch.onnx.export(
        net.eval(), dummy, str(out_path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "h", 3: "w"},
                      "output": {0: "batch", 2: "h", 3: "w"}},
        opset_version=17, do_constant_folding=True,
        dynamo=False,  # legacy TorchScript exporter — no onnxscript dep
    )
    logger.info("N2V ONNX exported to %s", out_path)
    return out_path


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    stack = Path(sys.argv[1])
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    print(train_n2v(stack, iterations=iters))
