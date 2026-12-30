"""Balanced-object trainer for Alcyone v10 (Research Card 166).

Key training design (2026-12-01 locks):
  - Object-balanced batch sampling across 4 distinct groups:
      * 25% NGC 7023 (S50 1080p BB dark dust)
      * 25% M 33     (S30 Pro 4K BB galaxy + HII)
      * 25% M 16     (S30 Pro 4K LP emission + dark pillars)
      * 25% SYNTH_10P (real S30 Pro 4K outer-sky noise from Comet 10P + clean
        synthetic 1.2s-4s faint dust wisps & bright >20s stars with exact GT)
    This prevents 40 NGC 7023 files vs 14 M 33 vs 14 M 16 from biasing weights.
  - Strict separation: reads ONLY pairs marked ``split == "train"`` from
    ``D:/tmp/alcyone_lab_v10/pairs/train/`` (never touches holdout M45/NGC7293).
  - Exports PyTorch checkpoint + ONNX (opset 17) + ``normalisation: "noise_conditioned_v10"``
    JSON sidecar.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
import cv2
import torch
from torch.utils.data import DataLoader, Dataset

_LAB_PARENT = Path(__file__).resolve().parent.parent
if str(_LAB_PARENT) not in sys.path:
    sys.path.insert(0, str(_LAB_PARENT))
_REPO_SRC = Path("D:/tapcode/AstroStack/src")
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from alcyone_lab_v10.losses_v10 import AlcyoneV10Loss  # noqa: E402
from alcyone_lab_v10.model_v10 import (  # noqa: E402
    AlcyoneV10Net,
    PreprocessStats,
    build_6ch_input,
    compute_soft_star_protect_mask,
)

logger = logging.getLogger("alcyone_lab_v10.train")

GROUPS = ("NGC7023", "M33", "M16", "SYNTH_10P")


def _extract_pure_real_noise_patch(
    patch_hwc: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Isolate real spatially correlated sky stack noise by clipping out real stars."""
    arr = np.asarray(patch_hwc, dtype=np.float32).copy()
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    med_l = float(np.median(lum))
    mad_l = float(1.4826 * np.median(np.abs(lum - med_l)))
    mad_l = max(mad_l, 0.5)

    # Mask anything > 3.8 sigma (real stars in 10P patch) and fill from sky noise pool
    star_mask = (lum - med_l) > 3.8 * mad_l
    if star_mask.any():
        star_mask = ndimage.binary_dilation(star_mask, iterations=4)
    sky_mask = ~star_mask
    if sky_mask.sum() < 256:
        noise = rng.normal(0.0, mad_l, size=arr.shape).astype(np.float32)
        return noise, mad_l

    noise = np.empty_like(arr)
    for c in range(3):
        ch = arr[..., c]
        sky_med_c = float(np.median(ch[sky_mask]))
        res = ch - sky_med_c
        if star_mask.any():
            sky_vals = res[sky_mask]
            fill_idx = rng.integers(0, sky_vals.size, size=int(star_mask.sum()))
            res[star_mask] = sky_vals[fill_idx]
        # Remove subtle large-scale sky dome so residual noise is strictly zero-mean
        bg = ndimage.gaussian_filter(res, sigma=24.0)
        noise[..., c] = res - bg
    return noise.astype(np.float32), mad_l


def make_synthetic_faint_dust_sample(
    noise_patches: Sequence[np.ndarray],
    crop_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Create paired (noisy_input_hwc, clean_gt_hwc) on real S30 Pro 4K stack noise.

    Injects:
      - Multi-scale smooth faint wisps/dust lanes at 1.2..4.0 sigma above sky
      - Random stars (1..8 stars, 8..180 sigma) to exercise soft star mask + 3-7 px anti-moat
    """
    if noise_patches:
        src = noise_patches[int(rng.integers(0, len(noise_patches)))]
        if src.shape[0] >= crop_size and src.shape[1] >= crop_size:
            y0 = int(rng.integers(0, src.shape[0] - crop_size + 1))
            x0 = int(rng.integers(0, src.shape[1] - crop_size + 1))
            raw_crop = src[y0 : y0 + crop_size, x0 : x0 + crop_size]
        else:
            raw_crop = np.resize(src, (crop_size, crop_size, 3))
        eps_real, sig_real = _extract_pure_real_noise_patch(raw_crop, rng)
    else:
        sig_real = float(rng.uniform(2.5, 6.5))
        raw = rng.normal(0.0, sig_real, size=(crop_size, crop_size, 3)).astype(np.float32)
        eps_real = ndimage.gaussian_filter(raw, sigma=(0.8, 0.8, 0.0))

    # Optional scale jitter (0.7x..1.5x) so network sees diverse SNR levels
    snr_scale = float(rng.uniform(0.7, 1.4))
    eps = eps_real * snr_scale
    sig = max(0.5, sig_real * snr_scale)

    yy, xx = np.indices((crop_size, crop_size), dtype=np.float32)
    clean = np.zeros((crop_size, crop_size, 3), dtype=np.float32)

    # 1. Faint extended nebulosity / dark dust wisps at 1.2s..4.0s
    n_wisps = int(rng.integers(2, 5))
    for _ in range(n_wisps):
        cy = float(rng.uniform(0.1 * crop_size, 0.9 * crop_size))
        cx = float(rng.uniform(0.1 * crop_size, 0.9 * crop_size))
        sx = float(rng.uniform(18.0, 65.0))
        sy = float(rng.uniform(12.0, 50.0))
        theta = float(rng.uniform(0.0, np.pi))
        dx = xx - cx
        dy = yy - cy
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        amp_sigma = float(rng.uniform(1.2, 4.0)) * sig
        # Neutral-warm brown dust or LP cyan/red color mixture
        color = rng.uniform(0.65, 1.25, size=3).astype(np.float32)
        color /= float(np.mean(color))
        blob = amp_sigma * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
        for c in range(3):
            clean[..., c] += blob * color[c]

    # 1b. Wide-diameter (20-80 px) faint halos & LP emission shells/rings (1.5s..4.0s)
    # Compensates for limited real LP pairs (M 16) and mimics Helix/Pleiades outer shells.
    n_shells = int(rng.integers(1, 4))
    for _ in range(n_shells):
        cy = float(rng.uniform(0.15 * crop_size, 0.85 * crop_size))
        cx = float(rng.uniform(0.15 * crop_size, 0.85 * crop_size))
        diam_px = float(rng.uniform(20.0, 80.0))
        rad_px = 0.5 * diam_px
        ellip = float(rng.uniform(0.75, 1.25))
        rr = np.sqrt(((xx - cx) * ellip) ** 2 + ((yy - cy) / ellip) ** 2)
        amp_shell = float(rng.uniform(1.5, 4.0)) * sig
        if rng.random() < 0.55:
            # Planetary / HII emission ring-shell + soft inner fill
            shell_w = max(4.0, 0.28 * rad_px)
            prof_s = np.exp(-0.5 * ((rr - rad_px) / shell_w) ** 2) + 0.35 * np.exp(
                -0.5 * (rr / max(rad_px, 4.0)) ** 2
            )
            prof_s /= max(float(prof_s.max()), 1e-6)
        else:
            # Broad flat-topped halo / reflection envelope
            prof_s = 1.0 / (1.0 + (rr / max(rad_px, 4.0)) ** 3)
        palette_pick = float(rng.random())
        if palette_pick < 0.35:
            s_col = np.array([1.35, 0.65, 0.60], dtype=np.float32)  # H-alpha warm outer rim
        elif palette_pick < 0.70:
            s_col = np.array([0.55, 1.15, 1.10], dtype=np.float32)  # OIII teal/blue shell
        else:
            s_col = np.array([0.80, 0.98, 1.25], dtype=np.float32)  # Broadband reflection halo
        s_col /= float(0.2126 * s_col[0] + 0.7152 * s_col[1] + 0.0722 * s_col[2])
        for c in range(3):
            clean[..., c] += (amp_shell * prof_s) * s_col[c]

    # 2. Clean synthetic stars (including bright >25s embedded stars for anti-moat training)
    n_stars = int(rng.integers(2, 9))
    for i in range(n_stars):
        sy = float(rng.uniform(12.0, crop_size - 12.0))
        sx = float(rng.uniform(12.0, crop_size - 12.0))
        fwhm_sig = float(rng.uniform(1.2, 2.0))
        amp = float(rng.uniform(25.0, 180.0) if i == 0 else rng.uniform(8.0, 60.0)) * sig
        temp = float(rng.uniform(0.8, 1.25))
        s_rgb = np.array([temp, 1.0, 2.0 - temp], dtype=np.float32)
        prof = amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * fwhm_sig * fwhm_sig))
        for c in range(3):
            clean[..., c] += prof * s_rgb[c]

    noisy = (clean + eps).astype(np.float32)
    return noisy, clean.astype(np.float32)


class BalancedObjectBatchDataset(Dataset):
    """Object-balanced dataset across NGC7023 / M33 / M16 / SYNTH_10P.

    Prevents imbalance in `.npz` file count (40 vs 14 vs 14) from skewing weights.
    """

    def __init__(
        self,
        train_pair_dir: Path,
        noise_bank_dir: Path,
        *,
        crop_size: int = 256,
        steps_per_epoch: int = 256,
        batch_size: int = 8,
        seed: int = 20261201,
        max_cached_pairs: int = 16,
    ) -> None:
        self.crop_size = int(crop_size)
        self.total_samples = int(steps_per_epoch) * int(batch_size)
        self.seed = int(seed)
        self.max_cached_pairs = int(max_cached_pairs)

        self.group_files: dict[str, list[Path]] = {"NGC7023": [], "M33": [], "M16": []}
        if Path(train_pair_dir).exists():
            for p in sorted(Path(train_pair_dir).glob("*.npz")):
                name = p.name
                for g in ("NGC7023", "M33", "M16"):
                    if name.startswith(g + "_"):
                        self.group_files[g].append(p)
                        break

        self.noise_patches: list[np.ndarray] = []
        if Path(noise_bank_dir).exists():
            for npz in sorted(Path(noise_bank_dir).glob("comet10p_patches_*.npz")):
                with np.load(npz) as z:
                    arr = z["patches"]
                    for k in range(arr.shape[0]):
                        self.noise_patches.append(np.asarray(arr[k], dtype=np.float32))

        self.active_groups = [g for g in ("NGC7023", "M33", "M16") if self.group_files[g]]
        # Always include SYNTH_10P (uses Comet10P real noise if built, else calibrated fallback)
        self.active_groups.append("SYNTH_10P")
        if not self.active_groups:
            raise RuntimeError(f"No training data found under {train_pair_dir}")

        self._cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray, PreprocessStats, np.ndarray]] = (
            OrderedDict()
        )
        # Keep active window of 1 file per object group rotated smoothly every 4 steps
        # so DataLoader avoids disk/cache thrashing while preserving strict 25% balance.
        self._active_file_per_group: dict[str, tuple[int, Path]] = {}
        logger.info(
            "BalancedObjectBatchDataset: groups=%s | counts=%s | 10P_patches=%d",
            self.active_groups,
            {g: len(v) for g, v in self.group_files.items()},
            len(self.noise_patches),
        )

    def __len__(self) -> int:
        return self.total_samples

    def _load_pair_normalized(
        self, path: Path
    ) -> tuple[np.ndarray, np.ndarray, PreprocessStats, np.ndarray]:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]

        with np.load(path) as z:
            a_hwc = np.asarray(z["input_a"], dtype=np.float32)
            b_hwc = np.asarray(z["target_b"], dtype=np.float32)

        x6, stats, _ = build_6ch_input(a_hwc)
        # Align Target B macro sky dome (~96 px) onto Input A:
        # Since true astronomical signal S(x,y) is identical in scale-locked A and B,
        # K_96*A - K_96*B cancels S(x,y) identically and removes ONLY differential
        # multi-session sky gradient / Alt-Az border rotation dome + zero-point offset.
        h_f, w_f = b_hwc.shape[0], b_hwc.shape[1]
        b_norm = np.empty((3, h_f, w_f), dtype=np.float32)
        ds_w, ds_h = max(16, w_f // 4), max(16, h_f // 4)
        dome_sig = 24.0 if max(h_f, w_f) >= 1024 else 12.0
        for c in range(3):
            a_ch = np.where(np.isfinite(a_hwc[..., c]), a_hwc[..., c], stats.med_rgb[c]).astype(np.float32)
            b_ch = np.where(np.isfinite(b_hwc[..., c]), b_hwc[..., c], stats.med_rgb[c]).astype(np.float32)
            # 5x5 median pre-filter kills Poisson right-tail skew & star cores before macro dome fit
            a_med5 = cv2.medianBlur(a_ch, 5)
            b_med5 = cv2.medianBlur(b_ch, 5)
            a_ds = cv2.resize(a_med5, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            b_ds = cv2.resize(b_med5, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            da = cv2.resize(cv2.GaussianBlur(a_ds, (0, 0), sigmaX=dome_sig), (w_f, h_f), interpolation=cv2.INTER_LINEAR)
            db = cv2.resize(cv2.GaussianBlur(b_ds, (0, 0), sigmaX=dome_sig), (w_f, h_f), interpolation=cv2.INTER_LINEAR)
            b_aligned = b_ch - db + da
            b_norm[c] = (b_aligned - stats.med_rgb[c]) / max(stats.sigma_rgb[c], 1e-3)

        item = (x6, b_norm, stats)
        self._cache[path] = item
        while len(self._cache) > self.max_cached_pairs:
            self._cache.popitem(last=False)
        return item

    def _augment_pair(
        self, x6: np.ndarray, tgt: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        k = int(rng.integers(0, 4))
        if k:
            x6 = np.rot90(x6, k=k, axes=(1, 2))
            tgt = np.rot90(tgt, k=k, axes=(1, 2))
        if rng.random() < 0.5:
            x6 = x6[:, :, ::-1]
            tgt = tgt[:, :, ::-1]
        return np.ascontiguousarray(x6, dtype=np.float32), np.ascontiguousarray(tgt, dtype=np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 7919)
        # Strict equal probability across all active object groups (balanced!)
        group = self.active_groups[idx % len(self.active_groups)]

        if group == "SYNTH_10P":
            noisy_hwc, clean_hwc = make_synthetic_faint_dust_sample(
                self.noise_patches, self.crop_size, rng
            )
            x6, stats, _ = build_6ch_input(noisy_hwc)
            tgt = np.empty((3, self.crop_size, self.crop_size), dtype=np.float32)
            for c in range(3):
                tgt[c] = (clean_hwc[..., c] - stats.med_rgb[c]) / max(stats.sigma_rgb[c], 1e-3)
            x6, tgt = self._augment_pair(x6, tgt, rng)
            return torch.from_numpy(x6), torch.from_numpy(tgt)

        files = self.group_files[group]
        # Reuse the same cached pair across 128 draws (16 batches) before rotating
        # so 4K preprocessing amortizes cleanly while preserving 25% balance/batch.
        epoch_window = idx // 128
        prev = self._active_file_per_group.get(group)
        if prev is None or prev[0] != epoch_window:
            f_rng = np.random.default_rng(self.seed + epoch_window * 997 + hash(group) % 1000)
            fpath = files[int(f_rng.integers(0, len(files)))]
            self._active_file_per_group[group] = (epoch_window, fpath)
        else:
            fpath = prev[1]
        x6_full, tgt_full, _ = self._load_pair_normalized(fpath)
        _, h, w = x6_full.shape
        cs = self.crop_size

        # Bias 60% toward informative structure (stars/nebulosity) and 40% uniform random
        for _ in range(5):
            y0 = int(rng.integers(0, max(1, h - cs + 1)))
            x0 = int(rng.integers(0, max(1, w - cs + 1)))
            crop_x6 = x6_full[:, y0 : y0 + cs, x0 : x0 + cs]
            crop_tgt = tgt_full[:, y0 : y0 + cs, x0 : x0 + cs]
            if rng.random() < 0.4 or float(np.std(crop_tgt)) > 1.2:
                break

        x6_aug, tgt_aug = self._augment_pair(crop_x6, crop_tgt, rng)
        return torch.from_numpy(x6_aug), torch.from_numpy(tgt_aug)


def export_onnx_with_sidecar(
    net: AlcyoneV10Net,
    onnx_path: Path,
    meta: dict[str, Any],
) -> None:
    """Export AlcyoneV10Net to ONNX opset 17 + JSON contract sidecar."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    net_cpu = net.eval().to("cpu")
    dummy = torch.randn(1, 6, 256, 256, dtype=torch.float32)
    tmp_onnx = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        net_cpu,
        dummy,
        str(tmp_onnx),
        input_names=["input_6ch"],
        output_names=["denoised_rgb_norm"],
        dynamic_axes={
            "input_6ch": {0: "batch", 2: "height", 3: "width"},
            "denoised_rgb_norm": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    os.replace(tmp_onnx, onnx_path)

    sidecar = {
        "model": "AlcyoneV10Net",
        "version": "10.0",
        "normalisation": "noise_conditioned_v10",
        "in_channels": 6,
        "residual_scale": net.residual_scale,
        "default_strength": 0.85,
        **meta,
    }
    side_path = onnx_path.with_suffix(".json")
    tmp_side = side_path.with_suffix(".json.tmp")
    tmp_side.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    os.replace(tmp_side, side_path)


def train(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    logger.info("Training Alcyone v10 on device=%s", device)

    ds = BalancedObjectBatchDataset(
        args.data_dir / "pairs" / "train",
        args.data_dir / "noise_bank_10p",
        crop_size=args.crop_size,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    net = AlcyoneV10Net(in_channels=6, base_ch=args.base_ch, residual_scale=4.0).to(device)
    criterion = AlcyoneV10Loss()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * args.steps_per_epoch)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = args.out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        net.train()
        ds.seed = args.seed + epoch * 100003
        t0 = time.perf_counter()
        sums: dict[str, float] = {"total": 0.0, "base": 0.0, "d9": 0.0, "moat": 0.0, "chroma": 0.0, "grain": 0.0}
        n_steps = 0

        for step_idx, (x6, tgt) in enumerate(dl, 1):
            x6 = x6.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = net(x6)
                loss, terms = criterion(pred, x6, tgt)

            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

            sums["total"] += float(loss.detach())
            for k, v in terms.items():
                sums[k] += v
            n_steps += 1
            if step_idx % max(1, args.steps_per_epoch // 4) == 0:
                logger.info(
                    "Epoch %d [%d/%d] loss=%.4f (base=%.4f d9=%.4f moat=%.4f chr=%.4f gr=%.4f)",
                    epoch,
                    step_idx,
                    len(dl),
                    sums["total"] / n_steps,
                    sums["base"] / n_steps,
                    sums["d9"] / n_steps,
                    sums["moat"] / n_steps,
                    sums["chroma"] / n_steps,
                    sums["grain"] / n_steps,
                )

        dt = time.perf_counter() - t0
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        )
        ep_stat = {
            "epoch": epoch,
            "wall_s": round(dt, 2),
            "peak_vram_mb": round(peak_mb, 1),
            **{k: round(v / max(1, n_steps), 5) for k, v in sums.items()},
        }
        history.append(ep_stat)
        logger.info("Epoch %d summary: %s", epoch, ep_stat)

        if args.save_every > 0 and (epoch % args.save_every == 0 or epoch == args.epochs):
            ep_ckpt = ckpt_dir / f"alcyone_v10_ep{epoch:02d}.pt"
            tmp_ep = ep_ckpt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": net.state_dict(),
                    "base_ch": args.base_ch,
                    "residual_scale": net.residual_scale,
                    "epoch": epoch,
                    "history": list(history),
                },
                tmp_ep,
            )
            os.replace(tmp_ep, ep_ckpt)
            ep_onnx = ckpt_dir / f"alcyone_v10_ep{epoch:02d}.onnx"
            export_onnx_with_sidecar(
                net,
                ep_onnx,
                meta={"epoch": epoch, "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch, "history": list(history)},
            )
            # export_onnx_with_sidecar moves net to CPU; restore back to training device!
            net.to(device)
            logger.info("Saved milestone checkpoint: %s", ep_ckpt)

    ckpt_path = ckpt_dir / "alcyone_v10.pt"
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": net.state_dict(),
            "base_ch": args.base_ch,
            "residual_scale": net.residual_scale,
            "history": history,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    onnx_path = ckpt_dir / "alcyone_v10.onnx"
    export_onnx_with_sidecar(
        net,
        onnx_path,
        meta={"epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch, "history": history},
    )
    return {"ckpt": str(ckpt_path), "onnx": str(onnx_path), "history": history}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Alcyone v10 balanced trainer")
    ap.add_argument("--data-dir", type=Path, default=Path("D:/tmp/alcyone_lab_v10"))
    ap.add_argument("--out-dir", type=Path, default=Path("D:/tmp/alcyone_lab_v10/checkpoints"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--base-ch", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Run 1 quick epoch for smoke check")
    args = ap.parse_args(argv)

    if args.smoke:
        args.epochs = 1
        args.steps_per_epoch = min(args.steps_per_epoch, 24)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train(args)
    logger.info("Training complete: %s", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
