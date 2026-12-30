"""RTX 5060 GPU Training & Checkpoint Selection for AP-36b v2 NAFNetLight (Wide-ERF + On-the-Fly Synth)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from starless_lab_v1.eval_starless_gate import (
    DualRangeONNXSeparator,
    benchmark_4k_onnx_throughput,
    evaluate_nine_gates,
    measure_onnx_cuda_fp32_parity,
    measure_tile_seam_512_adu,
)
from starless_lab_v1.losses_starless import StarlessFourLoss
from starless_lab_v1.model_starless import NAFNetLight
from starless_lab_v1.synth_dataset import StarlessSynthDataset, generate_synthetic_sample


def _build_fixed_val_split(
    bank_npz: Path,
    n_samples: int,
    *,
    patch_size: int = 384,
    seed: int = 99000,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build balanced fixed holdout val split (pleiades, cyg52, trapezium, coma, HN, normal)."""
    data = np.load(bank_npz, allow_pickle=False)
    psfs = np.asarray(data["psfs"], dtype=np.float32)
    super_psfs = np.asarray(data["super_psfs"], dtype=np.float32) if "super_psfs" in data.files else None
    psf_tiers = np.asarray(data["tiers"]) if "tiers" in data.files else None
    hns = np.asarray(data["hard_negatives"], dtype=np.float32)

    modes = [
        ("pleiades", False),
        ("cyg52", False),
        ("trapezium", False),
        ("corner_coma", False),
        ("normal", True),
        ("normal", False),
    ]
    val_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n_samples):
        rng = np.random.default_rng(seed + i)
        mode, f_hn = modes[i % len(modes)]
        s = generate_synthetic_sample(
            rng,
            psfs,
            hns,
            patch_size=patch_size,
            psf_tiers=psf_tiers,
            super_psf_bank=super_psfs,
            force_extreme_mode=mode,
            force_galaxy_hn=f_hn,
        )
        val_samples.append(
            (s.input_asinh, s.target_asinh, s.star_mask, s.hard_neg_mask, s.sat_donut_mask)
        )
    return val_samples


def export_model_onnx(
    model: NAFNetLight,
    onnx_path: Path,
    device: torch.device,
    *,
    in_channels: int = 6,
) -> None:
    model_eval = model.eval().to("cpu")
    dummy = torch.zeros((1, int(in_channels), 256, 256), dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model_eval,
        dummy,
        str(tmp_onnx),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )
    tmp_onnx.replace(onnx_path)
    model.to(device)


def run_training(
    *,
    epochs: int = 28,
    n_train: int = 1800,
    n_val: int = 42,
    batch_size: int = 4,
    grad_accum: int = 1,
    num_workers: int = 2,
    patch_size: int = 384,
    lr: float = 5e-4,
    width: int = 20,
    in_channels: int = 6,
    resume: bool = False,
    tag: str = "v2b",
    init_ckpt: Path | None = None,
) -> dict:
    lab_dir = Path(r"D:\tapcode\starless_lab_v1")
    bank_npz = lab_dir / "cache" / "s30pro_psf_and_hn_bank.npz"
    ckpt_dir = lab_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 3 training")

    # Enforce strict IEEE FP32 matmul/conv precision for G8 ONNX parity <= 1e-4
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print(
        f"Building fixed balanced val split ({n_val}, patch={patch_size}) & on-the-fly Dual-Range {in_channels}-ch train ({n_train}/epoch)..."
    )
    t_data0 = time.perf_counter()
    val_samples = _build_fixed_val_split(bank_npz, n_val, patch_size=patch_size, seed=99000)
    train_ds = StarlessSynthDataset(
        bank_npz,
        length=n_train,
        patch_size=patch_size,
        seed=42000,
        deterministic=False,
    )
    print(f"Val split ready in {time.perf_counter() - t_data0:.2f}s.")

    nw = max(0, int(num_workers))
    loader_kw: dict = {
        "batch_size": batch_size,
        "shuffle": True,
        "drop_last": True,
        "pin_memory": (nw > 0),
        "num_workers": nw,
    }
    if nw > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, **loader_kw)

    model = NAFNetLight(in_channels=in_channels, out_channels=3, width=width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"NAFNetLight v2b(in={in_channels}, width={width}, enc={[len(e) for e in model.encoders]}, "
        f"wide_mid={len(model.middle)}, dec={[len(d) for d in model.decoders]}): "
        f"{n_params:,} params on {torch.cuda.get_device_name(0)}"
    )

    criterion = StarlessFourLoss().to(device)
    eta_min_lr = float(min(1e-5, 0.1 * float(lr)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min_lr)

    best_score = -1e9
    best_ckpt = ckpt_dir / f"nafnet_starless_{tag}_best.pt"
    latest_ckpt = ckpt_dir / f"nafnet_starless_{tag}_latest.pt"
    start_epoch = 1
    if init_ckpt is not None and Path(init_ckpt).is_file():
        init_d = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(init_d["model"])
        print(
            f"Initialized {tag} weights from {Path(init_ckpt).name} (ep={init_d.get('epoch', '?')}) -> fresh CosineLR {lr:.2e} -> 1e-5 over {epochs} epochs",
            flush=True,
        )
    elif resume and (latest_ckpt.is_file() or best_ckpt.is_file()):
        if best_ckpt.is_file():
            best_d = torch.load(best_ckpt, map_location=device, weights_only=False)
            best_score = float(best_d.get("score", -1e9))
        res_src = latest_ckpt if latest_ckpt.is_file() else best_ckpt
        res_ckpt = torch.load(res_src, map_location=device, weights_only=False)
        model.load_state_dict(res_ckpt["model"])
        ep_done = int(res_ckpt.get("epoch", 0))
        start_epoch = ep_done + 1
        cur_lr = float(eta_min_lr + 0.5 * (lr - eta_min_lr) * (1.0 + np.cos(np.pi * ep_done / max(epochs, 1))))
        for pg in optimizer.param_groups:
            pg["initial_lr"] = float(lr)
            pg["lr"] = cur_lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=eta_min_lr, last_epoch=ep_done
        )
        print(f"Resumed {tag} from {res_src.name} epoch {ep_done} (best_score={best_score:.2f}, lr={scheduler.get_last_lr()[0]:.2e})", flush=True)
    history = []

    accum_steps = max(1, int(grad_accum))
    for ep in range(start_epoch, epochs + 1):
        torch.cuda.empty_cache()
        model.train()
        train_ds.set_epoch(ep)
        t_ep0 = time.perf_counter()
        ep_losses: dict[str, float] = {
            "total": 0.0,
            "charb": 0.0,
            "grad": 0.0,
            "chroma": 0.0,
            "zero_neg": 0.0,
            "tex": 0.0,
            "display": 0.0,
            "ridge": 0.0,
            "core_floor": 0.0,
        }
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            bx = batch["input"].to(device, non_blocking=True)
            bt = batch["target"].to(device, non_blocking=True)
            bs = batch["star_mask"].to(device, non_blocking=True)
            bh = batch["hard_neg_mask"].to(device, non_blocking=True)
            ba = batch["star_apron_mask"].to(device, non_blocking=True)
            bd = batch["sat_donut_mask"].to(device, non_blocking=True)

            k_rot = int(np.random.randint(0, 4))
            if k_rot:
                bx = torch.rot90(bx, k_rot, dims=(2, 3))
                bt = torch.rot90(bt, k_rot, dims=(2, 3))
                bs = torch.rot90(bs, k_rot, dims=(2, 3))
                bh = torch.rot90(bh, k_rot, dims=(2, 3))
                ba = torch.rot90(ba, k_rot, dims=(2, 3))
                bd = torch.rot90(bd, k_rot, dims=(2, 3))
            if np.random.random() < 0.5:
                bx = torch.flip(bx, dims=(3,))
                bt = torch.flip(bt, dims=(3,))
                bs = torch.flip(bs, dims=(3,))
                bh = torch.flip(bh, dims=(3,))
                ba = torch.flip(ba, dims=(3,))
                bd = torch.flip(bd, dims=(3,))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(bx)
                loss, terms = criterion(pred.float(), bt, bx, bs, bh, star_apron_mask=ba, sat_donut_mask=bd)
            (loss / accum_steps).backward()
            if ((b_idx + 1) % accum_steps == 0) or (b_idx + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for k in ep_losses:
                ep_losses[k] += terms[k]
            steps += 1

        scheduler.step()
        for k in ep_losses:
            ep_losses[k] /= max(steps, 1)
        ep_time = time.perf_counter() - t_ep0

        msg = (
            f"Ep {ep:02d}/{epochs} ({ep_time:.1f}s) | loss={ep_losses['total']:.4f} "
            f"[ch={ep_losses['charb']:.4f} gr={ep_losses['grad']:.4f} dsp={ep_losses['display']:.4f} "
            f"rdg={ep_losses['ridge']:.4f} cr={ep_losses['chroma']:.4f} zn={ep_losses['zero_neg']:.4f}]"
        )

        if ep % 2 == 0 or ep == epochs:
            model.eval()

            def _pt_predict(chw_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    t_in = torch.from_numpy(chw_np[None, ...]).to(device)
                    return model(t_in)[0].cpu().numpy()

            g_res = evaluate_nine_gates(val_samples, _pt_predict)
            donut_val = float(g_res.star_supp_sat_donut) if g_res.star_supp_sat_donut is not None else g_res.star_supp_core_apron
            gate_bonus = (
                (300.0 if g_res.star_supp_core_apron >= 0.985 else 0.0)
                + (300.0 if donut_val >= 0.96 else 0.0)
                + (300.0 if g_res.non_star_psnr_db >= 45.0 else 0.0)
                + (300.0 if g_res.hard_neg_retention >= 0.98 else 0.0)
            )
            score = (
                gate_bonus
                + g_res.psnr_db
                + 0.4 * g_res.non_star_psnr_db
                + 55.0 * g_res.star_supp_core_apron
                + 55.0 * donut_val
                + 45.0 * g_res.hard_neg_retention
                - 120.0 * g_res.chroma_scar
                - 200.0 * g_res.sky_mae
            )
            vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
            msg += (
                f" | VAL PSNR={g_res.psnr_db:.2f}dB nsPSNR={g_res.non_star_psnr_db:.2f}dB "
                f"G4ca={g_res.star_supp_core_apron:.4f} G4dn={donut_val:.4f} "
                f"HN={g_res.hard_neg_retention:.4f} Chr={g_res.chroma_scar:.4f} VRAM={vram_gb:.2f}GB"
            )
            torch.save({"epoch": ep, "model": model.state_dict(), "width": width, "in_channels": in_channels}, latest_ckpt)
            if score > best_score:
                best_score = score
                torch.save({"epoch": ep, "model": model.state_dict(), "width": width, "in_channels": in_channels, "score": score}, best_ckpt)
                msg += " [*BEST*]"
            history.append({"epoch": ep, "losses": ep_losses, "score": score, "fails": g_res.failures})
            torch.cuda.empty_cache()
        print(msg, flush=True)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    onnx_path = ckpt_dir / f"nafnet_starless_{tag}.onnx"
    export_model_onnx(model, onnx_path, device, in_channels=in_channels)
    del model, criterion, optimizer, scheduler
    torch.cuda.empty_cache()

    sep_gpu = DualRangeONNXSeparator(onnx_path, use_gpu=True, use_tf32=0)

    test_hwc = np.moveaxis(val_samples[0][0], 0, -1)
    onnx_parity = measure_onnx_cuda_fp32_parity(onnx_path, test_hwc, tile=256, overlap=32)

    def _pred_full(hwc: np.ndarray) -> np.ndarray:
        return sep_gpu.separate_tiled(hwc, tile=768, overlap=0, bright_repass=False).starless

    def _pred_tiled(hwc: np.ndarray) -> np.ndarray:
        return sep_gpu.separate_tiled(hwc, tile=512, overlap=32, bright_repass=True).starless

    seam_adu = measure_tile_seam_512_adu(_pred_full, _pred_tiled, adu_scale=1000.0, in_channels=in_channels)
    tp_4k_s = benchmark_4k_onnx_throughput(sep_gpu, tile=768, overlap=32, batch_size=1)

    def _onnx_predict_chw(chw_np: np.ndarray) -> np.ndarray:
        hwc = np.moveaxis(chw_np, 0, -1)
        out = sep_gpu.separate_tiled(hwc, tile=patch_size, overlap=32, bright_repass=False).starless
        return np.moveaxis(out, -1, 0)

    final_gates = evaluate_nine_gates(
        val_samples,
        _onnx_predict_chw,
        onnx_parity_err=onnx_parity,
        throughput_4k_s=tp_4k_s,
        seam_512_adu=seam_adu,
    )
    report = {
        "tag": tag,
        "best_epoch": int(ckpt["epoch"]),
        "onnx_path": str(onnx_path),
        "n_params": int(n_params),
        "patch_size": int(patch_size),
        "in_channels": int(in_channels),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3),
        "gates": {
            "passed": final_gates.passed,
            "energy_err": final_gates.energy_err,
            "psnr_db": final_gates.psnr_db,
            "non_star_psnr_db": final_gates.non_star_psnr_db,
            "ssim": final_gates.ssim,
            "star_suppression": final_gates.star_suppression,
            "star_supp_core_apron": final_gates.star_supp_core_apron,
            "star_supp_sat_donut": final_gates.star_supp_sat_donut,
            "sky_mae": final_gates.sky_mae,
            "hard_neg_retention": final_gates.hard_neg_retention,
            "chroma_scar": final_gates.chroma_scar,
            "onnx_cuda_parity": final_gates.onnx_cuda_parity,
            "throughput_4k_s": final_gates.throughput_4k_s,
            "seam_512_adu": final_gates.seam_512_adu,
            "failures": final_gates.failures,
        },
    }
    (ckpt_dir / f"gate_report_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== FINAL {tag} ONNX GATE REPORT ===")
    print(json.dumps(report["gates"], indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--n-train", type=int, default=1800)
    p.add_argument("--n-val", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=384)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--in-channels", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag", type=str, default="v2b")
    p.add_argument("--init-ckpt", type=Path, default=None)
    args = p.parse_args()
    run_training(
        epochs=args.epochs,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        patch_size=args.patch_size,
        lr=args.lr,
        width=args.width,
        in_channels=args.in_channels,
        resume=args.resume,
        tag=args.tag,
        init_ckpt=args.init_ckpt,
    )


if __name__ == "__main__":
    main()
