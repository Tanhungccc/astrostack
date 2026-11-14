#!/usr/bin/env python
"""Alcyone trainer — card 56 orchestrator.

Pipeline (2 stages):
1. synthetic pretrain on ``synth_noise.synth_crops`` (anomalies ON,
   ground-truth masks -> loss weight maps);
2. real fine-tune on a linear master stack (50x NGC7293 etc.).

Gates wired in (card 56 §2.6/§2.7, §8):
- finite loss / grad-norm telemetry every step, NaN abort with dump;
- canary-in-loop (injection recovery at 8/16/32/64 ADU) logged every
  1000 iterations — DIAGNOSTICS ONLY (D3 retired the 8-ADU assertion; the
  shipping gate is the FPR-calibrated G1–G7 battery);
- deterministic seeds (torch + numpy), atomic checkpoint/resume
  (--ckpt-every / --resume), live progress (--status-every → status.json
  + status.jsonl, watch with scripts/watch_training.py);
- ONNX export (legacy exporter, opset 17, dynamic axes) with sidecar
  {scale, source, seed, w_flux, w_kd, teacher, version, sha256};
- optional post-export battery (--run-battery) via subprocess call to
  scripts/bench_denoise_battery.py.

Usage:
    py -3.13 scripts/train_alcyone.py --real-stack path/to/master.fits \
        --out-dir ~/.astrostack/models --pretrain-iters 20000 \
        --real-iters 15000 --teacher path/to/swinir.safetensors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("train_alcyone")

VERSION = "alcyone-v1"


def _setup_torch(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    except Exception:  # pragma: no cover - platform-dependent
        logger.warning("torch deterministic algorithms unavailable")


def _mix_synth_gen(seed: int, crop: int, params, flat_params,
                   flat_frac: float):
    """Interleave flat-scene crops (30%) to fight smooth-field over-removal.

    Battery scenes are flat (no gradient/vignette) while the default synth
    distribution always adds them → the net learned to subtract a smooth
    field on flat skies (battery G3 ρ₁ −0.14…−0.21, 2026-11-09).  Flat
    scenes keep stars + noise but drop gradient/vignette, teaching the net
    "flat sky stays flat" (NGHỊ QUẾT 2026-11-09, flat-mix 30%).
    """
    from astrostack.ai.synth_noise import synth_crops

    gen_def = iter(synth_crops(n=10**9, crop=crop, seed=seed, params=params))
    gen_flat = iter(synth_crops(n=10**9, crop=crop, seed=seed + 7,
                                params=flat_params))
    while True:
        if np.random.rand() < flat_frac:
            yield next(gen_flat)
        else:
            yield next(gen_def)


def _batch_from_crops(crops, crop: int, scale: float, device: str,
                      sigma: float = 2.8):
    """Pack crops into σ-standardised (x, y, w) tensors (conference D1).

    Each crop is mapped to z = (frame − sky)/σ; sky is estimated per crop
    (robust median); sigma is the deployment-noise reference.  Flips/rot90
    apply in the standardised domain; intensity jitter re-scales sigma.
    """
    from astrostack.ai.alcyone import master_norm

    n = len(crops)
    x = np.empty((n, 3, crop, crop), dtype=np.float32)
    y = np.empty_like(x)
    w = np.empty((n, 1, crop, crop), dtype=np.float32)
    for i, c in enumerate(crops):
        sky = float(np.median(c.noisy[..., 0]))
        xi = master_norm(c.noisy, sky, sigma)
        yi = master_norm(c.clean, sky, sigma)
        k = np.random.randint(0, 4)
        xi = np.rot90(xi, k)
        yi = np.rot90(yi, k)
        flip = np.random.rand() < 0.5
        if flip:
            xi = xi[:, ::-1]
            yi = yi[:, ::-1]
        jit = np.random.uniform(0.9, 1.1)
        xi *= jit
        yi *= jit
        x[i] = np.moveaxis(xi, -1, 0)
        y[i] = np.moveaxis(yi, -1, 0)
        # The weight map follows the image through EVERY augmentation, not
        # just rot90: a flipped image with an unflipped mask masks the wrong
        # pixels (anomalies leak into the loss, clean pixels are dropped).
        # Measured 2026-11-09: 4/4 cosmic-ray pixels of a test crop leaked
        # for every rot90 k with the old code.
        wi = np.rot90(c.weight[..., 0], k)
        if flip:
            wi = wi[:, ::-1]
        w[i, 0] = wi
    return (torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(w).to(device))


def _load_teacher(path: str | None, device: str):
    if not path:
        return None
    from safetensors.torch import load_file

    state = load_file(path)
    # Any state dict with conv keys is accepted as a feature *source*:
    # we wrap it in a tiny container so forward() can run on a crop.
    from astrostack.ai.alcyone import AlcyoneUNet

    teacher = AlcyoneUNet()
    # Teacher weights may not match student shapes — load as a "teacher
    # projection" only if it fits; otherwise skip with a loud note.
    try:
        teacher.load_state_dict(state)
    except Exception as exc:  # pragma: no cover - teacher shape mismatch
        logger.error("Teacher weights do not fit student: %s", exc)
        raise
    teacher.eval().to(device)
    return teacher


def _canary_recovery(net, scale: float, device: str, seed: int = 0,
                     sigma: float = 2.8) -> dict:
    """Injection-recovery probe on synthetic stars in master-σ units.

    Deterministic centered-star: star of exactly ``amp`` ADU PEAK above sky
    at crop centre (peak-amplitude semantics, see synth_noise); σ-standardised
    input; aperture r=7 + annulus bg; result in ADU ratio.  Diagnostics only
    — the shipping gate is the G1–G7 battery.
    """
    from astrostack.ai.alcyone import master_inv, master_norm
    from astrostack.ai.synth_noise import SynthParams, _moffat_kernel, synth_crops

    crop = 128
    center = crop // 2
    p = SynthParams(star_density=0.0, vignette_depth=0.0,
                    bg_gradient_max=0.0, noise_mode="master_gaussian",
                    master_sigma=sigma)
    yy, xx = np.mgrid[0:crop, 0:crop]
    ap = (xx - center) ** 2 + (yy - center) ** 2 <= 7.0 ** 2
    ann = (xx - center) ** 2 + (yy - center) ** 2 > 10.0 ** 2
    ann &= (xx - center) ** 2 + (yy - center) ** 2 <= 14.0 ** 2

    base = next(synth_crops(n=1, crop=crop, seed=seed, anomalies=False, params=p))
    base_clean = base.clean[..., 0].astype(np.float64)
    kern = _moffat_kernel(3.0, p.moffat_beta, 25)
    kern = kern / kern.max()  # peak-amplitude semantics (match synth_noise)
    k0 = center - 12
    base_clean[k0:k0 + 25, k0:k0 + 25] += kern  # unit star placeholder
    sky = p.bias + p.sky_signal

    out = {}
    net.eval()
    with torch.no_grad():
        for amp in (8, 16, 32, 64):
            clean = base_clean.copy()
            clean[k0:k0 + 25, k0:k0 + 25] += (amp - 1.0) * kern
            noisy = clean + np.random.default_rng(seed + amp).normal(
                0.0, sigma, clean.shape)
            noisy = noisy.astype(np.float32)
            noisy3 = np.repeat(noisy[..., None], 3, axis=-1)
            z = master_norm(noisy3, sky, sigma)
            x = torch.from_numpy(np.moveaxis(z, -1, 0))[None].to(device)
            pred_z = np.moveaxis(net(x)[0].cpu().numpy(), 0, -1)
            pred = master_inv(pred_z, sky, sigma)[..., 0]
            bg_in = float(np.median(noisy[ann]))
            bg_out = float(np.median(pred[ann]))
            sum_in = float((noisy[ap] - bg_in).sum())
            sum_out = float((pred[ap] - bg_out).sum())
            out[str(amp)] = sum_out / max(sum_in, 1e-6)
    return out


def _denormalize(t, scale):
    from astrostack.ai.alcyone import denormalize_crop

    return denormalize_crop(t, scale)


def _save_ckpt(path: Path, net, opt, sched, step: int, stage: str,
               extra: dict | None = None) -> None:
    """Atomic training checkpoint (crash = resume, not restart).

    Written every ``--ckpt-every`` steps.  Atomic via tmp+replace so a crash
    during the write cannot leave a truncated file (the failure mode this
    exists to survive).
    """
    payload = {
        "step": step, "stage": stage,
        "model": net.state_dict(),
        "optim": opt.state_dict(),
        "sched": sched.state_dict(),
        "residual_scale": getattr(net, "residual_scale", 3.0),
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_ckpt(path: Path, net, opt, sched) -> tuple[int, str] | None:
    """Restore weights/optimizer/scheduler; returns (step, stage) or None."""
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = net.load_state_dict(payload["model"], strict=False)
    if missing or unexpected:
        logger.warning("checkpoint shape drift: missing=%s unexpected=%s",
                       list(missing)[:5], list(unexpected)[:5])
    try:
        opt.load_state_dict(payload["optim"])
        sched.load_state_dict(payload["sched"])
    except Exception as exc:  # pragma: no cover - architecture drift
        logger.warning("optimizer/scheduler state not restored: %s", exc)
    logger.info("resumed from %s at step %d (%s)", path, payload["step"],
                payload["stage"])
    return int(payload["step"]), str(payload["stage"])


def _write_status(status_path: Path, payload: dict) -> None:
    """Atomic single-object status file (polled by scripts/watch_training.py).

    Separate from the JSONL history so a watcher can just re-read one small
    file — status must never be expensive enough that the trainer skips it.
    """
    tmp = status_path.with_suffix(status_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def _append_jsonl(path: Path, obj: dict) -> None:
    """Append one JSON line (crash-safe history: partial tail is ignorable)."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def _train_stage(net, opt, sched, gen, steps: int, batch: int, crop: int,
                 scale: float, device: str, flux, teacher, stage: str,
                 telemetry: list, canary_every: int = 1000,
                 teacher_targets: bool = False, sigma: float = 2.8,
                 kernel=None, telemetry_path=None, ckpt_path=None,
                 ckpt_every: int = 2500, start_step: int = 1,
                 status_path=None, history_path=None,
                 status_every: int = 50) -> None:
    from astrostack.ai.alcyone import alcyone_loss

    net.train()
    t0 = time.time()
    stats = None
    for step in range(start_step, steps + 1):
        crops = [next(gen) for _ in range(batch)]
        x, y, w = _batch_from_crops(crops, crop, scale, device, sigma=sigma)
        if teacher_targets:
            # Real-data fine-tune has no clean target: the teacher's output
            # on the same crop is the regression target (distillation-only
            # fine-tune — PAU-style LoRA adaptation).
            assert teacher is not None, "teacher_targets requires --teacher"
            with torch.no_grad():
                y = teacher(x)
            w = torch.ones_like(w)
        pred = net(x)
        loss = alcyone_loss(pred, y, w, flux, teacher=teacher, kernel=kernel)
        # Stage-0 telemetry: finite loss / grad-norm, NaN abort.
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"{stage} step {step}: non-finite loss — aborting (dump)"
            )
        opt.zero_grad()
        loss.backward()
        gn = sum(p.grad.norm().item() ** 2 for p in net.parameters()
                 if p.grad is not None) ** 0.5
        if not math.isfinite(gn):
            raise FloatingPointError(
                f"{stage} step {step}: non-finite grad-norm"
            )
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        telemetry.append({
            "stage": stage, "step": step,
            "loss": loss.detach().item(), "grad_norm": gn,
            "lr": sched.get_last_lr()[0], "t": time.time() - t0,
        })
        if step % canary_every == 0:
            stats = _canary_recovery(net, scale, device, sigma=sigma)
            telemetry.append({"stage": stage, "step": step,
                              "canary": stats})
            logger.info("[%s] step %d canary=%s", stage, step, stats)
        # Live progress (cheap: one small atomic file + one appended line).
        if status_every and step % status_every == 0:
            elapsed = time.time() - t0
            done = step - start_step + 1
            rate = done / elapsed if elapsed > 0 else 0.0
            payload = {
                "stage": stage,
                "step": step,
                "steps_total": steps,
                "pct": round(100.0 * step / max(steps, 1), 2),
                "loss": round(loss.detach().item(), 6),
                "grad_norm": round(gn, 4),
                "lr": sched.get_last_lr()[0],
                "steps_per_sec": round(rate, 3),
                "eta_s": (round((steps - step) / rate) if rate > 0 else None),
                "elapsed_s": round(elapsed, 1),
                "canary": stats,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if status_path:
                _write_status(Path(status_path), payload)
            if history_path:
                _append_jsonl(Path(history_path), payload)
        if telemetry_path and step % 2500 == 0:
            Path(telemetry_path).write_text(
                json.dumps({"stage": stage, "step": step,
                            "loss": loss.detach().item(),
                            "last_canary": stats}, indent=2),
                encoding="utf-8",
            )
        if ckpt_path and ckpt_every and step % ckpt_every == 0:
            _save_ckpt(ckpt_path, net, opt, sched, step, stage,
                       extra={"loss": loss.detach().item()})
    if ckpt_path:
        _save_ckpt(ckpt_path, net, opt, sched, steps, stage,
                   extra={"loss": loss.detach().item(), "final": True})


def _run_battery_hook(out_dir: Path, telemetry: list | None = None,
                      stage: str = "export") -> dict | None:
    """Run the FPR-calibrated G1–G7 battery on the exported ONNX model.

    Invokes scripts/bench_denoise_battery.py as a subprocess (scripts/ is
    not a package, so a direct import would fail).  Requires the model + its
    sidecar to already exist in ``out_dir`` — i.e. post-export only.

    Returns the battery report dict (with ``verdict``) and appends it to the
    run's history file so the viewer can render gate status.  None when the
    ONNX/sidecar are absent or the battery fails loudly.
    """
    onnx_path = out_dir / "alcyone.onnx"
    sidecar_path = out_dir / "alcyone.json"
    report_path = out_dir / "battery.json"
    if not onnx_path.exists() or not sidecar_path.exists():
        logger.warning("battery hook: missing %s or %s — skip",
                       onnx_path, sidecar_path)
        return None

    import sys
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "bench_denoise_battery.py"),
             "--model", str(onnx_path),
             "--sidecar", str(sidecar_path),
             "--seeds", "0", "1", "2",
             "--out", str(report_path)],
            capture_output=True, text=True, timeout=1200,
        )
        if proc.returncode != 0:
            logger.error("battery subprocess failed: %s", proc.stderr[-2000:])
            return None
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - subprocess/env failure
        logger.error("battery hook error: %s", exc)
        return None

    record = {
        "battery_report": report,
        "stage": stage,
        "t": time.time(),
        "sidecar_sha256": hashlib.sha256(
            sidecar_path.read_bytes()).hexdigest()[:16],
    }
    history = out_dir / "status.jsonl"
    if history.exists():
        _append_jsonl(history, record)
    if isinstance(telemetry, list):
        telemetry.append(record)
    logger.info("battery hook verdict: %s", report.get("verdict"))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Alcyone (card 56)")
    ap.add_argument("--real-stack", type=Path, default=None,
                    help="single master (legacy)")
    ap.add_argument("--real-stacks", type=Path, nargs="+", default=None,
                    help="multi-master fine-tune inputs")
    ap.add_argument("--out-dir", type=Path,
                    default=Path.home() / ".astrostack" / "models")
    ap.add_argument("--pretrain-iters", type=int, default=20000)
    ap.add_argument("--real-iters", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w-flux", type=float, default=0.5)
    ap.add_argument("--w-mf", type=float, default=1.0)
    ap.add_argument("--w-kd", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=2.8,
                    help="deployment noise sigma ADU/px (master domain, D1)")
    ap.add_argument("--noise-corr", type=float, default=0.0,
                    help="lag-1 spatial autocorrelation of the synthetic "
                         "master noise (measured on our v3 masters: 0.66-0.76; "
                         "0 keeps the old white-noise behaviour)")
    ap.add_argument("--residual-scale", type=float, default=3.0,
                    help="tanh residual bound in σ units (D2 amended: 1.0 "
                         "left a measured positive floor on +2..3σ noise)")
    ap.add_argument("--flat-frac", type=float, default=0.3,
                    help="fraction of flat-scene crops (anti over-smooth, G3)")
    ap.add_argument("--noise-mode", type=str, default="master_gaussian",
                    choices=["master_gaussian", "frame_poisson"])
    ap.add_argument("--teacher", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--telemetry", type=Path, default=None)
    ap.add_argument("--ckpt-every", type=int, default=2500,
                    help="checkpoint interval (0 disables). Atomic write — "
                         "crash costs ≤interval steps, not the whole run")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out-dir>/ckpt.pt if present")
    ap.add_argument("--status-every", type=int, default=50,
                    help="live progress interval in steps (0 disables); "
                         "writes <out-dir>/status.json + status.jsonl "
                         "— watch with scripts/watch_training.py")
    ap.add_argument("--run-battery", action="store_true",
                    help="after export, run the G1–G7 battery (subprocess) "
                         "and append the report to status.jsonl")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _setup_torch(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device=%s", device)

    from astropy.io import fits

    from astrostack.ai.alcyone import AlcyoneLoss, AlcyoneUNet, stack_scale
    from astrostack.ai.synth_noise import SynthParams, _moffat_kernel

    net = AlcyoneUNet(residual_scale=args.residual_scale).to(device)
    teacher = _load_teacher(args.teacher, device)
    flux = AlcyoneLoss(w_flux=args.w_flux, w_mf=args.w_mf,
                       w_kd=args.w_kd)

    # Matched-filter kernel (Moffat, conference D2) → torch (1,3,K,K).
    _k = _moffat_kernel(3.0, SynthParams().moffat_beta, 25).astype(np.float32)
    kernel = torch.from_numpy(np.repeat(_k[None], 3, axis=0))[None].to(device)

    # Masters: canonical scale for the synthetic stage comes from the first
    # master; each real crop carries its own master's scale (multi-field).
    masters = []
    stack_paths = args.real_stacks or ([args.real_stack] if args.real_stack else [])
    for sp in stack_paths:
        m = fits.getdata(sp).astype(np.float32)
        if m.ndim == 3 and m.shape[0] == 3 and m.shape[-1] != 3:
            m = np.moveaxis(m, 0, -1)
        if m.ndim != 3 or m.shape[2] != 3:
            raise ValueError(f"master {sp} is not RGB (3,H,W)/(H,W,3): {m.shape}")
        s = stack_scale(m)
        masters.append({"path": Path(sp), "data": m, "scale": s,
                        "sha256": hashlib.sha256(m.tobytes()).hexdigest()[:16]})
        logger.info("master %s scale=%.1f", sp, s)
    if not masters:
        raise ValueError("need at least one master (--real-stack / --real-stacks)")
    scale = masters[0]["scale"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    telemetry = []
    state_path = args.out_dir / "train_state.json"
    ckpt_path = args.out_dir / "ckpt.pt"
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    total = args.pretrain_iters + args.real_iters
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)

    # Resume: a crash costs ≤--ckpt-every steps instead of the whole run.
    start_step, resume_stage = 1, "pretrain"
    if args.resume:
        restored = _load_ckpt(ckpt_path, net, opt, sched)
        if restored:
            start_step, resume_stage = restored
    if resume_stage != "pretrain":
        logger.warning("checkpoint is in stage=%s — pretrain is skipped "
                       "when resuming past it", resume_stage)

    # Stage 1: synthetic pretrain (anomalies ON — masked losses) with a
    # 30% flat-scene mix (anti over-smooth, G3 root cause 2026-11-09).
    synth_params = SynthParams(noise_mode=args.noise_mode,
                               master_sigma=args.sigma,
                               master_noise_corr=args.noise_corr)
    flat_params = SynthParams(noise_mode=args.noise_mode,
                              master_sigma=args.sigma,
                              master_noise_corr=args.noise_corr,
                              bg_gradient_max=0.0, vignette_depth=0.0)
    synth_gen = _mix_synth_gen(args.seed, args.crop, synth_params,
                               flat_params, args.flat_frac)
    _train_stage(net, opt, sched, synth_gen, args.pretrain_iters,
                 args.batch, args.crop, scale, device, flux, teacher,
                 "pretrain", telemetry, sigma=args.sigma, kernel=kernel,
                 telemetry_path=state_path, ckpt_path=ckpt_path,
                 ckpt_every=args.ckpt_every,
                 status_path=args.out_dir / "status.json",
                 history_path=args.out_dir / "status.jsonl",
                 status_every=args.status_every,
                 start_step=(start_step if resume_stage == "pretrain" else 1))

    # Stage 2: real fine-tune (crops from the linear master).  No clean
    # target exists on real data -> distillation-only (teacher targets),
    # so a teacher is REQUIRED for this stage.
    if args.real_iters > 0:
        if teacher is None:
            logger.warning(
                "--real-iters > 0 but no --teacher: skipping real fine-tune "
                "(distillation-only stage requires a teacher)"
            )
        else:
            def real_gen():
                rng = np.random.default_rng(args.seed + 1)
                while True:
                    mm = masters[rng.integers(0, len(masters))]
                    h, w = mm["data"].shape[:2]
                    yy = rng.integers(0, h - args.crop)
                    xx = rng.integers(0, w - args.crop)
                    patch = mm["data"][yy:yy + args.crop, xx:xx + args.crop].copy()
                    yield type("C", (), {"noisy": patch, "clean": patch,
                                         "weight": np.ones_like(patch),
                                         "meta": {}, "scale": mm["scale"]})()

            _train_stage(net, opt, sched, iter(real_gen()), args.real_iters,
                         args.batch, args.crop, scale, device, flux, teacher,
                         "real", telemetry, teacher_targets=True,
                         sigma=args.sigma, kernel=kernel,
                         telemetry_path=state_path, ckpt_path=ckpt_path,
                         ckpt_every=args.ckpt_every,
                         status_path=args.out_dir / "status.json",
                         history_path=args.out_dir / "status.jsonl",
                         status_every=args.status_every,
                         start_step=(start_step
                                     if resume_stage == "real" else 1))

    # Final canary: DIAGNOSTICS ONLY.  Conference D3 explicitly retired the
    # old 8-ADU ≥0.90 assertion (physically unreachable at A/σ≈2.9; the
    # number was a noise floor, not a probability).  The shipping gate is
    # the FPR-calibrated G1–G7 battery — run it after export.
    final_canary = _canary_recovery(net, scale, device, sigma=args.sigma)
    logger.info("final canary (diagnostic, NOT a gate)=%s", final_canary)
    if args.telemetry:
        Path(args.telemetry).write_text(json.dumps(telemetry, indent=2),
                                        encoding="utf-8")

    # Export ONNX + sidecar.
    out_onnx = args.out_dir / "alcyone.onnx"
    net.eval()
    dummy = torch.zeros(1, 3, 256, 256, device=device)
    torch.onnx.export(
        net, dummy, str(out_onnx),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "h", 3: "w"},
                      "output": {0: "batch", 2: "h", 3: "w"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    sidecar = {
        # Normalisation actually used in training (see _batch_from_crops):
        #   z = (x - median(crop)) / sigma
        # Consumers MUST follow this, not ``scale`` (the legacy N2V 99.9th
        # percentile divisor): mixing them measured -154 ADU of bias and a
        # x5 noise amplification on a real master (2026-11-09).
        "normalisation": "sigma",
        "sigma": args.sigma,
        "sky": "per-image median",
        "scale": scale,
        "source": str(masters[0]["path"]),
        "masters": [{p: m["scale"], "sha256": m["sha256"]}
                    for m in masters for p in [str(m["path"])]],
        "seed": args.seed,
        "w_flux": args.w_flux, "w_kd": args.w_kd,
        "teacher": args.teacher, "version": VERSION,
        "pretrain_iters": args.pretrain_iters,
        "real_iters": args.real_iters,
        "canary": final_canary, "opset": 17,
        "sigma_ref": args.sigma, "noise_mode": args.noise_mode,
        "residual": "tanh-bounded", "loss": "L2+mf+flux",
        "residual_scale": args.residual_scale, "flat_frac": args.flat_frac,
        "w_mf": flux.w_mf,
    }
    (out_onnx.with_suffix(".json")).write_text(json.dumps(sidecar, indent=2),
                                                encoding="utf-8")
    logger.info("exported %s (+sidecar)", out_onnx)

    # Post-export battery (opt-in; queue_seeds.sh runs it itself).
    if args.run_battery:
        _run_battery_hook(args.out_dir, telemetry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
