#!/usr/bin/env python3
"""Injection-recovery validation for AstroStack stacking + wavelet denoise.

Synthesizes ``n_frames`` mono FITS frames: a flat background with known
Gaussian noise and concentric Gaussian annuli (radius ``--radius``, FWHM
``--fwhm``) at the requested amplitudes (ADU). The frames are stacked with
``--combine mean|opt_wmean``; optionally the post-stack starlet wavelet
denoise (``astrostack.wavelets.wavelet_denoise`` -- the same routine the
postprocess ``--denoise-mode wavelet`` path uses, with the research-aligned
defaults: threshold the three finest of five scales, keep the two largest)
is applied. The tool reports the recovered amplitude fraction per stage
(raw frames -> after combine -> after denoise) and ring SNR per stage, plus
(``--denoise-mode wavelet``) the wavelet band-wise recovery matrix computed
against a signal-free twin stack with identical noise realizations.

Usage:
    py -3.13 scripts/inject_recover_ring.py <out_dir> <n_frames> \
        [--amps 8,16,32] [--combine mean|opt_wmean] \
        [--denoise-mode off|wavelet|bm3d|n2v] [--size 256] [--bg 1000] \
        [--sigma 58] [--radius 70] [--fwhm 6] [--seed 0] \
        [--chain wavelet,nlm|bm3d,wavelet|...] [--n2v-model f] \
        [--no-star-mask]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrostack.fits_stack import stack_fits  # noqa: E402
from astrostack.postprocess import epf_denoise, nlmeans_denoise  # noqa: E402


def gaussian_annulus(size: int, radius: float, fwhm: float) -> np.ndarray:
    """Radial Gaussian annulus profile, peak 1.0 at ``radius``."""
    sigma_g = fwhm / 2.3548
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    r = np.sqrt((yy - (size - 1) / 2.0) ** 2 + (xx - (size - 1) / 2.0) ** 2)
    return np.exp(-0.5 * ((r - radius) / sigma_g) ** 2).astype(np.float32)


def ring_mask(profile: np.ndarray, level: float = 0.01) -> np.ndarray:
    return profile > level


def measure_ring(
    image: np.ndarray, profile: np.ndarray, mask: np.ndarray
) -> dict:
    """Mean ring amplitude over the mask minus background median; noise sigma."""
    finite = np.isfinite(image)
    bg_pix = finite & ~mask
    if bg_pix.sum() < 16:
        return {"amp": float("nan"), "sigma": float("nan"), "n_mask": 0}
    bg = float(np.median(image[bg_pix]))
    amp = float(np.mean(image[mask & finite] - bg))
    dev = image[bg_pix] - bg
    sigma = float(1.4826 * np.median(np.abs(dev - np.median(dev))))
    n = int(mask.sum())
    return {
        "amp": amp,
        "sigma": sigma,
        "n_mask": n,
        "snr_pixel": amp / max(sigma, 1e-12),
        "snr_integrated": amp * math.sqrt(n) / max(sigma, 1e-12),
    }


def write_frames(out_dir: Path, frames: np.ndarray, prefix: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames):
        p = out_dir / f"{prefix}-{i:04d}.fits"
        fits.PrimaryHDU(data=frame.astype(np.float32)).writeto(p)
        paths.append(p)
    return paths


def run_stage(
    image: np.ndarray, profile: np.ndarray, mask: np.ndarray, name: str
) -> dict:
    m = measure_ring(image, profile, mask)
    print(
        f"  {name:<14s} amp={m['amp']:8.3f} ADU  "
        f"sigma={m['sigma']:7.3f}  "
        f"SNR_pixel={m['snr_pixel']:6.2f}  "
        f"SNR_integrated={m['snr_integrated']:7.2f}"
    )
    return m


CHAIN_MEMBERS = ("wavelet", "nlm", "epf", "bm3d", "n2v")


def _apply_chain(image: np.ndarray, chain: list[str], *, protect: bool,
                 n2v_model: Path | None) -> np.ndarray:
    """Apply an ordered denoise chain to a stacked frame (research B3)."""
    from astrostack.denoise import bm3d_denoise

    out = np.asarray(image, dtype=np.float32)
    for name in chain:
        if name == "wavelet":
            from astrostack.wavelets import wavelet_denoise

            out = wavelet_denoise(out).astype(np.float32)
        elif name == "nlm":
            out = nlmeans_denoise(out, protect_stars=protect)
        elif name == "epf":
            out = epf_denoise(out, protect_stars=protect)
        elif name == "bm3d":
            out = bm3d_denoise(out, protect_stars=protect)
        elif name == "n2v":
            if n2v_model is None or not n2v_model.exists():
                raise SystemExit("chain member n2v requires --n2v-model <existing.onnx>")
            from astrostack.ai.onnx_denoise import try_create_denoiser

            denoiser = try_create_denoiser(str(n2v_model), use_gpu=False)
            if denoiser is None:
                raise SystemExit("n2v model could not be loaded")
            out = denoiser.denoise(out).astype(np.float32)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("n_frames", type=int)
    parser.add_argument("--amps", type=str, default="8,16,32",
                        help="comma-separated ring amplitudes in ADU")
    parser.add_argument("--combine", choices=("mean", "opt_wmean"), default="mean")
    parser.add_argument("--denoise-mode", choices=("off", "wavelet", "bm3d", "n2v"),
                        default="off")
    parser.add_argument("--chain", type=str, default=None,
                        help="ordered comma-separated denoise chain, e.g. "
                             "'wavelet,nlm' or 'bm3d,wavelet' (supersedes "
                             "--denoise-mode; members: wavelet,nlm,epf,bm3d,n2v)")
    parser.add_argument("--no-star-mask", action="store_true",
                        help="disable star-protection blend in chained/legacy "
                             "denoise (research B3 comparison)")
    parser.add_argument("--n2v-model", type=Path, default=None,
                        help="ONNX N2V model for --denoise-mode/--chain n2v (required there)")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--bg", type=float, default=1000.0)
    parser.add_argument("--sigma", type=float, default=58.0)
    parser.add_argument("--radius", type=float, default=70.0)
    parser.add_argument("--fwhm", type=float, default=6.0)
    parser.add_argument("--tile-mb", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    amps = [float(a) for a in args.amps.split(",") if a.strip()]
    if not amps:
        parser.error("--amps must list at least one amplitude")
    if args.n_frames < 1:
        parser.error("n_frames must be >= 1")
    if args.sigma <= 0:
        parser.error("--sigma must be positive")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    profile = gaussian_annulus(args.size, args.radius, args.fwhm)
    mask = ring_mask(profile)
    n_mask = int(mask.sum())
    # The measurement convention: mean over the annulus mask of the analytic
    # profile (the same statistic measured on every stage image).
    truth_mean = float(np.mean(profile[mask]))

    print(f"frames: {args.n_frames} x {args.size}x{args.size}, bg={args.bg:g}, "
          f"noise sigma={args.sigma:g}, ring radius={args.radius:g} "
          f"FWHM={args.fwhm:g}, amps={amps}")
    print(f"ring mask: {n_mask} pixels; truth mean-over-mask per amp "
          f"= {truth_mean:.4f} x amp")
    print("recovered amplitude fraction per stage (injected contrast = 1.0)")

    # One independent simulation per amplitude: each amplitude gets its own
    # frame set (single ring), its own stack, and — for the wavelet stage —
    # a signal-free twin with identical noise realizations.
    raw_stats = {}
    combine_stats = {}
    denoise_stats = {}
    for amp in amps:
        print(f"--- amplitude {amp:g} ADU ---")
        noise = rng.normal(0.0, args.sigma, (args.n_frames, args.size, args.size))
        ring_frames = args.bg + noise + amp * profile
        plain_frames = args.bg + noise

        frame_dir = out_dir / f"frames-a{amp:g}"
        ring_paths = write_frames(frame_dir, ring_frames, "ring")
        plain_paths = write_frames(frame_dir, plain_frames, "plain")

        # Stage 1: raw frames (mean over the first few frames).
        raw = measure_ring(ring_frames[0], profile, mask)
        for i in range(1, min(10, args.n_frames)):
            m = measure_ring(ring_frames[i], profile, mask)
            raw["amp"] += m["amp"]
            raw["sigma"] += m["sigma"]
        raw["amp"] /= min(10, args.n_frames)
        raw["sigma"] /= min(10, args.n_frames)
        raw["snr_pixel"] = raw["amp"] / max(raw["sigma"], 1e-12)
        raw["snr_integrated"] = raw["amp"] * math.sqrt(n_mask) / max(raw["sigma"], 1e-12)
        raw["frac"] = raw["amp"] / (amp * truth_mean)
        raw_stats[amp] = raw
        print(
            f"  raw frame       measured={raw['amp']:8.3f}  "
            f"frac={raw['frac']:6.3f}  "
            f"SNR_pixel={raw['snr_pixel']:6.2f}  "
            f"SNR_integrated={raw['snr_integrated']:7.2f}"
        )

        # Stage 2: combine.
        stack_path = out_dir / f"stack-a{amp:g}.fits"
        stack_fits(
            ring_paths,
            stack_path,
            combine=args.combine,
            tile_mb=args.tile_mb,
            workers=1,
            overwrite=True,
        )
        if args.chain or args.denoise_mode in ("wavelet", "bm3d", "n2v"):
            plain_stack_path = out_dir / f"stack_plain-a{amp:g}.fits"
            stack_fits(
                plain_paths, plain_stack_path, combine=args.combine,
                tile_mb=args.tile_mb, workers=1, overwrite=True,
            )
        with fits.open(stack_path, memmap=False) as hdus:
            stacked = np.asarray(hdus[0].data, dtype=np.float32)
        m = run_stage(stacked, profile, mask, "after combine")
        m["frac"] = m["amp"] / (amp * truth_mean)
        combine_stats[amp] = m

        # Stage 3: post-stack denoise (chain / wavelet / BM3D / N2V).
        if args.chain:
            chain = [s.strip() for s in args.chain.split(",") if s.strip()]
            bad = [s for s in chain if s not in CHAIN_MEMBERS]
            if bad:
                parser.error(f"unknown chain member(s): {bad}")
            protect = not args.no_star_mask
            denoised = _apply_chain(
                stacked, chain, protect=protect, n2v_model=args.n2v_model
            )
            m = run_stage(denoised, profile, mask, "after chain")
            m["frac"] = m["amp"] / (amp * truth_mean)
            denoise_stats[amp] = m
            with fits.open(plain_stack_path, memmap=False) as hdus:
                plain_stacked = np.asarray(hdus[0].data, dtype=np.float32)
            plain_denoised = _apply_chain(
                plain_stacked, chain, protect=protect, n2v_model=args.n2v_model
            )
            recovered = denoised - plain_denoised
            rm = float(np.mean(recovered[mask]))
            tm = float(np.mean((amp * profile)[mask]))
            frac = rm / tm if abs(tm) > 1e-9 else 1.0
            print(f"  chain {chain} signal-recovery frac = {frac:6.3f}")
        elif args.denoise_mode == "wavelet":
            from astrostack.wavelets import atrous_decompose, wavelet_denoise

            denoised = wavelet_denoise(stacked)
            m = run_stage(denoised, profile, mask, "after denoise")
            m["frac"] = m["amp"] / (amp * truth_mean)
            denoise_stats[amp] = m
            with fits.open(plain_stack_path, memmap=False) as hdus:
                plain_stacked = np.asarray(hdus[0].data, dtype=np.float32)
            plain_denoised = wavelet_denoise(plain_stacked)
            # Signal isolated from the same noise realization: ring stack
            # minus signal-free twin, both denoised.
            recovered = denoised - plain_denoised
            truth_layers, truth_resid = atrous_decompose(amp * profile, 5)
            rec_layers, rec_resid = atrous_decompose(recovered, 5)
            # Per-band recovery = mean coefficient amplitude over the ring
            # mask of the recovered signal relative to the truth band (the
            # energy ratio is inflated by residual noise and is not used).
            print("  wavelet band-wise recovery matrix (recovered masked "
                  "amplitude / truth, per scale):")
            names = [f"w{j+1}" for j in range(5)] + ["resid"]
            for j, (t, r) in enumerate(zip(truth_layers, rec_layers)):
                tm = float(np.mean(t[mask]))
                rm = float(np.mean(r[mask]))
                frac = rm / tm if abs(tm) > 1e-9 else 1.0
                print(f"    {names[j]:6s} frac={frac:6.3f}  "
                      f"(truth masked mean={tm:10.4f})")
            tm = float(np.mean(truth_resid[mask]))
            rm = float(np.mean(rec_resid[mask]))
            frac = rm / tm if abs(tm) > 1e-9 else 1.0
            print(f"    {names[-1]:6s} frac={frac:6.3f}  "
                  f"(truth masked mean={tm:10.4f})")
        elif args.denoise_mode in ("bm3d", "n2v"):
            protect = not args.no_star_mask
            if args.denoise_mode == "bm3d":
                from astrostack.denoise import bm3d_denoise

                denoised = bm3d_denoise(stacked, protect_stars=protect)
            else:
                if args.n2v_model is None or not args.n2v_model.exists():
                    raise SystemExit(
                        "--denoise-mode n2v requires --n2v-model <existing.onnx>"
                    )
                from astrostack.ai.onnx_denoise import try_create_denoiser

                denoiser = try_create_denoiser(str(args.n2v_model), use_gpu=False)
                if denoiser is None:
                    raise SystemExit("n2v model could not be loaded")
                denoised = denoiser.denoise(np.asarray(stacked, dtype=np.float32))
            m = run_stage(denoised, profile, mask, f"after {args.denoise_mode}")
            m["frac"] = m["amp"] / (amp * truth_mean)
            denoise_stats[amp] = m
            with fits.open(plain_stack_path, memmap=False) as hdus:
                plain_stacked = np.asarray(hdus[0].data, dtype=np.float32)
            if args.denoise_mode == "bm3d":
                plain_denoised = bm3d_denoise(plain_stacked, protect_stars=protect)
            else:
                plain_denoised = denoiser.denoise(
                    np.asarray(plain_stacked, dtype=np.float32)
                )
            recovered = denoised - plain_denoised
            rm = float(np.mean(recovered[mask]))
            tm = float(np.mean((amp * profile)[mask]))
            frac = rm / tm if abs(tm) > 1e-9 else 1.0
            print(f"  {args.denoise_mode} signal-recovery frac "
                  f"(recovered masked / truth masked) = {frac:6.3f}")

    print()
    print("summary (recovered amplitude fraction of injected contrast):")
    print(f"  {'amp':>5s}  {'raw':>6s}  {'combine':>9s}  "
          f"{'denoise':>9s}  {'SNR_comb':>9s}  {'SNR_den':>9s}")
    for amp in amps:
        den = denoise_stats.get(amp)
        print(
            f"  {amp:5.1f}  {raw_stats[amp]['frac']:6.3f}  "
            f"{combine_stats[amp]['frac']:9.3f}  "
            f"{den['frac'] if den else float('nan'):9.3f}  "
            f"{combine_stats[amp]['snr_integrated']:9.2f}  "
            f"{den['snr_integrated'] if den else float('nan'):9.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
