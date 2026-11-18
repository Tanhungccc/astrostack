r"""Standalone CLI for ZEPHYR: ``py -3.13 -m zephyr {stack,bench} …``.

Deliberately separate from ``astrostack.cli`` — this build is not wired into
the application, so the engine can be developed, measured and rejected without
touching the shipped product.  astropy is the only I/O dependency and there is
no import of ``astrostack`` anywhere in this package.

    # co-add a directory of lights with the ZEPHYR engine
    PYTHONPATH=src py -3.13 -m zephyr stack INDIR -o master.fits \
        --scale 1 --cfa GRBG --shifts auto --overwrite

    # head-to-head against Siril's own resampler on synthetic ground truth
    PYTHONPATH=src PYTHONUTF8=1 py -3.13 -m zephyr bench --stars 12 \
        --fwhm 2.6 --frames 12 --seed 7 --crs 40

``--shifts auto`` measures per-frame offsets by phase correlation on the
green-mean plane (or the luminance for mono); it is a *research* registrar
only good to ~0.1 px, which is why real projects should feed measured shifts in
via ``--shifts dx,dy;...``.  The refusal to pretend otherwise is printed.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from zephyr.bench import benchmark_synthetic, format_table
from zephyr.drizzle import zephyr_stack
from zephyr.fits import (read_frame, write_master, discover_lights,
                         estimate_shifts, gamma_shot_from_headers)
from zephyr.types import PostConfig, WarpConfig, ZephyrConfig, ZephyrError

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zephyr",
        description="ZEPHYR reconstruction engine (standalone, not wired into AstroStack).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    st = sub.add_parser("stack", help="co-add light frames with ZEPHYR drizzle")
    st.add_argument("input", help="directory, or a quoted glob of light frames")
    st.add_argument("-o", "--output", required=True)
    st.add_argument("--scale", type=float, default=1.0)
    st.add_argument("--pixfrac", type=float, default=None,
                    help="override the adaptive drop size (0,1]")
    st.add_argument("--p-min", type=float, default=0.45)
    st.add_argument("--p-max", type=float, default=1.0)
    st.add_argument("--cfa", default=None,
                    help="RGGB|GRBG|BGGR|GBRG (omit for mono / already-debayered)")
    st.add_argument("--units", choices=("counts", "cps"), default="counts")
    st.add_argument("--shifts", default="auto",
                    help="'auto' or 'dx,dy;dx,dy;...' in input pixels (frame order)")
    st.add_argument("--no-gate", action="store_true", help="disable the Blot gate")
    st.add_argument("--pilot-iters", type=int, default=2)
    st.add_argument("--no-infill", action="store_true")
    st.add_argument("--frame-norm", default=None,
                    choices=("addscale", "offset", "none"),
                    help="per-frame normalization class (default addscale)")
    st.add_argument("--no-equalize-cfa", action="store_true",
                    help="disable grey-field channel equalization")
    st.add_argument("--post", default="none",
                    choices=("none", "sushi", "vtv", "sushi+vtv"))
    st.add_argument("--tile-rows", type=int, default=0,
                    help="band size for the output (0 = whole frame)")
    st.add_argument("--bitpix", type=int, default=32, choices=(16, 32))
    st.add_argument("--gamma-shot", type=float, default=None,
                    help="shot-noise coefficient gamma=1/gain [1/ADU]; "
                         "default: read GAIN/EGAIN from headers (0 = read-noise-only)")
    st.add_argument("--apcor-radius", type=float, default=0.0,
                    help="measure phot_aperture_correction at this radius "
                         "[output px] and record ZAPCORR/ZAPCRAD")
    st.add_argument("--overwrite", action="store_true")

    bn = sub.add_parser("bench", help="ZEPHYR vs Siril Lanczos-4 on synthetic truth")
    bn.add_argument("--size", type=int, default=161)
    bn.add_argument("--stars", type=int, default=12)
    bn.add_argument("--fwhm", type=float, default=2.6)
    bn.add_argument("--frames", type=int, default=12)
    bn.add_argument("--crs", type=int, default=0)
    bn.add_argument("--noise", type=float, default=9.0)
    bn.add_argument("--seed", type=int, default=7)
    bn.add_argument("--phase", type=float, default=0.37)
    bn.add_argument("--json", default=None)
    return p


def _parse_shifts(text: str, n: int) -> list[tuple[float, float]] | None:
    if text == "auto":
        return None
    out: list[tuple[float, float]] = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            a, b = item.split(",")
            dx, dy = float(a), float(b)
        except ValueError as exc:
            raise ZephyrError(
                f"--shifts entries must be 'dx,dy' pairs, got {item!r} (audit N14)"
            ) from exc
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise ZephyrError(f"--shifts entries must be finite, got {item!r}")
        out.append((dx, dy))
    if len(out) != n:
        raise ZephyrError(f"--shifts gave {len(out)} pairs for {n} frames")
    return out


def cmd_stack(args: argparse.Namespace) -> int:
    paths = discover_lights(args.input)
    if not paths:
        raise ZephyrError(f"no FITS lights found under {args.input!r}")
    print(f"zephyr: {len(paths)} frames from {args.input}", flush=True)
    planes = []
    for i, path in enumerate(paths):
        data, header = read_frame(path)
        planes.append((data, header))
        if (i + 1) % 25 == 0 or i + 1 == len(paths):
            print(f"  read {i + 1}/{len(paths)}", flush=True)
    first = planes[0][0]
    if first.ndim == 3:
        raise ZephyrError(
            f"{paths[0].name} is a {first.shape}-D (already-RGB) file; ZEPHYR's "
            "drizzle consumes one plane at a time (mono or a Bayer mosaic)"
        )
    shifts = _parse_shifts(args.shifts, len(planes))
    headers = [h for _, h in planes]
    if args.gamma_shot is not None:
        gamma = float(args.gamma_shot)
        print(f"zephyr: gamma_shot = {gamma:.6g} [1/ADU] (from --gamma-shot)",
              flush=True)
    else:
        gamma = gamma_shot_from_headers(headers)
        if gamma is not None:
            print(f"zephyr: GAIN in headers -> gamma_shot = {gamma:.6g} [1/ADU]",
                  flush=True)
        else:
            print("zephyr: no GAIN header -> gamma_shot = 0 "
                  "(read-noise-only tolerance)", flush=True)
    if shifts is None:
        print("zephyr: --shifts auto -> phase-correlation registrar "
              "(~0.1 px, research only; pass --shifts for production)", flush=True)
        shifts = estimate_shifts([p for p, _ in planes])
    params = ZephyrConfig(
        scale=args.scale, pixfrac=args.pixfrac, p_min=args.p_min, p_max=args.p_max,
        cfa=args.cfa, units=args.units, blot_gate=not args.no_gate,
        pilot_iters=args.pilot_iters, steering_infill=not args.no_infill,
        gamma_shot=gamma or 0.0,
        frame_norm=args.frame_norm or "addscale",
        equalize_cfa=not args.no_equalize_cfa,
        post=PostConfig(mode=args.post),
    )
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise ZephyrError(f"{out} exists; use --overwrite")
    t0 = time.perf_counter()
    if args.tile_rows:
        from zephyr.drizzle import zephyr_stack_tiled
        res = zephyr_stack_tiled([p for p, _ in planes], shifts, params,
                                 tile_rows=args.tile_rows)
    else:
        res = zephyr_stack([p for p, _ in planes], shifts, params)
    dt = time.perf_counter() - t0
    from zephyr.post import apply_post
    from zephyr.types import robust_sky_stats
    image = res.image
    if args.post != "none":
        sig = robust_sky_stats(image).sigma
        image = apply_post(image, params.post, sigma=sig)
    if args.apcor_radius and args.apcor_radius > 0.0:
        from zephyr.psf_qa import find_stars, moments_psf, phot_aperture_correction
        chan0 = image[0]
        pos = find_stars(chan0)
        m = moments_psf(chan0, pos) if len(pos) else {}
        if not m or m.get("n_stars", 0) < 1:
            raise ZephyrError(
                "--apcor-radius: no stars measurable on the master — refusing "
                "to invent a PSF width for the correction")
        apc = phot_aperture_correction(
            m["fwhm_px"], float(args.apcor_radius), scale=params.scale,
            pixfrac=res.pixfrac[0])
        res.stats["aperture_correction"] = float(apc)
        res.stats["apcor_radius"] = float(args.apcor_radius)
        print(f"zephyr: aperture correction at r={args.apcor_radius:g} px "
              f"(fwhm {m['fwhm_px']:.2f} px) -> ZAPCORR={apc:.4f}", flush=True)
    write_master(out, image, weight=res.weight, params=params, res=res,
                 headers=[h for _, h in planes], shifts=shifts, elapsed_s=dt,
                 bitpix=args.bitpix)
    nan = float(np.mean(~np.isfinite(image)))
    print(
        f"zephyr: wrote {out} in {dt:.1f}s  shape={image.shape} "
        f"pixfrac={tuple(round(p, 3) for p in res.pixfrac)} "
        f"R={tuple(round(r, 3) for r in res.noise_correlation_r)} "
        f"entropy={res.dither_entropy:.3f} clamped={res.n_clamped} "
        f"rejected={res.n_rejected} nan={nan:.2e}", flush=True,
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    reports = benchmark_synthetic(
        size=args.size, n_stars=args.stars, fwhm=args.fwhm, n_frames=args.frames,
        n_cr=args.crs, noise=args.noise, seed=args.seed, phase=args.phase,
    )
    print(format_table(reports), flush=True)
    if args.json:
        import json
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"engine": "zephyr", "args": vars(args),
                   "reports": [{**{"name": r.name, "fwhm_px": r.fwhm_px,
                                   "elongation": r.elongation,
                                   "flux_error_pct": r.flux_error_pct,
                                   "rmse": r.rmse, "psnr": r.psnr,
                                   "n_stars": r.n_stars,
                                   "overshoot": r.overshoot,
                                   "undershoot": r.undershoot},
                                 "extra": r.extra} for r in reports]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"zephyr: json -> {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "stack":
            return cmd_stack(args)
        return cmd_bench(args)
    except ZephyrError as exc:
        print(f"zephyr: ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
