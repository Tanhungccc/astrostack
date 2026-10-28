"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from astrostack.backends import BackendError
from astrostack.calibration import create_master
from astrostack.errors import StackError
from astrostack.fits_io import discover_fits_files
from astrostack.fits_stack import stack_fits
from astrostack.postprocess import process_background_and_noise
from astrostack.preview import create_preview
from astrostack.quality import analyze_fits_quality


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astrostack",
        description="Process astronomical image data without loading the dataset into RAM.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    stack_parser = commands.add_parser(
        "stack", help="register and/or mean-stack FITS frames from a directory"
    )
    stack_parser.add_argument("input_dir", type=Path)
    stack_parser.add_argument("output", type=Path)
    stack_parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu",
        help="processing device; CUDA is explicit and never silently falls back",
    )
    stack_parser.add_argument(
        "--tile-mb", type=int, default=128,
        help="approximate memory budget per tile in MiB (default: 128)",
    )
    stack_parser.add_argument(
        "--tile-rows", type=int,
        help="optional upper bound for tile height in rows",
    )
    stack_parser.add_argument(
        "--bias", type=Path,
        help="optional master bias FITS image",
    )
    stack_parser.add_argument(
        "--dark", type=Path,
        help="optional exposure-matched master dark FITS image",
    )
    stack_parser.add_argument(
        "--dark-bias-subtracted", action="store_true",
        help="treat the dark master as already bias-subtracted",
    )
    stack_parser.add_argument(
        "--flat", type=Path,
        help="optional master flat FITS image",
    )
    stack_parser.add_argument(
        "--register-grbg", action="store_true",
        help="debayer CFA lights to RGB and register them before stacking",
    )
    stack_parser.add_argument(
        "--cfa-pattern",
        choices=("RGGB", "GRBG", "BGGR", "GBRG"),
        help="explicit CFA override when FITS metadata is absent or wrong",
    )
    stack_parser.add_argument(
        "--registration-model",
        choices=("translation", "similarity"),
        default="translation",
        help=(
            "translation uses phase correlation; similarity uses ECC "
            "for bounded rotation and scale (requires --register-grbg)"
        ),
    )
    stack_parser.add_argument(
        "--combine",
        choices=("mean", "sigma-clip", "winsorized-sigma"),
        default="mean",
        help=(
            "mean preserves all valid samples; sigma-clip uses streaming "
            "mean/std; winsorized-sigma uses exact per-pixel medians"
        ),
    )
    stack_parser.add_argument(
        "--sigma-low",
        type=float,
        default=3.0,
        help="lower clipping threshold in standard deviations (default: 3)",
    )
    stack_parser.add_argument(
        "--sigma-high",
        type=float,
        default=3.0,
        help="upper clipping threshold in standard deviations (default: 3)",
    )
    stack_parser.add_argument(
        "--sigma-iterations",
        type=int,
        default=3,
        help="streaming sigma-clipping refinement rounds (default: 3)",
    )
    stack_parser.add_argument(
        "--reject-saturated", action="store_true",
        help="exclude pixels at the integer FITS ceiling (8-bit/16-bit images only)",
    )
    stack_parser.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing output or discard an incomplete checkpoint",
    )
    stack_parser.add_argument(
        "--resume", action="store_true",
        help="resume a compatible interrupted stack from its last completed tile",
    )

    postprocess_parser = commands.add_parser(
        "postprocess",
        help="remove a robust low-order background surface and gently reduce noise",
    )
    postprocess_parser.add_argument("input", type=Path)
    postprocess_parser.add_argument("output", type=Path)
    postprocess_parser.add_argument(
        "--tile-mb",
        type=int,
        default=128,
        help="approximate working-memory budget per tile in MiB (default: 128)",
    )
    postprocess_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output FITS file",
    )

    master_parser = commands.add_parser(
        "master",
        help="create a tiled bias, dark, or flat calibration master",
    )
    master_parser.add_argument("kind", choices=("bias", "dark", "flat"))
    master_parser.add_argument("input_dir", type=Path)
    master_parser.add_argument("output", type=Path)
    master_parser.add_argument(
        "--combine",
        choices=("median", "mean"),
        default="median",
        help="median rejects transient outliers; mean is faster and less robust",
    )
    master_parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="processing device; CUDA is explicit and never silently falls back",
    )
    master_parser.add_argument(
        "--tile-mb",
        type=int,
        default=128,
        help="approximate working-memory budget per tile in MiB (default: 128)",
    )
    master_parser.add_argument(
        "--tile-rows",
        type=int,
        help="optional upper bound for tile height",
    )
    master_parser.add_argument(
        "--dark-bias-subtracted",
        action="store_true",
        help="declare that input dark frames already had bias removed",
    )
    master_parser.add_argument(
        "--reject-saturated",
        action="store_true",
        help="exclude pixels at the integer FITS ceiling (8-bit/16-bit only)",
    )
    master_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file",
    )

    preview_parser = commands.add_parser(
        "preview",
        help="render a display-stretched PNG without changing FITS pixel data",
    )
    preview_parser.add_argument("input", type=Path)
    preview_parser.add_argument("output", type=Path)
    preview_parser.add_argument(
        "--max-size",
        type=int,
        default=1600,
        help="maximum preview width or height in pixels (default: 1600)",
    )
    preview_parser.add_argument(
        "--stretch",
        choices=("linear", "asinh"),
        default="linear",
        help="display stretch applied after automatic ZScale limits",
    )
    preview_parser.add_argument(
        "--asinh-q",
        type=float,
        default=8.0,
        help="asinh curve strength; larger values lift faint display levels",
    )
    preview_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing PNG preview",
    )

    color_parser = commands.add_parser(
        "color-calibrate",
        help="calibrate RGB color balance (star WB, gray world, or Gaia photometry)",
    )
    color_parser.add_argument("input", type=Path)
    color_parser.add_argument("output", type=Path)
    color_parser.add_argument(
        "--method",
        choices=("auto", "stars", "gray-world", "gaia"),
        default="auto",
        help=(
            "auto: try Gaia photometry if WCS present, else star WB; "
            "stars: aperture-photometry white balance only; "
            "gray-world: channel-mean fallback only; "
            "gaia: require Gaia DR3 photometry (fails without WCS/network)"
        ),
    )
    color_parser.add_argument(
        "--n-stars", type=int, default=200,
        help="maximum stars used for photometric white balance (default: 200)",
    )
    color_parser.add_argument(
        "--gaia-mag-limit", type=float, default=16.0,
        help="faintest Gaia G magnitude to include (default: 16)",
    )
    color_parser.add_argument(
        "--match-radius", type=float, default=3.0,
        help="star-to-catalog matching tolerance in arcsec (default: 3)",
    )
    color_parser.add_argument(
        "--no-fallback", action="store_true",
        help="disable the gray-world fallback when too few stars are found",
    )
    color_parser.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing output FITS file",
    )

    commands.add_parser(
        "quality",
        help="report sampled noise, stellar PSF, contrast, and existing WCS metrics",
    ).add_argument("input", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "stack":
            input_paths = discover_fits_files(args.input_dir)
            print(f"Found {len(input_paths)} FITS frames.", flush=True)
            stack_fits(
                input_paths,
                args.output,
                device=args.device,
                tile_mb=args.tile_mb,
                tile_rows=args.tile_rows,
                bias_path=args.bias,
                dark_path=args.dark,
                flat_path=args.flat,
                dark_bias_subtracted=args.dark_bias_subtracted,
                register_grbg=args.register_grbg,
                cfa_pattern=args.cfa_pattern,
                registration_model=args.registration_model,
                combine=args.combine,
                sigma_low=args.sigma_low,
                sigma_high=args.sigma_high,
                sigma_iterations=args.sigma_iterations,
                reject_saturated=args.reject_saturated,
                overwrite=args.overwrite,
                resume=args.resume,
            )
            print(f"Stack written to: {args.output.resolve()}")
            return 0
        if args.command == "postprocess":
            process_background_and_noise(
                args.input,
                args.output,
                tile_mb=args.tile_mb,
                overwrite=args.overwrite,
            )
            print(f"Processed FITS written to: {args.output.resolve()}")
            return 0
        if args.command == "master":
            output = args.output.resolve()
            input_paths = [
                path
                for path in discover_fits_files(args.input_dir)
                if path.resolve() != output
            ]
            print(
                f"Creating {args.kind} master from {len(input_paths)} FITS frames.",
                flush=True,
            )
            create_master(
                input_paths,
                output,
                kind=args.kind,
                combine=args.combine,
                device=args.device,
                tile_mb=args.tile_mb,
                tile_rows=args.tile_rows,
                dark_bias_subtracted=args.dark_bias_subtracted,
                reject_saturated=args.reject_saturated,
                overwrite=args.overwrite,
            )
            print(f"Calibration master written to: {output}")
            return 0
        if args.command == "preview":
            create_preview(
                args.input,
                args.output,
                max_size=args.max_size,
                stretch=args.stretch,
                asinh_q=args.asinh_q,
                overwrite=args.overwrite,
            )
            print(f"Preview written to: {args.output.resolve()}")
            return 0
        if args.command == "quality":
            report = analyze_fits_quality(args.input)
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            return 0
        if args.command == "color-calibrate":
            try:
                _run_color_calibrate(args)
            except Exception as exc:
                raise StackError(str(exc)) from exc
            return 0
    except (BackendError, StackError) as exc:
        print(f"astrostack: error: {exc}", file=sys.stderr)
        return 2
    return 1


def _run_color_calibrate(args) -> None:
    """Implement the `color-calibrate` subcommand."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    from astrostack.color_calib import color_calibrate
    from astrostack.photometric_calib import photometric_color_calibration

    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("Output must not overwrite the input FITS.")
    if output.exists() and not args.overwrite:
        raise StackError(f"Output exists: {output}. Use --overwrite.")

    with fits.open(source, memmap=False) as hdus:
        data = hdus[0].data
        header = hdus[0].header.copy()
        if data is None:
            raise StackError("No image data in primary HDU.")
        if data.ndim == 3 and data.shape[0] == 3:
            rgb = np.moveaxis(np.asarray(data, dtype=np.float32), 0, -1)
        elif data.ndim == 3 and data.shape[2] == 3:
            rgb = np.asarray(data, dtype=np.float32)
        else:
            raise StackError(
                f"color-calibrate requires RGB data (3,H,W or H,W,3); got {data.shape}"
            )
        wcs = WCS(header) if any(k in header for k in ("CTYPE1", "CRVAL1")) else None

    method = args.method
    if method == "gaia" or (method == "auto" and wcs is not None):
        result = photometric_color_calibration(
            rgb, wcs,
            gaia_mag_limit=args.gaia_mag_limit,
            match_radius_arcsec=args.match_radius,
            fallback_method="star_wb" if not args.no_fallback else "none",
        )
        calibrated = result.rgb
        method_used = result.method
        print(f"Method: {method_used}  matches: {result.n_matches}")
        header["COLMETH"] = method_used
    else:
        result = color_calibrate(
            rgb,
            n_stars=args.n_stars,
            enable_fallback=not args.no_fallback,
        )
        calibrated = result.rgb
        method_used = "star_wb" if result.n_stars_used >= 10 else "gray_world"
        print(f"Method: {method_used}  stars: {result.n_stars_used}")
        print(f"Background per channel: {result.background_per_channel}")
        print(f"WB gains: {result.white_balance_gains}")
        header["COLMETH"] = method_used
        header["WBGAINR"] = float(result.white_balance_gains[0])
        header["WBGAINB"] = float(result.white_balance_gains[2])
        header["COLNST"] = int(result.n_stars_used)

    out_data = np.moveaxis(calibrated, -1, 0).astype(np.float32)
    fits.PrimaryHDU(data=out_data, header=header).writeto(output, overwrite=True)
    print(f"Calibrated FITS written to: {output}")
