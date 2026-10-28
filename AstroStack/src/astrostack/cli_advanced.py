#!/usr/bin/env python3
"""
AstroStack Advanced Command-Line Interface

Provides quality assessment, registration, and stacking commands
that use the Phase 2 algorithm modules.
"""

import argparse
import sys
import time
from pathlib import Path
import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def _load_fits(path: Path) -> np.ndarray:
    """Load FITS as float32."""
    from astropy.io import fits
    with fits.open(path, mode="readonly", memmap=False) as hdul:
        data = hdul[0].data
        if data is None:
            raise ValueError(f"No image data in {path}")
        return np.asarray(data, dtype=np.float32)


def _save_fits(image: np.ndarray, path: Path, header_dict: dict = None):
    """Save float32 array as FITS."""
    from astropy.io import fits
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(data=np.asarray(image, dtype=np.float32))
    if header_dict:
        for k, v in header_dict.items():
            hdu.header[k] = v
    hdu.writeto(path, overwrite=True)


def _find_fits(patterns: List[str]) -> List[Path]:
    """Resolve file patterns to a list of FITS paths."""
    files = []
    for pattern in patterns:
        p = Path(pattern)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            from astrostack.fits_io import find_fits_files

            files.extend(find_fits_files(p))
        else:
            files.extend(Path(".").glob(pattern))
    return sorted(set(files))


def cmd_info(args):
    """Show system and GPU information."""
    print("\n=== AstroStack System Information ===")
    
    from astrostack.gpu import backend_status

    status = backend_status()
    print(f"GPU (CuPy):      {'available' if status['cupy_available'] else 'unavailable'}")
    if status["cupy"]:
        info = status["cupy"]
        print(f"  Device:        {info['name']}")
        print(f"  CuPy:          {info['cupy_version']}")
    print(f"GPU (native):    {'available' if status['native_available'] else 'unavailable'}")
    if not status["native_available"]:
        print(f"  Reason:        {status['native_reason']}")
    print(f"Selected path:   {status['selected']}")
    
    # Python environment
    print(f"\nPython Environment:")
    import sys
    print(f"  Version:     {sys.version.split()[0]}")
    print(f"  Executable:  {sys.executable}")
    
    # Key dependencies
    print(f"\nKey Dependencies:")
    deps = {
        'numpy': 'numpy',
        'scipy': 'scipy',
        'astropy': 'astropy',
        'cv2': 'opencv-python',
        'pybind11': 'pybind11',
    }
    
    for mod_name, pkg_name in deps.items():
        try:
            mod = __import__(mod_name)
            version = getattr(mod, '__version__', 'unknown')
            print(f"  {mod_name:<15} {version}")
        except ImportError:
            print(f"  {mod_name:<15} NOT INSTALLED")
    
    return 0


def cmd_stack(args):
    """Stack images with quality filtering and registration."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    input_files = _find_fits(args.input)
    if not input_files:
        print(f"Error: no FITS files found", file=sys.stderr)
        return 1

    print(f"Found {len(input_files)} input files")
    
    # The integrated pipeline uses CuPy; native CUDA is reported separately.
    use_gpu = args.gpu
    if use_gpu:
        try:
            from astrostack.gpu import gpu_available

            use_gpu = gpu_available()
            if not use_gpu:
                print("Warning: CuPy CUDA path unavailable, using CPU")
        except RuntimeError as exc:
            print(f"Warning: CUDA initialization failed ({exc}), using CPU")
            use_gpu = False
    else:
        print("GPU acceleration disabled (--no-gpu)")

    from astrostack.integration.pipeline import (
        IntegratedPipeline,
        ProcessingConfig,
        ProcessingMode,
        StackingMethod,
        RegistrationMethod,
    )

    mode = ProcessingMode.BALANCED
    if args.fast:
        mode = ProcessingMode.FAST
    elif args.best:
        mode = ProcessingMode.BEST

    reg_map = {"auto": RegistrationMethod.AUTO, "dft": RegistrationMethod.DFT,
               "star": RegistrationMethod.STAR_BASED}
    stack_map = {"average": StackingMethod.AVERAGE, "median": StackingMethod.MEDIAN,
                 "sigma_clip": StackingMethod.SIGMA_CLIP, "weighted": StackingMethod.WEIGHTED}

    config = ProcessingConfig(
        mode=mode,
        stacking_method=stack_map.get(args.stack_method, StackingMethod.SIGMA_CLIP),
        registration_method=reg_map.get(args.reg_method, RegistrationMethod.AUTO),
        quality_threshold=args.quality_threshold,
        sigma_threshold=args.sigma,
        use_drizzle=args.drizzle,
        drizzle_scale=args.drizzle_scale,
        cfa_pattern_override=args.cfa_pattern,
        export_format=args.export,
        export_saturation_boost=args.saturation_boost,
        use_cuda=use_gpu,
    )

    def progress(msg, frac):
        bar_w = 30
        filled = int(bar_w * frac)
        bar = "█" * filled + "░" * (bar_w - filled)
        print(f"\r  [{bar}] {frac:.0%}  {msg:<50}", end="", flush=True)

    try:
        pipeline = IntegratedPipeline(config)
        result = pipeline.process(input_files, output_path=Path(args.output),
                                  progress_callback=progress if not args.quiet else None)
        print()
        print("\n=== Processing Complete ===")
        print(f"  Used:    {result.processed_count} frames")
        print(f"  Rejected:{result.rejected_count} frames")
        print(f"  Time:    {result.processing_time:.1f}s")
        if result.quality_scores:
            print(f"  Quality: {min(result.quality_scores):.1f} – {max(result.quality_scores):.1f}")
        print(f"  Output:  {args.output}")
        return 0
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def cmd_quality(args):
    """Assess image quality."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from astrostack.integration.pipeline import assess_image_quality

    path = Path(args.image)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    try:
        image = _load_fits(path)
        q = assess_image_quality(image)
        print(f"\n=== Quality: {path.name} ===")
        print(f"  Score:      {q['score']:.1f} / 100")
        print(f"  FWHM:       {q['fwhm']:.2f} px")
        print(f"  SNR:        {q['snr']:.1f}")
        print(f"  Stars:      {q['star_count']}")
        print(f"  Saturation: {q['saturation'] * 100:.2f}%")
        print(f"  Background: {q['background']:.1f} ADU")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_quality_dir(args):
    """Assess quality for all frames in a directory."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from astrostack.integration.pipeline import assess_image_quality

    input_files = _find_fits(args.input)
    if not input_files:
        print("Error: no FITS files", file=sys.stderr)
        return 1

    print(f"Assessing {len(input_files)} frames…")
    results = []
    for i, path in enumerate(input_files):
        print(f"\r  {i+1}/{len(input_files)} {path.name:<45}", end="", flush=True)
        try:
            image = _load_fits(path)
            q = assess_image_quality(image)
            q["file"] = path.name
            results.append(q)
        except Exception as exc:
            print(f"\n  WARN {path.name}: {exc}")
    print()

    results.sort(key=lambda r: r["score"], reverse=True)
    print("\n=== Quality Ranking ===")
    print(f"{'File':<45} {'Score':>6} {'FWHM':>6} {'SNR':>6} {'Stars':>6}")
    print("-" * 75)
    for r in results:
        print(f"{r['file']:<45} {r['score']:>6.1f} {r['fwhm']:>6.2f} {r['snr']:>6.1f} {r['star_count']:>6}")

    if args.output:
        import json
        out = Path(args.output)
        out.write_text(json.dumps(results, indent=2))
        print(f"\nSaved to {out}")
    return 0


def cmd_register(args):
    """Register/align images to a reference."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from astrostack.registration import register_images

    ref_path = Path(args.reference)
    if not ref_path.exists():
        print(f"Error: reference not found: {ref_path}", file=sys.stderr)
        return 1

    ref_image = _load_fits(ref_path)
    print(f"Reference: {ref_path.name}")

    input_files = _find_fits(args.images)
    if not input_files:
        print("Error: no images to register", file=sys.stderr)
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Registering {len(input_files)} images (method={args.method})…")
    for i, path in enumerate(input_files):
        if path == ref_path:
            continue
        try:
            mov = _load_fits(path)
            result = register_images(ref_image, mov, method=args.method)
            out_path = output_dir / f"reg_{path.name}"
            _save_fits(result.registered_image, out_path,
                       {"DX": result.translation[0], "DY": result.translation[1],
                        "REGCONF": result.confidence})
            print(f"  {path.name}: dx={result.translation[0]:.2f} dy={result.translation[1]:.2f} conf={result.confidence:.2f}")
        except Exception as exc:
            print(f"  WARN {path.name}: {exc}")

    print(f"Done → {output_dir}")
    return 0


def cmd_calibrate(args):
    """Create master calibration frame."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    input_files = _find_fits(args.input)
    if not input_files:
        print("Error: no input files", file=sys.stderr)
        return 1

    print(f"Creating master {args.type} from {len(input_files)} frames")
    frames = [_load_fits(p) for p in input_files]
    master = np.median(np.asarray(frames), axis=0).astype(np.float32)

    _save_fits(master, Path(args.output), {"FRAMTYPE": args.type.upper()})
    print(f"Saved master {args.type}: {args.output}")
    return 0


def cmd_agent(args):
    """Run the local AI agent (analyze → plan → execute)."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from astrostack.ai.agent import AstroStackAgent

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        agent = AstroStackAgent(max_quality_files=args.sample)
        print(f"Analyzing {input_dir}…")
        analysis = agent.analyze(input_dir)
        workflow = agent.plan(analysis)

        print(f"\n=== Dataset Analysis ===")
        print(f"  Files:      {analysis['n_files']} ({analysis['n_lights']} lights)")
        print(f"  Mean Q:     {analysis['mean_quality']:.1f}")
        print(f"  Med FWHM:   {analysis['median_fwhm']:.2f} px")
        print(f"  Med SNR:    {analysis['median_snr']:.1f}")
        print(f"  Stars/img:  {analysis['mean_star_count']}")
        print(f"  High noise: {analysis['high_noise']}")
        print(f"\n=== Suggested Workflow ===")
        for step in workflow.steps:
            mark = "✓" if step.enabled else "○"
            print(f"  {mark} {step.step_type.value:<22} {step.reason}")
        return 0

    agent = AstroStackAgent(max_quality_files=args.sample)

    def progress(stage, frac, detail):
        bar_w = 30
        filled = int(bar_w * frac)
        bar = "█" * filled + "░" * (bar_w - filled)
        print(f"\r  [{bar}] {frac:.0%}  {stage:<10} {detail:<40}", end="", flush=True)

    print(f"Running AI agent: {input_dir} → {output_dir}")
    result = agent.auto_process(input_dir, output_dir, progress_callback=progress)
    print()

    if result["status"] != "ok":
        print(f"Error: {result.get('error', 'unknown')}", file=sys.stderr)
        return 1

    print("\n=== AI Agent Result ===")
    print(f"  Output:    {result['output']}")
    print(f"  Used:      {result['processed_count']} frames")
    print(f"  Rejected:  {result['rejected_count']} frames")
    print(f"  Mean Q:    {result['mean_quality']:.1f}")
    print(f"  Med FWHM:  {result['median_fwhm']:.2f} px")
    print(f"  Time:      {result['processing_time_s']}s")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="astrostack-adv",
        description="AstroStack advanced processing commands",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    # stack
    p = sub.add_parser("stack", help="Stack with quality filter + registration")
    p.add_argument("input", nargs="+", help="FITS files or directories")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--best", action="store_true")
    p.add_argument("--stack-method", choices=["average", "median", "sigma_clip", "weighted"],
                   default="sigma_clip")
    p.add_argument("--reg-method", choices=["auto", "dft", "star"], default="auto")
    p.add_argument("--quality-threshold", type=float, default=50.0)
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--drizzle", action="store_true")
    p.add_argument("--drizzle-scale", type=float, default=2.0,
                   help="Drizzle output scale; default is Siril-style 2x")
    p.add_argument("--cfa-pattern", choices=["RGGB", "GRBG", "BGGR", "GBRG"],
                   help="Explicit CFA override when FITS metadata is absent/wrong")
    p.add_argument("--export", choices=["none", "jpg", "png", "both"], default="jpg",
                   help="Preview export format(s); FITS output is always float32")
    p.add_argument("--saturation-boost", type=float, default=1.15,
                   help="RGB saturation multiplier for JPG/PNG previews")
    p.add_argument("--gpu", action="store_true", default=True, help="Use GPU acceleration (default)")
    p.add_argument("--no-gpu", action="store_false", dest="gpu", help="Force CPU processing")
    p.add_argument("--batch-size", type=int, help="GPU batch size (auto if not specified)")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=cmd_stack)

    # quality (single file)
    p = sub.add_parser("quality", help="Assess quality of one FITS file")
    p.add_argument("image")
    p.set_defaults(func=cmd_quality)

    # quality-dir
    p = sub.add_parser("quality-dir", help="Quality-assess all FITS in a directory")
    p.add_argument("input", nargs="+")
    p.add_argument("-o", "--output", help="Save JSON results")
    p.set_defaults(func=cmd_quality_dir)

    # register
    p = sub.add_parser("register", help="Register images to a reference")
    p.add_argument("reference")
    p.add_argument("images", nargs="+")
    p.add_argument("-o", "--output", required=True, help="Output directory")
    p.add_argument("-m", "--method", choices=["auto", "dft", "star"], default="auto")
    p.set_defaults(func=cmd_register)

    # calibrate
    p = sub.add_parser("calibrate", help="Create master bias/dark/flat")
    p.add_argument("input", nargs="+")
    p.add_argument("-t", "--type", choices=["bias", "dark", "flat"], required=True)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_calibrate)

    # agent
    p = sub.add_parser("agent", help="Run local AI agent (auto analyze + plan + execute)")
    p.add_argument("input", help="Input directory of FITS frames")
    p.add_argument("output", help="Output directory")
    p.add_argument("--analyze-only", action="store_true", help="Show analysis + plan only")
    p.add_argument("--sample", type=int, default=10, help="Max frames for quality sampling")
    p.set_defaults(func=cmd_agent)
    
    # info
    p = sub.add_parser("info", help="Show system and GPU information")
    p.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
