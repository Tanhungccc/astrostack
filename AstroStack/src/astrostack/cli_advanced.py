#!/usr/bin/env python3
"""
AstroStack Advanced Command-Line Interface

Provides quality assessment, registration, and stacking commands
that use the Phase 2 algorithm modules.
"""

import os
import argparse
import sys
import time
from pathlib import Path
import logging
from typing import List

# Pin OpenBLAS to a single thread before numpy loads (see cli.py).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Cap Numba prange oversubscription (4 registration workers x N threads) —
# same min(8, cores-1) cap as cli.py, before any astrostack import.
os.environ.setdefault(
    "NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) - 1)))
)

import numpy as np

# CAP-EXCEED(card 35 --bg-* flag block added to the stack subcommand; the
# argparse wiring stays beside the other stack flags by design).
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


def _parse_rl_args(iters, psf):
    """Validate --deconv-iters/--deconv-psf; raises ValueError when out of range."""
    if iters is None:
        iters = 15
    if not (1 <= iters <= 200):
        raise ValueError("--deconv-iters must be between 1 and 200")
    if psf is None:
        psf = 15
    if not (3 <= psf <= 61 and psf % 2 == 1):
        raise ValueError("--deconv-psf must be an odd integer between 3 and 61")
    return iters, psf


def _parse_deconv_args(args):
    """Resolve --deconv-mode/--deconv-iters/--deconv-psf-fwhm (card 36).

    Returns (mode, iters, fwhm) with mode=None when off; raises ValueError
    on a conflict with the legacy --deconv-rl hook or out-of-range values.
    """
    mode = getattr(args, "deconv_mode", "none") or "none"
    if args.deconv_rl and mode != "none":
        raise ValueError(
            "--deconv-rl and --deconv-mode are two different deconvolution "
            "paths; pass only one"
        )
    if mode == "none":
        if getattr(args, "deconv_psf_fwhm", None) is not None:
            raise ValueError("--deconv-psf-fwhm requires --deconv-mode rl|wiener")
        return None, None, None
    iters = args.deconv_iters if args.deconv_iters is not None else 12
    if not (1 <= iters <= 200):
        raise ValueError("--deconv-iters must be between 1 and 200")
    fwhm = args.deconv_psf_fwhm
    if fwhm is not None and not (fwhm > 0):
        raise ValueError("--deconv-psf-fwhm must be positive")
    return mode, int(iters), fwhm


def _apply_deconv_pass(path: Path, mode: str, iters: int, fwhm):
    """Card-36 post-stack deconvolution on the output FITS (loud errors)."""
    from astrostack.postprocess import apply_deconv_to_fits

    return apply_deconv_to_fits(
        path, mode=mode, iterations=iters, psf_fwhm=fwhm
    )


# Card 35 (C35) --bg-* flag defaults.  With every flag at its default the
# post-stack background pass does not run at all, so the default output is
# byte-identical to the pre-card behaviour ("--bg-model poly = today").
_BG_DEFAULTS = {
    "bg_model": "poly",
    "bg_order": 2,
    "bg_samples": 20,
    "bg_random": False,
    "bg_grad_descent": False,
    "bg_smoothing": 0.5,
    "bg_border": 0,
}


def _parse_bg_args(args):
    """Validate the --bg-* flags; raises ValueError when out of range."""
    if not (1 <= args.bg_order <= 4):
        raise ValueError("--bg-order must be between 1 and 4 (Siril poly "
                         "degrees 1-4)")
    if args.bg_samples < 1:
        raise ValueError("--bg-samples must be at least 1")
    if not (0.0 <= args.bg_smoothing <= 1.0):
        raise ValueError("--bg-smoothing must be in [0, 1] (Siril UI range)")
    if args.bg_border < 0:
        raise ValueError("--bg-border must be >= 0")


def _bg_custom_requested(args) -> bool:
    """True when the user opted into the card-35 post-stack background pass
    (any --bg-* flag off its default).  ``--bg-smoothing`` only affects
    ``--bg-model rbf``, which already triggers on its own."""
    return (
        args.bg_model != _BG_DEFAULTS["bg_model"]
        or args.bg_order != _BG_DEFAULTS["bg_order"]
        or args.bg_samples != _BG_DEFAULTS["bg_samples"]
        or args.bg_random
        or args.bg_grad_descent
        or args.bg_border != _BG_DEFAULTS["bg_border"]
    )


def _apply_bg_model_to_fits(path: Path, args) -> dict:
    """Post-stack background extraction pass on the main output FITS
    (card 35 / item 22: ``--bg-model rbf`` + the --bg-* sampling knobs).

    Reads the stacked FITS (channels-first (3,H,W) as written by the
    pipeline, channels-last tolerated), fits the chosen model per channel on
    shared luminance samples via ``background.extract_background`` and
    subtracts it (Siril ``remove_gradient`` SUBTRACT: ``img - bg + bg_mean``,
    clipped at 0).  RBF failure raises loudly (StackError) — never a silent
    poly fallback (doctrine 5); the poly-degenerate case falls back to the
    explicit global per-channel median (card §10) with a printed notice.

    Stamps BGPROC/BGSAMP provenance cards and returns a telemetry dict.
    """
    from astropy.io import fits as _fits

    from astrostack.background import extract_background, subtract_background

    with _fits.open(path, mode="readonly", memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()

    bg, meta = extract_background(
        data,
        model=args.bg_model,
        order=args.bg_order,
        samples=args.bg_samples,
        smoothing=args.bg_smoothing,
        correction="subtract",
        random=args.bg_random,
        grad_descent=args.bg_grad_descent,
        border=args.bg_border,
    )
    if bg is None:
        # Poly degenerate (too few samples / ill-conditioned): explicit
        # global per-channel median fallback (card §10, v4 pattern).
        print(
            f"Background: poly fit degenerate ({meta.get('reason')}); "
            "falling back to global per-channel median subtraction"
        )
        if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
            chans = range(3)
            shape = (3, 1, 1)
        elif data.ndim == 3 and data.shape[-1] == 3 and data.shape[0] != 3:
            chans = range(3)
            shape = (1, 1, 3)
        else:
            chans = None
            shape = None
        if chans is None:
            finite = data[np.isfinite(data)]
            meds = float(np.median(finite)) if finite.size else 0.0
        else:
            meds = np.array(
                [
                    float(np.median(data[c][np.isfinite(data[c])]))
                    if np.any(np.isfinite(data[c])) else 0.0
                    for c in chans
                ],
                dtype=np.float32,
            ).reshape(shape)
        cleaned = np.clip(data - meds, 0.0, None).astype(np.float32)
        meta = {**meta, "fallback": "global_median", "n_samples": 0}
        proc_tag = "GMED"
        n_samples = 0
    else:
        cleaned = subtract_background(data, bg, meta["bg_mean"])
        proc_tag = "RBF-TPS" if args.bg_model == "rbf" else f"POLY{args.bg_order}"
        n_samples = meta["n_samples"]

    header["BGPROC"] = (proc_tag, "Card-35 background extraction model")
    header["BGSAMP"] = (int(n_samples), "Background samples used")
    _fits.PrimaryHDU(data=cleaned.astype(np.float32), header=header).writeto(
        path, overwrite=True
    )
    return meta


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


def _recommendation_from_args(args) -> dict:
    """--no-auto-config: the plan's inputs are the command line itself.

    Returns the full key set ``plan.build_plan`` requires (it raises on a
    missing key by design) with the values the pre-pilot ``ProcessingConfig``
    path used for this door, and the caller pins every decision so the plan
    reasons say "pinned by the user" — never "the agent recommended".
    """
    device, tile_mb = "cpu", 64
    try:
        from astrostack.device import adaptive_config

        dev = adaptive_config()
        device = dev["device"]
        tile_mb = dev["tile_mb"]
    except Exception:
        pass
    palette = "RGB"
    if args.palette in ("SHO", "HOO", "FORAXX"):
        palette = args.palette.upper()
    return {
        "mode": "fast" if args.fast else "best" if args.best else "balanced",
        "stacking": args.stack_method or "sigma_clip",
        "registration": args.reg_method or "auto",
        "quality_threshold": float(
            args.quality_threshold if args.quality_threshold is not None else 0.0
        ),
        "warm_fraction": 0.0,
        "equalize_cfa": False,
        "cfa_split": False,
        "palette": palette,
        "drizzle": bool(args.drizzle),
        "drizzle_cfa": False,
        "catalog_assisted_registration": False,
        "device": "cpu" if not args.gpu else device,
        "tile_mb": tile_mb,
        "debayer_method": "vng",
        "denoise_method": "none",
        "deconv_method": "none",
        "source_extraction": "sextractor",
        "quality_mask": "none",
        # card 68 / AP-16 policy inputs: unmeasured here (no analysis runs),
        # so the policy's colour/deconv choices fall to their honest defaults
        # (user pins override everything anyway).
        "mean_star_count": 0.0,
        "median_fwhm": None,
        "reasons": ["--no-auto-config: values from the command line"],
    }


def cmd_stack(args):
    """Stack images with quality filtering and registration."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    # Card 51 M3b rule (card 57 §3): this door is the pilot now — anything the
    # pilot/services path cannot express is REFUSED loudly before any input
    # I/O, never silently served by the old RAM path.  (--stack-method
    # winsorized/linear_fit used to be refused here for a different reason —
    # StreamingStack could not express them; stack_fits implements all 9
    # combines natively, so they are routed now.)
    refusals = []
    if getattr(args, "lucky", False):
        frac = getattr(args, "lucky_fraction", None)
        if frac is not None and frac >= 1.0:
            # Historical no-op semantics kept (card 57 §3): a fraction >= 1
            # means "keep every frame", i.e. the plain combination — no
            # unmoved feature is being requested here.
            print("Notice: --lucky-fraction >= 1 keeps every frame; falling "
                  "back to the plain combination")
        else:
            refusals.append(
                "--lucky: lucky imaging is a RAM StreamingStack "
                "selection and has no file-level form yet (card 57 §3)")
    if args.sigma != 4.0:
        refusals.append(
            f"--sigma {args.sigma}: the Plan has no sigma decision field yet, "
            "so the pilot could not audit it (card 57 §3)")
    if args.drizzle_scale != 2.0:
        refusals.append(
            f"--drizzle-scale {args.drizzle_scale}: the Plan has no "
            "drizzle-scale decision field yet (card 57 §3)")
    if args.cfa_pattern:
        refusals.append(
            "--cfa-pattern: the Plan has no cfa-pattern decision field yet "
            "(card 57 §3)")
    if refusals:
        raise SystemExit(
            "astrostack-adv stack (pilot door): " + "; ".join(refusals))

    input_files = _find_fits(args.input)
    if not input_files:
        print(f"Error: no FITS files found", file=sys.stderr)
        return 1

    # Idempotence (card 70): a run must not ingest its OWN outputs as
    # lights — running the command twice in one directory used to feed the
    # second run RGB outputs with no CFA metadata and die on --register.
    # Explicitly printed, never a silent drop.
    _out_path = Path(args.output)
    _own_outputs = {
        _out_path.resolve(),
        _out_path.with_name(_out_path.stem + "_finish.fits").resolve(),
        _out_path.with_name(_out_path.stem + "_sources.fits").resolve(),
    }
    _kept = [p for p in input_files if p.resolve() not in _own_outputs]
    if len(_kept) != len(input_files):
        print(f"Note: excluded {len(input_files) - len(_kept)} previous "
              "output file(s) of this command from the input set")
        input_files = _kept
    if not input_files:
        print("Error: the input set is only this command's own outputs",
              file=sys.stderr)
        return 1

    print(f"Found {len(input_files)} input files")

    # Post-stack stages: RL/deblend ride the file-level services (card 57);
    # the card-35 --bg-* and card-36 --deconv-mode passes stay file-level
    # after the services.  All optional and OFF by default.
    try:
        rl_iters, rl_psf = None, 15
        if args.deconv_rl:
            rl_iters, rl_psf = _parse_rl_args(
                args.deconv_iters, args.deconv_psf
            )
        deconv_mode, deconv_iters, deconv_fwhm = _parse_deconv_args(args)
        _parse_bg_args(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.bg_model == "poly" and args.bg_smoothing != _BG_DEFAULTS["bg_smoothing"]:
        print("NOTE: --bg-smoothing applies to --bg-model rbf only; "
              "ignored for poly")
    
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

    from astrostack.integration.services import ServiceOptions
    from astrostack.pilot.plan import DECISION_FIELDS
    from astrostack.pilot.run import analyze as pilot_analyze
    from astrostack.pilot.run import run as pilot_run

    # The brain recommends, the user overrides and pins (card 51 §3.3): an
    # explicit flag becomes a recommendation override PLUS a pin, through the
    # single door vocabulary (pilot.plan.PANEL_PINS / route_user_choices,
    # card 60 §2 — the GUI worker routes through the same map).
    choices = {}
    pinned_keys = set()
    if args.stack_method:
        choices["stacking"] = args.stack_method
        pinned_keys.add("stacking")
    if args.reg_method:
        choices["registration"] = args.reg_method
        pinned_keys.add("registration")
    if args.quality_threshold is not None:
        choices["quality_threshold"] = float(args.quality_threshold)
        pinned_keys.add("quality_threshold")
    if args.drizzle:
        choices["drizzle"] = True
        pinned_keys.add("drizzle")
    if not use_gpu:
        choices["device"] = "cpu"
        pinned_keys.add("device")

    analysis = None
    if args.no_auto_config:
        # "No brain": the plan's inputs are the command line itself, and
        # every decision is pinned (the plan reasons then say "pinned by the
        # user", never "the agent recommended").
        recommendation = _recommendation_from_args(args)
    else:
        print("AI agent: auto-analyzing dataset before stacking "
              "(--no-auto-config to disable)")
        analysis = pilot_analyze(input_files)
        from astrostack.ai.agent import recommend_config

        recommendation = recommend_config(analysis)
    from astrostack.pilot.plan import route_user_choices

    recommendation, plan_pins = route_user_choices(
        recommendation, choices, pinned_keys,
        mode="fast" if args.fast else "best" if args.best else None,
    )
    pinned = set(plan_pins)
    if args.no_auto_config:
        pinned |= set(DECISION_FIELDS)
    if pinned:
        print(f"User-pinned (AI won't override): {', '.join(sorted(pinned))}")

    palette_arg = None
    if args.palette == "auto":
        _p = str(recommendation.get("palette", "RGB")).upper()
        if _p in ("SHO", "HOO", "FORAXX") and recommendation.get("cfa_split"):
            palette_arg = _p
    elif args.palette != "none":
        palette_arg = args.palette.upper()

    _sp_arg = getattr(args, "spatial_deconv", None)
    services = ServiceOptions(
        palette=palette_arg,
        color_calibrate=bool(args.color_cal),
        rl_iters=rl_iters,
        rl_psf_size=rl_psf or 15,
        deblend=args.deblend,
        auto_finish=not args.no_auto_finish,
        finish_crop=not args.no_finish_crop,
        local_bayes=bool(getattr(args, "local_bayes", False)),
        local_bayes_device="auto",
        local_bayes_strict=bool(getattr(args, "local_bayes", False)) is False,
        export_format=args.export,
        export_saturation_boost=args.saturation_boost,
        scene_regime_auto=not bool(args.no_auto_config),
        spatial_deconv=bool(_sp_arg) if _sp_arg is not None else False,
        spatial_deconv_pinned=(_sp_arg is not None) or bool(args.no_auto_config),
        spatial_deconv_use_gpu=bool(getattr(args, "gpu", True)),
    )

    def progress(msg, frac):
        bar_w = 30
        filled = int(bar_w * frac)
        bar = "█" * filled + "░" * (bar_w - filled)
        print(f"\r  [{bar}] {frac:.0%}  {msg:<50}", end="", flush=True)

    try:
        stage_trace = None
        if getattr(args, "stage_trace", False):
            from astrostack.qc.stage_trace import StageTrace

            stage_trace = StageTrace(Path(args.output))
        result = pilot_run(
            input_files, Path(args.output),
            analysis=analysis,
            recommendation=recommendation,
            pinned=pinned,
            services=services,
            overwrite=True,
            progress_callback=progress if not args.quiet else None,
            stage_trace=stage_trace,
        )
        if stage_trace is not None:
            # Card 136: the per-stage view (which step changed the image)
            summary = stage_trace.finish()
            print(f"\nastrostack: stage trace: {summary['md']}")
            print(f"astrostack: stage data:   {summary['jsonl']}")
        # Card 35 (C35/item 22): opt-in post-stack background extraction on
        # the main output.  With every --bg-* flag at its default nothing
        # runs here — the output is byte-identical to the pre-card behaviour.
        # RBF failure raises StackError (loud, suggests --bg-model poly);
        # poly-degenerate falls back to the global median with a notice.
        if _bg_custom_requested(args):
            out_path = Path(args.output)
            if not out_path.is_file():
                raise RuntimeError(
                    f"Background pass: output FITS not found: {out_path}"
                )
            bg_meta = _apply_bg_model_to_fits(out_path, args)
            print(
                f"  Background ({bg_meta.get('model')}): "
                f"{bg_meta.get('n_samples')} samples, "
                f"{bg_meta.get('time_ms', 0.0):.0f} ms"
                + (" [global-median fallback]"
                   if bg_meta.get("fallback") else "")
            )
        # Card 36 (item 23): opt-in post-stack deconvolution on the linear
        # output FITS.  With --deconv-mode none (default) nothing runs and
        # the output is byte-identical to the pre-card behaviour.  Errors are
        # loud (StackError propagates) — deconv_no_psf when no PSF is
        # measurable and no FWHM was flagged (card 36 §10.1).
        if deconv_mode is not None:
            out_path = Path(args.output)
            if not out_path.is_file():
                raise RuntimeError(
                    f"Deconvolution pass: output FITS not found: {out_path}"
                )
            deconv_meta = _apply_deconv_pass(
                out_path, deconv_mode, deconv_iters, deconv_fwhm
            )
            print(
                f"  Deconv ({deconv_mode}): "
                f"{deconv_meta.get('iterations_used', deconv_iters)} "
                f"iterations, PSF FWHM "
                f"{deconv_meta.get('psf_fwhm', 0.0):.2f} px "
                f"({deconv_meta.get('psf_source', 'measured')})"
            )
        print()
        print("\n=== Processing Complete ===")
        print(f"  Used:    {result.frames_kept} frames")
        if result.frames_excluded:
            print(f"  Excluded (auto-exclude gate): {result.frames_excluded}")
        print(f"  Time:    {result.seconds:.1f}s (stack)")
        print(f"  Output:  {args.output}")
        if result.not_applied:
            print(f"  NOT APPLIED: {', '.join(result.not_applied)}")
        if result.services is not None:
            s = result.services
            if s.palette:
                print(f"  Palette: {s.palette}")
            if s.color_cal is not None:
                print(f"  Colour calibration: gains={s.color_cal.get('gains')} "
                      f"stars={s.color_cal.get('n_stars_used', 0)}")
            if s.deblend is not None:
                print(f"  Deblend: {s.deblend['sources']} sources "
                      f"({s.deblend['pixels_labeled']} px labeled) → "
                      f"{Path(args.output).stem}_sources.fits")
            if s.rl is not None:
                print(f"  RL deconvolution: {s.rl['iterations_used']}/{s.rl['requested']} "
                      f"iterations used (TV-damped, PSF {s.rl['psf_size']})")
            if s.finish_path:
                print(f"  Auto-finish: {s.finish_path}")
            for preview in s.export_paths:
                print(f"  Preview: {preview}")
            for w in s.warnings:
                print(f"  NOTE: {w}")
        # AP-9 / card 69: the "chose X because Y" report — every plan
        # decision with the evidence sentence it carries.  It runs AFTER the
        # output is written and must never fail the run: guarded and null-
        # safe (a stubbed or minimal result may carry no plan).
        try:
            plan_obj = getattr(result, "plan", None)
            if plan_obj is not None:
                print("\n  Decisions (chosen because):")
                for label, attr in DECISION_FIELDS.items():
                    choice = getattr(plan_obj, attr)
                    print(f"    {label} = {choice.value} — {choice.reason}")
            if result.self_check is not None:
                ok = bool(result.self_check.get("ok"))
                print("  Self-check: " + ("OK" if ok else "REFUSED ("
                      + "; ".join(result.self_check["reasons"]) + ")"))
        except Exception as exc:
            print(f"  NOTE: decision report unavailable ({exc})")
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


def cmd_combine(args):
    """Combine separate per-filter mono stacks into a palette-mapped RGB."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from astrostack.narrowband import combine_filter_stacks

    palette = args.palette.upper()
    if palette == "HOO":
        if len(args.inputs) != 2:
            print("Error: HOO combine needs exactly 2 stacks: <Ha> <OIII>", file=sys.stderr)
            return 1
        plane_paths = {"ha": args.inputs[0], "oiii": args.inputs[1]}
    else:
        if len(args.inputs) != 3:
            print(
                f"Error: {palette} combine needs exactly 3 stacks: <SII> <Ha> <OIII>",
                file=sys.stderr,
            )
            return 1
        plane_paths = {
            "sii": args.inputs[0], "ha": args.inputs[1], "oiii": args.inputs[2],
        }

    try:
        out = combine_filter_stacks(
            plane_paths, palette, Path(args.output), overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Palette {palette} combined → {out}")
    return 0


def _optimize_threads():
    import os
    n = os.cpu_count() or 4
    workers = max(1, n - 1)
    # OMP pinned to 1 and Numba capped at min(8, cores-1) — same rationale as
    # cli.py:_optimize_threads (OMP=cores-1 fights the 4-worker registration
    # pool; Numba prange x 4 workers oversubscribes 4x at the default 32).
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, max(1, n - 1))))
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(workers))



def cmd_spcc(args):
    """Spectrophotometric color calibration (SPCC) on a FITS image."""
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    from pathlib import Path
    import numpy as np
    from astropy.io import fits
    from astrostack.celestial.calib.auto_pcc import auto_pcc

    path = Path(args.input)
    out = Path(args.output)
    with fits.open(path, mode="readonly", memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header
    # normalize to channels-last (H, W, 3)
    if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        rgb = np.transpose(data, (1, 2, 0))
    elif data.ndim == 3 and data.shape[-1] == 3:
        rgb = data
    else:
        rgb = None
    if rgb is None:
        _save_fits(data, out, {"SPCC": "SKIPPED"})
        print(f"SPCC skipped: input is not RGB (mono/other layout); output unchanged -> {out}")  # noqa: E501
        return 0

    # WCS from header
    wcs = None
    try:
        from astropy.wcs import WCS
        wcs = WCS(header)
        # A stacked RGB FITS is a 3-axis cube whose WCS usually describes only
        # the 2 sky axes — for such cubes `is_celestial` is False even though
        # the sky axes are valid.  Accept when the celestial axes exist and
        # slice them out (photometry needs the 2-D mapping).
        if wcs is not None and wcs.pixel_n_dim >= 2 and wcs.has_celestial:
            if wcs.pixel_n_dim > 2:
                wcs = wcs.sub([1, 2])
        else:
            wcs = None
    except Exception:
        wcs = None
    if wcs is None:
        print("SPCC requires WCS. Run plate solve first.", file=sys.stderr)
        return 1

    try:
        # Auto-PCC policy (card 65 / AP-5): v2 when star integrity + catalog
        # readiness pass, else v1 — no user selector.  PCCFALLBACK/PCCWHITE
        # are stamped below so the master tells which engine ran and why not.
        res = auto_pcc(rgb, wcs)
    except Exception as exc:
        logger.warning("SPCC calibration failed (%s); writing input unchanged", exc)
        _save_fits(data, out, {"SPCC": "SKIPPED",
                               "PCCFALLBACK": f"engine_error ({exc})"[:67]})
        print(f"SPCC skipped: calibration failed ({exc}); output unchanged -> {out}")
        return 0

    # PhotometricCalibrationResult stores the calibrated image in .rgb
    # (calibrated_rgb does not exist — reading it silently wrote the input
    # unchanged while stamping APPLIED).
    out_img = np.asarray(res.rgb, dtype=np.float32)
    applied = out_img.shape == rgb.shape and bool(np.max(np.abs(out_img - rgb)) > 0)
    if not applied:
        _save_fits(data, out, {"SPCC": "SKIPPED",
                               "SPCCMETHOD": str(res.method),
                               "PCCFALLBACK": str(res.fallback_reason or "NONE")[:67]})
        print(f"SPCC skipped: calibration produced no change; output unchanged -> {out}")
        return 0
    # save channels-first
    if out_img.ndim == 3 and out_img.shape[2] == 3:
        out_img = np.transpose(out_img, (2, 0, 1))
    prov = res.provenance
    stamps = {"SPCC": "APPLIED", "SPCCMETHOD": str(res.method),
              "PCCFALLBACK": str(res.fallback_reason or "NONE")[:67]}
    if prov is not None and prov.white_ref:
        stamps["PCCWHITE"] = str(prov.white_ref)
    _save_fits(out_img, out, stamps)
    print(f"SPCC applied ({res.method}, {res.n_matches} matches) -> {out}")
    return 0

def build_parser() -> argparse.ArgumentParser:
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
    p.add_argument("--stack-method", choices=["average", "median", "sigma_clip", "weighted", "winsorized", "linear_fit"],
                   default=None,
                   help="Default: chosen by the AI agent from dataset analysis")
    p.add_argument("--reg-method", choices=["auto", "dft", "star"], default=None,
                   help="Default: chosen by the AI agent from dataset analysis. "
                        "dft = FFT phase correlation, last-resort translation-only "
                        "rung of the auto ladder (peak/secondary >= 1.5)")
    p.add_argument("--quality-threshold", type=float, default=None,
                   help="Default: chosen by the AI agent (keeps ~80%% of frames)")
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--drizzle", action="store_true")
    p.add_argument("--no-auto-config", action="store_true",
                   help="Disable the pre-stack AI agent analysis")
    p.add_argument("--drizzle-scale", type=float, default=2.0,
                   help="Drizzle output scale; default is Siril-style 2x")
    p.add_argument("--cfa-pattern", choices=["RGGB", "GRBG", "BGGR", "GBRG"],
                   help="Explicit CFA override when FITS metadata is absent/wrong")
    p.add_argument("--color-cal", action="store_true",
                   help="Enable star white-balance color calibration (default off)")
    p.add_argument("--no-finish-crop", action="store_true",
                   help="keep the <100%%-coverage dither border "
                        "(card 148: default crops it before the background fit)")
    p.add_argument("--no-auto-finish", action="store_true",
                   help="Disable the automatic post-stack finish (BE + SCNR + denoise)")
    p.add_argument("--palette", choices=["auto", "SHO", "HOO", "FORAXX", "none"],
                   default="auto",
                   help="Narrowband false-color convention (Hubble SHO = SII/Ha/OIII "
                        "→ R/G/B). auto = AI agent decides when cfa_split is on; "
                        "none = never map")
    p.add_argument("--local-bayes", dest="local_bayes", action="store_true",
                   default=None,
                   help="card-61 analytic denoise on the linear master "
                        "(autopilot default; manual runs must ask for it, F52)")
    p.add_argument("--no-local-bayes", dest="local_bayes", action="store_false",
                   help="skip the analytic denoise (the pre-integration behaviour)")
    p.add_argument("--export", choices=["none", "jpg", "png", "both"], default="jpg",
                   help="write preview exports")
    p.add_argument("--stage-trace", action="store_true",
                   help="write a per-stage image trace (which step changed "
                        "the image): <output>.stages.md + .stages.jsonl + "
                        "JPEG snapshots per stage")
    p.add_argument("--saturation-boost", type=float, default=1.15,
                   help="RGB saturation multiplier for JPG/PNG previews")
    # GPU is the default; only the opt-out needs a flag (--gpu was a no-op).
    p.add_argument("--no-gpu", action="store_false", dest="gpu",
                   help="Force CPU processing (GPU is used by default)")
    p.add_argument("-q", "--quiet", action="store_true")
    # Wave-3 wired modules (deblend / lucky / RL) — all optional, OFF by default.
    p.add_argument("--deblend", action="store_true",
                   help="Post-stack PAIS watershed deblending: write "
                        "<output>_sources.fits segmentation labels + counts")
    p.add_argument("--lucky", action="store_true",
                   help="Replace the plain weighted/mean combination with lucky "
                        "imaging (sharpness-ranked top fraction of frames)")
    p.add_argument("--lucky-fraction", type=float, default=None,
                   help="Top fraction of sharpest frames kept by --lucky "
                        "(default 0.5; must be in (0, 1)); >= 1 falls back to "
                        "the plain combination")
    p.add_argument("--deconv-rl", action="store_true",
                   help="Post-stack Richardson-Lucy deconvolution via the "
                        "legacy in-pipeline hook (synthesized Gaussian PSF). "
                        "Mutually exclusive with --deconv-mode")
    p.add_argument("--deconv-mode", choices=["none", "rl", "wiener"],
                   default="none",
                   help="Card-36 deconvolution pass on the linear output "
                        "FITS (default none = identical to today): rl = FFT "
                        "Richardson-Lucy (TV-regularized, early stop 0.002, "
                        "Siril deconvolution.c:171-179 parity), wiener = "
                        "one-pass Wiener. PSF from --deconv-psf-fwhm or "
                        "measured (Moffat fit); with neither, the run fails "
                        "loudly (deconv_no_psf) instead of synthesizing a "
                        "PSF silently")
    p.add_argument("--deconv-iters", type=int, default=None,
                   help="RL iterations, 1..200 (default 12 with "
                        "--deconv-mode, 15 with legacy --deconv-rl)")
    p.add_argument("--deconv-psf", type=int, default=None,
                   help="Legacy --deconv-rl Gaussian PSF size, odd 3..61 "
                        "(default 15); ignored by --deconv-mode")
    p.add_argument("--deconv-psf-fwhm", type=float, default=None,
                   help="PSF FWHM in pixels for --deconv-mode (Moffat "
                        "kernel, beta=4.765); default: measured from the "
                        "stack via quality/psf Moffat fits — if no star is "
                        "measurable the run raises deconv_no_psf")
    p.add_argument("--spatial-deconv", dest="spatial_deconv", action="store_true",
                   default=None,
                   help="Force ON AP-41 spatially-varying Poly2+Ridge PSF OLA "
                        "deconvolution (auto-routed by AP-40 regime when omitted)")
    p.add_argument("--no-spatial-deconv", dest="spatial_deconv", action="store_false",
                   help="Disable AP-41 spatially-varying deconvolution even in autopilot mode")
    # Card 35 (C35) background-extraction options — all OFF by default
    # (--bg-model poly = today's behaviour: no extra post-stack pass).
    p.add_argument("--bg-model", choices=["poly", "rbf"], default="poly",
                   help="Background model for the opt-in post-stack pass: "
                        "poly (default; Siril weighted 2-D polynomial) or "
                        "rbf (Siril thin-plate spline k=0.5*r^2*log(r^2), "
                        "smoothing-mapped, evaluated on a 1/4 grid + "
                        "bilinear). rbf failures are loud (StackError) — "
                        "retry with --bg-model poly")
    p.add_argument("--bg-order", type=int, default=2,
                   help="Polynomial order 1-4 for --bg-model poly "
                        "(default 2)")
    p.add_argument("--bg-samples", type=int, default=20,
                   help="Sample-count target for background placement "
                        "(default 20; grid uses ceil(sqrt(n)) lines/side)")
    p.add_argument("--bg-random", action="store_true",
                   help="Random-quadrant sample placement (seeded, "
                        "deterministic) instead of the even grid")
    p.add_argument("--bg-grad-descent", action="store_true",
                   help="Snap samples to local dark spots via patch-median "
                        "gradient descent (max 100 steps, Siril/SetiAstro "
                        "AutoDBE style)")
    p.add_argument("--bg-smoothing", type=float, default=0.5,
                   help="RBF smoothing 0-1 (default 0.5 = Siril s = "
                        "1e-4*mean(K); rbf model only)")
    p.add_argument("--bg-border", type=int, default=0,
                   help="Exclude this many pixels around the frame edge "
                        "from background sampling (default 0 = off)")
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
    p.add_argument("-m", "--method", choices=["auto", "star"], default="auto")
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

    # spcc
    p = sub.add_parser("spcc", help="Spectrophotometric color calibration (SPCC)")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_spcc)
    
    # info
    p = sub.add_parser("info", help="Show system and GPU information")
    p.set_defaults(func=cmd_info)

    # combine
    p = sub.add_parser(
        "combine",
        help="Combine per-filter mono stacks into a scientific palette RGB "
             "(multi-session SHO/HOO)",
    )
    p.add_argument("inputs", nargs="+",
                   help="SHO/FORAXX: <SII stack> <Ha stack> <OIII stack>; "
                        "HOO: <Ha stack> <OIII stack>")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--palette", choices=["SHO", "HOO", "FORAXX"], default="SHO")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_combine)

    return parser


def main(argv=None):
    _optimize_threads()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
