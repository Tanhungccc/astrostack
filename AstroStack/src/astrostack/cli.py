"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Pin OpenBLAS to a single thread BEFORE any astrostack/numpy import:
# OpenBLAS reads OPENBLAS_NUM_THREADS once at library load, so setting it
# later (e.g. in _optimize_threads) has no effect in this process.
# Registration and combine are memory-bandwidth-bound on this platform;
# multi-threaded BLAS only oversubscribes the host.  Users may still
# override via the environment variable (setdefault honors it).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Cap Numba's prange thread pool (fast_kernels.py parallel=True regions) at
# 8: 4 registration workers x 32-thread prange oversubscribes the host 4x.
# Like OpenBLAS above, Numba reads this at import, so pin it before any
# astrostack import; users may still override via the environment.
os.environ.setdefault(
    "NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) - 1)))
)

# Card 109: the heavy command modules (and through them scipy 343 / cv2
# 94 / astropy.coordinates 169 modules) are imported AT THEIR USE SITES,
# not here — ``astrostack --help`` and the arg parser must not pay for a
# computation branch that never runs.  The light leaves stay top-level:
# errors, backends and fits_io import none of the fat families (measured).
from astrostack.backends import BackendError
from astrostack.errors import StackError
from astrostack.fits_io import discover_fits_files


def _apply_palette_to_fits_file(path: Path, palette: str, *, overwrite: bool) -> None:
    """Apply a scientific narrowband palette to a stacked FITS in place.

    Works on either plane layout ((3, H, W) from the out-of-core stack or
    (H, W, 3) from the in-memory pipeline) via
    ``astrostack.narrowband.map_planes`` and stamps a PALETTE header card.
    """
    import numpy as np
    from astropy.io import fits

    from astrostack.narrowband import map_planes

    path = Path(path)
    with fits.open(path, mode="readonly", memmap=False) as hdul:
        data = None
        header = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = hdu.data
                header = hdu.header.copy()
                break
    if data is None:
        raise StackError(f"No image data in {path}")
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 3 or 3 not in (arr.shape[0], arr.shape[-1]):
        raise StackError(
            f"--palette needs a 3-plane stack, {path} has shape {arr.shape} "
            "(did you stack with --cfa-split?)"
        )
    mapped = map_planes(arr, palette)
    # Preserve the stack's full provenance header (NSTACK, STACKMTH,
    # calibration cards, …) and stamp the palette on top of it.
    hdu = fits.PrimaryHDU(
        data=np.asarray(mapped, dtype=np.float32),
        header=header,
    )
    hdu.header["PALETTE"] = str(palette).upper()
    hdu.writeto(path, overwrite=overwrite)


def _apply_star_removal_to_fits_file(path: Path, mode: str) -> None:
    """Apply algorithmic star removal to a finished FITS in place (post-step).

    Rewrites ``path`` with a STARREM header card (``"1"``).  With
    ``mode="stars-map"`` also writes a ``<stem>_stars.fits`` sidecar holding
    the star map (1.0 where a star was removed, else 0.0).  Works on either
    plane layout ((3, H, W) from the CLI stack/postprocess outputs) or mono
    (H, W).
    """
    import numpy as np
    from astropy.io import fits

    from astrostack.star_removal import remove_stars

    path = Path(path)
    with fits.open(path, mode="readonly", memmap=False) as hdul:
        hdu = next(
            (h for h in hdul if getattr(h, "data", None) is not None), None
        )
        if hdu is None:
            raise StackError(f"No image data in {path}")
        data = np.asarray(hdu.data, dtype=np.float32)
        header = hdu.header.copy()
    if data.ndim == 3 and data.shape[-1] == 3 and data.shape[0] != 3:
        arr = np.moveaxis(data, -1, 0)
    else:
        arr = data
    if mode == "stars-map":
        cleaned, star_map = remove_stars(arr, return_star_map=True)
    else:
        cleaned, star_map = remove_stars(arr), None
    if cleaned.ndim == 3 and cleaned.shape[0] != 3:
        cleaned = np.moveaxis(cleaned, -1, 0)
    for key in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
        header.remove(key, ignore_missing=True, remove_all=True)
    out_hdu = fits.PrimaryHDU(
        data=np.asarray(cleaned, dtype=np.float32), header=header
    )
    out_hdu.header["STARREM"] = (
        "1",
        "Star removal applied (algorithmic PSF subtraction)",
    )
    out_hdu.writeto(path, overwrite=True, checksum=True)
    if mode == "stars-map" and star_map is not None:
        sidecar = path.with_name(path.stem + "_stars.fits")
        sm = star_map
        if sm.ndim == 3 and sm.shape[0] != 3:
            sm = np.moveaxis(sm, -1, 0)
        map_hdu = fits.PrimaryHDU(
            data=np.asarray(sm, dtype=np.float32), header=header
        )
        map_hdu.header["STARREM"] = ("1", "Star removal applied")
        map_hdu.header["CONTENT"] = (
            "STARMAP",
            "Star map: 1 where stars removed, else 0",
        )
        map_hdu.writeto(sidecar, overwrite=True, checksum=True)
        print(f"Star map written to: {sidecar.resolve()}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astrostack",
        description="Process astronomical image data without loading the dataset into RAM.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    process_parser = commands.add_parser(
        "process",
        help="one-command autopilot (AP-9): 0 processing knobs — the brain "
             "plans, the gated engine stacks, the services finish, the "
             "self-check verdicts, and every choice is reported with its reason",
    )
    process_parser.add_argument("input_dir", type=Path)
    process_parser.add_argument("-o", "--output", type=Path, required=True)
    process_parser.add_argument(
        "--quiet", action="store_true", help="suppress the progress bar")
    process_parser.add_argument(
        "--stage-trace", action="store_true",
        help="diagnostic: write a per-stage image trace (which step "
             "changed the image) - <output>.stages.md/.stages.jsonl + JPEG "
             "snapshots per stage; changes no pixels")

    stack_parser = commands.add_parser(
        "stack", help="register and/or mean-stack FITS frames from a directory"
    )
    stack_parser.add_argument("input_dir", type=Path)
    stack_parser.add_argument("output", type=Path)
    stack_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help=(
            "processing device; 'auto' is the GPU-default posture (ADR 32): "
            "CUDA when a usable GPU is present, with loud telemetry-tagged "
            "fallbacks to CPU on backend-init failure or mid-run device "
            "errors.  Escapes: '--device cpu' forces the host path; "
            "ASTROSTACK_GPU=0 disables CUDA device-wide; "
            "ASTROSTACK_WARP_DEVICE=0 keeps the GPU stack but runs every "
            "registration warp on the CPU Keys contract"
        ),
    )
    stack_parser.add_argument(
        "--backend", dest="device", choices=("auto", "cpu", "cuda"),
        help=argparse.SUPPRESS,
    )
    stack_parser.add_argument(
        "--adaptive", dest="adaptive", action="store_true", default=True,
        help=(
            "adaptive backend selection: size-based CPU/GPU crossover for "
            "registration and small-device work (default: on)"
        ),
    )
    stack_parser.add_argument(
        "--no-adaptive", dest="adaptive", action="store_false",
        help=argparse.SUPPRESS,
    )
    stack_parser.add_argument(
        "--backend-crossover", type=int, metavar="N",
        help=argparse.SUPPRESS,
    )
    stack_parser.add_argument(
        "--workers", type=int, default=0,
        help=(
            "parallel CPU frame workers; 0 selects a bounded safe default; "
            "the registration pre-pass caps its worker pool at 4 "
            "(memory-bandwidth-bound) regardless of this value"
        ),
    )
    stack_parser.add_argument(
        "--tile-mb", type=_tile_mb_arg, default=None,
        help=(
            "approximate memory budget per tile in MiB, or 'auto' to size "
            "the tile from 90%% of currently free VRAM/RAM minus the "
            "selected pipeline's buffers "
            "(without the flag: auto from device probe)"
        ),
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
        "--dark-optim", action="store_true",
        help=(
            "per-frame noise-minimizing dark optimization (Siril calibrate "
            "-opt parity): a golden-section search fits each frame's dark "
            "scale k0 in [0, 2] to minimize the calibrated-frame noise; "
            "requires --dark-bias-subtracted (a bias-inclusive dark would "
            "make the fit chase the bias pedestal)"
        ),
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
        choices=("translation", "similarity", "star", "homography"),
        default="translation",
        help=(
            "translation uses phase correlation; similarity uses ECC "
            "for bounded rotation and scale (requires --register-grbg); "
            "homography uses star triangles + DLT/RANSAC and is available "
            "only with --drizzle --drizzle-engine v2"
        ),
    )
    stack_parser.add_argument(
        "--registration-min-quality",
        type=float,
        default=0.25,
        help=(
            "similarity registration quality guard: when the mean ECC "
            "quality across frames falls below this threshold the "
            "registration pre-pass is re-estimated on the robust "
            "translation path (0 disables; default 0.25)"
        ),
    )
    stack_parser.add_argument(
        "--combine",
        choices=(
            "mean",
            "median",
            "sigma-clip",
            "hybrid",
            "winsorized-sigma",
            "weighted",
            "weighted_sigma_clip",
            "opt_wmean",
            "linear-fit",
            "mad",
            "median-sigma",
            "percentile",
            "gesd",
            "min",
            "max",
            "sum",
        ),
        default="mean",
        help=(
            "combination method, with where it runs: mean streams "
            "per-pixel sums; sigma-clip refines streaming mean/std; "
            "winsorized-sigma, median, weighted_sigma_clip, linear-fit, "
            "mad, median-sigma and percentile buffer every frame of each "
            "tile in memory before combining (peak memory scales with "
            "frame count x tile size; --tile-mb accounts for it); "
            "weighted keeps streaming weighted sums and equals mean unless "
            "--quality-from supplies per-frame scores. "
            "weighted_sigma_clip rejects per-pixel outliers with robust "
            "median+MAD statistics and combines the survivors with a "
            "per-frame weighted mean (uses --weight auto or --quality-from "
            "like weighted; requires at least 3 frames). mad, "
            "median-sigma, percentile and gesd are Siril-exact "
            "(stacking/rejection_float.c) and small-stack friendly: mad "
            "uses --sigma-low/high as raw-MAD scales; median-sigma "
            "replaces outliers with the running median; percentile uses "
            "--sigma-low/high as fractions of the per-pixel median and "
            "requires values in [0, 1] (Siril defaults 0.2/0.1); gesd "
            "uses --sigma-low as the max outlier fraction of the frame "
            "count and --sigma-high as the alpha p-value (Siril defaults "
            "0.1/0.05); min/max/sum are streaming extremes (no rejection). "
            "opt_wmean is the optimal weighted mean with winsorized "
            "outlier rejection: per-pixel inverse-variance weights "
            "w=1/(read_noise^2+gain*(x+bias)) after replacing samples "
            "beyond +/- kappa*1.4826*MAD with the boundary value (kappa "
            "default 4); with gain=0 and read_noise=0 it reduces to the "
            "plain winsorized mean. See --opt-gain/--opt-bias/"
            "--opt-read-noise/--opt-kappa"
        ),
    )
    stack_parser.add_argument(
        "--opt-gain",
        type=float,
        default=1.0,
        help=(
            "gain (e-/ADU) for the opt_wmean shot-noise variance model "
            "sigma^2 = read_noise^2 + gain*(x + bias); 0 with "
            "--opt-read-noise 0 gives uniform weights (plain mean)"
        ),
    )
    stack_parser.add_argument(
        "--opt-bias",
        type=float,
        default=0.0,
        help="bias pedestal (ADU) for the opt_wmean shot-noise variance model",
    )
    stack_parser.add_argument(
        "--opt-read-noise",
        type=float,
        default=0.0,
        help="read noise (ADU) for the opt_wmean variance model",
    )
    stack_parser.add_argument(
        "--opt-kappa",
        type=float,
        default=4.0,
        help="winsorized rejection kappa in robust MAD units for opt_wmean "
        "(default: 4, i.e. ~4 sigma for Gaussian noise)",
    )
    stack_parser.add_argument(
        "--quality-from",
        type=Path,
        default=None,
        help=(
            "JSON file with a list of per-frame quality scores (one "
            "number per input frame, in the sorted input order reported "
            "at startup); requires --combine weighted or "
            "weighted_sigma_clip; non-positive scores drop a frame, "
            "all-non-positive falls back to uniform"
        ),
    )
    stack_parser.add_argument(
        "--weight",
        choices=("uniform", "auto"),
        default="uniform",
        help=(
            "per-frame weight source for --combine weighted / "
            "weighted_sigma_clip: uniform (default) or auto — measure "
            "each frame's star count, FWHM and SNR (center crop, CPU "
            "pre-pass) and weight proportionally, with a robust MAD clamp "
            "so one outlier frame cannot skew the distribution; overrides "
            "--quality-from"
        ),
    )
    stack_parser.add_argument(
        "--weight-auto-clip",
        type=float,
        default=5.0,
        help=(
            "zero-weights frames whose auto weight falls below this "
            "percentile of the distribution (default 5; 0 disables the "
            "clip); only applies with --weight auto"
        ),
    )
    stack_parser.add_argument(
        "--rejection-map",
        type=Path,
        default=None,
        help=(
            "write an 8-bit rejection-map sidecar of shape (N_frames, H, "
            "W) marking rejected samples (1 = rejected) while stacking; "
            "rejection-style combiners record their per-sample decisions, "
            "non-rejection methods write an all-false map. When this path "
            "already exists and --drizzle is used, it is consumed (not "
            "overwritten) so rejected satellites/hot pixels stay out of "
            "the drizzled result"
        ),
    )
    stack_parser.add_argument(
        "--drizzle",
        action="store_true",
        help=(
            "resample the registered frames onto a supersampled grid "
            "(Fruchter & Hook drizzle) instead of combining them; "
            "requires --register-grbg"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-map",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "split-half sentinel: stack two seeded random-balanced frame "
            "halves as a pure observer, then write <PATH> as a float32 "
            "z-map sidecar (group-mean difference / model-floored "
            "sigma_pred; NaN = never sampled) plus a uint8 MASK extension "
            "with the Hough-confirmed repair mask. Detection targets "
            "single-frame artifacts (satellite trails, cosmic rays) at "
            "exactly their final-stack SNR; persistent defects cancel by "
            "design and remain sigma-clip's job. Drizzle-native sentinels "
            "are deferred: drizzle inherits repairs through the rejection "
            "sidecar, so run --sentinel-repair on the combine pass"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-repair",
        action="store_true",
        help=(
            "after --sentinel-map analysis, re-open the raw frames only "
            "inside padded boxes around confirmed trails, identify the "
            "offender frame(s), and re-combine those pixels with the main "
            "combiner (no estimator switch, no seam). Uses the persisted "
            "registration estimates (created/reused automatically) so "
            "repaired pixels align pixel-identically with the stack. "
            "Aborts with an error when the confirmed mask exceeds "
            "--sentinel-cap; not combinable with --drizzle"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-k",
        type=float,
        default=None,
        metavar="Z",
        help=(
            "sentinel per-pixel trigger threshold in sigma units "
            "(default: 2.0); confirmation is always the global Hough on "
            "the full-frame map, so per-pixel false triggers alone repair "
            "nothing"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-cap",
        type=float,
        default=None,
        metavar="PCT",
        help=(
            "repair budget as a percentage of the frame area (default: "
            "1.0); a confirmed mask above the cap aborts the repair run "
            "with an actionable error instead of silently repairing less"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-seed",
        type=int,
        default=None,
        help=(
            "seed for the sentinel frame split (default: derived from the "
            "input fingerprints, deterministic per frame set + grouping)"
        ),
    )
    stack_parser.add_argument(
        "--sentinel-grouping",
        choices=("random", "wbal"),
        default="random",
        help=(
            "sentinel frame deal: random (seeded random-balanced, "
            "decorrelates the period-16 virtual dither) or wbal "
            "(weight-greedy balanced deal on top of the seeded shuffle, "
            "equalizes total weight for weighted combines)"
        ),
    )
    stack_parser.add_argument(
        "--drizzle-output",
        choices=("cfa", "rgb"),
        default="cfa",
        help="v2 output: raw CFA planes or debayered RGB",
    )
    stack_parser.add_argument(
        "--drizzle-bitpix",
        type=int,
        choices=(16, 32),
        default=32,
        help="v2 output bit depth (16 halves the file)",
    )
    stack_parser.add_argument(
        "--drizzle-engine",
        choices=("legacy", "v2", "auto"),
        default="legacy",
        help=("drizzle implementation: legacy tile path, v2 raw-CFA "
              "counts path, or auto (v2 for eligible CFA, legacy otherwise)"),
    )
    stack_parser.add_argument(
        "--drizzle-scale",
        type=float,
        default=1.0,
        help=(
            "drizzle output pixel scale relative to input (default: 1.0). "
            "RGB output requires 1.0; use 2.0+ only with --drizzle-output cfa."
        ),
    )
    stack_parser.add_argument(
        "--drizzle-pixfrac",
        type=float,
        default=0.9,
        help="drizzle drop pixfrac in (0, 1] (default: 0.9)",
    )
    stack_parser.add_argument(
        "--drizzle-kernel",
        choices=("square", "point", "turbo", "gaussian", "lanczos2", "lanczos3"),
        default="square",
        help=(
            "legacy drizzle redistribution kernel (default: square, "
            "flux-conserving). v2 is square-only"
        ),
    )
    stack_parser.add_argument(
        "--engine",
        choices=("auto", "fused", "tiled"),
        default="auto",
        help=(
            "stacking engine route (ADR 33): auto sends every fused-eligible "
            "invocation to the frame-major fused GPU engine when CUDA is "
            "usable (measured 11x vs tiled on 50x4K, parity 0.000 ADU, M45 "
            "verdict unchanged), else tiles; 'fused' forces the fused engine "
            "and loudly refuses ineligible flags; 'tiled' always tiles"
        ),
    )
    stack_parser.add_argument(
        "--fused-engine", action="store_true",
        help=(
            "legacy alias of --engine fused (force the frame-major fused "
            "GPU engine; loud-refuse contract unchanged)"
        ),
    )
    stack_parser.add_argument(
        "--fused-affine-cache",
        type=Path,
        default=None,
        help=(
            "tiled registration-cache JSON (per-frame source_map) for the "
            "fused engine; enables similarity/rotation (P0.2b). Requires "
            "--no-auto-exclude and no filters/weights"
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
        default=None,
        help="upper clipping threshold in standard deviations; leave unset "
             "for the star-safe default (6.0 for winsorized-sigma, 3.0 "
             "otherwise) — symmetric 3.0 deletes point sources that "
             "sub-pixel dither splays across neighbouring pixels",
    )
    stack_parser.add_argument(
        "--sigma-iterations",
        type=int,
        default=3,
        help="sigma-clipping refinement rounds for --combine sigma-clip, "
        "honored on every device including CUDA (default: 3)",
    )
    stack_parser.add_argument(
        "--reject-saturated", action="store_true",
        help="exclude pixels at the integer FITS ceiling (8-bit/16-bit images only)",
    )
    stack_parser.add_argument(
        "--warm-fraction",
        type=float,
        default=0.0,
        help=(
            "repair warm pixels pre-debayer: threshold at this fraction of "
            "the sigma-gated hot level above the local same-colour median "
            "(0 disables; typical deep-sky value 0.3-0.5)"
        ),
    )
    stack_parser.add_argument(
        "--cfa-split",
        action="store_true",
        help=(
            "stack independent R/G/B super-pixel planes at half resolution "
            "instead of debayering (narrowband-safe: no interpolation across "
            "colour sites); combines with --register-grbg"
        ),
    )
    stack_parser.add_argument(
        "--equalize-cfa",
        action="store_true",
        default=None,
        help=(
            "Siril calibrate -equalize_cfa parity (ON by default since card 61 "
            "§21): per frame, equalize the raw CFA colour-class gains to the "
            "green level BEFORE cosmetic correction/debayer, so per-frame "
            "channel drift (H-alpha excess on R sites, LP/moisture gradients) "
            "no longer smears nebula contrast in the stack.  Measured on 20 M45 "
            "frames: sensor cast R/G = 1.0080 -> 1.0000 and delta_e_sky "
            "1.875 -> 0.220 (Siril 1.2.6: 0.196).  Suppressed automatically when "
            "a flat is supplied (it already carries the channel response) or in "
            "--cfa-split mode (each class IS a different filter there)."
        ),
    )
    stack_parser.add_argument(
        "--no-equalize-cfa",
        dest="equalize_cfa",
        action="store_false",
        help="keep the sensor's own CFA-class response (default is to equalise)",
    )
    stack_parser.add_argument(
        "--no-virtual-dither",
        action="store_true",
        help=(
            "disable the deterministic sub-pixel dither applied to "
            "identity-transform registered frames (it mixes neighbouring "
            "sensor pixels so fixed-pattern noise averages down; measured "
            "stacked noise 24.9 -> 11.8 ADU on 150 Seestar LP frames)"
        ),
    )
    stack_parser.add_argument(
        "--palette",
        choices=("none", "SHO", "HOO", "FORAXX"),
        default="none",
        help=(
            "scientific false-color convention applied to a --cfa-split "
            "stack: HOO merges the two OIII planes (dual-band filters), "
            "SHO keeps SII/Ha/OIII plane order, FORAXX uses the dynamic "
            "Blanshan blend. Requires --cfa-split"
        ),
    )
    stack_parser.add_argument(
        "--star-removal",
        choices=("off", "stars", "stars-map"),
        default="off",
        help=(
            "post-process the stack: detect stars and subtract fitted PSFs "
            "(stars rewrites the output; stars-map also writes "
            "<output>_stars.fits with the star map)"
        ),
    )
    stack_parser.add_argument(
        "--star-recovery",
        action="store_true",
        help=(
            "recover stars erased by per-frame AI star suppression (Seestar "
            "LP data): blend the second-max frame excess back into the "
            "master where it exceeds robust noise. Works on --cfa-split "
            "plane stacks and on registered RGB stacks (--register-grbg); "
            "the master layout is auto-detected from the output resolution. "
            "On registered stacks the recovery measures evidence on the "
            "stack's own calibrated+registered frames (card 50 T2-core) and "
            "writes a <master>_starrrec.json position sidecar. Opt-in, off "
            "by default, until the falsification gate passes."
        ),
    )
    stack_parser.add_argument(
        "--star-recovery-gain",
        type=float,
        default=1.0,
        help="blend gain for --star-recovery (default 1.0)",
    )
    stack_parser.add_argument(
        "--star-recovery-dark-scale",
        type=float,
        default=1.0,
        help=(
            "dark scale for --star-recovery registered evidence (multiplies "
            "the dark master before subtraction; default 1.0 = exposure-"
            "ratio already applied by the stack)"
        ),
    )
    stack_parser.add_argument(
        "--star-recovery-min-frames",
        type=int,
        default=2,
        help=(
            "minimum frames in which a candidate must independently appear "
            "for --star-recovery to recover it (cross-frame consistency; "
            "0/1 disables the gate). Default 2 rejects satellite/cosmic "
            "trails"
        ),
    )
    stack_parser.add_argument(
        "--star-recovery-detect-mode",
        choices=("legacy", "psf_fdr"),
        default="legacy",
        help=(
            "candidate detection for --star-recovery: legacy (local-MAD z "
            "+ object priors) or psf_fdr (SExtractor-style mesh background + "
            "PSF-matched significance + Benjamini-Hochberg FDR gate; keeps "
            "fainter consistent stars while capping false positives)"
        ),
    )
    stack_parser.add_argument(
        "--star-recovery-min-color-planes",
        type=int,
        default=2,
        help=(
            "minimum planes with real per-plane excess evidence for a "
            "candidate to be recovered (default 2). 1 admits single-plane "
            "candidates (hot pixels / CR / CA fringes) which blend as "
            "colored blobs; set 0 to disable the guard"
        ),
    )
    stack_parser.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing output or discard an incomplete checkpoint",
    )
    stack_parser.add_argument(
        "--resume", action="store_true",
        help="resume a compatible interrupted stack from its last completed tile",
    )
    stack_parser.add_argument(
        "--normalize",
        choices=(
            "none", "add", "mul", "addscale", "mulscale",
            "addscale-rgb", "mulscale-rgb",
        ),
        default="none",
        help=(
            "per-frame normalization mode (Siril -norm): none (default), "
            "add, mul, addscale, mulscale; the -rgb variants normalize each "
            "channel separately (fixes per-frame color drift across the "
            "night — vault Nợ R5)"
        ),
    )
    stack_parser.add_argument("--filter-fwhm-min", type=float, default=None)
    stack_parser.add_argument("--filter-fwhm-max", type=float, default=None)
    stack_parser.add_argument("--filter-round-min", type=float, default=None)
    stack_parser.add_argument("--filter-round-max", type=float, default=None)
    stack_parser.add_argument("--filter-bkg-min", type=float, default=None)
    stack_parser.add_argument("--filter-bkg-max", type=float, default=None)
    stack_parser.add_argument(
        "--auto-exclude",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "E25 dawn-ramp gate (default on): exclude trailing frames whose "
            "sky level or monotone trend contaminates the stack (card 41 "
            "PR3). Use --no-auto-exclude to stack every frame regardless."
        ),
    )
    stack_parser.add_argument(
        "--keep-ramp-frames",
        action="store_true",
        help=(
            "auditable override for --auto-exclude: the gate still runs and "
            "logs every verdict, but no frame is excluded from the stack"
        ),
    )
    stack_parser.add_argument(
        "--stats-only",
        action="store_true",
        help=(
            "read-only gate report: print each frame's ramp-gate statistics "
            "and verdict, emit one telemetry line, and exit without writing "
            "any FITS output (no stack, no registration)"
        ),
    )
    stack_parser.add_argument(
        "--deadline-ms",
        type=float,
        default=1500.0,
        help="hard offline WCS plate-solve deadline in milliseconds (default: 1500)",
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
    postprocess_parser.add_argument(
        "--denoise",
        action="store_true",
        help="also softly shrink low-amplitude detail outside star masks "
        "(lossy; changes downstream noise statistics)",
    )
    postprocess_parser.add_argument(
        "--denoise-mode",
        choices=("nlm", "epf", "wavelet"),
        default=None,
        help="denoise algorithm when --denoise is set (default: legacy "
        "star-masked soft-threshold)",
    )
    postprocess_parser.add_argument(
        "--ghost-mask",
        action="store_true",
        help="mask ghost/scattered-light regions (DeepGhostDetector, or the "
        "analytic ray-trace fallback) and fill them with a robust local "
        "background before background/denoise",
    )
    postprocess_parser.add_argument(
        "--transient-mask",
        action="store_true",
        help="mask cosmic-ray pixels and trails and fill them with a robust "
        "local background before background/denoise",
    )
    postprocess_parser.add_argument(
        "--star-removal",
        choices=("off", "stars", "stars-map"),
        default="off",
        help=(
            "post-process the result: detect stars and subtract fitted PSFs "
            "(stars rewrites the output; stars-map also writes "
            "<output>_stars.fits with the star map)"
        ),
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
        choices=("linear", "asinh", "ghs", "auto_ghs"),
        default="linear",
        help="display stretch applied after automatic ZScale limits "
             "(ghs = generalized hyperbolic, auto_ghs = AutoGHS3)",
    )
    preview_parser.add_argument(
        "--asinh-q",
        type=float,
        default=8.0,
        help="asinh curve strength; larger values lift faint display levels",
    )
    preview_parser.add_argument(
        "--ghs-b",
        type=float,
        default=None,
        help="Payne GHS bias b (Siril PAYNE_NORMAL); set to enable Payne "
             "GHS instead of the legacy modified-asinh curve",
    )
    preview_parser.add_argument(
        "--ghs-lp",
        type=float,
        default=0.0,
        help="Payne GHS shadow protection LP in [0, SP] (default: 0)",
    )
    preview_parser.add_argument(
        "--ghs-hp",
        type=float,
        default=1.0,
        help="Payne GHS highlight protection HP in [SP, 1]; <1 preserves star "
             "cores (default: 1)",
    )
    preview_parser.add_argument(
        "--rgb-blend",
        action="store_true",
        help="Siril RGBBLEND clipping when Payne GHS is active (prevents "
             "colour fringes around saturated star cores)",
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
        "--gaia-mag-limit", type=float, default=18.0,
        help="faintest Gaia G magnitude to include (default: 18; cached offline)",
    )
    color_parser.add_argument(
        "--match-radius", type=float, default=3.0,
        help="star-to-catalog matching tolerance in arcsec (default: 3)",
    )
    color_parser.add_argument(
        "--pcc-engine",
        choices=("v1", "v2"),
        default="v1",
        help=(
            "Gaia photometry engine: v1 = detection + aperture matches "
            "(BP-RP colour model); v2 = card 44 XP-spectra physics (forced "
            "PSF photometry at catalog positions, sensor-response curves, "
            "Teff white point, per-gain uncertainty; needs the L1x "
            "xp_sampled pack). Default v1."
        ),
    )
    color_parser.add_argument(
        "--sensor-profile",
        type=str, default=None,
        help="v2 only: sensor response profile name under "
        "data/calib/sensor_profiles/ (default: bundled generic model curve)",
    )
    color_parser.add_argument(
        "--white-ref",
        type=str, default=None,
        help="v2 only: white reference as teff:<K> (default teff:6500)",
    )
    color_parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="fail loudly (exit 2) when Gaia photometry cannot be trusted "
        "instead of degrading to star WB / gray world",
    )
    color_parser.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing output FITS file",
    )

    optimize_parser = commands.add_parser(
        "optimize",
        help="1-click AI auto-optimize a linear stacked master FITS "
        "(auto-crop, ABE, color calibration, smart stretch, optional RL "
        "deconvolution)",
    )
    optimize_parser.add_argument("input", type=Path, help="linear master FITS")
    optimize_parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=None,
        help="output directory (alternative to --out-dir)",
    )
    optimize_parser.add_argument(
        "--crop-margin",
        type=int,
        default=8,
        help="extra border pixels to crop beyond the detected empty edges (default: 8)",
    )
    optimize_parser.add_argument(
        "--sigma",
        type=float,
        default=2.5,
        help="ABE sigma-clip threshold in robust (MAD) sigmas (default: 2.5)",
    )
    optimize_parser.add_argument(
        "--no-deconv",
        action="store_true",
        help="skip the optional Richardson-Lucy deconvolution step",
    )
    optimize_parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: positional output_dir)",
    )

    annotate_parser = commands.add_parser(
        "annotate",
        help="report catalog object annotations for a plate-solved FITS (JSON)",
    )
    annotate_parser.add_argument("input", type=Path, help="FITS image (WCS required)")
    annotate_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="write JSON report to file (default: stdout)",
    )

    commands.add_parser(
        "quality",
        help="report sampled noise, stellar PSF, contrast, and existing WCS metrics",
    ).add_argument("input", type=Path)
    return parser


def _tile_mb_arg(value: str) -> int | str:
    """Parse ``--tile-mb``: a non-negative integer or the literal ``auto``."""
    if str(value).strip().lower() == "auto":
        return "auto"
    try:
        tile_mb = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--tile-mb must be a non-negative integer or 'auto'"
        ) from None
    if tile_mb < 0:
        raise argparse.ArgumentTypeError(
            "--tile-mb must be a non-negative integer or 'auto'"
        )
    return tile_mb


def _infer_pipeline_stages(args: argparse.Namespace) -> list[str]:
    """Map the selected stack flags onto device.py pipeline-stage names.

    Mirrors the routing in ``fits_stack.stack_fits``: ``--cfa-split`` with
    ``--drizzle`` runs the full-resolution registered debayer path, so the
    super-pixel (``cfa``) stage is dropped and ``register`` is present.
    """
    stages: list[str] = []
    if args.combine in {
        "weighted_sigma_clip", "winsorized-sigma", "median", "linear-fit",
        "gesd", "mad", "median-sigma", "percentile",
    }:
        stages.append("wsc")
    if args.register_grbg or (args.cfa_split and args.drizzle):
        stages.append("register")
    if args.drizzle:
        stages.append("drizzle")
    if args.cfa_split and not args.drizzle:
        stages.append("cfa")
    return stages


def _resolve_auto_tile_mb(args: argparse.Namespace, n_frames: int | None = None) -> int:
    """Resolve ``--tile-mb auto`` to a concrete tile size in MiB."""
    from astrostack import device as _device

    return _device.calculate_optimal_tile_size(
        None, _infer_pipeline_stages(args), n_frames=n_frames
    )


def _run_stats_only(input_paths: list[Path], args: argparse.Namespace) -> int:
    """``stack --stats-only``: read-only E25 ramp-gate report (card 41 §B.5).

    Runs discovery (already done by the caller) + the bounded 1/4-downsample
    stats pass + frozen rule v1, prints the per-frame table and writes ONE
    ``frames_auto_excluded`` telemetry line beside the requested output.
    Nothing else is written: no output FITS, no registration, no tiles.
    Read-only on the data; always exits 0 (verification, not a gate).
    """
    from astrostack.fits_stack import _telemetry, inspect_inputs
    from astrostack.quality.auto_exclusion import (
        ExclusionPolicy,
        collect_ramp_stats,
        decide_exclusions,
        rolling_window_rho,
    )

    paths = [Path(path).resolve() for path in input_paths]
    shape, _header = inspect_inputs(paths, [])
    policy = ExclusionPolicy()
    stats = collect_ramp_stats(paths, shape, policy=policy)
    decision = decide_exclusions(stats, policy, apply=False)
    rolling = rolling_window_rho(stats, policy=policy)
    print(
        f"stats-only: {len(stats)} frames, policy {decision.policy_id}, "
        f"M* = {decision.m_star:.6g} ADU (series median of "
        f"star-masked medians)",
        flush=True,
    )
    print(
        f"{'frame':<40} {'masked_median':>14} {'ratio_vs_M*':>12} "
        f"{'rho_w':>8}  verdict",
        flush=True,
    )
    for verdict, rho in zip(decision.verdicts, rolling):
        rho_text = (
            "-"
            if rho is None or rho != rho  # None = too few frames; NaN = flat window
            else f"{rho:+.3f}"
        )
        ratio_text = (
            f"{verdict.ratio_vs_ref:11.2f}x"
            if verdict.ratio_vs_ref == verdict.ratio_vs_ref  # NaN guard
            else "-"
        )
        print(
            f"{verdict.name:<40} {verdict.median:14.6g} {ratio_text:>12} "
            f"{rho_text:>8}  {verdict.verdict}",
            flush=True,
        )
    gated = [v for v in decision.verdicts if v.verdict != "KEEP"]
    print(
        f"stats-only: {len(gated)} frame(s) flagged for exclusion "
        f"(R2 {'fired' if decision.r2_fired else 'silent'}, "
        f"onset index {decision.r2_onset}); nothing written.",
        flush=True,
    )
    _telemetry(
        {
            "event": "frames_auto_excluded",
            "stats_only": True,
            "count": len(gated),
            "policy": decision.policy_id,
            "m_star": round(float(decision.m_star), 6)
            if decision.m_star == decision.m_star
            else None,
            "keep_ramp_frames": False,
            "r2_fired": decision.r2_fired,
            "r2_onset": decision.r2_onset,
            "window_rho": (
                None if decision.window_rho is None
                else round(float(decision.window_rho), 6)
            ),
            "reasons": [
                {
                    "name": v.name,
                    "median": round(float(v.median), 6),
                    "ratio_vs_ref": (
                        round(float(v.ratio_vs_ref), 6)
                        if v.ratio_vs_ref == v.ratio_vs_ref
                        else None
                    ),
                    "rule": v.rule,
                }
                for v in gated
            ],
        },
        Path(args.output).resolve(),
    )
    return 0


def _wcs_seed_from_header(header) -> tuple[tuple[float, float] | None, float | None]:
    """Extract the (RA, DEC) seed (deg) + optional pixel scale from a header.

    Accepts the plain ``RA``/``DEC`` float-degrees pair (Seestar raw frames)
    or an already-solved ``CRVAL1``/``CRVAL2`` tangent point.  Pixel scale
    comes from ``SCALE`` (arcsec/px) when present; anything else defers to
    the bootstrapper's frozen nominal default (3.74"/px, card 34 §1).
    Values outside physical ranges mean "no seed" — a malformed seed must
    never steer the solver.
    """
    try:
        ra = header.get("RA")
        dec = header.get("DEC")
        seed = None
        if ra is not None and dec is not None:
            ra, dec = float(ra), float(dec)
            if 0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0:
                seed = (ra, dec)
        if seed is None:
            crval1 = header.get("CRVAL1")
            crval2 = header.get("CRVAL2")
            if crval1 is not None and crval2 is not None:
                ra, dec = float(crval1), float(crval2)
                if 0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0:
                    seed = (ra, dec)
        scale = None
        raw_scale = header.get("SCALE")
        if raw_scale is not None:
            scale = float(raw_scale)
            # Sanity band (arcsec/px): the solver's own gate is the Seestar
            # nominal 3.74"/px ±20 % (card 34 §1); 0.05-100 spans every
            # consumer camera from long-focal-length planetary (0.05) to
            # very short lenses (100) without trusting a corrupt header.
            if not (0.05 <= scale <= 100.0):
                scale = None
        return seed, scale
    except (TypeError, ValueError):
        return None, None


def _fused_unsupported(args, *, include_device: bool = True) -> list[str]:
    """Flags the fused engine cannot honor (card S3 loud-refuse contract).

    ``include_device=False`` drops the ``--device cpu`` entry: the ``auto``
    route (ADR 33) treats a CPU-only machine as "tiled", never a refusal —
    the refusal contract belongs to the forced ``--engine fused`` route.
    """
    unsupported = []
    if include_device and args.device == "cpu":
        unsupported.append("--device cpu (fused runs CUDA-only)")
    if args.drizzle:
        unsupported.append("--drizzle")
    if args.cfa_split:
        unsupported.append("--cfa-split")
    if args.dark_optim:
        unsupported.append("--dark-optim")
    if args.rejection_map is not None:
        unsupported.append("--rejection-map")
    if args.sentinel_map is not None or args.sentinel_repair:
        unsupported.append("--sentinel-*")
    # N7: --filter-* and --weight auto/--quality-from are fused-supported
    # now; weighted combines stay eligible only WITH a weight source (a
    # weighted combine without weights falls back to tiled, which owns
    # the uniform-weighted path natively).
    if args.combine in ("weighted", "weighted_sigma_clip") and (
        args.weight != "auto" and args.quality_from is None
    ):
        unsupported.append(
            f"--combine {args.combine} without --weight auto/--quality-from"
        )
    if args.registration_model not in {"translation", "similarity", "star"}:
        unsupported.append(
            "--registration-model (fused supports translation|similarity|star)"
        )
    if args.combine not in ("mean", "sigma-clip", "hybrid"):
        unsupported.append(
            f"--combine {args.combine} (fused: mean | sigma-clip | hybrid)"
        )
    if args.combine == "sigma-clip" and args.sigma_iterations != 3:
        unsupported.append(
            "--sigma-iterations (fused kappa-sigma is a fixed "
            "two-pass estimate)"
        )
    if args.reject_saturated:
        unsupported.append("--reject-saturated")
    if args.star_recovery:
        unsupported.append("--star-recovery")
    if args.palette != "none":
        unsupported.append("--palette")
    if args.star_removal != "off":
        unsupported.append("--star-removal")
    return unsupported


def _wcs_bootstrap_seed(
    input_paths: list[Path],
    output_path: Path,
    *,
    deadline_ms: float = 1500.0,
) -> dict | None:
    """Bootstrap the stack-header WCS from the FIRST frame (plan item 10).

    Optional-feature contract (doctrine 26 rule 5 distinction): a missing
    header seed or a missing catalog patch means the WCS feature never
    ENGAGED — that is an info line + a ``no_header_seed`` / ``no_catalog``
    ``wcs_bootstrap`` telemetry marker, and the stack proceeds exactly as
    before.  That is NOT a silent fallback of an engaged feature (the
    legacy WCS-less stack is the documented default output).  Once the
    feature IS engaged (seed + real catalog present), failures are typed
    and loud (:class:`WCSBootstrapError` with its reason on the event) but
    stay non-fatal for the stack per the item-10 card.

    The catalog is the production offline Gaia DR3 patch cache
    (``data/catalogs/gaia_dr3/v1/<patch>.parquet`` via
    ``load_cached_patch``); the builtin synthetic catalog is deliberately
    NOT acceptable here — it would stamp fabricated astrometry on real
    stacks.  Returns the ``wcs_to_header`` block for ``stack_fits(
    wcs_header=...)`` or None (WCS un-engaged).
    """
    if not input_paths:
        return None
    try:
        import numpy as np
        from astropy.io import fits as _fits

        from astrostack.errors import WCSBootstrapError
        from astrostack.fits_stack import _telemetry
        from astrostack.registration.wcs_bootstrap import (
            WCSBootstrapper,
            wcs_to_header,
        )

        # The WCS events are telemetry beside the output; stack_fits creates
        # that directory later, so create it here or the first event is
        # silently dropped by _telemetry's best-effort contract.
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        header = _fits.getheader(input_paths[0])
        seed, pixel_scale = _wcs_seed_from_header(header)
        if seed is None:
            print(
                "astrostack: WCS bootstrap not engaged: no RA/DEC seed in "
                f"{input_paths[0].name} (optional feature).",
                file=sys.stderr,
                flush=True,
            )
            _telemetry(
                {"event": "wcs_bootstrap", "status": "no_header_seed"},
                output_path,
            )
            return None
        from astrostack.celestial.catalogs.gaia_patch import load_cached_patch

        try:
            catalog = load_cached_patch(seed[0], seed[1])
        except WCSBootstrapError as exc:
            # Feature un-engaged: no real catalog patch for this field.
            print(
                f"astrostack: WCS bootstrap not engaged: {exc} "
                "(optional feature).",
                file=sys.stderr,
                flush=True,
            )
            _telemetry(
                {"event": "wcs_bootstrap", "status": "no_catalog",
                 "reason": exc.reason},
                output_path,
            )
            return None
        from astrostack.celestial.plate_solving import QuadHashParams

        params = QuadHashParams(
            pixel_scale_arcsec=pixel_scale,
            deadline_ms=float(deadline_ms),
        )
        bootstrapper = WCSBootstrapper(
            seed=seed,
            catalog=catalog,
            params=params,
            telemetry_sink=lambda event: _telemetry(event, output_path),
        )
        reference = _fits.getdata(input_paths[0], memmap=False)
        if reference.ndim == 3:
            axis = 0 if reference.shape[0] == 3 else -1
            reference = reference.mean(axis=axis)
        try:
            result = bootstrapper.bootstrap_reference(
                np.asarray(reference, dtype=np.float32)
            )
        except WCSBootstrapError as exc:
            # Engaged-but-failed: the bootstrapper already emitted the typed
            # ``wcs_bootstrap{status: failed, reason}`` event through the
            # sink; the stack continues WITHOUT WCS (item-10 card).
            print(
                f"astrostack: WCS bootstrap failed ({exc.reason}); "
                "stacking without WCS keys.",
                file=sys.stderr,
                flush=True,
            )
            return None
        solved = wcs_to_header(result)
        print(
            "astrostack: WCS bootstrap solved "
            f"(rms={result.rms_arcsec:.3f}\", quads="
            f"{result.stats.get('quads_matched')}); WCS keys stamped.",
            file=sys.stderr,
            flush=True,
        )
        return solved
    except Exception:  # probe posture: WCS must never fail a stack run
        return None


def _optimize_threads():
    """Maximize CPU throughput for non-GPU machines."""
    import os
    n = os.cpu_count() or 4
    workers = max(1, n - 1)
    # OMP pinned to 1: OMP=cores-1 fights the 4-worker registration pool and
    # nothing in-repo uses OpenMP.  OPENBLAS stays in the loop below, but the
    # module-top setdefault("OPENBLAS_NUM_THREADS", "1") already fixed it at
    # library-load time, so the later setdefault is a no-op (by design).
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # Cap Numba prange oversubscription (4 registration workers x N threads):
    # same min(8, cores-1) cap as the module-top pin (card 40 §3 change 1).
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, max(1, n - 1))))
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(workers))



def _run_annotate(args) -> int:
    """CLI report path for annotation (no GUI). Requires WCS in the FITS."""
    import json

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    from astrostack.annotation import entries_for_view

    source = Path(args.input).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    with fits.open(source, memmap=False) as hdus:
        hdu = hdus[0]
        header = hdu.header
        data = hdu.data
    if data is None:
        raise StackError(f"{source} has no primary image data")
    # Build WCS; refuse to guess — empty result if no celestial WCS.
    wcs = None
    try:
        w = WCS(header)
        if w.has_celestial:
            wcs = w
    except Exception:
        wcs = None
    if wcs is None:
        print(
            "astrostack: annotate: no celestial WCS in FITS header "
            "(plate-solve required); 0 annotations.",
            file=sys.stderr,
            flush=True,
        )
    entries = entries_for_view(wcs, np.asarray(data))
    payload = {
        "source": str(source),
        "has_wcs": wcs is not None,
        "count": len(entries),
        "entries": entries,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"Annotation report written to: {out}")
    else:
        print(text)
    return 0

def cmd_process(args) -> int:
    """AP-9 / card 69: THE one command ("một lệnh, 0 knob").

    Every processing choice lives in the brain (auto-config) and is
    reported with its reason; this door exposes only input, output and a
    quiet flag.  It delegates to the pilot door (``astrostack-adv stack``)
    so there is exactly ONE implementation of the chain: plan -> gated
    engine -> file-level services -> end-of-chain self-check.
    """
    from astrostack.cli_advanced import main as adv_main

    argv = ["stack", str(args.input_dir), "-o", str(args.output)]
    # 2026-11-27 4-arm real-data ablation (NGC7293_benchmark20 & NGC7023):
    # local_bayes=True left un-denoised 6-px RGB confetti islands around stars
    # & nebula knots, 15-30 px independent R/G/B blotches, bloated FWHM
    # (3.479 -> 4.261), hot_residue (0 -> 475 -> 2804), and overwrote the
    # linear master. Keep local_bayes OFF by default so the linear master stays
    # untouched and run_auto_finish handles clean denoising.
    if getattr(args, "quiet", False):
        argv.append("--quiet")
    if getattr(args, "stage_trace", False):
        argv.append("--stage-trace")
    return int(adv_main(argv) or 0)


def _resolve_equalize_cfa(args) -> bool:
    """Decide whether CFA-class equalisation actually runs (card 61 §21).

    Equalisation is ON by default because the sensor carries a real ~1 % cast
    (measured R/G = 1.0080 on 20 M45 frames) while Siril neutralises it internally
    (delta_e_sky 0.196 vs 0.220 equalised / 1.875 not).  Two situations must never
    double-correct:

    * a supplied flat already carries the per-channel response;
    * ``--cfa-split`` stacks independent R/G/B super-pixel planes, where each Bayer
      class IS a different filter -- levelling the classes would erase the signal the
      mode exists to separate (card 54).
    """
    requested = getattr(args, "equalize_cfa", None)     # None = auto (default)
    if requested is False:
        return False
    flat = getattr(args, "flat", None) is not None
    if requested is True:
        # An explicit request is honoured on every path that validates (the stack
        # then raises its own helpful error when no debayer/split path was chosen),
        # including --cfa-split, where R50's whole-frame gains are a pinned feature.
        if flat:
            print(
                "note: --equalize-cfa with a flat also supplied - the flat already "
                "carries the channel response, so this may double-correct",
                flush=True,
            )
        return True
    # auto (the default): only where it is both meaningful and safe.
    if flat:
        print(
            "note: CFA equalisation skipped because a flat was supplied "
            "(the flat already carries the channel response)",
            flush=True,
        )
        return False
    if getattr(args, "cfa_split", False):
        # card 54: in --cfa-split each Bayer class IS a different filter, so levelling
        # the classes by default would erase the signal the mode exists to separate.
        return False
    if str(getattr(args, "normalize", "none")).endswith("-rgb"):
        # addscale-rgb / mulscale-rgb already level the channels per frame, so an
        # additional class equalisation is a double correction (test_normalize_rgb
        # pins the resulting per-channel spread).
        return False
    return bool(getattr(args, "register_grbg", False))


def main(argv: list[str] | None = None) -> int:
    _optimize_threads()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "process":
        return cmd_process(args)
    if args.command == "stack":
        # Card 61 §21: equalisation is the default (Siril parity), but it must never
        # double-correct.  A supplied flat already carries the per-channel response,
        # and in --cfa-split mode each Bayer class is a different filter, so levelling
        # the classes would erase the signal the mode exists to separate (card 54).
        args.equalize_cfa = _resolve_equalize_cfa(args)
        # Adaptive backend policy knobs: feed the gpu module via environment
        # (it keeps this wiring out of the pipeline call graph).
        if not args.adaptive:
            os.environ["ASTROSTACK_ADAPTIVE"] = "0"
        else:
            os.environ.pop("ASTROSTACK_ADAPTIVE", None)
        if args.backend_crossover is not None:
            os.environ["ASTROSTACK_BACKEND_CROSSOVER"] = str(args.backend_crossover)
        # P0 perf skeleton: fingerprint + tier + decision log ONLY (card 40
        # §2 integration a).  Log-only until the P1-P7 scheduler item; every
        # probe is guarded so it can never fail a stack.
        try:
            from astrostack.perf.capability import collect_fingerprint, fingerprint_key
            from astrostack.perf.policy import auto_enabled, log_decision, resolve_tier

            _fp = collect_fingerprint()
            log_decision(
                {
                    "event": "perf_tier",
                    "tier": resolve_tier(_fp),
                    "fingerprint_key": fingerprint_key(_fp),
                    "auto": auto_enabled(),
                }
            )
            # Card 33 §4.1 preflight: kick the bounded microbench probe ONCE
            # per run.  ``policy.auto_enabled(fp)`` IS the collection policy —
            # a cold cache collects inline (budget 2.0 s) and the existing
            # ``perf_auto_collect`` JSONL event is emitted by
            # ``policy.log_decision`` (reused, never duplicated); a warm
            # cache, ``ASTROSTACK_PERF_AUTO=1`` or ``=0`` short-circuit
            # without probing.  The return value is deliberately ignored
            # here: routing is resolved inside stack_fits' planner gate, and
            # the first-run collect latch armed by THIS call is exactly what
            # keeps that gate legacy on a cold cache ("first run = collect +
            # no behavior flip").
            auto_enabled(_fp)
        except Exception:
            pass
    try:
        if args.command == "stack":
            input_paths = discover_fits_files(args.input_dir)
            print(f"Found {len(input_paths)} FITS frames.", flush=True)
            if args.stats_only:
                return _run_stats_only(input_paths, args)
            engine_route = "fused" if args.fused_engine else args.engine
            fused_blockers: list[str] = []
            if engine_route == "fused":
                fused_blockers = _fused_unsupported(args)
                if fused_blockers:
                    raise StackError(
                        "fused engine does not support: "
                        + ", ".join(fused_blockers)
                    )
            elif engine_route == "auto":
                from astropy.io import fits as _fits
                from astrostack import device as _device
                from astrostack.fits_io import detect_cfa_pattern as _detect_cfa_pattern

                fused_blockers = _fused_unsupported(args, include_device=False)
                if (
                    args.registration_model in {"similarity", "star"}
                    and args.auto_exclude
                    and args.fused_affine_cache is None
                ):
                    # Auto may fall back to the tiled engine; a forced fused
                    # run still raises the splice-contract error later.
                    fused_blockers.append(
                        "similarity + auto-exclude needs "
                        "--fused-affine-cache or --no-auto-exclude"
                    )
                if args.device == "cpu":
                    fused_blockers.append("--device cpu")
                elif not fused_blockers:
                    # Data-dependent eligibility (ADR 33): the fused engine
                    # is Bayer-CFA only — mono frames tile.  Peek frame 0's
                    # header (cheap; the same frame the WCS seed solves).
                    first_header = _fits.getheader(input_paths[0])
                    first_shape = (
                        int(first_header.get("NAXIS2", 0)),
                        int(first_header.get("NAXIS1", 0)),
                    )
                    if (
                        _detect_cfa_pattern(
                            first_header, args.cfa_pattern, first_shape
                        )
                        is None
                    ):
                        fused_blockers.append(
                            "no Bayer CFA pattern (mono frames tile)"
                        )
                    elif not _device.gpu_available():
                        fused_blockers.append("CUDA unavailable")
                        print(
                            "astrostack: notice: engine auto -> the fused "
                            "engine needs CUDA; falling back to the tiled "
                            "engine.",
                            file=sys.stderr,
                            flush=True,
                        )
            else:
                fused_blockers = ["--engine tiled"]
            if not fused_blockers:
                # Frame-major fused engine (card S3, ADR 33 auto-route):
                # GPU-only, translation registration, no tile loop.
                from astrostack.stacking.fused_gpu import (
                    QualityFilters,
                    stack_fused_gpu,
                )

                filters = QualityFilters(
                    fwhm_min=args.filter_fwhm_min,
                    fwhm_max=args.filter_fwhm_max,
                    round_min=args.filter_round_min,
                    round_max=args.filter_round_max,
                    bkg_min=args.filter_bkg_min,
                    bkg_max=args.filter_bkg_max,
                )
                weight_source = (
                    "auto"
                    if args.weight == "auto"
                    else ("file" if args.quality_from is not None else "none")
                )
                affine_maps = None
                if args.fused_affine_cache is not None:
                    from astrostack.stacking.fused_gpu import load_affine_cache

                    if args.auto_exclude:
                        raise StackError(
                            "--fused-affine-cache requires --no-auto-exclude "
                            "(P0.2b splice contract)."
                        )
                    if weight_source != "none" or any(
                        value is not None
                        for value in (
                            args.filter_fwhm_min,
                            args.filter_fwhm_max,
                            args.filter_round_min,
                            args.filter_round_max,
                            args.filter_bkg_min,
                            args.filter_bkg_max,
                        )
                    ):
                        raise StackError(
                            "--fused-affine-cache cannot be combined with "
                            "--filter-* or --weight/--quality-from (P0.2b)."
                        )
                    affine_maps = load_affine_cache(
                        Path(args.fused_affine_cache), len(input_paths)
                    )
                if affine_maps is None and args.registration_model in {
                    "similarity",
                    "star",
                }:
                    if args.auto_exclude:
                        raise StackError(
                            "--registration-model similarity/star on fused "
                            "requires --no-auto-exclude (P0.2b splice contract)."
                        )
                    from astrostack.fits_io import detect_cfa_pattern
                    from astrostack.fits_stack import _estimate_registrations
                    from astropy.io import fits as _fits

                    first_header = _fits.getheader(input_paths[0])
                    shape = (
                        int(first_header["NAXIS2"]),
                        int(first_header["NAXIS1"]),
                    )
                    cfa_patterns = {}
                    for path in input_paths:
                        pattern = detect_cfa_pattern(
                            _fits.getheader(path), args.cfa_pattern, shape
                        )
                        if pattern is None:
                            raise StackError(
                                "fused similarity needs Bayer CFA metadata "
                                f"(or --cfa-pattern) on every frame; {path} "
                                "has none."
                            )
                        cfa_patterns[path] = pattern
                    print(
                        "astrostack: notice: fused similarity pre-pass "
                        f"({len(input_paths)} frames, CPU ECC on green).",
                        file=sys.stderr,
                        flush=True,
                    )
                    estimates = _estimate_registrations(
                        input_paths,
                        shape,
                        model=args.registration_model,
                        saturation_limits={},
                        cfa_patterns=cfa_patterns,
                        warm_fraction=args.warm_fraction,
                        workers=min(max(1, args.workers), 8),
                        use_gpu=False,
                        min_quality=args.registration_min_quality,
                    )
                    affine_maps = [estimate.source_map for estimate in estimates]

                # Plan item 10 (card 34): the WCS seed is bootstrapped from
                # the FIRST frame — the same frame the fused phase reference
                # is built from — so the stamped WCS describes the stack's
                # registration reference.  Un-engaged (no header seed / no
                # catalog patch) or failed solve leaves the stack WCS-less,
                # exactly like the tiled route.
                wcs_header = _wcs_bootstrap_seed(
                    input_paths,
                    Path(args.output),
                    deadline_ms=float(getattr(args, "deadline_ms", 1500.0)),
                )
                stack_fused_gpu(
                    input_paths,
                    Path(args.output),
                    pattern=args.cfa_pattern,
                    warm_fraction=args.warm_fraction,
                    virtual_dither=not args.no_virtual_dither,
                    affine_maps=affine_maps,
                    bias_path=args.bias,
                    dark_path=args.dark,
                    flat_path=args.flat,
                    dark_bias_subtracted=args.dark_bias_subtracted,
                    combine=(
                        "sigma"
                        if args.combine == "sigma-clip"
                        else ("hybrid" if args.combine == "hybrid" else "mean")
                    ),
                    sigma_low=args.sigma_low,
                    sigma_high=(
                        3.0 if args.sigma_high is None else args.sigma_high
                    ),
                    normalize=args.normalize,
                    auto_exclude=args.auto_exclude,
                    keep_ramp_frames=args.keep_ramp_frames,
                    resume=args.resume,
                    overwrite=args.overwrite,
                    wcs_header=wcs_header,
                    filters=filters,
                    weight_source=weight_source,
                    quality_scores_path=args.quality_from,
                    weight_auto_clip=args.weight_auto_clip,
                    registration_model=args.registration_model,
                    equalize_cfa=args.equalize_cfa,
                )
                print(f"Stack written to: {args.output}")
                return 0
            tile_mb = args.tile_mb
            if tile_mb == "auto":
                tile_mb = _resolve_auto_tile_mb(args, n_frames=len(input_paths))
                available_gb = tile_mb / 0.9 / 1024
                print(
                    f"Auto-tuning tile size to {tile_mb} MB (Using 90% of "
                    f"{available_gb:.2f} GB Available VRAM)",
                    flush=True,
                )
            # Plan item 10 (card 34): optional WCS bootstrap from the FIRST
            # frame, solved ONCE before the stack.  Absence of a seed or a
            # real catalog patch leaves the feature un-engaged (info line +
            # marker event); an engaged-but-failed solve is typed and loud
            # but non-fatal.  None means NO WCS keys on the stack header.
            drizzle_engine = args.drizzle_engine
            if args.drizzle and drizzle_engine == "auto":
                v2_eligible = (
                    args.register_grbg
                    and not args.cfa_split
                    and not args.dark_optim
                    and not args.reject_saturated
                    and args.rejection_map is None
                    and args.sentinel_map is None
                    and not args.sentinel_repair
                    and args.quality_from is None
                    and args.weight != "auto"
                    and args.combine == "mean"
                    and args.drizzle_kernel == "square"
                    and args.registration_model != "star"
                    and not any(
                        getattr(args, field) is not None
                        for field in (
                            "filter_fwhm_min",
                            "filter_fwhm_max",
                            "filter_round_min",
                            "filter_round_max",
                            "filter_bkg_min",
                            "filter_bkg_max",
                        )
                    )
                )
                drizzle_engine = "v2" if v2_eligible else "legacy"
                print(
                    f"astrostack: drizzle engine auto -> {drizzle_engine}",
                    file=sys.stderr,
                    flush=True,
                )
            if args.drizzle and drizzle_engine == "v2":
                from astrostack.stacking.drizzle_v2_stack import stack_drizzle_v2

                if args.drizzle_kernel != "square":
                    raise StackError(
                        "--drizzle-kernel is legacy-only; the v2 core is "
                        "square-only."
                    )
                unsupported = []
                if args.registration_model == "star":
                    unsupported.append("--registration-model star")
                if args.cfa_split:
                    unsupported.append("--cfa-split")
                if args.dark_optim:
                    unsupported.append("--dark-optim")
                if args.rejection_map is not None:
                    unsupported.append("--rejection-map")
                if args.sentinel_map is not None or args.sentinel_repair:
                    unsupported.append("--sentinel-*")
                if args.quality_from is not None or args.weight == "auto":
                    unsupported.append("--quality-from/--weight auto")
                if any(getattr(args, f) is not None for f in (
                    "filter_fwhm_min", "filter_fwhm_max",
                    "filter_round_min", "filter_round_max",
                    "filter_bkg_min", "filter_bkg_max",
                )):
                    unsupported.append("--filter-*")
                if unsupported:
                    raise StackError(
                        "drizzle v2 does not support: " + ", ".join(unsupported)
                    )
                if not args.register_grbg:
                    raise StackError("drizzle v2 requires --register-grbg")
                stack_drizzle_v2(
                    input_paths, Path(args.output),
                    scale=args.drizzle_scale,
                    pixfrac=args.drizzle_pixfrac,
                    cfa_pattern=args.cfa_pattern,
                    normalize=args.normalize,
                    bias_path=args.bias,
                    dark_path=args.dark,
                    flat_path=args.flat,
                    dark_bias_subtracted=args.dark_bias_subtracted,
                    output_mode=args.drizzle_output,
                    bitpix=args.drizzle_bitpix,
                    equalize_cfa=args.equalize_cfa,
                    registration_model=args.registration_model,
                    registration_min_quality=args.registration_min_quality,
                    device=args.device,
                    overwrite=args.overwrite,
                )
                print(f"Stack written to: {args.output}")
                return 0
            if args.registration_model == "homography":
                raise StackError(
                    "homography registration is only available with "
                    "--drizzle --drizzle-engine v2"
                )
            wcs_header = _wcs_bootstrap_seed(
                input_paths,
                Path(args.output),
                deadline_ms=float(getattr(args, "deadline_ms", 1500.0)),
            )
            from astrostack.fits_stack import stack_fits

            result = stack_fits(
                input_paths,
                args.output,
                wcs_header=wcs_header,
                device=args.device,
                workers=args.workers,
                tile_mb=tile_mb,
                tile_rows=args.tile_rows,
                bias_path=args.bias,
                dark_path=args.dark,
                flat_path=args.flat,
                dark_bias_subtracted=args.dark_bias_subtracted,
                dark_optim=args.dark_optim,
                register_grbg=args.register_grbg,
                cfa_pattern=args.cfa_pattern,
                registration_model=args.registration_model,
                registration_min_quality=args.registration_min_quality,
                combine=args.combine,
                opt_wmean_gain=args.opt_gain,
                opt_wmean_bias=args.opt_bias,
                opt_wmean_read_noise=args.opt_read_noise,
                opt_wmean_kappa=args.opt_kappa,
                quality_from=args.quality_from,
                auto_weight=args.weight == "auto",
                weight_auto_clip=args.weight_auto_clip,
                allow_method_fallback=True,
                sigma_low=args.sigma_low,
                sigma_high=args.sigma_high,
                sigma_iterations=args.sigma_iterations,
                reject_saturated=args.reject_saturated,
                warm_fraction=args.warm_fraction,
                cfa_split=args.cfa_split,
                equalize_cfa=args.equalize_cfa,
                virtual_dither=not args.no_virtual_dither,
                rejection_map=args.rejection_map,
                drizzle=args.drizzle,
                drizzle_scale=args.drizzle_scale,
                drizzle_pixfrac=args.drizzle_pixfrac,
                drizzle_kernel=args.drizzle_kernel,
                sentinel_map=args.sentinel_map,
                sentinel_repair=args.sentinel_repair,
                sentinel_k=args.sentinel_k,
                sentinel_cap=args.sentinel_cap,
                sentinel_seed=args.sentinel_seed,
                sentinel_grouping=args.sentinel_grouping,
                normalize=args.normalize,
                filter_fwhm_min=args.filter_fwhm_min,
                filter_fwhm_max=args.filter_fwhm_max,
                filter_round_min=args.filter_round_min,
                filter_round_max=args.filter_round_max,
                filter_bkg_min=args.filter_bkg_min,
                filter_bkg_max=args.filter_bkg_max,
                auto_exclude=args.auto_exclude,
                keep_ramp_frames=args.keep_ramp_frames,
                overwrite=args.overwrite,
                resume=args.resume,
            )
            print(f"Stack written to: {args.output.resolve()}")
            if args.star_recovery:
                from astrostack.star_recovery import recover_suppressed_stars

                try:
                    stats = recover_suppressed_stars(
                        args.output,
                        list(result.kept_paths),
                        cfa_pattern=args.cfa_pattern or "GRBG",
                        gain=args.star_recovery_gain,
                        cross_frame_min=args.star_recovery_min_frames,
                        detect_mode=args.star_recovery_detect_mode,
                        min_color_planes=args.star_recovery_min_color_planes,
                        registrations=result.registrations,
                        bias_path=args.bias,
                        dark_path=args.dark,
                        flat_path=args.flat,
                        dark_bias_subtracted=args.dark_bias_subtracted,
                        dark_scale=args.star_recovery_dark_scale,
                        normalize=args.normalize,
                        equalize_cfa=args.equalize_cfa,
                        normalize_global=result.normalize_global,
                    )
                except ValueError as exc:
                    raise StackError(f"--star-recovery failed: {exc}") from exc
                print(
                    f"Star recovery executed ({stats['master_layout']} "
                    f"layout, {stats['evidence']} evidence): "
                    f"{stats['sources']} pixels blended, "
                    f"{stats['n_stars']} stars "
                    f"(gain={stats['gain']}); sidecar "
                    f"{stats.get('sidecar')}."
                )
            if args.palette != "none":
                if not args.cfa_split:
                    raise StackError("--palette requires --cfa-split")
                _apply_palette_to_fits_file(
                    args.output, args.palette, overwrite=True
                )
                print(f"Narrowband palette {args.palette} applied in place.")
            if args.star_removal != "off":
                _apply_star_removal_to_fits_file(
                    args.output, args.star_removal
                )
                print(
                    f"Star removal ({args.star_removal}) applied to: "
                    f"{args.output.resolve()}"
                )
            return 0
        if args.command == "postprocess":
            from astrostack.postprocess import process_background_and_noise

            process_background_and_noise(
                args.input,
                args.output,
                tile_mb=args.tile_mb,
                overwrite=args.overwrite,
                denoise=args.denoise,
                denoise_mode=args.denoise_mode,
                ghost_mask=args.ghost_mask,
                transient_mask=args.transient_mask,
            )
            print(f"Processed FITS written to: {args.output.resolve()}")
            if args.star_removal != "off":
                _apply_star_removal_to_fits_file(
                    args.output, args.star_removal
                )
                print(
                    f"Star removal ({args.star_removal}) applied to: "
                    f"{args.output.resolve()}"
                )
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
            from astrostack.calibration import create_master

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
            from astrostack.preview import create_preview

            create_preview(
                args.input,
                args.output,
                max_size=args.max_size,
                stretch=args.stretch,
                asinh_q=args.asinh_q,
                overwrite=args.overwrite,
                ghs_b=args.ghs_b,
                ghs_lp=args.ghs_lp,
                ghs_hp=args.ghs_hp,
                rgb_blend=args.rgb_blend,
            )
            print(f"Preview written to: {args.output.resolve()}")
            return 0
        if args.command == "quality":
            from astrostack.quality.analyzer import analyze_fits_quality

            report = analyze_fits_quality(args.input)
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            return 0
        if args.command == "color-calibrate":
            try:
                _run_color_calibrate(args)
            except Exception as exc:
                raise StackError(str(exc)) from exc
            return 0
        if args.command == "annotate":
            return _run_annotate(args)
        if args.command == "optimize":
            from astrostack.auto_optimize import auto_optimize

            out_dir = Path(args.out_dir) if args.out_dir else args.output_dir
            if out_dir is None:
                parser.error("output directory required (positional or --out-dir)")
            try:
                result = auto_optimize(
                    args.input,
                    out_dir,
                    crop_margin=args.crop_margin,
                    enable_deconv=not args.no_deconv,
                    sigma=args.sigma,
                )
            except Exception as exc:
                raise StackError(str(exc)) from exc
            out_path = result["output_path"]
            print(f"Auto-optimize: {args.input.resolve()} -> {out_path.resolve()}")
            for key in ("aiope1", "aiope2", "aiope3", "aiope4", "aiope5"):
                print(f"  {key.upper()}: {result['steps'][key]}")
            y0, y1, x0, x1 = result["crop_bbox"]
            print(f"  crop bbox (y0,y1,x0,x1): {y0},{y1},{x0},{x1}")
            if not result["calibrated"]:
                print(f"  color calibration skipped: {result['calib_note']}")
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
        if wcs is not None and wcs.pixel_n_dim > 2 and wcs.has_celestial:
            # Stacked RGB cubes carry a 2-axis sky WCS; slice the celestial
            # axes out (same contract as cli_advanced.cmd_spcc) so geometry
            # calls get 2 coordinates instead of failing on the cube axis.
            wcs = wcs.sub([1, 2])

    method = args.method
    if method == "gaia" or (method == "auto" and wcs is not None):
        if wcs is not None:
            # P1.4: preflight the local catalog coverage for the exact cone
            # PCC will query, with loud guidance instead of a quiet fallback.
            from astrostack.celestial.catalog_provider import (
                GaiaCatalogProvider,
                assess_catalog_readiness,
            )
            from astrostack.photometric_calib import field_geometry_from_wcs

            ra_c, dec_c, radius_deg = field_geometry_from_wcs(wcs, rgb.shape)
            preflight = assess_catalog_readiness(
                GaiaCatalogProvider(), ra_c, dec_c, radius_deg,
                mag_limit=args.gaia_mag_limit,
            )
            src_txt = f" [source: {preflight.source}]" if preflight.source else ""
            print(f"Catalog preflight: {preflight.readiness} — {preflight.detail}{src_txt}")
            if not preflight.ok:
                print(f"  catalog guidance: {preflight.guidance}")
        if getattr(args, "pcc_engine", "v1") == "v2":
            from astrostack.celestial.calib import pcc_v2

            params = pcc_v2.PCCv2Params()
            if getattr(args, "white_ref", None):
                params = pcc_v2.PCCv2Params(white_ref=args.white_ref)
            result = pcc_v2.photometric_color_calibration_v2(
                rgb, wcs,
                fallback_method="star_wb" if not args.no_fallback else "none",
                params=params,
                sensor_profile=args.sensor_profile,
            )
        else:
            result = photometric_color_calibration(
                rgb, wcs,
                gaia_mag_limit=args.gaia_mag_limit,
                match_radius_arcsec=args.match_radius,
                fallback_method="star_wb" if not args.no_fallback else "none",
            )
        calibrated = result.rgb
        method_used = result.method
        print(f"Method: {method_used}  matches: {result.n_matches}")
        if result.provenance is not None:
            p = result.provenance
            print(
                f"  catalog: {p.catalog_source or 'unknown'} | "
                f"detected: {p.n_detected} | catalog stars: {p.n_catalog} | "
                f"pairs: {p.n_pairs} | usable: {p.n_usable}"
            )
            if p.flags_rejected:
                print(
                    "  rejected by flags: "
                    + ", ".join(f"{k}={v}" for k, v in p.flags_rejected)
                )
        if result.fallback_reason:
            print(f"  fallback used: {result.fallback_reason}")
        header["COLMETH"] = method_used
        header["PCCNMT"] = int(result.n_matches)
        header["PCCMAG"] = float(args.gaia_mag_limit)
        header["PCCSRC"] = (
            (result.provenance.catalog_source or "unknown")
            if result.provenance is not None else "unknown"
        )
        if result.fallback_reason:
            header["PCCRSN"] = result.fallback_reason[:60]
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


if __name__ == "__main__":
    raise SystemExit(main())
