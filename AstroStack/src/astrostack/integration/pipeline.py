"""
AstroStack Phase 2 Integration Module

Orchestrates quality estimation, registration, and stacking workflows.

The pipeline is streaming: frames are loaded once for quality+registration
and once or twice more for stacking, instead of being kept in RAM. Memory
stays flat for large datasets (475 4K frames would need ~16 GB otherwise).
GPU acceleration (CuPy) is used automatically for quality scoring,
registration and stacking accumulators.
"""

import atexit
import logging

from astrostack.fits_io import open_fits
import os
import tempfile
import time as _time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from astrostack.gpu import gpu_available, gpu_unavailable_reason
from astrostack.gpu.stacking_gpu import StreamingStack

logger = logging.getLogger(__name__)

_CACHE_WRITE_WARNED = False


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Write ``array`` to ``path`` atomically (sibling temp + ``os.replace``).

    A crash mid-``np.save`` used to leave a truncated cache file that the
    next run could load as if it were complete; writing to a temp sibling
    and replacing makes each cache entry all-or-nothing.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as stream:
            np.save(stream, array)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _warn_cache_write_failed(exc: BaseException) -> None:
    """Report a mosaic-cache write failure once per process (derived data)."""
    global _CACHE_WRITE_WARNED
    if _CACHE_WRITE_WARNED:
        return
    _CACHE_WRITE_WARNED = True
    logger.warning(
        "Mosaic cache write failed (%s: %s); continuing without the disk cache.",
        type(exc).__name__,
        exc,
    )


class ProcessingMode(Enum):
    """Processing mode selection"""
    FAST = "fast"  # Minimal processing for preview
    BALANCED = "balanced"  # Standard quality
    BEST = "best"  # Maximum quality


class StackingMethod(Enum):
    """Stacking algorithm selection"""
    AVERAGE = "average"
    MEDIAN = "median"
    SIGMA_CLIP = "sigma_clip"
    WEIGHTED = "weighted"
    DRIZZLE = "drizzle"


class RegistrationMethod(Enum):
    """Registration algorithm selection"""
    AUTO = "auto"
    DFT = "dft"
    STAR_BASED = "star"


@dataclass
class ProcessingConfig:
    """Complete processing configuration"""
    mode: ProcessingMode = ProcessingMode.BALANCED
    stacking_method: StackingMethod = StackingMethod.SIGMA_CLIP
    registration_method: RegistrationMethod = RegistrationMethod.STAR_BASED
    sigma_threshold: float = 4.0
    quality_threshold: float = 0.0  # Minimum quality score (0-100); 0.0 = accept all
    use_drizzle: bool = False
    drizzle_pixfrac: float = 0.9
    drizzle_scale: float = 2.0
    # Siril-1.4-parity options: kernel square/point/turbo/gaussian;
    # drizzle_cfa consumes the RAW Bayer mosaic (no debayer) and routes
    # each pixel to its output colour plane — cleaner colour for OSC.
    drizzle_kernel: str = "square"
    drizzle_cfa: bool = False
    cfa_pattern_override: Optional[str] = None
    warm_fraction: float = 0.0  # >0 enables hot+warm cosmetic pre-debayer
    cfa_split: bool = False  # narrowband super-pixel planes instead of debayer
    # Scientific false-color convention for narrowband planes (Hubble
    # palette SHO, HOO, FORAXX).  Applied to the stacked cfa_split planes;
    # when set, star white-balance is skipped — a narrowband image has no
    # white reference stars and photometric colour correction would
    # destroy the chemical mapping.  None = auto (AI agent decides),
    # "NONE" = explicitly disabled.
    narrowband_palette: Optional[str] = None
    # One-button post-stack finish: Background Extraction → background
    # neutralization → gentle SCNR → NL-means denoise, written to
    # ``<stem>_finish.fits`` next to the linear main stack (the main FITS
    # stays untouched for provenance).  Skipped for mapped narrowband
    # palettes (the palette IS the colour convention).
    # Color calibration (background neutralization + star white balance).
    # Default OFF to preserve raw photon ratios (avoids green/blue casts).
    color_calibrate: bool = False
    auto_finish: bool = False
    finish_scnr: float = 0.6
    # Denoiser for the finish chain: "auto" uses the Noise2Astro N2V ONNX
    # model when one is installed (~/.astrostack/models), else NL-means.
    finish_denoiser: str = "auto"
    # N2V runs luminance-only by default: the MSE net collapses chroma at
    # low SNR (Ha rim red-excess measured 24 -> -2 ADU), luma-only keeps
    # colour by construction.  False = classic 3-plane RGB denoise.
    finish_denoise_luma: bool = True
    # Flatten the large-scale background chroma field (R-G / B-G surfaces
    # sampled on sky tiles) — removes the purple/green mottling that the
    # display stretch turns into blotches.  Nebula/star colour untouched
    # (only background-dominated tiles feed the fit).
    finish_chroma_flatten: bool = True
    export_format: str = "jpg"
    export_saturation_boost: float = 1.15
    use_cuda: bool = True
    max_threads: int = -1  # -1 = auto
    # AI agent pre-stack analysis (opt-in; CLI/GUI stack turn it on by
    # default). When True, process() analyzes a bounded sample of the input
    # frames and applies the agent's recommended parameters to every field
    # NOT listed in ``pinned`` — user-explicit values always win.
    auto_config: bool = False
    pinned: set = field(default_factory=set)
    # Opt-in until a trusted WCS is available.  A blind local plate solve can
    # produce a plausible-looking match on synthetic/noisy fields.
    catalog_assisted_registration: bool = False
    # ── Wave-3 orphan-module wiring (deblend / lucky / RL) ──────────────────
    # All optional and OFF by default; enabled through the same config dict
    # the GUI passes: {"deblend": bool, "lucky_fraction": float|None,
    # "rl_iters": int|None} plus the two tuning fields below.
    deblend: bool = False
    deblend_min_distance: int = 5  # watershed marker separation (px)
    lucky_fraction: Optional[float] = None  # None = off; 0 < f < 1 selects top f
    rl_iters: Optional[int] = None  # None = off; Richardson-Lucy iterations 1..200
    rl_psf_size: int = 15  # RL Gaussian PSF size (odd, 3..61)


@dataclass
class ImageMetadata:
    """Metadata for a single image"""
    path: Path
    quality_score: float
    fwhm: float
    snr: float
    saturation_level: float
    background_level: float
    star_count: int
    registration_shift: Tuple[float, float]  # (dx, dy)
    registration_matrix: Optional[np.ndarray] = None
    #: star-pair support of ``registration_shift`` measured by
    #: ``registration/support.py`` (card 48); NaN when the gate did not run --
    #: a star-rung answer carries its own consensus gate, or the gate is off.
    reg_support: float = float("nan")
    #: one of ``registration.support.STATES``
    reg_state: str = "unmeasured"
    is_valid: bool = True
    rejection_reason: Optional[str] = None


@dataclass
class ProcessingResult:
    """Complete processing result"""
    stacked_image: np.ndarray
    metadata: Dict[str, any]
    input_files: List[Path]
    processed_count: int
    rejected_count: int
    quality_scores: List[float]
    registration_offsets: List[Tuple[float, float]]
    processing_time: float
    warnings: List[str]


def _load_image(path: Path) -> np.ndarray:
    """Load a FITS image as float32 array."""
    from astropy.io import fits

    with open_fits(path, memmap=False) as hdul:
        # Try to find image data in any HDU (handles compressed FITS)
        data = None
        for hdu in hdul:
            if hasattr(hdu, 'data') and hdu.data is not None:
                data = hdu.data
                break
        if data is None:
            raise ValueError(f"No image data in {path}")
        return np.asarray(data, dtype=np.float32)


def _load_image_with_cfa(
    path: Path,
    cfa_pattern_override: str | None = None,
) -> tuple[np.ndarray, str | None]:
    """Load FITS with CFA pattern detection."""
    from astropy.io import fits
    from astrostack.fits_io import detect_cfa_pattern

    with open_fits(path, memmap=False) as hdul:
        # Try to find image data in any HDU (handles compressed FITS)
        data = None
        header = None
        for hdu in hdul:
            if hasattr(hdu, 'data') and hdu.data is not None:
                data = hdu.data
                header = hdu.header
                break
        if data is None:
            raise ValueError(f"No image data in {path}")
        pattern = detect_cfa_pattern(header, override=cfa_pattern_override)
        return np.asarray(data, dtype=np.float32), pattern


def _debayer_if_needed(mosaic: np.ndarray, pattern: str | None) -> np.ndarray:
    """Debayer CFA mosaic to RGB, or return grayscale if pattern is None."""
    if pattern is None:
        return mosaic
    from astrostack.cfa import debayer_any_pattern
    return debayer_any_pattern(mosaic, pattern)


def _peek_cfa(path: Path, override: Optional[str]) -> Optional[str]:
    """CFA pattern of a FITS file from its header only (no pixel read)."""
    from astropy.io import fits as _fits

    from astrostack.fits_io import detect_cfa_pattern

    try:
        with open_fits(path, memmap=False) as hdus:
            header = hdus[0].header
        shape = _peek_shape(path)
        return detect_cfa_pattern(header, override=override, image_shape=shape)
    except Exception:
        return None


def _finish_mosaic(
    mosaic: np.ndarray,
    pattern: str | None,
    *,
    warm_fraction: float,
    cfa_split: bool,
) -> np.ndarray:
    """Cosmetic-correct the raw mosaic, then split or debayer it.

    Cosmetic correction runs pre-debayer (Siril semantics): a hot/warm pixel
    is still a single mosaic site and can be replaced by its same-colour
    median before any interpolation smears it into an RGB blob.  With
    ``cfa_split`` the mosaic is separated into independent R/G/B super-pixel
    planes instead — output stays (H, W, 3) at half resolution, and a defect
    on one colour site never reaches the other two planes.
    """
    work = np.asarray(mosaic, dtype=np.float32)
    if pattern is not None:
        from astrostack.cosmetic import cosmetic_correction

        work, _ = cosmetic_correction(work, sigma=8.0, warm_fraction=warm_fraction)
    if pattern is not None and cfa_split:
        from astrostack.cfa import split_cfa_planes

        planes = split_cfa_planes(work, pattern)
        return np.stack(
            [planes["R"], planes["G"], planes["B"]], axis=-1
        ).astype(np.float32, copy=False)
    return _debayer_if_needed(work, pattern)


def _save_image(image: np.ndarray, path: Path, header_cards: Dict = None):
    """Save float32 array as FITS file."""
    from astropy.io import fits

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.float32)
    # Store as channels-first (3, H, W) so FITS viewers interpret RGB planes
    # correctly.  Internal pipeline data is channels-last (H, W, 3).
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] != 3:
        arr = np.transpose(arr, (2, 0, 1))
    hdu = fits.PrimaryHDU(data=arr)
    if header_cards:
        for key, value in header_cards.items():
            hdu.header[key] = value
    hdu.writeto(path, overwrite=True)


def _peek_shape(path: Path) -> Tuple[int, int]:
    """Read just the image shape from a FITS header."""
    from astropy.io import fits

    with open_fits(path, memmap=True) as hdul:
        shape = hdul[0].shape
    if shape is None or len(shape) < 2:
        raise ValueError(f"Cannot determine image shape for {path}")
    return int(shape[-2]), int(shape[-1])


def assess_image_quality(
    image: np.ndarray,
    max_dim: int = 1200,
    use_gpu: Optional[bool] = None,
) -> Dict:
    """
    Assess image quality using the Phase 2 quality module.

    Uses the GPU implementation when available (several times faster than
    the CPU path), else the CPU module. Downsamples to ``max_dim`` on the
    longest edge before scoring.

    Returns dict with keys: score, fwhm, snr, saturation, star_count, background.
    """
    if use_gpu is None:
        use_gpu = gpu_available()
    if use_gpu:
        try:
            from astrostack.gpu.quality_gpu import assess_image_gpu

            return assess_image_gpu(image, max_dim=max_dim)
        except Exception as exc:  # pragma: no cover - device failure
            logger.warning("GPU quality assessment failed (%s); using CPU", exc)

    from astrostack.quality.quality_score import compute_quality_score
    import cv2

    image = np.asarray(image, dtype=np.float32)
    background = float(np.median(image))

    if max(image.shape) > max_dim:
        scale = max_dim / max(image.shape)
        new_w = max(1, int(round(image.shape[-1] * scale)))
        new_h = max(1, int(round(image.shape[-2] * scale)))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    finite = image[np.isfinite(image)]
    if finite.size > 0:
        lo, hi = np.percentile(finite, (1.0, 99.7))
        if hi > lo:
            image = np.clip((image - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        else:
            image = np.zeros_like(image, dtype=np.float32)

    result = compute_quality_score(image, num_stars=30)

    return {
        "score": float(result.score),
        "fwhm": float(result.metrics.fwhm_pixels),
        "snr": float(result.metrics.snr),
        "saturation": float(result.metrics.saturation),
        "star_count": int(result.metrics.num_stars),
        "background": background,
    }


def iter_assess_files(
    paths: Sequence[Path],
    progress_callback=None,
    use_gpu: Optional[bool] = None,
    batch_size: int = 8,
) -> Iterator[Tuple[int, Path, Dict]]:
    """Yield (index, path, quality_dict) for each FITS file.

    GPU batches with overlapped disk I/O when CUDA is available, otherwise a
    plain CPU loop.
    """
    paths = [Path(p) for p in paths]
    if use_gpu is None:
        use_gpu = gpu_available()
    if use_gpu:
        try:
            from astrostack.gpu.quality_gpu import iter_assess_files_gpu

            yield from iter_assess_files_gpu(
                paths,
                batch_size=batch_size,
                progress_callback=progress_callback,
            )
            return
        except Exception as exc:  # pragma: no cover - device failure
            logger.warning("GPU batch assessment failed (%s); using CPU", exc)

    total = len(paths)
    for i, path in enumerate(paths):
        try:
            q = assess_image_quality(_load_image(path), use_gpu=False)
        except Exception as exc:
            logger.error(f"Quality assessment failed for {path.name}: {exc}")
            q = {"error": str(exc)}
        yield i, path, q
        if progress_callback:
            progress_callback(i + 1, total, path.name)


def stack_image_arrays(
    images: List[np.ndarray],
    method: str = "sigma_clip",
    sigma_threshold: float = 4.0,
    weights: Optional[List[float]] = None,
    progress_callback=None,
) -> np.ndarray:
    """Stack a list of aligned image arrays (small sets, fits in RAM)."""
    from astrostack.stacking.pipeline import StackingPipeline, StackingConfig, StackMethod

    if not images:
        raise ValueError("No images to stack")

    frames = np.asarray(images, dtype=np.float32)
    if frames.ndim == 2:
        frames = frames[None, ...]

    method_map = {
        "average": StackMethod.MEAN,
        "mean": StackMethod.MEAN,
        "median": StackMethod.MEDIAN,
        "sigma_clip": StackMethod.SIGMA_CLIP,
        "weighted": StackMethod.WEIGHTED,
        "weighted_sigma_clip": StackMethod.WEIGHTED_SIGMA_CLIP,
    }
    stack_method = method_map.get(str(method).lower(), StackMethod.SIGMA_CLIP)

    config = StackingConfig(
        method=stack_method,
        sigma_threshold=sigma_threshold,
        quality_threshold=0.0,  # Already filtered
    )
    pipeline = StackingPipeline(config)

    quality_scores = weights if weights is not None else [50.0] * len(frames)
    result = pipeline.stack_arrays(frames, quality_scores=quality_scores)
    return result.stacked_image


# ── Wave-3: improved Richardson-Lucy (deconvolution/rl_deconv.py) ────────────
# Card 36 (item 23): the former in-module spatial RL (chunked residual early
# stop + exp(-tv_damping*div(grad/|grad|)) damping, O(pixels)*k^2 per
# iteration, Gibbs at the symm boundary) was replaced by the Siril-parity FFT
# core (replicate pad + edgetaper, OTF pairs, TV-MULT regularization with the
# Siril alpha=1/3000 convention, per-pixel mean relative-change early stop
# 0.002).  The signature and the (image, iterations_used) contract are kept.
_RL_ITERS_MIN, _RL_ITERS_MAX = 1, 200
_RL_PSF_MIN, _RL_PSF_MAX = 3, 61


def improved_rl_deconvolution(
    rgb: np.ndarray,
    iterations: int = 15,
    psf_size: int = 15,
    tv_damping: float = 0.08,
    chunk: int = 3,
    tol: float = 0.005,
):
    """Richardson-Lucy deconvolution on the card-36 FFT core.

    Same contract as before (channels-last RGB ``(H,W,3)`` or grayscale
    ``(H,W)`` in; same layout plus the iteration count actually run, max
    across channels, out) with the synthesized-Gaussian-PSF semantics the
    pipeline hook has always had (``psf_size`` -> sigma = size/6).  The
    engine is now ``deconvolution.rl_deconv.deconvolve_rl_fft``: Siril
    ``fft_richardson_lucy`` parity (deconvolve.hpp:77-177) — replicate pad
    ``k//2`` + 3 edgetaper passes, OTF/OTF-flip FFT pairs, TV-MULT
    regularization ``1/(1 - (alpha/2)*w)`` and the Siril early stop
    ``mean(|de|/|e|) < 0.002``.  ``tv_damping``/``chunk``/``tol`` are
    accepted for backward compatibility and no longer used (their effects
    are covered by the core's TV regularization and early stop).

    ``iterations`` is clamped to 1..200 and ``psf_size`` to an odd value in
    3..61 (defensive; callers that want strict validation should check
    before calling).
    """
    from astrostack.deconvolution.rl_deconv import (
        DeconvParams,
        _gaussian_psf,
        deconvolve_rl_fft,
    )

    iterations = int(np.clip(int(iterations), _RL_ITERS_MIN, _RL_ITERS_MAX))
    psf_size = int(psf_size)
    if psf_size % 2 == 0:
        psf_size += 1
    psf_size = int(np.clip(psf_size, _RL_PSF_MIN, _RL_PSF_MAX))

    psf = _gaussian_psf(psf_size)
    params = DeconvParams(iterations=iterations, regtype="tv", mode="mult")
    out, used = deconvolve_rl_fft(rgb, psf, params=params)
    return np.asarray(out, dtype=np.float32), int(used)


class IntegratedPipeline:
    """
    Complete AstroStack processing pipeline (streaming).

    Workflow:
    1. Load + calibrate each frame, assess quality (GPU), register to reference
    2. Reject low-quality frames
    3. Stack from disk with streaming accumulators (sigma-clip/mean/weighted)
    4. Optional: drizzle for super-resolution (small sets)
    """

    def __init__(self, config: Optional[ProcessingConfig] = None):
        self.config = config or ProcessingConfig()
        self.logger = logging.getLogger(f"{__name__}.IntegratedPipeline")
        self._artifact_stats = {
            "cosmetic_repairs": 0,
            "cosmic_ray_candidates": 0,
            "trail_candidates": 0,
            "temporal_rejected_samples": 0,
            "catalog_protected_pixels": 0,
        }
        self._artifact_seen = set()
        self._fallback_reasons: list[str] = []

    # -- helpers ------------------------------------------------------------
    def _make_masters(self, calibration_frames: Optional[Dict[str, List[Path]]]) -> Dict[str, np.ndarray]:
        masters: Dict[str, np.ndarray] = {}
        if not calibration_frames:
            return masters
        for kind in ("bias", "dark", "flat"):
            paths = calibration_frames.get(kind)
            if paths:
                frames = [_load_image(Path(p)) for p in paths]
                masters[kind] = np.median(np.asarray(frames), axis=0).astype(np.float32)
                self.logger.info("Built master %s from %d frames", kind, len(frames))
        return masters

    def _setup_mosaic_cache(self, input_files: List[Path]) -> Optional[Path]:
        """Create a temp dir caching the calibrated+cosmetic-corrected mosaic.

        The stacking passes re-read every frame; without the cache each
        re-read redoes FITS decode + master calibration + cosmetic (the
        dominant per-frame cost).  The cache costs one mosaic write per
        frame in pass 1, so it is only created when the disk has room.
        """
        import hashlib
        import shutil as _shutil

        try:
            first_shape = _peek_shape(input_files[0])
            bytes_per = int(np.prod(first_shape)) * 4
            needed = bytes_per * len(input_files) * 1.2 + 1e9
            free = _shutil.disk_usage(tempfile.gettempdir()).free
            if free < needed:
                self.logger.info(
                    "Mosaic cache skipped: needs %.1f GB, %.1f GB free",
                    needed / 1e9, free / 1e9,
                )
                return None
            cache = Path(tempfile.mkdtemp(prefix="astrostack-mosaic-"))
            atexit.register(_shutil.rmtree, cache, ignore_errors=True)
            return cache
        except Exception:
            return None

    def _cache_key(self, path: Path, masters: Dict[str, np.ndarray]) -> str:
        import hashlib

        parts = [
            "v2",
            str(path),
            str(int(Path(path).stat().st_mtime)),
            str(self.config.warm_fraction),
            str(self.config.cfa_pattern_override),
            str(self.config.cfa_split),
        ]
        for kind in sorted(masters):
            src = getattr(masters[kind], "source_path", None)
            parts.append(f"{kind}:{src}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()

    def _corrected_mosaic(
        self, path: Path, masters: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, Optional[str]]:
        """Calibrated + cosmetic-corrected 2D mosaic (cached on disk)."""
        cache_file = None
        if self._cache_dir is not None:
            cache_file = self._cache_dir / f"{self._cache_key(path, masters)}.npy"
            if cache_file.exists():
                try:
                    corrected = np.load(cache_file, mmap_mode="r")
                    mask_file = cache_file.with_suffix(".mask.npy")
                    if mask_file.exists() and str(path) not in self._artifact_seen:
                        self._artifact_stats["cosmetic_repairs"] += int(
                            np.load(mask_file, mmap_mode="r").sum()
                        )
                        self._artifact_seen.add(str(path))
                    pattern = _peek_cfa(path, self.config.cfa_pattern_override)
                    return np.asarray(corrected, dtype=np.float32), pattern
                except Exception:
                    # The cache is derived data: recompute, and do not write
                    # it back over the entry we just failed to read.
                    cache_file = None

        image, cfa_pattern = _load_image_with_cfa(
            path, self.config.cfa_pattern_override
        )
        # DOUBLE-SUBTRACTION GUARD (user audit): a dark master INCLUDES the
        # bias signal — subtracting bias first and then the dark removed the
        # read noise TWICE, collapsing the pedestal below 0 where faint
        # nebulosity is clipped away forever.  Dark covers bias; bias master
        # is used only when no dark exists.
        if "dark" in masters:
            image = image - masters["dark"]
        elif "bias" in masters:
            image = image - masters["bias"]
        if "flat" in masters:
            flat = masters["flat"]
            flat_mean = float(np.mean(flat))
            if flat_mean > 0:
                image = image / (flat / flat_mean)
        if cfa_pattern is not None:
            from astrostack.cosmetic import cosmetic_correction

            image, cosmetic_mask = cosmetic_correction(
                image, sigma=8.0, warm_fraction=self.config.warm_fraction
            )
            if str(path) not in self._artifact_seen:
                self._artifact_stats["cosmetic_repairs"] += int(cosmetic_mask.sum())
                self._artifact_seen.add(str(path))
        corrected = np.ascontiguousarray(image, dtype=np.float32)
        if cache_file is not None:
            mask = (
                cosmetic_mask
                if cfa_pattern is not None
                else np.zeros(image.shape, dtype=bool)
            )
            try:
                # Mask first, image last: the image replace is the commit
                # point, so a crash can never leave a half-written image.
                _atomic_save_npy(cache_file.with_suffix(".mask.npy"), mask)
                _atomic_save_npy(cache_file, corrected)
            except Exception as exc:  # derived data: never fail the pipeline
                _warn_cache_write_failed(exc)
        return corrected, cfa_pattern

    def _finish_from_corrected(
        self, corrected: np.ndarray, cfa_pattern: Optional[str]
    ) -> np.ndarray:
        """Split (narrowband) or debayer an already-corrected mosaic."""
        if cfa_pattern is None:
            return corrected.astype(np.float32, copy=False)
        if self.config.cfa_split:
            from astrostack.cfa import split_cfa_planes

            planes = split_cfa_planes(corrected, cfa_pattern)
            return np.stack(
                [planes["R"], planes["G"], planes["B"]], axis=-1
            ).astype(np.float32, copy=False)
        if self.config.use_cuda and gpu_available():
            from astrostack.gpu.debayer_gpu import debayer_gpu

            return debayer_gpu(corrected, cfa_pattern)
        return _debayer_if_needed(corrected, cfa_pattern)

    def _load_calibrated(self, path: Path, masters: Dict[str, np.ndarray]) -> np.ndarray:
        image, cfa_pattern = _load_image_with_cfa(
            path, self.config.cfa_pattern_override
        )
        # DOUBLE-SUBTRACTION GUARD (user audit): a dark master INCLUDES the
        # bias signal — subtracting bias first and then the dark removed the
        # read noise TWICE, collapsing the pedestal below 0 where faint
        # nebulosity is clipped away forever.  Dark covers bias; bias master
        # is used only when no dark exists.
        if "dark" in masters:
            image = image - masters["dark"]
        elif "bias" in masters:
            image = image - masters["bias"]
        if "flat" in masters:
            flat = masters["flat"]
            flat_mean = float(np.mean(flat))
            if flat_mean > 0:
                image = image / (flat / flat_mean)
        # Cosmetic + debayer/split AFTER calibration (before returning)
        image = _finish_mosaic(
            image,
            cfa_pattern,
            warm_fraction=self.config.warm_fraction,
            cfa_split=self.config.cfa_split,
        )
        return image.astype(np.float32, copy=False)

    def _load_corrected(self, meta: ImageMetadata, masters: Dict[str, np.ndarray]) -> np.ndarray:
        """Calibrated + cosmetic-corrected + debayered frame, UNWARPED
        (drizzle consumes these together with the registration matrix)."""
        corrected, cfa_pattern = self._corrected_mosaic(meta.path, masters)
        return self._finish_from_corrected(corrected, cfa_pattern)

    def _load_warped(self, meta: ImageMetadata, masters: Dict[str, np.ndarray]) -> np.ndarray:
        image = self._load_corrected(meta, masters)
        if meta.registration_matrix is not None:
            from astrostack.registration.pipeline import _apply_affine

            # _apply_affine maps output coords back to input coords, matching
            # the RegistrationResult convention (translation = correction).
            image = _apply_affine(image, meta.registration_matrix)
        else:
            dx, dy = meta.registration_shift
            if dx or dy:
                from astrostack.registration.pipeline import _translate_image

                # _translate_image(mov, dx, dy) corrects a measured shift of
                # (dx, dy); it must NOT use gpu translate_image directly,
                # which is a forward warp and would double the offset.
                image = _translate_image(image, dx, dy)
        return image

    def _prepare_stack_frame(self, image: np.ndarray) -> np.ndarray:
        """Mask conservative transient artifacts before combination."""
        from astrostack.artifacts import detect_transient_artifacts

        protected = getattr(self, "_catalog_protection_mask", None)
        mask, counts = detect_transient_artifacts(image, protected_mask=protected)
        self._artifact_stats["cosmic_ray_candidates"] += counts["cosmic_ray_candidates"]
        self._artifact_stats["trail_candidates"] += counts["trail_candidates"]
        if not mask.any():
            return image
        out = np.asarray(image, dtype=np.float32).copy()
        if out.ndim == 3:
            out[mask, :] = np.nan
        else:
            out[mask] = np.nan
        self._artifact_stats["temporal_rejected_samples"] += int(mask.sum())
        return out

    def _ensure_supported_registration(self):
        """Return the configured registration method (no silent rewrite).

        DFT is a supported method again: it selects the phase-correlation
        last-resort rung of the registration ladder
        (``registration/pipeline.py``, plan v5 §2.3 — card 41 V1).  The
        historic silent rewrite DFT -> star-based (which stacked whole
        sessions on the wrong backend while reporting success) is gone; any
        unknown method is still a hard error.
        """
        method = self.config.registration_method
        if method in (
            RegistrationMethod.AUTO,
            RegistrationMethod.STAR_BASED,
            RegistrationMethod.DFT,
        ):
            return method, None
        raise ValueError(
            f"Registration method {method!r} is not implemented; "
            "use auto, star-based or dft (phase correlation) registration."
        )

    def _estimate_shift(
        self,
        ref: np.ndarray,
        mov: np.ndarray,
        use_gpu: bool,
    ) -> tuple[Tuple[float, float], Optional[np.ndarray]]:
        resolved, _note = self._ensure_supported_registration()
        # Card 41 V1: the configured method reaches the registration backend
        # instead of being silently rewritten — star keeps its fast path,
        # DFT/AUTO resolve to the registration ladder (star primary, PC last
        # resort behind the ratio gate).
        method_arg = {
            RegistrationMethod.STAR_BASED: "star",
            RegistrationMethod.DFT: "dft",
        }.get(resolved, "auto")
        try:
            from astrostack.registration import register_images

            result = register_images(
                ref,
                mov,
                method=method_arg,
                downscale_for_estimation=(
                    1 if getattr(self, "_catalog_reference_pixels", None) is not None
                    else 4
                ),
                return_matrix=True,
                catalog_pixels=getattr(self, "_catalog_reference_pixels", None),
            )
            result_method = getattr(result.method, "value", str(result.method)).lower()
            if result_method not in ("star", "dft"):
                raise ValueError("Registration did not produce a reliable match")
            metadata = result.metadata or {}
            if metadata.get("pc"):
                # PC ran as the last-resort ladder rung: loud telemetry, no
                # silent downgrade (card 41 A.5.5).
                self._fallback_reasons.append(
                    "registration: star path failed; used phase correlation "
                    f"(reason={metadata.get('reason')}, "
                    f"peak_ratio={result.correlation_peak:.2f})"
                )
            dx, dy = result.translation
            h, w = ref.shape[:2]
            # Sanity check against implausible transforms.
            try:
                if not __import__("numpy").isfinite((dx, dy)).all():
                    raise ValueError("non-finite")
                if abs(float(dx)) > 0.8 * w or abs(float(dy)) > 0.8 * h:
                    raise ValueError("implausible shift")
                if getattr(result, "confidence", 1.0) < 0.05:
                    raise ValueError("low confidence")
                if result.transform_matrix is not None:
                    m = __import__("numpy").asarray(result.transform_matrix, dtype=float)
                    if m.shape == (3, 3):
                        linear = m[:2, :2]
                        rot = float(__import__("numpy").degrees(__import__("numpy").arctan2(linear[1, 0], linear[0, 0])))
                        scale = float(__import__("numpy").sqrt(max(__import__("numpy").linalg.det(linear), 0.0)))
                        # Two-tier plausibility gate.  Tracking drift between
                        # frames is a fraction of a degree and ~unity scale;
                        # garbage triangle matches produce large rotations
                        # with FEW consistent stars.  Real field rotation
                        # (long unguided sessions) is confirmed by many
                        # matched star pairs at sub-pixel residual, so it is
                        # accepted when the consensus is strong.
                        meta = result.metadata or {}
                        n_inl = int(meta.get("n_inliers", 0))
                        resid = meta.get("median_residual_px")
                        resid = float(resid) if resid is not None else float("inf")
                        if abs(rot) > 15.0 or scale < 0.90 or scale > 1.10:
                            raise ValueError("implausible transform")
                        if abs(rot) > 2.0 or scale < 0.97 or scale > 1.03:
                            # beyond tracking-drift: require strong consensus
                            # (tier-2 thresholds per the rotation-gate design;
                            # the previous copy of tier-1's condition made this
                            # block unreachable for moderate rotations)
                            if n_inl < 10 or resid > 0.5:
                                raise ValueError(
                                    "implausible transform (weak consensus for "
                                    f"rotation {rot:.2f} deg, {n_inl} inliers)"
                                )
            except ValueError:
                raise ValueError("Registration did not produce a reliable match")
            verdict = None
            if metadata.get("pc") or result_method == "dft":
                # Card 48/49 veto, this engine's flavour.  A phase-correlation
                # answer (the last-resort rung, and everything ``--reg-method
                # dft`` produces) is a *pure translation*: the ladder builds
                # [[1,0,-dx],[0,1,-dy]] for it, so scoring star pairs under
                # (dx, dy) is exact here.  This is also the rung card 48 measured
                # collapsing onto the fixed-pattern peak (139 pairs, median error
                # 52.9 px).  Repairing is not on the menu -- the warp uses this
                # very shift -- so an unsupported frame costs the frame, never
                # the master.  The star rung is deliberately not vetoed: it
                # carries its own inlier/residual consensus gate.
                from astrostack.registration.support import (
                    measure_translation_support,
                )

                verdict = measure_translation_support(ref, mov, float(dx), float(dy))
                if verdict.state == "unmeasured":
                    self._fallback_reasons.append(
                        "registration gate: too few compact sources "
                        f"({verdict.accepted.n_ref}/{verdict.accepted.n_mov} centroids) "
                        "to verify a phase-correlation shift; frame accepted "
                        "UNVERIFIED (loud by design)")
                elif verdict.state == "unreliable":
                    raise ValueError(
                        f"star support {verdict.support * 100:.0f}%: the "
                        f"({dx:+.2f},{dy:+.2f}) px phase-correlation shift pairs "
                        "too few stars (card 48 registration gate)")
            return (float(dx), float(dy)), result.transform_matrix, verdict
        except Exception as exc:
            self.logger.warning("Registration failed: %s", exc)
            raise

    def _prepare_catalog_registration(self, reference: np.ndarray) -> None:
        """Prepare a local Gaia pixel prior for the reference frame.

        This is deliberately offline and best-effort.  A missing cache,
        insufficient matches, or a stale WCS leaves the normal image-only
        registration path untouched.
        """
        self._catalog_reference_pixels = None
        self._catalog_protection_mask = None
        if not getattr(self.config, "catalog_assisted_registration", False):
            return
        try:
            from astrostack.finish_guided import project_catalog, solve_stack_wcs

            image = np.asarray(reference, dtype=np.float32)
            if image.ndim == 3:
                image = (
                    0.2126 * image[..., 0]
                    + 0.7152 * image[..., 1]
                    + 0.0722 * image[..., 2]
                )
            solved = solve_stack_wcs(image)
            if solved is None:
                self._fallback_reasons.append("catalog: no trusted local WCS/cache")
                self.logger.info("Catalog registration skipped: no local Gaia WCS")
                return
            wcs, rms_arcsec, cache_path = solved
            if not np.isfinite(rms_arcsec) or rms_arcsec > 12.0:
                self._fallback_reasons.append(
                    f"catalog: WCS RMS {rms_arcsec:.2f} arcsec exceeds 12 arcsec"
                )
                self.logger.info(
                    "Catalog registration skipped: WCS RMS %.2f arcsec",
                    rms_arcsec,
                )
                return
            xs, ys, _mags, _colors = project_catalog(
                wcs, image.shape, cache_path, mag_limit=18.0
            )
            pixels = np.column_stack([xs, ys]).astype(np.float64, copy=False)
            if len(pixels) < 4:
                self._fallback_reasons.append(
                    f"catalog: only {len(pixels)} projected stars"
                )
                self.logger.info(
                    "Catalog registration skipped: only %d projected stars",
                    len(pixels),
                )
                return
            self._catalog_reference_pixels = pixels
            height, width = image.shape[:2]
            yy, xx = np.ogrid[:height, :width]
            protection = np.zeros((height, width), dtype=bool)
            radius = 2.5
            for x, y in pixels:
                x0 = max(0, int(np.floor(x - radius)))
                x1 = min(width, int(np.ceil(x + radius)) + 1)
                y0 = max(0, int(np.floor(y - radius)))
                y1 = min(height, int(np.ceil(y + radius)) + 1)
                protection[y0:y1, x0:x1] |= (
                    (xx[y0:y1, x0:x1] - x) ** 2
                    + (yy[y0:y1, x0:x1] - y) ** 2
                    <= radius ** 2
                )
            self._catalog_protection_mask = protection
            self._artifact_stats["catalog_protected_pixels"] = int(protection.sum())
            self.logger.info(
                "Catalog-assisted registration enabled: %d Gaia stars",
                len(pixels),
            )
        except Exception as exc:
            self._fallback_reasons.append(f"catalog: unavailable ({exc})")
            self.logger.info("Catalog registration unavailable: %s", exc)
            self._catalog_reference_pixels = None
            self._catalog_protection_mask = None

    def _select_frames(self, metadata: List[ImageMetadata]) -> Tuple[List[int], List[int]]:
        selected = []
        rejected = []
        for i, meta in enumerate(metadata):
            if not meta.is_valid:
                rejected.append(i)
            elif meta.quality_score >= self.config.quality_threshold:
                selected.append(i)
            else:
                rejected.append(i)
                meta.rejection_reason = (
                    f"Quality {meta.quality_score:.1f} < {self.config.quality_threshold}"
                )
        return selected, rejected

    # -- main entry ---------------------------------------------------------
    def process(
        self,
        input_files: List[Path],
        output_path: Optional[Path] = None,
        calibration_frames: Optional[Dict[str, List[Path]]] = None,
        progress_callback=None,
    ) -> ProcessingResult:
        """Execute the complete processing pipeline (memory-bounded)."""
        start_time = _time.time()
        self._artifact_stats = {
            "cosmetic_repairs": 0,
            "cosmic_ray_candidates": 0,
            "trail_candidates": 0,
            "temporal_rejected_samples": 0,
            "catalog_protected_pixels": 0,
        }
        self._artifact_seen = set()
        self._fallback_reasons = []
        input_files = [Path(p) for p in input_files]
        if not input_files:
            raise ValueError("No input files")

        def report(msg, frac):
            if progress_callback:
                try:
                    progress_callback(msg, frac)
                except Exception:
                    pass

        use_gpu = bool(self.config.use_cuda and gpu_available())
        n = len(input_files)
        self.logger.info(
            "Starting pipeline: %d files, gpu=%s (%s)",
            n,
            use_gpu,
            gpu_unavailable_reason() if not use_gpu else "cupy",
        )

        # AI agent pre-stack analysis: understand the dataset and apply the
        # recommended best process before any frame is stacked. Failures are
        # non-fatal — stacking continues with the given config.
        if self.config.auto_config and n >= 2:
            try:
                from astrostack.ai.agent import auto_configure

                report("AI agent: analyzing dataset", 0.01)
                self.config, reasons = auto_configure(self.config, input_files)
                for reason in reasons:
                    self.logger.info("AI auto-config: %s", reason)
                    report(f"AI: {reason}", 0.01)
            except Exception as exc:
                self.logger.warning(
                    "AI auto-config failed (%s); continuing with given config",
                    exc,
                )

        masters = self._make_masters(calibration_frames)
        metas: List[ImageMetadata] = []
        reference: Optional[np.ndarray] = None

        def _free_gpu_pool():
            """Return cached cupy pool blocks to the driver (VRAM guard)."""
            try:
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

        # Pass 1: load + quality + registration against the first valid frame.
        # Loading (FITS + cosmetic + debayer + quality) runs in a producer
        # thread one frame ahead so it overlaps the CPU-bound star matching.
        self._cache_dir = self._setup_mosaic_cache(input_files)
        pass1 = self._iter_prefetched(
            self._pass1_loader(input_files, masters, use_gpu)
        )
        for i, (path, image, q) in enumerate(pass1):
            report(f"Quality {i + 1}/{n}", 0.02 + 0.50 * (i / n))
            if image is None:
                metas.append(ImageMetadata(
                    path=path, quality_score=0.0, fwhm=0.0, snr=0.0,
                    saturation_level=0.0, background_level=0.0, star_count=0,
                    registration_shift=(0.0, 0.0), is_valid=False,
                    rejection_reason="load failed",
                ))
                continue

            if reference is None:
                reference = image
                self._prepare_catalog_registration(reference)
                shift = (0.0, 0.0)
                matrix = None
                gate_verdict = None      # reference frame: nothing to verify
            else:
                # For RGB, use green channel for registration (most sensitive)
                ref_gray = reference[..., 1] if reference.ndim == 3 else reference
                img_gray = image[..., 1] if image.ndim == 3 else image
                try:
                    shift, matrix, gate_verdict = self._estimate_shift(
                        ref_gray, img_gray, use_gpu)
                except Exception as exc:
                    self.logger.warning("Rejecting %s: %s", path, exc)
                    metas.append(ImageMetadata(
                        path=path,
                        quality_score=float(q["score"]),
                        fwhm=float(q["fwhm"]),
                        snr=float(q["snr"]),
                        saturation_level=float(q["saturation"]),
                        background_level=float(q["background"]),
                        star_count=int(q["star_count"]),
                        registration_shift=(0.0, 0.0),
                        registration_matrix=None,
                        is_valid=False,
                        rejection_reason=f"Registration failed: {exc}",
                    ))
                    continue
            del image

            metas.append(ImageMetadata(
                path=path,
                quality_score=float(q["score"]),
                fwhm=float(q["fwhm"]),
                snr=float(q["snr"]),
                saturation_level=float(q["saturation"]),
                background_level=float(q["background"]),
                star_count=int(q["star_count"]),
                registration_shift=shift,
                registration_matrix=matrix,
                reg_support=(float(gate_verdict.support) if gate_verdict is not None
                             else float("nan")),
                reg_state=(gate_verdict.state if gate_verdict is not None
                           else "unmeasured"),
            ))

        if reference is None:
            raise ValueError("No valid frames could be loaded")
        del reference

        selected, rejected = self._select_frames(metas)
        if not selected and self.config.quality_threshold > 0:
            # Nothing passed the configured threshold.  Fail-soft: retry with
            # the threshold disabled rather than aborting the whole stack — a
            # too-high threshold should cost a warning, not the session.
            # Frames that failed loading/registration stay rejected
            # (is_valid=False is still honoured by _select_frames).
            report(
                f"Quality threshold {self.config.quality_threshold:g} kept 0 "
                "frames — stacking all valid frames instead",
                0.5,
            )
            self.config.quality_threshold = 0.0
            selected, rejected = self._select_frames(metas)
            self.logger.warning(
                "No frames passed quality threshold %g; stacking all valid "
                "frames (%d) unfiltered.",
                self.config.quality_threshold,
                len(selected),
            )
            if not selected:
                raise ValueError("No valid frames to stack")
        self.logger.info("Selected %d frames, rejected %d", len(selected), len(rejected))

        selected_metas = [metas[i] for i in selected]
        quality_list = [m.quality_score for m in selected_metas]
        warnings: List[str] = []
        # DFT backend was removed — normalize to star-based so a residual DFT
        # request cannot silently stack misaligned; any other unknown method
        # is rejected loudly.
        reg_method, reg_note = self._ensure_supported_registration()
        if reg_note is not None:
            warnings.append(reg_note)
        self.config.registration_method = reg_method

        stacked = self._run_stacking(selected_metas, quality_list, masters, report, warnings)
        _free_gpu_pool()

        # Canvas clipping (Siril semantics): every warped frame only covers
        # part of the reference canvas when shifts are large.  Pixels near
        # the border are averages that include no-data zeros — bright dimmed
        # edges in the final stack (seen on the 825-frame NGC 7293 chain)
        # and a poison for background estimators.  Crop to the intersection
        # of all stacked frames' valid regions BEFORE any colour work.
        stacked, clip = self._clip_to_common_overlap(
            stacked, selected_metas,
            frame_shape=getattr(self, "_ref_frame_shape", None),
        )
        if clip is not None:
            x0, y0, w_new, h_new, w_old, h_old = clip
            warnings.append(
                f"Canvas clipped to common overlap: {w_new}x{h_new} "
                f"(from {w_old}x{h_old}, offset {x0},{y0})"
            )
            self.logger.info(
                "Canvas clipped to common overlap %dx%d at (%d, %d)",
                w_new, h_new, x0, y0,
            )

        # Scientific false-color mapping for narrowband stacks (Hubble
        # palette conventions).  For a dual-band Bayer mosaic the cfa_split
        # planes are (Ha, OIII, OIII): HOO merges the two OIII planes,
        # recovering the sqrt(2) SNR of the full OIII photon budget instead
        # of leaving G and B at half signal each.
        palette = (self.config.narrowband_palette or "").strip().upper()
        if palette in ("SHO", "HOO", "FORAXX") and stacked.ndim == 3 and stacked.shape[2] == 3:
            report(f"Narrowband palette {palette}", 0.96)
            from astrostack.narrowband import map_planes

            stacked = map_planes(stacked, palette)
            self.logger.info("Narrowband palette %s applied", palette)

        # Color calibration for RGB stacks (Siril-style: background
        # neutralization + star white balance).  Runs on the LINEAR stack so
        # the FITS keeps photon ratios; the display stretch happens later.
        # Skipped for mapped narrowband palettes: the palette IS the colour
        # convention — star white balance would un-map it.
        if (self.config.color_calibrate and palette not in ("SHO", "HOO", "FORAXX")
                and stacked.ndim == 3 and stacked.shape[2] == 3):
            report("Color calibration", 0.97)
            try:
                from astrostack.color_calib import color_calibrate

                cal = color_calibrate(stacked)
                # Guard: calibration must never invent signal.  Gains are
                # bounded (WB on real stars); a broken fit (NaN/gain > 4x or
                # a collapsed channel) keeps the neutralised stack instead.
                gains = np.asarray(cal.white_balance_gains, dtype=np.float64)
                ok = (
                    np.all(np.isfinite(gains))
                    and float(np.min(gains)) > 0.25
                    and float(np.max(gains)) < 4.0
                    and np.all(np.isfinite(cal.rgb))
                )
                if ok:
                    stacked = cal.rgb
                else:
                    from astrostack.color_calib import neutralize_background

                    stacked, _ = neutralize_background(
                        np.asarray(stacked, dtype=np.float32)
                    )
                    self.logger.warning(
                        "Color gains out of range %s; kept neutralised stack",
                        cal.white_balance_gains,
                    )
                self.logger.info(
                    "Color calibrated: bg=(%.1f, %.1f, %.1f), "
                    "gains=(%.3f, %.3f, %.3f), %d stars",
                    *cal.background_per_channel,
                    *cal.white_balance_gains,
                    cal.n_stars_used,
                )
            except Exception as exc:
                self.logger.warning("Color calibration failed: %s", exc)

        # ── Wave-3 wired modules (deblend / RL), all OFF by default ────────────
        # RL deconvolution runs first (it sharpens); deblending then sees
        # sharper peaks.  Both are guarded so a failure never corrupts the
        # stack: RL reverts to the input on non-finite output and deblending
        # only adds an auxiliary FITS + telemetry.
        rl_info = None
        if self.config.rl_iters is not None:
            report("RL deconvolution (TV-damped)", 0.965)
            try:
                improved, used = improved_rl_deconvolution(
                    stacked,
                    iterations=self.config.rl_iters,
                    psf_size=self.config.rl_psf_size,
                )
                if np.all(np.isfinite(improved)):
                    stacked = improved
                    rl_info = {
                        "requested": int(self.config.rl_iters),
                        "iterations_used": int(used),
                        "psf_size": int(self.config.rl_psf_size),
                    }
                else:
                    msg = (
                        "RL deconvolution produced non-finite output; kept "
                        "the original stack"
                    )
                    warnings.append(msg)
                    self.logger.warning(msg)
            except Exception as exc:
                msg = f"RL deconvolution failed ({exc}); kept the original stack"
                warnings.append(msg)
                self.logger.warning(msg, exc_info=True)

        deblend_info = None
        if self.config.deblend:
            report("Deblending (PAIS partial attribution)", 0.97)
            try:
                from astrostack.deblending.pais import (
                    watershed_deblend,
                    partial_attribution_masks,
                )

                lum = stacked[..., 1] if stacked.ndim == 3 else stacked
                seg = watershed_deblend(
                    lum, min_distance=max(1, int(self.config.deblend_min_distance)),
                )
                labels, _ = np.unique(seg, return_counts=True)
                src_labels = labels[labels != 0]
                # Full per-source attribution masks are h*w*n_sources; cap the
                # source count used for the (expensive) mask pass.
                MAX_ATTR_SOURCES = 24
                sources = []
                for lab in src_labels[:MAX_ATTR_SOURCES]:
                    ys, xs = np.nonzero(seg == lab)
                    if ys.size:
                        sources.append(
                            (int(round(float(ys.mean()))), int(round(float(xs.mean()))))
                        )
                max_attr = 0.0
                if sources:
                    _, masks = partial_attribution_masks(lum, sources, n_nearest=3)
                    max_attr = float(masks.max(axis=-1).mean())
                deblend_info = {
                    "sources": int(len(src_labels)),
                    "pixels_labeled": int(np.count_nonzero(seg)),
                    "max_attribution": float(max_attr),
                }
                if output_path:
                    sources_path = Path(output_path).with_name(
                        Path(output_path).stem + "_sources.fits"
                    )
                    _save_image(
                        seg.astype(np.int32),
                        sources_path,
                        {
                            "DEBLND": (1, "PAIS watershed deblending"),
                            "NDBSRC": (
                                int(len(src_labels)), "number of deblended sources",
                            ),
                        },
                    )
                self.logger.info(
                    "Deblend: %d sources, %d px labeled",
                    len(src_labels), int(np.count_nonzero(seg)),
                )
            except Exception as exc:
                msg = f"Deblend failed ({exc}); continuing without segmentation"
                warnings.append(msg)
                self.logger.warning(msg, exc_info=True)

        if output_path:
            report("Saving", 0.99)
            self._save_result(
                stacked, Path(output_path), metas, use_gpu,
                n_stacked=len(selected), clip=clip,
            )
            finish_path = None
            if self.config.auto_finish:
                palette = (self.config.narrowband_palette or "").strip().upper()
                if palette in ("SHO", "HOO", "FORAXX"):
                    self.logger.info(
                        "Auto-finish skipped: palette %s is the colour "
                        "convention — BE/SCNR would un-map it", palette,
                    )
                else:
                    report("Auto-finish (BE + WB + SCNR + denoise)", 0.995)
                    try:
                        finish_path = self._auto_finish(
                            Path(output_path), stacked.shape
                        )
                    except Exception as exc:
                        self.logger.warning(
                            "Auto-finish failed: %s", exc, exc_info=True
                        )

        processing_time = _time.time() - start_time
        result = ProcessingResult(
            stacked_image=stacked,
            metadata={
                "mode": self.config.mode.value,
                "stacking_method": self.config.stacking_method.value,
                "registration_method": self.config.registration_method.value,
                "sigma_threshold": self.config.sigma_threshold,
                "quality_threshold": self.config.quality_threshold,
                "gpu": use_gpu,
                "cfa_pattern_override": self.config.cfa_pattern_override,
                "export_format": self.config.export_format,
                "drizzle_scale": self.config.drizzle_scale,
                "auto_finish": str(finish_path) if finish_path else None,
                "deblend": deblend_info,
                "rl_deconv": rl_info,
                "lucky": (
                    {"fraction": float(self.config.lucky_fraction)}
                    if self.config.lucky_fraction is not None else None
                ),
                "catalog_assisted_registration": bool(
                    getattr(self.config, "catalog_assisted_registration", False)
                ),
                "catalog_protected_pixels": int(
                    np.count_nonzero(
                        getattr(self, "_catalog_protection_mask", None)
                    )
                )
                if getattr(self, "_catalog_protection_mask", None) is not None
                else 0,
                "artifact_metrics": dict(self._artifact_stats),
                "fallback_reasons": list(self._fallback_reasons),
                "per_frame": [
                    {
                        "path": str(m.path),
                        "quality": m.quality_score,
                        "fwhm": m.fwhm,
                        "snr": m.snr,
                        "shift": m.registration_shift,
                        "registration_matrix": (
                            m.registration_matrix.tolist()
                            if m.registration_matrix is not None else None
                        ),
                        "rejected": not m.is_valid,
                        "rejection_reason": m.rejection_reason,
                        "reg_support": (None if m.reg_support != m.reg_support
                                        else round(float(m.reg_support), 4)),
                        "reg_state": m.reg_state,
                    }
                    for m in metas
                ],
            },
            input_files=input_files,
            processed_count=len(selected),
            rejected_count=len(rejected),
            quality_scores=[m.quality_score for m in metas],
            registration_offsets=[m.registration_shift for m in selected_metas],
            processing_time=processing_time,
            warnings=warnings,
        )
        self.logger.info("Pipeline complete in %.2fs", processing_time)
        return result

    # -- stacking strategies ------------------------------------------------
    def _score_sharpness(self, frame: np.ndarray) -> float:
        """Laplacian-variance sharpness of a prepared frame, NaN-safe."""
        from astrostack.denoise.lucky_imaging import sharpness

        img = np.asarray(frame, dtype=np.float32)
        if not np.all(np.isfinite(img)):
            fill = float(np.nanmedian(img)) if img.size else 0.0
            img = np.where(np.isfinite(img), img, fill)
        return sharpness(img)

    def _stack_lucky(self, metas, quality, masters, report, warnings):
        """Lucky imaging: keep the sharpest fraction, then mean-stack.

        Replaces the plain weighted/mean combination when the config asks
        for it.  Two streaming passes over the registered (warped) frames
        keep memory flat: pass 1 scores every frame (scalars only), pass 2
        averages the selected ones with a NaN-aware mean (transient-artifact
        pixels are masked to NaN upstream).
        """
        fraction = self.config.lucky_fraction
        n = len(metas)
        if fraction is None or not (0.0 < fraction < 1.0) or n < 2:
            reasons = []
            if fraction is not None and fraction >= 1.0:
                reasons.append("fraction >= 1 means 'keep every frame'")
            elif fraction is not None and fraction <= 0.0:
                reasons.append("fraction must be > 0")
            if n < 2:
                reasons.append("fewer than 2 frames to select from")
            msg = (
                "Lucky imaging: " + "; ".join(reasons)
                + "; falling back to the plain combination"
            )
            warnings.append(msg)
            self.logger.warning(msg)
            return None

        # Pass 1: score every warped frame (keeps only scalars).
        scores = np.empty(n, dtype=np.float64)
        for i, frame in enumerate(self._iter_warped_prefetched(metas, masters)):
            report(f"Lucky imaging scoring {i + 1}/{n}", 0.55 + 0.05 * (i / n))
            scores[i] = self._score_sharpness(frame)
            del frame
        k = max(1, min(n, int(round(n * fraction))))
        thr = float(np.partition(scores, n - k)[n - k])
        keep = np.flatnonzero(scores >= thr)
        if len(keep) > k:  # ties at the boundary → keep the k highest
            keep = np.sort(np.argpartition(scores, n - k)[n - k:])
        keep_set = set(int(i) for i in keep)
        if len(keep_set) == n:
            msg = (
                "Lucky imaging: all frames scored equally; falling back to "
                "the plain combination"
            )
            warnings.append(msg)
            self.logger.warning(msg)
            return None
        warnings.append(
            f"Lucky imaging: kept {len(keep_set)}/{n} sharpest frames "
            f"(top {100 * fraction:.0f}%)"
        )

        # Pass 2: NaN-aware mean of the selected frames.
        acc = None
        cnt = None
        for i, frame in enumerate(self._iter_warped_prefetched(metas, masters)):
            report(f"Lucky imaging pass 2 {i + 1}/{n}", 0.6 + 0.25 * ((i + 1) / n))
            if i in keep_set:
                f = np.asarray(frame, dtype=np.float32)
                valid = np.isfinite(f)
                f = np.where(valid, f, 0.0)
                if acc is None:
                    acc = np.zeros_like(f)
                    cnt = np.zeros_like(f, dtype=np.float32)
                acc += f
                cnt += valid.astype(np.float32)
            del frame
        if acc is None:
            return None
        out = (acc / np.maximum(cnt, 1.0)).astype(np.float32)
        out[cnt <= 0] = 0.0
        self._ref_frame_shape = out.shape[:2]
        self.logger.info(
            "Lucky imaging: kept %d/%d frames (top %.0f%%)",
            len(keep_set), n, 100 * fraction,
        )
        return out

    def _run_stacking(self, metas, quality, masters, report, warnings) -> np.ndarray:
        # Lucky imaging replaces the plain weighted/mean combination; on
        # fallback (invalid/edge cases) processing continues with the
        # configured method below.
        if self.config.lucky_fraction is not None:
            lucky = self._stack_lucky(metas, quality, masters, report, warnings)
            if lucky is not None:
                return lucky

        method = self.config.stacking_method
        n = len(metas)

        if self.config.use_drizzle:
            offsets = np.asarray(
                [m.registration_shift for m in metas], dtype=np.float64
            )
            offset_span = (
                float(np.ptp(offsets, axis=0).max())
                if len(offsets) else 0.0
            )
            if offset_span < 1.0:
                warnings.append(
                    "Drizzle disabled: registration offsets span less than "
                    "1 px; no dither diversity was detected"
                )
                self.logger.warning(
                    "Drizzle disabled: frame offsets span only %.2f px",
                    offset_span,
                )
                self._fallback_reasons.append(
                    f"drizzle: disabled because offset span is {offset_span:.2f} px"
                )
            else:
                # in-memory drizzle accumulators are 2x-size float32 (values +
                # weights): ~700 MB for an 8 MP frame at scale 2 — 60 frames is
                # the safe ceiling on a 16 GB machine (was 12, which silently
                # skipped drizzle for every real session)
                if n <= 60:
                    report("Drizzle stacking", 0.6)
                    return self._stack_in_memory(metas, quality, masters, drizzle=True)
                warnings.append(
                    "Drizzle skipped: too many frames for in-memory drizzle; using sigma-clip"
                )
                self._fallback_reasons.append(
                    "drizzle: skipped because frame count exceeds in-memory limit"
                )

        if method == StackingMethod.MEDIAN:
            if n <= 12:
                report("Median stacking", 0.6)
                return self._stack_in_memory(metas, quality, masters, drizzle=False)
            return self._stack_median_large(metas, masters, report, warnings)

        return self._stack_streaming(metas, quality, method, masters, report)

    def _iter_prefetched(self, gen, depth: int = 2):
        """Run ``gen`` in a producer thread, yielding items in order.

        Overlaps the producer's CPU/disk/GPU work with the consumer's —
        the pass-1 loader (FITS read + cosmetic + debayer + quality) runs
        while the main thread does star-matching registration for the
        previous frame, closing the GPU/CPU idle gaps (observed GPU 33 %,
        CPU 6 % on the serial path).
        """
        from queue import Queue
        from threading import Thread

        q: "Queue" = Queue(maxsize=depth)

        def produce():
            try:
                for item in gen:
                    q.put(item)
            except Exception as exc:  # pragma: no cover - defensive
                self.logger.exception("prefetch producer failed")
                q.put(exc)
            finally:
                q.put(None)

        worker = Thread(target=produce, daemon=True)
        worker.start()
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        worker.join()

    def _pass1_work(self, path, masters, use_gpu):
        """One frame of pass 1: corrected mosaic → debayer/split → quality.

        Runs on a dedicated non-blocking CUDA stream so this producer
        thread's GPU work (debayer + quality) overlaps the consumer
        thread's GPU work (star detection) instead of serialising on the
        default stream.  Each thread converts its results to numpy inside
        its own stream, which synchronises before crossing the thread
        boundary — no cross-stream data hazard.
        """
        stream_ctx = None
        if use_gpu:
            try:
                import cupy as cp
                import threading as _threading

                # ONE stream per producer thread, created once.  A fresh
                # non-blocking stream per frame made VRAM balloon: device
                # blocks allocated on a destroyed stream cannot return to
                # the shared pool, so 825 frames leaked the GPU dry.
                local = getattr(self, "_stream_local", None)
                if local is None:
                    local = self._stream_local = _threading.local()
                stream_ctx = getattr(local, "stream", None)
                if stream_ctx is None:
                    stream_ctx = local.stream = cp.cuda.Stream(non_blocking=True)
            except Exception:
                stream_ctx = None
        if stream_ctx is not None:
            with stream_ctx:
                result = self._pass1_work_impl(path, masters, use_gpu)
                try:
                    cp.cuda.get_current_stream().synchronize()
                except Exception:
                    pass
                return result
        return self._pass1_work_impl(path, masters, use_gpu)

    def _pass1_work_impl(self, path, masters, use_gpu):
        try:
            corrected, cfa_pattern = self._corrected_mosaic(path, masters)
            # Cosmetic pre-debayer, then split (narrowband) or debayer —
            # the corrected mosaic is cached so the stacking passes do
            # not redo FITS decode + calibration + cosmetic per frame.
            image = self._finish_from_corrected(corrected, cfa_pattern)
        except Exception as exc:
            self.logger.warning("Failed to load %s: %s", path, exc)
            return path, None, None
        try:
            # Quality assessment uses luminance (green channel or gray)
            if image.ndim == 3:
                luminance = image[..., 1]  # Green channel
            else:
                luminance = image
            q = assess_image_quality(luminance, use_gpu=use_gpu)
        except Exception as exc:
            self.logger.warning("Quality assessment failed for %s: %s", path, exc)
            q = {"score": 50.0, "fwhm": 0.0, "snr": 0.0,
                 "saturation": 0.0, "star_count": 0,
                 "background": float(np.median(image))}
        return path, image, q

    def _pass1_loader(self, input_files, masters, use_gpu, workers: int = 2, depth: int = 3):
        """Ordered pass-1 items from a small thread pool.

        Decoding the next frame (FITS read + cache read) overlaps the GPU
        debayer/quality of the current one; results are yielded strictly in
        input order.  Exceptions propagate through ``future.result()``.
        """
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        ex = ThreadPoolExecutor(max_workers=max(1, workers))
        pending: deque = deque()
        files = iter(input_files)
        total = len(input_files)

        def fill():
            while len(pending) < depth:
                try:
                    path = next(files)
                except StopIteration:
                    return
                pending.append(ex.submit(self._pass1_work, path, masters, use_gpu))

        try:
            fill()
            for _ in range(total):
                fill()
                yield pending.popleft().result()
        finally:
            ex.shutdown(wait=False)

    def _iter_warped_prefetched(self, metas, masters, depth: int = 2):
        """Yield warped frames with a producer thread one frame ahead.

        The load+finish+warp chain is CPU/disk work while ``stack.add`` is
        GPU work — running them strictly serially leaves the GPU idle
        during every load (observed: GPU 33 %, CPU 6 %).  A bounded
        prefetch queue overlaps them without memory growth.  Frames are
        yielded in order; an exception in the producer terminates the
        stream instead of hanging the consumer.
        """
        from queue import Queue
        from threading import Thread

        q: "Queue" = Queue(maxsize=depth)

        def produce():
            try:
                for meta in metas:
                    q.put(self._prepare_stack_frame(self._load_warped(meta, masters)))
            except Exception as exc:  # pragma: no cover - defensive
                self.logger.exception("prefetch producer failed")
                q.put(exc)
            finally:
                q.put(None)

        worker = Thread(target=produce, daemon=True)
        worker.start()
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        worker.join()

    def _stack_streaming(self, metas, quality, method, masters, report) -> np.ndarray:
        use_gpu = bool(self.config.use_cuda and gpu_available())
        name = {
            StackingMethod.AVERAGE: "mean",
            StackingMethod.WEIGHTED: "weighted",
        }.get(method, "sigma_clip")

        n = len(metas)
        qmax = max(quality) if quality else 1.0
        weights = [(q / qmax) if qmax > 0 else 1.0 for q in quality]

        # Load the first frame to determine the true post-debayer shape
        # (2D grayscale or 3D RGB depending on CFA detection).
        first = self._load_warped(metas[0], masters)
        first = self._prepare_stack_frame(first)
        shape = first.shape

        stack = StreamingStack(
            shape,
            method=name,
            sigma=self.config.sigma_threshold,
            use_gpu=use_gpu,
            protected_mask=getattr(self, "_catalog_protection_mask", None),
        )
        stack.add(first, weight=weights[0])
        del first

        stream = self._iter_warped_prefetched(metas[1:], masters)
        for i, frame in enumerate(stream, start=1):
            report(f"Stacking (statistics) {i + 1}/{n}", 0.55 + 0.20 * (i / n))
            stack.add(frame, weight=weights[i])
            del frame

        stack.finalize_stats()

        if name == "sigma_clip":
            for i, frame in enumerate(
                self._iter_warped_prefetched(metas, masters), start=0
            ):
                report(f"Stacking (clipping) {i + 1}/{n}", 0.75 + 0.23 * (i / n))
                stack.add_pass2(frame, weight=weights[i])
                del frame

        out = stack.result()
        stack.release()
        return out

    def _stack_in_memory(self, metas, quality, masters, drizzle: bool) -> np.ndarray:
        if drizzle:
            from astrostack.stacking.drizzle import DrizzleResampler

            # TRUE drizzle, Siril-1.4-parity: UNWARPED frames streamed one
            # at a time (O(1) memory) with per-frame affine matrices.  The
            # old code warped the frames AND passed registration_shift, so
            # the translation was applied twice (field landed ~1000 px
            # away); zero offsets "fixed" the alignment but left 75 % of
            # the 2x grid empty (warped frames carry no dither info).
            engine = DrizzleResampler(
                pixfrac=self.config.drizzle_pixfrac,
                scale=self.config.drizzle_scale,
                kernel=self.config.drizzle_kernel,
                use_gpu=self.config.use_cuda,
            )
            # DITHER-DIVERSITY WARNING (user audit conflict #1): drizzle
            # spreads drops using inter-frame offsets — a perfectly-guided
            # session with no dither deposits every drop on the same grid
            # position (grid/moiré artifacts).  Warn when the offsets span
            # < 1 px.
            offs_arr = np.array(
                [m.registration_shift for m in metas], dtype=np.float64
            )
            span = float(np.ptp(offs_arr, axis=0).max()) if len(offs_arr) else 0.0
            if span < 1.0:
                self.logger.warning(
                    "Drizzle: frame offsets span only %.2f px — no dither "
                    "diversity; grid artifacts likely. Enable dithering or "
                    "use plain sigma-clip stacking.", span,
                )
            mats = []
            for meta in metas:
                M = meta.registration_matrix
                if M is not None:
                    # registration_matrix IS the input->output mapping:
                    # verified empirically — drizzling the unwarped frame
                    # with A = [L | t] reproduces _apply_affine's output
                    # to <0.05 px (synthetic 5-deg rotation + (10,20) shift)
                    mats.append(np.asarray(M, dtype=np.float64)[:2, :3])
                else:
                    dx, dy = meta.registration_shift
                    mats.append(np.array([[1.0, 0.0, dx],
                                          [0.0, 1.0, dy]]))
            shifts = [(0.0, 0.0)] * len(metas)

            if self.config.drizzle_cfa:
                # CFA drizzle: raw Bayer mosaics (no debayer), pixels route
                # to their own colour plane — Siril's OSC path.  Output is
                # channels-last (H, W, 3) like every in-memory stack here.
                first_corrected, first_pattern = self._corrected_mosaic(
                    metas[0].path, masters
                )
                self._ref_frame_shape = first_corrected.shape[:2]

                def cfa_gen(first_done):
                    if not first_done:
                        yield first_corrected, first_pattern
                    for meta in metas[1:]:
                        corr, pat = self._corrected_mosaic(meta.path, masters)
                        yield corr, pat

                # engine wants bare 2-D frames + one pattern: all frames of
                # a session share the sensor pattern
                def bare_frames():
                    yield self._prepare_stack_frame(first_corrected)
                    for meta in metas[1:]:
                        corr, _ = self._corrected_mosaic(meta.path, masters)
                        yield self._prepare_stack_frame(corr)

                result = engine.drizzle_cfa(
                    bare_frames(), shifts, first_pattern,
                    weights=np.ones(len(metas)), matrices=mats,
                )
                self._ref_frame_shape = first_corrected.shape[:2]
                return result.drizzled_image

            def frame_gen():
                for i, meta in enumerate(metas):
                    img = self._prepare_stack_frame(self._load_corrected(meta, masters))
                    if i == 0:
                        self._ref_frame_shape = img.shape[:2]
                    yield img

            result = engine.drizzle_stream(
                frame_gen(), shifts,
                weights=np.ones(len(metas)), matrices=mats,
            )
            return result.drizzled_image
        frames = [
            self._prepare_stack_frame(self._load_warped(meta, masters))
            for meta in metas
        ]
        self._ref_frame_shape = frames[0].shape[:2]
        return stack_image_arrays(
            frames,
            method=self.config.stacking_method.value,
            sigma_threshold=self.config.sigma_threshold,
            weights=quality,
        )

    def _stack_median_large(self, metas, masters, report, warnings) -> np.ndarray:
        """Exact median over a large set via a temporary on-disk frame cache."""
        import shutil

        # Load first frame to get true shape (may be RGB after debayer)
        first_frame = self._prepare_stack_frame(self._load_warped(metas[0], masters))
        shape = first_frame.shape
        n = len(metas)
        size_gb = n * np.prod(shape) * 4 / 1e9
        free_gb = shutil.disk_usage(Path(tempfile.gettempdir())).free / 1e9
        if size_gb + 1.0 > free_gb:
            warnings.append(
                f"Median cache needs {size_gb:.1f} GB but only {free_gb:.1f} GB free; using sigma-clip"
            )
            return self._stack_streaming(
                metas, [m.quality_score for m in metas],
                StackingMethod.SIGMA_CLIP, masters, report,
            )
        if size_gb > 2.0:
            warnings.append(f"Median stacking uses a {size_gb:.1f} GB temporary disk cache")

        tmp = tempfile.NamedTemporaryFile(suffix=".frames.f32", delete=False)
        tmp.close()
        try:
            cache = np.memmap(tmp.name, dtype=np.float32, mode="w+", shape=(n, *shape))
            cache[0] = first_frame
            stream = self._iter_warped_prefetched(metas[1:], masters)
            for i, frame in enumerate(stream, start=1):
                report(f"Median pass 1 {i + 1}/{n}", 0.55 + 0.20 * (i / n))
                cache[i] = self._prepare_stack_frame(frame)
            cache.flush()

            out = np.empty(shape, dtype=np.float32)
            if len(shape) == 2:
                # Grayscale: row-band median
                h, w = shape
                band = max(1, int(64_000_000 / max(n * w * 4, 1)))
                for y0 in range(0, h, band):
                    y1 = min(y0 + band, h)
                    out[y0:y1] = np.median(cache[:, y0:y1, :], axis=0)
                    report(f"Median pass 2 {y1}/{h}", 0.75 + 0.23 * (y1 / h))
            else:
                # RGB: row-band median per channel
                h, w, c = shape
                band = max(1, int(64_000_000 / max(n * w * c * 4, 1)))
                for y0 in range(0, h, band):
                    y1 = min(y0 + band, h)
                    out[y0:y1] = np.median(cache[:, y0:y1, :, :], axis=0)
                    report(f"Median pass 2 {y1}/{h}", 0.75 + 0.23 * (y1 / h))
            del cache
            return out
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    # -- output -------------------------------------------------------------
    def _auto_finish(self, main_stack: Path, shape) -> Path:
        """One-button post-stack finish: BE → neutralize → SCNR → denoise.

        The main linear FITS is never modified — the finished image is
        written next to it as ``<stem>_finish.fits`` with full provenance
        header plus AUTOFIN cards.
        """
        import shutil as _shutil

        from astropy.io import fits as _fits

        from astrostack.postprocess import process_background_and_noise
        from astrostack.stretch import background_neutralization, scnr_green

        tmp_dir = Path(tempfile.mkdtemp(prefix="astrostack-finish-"))
        atexit.register(_shutil.rmtree, tmp_dir, ignore_errors=True)
        be_tmp = tmp_dir / "be.fits"

        # 1. Background surface removal.
        process_background_and_noise(
            main_stack, be_tmp, tile_mb=256, denoise=False,
        )
        with open_fits(be_tmp, memmap=False) as hdus:
            data = np.asarray(hdus[0].data, dtype=np.float32)
            header = hdus[0].header.copy()

        # 4. Denoise: Noise2Astro N2V (ONNX, trained on the user's own
        # stack) when a model is installed; NL-means fallback.
        chain_tag = "BE(low-order)"
        channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
        work = np.moveaxis(data, 0, -1) if channels_first else data
        denoiser = None
        if self.config.finish_denoiser in ("auto", "onnx"):
            from astrostack.ai.onnx_denoise import try_create_denoiser

            denoiser = try_create_denoiser()
            if denoiser is not None and self.config.finish_denoiser == "auto":
                # N2V is self-trained: a model trained on a DIFFERENT stack
                # sees this stack's noise statistics as out-of-distribution
                # and either flattens structure or ADDS high-frequency noise
                # (measured on a 48-frame stack with the 825-frame model).
                # "auto" therefore only trusts a model trained on THIS stack
                # (sidecar "source" == the stack file); anything else falls
                # back to NL-means.  Explicit "onnx" still forces the model.
                try:
                    import json as _json

                    _sidecar = Path(denoiser.model_path).with_suffix(".json")
                    _src = (
                        _json.loads(_sidecar.read_text()).get("source", "")
                        if _sidecar.exists() else ""
                    )
                    if Path(_src).resolve() != Path(main_stack).resolve():
                        self.logger.info(
                            "Finish denoiser: N2V model was trained on %s, "
                            "not this stack — falling back to NL-means "
                            "(use finish_denoiser='onnx' to force it)",
                            _src or "<unknown>",
                        )
                        denoiser = None
                except Exception:
                    denoiser = None
        if denoiser is not None:
            from astrostack.ai.onnx_denoise import normalisation_from_sidecar

            _mode = "luma" if self.config.finish_denoise_luma else "rgb"
            norm, value = normalisation_from_sidecar(denoiser.model_path)
            if norm == "sigma":
                work = denoiser.denoise_tiled(
                    work, tile=512, overlap=32, sigma=value, mode=_mode,
                )
            else:
                work = denoiser.denoise_tiled(
                    work, tile=512, overlap=32, scale=value, mode=_mode,
                )
            chain_tag += "+N2V-ONNX" + ("-L" if _mode == "luma" else "")
            self.logger.info("Finish denoiser: N2V ONNX (%s, mode=%s)",
                             denoiser.model_path, _mode)
        else:
            from astrostack.postprocess import nlmeans_denoise

            work = nlmeans_denoise(work)
            chain_tag += "+NLmeans"

        # GUIDED PASS (catalog + photon-recurrence): protect real signal
        # (Gaia stars + >2.8-sigma stack detections), denoise everything
        # else, then multiplicative WB from Gaia white stars.  All
        # offline; silently skipped when no cache solves the field.
        channels_first_pass = work.ndim == 3 and work.shape[0] == 3 and work.shape[-1] != 3
        work_hwc = np.moveaxis(work, 0, -1) if channels_first_pass else work
        try:
            from astrostack.finish_guided import (
                build_protect_mask, guided_finish_pass, solve_stack_wcs,
                white_balance_from_catalog,
            )

            _lum = 0.299 * work_hwc[..., 0] + 0.587 * work_hwc[..., 1]                 + 0.114 * work_hwc[..., 2]
            sol = solve_stack_wcs(_lum)
            if sol is not None:
                wcs, rms, cache_path = sol
                protect, ginfo = build_protect_mask(_lum, wcs, cache_path)
                work_hwc = guided_finish_pass(work_hwc, protect)
                work_hwc, _gains, n_white = white_balance_from_catalog(
                    work_hwc, wcs, cache_path
                )
                chain_tag += "+GUIDED"
                self.logger.info(
                    "Guided finish: rms %.2f\" | %s | WB stars %d | gains %s",
                    rms, ginfo, n_white,
                    tuple(round(g, 4) for g in _gains),
                )
            else:
                self.logger.info(
                    "Guided finish skipped: no Gaia cache solves this field"
                )
        except Exception as exc:
            self.logger.warning("Guided finish failed (continuing): %s", exc)
        work = work_hwc
        data = np.moveaxis(work, -1, 0) if channels_first else work

        # 2+3. Equalize residual per-channel sky, then gentle green
        # reduction (LP skyglow is strongest in G).  The saved stack is
        # channels-first; the in-memory colour ops want channels-last.
        channels_first = data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3
        if channels_first:
            data = np.moveaxis(data, 0, -1)
        data, _ped = background_neutralization(
            np.where(np.isfinite(data), data, np.nan)
        )
        data = np.where(np.isfinite(data), data, 0.0).astype(np.float32)
        data = scnr_green(data, amount=self.config.finish_scnr)
        # Chroma flattening (Siril-ColorCalibration look): remove the
        # large-scale R-G / B-G field from the sky background.  Post-BE
        # backgrounds still mottle ~1 ADU at 100-500 px scales — invisible
        # linearly, glaring after the 20-40x display stretch.
        if self.config.finish_chroma_flatten and data.ndim == 3 and data.shape[2] == 3:
            try:
                from astrostack.stretch import flatten_background_chroma

                data, _chroma = flatten_background_chroma(data)
                self.logger.info(
                    "Auto-finish chroma flatten: %s", _chroma
                )
            except Exception as exc:
                self.logger.warning("chroma flatten skipped: %s", exc)
        if channels_first:
            data = np.moveaxis(data, -1, 0)

        finish_path = main_stack.with_name(main_stack.stem + "_finish.fits")
        hdu = _fits.PrimaryHDU(data=data.astype(np.float32), header=header)
        hdu.header["AUTOFIN"] = (True, "Auto-finish chain applied")
        hdu.header["FINCHAIN"] = (
            f"{chain_tag}+WB+SCNR{self.config.finish_scnr:g}",
            "Auto-finish chain",
        )
        hdu.header["SCNRAMT"] = (self.config.finish_scnr, "SCNR green amount")
        hdu.writeto(finish_path, overwrite=True)
        self.logger.info("Auto-finish written to %s", finish_path)

        # Display preview from the finished image, next to the main one.
        try:
            from astrostack.export import save_jpg_preview

            save_jpg_preview(
                np.moveaxis(data, 0, -1) if channels_first else data,
                finish_path.with_suffix(".jpg"),
                saturation_boost=self.config.export_saturation_boost,
            )
        except Exception:
            self.logger.debug("finish preview export failed", exc_info=True)
        return finish_path

    @staticmethod
    def _frame_valid_rect(
        meta: ImageMetadata, w: int, h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """Axis-aligned valid region of a warped frame on the reference canvas.

        The correction moves content by +(dx, dy); the valid (non-border)
        pixels of the warped frame cover the reference rectangle
        [max(0, dx), max(0, dy)) .. [min(w, w+dx), min(h, h+dy)).  With a
        full affine matrix the transformed corners' bounding box is used —
        conservative (may include a little border), never wrong.
        """
        if meta.registration_matrix is not None:
            m = np.asarray(meta.registration_matrix, dtype=float)
            corners = np.array([
                [0.0, 0.0, 1.0], [w, 0.0, 1.0],
                [0.0, h, 1.0], [w, h, 1.0],
            ])
            moved = corners @ m.T
            xs, ys = moved[:, 0], moved[:, 1]
            x0, x1 = float(np.min(xs)), float(np.max(xs))
            y0, y1 = float(np.min(ys)), float(np.max(ys))
        else:
            dx, dy = meta.registration_shift
            x0, x1 = float(dx), float(dx) + w
            y0, y1 = float(dy), float(dy) + h
        cx0 = max(0, int(np.ceil(x0)))
        cy0 = max(0, int(np.ceil(y0)))
        cx1 = min(w, int(np.floor(x1)))
        cy1 = min(h, int(np.floor(y1)))
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            return None  # degenerate overlap — don't clip
        return cx0, cy0, cx1, cy1

    def _clip_to_common_overlap(
        self,
        stacked: np.ndarray,
        metas: List[ImageMetadata],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int, int, int]]]:
        """Crop the stacked result to all frames' common valid region.

        Returns (stacked, (x0, y0, w_new, h_new, w_old, h_old)); the clip
        tuple is None when no clipping is needed (no shifts, or overlap too
        small to be useful).
        """
        if stacked.ndim < 2:
            return stacked, None
        h, w = stacked.shape[0], stacked.shape[1]
        # registration rects live on the 1x REFERENCE frame; the stacked
        # canvas may be larger (drizzle 2x) — compute rects on the frame
        # grid, then scale.  Using the stacked dims directly made the
        # drizzle clip off by ~half a frame (measured origin shift CLIP/2).
        fh, fw = frame_shape if frame_shape is not None else (h, w)
        rects = [self._frame_valid_rect(m, fw, fh) for m in metas]
        valid = [r for r in rects if r is not None]
        if len(valid) != len(metas) or not valid:
            return stacked, None
        sx, sy = w / float(fw), h / float(fh)
        x0 = int(round(max(r[0] for r in valid) * sx))
        y0 = int(round(max(r[1] for r in valid) * sy))
        x1 = int(round(min(r[2] for r in valid) * sx))
        y1 = int(round(min(r[3] for r in valid) * sy))
        if x1 - x0 >= w and y1 - y0 >= h:
            return stacked, None
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.logger.warning(
                "Common overlap too small (%dx%d); keeping full canvas",
                x1 - x0, y1 - y0,
            )
            return stacked, None
        if stacked.ndim == 2:
            clipped = stacked[y0:y1, x0:x1]
        else:
            clipped = stacked[..., y0:y1, x0:x1, :]
        return (
            np.ascontiguousarray(clipped),
            (x0, y0, x1 - x0, y1 - y0, w, h),
        )

    def _save_result(
        self,
        image: np.ndarray,
        output_path: Path,
        metadata: List[ImageMetadata],
        use_gpu: bool = False,
        n_stacked: Optional[int] = None,
        clip: Optional[Tuple[int, int, int, int, int, int]] = None,
    ) -> None:
        # Provenance must match what was ACTUALLY stacked: the quality gate
        # rejects frames in _select_frames() without flipping is_valid, so
        # counting is_valid alone overstates NSTACK (seen live: 9 stacked,
        # header claimed 10). n_stacked/rejected come from the selection.
        if n_stacked is None:
            n_stacked = len([m for m in metadata if m.is_valid])
        n_rejected = len(metadata) - n_stacked
        valid_scores = [m.quality_score for m in metadata if m.is_valid]
        header = {
            "NSTACK": n_stacked,
            "NFRAMES": len(metadata),
            "NCOMBINE": n_stacked,
            "REJECTED": n_rejected,
            "STACKMTH": self.config.stacking_method.value,
            "REGMETH": self.config.registration_method.value,
            "QTHRESH": self.config.quality_threshold,
            "SIGTHR": self.config.sigma_threshold,
            "GPUUSED": use_gpu,
            "CFAOVR": self.config.cfa_pattern_override or "AUTO",
            "WARMFRAC": self.config.warm_fraction,
            "CFASPLIT": self.config.cfa_split,
            "OUTTYPE": "FLOAT32",
        }
        if self.config.narrowband_palette:
            header["PALETTE"] = str(self.config.narrowband_palette).upper()
        if self.config.deblend:
            header["DEBLND"] = (1, "PAIS watershed deblending (see *_sources.fits)")
        if self.config.rl_iters is not None:
            header["RLITER"] = (
                int(self.config.rl_iters), "Richardson-Lucy iterations (TV-damped)",
            )
            header["RLPSF"] = (
                int(self.config.rl_psf_size), "RL Gaussian PSF size",
            )
        if self.config.lucky_fraction is not None:
            header["LUCKYF"] = (
                float(self.config.lucky_fraction), "Lucky imaging top fraction",
            )
        if clip is not None:
            header["CLIPX"] = (clip[0], "Canvas clip: x offset on reference")
            header["CLIPY"] = (clip[1], "Canvas clip: y offset on reference")
            header["CLIPW"] = (clip[2], "Canvas clip: width after crop")
            header["CLIPH"] = (clip[3], "Canvas clip: height after crop")
        if use_gpu:
            from astrostack.gpu import get_device_info

            header["GPUNAME"] = get_device_info().get("name", "CUDA")[:60]
        if valid_scores:
            header["QMEAN"] = float(np.mean(valid_scores))
            header["QMIN"] = float(np.min(valid_scores))
            header["QMAX"] = float(np.max(valid_scores))

        _save_image(image, output_path, header)
        export_format = self.config.export_format.lower()
        if export_format in {"jpg", "both"}:
            from astrostack.export import save_jpg_preview

            save_jpg_preview(
                image,
                output_path.with_suffix(".jpg"),
                saturation_boost=self.config.export_saturation_boost,
            )
        if export_format in {"png", "both"}:
            from astrostack.export import save_png_preview

            save_png_preview(
                image,
                output_path.with_suffix(".png"),
                saturation_boost=self.config.export_saturation_boost,
            )
        self.logger.info("Saved result to %s", output_path)


def quick_stack(
    input_files: List[Path],
    output_path: Path,
    mode: ProcessingMode = ProcessingMode.BALANCED,
) -> ProcessingResult:
    """Quick stacking function with sensible defaults."""
    config = ProcessingConfig(mode=mode)

    if mode == ProcessingMode.FAST:
        config.stacking_method = StackingMethod.AVERAGE
        # DFT/phase registration was removed; AUTO routes to star-based
        # (RANSAC) with 4x downscale for estimation speed.
        config.registration_method = RegistrationMethod.AUTO
        config.quality_threshold = 30.0
    elif mode == ProcessingMode.BEST:
        config.stacking_method = StackingMethod.SIGMA_CLIP
        config.registration_method = RegistrationMethod.STAR_BASED
        config.quality_threshold = 70.0
        config.use_drizzle = False

    pipeline = IntegratedPipeline(config)
    return pipeline.process(input_files, output_path)
