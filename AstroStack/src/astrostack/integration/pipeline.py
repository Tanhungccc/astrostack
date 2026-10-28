"""
AstroStack Phase 2 Integration Module

Orchestrates quality estimation, registration, and stacking workflows.

The pipeline is streaming: frames are loaded once for quality+registration
and once or twice more for stacking, instead of being kept in RAM. Memory
stays flat for large datasets (475 4K frames would need ~16 GB otherwise).
GPU acceleration (CuPy) is used automatically for quality scoring,
registration and stacking accumulators.
"""

import logging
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
    cfa_pattern_override: Optional[str] = None
    export_format: str = "jpg"
    export_saturation_boost: float = 1.15
    use_cuda: bool = True
    max_threads: int = -1  # -1 = auto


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

    with fits.open(path, mode="readonly", memmap=False) as hdul:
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

    with fits.open(path, mode="readonly", memmap=False) as hdul:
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


def _save_image(image: np.ndarray, path: Path, header_cards: Dict = None):
    """Save float32 array as FITS file."""
    from astropy.io import fits

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(data=np.asarray(image, dtype=np.float32))
    if header_cards:
        for key, value in header_cards.items():
            hdu.header[key] = value
    hdu.writeto(path, overwrite=True)


def _peek_shape(path: Path) -> Tuple[int, int]:
    """Read just the image shape from a FITS header."""
    from astropy.io import fits

    with fits.open(path, mode="readonly", memmap=True) as hdul:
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

    from astrostack.quality import compute_quality_score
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


def register_image_list(
    images: List[np.ndarray],
    method: str = "auto",
    progress_callback=None,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    """Register a list of images to the first (reference) image."""
    from astrostack.registration import register_images

    if not images:
        return [], []

    reference = np.asarray(images[0])
    registered = [reference]
    offsets = [(0.0, 0.0)]

    for i, moving in enumerate(images[1:], start=1):
        if progress_callback:
            progress_callback(f"Registering {i}/{len(images)-1}", i / max(len(images) - 1, 1))
        try:
            result = register_images(reference, np.asarray(moving), method=method)
            registered.append(result.registered_image)
            offsets.append(result.translation)
        except Exception as exc:
            logger.warning(f"Registration failed for frame {i}: {exc}; using unaligned frame")
            registered.append(np.asarray(moving))
            offsets.append((0.0, 0.0))

    return registered, offsets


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

    def _load_calibrated(self, path: Path, masters: Dict[str, np.ndarray]) -> np.ndarray:
        image, cfa_pattern = _load_image_with_cfa(
            path, self.config.cfa_pattern_override
        )
        if "bias" in masters:
            image = image - masters["bias"]
        if "dark" in masters:
            image = image - masters["dark"]
        if "flat" in masters:
            flat = masters["flat"]
            flat_mean = float(np.mean(flat))
            if flat_mean > 0:
                image = image / (flat / flat_mean)
        # Debayer AFTER calibration (before returning)
        image = _debayer_if_needed(image, cfa_pattern)
        return image.astype(np.float32, copy=False)

    def _load_warped(self, meta: ImageMetadata, masters: Dict[str, np.ndarray]) -> np.ndarray:
        image = self._load_calibrated(meta.path, masters)
        if meta.registration_matrix is not None:
            from astrostack.registration.pipeline import _apply_affine

            image = _apply_affine(image, meta.registration_matrix)
        else:
            dx, dy = meta.registration_shift
            if dx or dy:
                from astrostack.gpu.registration_gpu import translate_image
                # translate_image handles both 2D (H,W) and 3D (H,W,C)
                image = translate_image(image, dx, dy)
        return image

    def _estimate_shift(
        self,
        ref: np.ndarray,
        mov: np.ndarray,
        use_gpu: bool,
    ) -> tuple[Tuple[float, float], Optional[np.ndarray]]:
        try:
            if self.config.registration_method in (
                RegistrationMethod.STAR_BASED,
                RegistrationMethod.AUTO,
            ):
                from astrostack.registration import register_images

                result = register_images(
                    ref,
                    mov,
                    method="star",
                    downscale_for_estimation=4,
                    return_matrix=True,
                )
                if (
                    self.config.registration_method in (
                        RegistrationMethod.STAR_BASED,
                        RegistrationMethod.AUTO,
                    )
                    and result.method != RegistrationMethod.STAR_BASED
                ):
                    raise ValueError(
                        "Star/RANSAC registration did not produce a reliable match"
                    )
                dx, dy = result.translation
                return (float(dx), float(dy)), result.transform_matrix
            from astrostack.registration.dft_correlation import compute_dft_shift

            result = compute_dft_shift(ref, mov, use_gpu=use_gpu)
            # Return the correction to apply (opposite of the measured shift)
            dx = -float(result.subpixel_dx)
            dy = -float(result.subpixel_dy)
            matrix = np.array(
                [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            return (dx, dy), matrix
        except Exception as exc:
            self.logger.warning("Registration failed: %s", exc)
            if self.config.registration_method in (
                RegistrationMethod.STAR_BASED,
                RegistrationMethod.AUTO,
            ):
                raise
            return (0.0, 0.0), None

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

        masters = self._make_masters(calibration_frames)
        metas: List[ImageMetadata] = []
        reference: Optional[np.ndarray] = None

        # Pass 1: load + quality + registration against the first valid frame
        for i, path in enumerate(input_files):
            report(f"Quality {i + 1}/{n}", 0.02 + 0.50 * (i / n))
            try:
                image_raw, cfa_pattern = _load_image_with_cfa(
                    path, self.config.cfa_pattern_override
                )
                # Debayer on GPU if available (10-20x faster than CPU)
                if cfa_pattern and use_gpu:
                    from astrostack.gpu.debayer_gpu import debayer_gpu
                    image = debayer_gpu(image_raw, cfa_pattern)
                else:
                    image = _debayer_if_needed(image_raw, cfa_pattern)
                if cfa_pattern:
                    logger.debug(f"{path.name}: Debayered {cfa_pattern} → RGB")
            except Exception as exc:
                self.logger.warning("Failed to load %s: %s", path, exc)
                metas.append(ImageMetadata(
                    path=path, quality_score=0.0, fwhm=0.0, snr=0.0,
                    saturation_level=0.0, background_level=0.0, star_count=0,
                    registration_shift=(0.0, 0.0), is_valid=False,
                    rejection_reason=str(exc),
                ))
                continue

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

            if reference is None:
                reference = image
                shift = (0.0, 0.0)
                matrix = None
            else:
                # For RGB, use green channel for registration (most sensitive)
                ref_gray = reference[..., 1] if reference.ndim == 3 else reference
                img_gray = image[..., 1] if image.ndim == 3 else image
                try:
                    shift, matrix = self._estimate_shift(ref_gray, img_gray, use_gpu)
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
            ))

        if reference is None:
            raise ValueError("No valid frames could be loaded")
        del reference

        selected, rejected = self._select_frames(metas)
        if not selected:
            raise ValueError(
                f"No frames passed quality threshold {self.config.quality_threshold}"
            )
        self.logger.info("Selected %d frames, rejected %d", len(selected), len(rejected))

        selected_metas = [metas[i] for i in selected]
        quality_list = [m.quality_score for m in selected_metas]
        warnings: List[str] = []

        stacked = self._run_stacking(selected_metas, quality_list, masters, report, warnings)

        # Color calibration for RGB stacks (Siril-style: background
        # neutralization + star white balance)
        if stacked.ndim == 3 and stacked.shape[2] == 3:
            report("Color calibration", 0.97)
            try:
                from astrostack.color_calib import color_calibrate

                cal = color_calibrate(stacked)
                stacked = cal.rgb
                self.logger.info(
                    "Color calibrated: bg=(%.1f, %.1f, %.1f), "
                    "gains=(%.3f, %.3f, %.3f), %d stars",
                    *cal.background_per_channel,
                    *cal.white_balance_gains,
                    cal.n_stars_used,
                )
            except Exception as exc:
                self.logger.warning("Color calibration failed: %s", exc)

        if output_path:
            report("Saving", 0.99)
            self._save_result(stacked, Path(output_path), metas, use_gpu)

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
    def _run_stacking(self, metas, quality, masters, report, warnings) -> np.ndarray:
        method = self.config.stacking_method
        n = len(metas)

        if self.config.use_drizzle:
            if n <= 12:
                report("Drizzle stacking", 0.6)
                return self._stack_in_memory(metas, quality, masters, drizzle=True)
            warnings.append(
                "Drizzle skipped: too many frames for in-memory drizzle; using sigma-clip"
            )

        if method == StackingMethod.MEDIAN:
            if n <= 12:
                report("Median stacking", 0.6)
                return self._stack_in_memory(metas, quality, masters, drizzle=False)
            return self._stack_median_large(metas, masters, report, warnings)

        return self._stack_streaming(metas, quality, method, masters, report)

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
        shape = first.shape

        stack = StreamingStack(
            shape,
            method=name,
            sigma=self.config.sigma_threshold,
            use_gpu=use_gpu,
        )
        stack.add(first, weight=weights[0])
        del first

        for i, meta in enumerate(metas[1:], start=1):
            report(f"Stacking (statistics) {i + 1}/{n}", 0.55 + 0.20 * (i / n))
            frame = self._load_warped(meta, masters)
            stack.add(frame, weight=weights[i])
            del frame

        stack.finalize_stats()

        if name == "sigma_clip":
            for i, meta in enumerate(metas):
                report(f"Stacking (clipping) {i + 1}/{n}", 0.75 + 0.23 * (i / n))
                frame = self._load_warped(meta, masters)
                stack.add_pass2(frame, weight=weights[i])
                del frame

        out = stack.result()
        stack.release()
        return out

    def _stack_in_memory(self, metas, quality, masters, drizzle: bool) -> np.ndarray:
        frames = [self._load_warped(meta, masters) for meta in metas]
        if drizzle:
            from astrostack.stacking.drizzle import drizzle

            offsets = [m.registration_shift for m in metas]
            result = drizzle(
                np.asarray(frames, dtype=np.float32),
                offsets,
                pixfrac=0.9,
                scale=self.config.drizzle_scale,
                weights=np.ones(len(frames), dtype=np.float32),
            )
            return result.drizzled_image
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
        first_frame = self._load_warped(metas[0], masters)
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
            for i, meta in enumerate(metas[1:], start=1):
                report(f"Median pass 1 {i + 1}/{n}", 0.55 + 0.20 * (i / n))
                cache[i] = self._load_warped(meta, masters)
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
    def _save_result(
        self,
        image: np.ndarray,
        output_path: Path,
        metadata: List[ImageMetadata],
        use_gpu: bool = False,
    ) -> None:
        valid_scores = [m.quality_score for m in metadata if m.is_valid]
        header = {
            "NSTACK": len([m for m in metadata if m.is_valid]),
            "REJECTED": len([m for m in metadata if not m.is_valid]),
            "STACKMTH": self.config.stacking_method.value,
            "REGMETH": self.config.registration_method.value,
            "QTHRESH": self.config.quality_threshold,
            "SIGTHR": self.config.sigma_threshold,
            "GPUUSED": use_gpu,
            "CFAOVR": self.config.cfa_pattern_override or "AUTO",
            "OUTTYPE": "FLOAT32",
        }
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
        config.registration_method = RegistrationMethod.DFT
        config.quality_threshold = 30.0
    elif mode == ProcessingMode.BEST:
        config.stacking_method = StackingMethod.SIGMA_CLIP
        config.registration_method = RegistrationMethod.STAR_BASED
        config.quality_threshold = 70.0
        config.use_drizzle = False

    pipeline = IntegratedPipeline(config)
    return pipeline.process(input_files, output_path)
