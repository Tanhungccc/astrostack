"""GPU-accelerated image quality assessment.

Reimplements the star-detection / quality-scoring pipeline of
astrostack.quality with CuPy, operating on batches of frames so the GPU is
kept busy. The heavy per-component scipy loops are replaced with vectorised
bincount reductions on the device.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

from . import get_cupy, gpu_available

logger = logging.getLogger(__name__)

BG_SIZE = 21
SIGMA = 2.0
THRESHOLD = 3.0
MIN_SEPARATION = 10

_coord_cache: Dict[Tuple[int, int], Tuple[object, object]] = {}


def _coords(cp, shape: Tuple[int, int]):
    h, w = shape
    key = (h, w)
    cached = _coord_cache.get(key)
    if cached is None:
        yy, xx = cp.meshgrid(
            cp.arange(h, dtype=cp.float32),
            cp.arange(w, dtype=cp.float32),
            indexing="ij",
        )
        cached = (yy, xx)
        _coord_cache[key] = cached
    return cached


def prepare_frame(data: np.ndarray, max_dim: int = 1200) -> Tuple[np.ndarray, float]:
    """Downsample + percentile-normalise a frame exactly like the CPU path."""
    import cv2

    image = np.asarray(data, dtype=np.float32)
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
    return image, background


def _refine_center(image: np.ndarray, x: float, y: float, win: int = 7, rounds: int = 2):
    """Intensity-weighted sub-pixel centroid polish inside a small window."""
    h, w = image.shape
    xi = int(round(x))
    yi = int(round(y))
    x0, x1 = max(0, xi - win), min(w, xi + win + 1)
    y0, y1 = max(0, yi - win), min(h, yi + win + 1)
    patch = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
    if patch.size < 9:
        return x, y
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy = x, y
    for _ in range(max(1, rounds)):
        bg = float(np.percentile(patch, 25))
        weights = np.clip(patch - bg, 0.0, None)
        total = weights.sum()
        if total <= 0:
            return cx, cy
        cx = float((weights * xx).sum() / total)
        cy = float((weights * yy).sum() / total)
    return cx, cy


def _score_from_stars(image_norm: np.ndarray, stars: List[Tuple[float, float, float, float]]):
    """Turn detected stars [(x, y, brightness, snr)] into a quality dict."""
    from astrostack.quality.fwhm import measure_fwhm_profile
    from astrostack.quality.quality_score import (
        compute_fwhm_score,
        compute_saturation_score,
        compute_snr_score,
        measure_saturation,
    )
    from astrostack.quality.star_detection import extract_star_image

    # Card 112: THE shared fwhm definition (the CPU path's adaptive
    # stamps + the saturation filter) — the GPU path used a fixed 32-px
    # stamp and measured 6 % narrower on the same stars.
    from astrostack.quality.quality_score import median_fwhm_from_positions

    fwhm = median_fwhm_from_positions(
        image_norm, [(s[0], s[1], s[2]) for s in stars]
    )

    snr_values = [s[3] for s in stars if s[3] is not None and s[3] > 0]
    snr = float(np.median(snr_values)) if snr_values else 0.0

    saturation = measure_saturation(image_norm, threshold=0.98)

    overall = 100.0 * (
        compute_fwhm_score(fwhm, 2.5)
        * compute_snr_score(snr, min_snr=10.0, max_snr=100.0)
        * compute_saturation_score(saturation, max_acceptable=0.01)
    )
    return {
        "score": float(overall),
        "fwhm": fwhm,
        "snr": snr,
        "saturation": float(saturation),
        "star_count": len(stars),
    }


def _detect_batch(cp, cnd, batch: np.ndarray, num_stars: int):
    """Detect stars in a batch of normalised frames (B, H, W)."""
    b = cp.asarray(batch, dtype=cp.float32)
    background = cnd.median_filter(b, size=(1, BG_SIZE, BG_SIZE))
    diff = b - background
    bg_std = cp.std(diff, axis=(1, 2))

    smooth = cnd.gaussian_filter(diff, sigma=(0.0, SIGMA, SIGMA))
    log = -cnd.laplace(smooth)

    n_frames, h, w = log.shape
    flat = log.reshape(n_frames, -1)
    med = cp.median(flat, axis=1)
    mad = cp.median(cp.abs(flat - med[:, None]), axis=1) / 0.6744897501960817
    # Flat fields (MAD == 0) would otherwise select noise speckle: fall back
    # to the per-frame std of the LoG response, like the CPU path.
    flat_std = cp.std(flat, axis=1)
    mad = cp.where(mad <= 0, flat_std, mad)
    threshold = med + THRESHOLD * mad

    yy, xx = _coords(cp, (h, w))
    yy_flat = yy.ravel()
    xx_flat = xx.ravel()

    results = []
    for i in range(n_frames):
        mad_i = float(mad[i])
        if not math.isfinite(mad_i) or mad_i <= 0:
            results.append([])
            continue
        detected = log[i] > float(threshold[i])
        labels, n_components = cnd.label(detected)
        n_components = int(n_components)
        if n_components == 0:
            results.append([])
            continue

        lab = labels.ravel().astype(cp.int64)
        weights = log[i].ravel()
        size = n_components + 1
        counts = cp.bincount(lab, minlength=size)[1:].astype(cp.float64)
        sum_w = cp.bincount(lab, weights=weights, minlength=size)[1:]
        sum_wx = cp.bincount(lab, weights=weights * xx_flat, minlength=size)[1:]
        sum_wy = cp.bincount(lab, weights=weights * yy_flat, minlength=size)[1:]
        safe_w = cp.where(sum_w == 0, 1.0, sum_w)
        com_x = cp.where(counts > 0, sum_wx / safe_w, -1.0)
        com_y = cp.where(counts > 0, sum_wy / safe_w, -1.0)

        xi = cp.clip(cp.rint(com_x), 0, w - 1).astype(cp.int64)
        yi = cp.clip(cp.rint(com_y), 0, h - 1).astype(cp.int64)
        brightness = b[i][yi, xi]
        bg_at = background[i][yi, xi]
        std_i = float(bg_std[i])
        if std_i > 0:
            snr = (brightness - bg_at) / std_i
        else:
            snr = cp.zeros_like(brightness)

        cx_np = cp.asnumpy(com_x)
        cy_np = cp.asnumpy(com_y)
        br_np = cp.asnumpy(brightness)
        snr_np = cp.asnumpy(snr)
        ok_np = cp.asnumpy((counts > 0) & (sum_w != 0))

        order = np.argsort(-br_np, kind="stable")
        accepted = []
        for idx in order:
            if not bool(ok_np[idx]):
                continue
            x = float(cx_np[idx])
            y = float(cy_np[idx])
            too_close = False
            for ax, ay, _ab, _as in accepted:
                if (x - ax) ** 2 + (y - ay) ** 2 < MIN_SEPARATION ** 2:
                    too_close = True
                    break
            if not too_close:
                accepted.append((x, y, float(br_np[idx]), float(snr_np[idx])))
                if len(accepted) >= num_stars:
                    break
        accepted = [
            (*_refine_center(batch[i], x, y), brightness, snr)
            for x, y, brightness, snr in accepted
        ]
        results.append(accepted)
    return results


def assess_images_gpu(
    images: Sequence[np.ndarray],
    max_dim: int = 1200,
    num_stars: int = 30,
    batch_size: int = 8,
) -> List[dict]:
    """Assess a list of raw frames on the GPU. Returns one dict per frame."""
    if not gpu_available():
        raise RuntimeError("GPU not available")
    import cupyx.scipy.ndimage as cnd

    cp = get_cupy()
    prepared = [prepare_frame(img, max_dim=max_dim) for img in images]
    results = []
    for image_norm, background in prepared:
        # Card 114: THE shared detection (quality.star_detection
        # .detect_stars_log, xp=cp — the doctrine's xp-compatible math
        # core, parity by construction; measured: 655 stars both paths,
        # top-30 positions bit-identical).  The old device-only
        # _detect_batch found different stars (12/30 overlap at 1 px) and
        # made the quality gate device-dependent (card 111).
        from astrostack.quality.star_detection import detect_stars_log

        stars = detect_stars_log(
            cp.asarray(image_norm, dtype=cp.float32),
            2.0, 3.0, 10, max_stars=None, xp=cp,
        )[:num_stars]
        tuples = [(s.x, s.y, s.brightness, s.snr or 0.0) for s in stars]
        # The refine step is card 113's pending A/B decision (the shared
        # Powell vs the shared cheap polish); the device path keeps its
        # polish here and the fwhm gap narrows to the refine alone.
        refined = []
        for x, y, b, s in tuples:
            rx, ry = _refine_center(image_norm, x, y)
            refined.append((rx, ry, b, s))
        q = _score_from_stars(image_norm, refined)
        q["background"] = background
        results.append(q)
    return results


def assess_image_gpu(image: np.ndarray, max_dim: int = 1200, num_stars: int = 30) -> dict:
    """Assess one raw frame on the GPU."""
    return assess_images_gpu([image], max_dim=max_dim, num_stars=num_stars)[0]


def _read_fits(path: Path) -> np.ndarray:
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


def iter_assess_files_gpu(
    paths: Sequence[Path],
    max_dim: int = 1200,
    num_stars: int = 30,
    batch_size: int = 8,
    prefetch: int = 3,
    progress_callback=None,
) -> Iterator[Tuple[int, Path, dict]]:
    """Assess FITS files on the GPU, overlapping disk I/O with compute.

    Yields (index, path, result) for every input; result contains an
    error key when the frame could not be processed.

    Groups files by shape before batching to handle mixed resolutions.
    """
    import cupyx.scipy.ndimage as cnd
    from collections import defaultdict

    cp = get_cupy()
    paths = [Path(p) for p in paths]
    total = len(paths)

    def _load(item):
        i, path = item
        return i, path, _read_fits(path)

    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as pool:
        futures = [pool.submit(_load, (i, p)) for i, p in enumerate(paths)]

        # Collect all loaded data first
        loaded = []
        for idx, future in enumerate(futures):
            try:
                item = future.result()
                loaded.append(item)
            except Exception as exc:
                path = paths[idx]
                yield idx, path, {"error": str(exc)}
                if progress_callback:
                    progress_callback(idx + 1, total, path.name)

        # Group by shape to allow batching
        by_shape = defaultdict(list)
        for i, p, d in loaded:
            by_shape[d.shape].append((i, p, d))

        # Process each shape group in batches
        for shape_group in by_shape.values():
            batch = []
            for i, p, d in shape_group:
                batch.append((i, p, d))

                if len(batch) >= batch_size:
                    # Process this batch
                    prepared = [(i, p, prepare_frame(d, max_dim=max_dim)) for i, p, d in batch]
                    arrays = np.stack([item[2][0] for item in prepared])
                    try:
                        stars_per = _detect_batch(cp, cnd, arrays, num_stars)
                    except Exception as exc:
                        logger.exception("GPU batch failed; emitting errors")
                        for i, p, _ in batch:
                            yield i, p, {"error": f"GPU error: {exc}"}
                            if progress_callback:
                                progress_callback(i + 1, total, p.name)
                        batch = []
                        continue

                    for (i, p, (image_norm, background)), stars in zip(prepared, stars_per):
                        try:
                            q = _score_from_stars(image_norm, stars)
                            q["background"] = background
                        except Exception as exc:
                            q = {"error": str(exc)}
                        yield i, p, q
                        if progress_callback:
                            progress_callback(i + 1, total, p.name)
                    batch = []

            # Process remaining items in this shape group
            if batch:
                prepared = [(i, p, prepare_frame(d, max_dim=max_dim)) for i, p, d in batch]
                arrays = np.stack([item[2][0] for item in prepared])
                try:
                    stars_per = _detect_batch(cp, cnd, arrays, num_stars)
                except Exception as exc:
                    logger.exception("GPU batch failed; emitting errors")
                    for i, p, _ in batch:
                        yield i, p, {"error": f"GPU error: {exc}"}
                        if progress_callback:
                            progress_callback(i + 1, total, p.name)
                    continue

                for (i, p, (image_norm, background)), stars in zip(prepared, stars_per):
                    try:
                        q = _score_from_stars(image_norm, stars)
                        q["background"] = background
                    except Exception as exc:
                        q = {"error": str(exc)}
                    yield i, p, q
                    if progress_callback:
                        progress_callback(i + 1, total, p.name)


__all__ = [
    "prepare_frame",
    "assess_images_gpu",
    "assess_image_gpu",
    "iter_assess_files_gpu",
]
