"""GPU (CuPy/cuFFT) translation registration and fast interpolation."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from . import get_cupy, gpu_available

logger = logging.getLogger(__name__)


def _to_float_image(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    return img.astype(np.float32, copy=False)


def _remove_background_plane(cp, img):
    """Exact least-squares plane removal via 3x3 normal equations."""
    z = cp.asarray(img, dtype=cp.float32)
    h, w = z.shape
    xs = cp.arange(w, dtype=cp.float64)
    ys = cp.arange(h, dtype=cp.float64)
    sx = float(xs.sum())
    sy = float(ys.sum())
    sxx = float((xs * xs).sum()) * h
    syy = float((ys * ys).sum()) * w
    sxy = sx * sy
    n = float(h * w)

    z64 = z.astype(cp.float64)
    col_sums = z64.sum(axis=0)
    row_sums = z64.sum(axis=1)
    szx = float(xs @ col_sums)
    szy = float(ys @ row_sums)
    sz = float(col_sums.sum())

    a = cp.asarray(
        [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], dtype=cp.float64
    )
    b = cp.asarray([szx, szy, sz], dtype=cp.float64)
    cx, cy, c0 = (float(v) for v in cp.asnumpy(cp.linalg.solve(a, b)))
    plane = cx * xs[None, :] + cy * ys[:, None] + c0
    return z - plane.astype(cp.float32)


def _window(cp, img):
    h, w = img.shape
    wy = cp.hanning(h).astype(cp.float32)[:, None]
    wx = cp.hanning(w).astype(cp.float32)[None, :]
    return img * wy * wx




def translate_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate an image by (dx, dy) pixels, applying the stacking correction.

Convention (Siril ``shift_methods.c`` backward resampling): the correction
``(dx, dy)`` moves content by ``+(dx, dy)`` — it is already the negated
measured shift (``_register_dft`` negates ``compute_dft_shift`` exactly
once).  OpenCV's ``warpAffine`` takes this matrix directly, so this helper
must not negate again (A1: the double negation moved every integrated
frame by 2x the offset).
"""
    import cv2

    img = np.asarray(img)
    h, w = img.shape[:2]
    # The correction moves content by +(dx, dy); warpAffine takes it directly.
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    if img.ndim == 2:
        return cv2.warpAffine(
            img.astype(np.float32, copy=False),
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpAffine(
        img.astype(np.float32, copy=False),
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def phase_translation_batch(
    reference: np.ndarray,
    moving: Sequence[np.ndarray],
) -> list[tuple[float, float, float]]:
    """Estimate translations for a bounded batch using cuFFT."""
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()
    from cupyx.scipy import ndimage as cp_ndimage

    def prepare(values):
        image = cp.asarray(values, dtype=cp.float32)
        finite = cp.isfinite(image)
        med = cp.nanmedian(cp.where(finite, image, cp.nan), axis=(-2, -1))
        image = cp.where(finite, image, med[..., None, None])
        smooth = cp_ndimage.gaussian_filter(image, sigma=(0, 3.0, 3.0))
        highpass = image - smooth
        # NO clipping — see cfa.estimate_translation: any clip of the
        # high-pass kills true shifts on Seestar drift (measured 0.5/99.5,
        # symmetric MAD, 99.999 upper). Phase-only is scale-invariant.
        highpass -= cp.mean(highpass, axis=(-2, -1), keepdims=True)
        return highpass

    reference_gpu = prepare(np.asarray(reference)[None, ...])[0]
    moving_gpu = prepare(np.stack(moving, axis=0))
    return _correlate_translations(cp, reference_gpu, moving_gpu)


def _to_grbg_batch(cp, values, pattern: str):
    """Batched device equivalent of :func:`convert_pattern_to_grbg`.

    ``values`` is a CuPy ``(B, H, W)`` CFA batch; the 2x2 tile reorder mirrors
    the CPU mapping exactly (RGGB=[2,0,3,1], BGGR=[1,3,0,2], GBRG=[0,2,1,3]).
    """
    pattern = str(pattern).upper()
    if pattern == "GRBG":
        return values
    batch, height, width = values.shape
    if height % 2 or width % 2:
        raise ValueError("CFA mosaic dimensions must be even")
    mapping = {"RGGB": (2, 0, 3, 1), "BGGR": (1, 3, 0, 2), "GBRG": (0, 2, 1, 3)}
    if pattern not in mapping:
        raise ValueError(f"Unknown Bayer pattern: {pattern}")
    tiles = values.reshape(
        batch, height // 2, 2, width // 2, 2
    ).transpose(0, 1, 3, 2, 4)
    flat = tiles.reshape(batch, height // 2, width // 2, 4)
    reordered = cp.stack(
        [flat[..., index] for index in mapping[pattern]], axis=-1
    )
    return (
        reordered.reshape(batch, height // 2, width // 2, 2, 2)
        .transpose(0, 1, 3, 2, 4)
        .reshape(batch, height, width)
    )


def registration_batch_size(shape: tuple[int, int], *, max_batch: int = 8) -> int:
    """VRAM-aware moving-frame batch size for the registration prepass.

    The device prep streams cosmetic correction one frame at a time; its
    8-neighbour stack, deviation intermediates and sort copies peak near
    ~34x one frame's float32 bytes while a frame is in flight.  Each queued
    frame additionally holds its upload and the small superpixel output
    (~3x).  The whole batch is kept under 60% of free VRAM (bounded by the
    CuPy pool cap) so the later fused tile batches and cuFFT work arrays
    still fit.
    """
    cp = get_cupy()
    frame_bytes = max(1, int(shape[0]) * int(shape[1]) * 4)
    try:
        free_bytes, _total = cp.cuda.runtime.memGetInfo()
        pool_limit = cp.get_default_memory_pool().get_limit() or free_bytes
        budget = min(free_bytes, pool_limit) * 0.6
    except Exception:
        return 1
    workspace = frame_bytes * 34
    per_frame = frame_bytes * 3
    if budget <= workspace:
        return 1
    return max(1, min(max_batch, int((budget - workspace) // per_frame)))


# Batcher odd-even merge sorting networks (19 / 5 comparators — verified
# valid over all permutations of 8 / 4 elements).  Expressed as
# (low-index, high-index) comparator pairs, applied as elementwise min/max
# over full image planes — this replaces the axis-0 sorts of
# ``cosmetic._cosmetic_gpu_batch_core`` (an (8, H*W) cupy sort costs ~120 ms
# per 8 MP frame; the network equivalent is elementwise and ~6x faster)
# while yielding the identical order statistics, so the repaired pixels are
# bit-identical to the CPU path.
_SORT8 = (
    (0, 1), (2, 3), (0, 2), (1, 3), (1, 2),
    (4, 5), (6, 7), (4, 6), (5, 7), (5, 6),
    (0, 4), (2, 6), (2, 4), (1, 5), (3, 7), (3, 5),
    (1, 2), (3, 4), (5, 6),
)
_SORT4 = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))


def _network_nanmedian(cp, arrays, network):
    """NaN-ignoring median of stacked planes via a fixed sorting network.

    ``arrays`` are same-shape device planes; NaN (and +/-inf) values are
    replaced by +inf so they sort to the end — exactly the sentinel scheme of
    ``cosmetic._nanmedian_axis0``.  Returns ``0.5 * (s[lo] + s[hi])`` gathered
    at the middle order statistics of the finite run, NaN where none remain.
    """
    work = [cp.where(cp.isfinite(a), a, cp.inf) for a in arrays]
    for i, j in network:
        low = cp.minimum(work[i], work[j])
        high = cp.maximum(work[i], work[j])
        work[i], work[j] = low, high
    count = cp.zeros(work[0].shape, dtype=cp.int32)
    for a in arrays:
        count += cp.isfinite(a).astype(cp.int32)
    lower = cp.maximum((count - 1) // 2, 0)
    upper = count // 2

    def gather(index):
        out = work[0]
        for k in range(1, len(work)):
            out = cp.where(index >= k, work[k], out)
        return out

    return cp.where(count > 0, 0.5 * (gather(lower) + gather(upper)), cp.nan)


def _cosmetic_mosaic_device(cp, mosaic, warm_fraction: float):
    """Device hot/warm cosmetic repair of one GRBG mosaic.

    Gate-for-gate mirror of ``cosmetic.cosmetic_correction`` (sigma fixed at
    8.0, hot/cold thresholds unused on the registration path) with the
    neighbour medians computed by sorting networks instead of axis-0 sorts —
    identical order statistics, identical suspect set, identical replacement
    values.  Returns the repaired ``(H, W)`` device float32 mosaic.
    """
    sigma = 8.0
    height, width = mosaic.shape
    finite = cp.isfinite(mosaic)
    centre = cp.where(finite, mosaic, cp.nan)

    padded = cp.pad(centre, 2, mode="constant", constant_values=cp.nan)
    neighbours = [
        padded[2 + dy : 2 + dy + height, 2 + dx : 2 + dx + width]
        for dy, dx in (
            (-2, -2), (-2, 0), (-2, 2),
            (0, -2), (0, 2),
            (2, -2), (2, 0), (2, 2),
        )
    ]
    same_median = _network_nanmedian(cp, neighbours, _SORT8)
    same_mad = _network_nanmedian(
        cp, [cp.abs(n - same_median) for n in neighbours], _SORT8
    )

    # Colour-class MAD floor (stride-2 subgrids), as in cosmetic_correction.
    grid = centre
    classes = cp.stack(
        [grid[0::2, 0::2], grid[0::2, 1::2], grid[1::2, 0::2], grid[1::2, 1::2]]
    ).reshape(4, -1)
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis

    class_median = _gpu_nanmedian_lastaxis(classes)
    class_mad = _gpu_nanmedian_lastaxis(
        cp.abs(classes - class_median[:, None])
    ) * 1.4826
    class_mads = cp.nan_to_num(class_mad, nan=cp.float32(0.0))
    row_grid = cp.arange(height)[:, None] % 2
    col_grid = cp.arange(width)[None, :] % 2
    class_floor = class_mads[row_grid * 2 + col_grid]

    same_mad = cp.where(cp.isfinite(same_mad), same_mad * 1.4826, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)

    cross = [
        padded[1 : 1 + height, 2 : 2 + width],
        padded[3 : 3 + height, 2 : 2 + width],
        padded[2 : 2 + height, 1 : 1 + width],
        padded[2 : 2 + height, 3 : 3 + width],
    ]
    cross_median = _network_nanmedian(cp, cross, _SORT4)

    scale = cp.maximum(same_mad, cp.float32(1e-6))
    maxes = [cp.where(cp.isfinite(n), n, -cp.inf) for n in neighbours]
    same_max = maxes[0]
    for n in maxes[1:]:
        same_max = cp.maximum(same_max, n)

    suspect = (
        finite
        & cp.isfinite(same_median)
        & cp.isfinite(cross_median)
        & (cp.abs(centre - same_median) > sigma * scale)
        & (cp.abs(centre - cross_median) > sigma * scale)
        & (centre > same_median)
        & (centre > cross_median)
        & (centre > same_max)
    )
    if warm_fraction > 0:
        hot_level = same_median + sigma * scale
        warm_level = same_median + warm_fraction * cp.maximum(
            hot_level - same_median, cp.float32(0.0)
        )
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (centre > warm_level)
            & (centre > cross_median + scale)
        )
        suspect = suspect | warm

    return cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, centre),
        centre,
    ).astype(cp.float32, copy=False)


def prepare_registration_luminance(
    mosaics: Sequence[np.ndarray],
    *,
    patterns: Sequence[str],
    saturation_limits: Sequence[float | None] | None = None,
    warm_fraction: float = 0.0,
) -> np.ndarray:
    """Prepare raw CFA mosaics for phase registration, entirely on the GPU.

    Device equivalent of the CPU per-frame registration read
    (``convert_pattern_to_grbg`` -> ``cosmetic_correction(sigma=8)`` ->
    ``grbg_green_superpixels``): one host->device upload of the whole batch,
    then per-frame pattern conversion, fused hot/warm cosmetic repair
    (sigma 8 — the same filter and ordering the CPU path applies before
    registration, see :func:`_cosmetic_mosaic_device`) and green-superpixel
    averaging with the optional saturation validity mask.
    ``fused_grbg_batch`` cannot be reused here because its debayer is fused
    with the registration remap; this is the minimal luminance path instead.

    Only the result is downloaded: a host ``(B, H/2, W/2)`` float32 stack —
    the quarter-sample green-superpixel luminance the CPU phase correlation
    runs on — ready for :func:`phase_translation_batch`.  Values match the
    CPU prep to float rounding (different reduction order on device).
    """
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()

    frames = [np.asarray(mosaic, dtype=np.float32) for mosaic in mosaics]
    if len(patterns) != len(frames):
        raise ValueError("patterns must align with mosaics")
    if saturation_limits is None:
        limits: list[float | None] = [None] * len(frames)
    else:
        limits = list(saturation_limits)
        if len(limits) != len(frames):
            raise ValueError("saturation_limits must align with mosaics")
    if not frames:
        raise ValueError("prepare_registration_luminance needs at least one mosaic")

    height, width = frames[0].shape
    batch = cp.asarray(np.stack(frames, axis=0), dtype=cp.float32)
    luminance = cp.empty((len(frames), height // 2, width // 2), dtype=cp.float32)
    for index in range(len(frames)):
        mosaic = _to_grbg_batch(cp, batch[index : index + 1], patterns[index])[0]
        green = _cosmetic_mosaic_device(cp, mosaic, warm_fraction)
        limit = limits[index]
        if limit is None:
            luminance[index] = (green[0::2, 0::2] + green[1::2, 1::2]) * 0.5
        else:
            valid = cp.isfinite(green) & (green < cp.float32(limit))
            green_a = green[0::2, 0::2]
            green_b = green[1::2, 1::2]
            valid_a = valid[0::2, 0::2] & cp.isfinite(green_a)
            valid_b = valid[1::2, 1::2] & cp.isfinite(green_b)
            count = valid_a.astype(cp.float32) + valid_b
            total = cp.where(valid_a, green_a, 0) + cp.where(valid_b, green_b, 0)
            luminance[index] = cp.where(
                count > 0, total / cp.maximum(count, 1.0), cp.nan
            )
        del mosaic, green
    del batch
    cp.get_default_memory_pool().free_all_blocks()
    return cp.asnumpy(luminance)


def _correlate_translations(cp, reference_gpu, moving_gpu):
    """Batched phase correlation of prepared luminance (device arrays in).

    ``reference_gpu`` is ``(H, W)`` and ``moving_gpu`` is ``(B, H, W)``; both
    are already high-pass filtered on the device.  Returns one
    ``(dx, dy, response)`` tuple per moving frame (the GPU twin of the CPU
    ``_phase_shift``: same response gate, parabolic instead of DFT-upsampled
    peak refinement).
    """
    reference_fft = cp.fft.rfft2(reference_gpu)
    moving_fft = cp.fft.rfft2(moving_gpu, axes=(-2, -1))
    spectra = cp.conj(reference_fft)[None, ...] * moving_fft
    magnitude = cp.abs(spectra)
    spectra = cp.where(magnitude > 0, spectra / cp.maximum(magnitude, 1e-12), 0)
    surfaces = cp.fft.irfft2(spectra, s=reference_gpu.shape, axes=(-2, -1))
    batch, height, width = surfaces.shape
    flat = surfaces.reshape(batch, -1)
    indices = cp.argmax(flat, axis=1)
    peaks = cp.take_along_axis(flat, indices[:, None], axis=1)[:, 0]
    means = cp.mean(flat, axis=1)
    spreads = cp.std(flat, axis=1)
    rows = indices // width
    columns = indices % width
    values = cp.asnumpy(
        cp.stack((rows, columns, peaks, means, spreads), axis=1)
    )
    result = []
    for index, (row, column, peak, mean, spread) in enumerate(values):
        x = int(column) % width
        y = int(row) % height
        left = float(surfaces[index, y, (x - 1) % width].item())
        centre = float(surfaces[index, y, x].item())
        right = float(surfaces[index, y, (x + 1) % width].item())
        up = float(surfaces[index, (y - 1) % height, x].item())
        down = float(surfaces[index, (y + 1) % height, x].item())
        # Guard the parabolic refinement against non-finite neighbours (the
        # CPU _phase_shift path raises in this case).  Fall back to the integer
        # peak when the refinement denominator is zero or non-finite.
        denom_x = left - 2.0 * centre + right
        denom_y = up - 2.0 * centre + down
        if not np.isfinite((left, centre, right, up, down, denom_x, denom_y)).all():
            dx = float(x)
            dy = float(y)
        else:
            dx = (x + 0.5 * (left - right) / denom_x) if denom_x != 0 else float(x)
            dy = (y + 0.5 * (up - down) / denom_y) if denom_y != 0 else float(y)
        dx = (dx + width / 2) % width - width / 2
        dy = (dy + height / 2) % height - height / 2
        if not np.isfinite((dx, dy)).all():
            dx = 0.0
            dy = 0.0
        # Response mirrors the CPU gate: a non-finite or non-positive peak
        # gives zero confidence instead of NaN.
        try:
            response = float((peak - mean) / max(float(spread), 1e-12))
        except (TypeError, ValueError, ZeroDivisionError):
            response = 0.0
        if not np.isfinite(response) or response <= 0:
            response = 0.0
        result.append((float(dx), float(dy), response))
    return result


__all__ = [
    "translate_image",
    "phase_translation_batch",
    "prepare_registration_luminance",
    "registration_batch_size",
]
