"""GPU (CuPy/cuFFT) translation registration and fast interpolation."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from astrostack.cfa import _parabolic_offset, _resample_1d
from astrostack.errors import StackError
from astrostack.gpu.select_kernels import (
    argmax_lastaxis_device,
    median_lastaxis_device,
    sum_and_sq_lastaxis_device,
    sum_lastaxis_device,
)
from astrostack.registration.phase import PC_HANN_MIN_SIDE_PX
from . import get_cupy, gpu_available

# CAP-EXCEED(file>800): batched GPU twins of the CPU registration/prep path
# (cosmetic networks, luminance prep, hierarchical correlate + PC ratio) —
# the batch kernels share device buffers and the sorting-network constants;
# splitting them would break the VRAM-bounded workspace contract.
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
    """Separable 2-D Hann window, broadcast over any leading batch axes."""
    h, w = img.shape[-2:]
    wy = cp.hanning(h).astype(cp.float32)[:, None]
    wx = cp.hanning(w).astype(cp.float32)[None, :]
    return img * (wy * wx)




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


def _prepare_phase_images(cp, values):
    """Device prep shared by the GPU registration entry points.

    NaN/Inf -> per-frame nanmedian fill, sigma=3 Gaussian high-pass,
    zero-mean (the exact CPU ``prepare_phase_image`` recipe minus TELEA
    inpaint — the GPU twin fills with the nanmedian; parity impact measured
    <= 0.0001 px).  NO clipping — see cfa.estimate_translation: any clip of
    the high-pass kills true shifts on Seestar drift (measured 0.5/99.5,
    symmetric MAD, 99.999 upper).  Phase-only is scale-invariant.
    """
    from cupyx.scipy import ndimage as cp_ndimage

    image = cp.asarray(values, dtype=cp.float32)
    if image.ndim == 2:
        image = image[None, ...]
    finite = cp.isfinite(image)
    # P6: per-frame NaN fill median via radix select instead of
    # ``cp.nanmedian`` — the reduce sorts internally, and CuPy's sort is
    # CUB-backed: 3.4 s of device-code build on the first call of every
    # process.  ``nan_only=True`` keeps +-Inf as real values, exactly the
    # nanmedian semantics this replaces (parity: test_select_parity.py).
    med = median_lastaxis_device(
        cp, image.reshape(int(image.shape[0]), -1), nan_only=True
    )
    image = cp.where(finite, image, med[..., None, None])
    smooth = cp_ndimage.gaussian_filter(image, sigma=(0, 3.0, 3.0))
    highpass = image - smooth
    # P7: zero-mean via our own row-sum instead of ``cp.mean`` — the first
    # full reduction in a process goes through CUB and cost 2.2 s here.
    mean = sum_lastaxis_device(
        cp, highpass.reshape(int(highpass.shape[0]), -1)
    ) / float(highpass.shape[-2] * highpass.shape[-1])
    highpass -= mean.astype(cp.float32)[:, None, None]
    return highpass


def _prepare_registration_batch(cp, reference: np.ndarray, moving: Sequence[np.ndarray]):
    """Prepared reference plane + moving batch (see ``_prepare_phase_images``)."""
    return _prepare_phase_images(cp, np.asarray(reference)[None, ...])[0], \
        _prepare_phase_images(cp, np.stack(moving, axis=0))


def _apply_hann_window(cp, reference_gpu, moving_gpu):
    """Apply the separable 2-D Hann window when the frames are large enough.

    Card 41 A.4 guard: the taper is skipped when ``min(H, W) < 512``
    (card 28 §7.5 — it eats the ±60 px overlap on small frames).
    """
    if min(reference_gpu.shape[-2:]) < PC_HANN_MIN_SIDE_PX:
        return reference_gpu, moving_gpu
    return _window(cp, reference_gpu), _window(cp, moving_gpu)


def phase_translation_batch(
    reference: np.ndarray,
    moving: Sequence[np.ndarray],
    *,
    hann: bool = False,
    prepared_reference=None,
) -> list[tuple[float, float, float]]:
    """Estimate translations for a bounded batch using cuFFT.

    Runs the hierarchical two-stage scheme (coarse 1/4-scale guidance +
    full-res windowed peak with DFT-upsampled refinement) — the GPU twin of
    ``cfa.estimate_translation_hierarchical`` — with per-frame fallback to
    the legacy single-scale parabolic refinement on degenerate coarse stages.

    ``hann=True`` applies the separable 2-D Hann window (card 41 A.4) to the
    prepared images before the FFTs; default OFF — the out-of-core GPU path
    keeps its current behavior in PR2 until card 41 C4 decides the back-port
    (measured parity was achieved Hann-OFF).  Like the CPU estimator, the
    window is skipped when ``min(H, W) < 512`` (card 28 §7.5).
    """
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()
    _raise_pool_cap_if_small(
        cp,
        int(reference.shape[0]) * int(reference.shape[1]) * 4,
        len(moving) + 1,
    )
    if hann:
        raise StackError(
            "hann window with a prepared phase reference is unsupported"
        )
    if prepared_reference is None:
        reference_gpu, moving_gpu = _prepare_registration_batch(
            cp, reference, moving
        )
        reference_spectra = None
    else:
        reference_gpu, reference_spectra = prepared_reference
        moving_gpu = _prepare_phase_images(cp, np.stack(moving, axis=0))
    return _correlate_translations_hierarchical(
        cp,
        reference_gpu,
        moving_gpu,
        reference_spectra=reference_spectra,
    )


def phase_translation_batch_device(
    moving_gpu,
    *,
    prepared_reference,
) -> list[tuple[float, float, float]]:
    """Device-input twin of :func:`phase_translation_batch`.

    Identical arithmetic, but the moving batch never leaves the device: the
    host path costs one D2H copy of ``B*H*W*4`` bytes plus the matching
    ``np.stack`` and H2D upload per batch, and a 4-frame 4K batch is 133 MB
    each way.  ``prepared_reference`` is mandatory (build it once with
    :func:`prepare_phase_reference`); the hann window stays unsupported on
    the prepared-reference path exactly as in the host entry point.
    """
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()
    if prepared_reference is None:
        raise StackError("device phase batch requires a prepared reference")
    reference_gpu, reference_spectra = prepared_reference
    _raise_pool_cap_if_small(
        cp,
        int(moving_gpu.shape[-2]) * int(moving_gpu.shape[-1]) * 4,
        int(moving_gpu.shape[0]) + 1,
    )
    prepared = _prepare_phase_images(cp, moving_gpu)
    return _correlate_translations_hierarchical(
        cp,
        reference_gpu,
        prepared,
        reference_spectra=reference_spectra,
    )


def prepare_phase_reference(cp, reference):
    """Prepare the fixed phase reference once for a multi-batch registration.

    Returns ``(prepared_reference, spectra)`` to feed back through
    :func:`phase_translation_batch` (``prepared_reference=``) so the Gaussian
    high-pass, the zero-mean and both reference FFTs are paid once instead of
    once per batch.  Numbers are identical to the per-call path.  ``hann``
    callers must build their own reference (the window is applied after this
    preparation).
    """
    from cupyx.scipy import ndimage as cp_ndimage

    image = cp.asarray(reference, dtype=cp.float32)
    if image.ndim == 3:
        image = image[0]
    finite = cp.isfinite(image)
    # P6: radix select, same nanmedian contract (see _prepare_phase_images).
    med = median_lastaxis_device(
        cp, image.reshape(1, -1), nan_only=True
    )[0]
    image = cp.where(finite, image, med)
    smooth = cp_ndimage.gaussian_filter(image, sigma=3.0)
    highpass = image - smooth
    # P7: same CUB-free zero-mean as _prepare_phase_images.
    highpass -= cp.float32(
        float(cp.asnumpy(sum_lastaxis_device(cp, highpass.reshape(1, -1)))[0])
        / float(highpass.size)
    )
    spectra = _reference_spectra(cp, highpass)
    return highpass, spectra


def pc_translation_batch(
    reference: np.ndarray,
    moving: Sequence[np.ndarray],
    *,
    hann: bool = False,
) -> list[tuple[float, float, float, float]]:
    """In-memory PC-path batch: GPU twin of the ladder's rung 4.

    Same hierarchical scheme as :func:`phase_translation_batch` plus the
    peak/secondary ratio computed ON-DEVICE from the retained surfaces batch
    (card 41 A.3/A.8 — one masked reduction per frame, no full-surface
    download).  Returns one ``(dx, dy, response_z, peak_ratio)`` record per
    moving frame.  Gate enforcement (``ratio >= peak_ratio_min`` AND
    ``response_z > 0``, typed ``PCRegistrationError``) stays with the caller
    — ``registration.pipeline._register_phase`` applies it identically on
    the CPU and GPU routes.  ``hann`` follows the same default-OFF + <512 px
    guard contract as :func:`phase_translation_batch`.
    """
    if not gpu_available():
        raise RuntimeError("GPU not available")
    cp = get_cupy()
    _raise_pool_cap_if_small(
        cp,
        int(reference.shape[0]) * int(reference.shape[1]) * 4,
        len(moving) + 1,
    )
    reference_gpu, moving_gpu = _prepare_registration_batch(cp, reference, moving)
    if hann:
        reference_gpu, moving_gpu = _apply_hann_window(cp, reference_gpu, moving_gpu)
    return _correlate_translations_hierarchical(
        cp, reference_gpu, moving_gpu, want_ratios=True
    )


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


def _raise_pool_cap_if_small(cp, frame_bytes: int, n_frames: int) -> None:
    """Lift the CuPy pool cap when the import-time default would starve the
    batched prep (the ~512 MiB default cap makes the GPU fast path OOM and
    silently fall back to CPU).  Never shrinks a caller-set larger cap.
    """
    try:
        pool = cp.get_default_memory_pool()
        free_bytes, _total = cp.cuda.runtime.memGetInfo()
        needed = frame_bytes * 34 * max(1, min(n_frames, 4)) + 512 * 1024**2
        cap = min(int(free_bytes * 0.9), max(needed, 3 * 1024**3))
        if (pool.get_limit() or 0) < cap:
            pool.set_limit(size=cap)
    except Exception:
        pass


def _prep_chunk_size(cp, shape: tuple[int, int]) -> int:
    """Frames processed per cosmetic batch: bounded by ~40% of free VRAM.

    Since S3 P4 the cosmetic repair is one NVRTC kernel per frame
    (``gpu.cosmetic_kernels``): peak is the source batch plus the output
    batch plus the class-MAD reduction slices (~4 frame buffers), not the
    ~34x of the retired sort-network twin, so the chunk can be larger.
    Clamped to [1, 8] to keep the per-launch grid sane.
    """
    try:
        frame_bytes = max(1, int(shape[0]) * int(shape[1]) * 4)
        free_bytes, _total = cp.cuda.runtime.memGetInfo()
        pool_limit = cp.get_default_memory_pool().get_limit() or free_bytes
        budget = min(free_bytes, pool_limit) * 0.40
        workspace = frame_bytes * 4
        if budget <= workspace:
            return 1
        return max(1, min(8, int(budget // workspace)))
    except Exception:
        return 1


def _cosmetic_class_mads(cp, mosaics):
    """``(B, 4)`` colour-class MAD floors for a ``(B, H, W)`` mosaic batch.

    Shared by the reference twin and the fused kernel.  ``classes`` stacks
    the four parity slices class-major over frames, so row ``c * batch + f``
    is (class c, frame f) and the result must be read back with
    ``reshape(4, batch).T`` (card 42 reshape fix).
    """
    from astrostack.cosmetic import _gpu_nanmedian_lastaxis

    batch = mosaics.shape[0]
    centre = cp.where(cp.isfinite(mosaics), mosaics, cp.nan)
    classes = cp.stack(
        [
            centre[:, 0::2, 0::2],
            centre[:, 0::2, 1::2],
            centre[:, 1::2, 0::2],
            centre[:, 1::2, 1::2],
        ]
    ).reshape(4 * batch, -1)
    class_median = _gpu_nanmedian_lastaxis(classes)
    class_mad = _gpu_nanmedian_lastaxis(
        cp.abs(classes - class_median[:, None])
    ) * 1.4826
    return cp.nan_to_num(class_mad.reshape(4, batch).T, nan=cp.float32(0.0))


def _cosmetic_mosaic_batch_device(
    cp, mosaics, warm_fraction: float, class_mads=None
):
    """Device hot/warm cosmetic repair of a ``(B, H, W)`` GRBG mosaic batch.

    S3 P4 fast path: one NVRTC launch
    (:func:`astrostack.gpu.cosmetic_kernels.cosmetic_mosaic_batch_device_fast`)
    reproduces the reference twin's recipe bit-exactly — same sorting-network
    order statistics, same colour-class MAD floors.  Measured on 4 x 4K
    frames: 0.442 s -> 0.002 s (190x) with 0 differing pixels, because the
    twin is a chain of ~30 full-frame temporaries and this is one pass.
    ``_cosmetic_mosaic_batch_device_reference`` stays as the oracle pinned
    by ``tests/test_cosmetic_kernel_parity.py``.  A kernel build failure
    raises ``StackError`` (doctrine: no silent fallback).

    Card 89: ``class_mads`` — per-frame colour-class floors ``(B, 2, 2)`` —
    are supplied by the caller when it holds whole-frame statistics (the
    window-local computation made the thresholds tile-geometry dependent);
    ``None`` keeps the window-local fallback.
    """
    from astrostack.gpu.cosmetic_kernels import (
        cosmetic_mosaic_batch_device_fast,
    )

    if class_mads is not None:
        floors = cp.nan_to_num(
            cp.asarray(class_mads, dtype=cp.float32), nan=0.0)
    else:
        floors = _cosmetic_class_mads(cp, mosaics)
    return cosmetic_mosaic_batch_device_fast(cp, mosaics, warm_fraction, floors)


def _cosmetic_mosaic_batch_device_reference(cp, mosaics, warm_fraction: float):
    """Reference (pre-P4) twin of the cosmetic recipe; parity oracle only.

    Vectorised twin of the per-frame cosmetic recipe (``cosmetic.
    cosmetic_correction`` sigma fixed at 8.0, hot/cold thresholds unused on
    the registration path): every operation is elementwise over the leading
    batch axis with the same sorting-network order statistics, so each
    repaired frame is bit-identical to the per-frame path and to the host
    twin — including the per-frame colour-class MAD floors, whose stacked
    ``(4, batch)`` layout is read back class-major/frame-minor (card 42
    reshape fix; batch-repartition invariant per frame).  Returns the
    repaired ``(B, H, W)`` device float32 batch.  Production calls go
    through :func:`_cosmetic_mosaic_batch_device` (fused kernel).
    """
    sigma = 8.0
    batch, height, width = mosaics.shape
    finite = cp.isfinite(mosaics)
    centre = cp.where(finite, mosaics, cp.nan)

    padded = cp.pad(
        centre,
        ((0, 0), (2, 2), (2, 2)),
        mode="constant",
        constant_values=cp.nan,
    )
    neighbours = [
        padded[:, 2 + dy : 2 + dy + height, 2 + dx : 2 + dx + width]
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
    # Shared helper keeps the batch-repartition contract in one place: each
    # frame keeps its OWN class floors (card 42).
    class_mads = _cosmetic_class_mads(cp, mosaics)
    row_grid = cp.arange(height)[:, None] % 2
    col_grid = cp.arange(width)[None, :] % 2
    class_floor = class_mads[:, row_grid * 2 + col_grid]

    same_mad = cp.where(cp.isfinite(same_mad), same_mad * 1.4826, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)

    cross = [
        padded[:, 1 : 1 + height, 2 : 2 + width],
        padded[:, 3 : 3 + height, 2 : 2 + width],
        padded[:, 2 : 2 + height, 1 : 1 + width],
        padded[:, 2 : 2 + height, 3 : 3 + width],
    ]
    cross_median = _network_nanmedian(cp, cross, _SORT4)

    scale = cp.maximum(same_mad, cp.float32(1e-6))
    maxes = [cp.where(cp.isfinite(n), n, -cp.inf) for n in neighbours]
    same_max = maxes[0]
    for n in maxes[1:]:
        same_max = cp.maximum(same_max, n)

    # card 53 / AP-23 guards, injected from astrostack.cosmetic so the oracle,
    # the kernel, the host twin and the batch twin cannot drift apart.
    from astrostack.cosmetic import SPIKE_ISOLATION_RATIO, WARM_MIN_EXCESS_SIGMA

    spike_rho = (centre - cross_median) / cp.maximum(
        centre - same_median, cp.float32(1e-6)
    )
    spike_like = cp.isfinite(spike_rho) & (spike_rho >= SPIKE_ISOLATION_RATIO)

    suspect = (
        finite
        & cp.isfinite(same_median)
        & cp.isfinite(cross_median)
        & (cp.abs(centre - same_median) > sigma * scale)
        & (cp.abs(centre - cross_median) > sigma * scale)
        & (centre > same_median)
        & (centre > cross_median)
        & (centre > same_max)
        & spike_like
    )
    if warm_fraction > 0:
        level = max(warm_fraction * sigma, WARM_MIN_EXCESS_SIGMA)
        warm_level = same_median + level * scale
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (centre > warm_level)
            & (centre > cross_median + scale)
            & spike_like
        )
        suspect = suspect | warm

    return cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, centre),
        centre,
    ).astype(cp.float32, copy=False)


def _green_superpixels_batch(cp, green, limits):
    """Green-superpixel luminance of a ``(B, H, W)`` repaired GRBG batch.

    ``limits`` is a ``(B,)`` float32 host array of saturation limits (inf
    where none) used with the exact per-frame CPU mask semantics; returns the
    ``(B, H/2, W/2)`` device luminance.
    """
    valid = cp.isfinite(green) & (green < cp.asarray(limits, dtype=cp.float32)[:, None, None])
    green_a = green[:, 0::2, 0::2]
    green_b = green[:, 1::2, 1::2]
    valid_a = valid[:, 0::2, 0::2] & cp.isfinite(green_a)
    valid_b = valid[:, 1::2, 1::2] & cp.isfinite(green_b)
    count = valid_a.astype(cp.float32) + valid_b
    total = cp.where(valid_a, green_a, 0) + cp.where(valid_b, green_b, 0)
    return cp.where(count > 0, total / cp.maximum(count, 1.0), cp.nan)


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
    then pattern conversion, fused hot/warm cosmetic repair
    (sigma 8 — the same filter and ordering the CPU path applies before
    registration, see :func:`_cosmetic_mosaic_batch_device`) and
    green-superpixel averaging with the optional saturation validity mask.
    Uniform-pattern batches process the cosmetic stage in VRAM-bounded
    chunks (bit-identical per frame); mixed patterns fall back to the
    per-frame path.
    The fused debayer+warp batch cannot be reused here because its debayer
    is fused with the registration remap; this is the minimal luminance path
    instead.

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
    n_frames = len(frames)
    _raise_pool_cap_if_small(cp, height * width * 4, n_frames)

    limits_any = any(limit is not None for limit in limits)
    limit_array = np.asarray(
        [float(limit) if limit is not None else np.inf for limit in limits],
        dtype=np.float32,
    )

    batch = cp.asarray(np.stack(frames, axis=0), dtype=cp.float32)
    luminance = cp.empty((n_frames, height // 2, width // 2), dtype=cp.float32)

    single_pattern = len(set(patterns)) == 1
    if single_pattern:
        # Uniform CFA pattern: batched cosmetic in VRAM-bounded chunks (the
        # per-frame loop dominated the prep; elementwise kernels run far more
        # efficiently on (k, H, W) planes).  Bit-identical per frame to the
        # per-frame path (same sorting networks, same order statistics).
        chunk = max(1, min(_prep_chunk_size(cp, (height, width)), n_frames))
        pattern = patterns[0]
        for start in range(0, n_frames, chunk):
            stop = min(start + chunk, n_frames)
            grbg = _to_grbg_batch(cp, batch[start:stop], pattern)
            green = _cosmetic_mosaic_batch_device(cp, grbg, warm_fraction)
            if limits_any:
                luminance[start:stop] = _green_superpixels_batch(
                    cp, green, limit_array[start:stop]
                )
            else:
                luminance[start:stop] = (
                    green[:, 0::2, 0::2] + green[:, 1::2, 1::2]
                ) * 0.5
            del grbg, green
    else:
        # Mixed CFA patterns: batched conversion requires a uniform pattern,
        # so fall back to the per-frame path (bit-identical to before).
        for index in range(n_frames):
            grbg = _to_grbg_batch(cp, batch[index : index + 1], patterns[index])[0]
            green = _cosmetic_mosaic_batch_device(
                cp, grbg[None, ...], warm_fraction
            )[0]
            limit = limits[index]
            if limit is None:
                luminance[index] = (
                    green[0::2, 0::2] + green[1::2, 1::2]
                ) * 0.5
            else:
                valid = cp.isfinite(green) & (green < cp.float32(limit))
                green_a = green[0::2, 0::2]
                green_b = green[1::2, 1::2]
                valid_a = valid[0::2, 0::2] & cp.isfinite(green_a)
                valid_b = valid[1::2, 1::2] & cp.isfinite(green_b)
                count = valid_a.astype(cp.float32) + valid_b
                total = cp.where(valid_a, green_a, 0) + cp.where(
                    valid_b, green_b, 0
                )
                luminance[index] = cp.where(
                    count > 0, total / cp.maximum(count, 1.0), cp.nan
                )
            del grbg, green
    del batch
    cp.get_default_memory_pool().free_all_blocks()
    return cp.asnumpy(luminance)


def _area_downsample(cp, arr, factor: int):
    """Area-average downsample of ``(..., H, W)`` by an integer ``factor``.

    For shapes divisible by ``factor`` this is exactly ``cv2.resize(INTER_AREA)``
    (a per-block mean); otherwise the trailing partial row/column is dropped
    (the CPU hierarchical stage uses ``cv2.resize`` to ``H // factor``, so the
    usable block is identical).  Mirrors the coarse stage of
    ``cfa.estimate_translation_hierarchical``.
    """
    h = arr.shape[-2] // factor * factor
    w = arr.shape[-1] // factor * factor
    block = arr[..., :h, :w]
    return block.reshape(
        block.shape[:-2] + (h // factor, factor, w // factor, factor)
    ).mean(axis=(-3, -1))


def _parabolic_refine(cp, surfaces, index, x: int, y: int, width: int, height: int):
    """Legacy single-scale parabolic peak refinement (the pre-phase-5 path).

    Returns ``(dx, dy)`` for frame ``index`` at the integer peak ``(x, y)``,
    guarded against non-finite neighbours (falls back to the integer peak).
    """
    left = float(surfaces[index, y, (x - 1) % width].item())
    centre = float(surfaces[index, y, x].item())
    right = float(surfaces[index, y, (x + 1) % width].item())
    up = float(surfaces[index, (y - 1) % height, x].item())
    down = float(surfaces[index, (y + 1) % height, x].item())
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
    return dx, dy


def _refine_peak_dft(row, column, integer_dx: int, integer_dy: int, *, order: int):
    """DFT-upsampled 1-D refinement on host roll/column profiles.

    Mirrors ``cfa._refine_peak`` (same offsets, same parabola polish) so the
    GPU hierarchical path agrees with the CPU estimator to float rounding of
    the downloaded correlation profiles.
    """
    offsets = np.arange(-1.0, 1.0 + 1e-9, 1.0 / order)
    row_fine = _resample_1d(row, offsets)
    column_fine = _resample_1d(column, offsets)
    row_peak = int(np.argmax(row_fine))
    column_peak = int(np.argmax(column_fine))

    def parabola_fine(profile, peak):
        # Guard the window edges (peak at offset +/-1): fall back to the
        # fine-grid position itself.  The CPU reference shares the same
        # parabola helper and would hard-crash in that case; we degrade to
        # the neighbouring estimate instead of failing the whole batch.
        samples = profile[max(0, peak - 1) : peak + 2]
        if len(samples) < 3:
            return 0.0
        return _parabolic_offset(samples)

    sub_x = parabola_fine(row_fine, row_peak) / order
    sub_y = parabola_fine(column_fine, column_peak) / order
    return (
        integer_dx + offsets[row_peak] + sub_x,
        integer_dy + offsets[column_peak] + sub_y,
    )


def _peak_secondary_ratio_batch(
    cp,
    surfaces,
    rows,
    cols,
    radius: int = 2,
    peaks=None,
):
    """Peak/secondary ratio per frame, computed ON-DEVICE (card 41 A.8).

    ``c_second`` is the max of each surface outside a ``radius`` px
    (Chebyshev) disk around the wrapped integer peak — one masked ``cp.max``
    reduction per frame over a disk-masked copy, no full-surface download
    (the row/column profile downloads elsewhere stay as-is).  ``c_peak`` is
    ``peaks[index]`` when given (the accepted stage's chosen value —
    origin-override frames use the origin 3x3 max, mirroring the CPU
    ``phase.peak_secondary_ratio``) else ``surfaces[index, row, col]``.
    Returns a host ``(B,)`` float64 array; a non-positive/non-finite
    secondary means the peak dominates absolutely (ratio = inf).
    """
    batch, height, width = surfaces.shape
    yy, xx = cp.mgrid[0:height, 0:width]
    ratios = np.empty(batch, dtype=np.float64)
    for index in range(batch):
        row = int(rows[index]) % height
        col = int(cols[index]) % width
        disk = (cp.abs(yy - row) <= radius) & (cp.abs(xx - col) <= radius)
        masked = cp.where(disk, cp.float32(-np.inf), surfaces[index])
        c_second = float(cp.max(masked))
        if peaks is not None:
            c_peak = float(peaks[index])
        else:
            c_peak = float(surfaces[index, row, col].get())
        if not np.isfinite(c_second) or c_second <= 0.0:
            ratios[index] = np.inf
        else:
            ratios[index] = c_peak / c_second
    return ratios


def _reference_spectra(cp, reference_gpu, *, coarse_scale: int = 4):
    """Conjugated reference spectra for the two hierarchical stages.

    The fused frame-major stack registers every batch against the same
    reference frame, so the reference FFTs (8.3 MP rfft2 twice) are computed
    once and reused.  Pure reuse: the returned values are exactly what
    ``_correlate_translations_hierarchical`` would have computed inline.
    """
    ref_coarse = _area_downsample(cp, reference_gpu[None, ...], coarse_scale)
    return (
        cp.conj(cp.fft.rfft2(ref_coarse)),
        cp.conj(cp.fft.rfft2(reference_gpu))[None, ...],
    )


def _correlate_translations_hierarchical(
    cp,
    reference_gpu,
    moving_gpu,
    *,
    window: int = 8,
    coarse_scale: int = 4,
    refine_order: int = 32,
    want_ratios: bool = False,
    reference_spectra=None,
):
    """Batched hierarchical phase correlation of prepared luminance (device in).

    GPU twin of ``cfa.estimate_translation_hierarchical``: stage 1 runs phase
    correlation on ``coarse_scale``-downsampled luminance (block-mean, exact
    for dimensions divisible by the scale), stage 2 selects the full-resolution
    integer peak inside a ``(2*window+1)**2`` neighbourhood of the coarse
    prediction (with the same strong-zero-lag origin override), and the peak
    is refined with the identical DFT-upsampled 1-D profiles as the CPU path
    (``refine_order`` samples per pixel).  Frames whose coarse stage fails
    (degenerate/silent fields) fall back to the legacy single-scale parabolic
    refinement so the pre-phase-5 behavior is preserved per frame.

    Returns one ``(dx, dy, response)`` tuple per moving frame; ``(dx, dy)``
    are superpixel units (the same frame as the CPU estimator).
    """
    batch, height, width = moving_gpu.shape

    # Stage 1: coarse phase correlation on the downsampled luminance.
    ref_coarse = _area_downsample(cp, reference_gpu, coarse_scale)[None, ...]
    mov_coarse = _area_downsample(cp, moving_gpu, coarse_scale)
    if reference_spectra is None:
        ref_spectrum_coarse = cp.conj(cp.fft.rfft2(ref_coarse))
    else:
        ref_spectrum_coarse = reference_spectra[0]
    spectra_c = ref_spectrum_coarse * cp.fft.rfft2(
        mov_coarse, axes=(-2, -1)
    )
    magnitude_c = cp.abs(spectra_c)
    spectra_c = cp.where(
        magnitude_c > 0, spectra_c / cp.maximum(magnitude_c, 1e-12), 0
    )
    surfaces_c = cp.fft.irfft2(
        spectra_c, s=ref_coarse.shape[-2:], axes=(-2, -1)
    )
    flat_c = surfaces_c.reshape(batch, -1)
    # P7: CUB-free argmax (cp.argmax(axis=1) was the next 2.5 s
    # device-code build); ties still resolve to the first index.
    indices_c = argmax_lastaxis_device(cp, flat_c)
    peaks_c = cp.take_along_axis(flat_c, indices_c[:, None], axis=1)[:, 0]
    # P7: CUB-free mean and spread (``cp.mean``/``cp.std`` are CUB reduces:
    # 2.2 s and 2.6 s of device-code build on the first call of a process).
    # Both moments come from one pass, so no full-size temporaries.
    _sum_c, _sq_c = sum_and_sq_lastaxis_device(cp, flat_c)
    _n_c = float(flat_c.shape[1])
    means_c = cp.asarray(_sum_c / _n_c, dtype=cp.float32)
    spreads_c = cp.asarray(
        np.sqrt(np.maximum(_sq_c / _n_c - (_sum_c / _n_c) ** 2, 0.0)),
        dtype=cp.float32,
    )
    rows_c = indices_c // surfaces_c.shape[-1]
    columns_c = indices_c % surfaces_c.shape[-1]
    coarse = cp.asnumpy(
        cp.stack((rows_c, columns_c, peaks_c, means_c, spreads_c), axis=1)
    )

    # Stage 2: full-resolution surfaces (shared with the legacy path).
    if reference_spectra is None:
        ref_spectrum_fine = cp.conj(cp.fft.rfft2(reference_gpu))[None, ...]
    else:
        ref_spectrum_fine = reference_spectra[1]
    spectra = ref_spectrum_fine * cp.fft.rfft2(
        moving_gpu, axes=(-2, -1)
    )
    magnitude = cp.abs(spectra)
    spectra = cp.where(magnitude > 0, spectra / cp.maximum(magnitude, 1e-12), 0)
    surfaces = cp.fft.irfft2(spectra, s=reference_gpu.shape, axes=(-2, -1))
    flat = surfaces.reshape(batch, -1)
    # P7: same CUB-free argmax as the coarse stage.
    indices = argmax_lastaxis_device(cp, flat)
    peaks = cp.take_along_axis(flat, indices[:, None], axis=1)[:, 0]
    # P7: same one-pass moments as the coarse stage.
    _sum, _sq = sum_and_sq_lastaxis_device(cp, flat)
    _n = float(flat.shape[1])
    means = cp.asarray(_sum / _n, dtype=cp.float32)
    spreads = cp.asarray(
        np.sqrt(np.maximum(_sq / _n - (_sum / _n) ** 2, 0.0)),
        dtype=cp.float32,
    )
    rows = indices // width
    columns = indices % width
    fine = cp.asnumpy(cp.stack((rows, columns, peaks, means, spreads), axis=1))

    result = []
    chosen_rows: list[int] = []
    chosen_cols: list[int] = []
    chosen_peaks: list[float] = []
    for index in range(batch):
        c_row, c_col, c_peak, c_mean, c_spread = coarse[index]
        coarse_ok = (
            np.isfinite((c_row, c_col, c_peak, c_mean, c_spread)).all()
            and c_spread > 0
            and (c_peak - c_mean) / max(float(c_spread), 1e-12) > 0
        )
        if not coarse_ok:
            # Degenerate coarse stage: preserve the legacy single-scale path.
            x = int(columns[index]) % width
            y = int(rows[index]) % height
            dx, dy = _parabolic_refine(cp, surfaces, index, x, y, width, height)
            peak = float(peaks[index])
            mean = float(means[index])
            spread = float(spreads[index])
            try:
                response = float((peak - mean) / max(spread, 1e-12))
            except (TypeError, ValueError, ZeroDivisionError):
                response = 0.0
            if not np.isfinite(response) or response <= 0:
                response = 0.0
            result.append((dx, dy, response))
            chosen_rows.append(y)
            chosen_cols.append(x)
            chosen_peaks.append(peak)
            continue

        # Windowed fine peak around the coarse prediction (mirror of the CPU
        # hierarchical stage: cyclic window, strong-zero-lag origin override).
        x0 = int(round(float(c_col) * coarse_scale)) % width
        y0 = int(round(float(c_row) * coarse_scale)) % height
        xs = (np.arange(-window, window + 1) + x0) % width
        ys = (np.arange(-window, window + 1) + y0) % height
        origin_in_window = 0 in xs and 0 in ys
        win = surfaces[index][ys][:, xs]
        # P7: the window is (2*window+1)**2 (~1 KB).  Reducing it on the
        # device went through CUB, whose first call builds device code for
        # 2.4 s in every process; one 1 KB copy is free by comparison.
        win_host = cp.asnumpy(win)
        wy, wx = np.unravel_index(int(win_host.argmax()), win_host.shape)
        peak_value = float(win[wy, wx])
        use_origin = False
        if not origin_in_window:
            origin_window = surfaces[index][
                (np.arange(-1, 2)) % height
            ][:, (np.arange(-1, 2)) % width]
            origin_host = cp.asnumpy(origin_window)
            if float(origin_host.max()) > peak_value:
                use_origin = True
        if use_origin:
            chosen_value = float(origin_host.max())
            integer_x = integer_y = 0
        else:
            chosen_value = peak_value
            integer_x = int(xs[wx])
            integer_y = int(ys[wy])
        mean = float(means[index])
        spread = float(spreads[index])
        if (
            np.isfinite((mean, spread, chosen_value)).all()
            and spread > 0
            and (chosen_value - mean) / max(spread, 1e-12) > 0
        ):
            response = float((chosen_value - mean) / max(spread, 1e-12))
        else:
            response = 0.0

        # DFT-upsampled 1-D profile refinement (identical to the CPU path).
        centre_y = integer_y % height
        centre_x = integer_x % width
        row = cp.asnumpy(cp.roll(surfaces[index, centre_y, :], -centre_x))
        column = cp.asnumpy(cp.roll(surfaces[index, :, centre_x], -centre_y))
        refined_x, refined_y = _refine_peak_dft(
            row, column, integer_x, integer_y, order=refine_order
        )
        dx = (refined_x + width / 2) % width - width / 2
        dy = (refined_y + height / 2) % height - height / 2
        if not np.isfinite((dx, dy)).all():
            dx = 0.0
            dy = 0.0
        result.append((float(dx), float(dy), response))
        chosen_rows.append(integer_y)
        chosen_cols.append(integer_x)
        chosen_peaks.append(chosen_value)

    if not want_ratios:
        return result
    # Peak/secondary ratio for the ACCEPTED stage's chosen peak, computed
    # on-device (card 41 A.3/A.8).
    ratios = _peak_secondary_ratio_batch(
        cp, surfaces, chosen_rows, chosen_cols, radius=2, peaks=chosen_peaks
    )
    return [
        (dx, dy, response, float(ratios[i]))
        for i, (dx, dy, response) in enumerate(result)
    ]


__all__ = [
    "translate_image",
    "phase_translation_batch",
    "pc_translation_batch",
    "prepare_registration_luminance",
    "registration_batch_size",
]
