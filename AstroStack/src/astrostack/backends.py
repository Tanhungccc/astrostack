"""CPU and optional CUDA implementations of tile accumulation."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from astrostack.gpu.staging import staged_upload

__all__ = [
    "BackendError",
    "CudaOutOfMemoryError",
    "CpuBackend",
    "CudaBackend",
    "create_backend",
]

# Finite-data guards. guards.py is created in parallel; until it lands the
# module still works (guards are no-ops) because both names fall back to
# None here.
try:
    from astrostack.guards import assert_no_nans, clamp_float32
except ImportError:
    assert_no_nans = None
    clamp_float32 = None


#: Card 162: hot-loop wall-time accumulators (kept HERE so fits_stack can
#: read them without a circular import).
HOT_BACKEND: dict[str, float] = {"prep": 0.0, "warp_dev": 0.0, "combine": 0.0}


def hot_timed(key):
    """Time one backend kernel into HOT_BACKEND (wall per call)."""
    import time as _t

    def _decor(fn):
        def _wrap(*a, **k):
            _t0 = _t.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                HOT_BACKEND[key] += _t.perf_counter() - _t0
        return _wrap
    return _decor


class BackendError(RuntimeError):
    """Raised when a requested processing backend is unavailable."""


class CudaOutOfMemoryError(BackendError):
    """A CUDA operation failed with GPU out-of-memory.

    The CuPy default memory pool has already been drained via
    ``free_all_blocks()`` when this is raised, so a caller (for example
    the out-of-core stack) can halve ``tile_mb`` and retry the operation
    on a clean pool.
    """


def _is_cuda_out_of_memory(exc: BaseException) -> bool:
    """True when ``exc`` is a CuPy / CUDA out-of-memory failure.

    Covers ``cupy.cuda.memory.OutOfMemoryError`` (a ``RuntimeError``
    subclass) and generic RuntimeErrors whose message mentions
    out-of-memory, which some CuPy versions surface that way.
    """
    if "out of memory" in str(exc).lower():
        return True
    try:
        from cupy.cuda import memory as _cupy_memory

        oom = _cupy_memory.OutOfMemoryError
    except Exception:
        return False
    return isinstance(exc, oom)


def _cuda_operation_error(
    operation: str,
    exc: MemoryError | RuntimeError,
) -> BackendError:
    if isinstance(exc, MemoryError):
        detail = "GPU memory is insufficient; reduce --tile-rows or --tile-mb."
    elif "CUDA headers" in str(exc):
        detail = (
            "CUDA headers are unavailable. Install AstroStack with its GPU extra "
            "to provide the CuPy CUDA toolkit components."
        )
    else:
        detail = str(exc)
    if _is_cuda_out_of_memory(exc) or isinstance(exc, MemoryError):
        _drain_cuda_pool()
        return CudaOutOfMemoryError(
            f"CUDA {operation} failed: {detail} "
            "(GPU pool drained; halve the tile size and retry)"
        )
    return BackendError(f"CUDA {operation} failed: {detail}")


def _drain_cuda_pool() -> None:
    """Return the CuPy default pool to a clean state after an OOM.

    Best-effort: if CuPy is not importable or the pool call fails, the
    exception is swallowed — the caller already has the raised
    ``CudaOutOfMemoryError`` to act on.
    """
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def _winsorized_sigma_stack(
    xp: Any,
    frames: Any,
    *,
    sigma_low: float,
    sigma_high: float,
) -> Any:
    samples = frames.astype(xp.float32, copy=True)
    samples[~xp.isfinite(samples)] = xp.nan
    sample_count = xp.sum(xp.isfinite(samples), axis=0)
    enough_samples = sample_count >= 3

    def estimate_sigma(values: Any) -> tuple[Any, Any]:
        center = xp.nanmedian(values, axis=0)
        sigma = xp.nanstd(values, axis=0, ddof=1, dtype=xp.float64)
        winsorized = values.copy()
        active = enough_samples & xp.isfinite(sigma)
        for _ in range(1000):
            lower = center - 1.5 * sigma
            upper = center + 1.5 * sigma
            xp.clip(winsorized, lower, upper, out=winsorized)
            updated = 1.134 * xp.nanstd(
                winsorized,
                axis=0,
                ddof=1,
                dtype=xp.float64,
            )
            finite_pair = xp.isfinite(sigma) & xp.isfinite(updated)
            converged = ~active | (
                finite_pair
                & (xp.abs(updated - sigma) <= xp.abs(sigma) * 0.0005)
            )
            sigma = xp.where(active, updated, sigma)
            active &= ~converged
            if not bool(xp.any(active).item()):
                return center, sigma
        raise BackendError(
            "Winsorized sigma estimation did not converge within 1000 refinements."
        )

    for _ in range(frames.shape[0] + 1):
        center, spread = estimate_sigma(samples)
        valid = xp.isfinite(samples)
        reject = valid & (
            (samples < center - sigma_low * spread)
            | (samples > center + sigma_high * spread)
        )
        reject_count = xp.sum(reject, axis=0)
        remaining = xp.sum(valid, axis=0) - reject_count
        can_reject = enough_samples & (remaining >= 5)
        changed = reject & can_reject
        if not bool(xp.any(changed).item()):
            break
        samples[changed] = xp.nan
    else:
        raise BackendError(
            "Winsorized sigma rejection did not stabilize within the frame count."
        )

    count = xp.sum(xp.isfinite(samples), axis=0)
    total = xp.nansum(samples, axis=0, dtype=xp.float64)
    valid = count >= 3
    mean = total / xp.maximum(count, 1)
    return xp.where(valid, mean, xp.nan).astype(xp.float32)


def _validate_weighted_sigma_clip_inputs(
    frames: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(frames, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    if frames.ndim != 3:
        raise ValueError(f"Expected a 3D frame stack, got {frames.ndim}D")
    if frames.shape[0] < 3:
        raise ValueError("Weighted sigma clipping requires at least 3 frames.")
    if weights.shape != (frames.shape[0],):
        raise ValueError(
            f"Weighted sigma clipping needs {frames.shape[0]} per-frame "
            f"weights; got {weights.size}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")
    return frames, weights


def _weighted_sigma_clip_cpu(
    frames: np.ndarray,
    weights: np.ndarray,
    *,
    sigma_low: float,
    sigma_high: float,
) -> np.ndarray:
    """Weighted sigma clip on the CPU (reference implementation).

    Mirrors ``_WeightedSigmaClipTileCombiner`` exactly: the per-pixel
    acceptance mask uses the robust median + 1.4826*MAD scale, the
    survivors combine with the per-frame quality weights, and pixels whose
    surviving samples all carry zero weight fall back to the unweighted
    survivor mean so the output stays finite.
    """
    shape = frames.shape[1:]
    flat = frames.reshape(frames.shape[0], -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(flat, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(flat - median), axis=0)
    scale = np.maximum(mad, 1e-6)
    accepted = np.isfinite(flat) & (
        (flat >= median - sigma_low * scale)
        & (flat <= median + sigma_high * scale)
    )
    w = weights[:, None]
    wsum = np.where(accepted, w, 0.0).sum(axis=0)
    vsum = np.where(accepted, flat * w, 0.0).sum(axis=0)
    kept = accepted.sum(axis=0)
    survivor_mean = np.divide(
        np.where(accepted, flat, 0.0).sum(axis=0),
        np.maximum(kept, 1),
        out=np.full(flat.shape[1], np.nan, dtype=np.float64),
        where=kept > 0,
    )
    combined = np.divide(
        vsum,
        np.maximum(wsum, 1e-12),
        out=np.full(flat.shape[1], np.nan, dtype=np.float64),
        where=wsum > 0,
    )
    combined = np.where(wsum > 0, combined, survivor_mean)
    return combined.reshape(shape).astype(np.float32)


def _weighted_sigma_clip_gpu(
    cp: Any,
    frames: np.ndarray,
    weights: np.ndarray,
    *,
    sigma_low: float,
    sigma_high: float,
) -> np.ndarray:
    """Weighted sigma clip on CUDA — everything stays on the device.

    Median/MAD use the same sort-with-NaN→inf median as the cosmetic GPU
    path (``_gpu_nanmedian_axis0``): one in-place sort per statistic, then
    gather the middle order statistics. The rest is pure vectorised device
    work; results match the CPU reference within float32 rounding
    (atol 1e-4 on realistic ADU scales).
    """
    gpu_frames = cp.asarray(frames, dtype=cp.float32).reshape(
        frames.shape[0], -1
    )
    gpu_weights = cp.asarray(weights, dtype=cp.float64)
    finite = cp.isfinite(gpu_frames)
    work = cp.where(finite, gpu_frames, cp.inf).astype(cp.float32, copy=False)
    work.sort(axis=0)
    counts = finite.sum(axis=0, dtype=cp.intp)
    idx_lo = cp.maximum((counts - 1) // 2, 0)[None].astype(cp.intp)
    idx_hi = (counts // 2)[None].astype(cp.intp)
    lo = cp.take_along_axis(work, idx_lo, axis=0)[0]
    hi = cp.take_along_axis(work, idx_hi, axis=0)[0]
    median = cp.where(counts > 0, 0.5 * (lo + hi), cp.nan).astype(
        cp.float32
    )
    dev = cp.abs(gpu_frames - median)
    finite_dev = cp.isfinite(dev)
    work_dev = cp.where(finite_dev, dev, cp.inf).astype(
        cp.float32, copy=False
    )
    work_dev.sort(axis=0)
    counts_dev = finite_dev.sum(axis=0, dtype=cp.intp)
    idx_lo_d = cp.maximum((counts_dev - 1) // 2, 0)[None].astype(cp.intp)
    idx_hi_d = (counts_dev // 2)[None].astype(cp.intp)
    lo_d = cp.take_along_axis(work_dev, idx_lo_d, axis=0)[0]
    hi_d = cp.take_along_axis(work_dev, idx_hi_d, axis=0)[0]
    mad = 1.4826 * cp.where(
        counts_dev > 0, 0.5 * (lo_d + hi_d), cp.nan
    )
    scale = cp.maximum(mad, 1e-6)
    accepted = finite & (
        (gpu_frames >= median - sigma_low * scale)
        & (gpu_frames <= median + sigma_high * scale)
    )
    w = gpu_weights[:, None]
    wsum = cp.where(accepted, w, 0.0).sum(axis=0)
    vsum = cp.where(accepted, gpu_frames * w, 0.0).sum(axis=0)
    kept = accepted.sum(axis=0)
    survivor_mean = cp.where(
        kept > 0,
        cp.where(accepted, gpu_frames, 0.0).sum(axis=0)
        / cp.maximum(kept, 1),
        cp.nan,
    )
    combined = cp.where(wsum > 0, vsum / cp.maximum(wsum, 1e-12), survivor_mean)
    return cp.asnumpy(combined).reshape(frames.shape[1:]).astype(np.float32)


@dataclass
class CpuBackend:
    name: str = "cpu"

    def create_accumulator(
        self,
        shape: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.uint32)

    def add_frame(
        self,
        accumulator: tuple[np.ndarray, np.ndarray],
        frame: np.ndarray,
    ) -> None:
        total, count = accumulator
        valid = np.isfinite(frame)
        np.add(total, frame, out=total, where=valid, casting="unsafe")
        np.add(count, valid, out=count, casting="unsafe")

    def create_moment_accumulator(
        self,
        shape: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.zeros(shape, dtype=np.float64),
            np.zeros(shape, dtype=np.float64),
            np.zeros(shape, dtype=np.uint32),
        )

    def add_moment_frame(
        self,
        accumulator: tuple[np.ndarray, np.ndarray, np.ndarray],
        frame: np.ndarray,
        *,
        center: np.ndarray | None,
        spread: np.ndarray | None,
        sigma_low: float,
        sigma_high: float,
        can_clip: np.ndarray | None = None,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
    ) -> None:
        """Accumulate one frame's clipped first/second moments.

        ``can_clip``/``lower``/``upper`` are the per-PASS clip bounds
        (card 128 hoist): they depend only on ``center``/``spread`` of the
        previous pass, so a caller iterating frames under one set of
        bounds computes them once and passes them in — recomputing them
        per frame is 3 full-plane ops per call (the card 87 finding).
        Values are bit-identical either way (the bounds do not depend on
        the frame).  Param count is over the cap on purpose:
        ``# CAP-EXCEED(params=8, hoisted per-pass bounds keep one method)``.
        """
        total, square_total, count = accumulator
        valid = np.isfinite(frame)
        if center is not None and spread is not None:
            if can_clip is None:
                can_clip = np.isfinite(center) & np.isfinite(spread)
            if lower is None or upper is None:
                lower = center - sigma_low * spread
                upper = center + sigma_high * spread
            valid &= ~can_clip | ((frame >= lower) & (frame <= upper))
        # the copy owns its memory so the square can reuse the conversion
        # buffer in place (card 87: the astype+square was the largest
        # self cost of the engine's wall profile); values are bit-exact
        # against the old ``values * values`` temporary.
        values = frame.astype(np.float64, copy=True)
        np.add(total, values, out=total, where=valid)
        np.multiply(values, values, out=values)
        np.add(square_total, values, out=square_total, where=valid)
        np.add(count, valid, out=count, casting="unsafe")

    def finish_moments(
        self,
        accumulator: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        total, square_total, count = accumulator
        valid = count > 0
        safe_count = np.where(valid, count, 1)
        mean = np.full(total.shape, np.nan, dtype=np.float64)
        np.divide(total, safe_count, out=mean, where=valid)
        variance = np.full(total.shape, np.nan, dtype=np.float64)
        np.divide(square_total, safe_count, out=variance, where=valid)
        variance -= mean * mean
        np.maximum(variance, 0, out=variance, where=valid)
        spread = np.sqrt(variance)
        enough_samples = count >= 3
        mean[~enough_samples] = np.nan
        spread[~enough_samples] = np.nan
        return mean.astype(np.float32), spread.astype(np.float32)

    def flat_statistics(
        self,
        flat: np.ndarray,
        bias: np.ndarray | None,
    ) -> tuple[float, int]:
        corrected = flat if bias is None else flat - bias
        valid = np.isfinite(corrected) & (corrected > 0)
        return float(np.sum(corrected, where=valid, dtype=np.float64)), int(
            np.count_nonzero(valid)
        )

    def calibrate_frame(
        self,
        frame: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
    ) -> np.ndarray:
        calibrated = frame.astype(np.float32, copy=True)
        if dark is not None and not dark_bias_subtracted:
            calibrated -= dark
        else:
            if bias is not None:
                calibrated -= bias
            if dark is not None:
                calibrated -= dark

        if flat is not None:
            if flat_mean is None:
                raise BackendError("Flat calibration is missing its normalization mean.")
            corrected_flat = flat if bias is None else flat - bias
            valid_flat = np.isfinite(corrected_flat) & (corrected_flat > 0)
            valid_calibrated = np.isfinite(calibrated) & valid_flat
            result = np.full(calibrated.shape, np.nan, dtype=np.float32)
            np.divide(
                calibrated * flat_mean,
                corrected_flat,
                out=result,
                where=valid_calibrated,
            )
            return result
        return calibrated

    def finish(self, accumulator: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        total, count = accumulator
        result = np.full(total.shape, np.nan, dtype=np.float32)
        np.divide(total, count, out=result, where=count != 0, casting="unsafe")
        return result

    def median(self, frames: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            return np.nanmedian(frames, axis=0).astype(np.float32, copy=False)

    def winsorized_sigma_stack(
        self,
        frames: np.ndarray,
        *,
        sigma_low: float,
        sigma_high: float,
    ) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Degrees of freedom <= 0 for slice",
                category=RuntimeWarning,
            )
            try:
                return _winsorized_sigma_stack(
                    np,
                    frames,
                    sigma_low=sigma_low,
                    sigma_high=sigma_high,
                )
            except MemoryError as exc:
                raise BackendError(
                    "CPU memory is insufficient for Winsorized sigma "
                    "processing; reduce --tile-mb."
                ) from exc

    def weighted_sigma_clip(
        self,
        frames: np.ndarray,
        weights: np.ndarray,
        *,
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
    ) -> np.ndarray:
        """Weighted sigma clip (median+MAD acceptance, weighted survivor mean).

        Same semantics as the ``weighted_sigma_clip`` tile combiner: the
        per-pixel acceptance mask uses the robust median + 1.4826*MAD
        scale, the survivors combine with the per-frame quality weights,
        and pixels whose surviving samples all carry zero weight fall back
        to the unweighted survivor mean.
        """
        frames, weights = _validate_weighted_sigma_clip_inputs(frames, weights)
        try:
            return _weighted_sigma_clip_cpu(
                frames,
                weights,
                sigma_low=sigma_low,
                sigma_high=sigma_high,
            )
        except MemoryError as exc:
            raise BackendError(
                "CPU memory is insufficient for weighted sigma clipping; "
                "reduce --tile-mb."
            ) from exc

    def release(self, accumulator: Any) -> None:
        del accumulator


# GIL note: CuPy kernels run out-of-process on the device and release the
# GIL for their whole duration; the CPU numpy paths release it inside tight
# loops. Either way, worker threads (e.g. ThreadPoolExecutor) run safely in
# parallel with backend work — no GIL contention makes a GPU pass appear
# to block other Python threads.
class CudaBackend:
    name = "cuda"

    def __init__(
        self,
        memory_limit_mb: int | None = None,
        tile_mb: int | None = None,
    ) -> None:
        try:
            import cupy as cp
        except ImportError as exc:
            # Loud diagnostics: with ASTROSTACK_DEBUG_BACKEND the full
            # import traceback (e.g. missing bundled CUDA DLL) goes to
            # stderr instead of being folded into the friendly message.
            import os as _os

            if _os.environ.get("ASTROSTACK_DEBUG_BACKEND"):
                import traceback as _traceback

                _traceback.print_exc()
            raise BackendError(
                f"CUDA was requested, but CuPy is not installed "
                f"(import failed: {exc}). Install the GPU extra with "
                f"'python -m pip install -e \".[gpu]\"' and ensure a "
                f"compatible NVIDIA CUDA runtime is available."
            ) from exc

        # CUDA 13.x headers need C++17 under NVRTC; ensure the compile
        # entry point carries the flag before any kernel is JIT-compiled
        # (idempotent; no-op when already patched or not applicable).
        try:
            from astrostack.gpu import _patch_nvrtc_cxx17, _probe_cupy_kernel

            _patch_nvrtc_cxx17(cp)
            probe_reason = _probe_cupy_kernel(cp)
            if probe_reason is not None:
                raise BackendError(
                    "CUDA backend unusable: " + probe_reason
                )
        except BackendError:
            raise
        except Exception:
            # Probing must never break backend construction unless the
            # probe itself already diagnosed a hard incompatibility.
            pass

        try:
            device_count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise BackendError(f"CuPy could not initialize CUDA: {exc}") from exc
        if device_count < 1:
            raise BackendError("CUDA was requested, but no CUDA device was found.")

        self._cp = cp
        self._device = cp.cuda.Device()
        free_bytes, total_bytes = self._device.mem_info
        self._total_bytes = int(total_bytes)
        # PR1b (card 42): telemetry payload of the last fused_grbg_prep_batch
        # cosmetic stage, read by fits_stack to emit the "gpu_prep_cosmetic"
        # event (device computes the fields; the caller owns the telemetry
        # transport, same split as the card-39 warp event).
        self.last_prep_cosmetic: dict[str, Any] | None = None
        # Prewarm the fused-warp NVRTC kernel once (card 39 §5.2): never
        # compile inside the tile loop. Best-effort — a compile failure is
        # reported loudly by the first warp attempt (nvrtc_compile_failed),
        # which then keeps the host cv2 path.
        self._warp_compile_ms: float | None = None
        try:
            from astrostack.gpu import warp_kernels

            self._warp_compile_ms = warp_kernels.prewarm(cp)
        except Exception:
            pass
        if memory_limit_mb is None:
            # Cap the pool at min(90% of total VRAM, tile-based estimate +
            # 256 MiB headroom) so a deliberately small tile does not let
            # the pool grow into uncontrolled territory. The tile estimate
            # mirrors device.optimal_tile_mb sizing and is re-tuned below
            # against the freshly measured free VRAM.
            from astrostack.gpu import estimate_memory_cap_bytes

            tile_estimate = int(tile_mb) if tile_mb else 256
            target_bytes = estimate_memory_cap_bytes(
                tile_estimate, total_bytes / (1024 * 1024)
            )
        else:
            if memory_limit_mb < 512:
                raise BackendError("CUDA memory limit must be at least 512 MiB.")
            target_bytes = min(memory_limit_mb * 1024**2, int(total_bytes * 0.90))
        # Re-tune against freshly measured free VRAM. The tile-based estimate
        # is often just 512 MiB (256 MiB tile + headroom), which starves a
        # real stack: the CuPy *pool* raises OutOfMemoryError while the
        # device still has gigabytes free, silently forcing the CPU
        # fallback. min(free, 90% total) tracks what the device actually
        # has while keeping headroom for the OS/desktop and staging buffers.
        try:
            free_bytes, _ = self._device.mem_info
            if free_bytes > 0:
                target_bytes = min(int(free_bytes), int(total_bytes * 0.90))
        except Exception:
            pass
        target_bytes = min(int(target_bytes), int(total_bytes * 0.90))
        self._memory_limit_bytes = int(target_bytes)
        try:
            cp.get_default_memory_pool().set_limit(size=self._memory_limit_bytes)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("memory limit configuration", exc) from exc

    def set_memory_limit(self, byte_count: int) -> None:
        """Explicitly retune the pool cap (rarely needed).

        The constructor already re-tunes the cap to the measured free VRAM;
        this override exists for callers with a specific budget. The value
        must be at least 512 MiB (matching the constructor's floor) and is
        capped at 90% of total VRAM.
        """
        byte_count = int(byte_count)
        if byte_count < 512 * 1024 * 1024:
            raise BackendError(
                "CUDA memory limit must be at least 512 MiB, got "
                f"{byte_count / (1024 * 1024):.0f} MiB."
            )
        target_bytes = min(byte_count, int(self._total_bytes * 0.90))
        self._memory_limit_bytes = int(target_bytes)
        try:
            self._cp.get_default_memory_pool().set_limit(size=self._memory_limit_bytes)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("memory limit configuration", exc) from exc

    def create_accumulator(self, shape: tuple[int, ...]) -> tuple[Any, Any]:
        try:
            return (
                self._cp.zeros(shape, dtype=self._cp.float64),
                self._cp.zeros(shape, dtype=self._cp.uint32),
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("accumulator allocation", exc) from exc

    def _clamp_nonnegative(self, array: Any) -> None:
        """Keep a frame-accumulation total non-negative, in place.

        Accumulated signal sums are expected to be >= 0, so negative
        results indicate a corrupted value that would otherwise poison
        the stack. Host arrays go through the host-side ``clamp_float32``
        guard; device arrays use an in-place CuPy maximum so per-frame
        clamping does not pay a D2H round-trip.
        """
        if array is None:
            return
        if clamp_float32 is not None and type(array) is np.ndarray:
            out = clamp_float32(array, lo=0.0, hi=None)
            if out is not array:
                array[...] = out
        else:
            self._cp.maximum(array, 0.0, out=array)

    def recommended_batch_size(self, shape: tuple[int, ...]) -> int:
        """Return a conservative batch size with VRAM headroom preserved.

        The value depends on free VRAM at call time, so batch partitions
        (and therefore float64 summation groupings) can vary run-to-run.
        Set the ``ASTROSTACK_CUDA_BATCH`` environment variable to an
        integer >= 1 to pin the batch size — parity/reproducibility tests
        use this so a pinned run is bitwise reproducible.
        """
        override = os.environ.get("ASTROSTACK_CUDA_BATCH", "").strip()
        if override:
            try:
                pinned = int(override)
            except ValueError:
                raise BackendError(
                    "ASTROSTACK_CUDA_BATCH must be an integer, got "
                    f"{override!r}."
                ) from None
            if pinned < 1:
                raise BackendError(
                    f"ASTROSTACK_CUDA_BATCH must be >= 1, got {pinned}."
                )
            return pinned
        frame_bytes = max(1, int(np.prod(shape)) * np.dtype(np.float32).itemsize)
        try:
            free_bytes = min(self.available_memory(), self._memory_limit_bytes)
        except BackendError:
            return 1
        budget = min(free_bytes // 6, 192 * 1024 * 1024)
        return max(1, min(8, budget // frame_bytes))

    def add_frame(self, accumulator: tuple[Any, Any], frame: np.ndarray) -> None:
        cp = self._cp
        total, count = accumulator
        try:
            gpu_frame = cp.asarray(frame, dtype=cp.float32)
            valid = cp.isfinite(gpu_frame)
            cp.add(total, cp.where(valid, gpu_frame, 0), out=total)
            cp.add(count, valid.astype(cp.uint32), out=count)
            self._clamp_nonnegative(total)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("frame accumulation", exc) from exc

    def add_frame_batch(
        self,
        accumulator: tuple[Any, Any],
        frames: np.ndarray,
    ) -> None:
        """Accumulate a host batch with one H2D transfer and one GPU pass."""
        cp = self._cp
        total, count = accumulator
        try:
            gpu_frames = staged_upload(cp, frames, dtype=cp.float32)
            valid = cp.isfinite(gpu_frames)
            cp.add(
                total,
                cp.sum(cp.where(valid, gpu_frames, 0), axis=0, dtype=cp.float64),
                out=total,
            )
            cp.add(
                count,
                cp.sum(valid, axis=0, dtype=cp.uint32),
                out=count,
            )
            self._clamp_nonnegative(total)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("batched frame accumulation", exc) from exc

    def add_moment_batch(
        self,
        accumulator: tuple[Any, Any, Any],
        frames: np.ndarray,
        *,
        center: Any = None,
        spread: Any = None,
        sigma_low: float,
        sigma_high: float,
        can_clip: Any = None,
        lower: Any = None,
        upper: Any = None,
    ) -> None:
        """Accumulate clipped first/second moments for a host frame batch.

        Batched form of :meth:`add_moment_frame` — identical per-sample
        semantics with one H2D transfer per batch: finite-only
        accumulation, clip against the *global* per-pixel ``center`` /
        ``spread`` moments of the previous pass (asymmetric ``sigma_low`` /
        ``sigma_high`` window, samples in pixels whose moments are not
        finite are always kept), float64 value and square sums, and the
        non-negative total clamp. The sigma-clip orchestrator
        (:class:`astrostack.pipeline.TileStacker`) feeds batches sized by
        :meth:`recommended_batch_size`; batch partitioning only changes the
        float64 summation grouping, never the rejection statistics.
        """
        cp = self._cp
        total, square_total, count = accumulator
        try:
            values = staged_upload(cp, frames, dtype=cp.float32)
            valid = cp.isfinite(values)
            if can_clip is not None and lower is not None and upper is not None:
                valid &= ~can_clip | ((values >= lower) & (values <= upper))
            elif center is not None and spread is not None:
                gpu_center = cp.asarray(center, dtype=cp.float32)
                gpu_spread = cp.asarray(spread, dtype=cp.float32)
                can_clip = cp.isfinite(gpu_center) & cp.isfinite(gpu_spread)
                lower = gpu_center - sigma_low * gpu_spread
                upper = gpu_center + sigma_high * gpu_spread
                valid &= ~can_clip | ((values >= lower) & (values <= upper))
            masked = cp.where(valid, values, 0)
            cp.add(
                total,
                cp.sum(masked, axis=0, dtype=cp.float64),
                out=total,
            )
            squares = masked.astype(cp.float64)
            squares *= squares
            cp.add(
                square_total,
                cp.sum(squares, axis=0, dtype=cp.float64),
                out=square_total,
            )
            cp.add(
                count,
                cp.sum(valid, axis=0, dtype=cp.uint32),
                out=count,
            )
            self._clamp_nonnegative(total)
            self._clamp_nonnegative(square_total)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("batched moment accumulation", exc) from exc

    @hot_timed("combine")
    def add_frame_batch_device(
        self,
        accumulator: tuple[Any, Any],
        frames_device: Any,
    ) -> None:
        """Accumulate a *device* frame batch without any host round-trip.

        Semi-fused path (card 39 §2.1): identical body to
        :meth:`add_frame_batch` — ``cp.asarray`` on a device fp32 array is
        a documented no-op passthrough, so the ops (and their float64
        summation grouping) are bit-identical; only the H2D is gone.
        """
        cp = self._cp
        if not isinstance(frames_device, cp.ndarray):
            raise BackendError(
                "add_frame_batch_device requires a device (cupy) batch."
            )
        self.add_frame_batch(accumulator, frames_device)

    def add_moment_batch_device(
        self,
        accumulator: tuple[Any, Any, Any],
        frames_device: Any,
        *,
        center: Any = None,
        spread: Any = None,
        sigma_low: float,
        sigma_high: float,
        can_clip: Any = None,
        lower: Any = None,
        upper: Any = None,
    ) -> None:
        """Accumulate clipped moments for a *device* batch (no H2D)."""
        cp = self._cp
        if not isinstance(frames_device, cp.ndarray):
            raise BackendError(
                "add_moment_batch_device requires a device (cupy) batch."
            )
        self.add_moment_batch(
            accumulator,
            frames_device,
            center=center,
            spread=spread,
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            can_clip=can_clip,
            lower=lower,
            upper=upper,
        )

    def clip_bounds_device(
        self,
        center: Any,
        spread: Any,
        sigma_low: float,
        sigma_high: float,
    ) -> tuple[Any, Any, Any]:
        """Precompute device clip mask and bounds once per sigma-clip pass."""
        cp = self._cp
        try:
            gpu_center = cp.asarray(center, dtype=cp.float32)
            gpu_spread = cp.asarray(spread, dtype=cp.float32)
            can_clip = cp.isfinite(gpu_center) & cp.isfinite(gpu_spread)
            lower = gpu_center - sigma_low * gpu_spread
            upper = gpu_center + sigma_high * gpu_spread
            return can_clip, lower, upper
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping bounds preparation", exc) from exc

    def calibrate_batch(
        self,
        frames: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
    ) -> np.ndarray:
        """Calibrate a same-shaped frame batch on CUDA before one D2H copy."""
        cp = self._cp
        try:
            calibrated = staged_upload(cp, frames, dtype=cp.float32, copy=True)
            gpu_bias = None if bias is None else cp.asarray(bias, dtype=cp.float32)
            if dark is not None and not dark_bias_subtracted:
                calibrated -= cp.asarray(dark, dtype=cp.float32)
            else:
                if gpu_bias is not None:
                    calibrated -= gpu_bias
                if dark is not None:
                    calibrated -= cp.asarray(dark, dtype=cp.float32)
            if flat is None:
                return cp.asnumpy(calibrated)
            if flat_mean is None:
                raise BackendError(
                    "Flat calibration is missing its normalization mean."
                )
            corrected_flat = cp.asarray(flat, dtype=cp.float32)
            if gpu_bias is not None:
                corrected_flat -= gpu_bias
            valid = cp.isfinite(corrected_flat) & (corrected_flat > 0)
            valid = valid[None, ...] & cp.isfinite(calibrated)
            result = calibrated * flat_mean / cp.where(valid, corrected_flat, 1)
            return cp.asnumpy(cp.where(valid, result, cp.nan).astype(cp.float32))
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("batched frame calibration", exc) from exc

    def calibrate_batch_device(
        self,
        frames: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
    ) -> Any:
        """Calibrate a batch and keep the result on the CUDA device.

        Same semantics as :meth:`calibrate_batch` but returns a CuPy
        array, so callers can chain further device-side work (e.g. fused
        cosmetic correction) before a single D2H copy.
        """
        cp = self._cp
        try:
            calibrated = staged_upload(cp, frames, dtype=cp.float32, copy=True)
            gpu_bias = None if bias is None else cp.asarray(bias, dtype=cp.float32)
            if dark is not None and not dark_bias_subtracted:
                calibrated -= cp.asarray(dark, dtype=cp.float32)
            else:
                if gpu_bias is not None:
                    calibrated -= gpu_bias
                if dark is not None:
                    calibrated -= cp.asarray(dark, dtype=cp.float32)
            if flat is None:
                return calibrated
            if flat_mean is None:
                raise BackendError(
                    "Flat calibration is missing its normalization mean."
                )
            corrected_flat = cp.asarray(flat, dtype=cp.float32)
            if gpu_bias is not None:
                corrected_flat -= gpu_bias
            valid = cp.isfinite(corrected_flat) & (corrected_flat > 0)
            valid = valid[None, ...] & cp.isfinite(calibrated)
            result = calibrated * flat_mean / cp.where(valid, corrected_flat, 1)
            return cp.where(valid, result, cp.nan).astype(cp.float32)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("batched frame calibration", exc) from exc

    @hot_timed("prep")
    def fused_grbg_prep_batch(
        self,
        frames: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
        pattern: str,
        warm_fraction: float,
        class_mads: np.ndarray | None = None,
        cfa_gains: Sequence[dict[str, float] | None] | None = None,
    ) -> Any:
        """Calibrate, cosmetically repair and debayer a GRBG batch on CUDA.

        First half of the fused pipeline (card 39 §2.1): the debayered RGB
        batch ``(B, H, W, 3)`` fp32 stays on the device for the next stage
        (the Keys-cubic device warp, :meth:`warp_device_batch`) instead of
        being warped and downloaded here.  The former second half (the
        B-spline ``fused_grbg_batch`` wrapper) was retired in PR4+5 — every
        warp route now runs the master ``keys-cubic-a=-0.75`` contract.

        Card 89: ``class_mads`` — per-frame colour-class floors ``(B, 2, 2)``
        — come from the caller's whole-frame statistics; the batch's source
        windows are sub-frame strips whose local floors would make the
        hot/warm thresholds depend on the band geometry (the S27-remainder
        root cause).  ``None`` keeps the window-local fallback.
        """
        cp = self._cp
        try:
            values = staged_upload(cp, frames, dtype=cp.float32, copy=True)
            if cfa_gains is not None:
                _bayer_layouts = {
                    "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
                    "GRBG": {"G1": (0, 0), "R": (0, 1), "B": (1, 0), "G2": (1, 1)},
                    "BGGR": {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)},
                    "GBRG": {"G1": (0, 0), "B": (0, 1), "R": (1, 0), "G2": (1, 1)},
                }
                layout = _bayer_layouts.get(str(pattern).strip().upper())
                if layout is not None:
                    for _b, _gains in enumerate(cfa_gains):
                        if not _gains:
                            continue
                        for _cname, _gval in _gains.items():
                            _g32 = np.float32(_gval)
                            if _g32 == np.float32(1.0) or _cname not in layout:
                                continue
                            _dr, _dc = layout[_cname]
                            values[_b, _dr::2, _dc::2] *= _g32
            gpu_bias = None if bias is None else cp.asarray(bias, dtype=cp.float32)
            if dark is not None and not dark_bias_subtracted:
                values -= cp.asarray(dark, dtype=cp.float32)
            else:
                if gpu_bias is not None:
                    values -= gpu_bias
                if dark is not None:
                    values -= cp.asarray(dark, dtype=cp.float32)
            if flat is not None:
                if flat_mean is None:
                    raise BackendError(
                        "Flat calibration is missing its normalization mean."
                    )
                corrected = cp.asarray(flat, dtype=cp.float32)
                if gpu_bias is not None:
                    corrected -= gpu_bias
                valid_flat = cp.isfinite(corrected) & (corrected > 0)
                values = cp.where(
                    valid_flat[None, ...] & cp.isfinite(values),
                    values * flat_mean / cp.where(valid_flat, corrected, 1),
                    cp.nan,
                )

            height, width = values.shape[1:]
            # PR1b (card 42): the Phase-2 sorting-network device cosmetic twin
            # replaces the former CuPy ``nanmedian`` expression graph (~3.1x
            # faster per frame and no (B, 8, H, W) intermediate stacks).  The
            # twin peaks ~34x one frame's float32 bytes, so it runs in
            # VRAM-bounded sub-chunks (``_prep_chunk_size``, clamped to [1, B];
            # bit-identical per frame — batch-repartition invariance is pinned
            # by the registration_gpu batch tests).  Any twin failure raises
            # BackendError via the _cuda_operation_error wrap below — no
            # in-prep fallback (doctrine 5); the fits_stack tile-loop ladder
            # handles OOM/fallback loudly with the existing telemetry.
            from astrostack.gpu.registration_gpu import (
                _cosmetic_mosaic_batch_device,
                _prep_chunk_size,
            )

            n_frames = int(values.shape[0])
            chunk = max(1, min(_prep_chunk_size(cp, (height, width)), n_frames))
            cosmetic_chunks = 0
            for start in range(0, n_frames, chunk):
                stop = min(start + chunk, n_frames)
                values[start:stop] = _cosmetic_mosaic_batch_device(
                    cp, values[start:stop], warm_fraction,
                    class_mads=(
                        None if class_mads is None else class_mads[start:stop]
                    ),
                )
                cosmetic_chunks += 1
            self.last_prep_cosmetic = {
                "mode": "sortnet_device",
                "batch": n_frames,
                "cosmetic_chunks": cosmetic_chunks,
                "reason": None,
            }

            pattern = pattern.upper()
            if pattern != "GRBG":
                tiles = values.reshape(
                    values.shape[0], values.shape[1] // 2, 2,
                    values.shape[2] // 2, 2
                ).transpose(0, 1, 3, 2, 4)
                mapping = {
                    "RGGB": (2, 0, 3, 1),
                    "BGGR": (1, 3, 0, 2),
                    "GBRG": (0, 2, 1, 3),
                }[pattern]
                flat_tiles = tiles.reshape(values.shape[0], tiles.shape[1], tiles.shape[2], 4)
                reordered = cp.stack(
                    [flat_tiles[..., index] for index in mapping], axis=-1
                )
                values = reordered.reshape(
                    values.shape[0], values.shape[1] // 2, values.shape[2] // 2, 2, 2
                ).transpose(0, 1, 3, 2, 4).reshape(values.shape)

            padded = cp.pad(values, ((0, 0), (1, 1), (1, 1)), mode="reflect")
            centre = padded[:, 1:-1, 1:-1]
            left, right = padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]
            up, down = padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]
            diagonal = (
                padded[:, :-2, :-2] + padded[:, :-2, 2:]
                + padded[:, 2:, :-2] + padded[:, 2:, 2:]
            ) * 0.25
            horizontal, vertical = (left + right) * 0.5, (up + down) * 0.5
            rows = cp.arange(values.shape[1])[:, None] % 2 == 0
            cols = cp.arange(values.shape[2])[None, :] % 2 == 0
            red_sites, blue_sites = rows & ~cols, ~rows & cols
            green_even, green_odd = rows & cols, ~rows & ~cols
            green_sites = green_even | green_odd
            red = cp.where(red_sites, centre, cp.where(green_even, horizontal,
                                                        cp.where(green_odd, vertical, diagonal)))
            green = cp.where(green_sites, centre,
                             cp.where(red_sites, horizontal, vertical))
            blue = cp.where(blue_sites, centre, cp.where(green_even, vertical,
                                                         cp.where(green_odd, horizontal, diagonal)))
            rgb = cp.stack((red, green, blue), axis=-1)
            return rgb
        except (MemoryError, RuntimeError, ValueError, KeyError) as exc:
            raise _cuda_operation_error("fused GRBG prep batch", exc) from exc

    def _prep_rgb_lum_fused(
        self,
        frames: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
        pattern: str,
        warm_fraction: float,
        saturation_limit: float | None,
    ) -> tuple[Any, Any]:
        """One calibrate+cosmetic+convert pass yielding RGB and luminance.

        S3 P2: the RGB prep used to run cosmetic on the raw mosaic and the
        luminance prep ran it again after pattern conversion.  Same-colour
        median repair commutes with the 2x2 site permutation, so one pass on
        the raw mosaic feeds both products.
        """
        cp = self._cp
        # ``frames`` is host memory (the fused reader hands over a numpy
        # batch).  Transfer at the stored width and widen on the device:
        # ``cp.asarray(host_uint16, dtype=float32)`` converts in *numpy*
        # (measured 45 ms vs 10 ms for transfer + device cast on 4 x 4K).
        values = cp.asarray(frames)
        if values.dtype != cp.float32:
            values = values.astype(cp.float32, copy=False)
        elif values is frames:
            values = values.copy()
        gpu_bias = None if bias is None else cp.asarray(bias, dtype=cp.float32)
        if dark is not None and not dark_bias_subtracted:
            values -= cp.asarray(dark, dtype=cp.float32)
        else:
            if gpu_bias is not None:
                values -= gpu_bias
            if dark is not None:
                values -= cp.asarray(dark, dtype=cp.float32)
        if flat is not None:
            if flat_mean is None:
                raise BackendError(
                    "Flat calibration is missing its normalization mean."
                )
            corrected = cp.asarray(flat, dtype=cp.float32)
            if gpu_bias is not None:
                corrected -= gpu_bias
            valid_flat = cp.isfinite(corrected) & (corrected > 0)
            values = cp.where(
                valid_flat[None, ...] & cp.isfinite(values),
                values * flat_mean / cp.where(valid_flat, corrected, 1),
                cp.nan,
            )

        from astrostack.gpu.registration_gpu import (
            _cosmetic_mosaic_batch_device,
            _prep_chunk_size,
        )

        height, width = values.shape[1:]
        n_frames = int(values.shape[0])
        chunk = max(1, min(_prep_chunk_size(cp, (height, width)), n_frames))
        cosmetic_chunks = 0
        for start in range(0, n_frames, chunk):
            stop = min(start + chunk, n_frames)
            values[start:stop] = _cosmetic_mosaic_batch_device(
                cp, values[start:stop], warm_fraction
            )
            cosmetic_chunks += 1
        self.last_prep_cosmetic = {
            "mode": "sortnet_device_fused",
            "batch": n_frames,
            "cosmetic_chunks": cosmetic_chunks,
            "reason": None,
        }

        pattern = pattern.upper()
        if pattern != "GRBG":
            tiles = values.reshape(
                values.shape[0], values.shape[1] // 2, 2,
                values.shape[2] // 2, 2,
            ).transpose(0, 1, 3, 2, 4)
            mapping = {
                "RGGB": (2, 0, 3, 1),
                "BGGR": (1, 3, 0, 2),
                "GBRG": (0, 2, 1, 3),
            }[pattern]
            flat_tiles = tiles.reshape(
                values.shape[0], tiles.shape[1], tiles.shape[2], 4
            )
            reordered = cp.stack(
                [flat_tiles[..., index] for index in mapping], axis=-1
            )
            values = reordered.reshape(
                values.shape[0], values.shape[1] // 2,
                values.shape[2] // 2, 2, 2,
            ).transpose(0, 1, 3, 2, 4).reshape(values.shape)

        # Luminance: green superpixels of the converted GRBG mosaic (the
        # registration prep's own estimator, including the saturation mask).
        green_a = values[:, 0::2, 0::2]
        green_b = values[:, 1::2, 1::2]
        if saturation_limit is None:
            luminance = (green_a + green_b) * 0.5
        else:
            limit = cp.float32(saturation_limit)
            valid_a = cp.isfinite(green_a) & (green_a < limit)
            valid_b = cp.isfinite(green_b) & (green_b < limit)
            count = valid_a.astype(cp.float32) + valid_b
            total = cp.where(valid_a, green_a, 0) + cp.where(valid_b, green_b, 0)
            luminance = cp.where(
                count > 0, total / cp.maximum(count, 1.0), cp.nan
            )

        padded = cp.pad(values, ((0, 0), (1, 1), (1, 1)), mode="reflect")
        centre = padded[:, 1:-1, 1:-1]
        left, right = padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]
        up, down = padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]
        diagonal = (
            padded[:, :-2, :-2] + padded[:, :-2, 2:]
            + padded[:, 2:, :-2] + padded[:, 2:, 2:]
        ) * 0.25
        horizontal, vertical = (left + right) * 0.5, (up + down) * 0.5
        rows = cp.arange(values.shape[1])[:, None] % 2 == 0
        cols = cp.arange(values.shape[2])[None, :] % 2 == 0
        red_sites, blue_sites = rows & ~cols, ~rows & cols
        green_even, green_odd = rows & cols, ~rows & ~cols
        green_sites = green_even | green_odd
        red = cp.where(
            red_sites, centre,
            cp.where(green_even, horizontal,
                     cp.where(green_odd, vertical, diagonal)),
        )
        green = cp.where(
            green_sites, centre,
            cp.where(red_sites, horizontal, vertical),
        )
        blue = cp.where(
            blue_sites, centre,
            cp.where(green_even, vertical,
                     cp.where(green_odd, horizontal, diagonal)),
        )
        return cp.stack((red, green, blue), axis=-1), luminance

    def prep_rgb_lum(
        self,
        frames: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
        pattern: str,
        warm_fraction: float,
        saturation_limit: float | None = None,
    ) -> tuple[Any, Any]:
        """S3 P1: RGB + registration luminance from the same input batch.

        Parity-first stub for the fused pass: it calls the existing device
        RGB prep and the registration luminance prep, so callers get both
        products with the exact current semantics.  P2 will fuse the two
        cosmetic passes into one; until then this costs one extra cosmetic
        pass and must not be used for the speed benchmark.

        Returns device arrays ``(rgb (B,H,W,3), luminance (B,H//2,W//2))``.
        """
        from astrostack.gpu.registration_gpu import (
            prepare_registration_luminance,
        )

        rgb, luminance = self._prep_rgb_lum_fused(
            frames,
            bias=bias,
            dark=dark,
            dark_bias_subtracted=dark_bias_subtracted,
            flat=flat,
            flat_mean=flat_mean,
            pattern=pattern,
            warm_fraction=warm_fraction,
            saturation_limit=saturation_limit,
        )
        return rgb, luminance

    @hot_timed("warp_dev")
    def warp_device_batch(
        self,
        rgb_dev: Any,
        acoeffs: Any,
        *,
        out_shape: tuple[int, int],
        x_start: int,
        y_start: int,
        off_x: int,
        off_y: int,
        clamp_bounds: tuple[float, float, float, float] | None = None,
    ) -> Any:
        """Keys-cubic warp of a device RGB batch; output stays on device.

        Master warp contract ``keys-cubic-a=-0.75`` (== ``cv2.INTER_CUBIC``,
        card 39 §1): per-tap ``BORDER_CONSTANT`` border handling, finite-
        mask numerator/denominator, centre-oob -> NaN, ``den > 0`` rule.
        ``acoeffs`` is ``(B, 8)`` fp32 rows ``[a0..a5, fdx, fdy]`` — the
        backward affine from global output coordinates plus optional
        per-frame virtual-dither offsets (clamped into ``clamp_bounds``
        exactly like the host maps).  One NVRTC kernel launch per call
        with the frame loop inside; raises :class:`BackendError` (reason
        ``nvrtc_compile_failed``) when the kernel cannot be built.
        """
        try:
            from astrostack.gpu import warp_kernels

            return warp_kernels.warp_rgb_batch_device(
                self._cp,
                rgb_dev,
                acoeffs,
                out_shape=out_shape,
                x_start=x_start,
                y_start=y_start,
                off_x=off_x,
                off_y=off_y,
                clamp_bounds=clamp_bounds,
            )
        except RuntimeError as exc:
            message = str(exc)
            if message == "nvrtc_compile_failed":
                raise BackendError(
                    "NVRTC could not compile the Keys-cubic warp kernel."
                ) from exc
            raise _cuda_operation_error("device warp batch", exc) from exc
        except (MemoryError, ValueError) as exc:
            raise _cuda_operation_error("device warp batch", exc) from exc

    def create_moment_accumulator(self, shape: tuple[int, ...]) -> tuple[Any, Any, Any]:
        cp = self._cp
        try:
            return (
                cp.zeros(shape, dtype=cp.float64),
                cp.zeros(shape, dtype=cp.float64),
                cp.zeros(shape, dtype=cp.uint32),
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping accumulator allocation", exc) from exc

    def add_moment_frame(
        self,
        accumulator: tuple[Any, Any, Any],
        frame: np.ndarray,
        *,
        center: np.ndarray | None,
        spread: np.ndarray | None,
        sigma_low: float,
        sigma_high: float,
        can_clip: np.ndarray | None = None,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
    ) -> None:
        # ``can_clip``/``lower``/``upper``: the card 128 hoist (see the
        # CpuBackend docstring) — same values, the caller just avoids the
        # per-frame recomputation.
        cp = self._cp
        total, square_total, count = accumulator
        try:
            values = cp.asarray(frame, dtype=cp.float32)
            valid = cp.isfinite(values)
            if center is not None and spread is not None:
                if can_clip is None:
                    can_clip = cp.isfinite(cp.asarray(center, dtype=cp.float32)) \
                        & cp.isfinite(cp.asarray(spread, dtype=cp.float32))
                else:
                    can_clip = cp.asarray(can_clip, dtype=cp.bool_)
                if lower is None or upper is None:
                    gpu_center = cp.asarray(center, dtype=cp.float32)
                    gpu_spread = cp.asarray(spread, dtype=cp.float32)
                    lower = gpu_center - sigma_low * gpu_spread
                    upper = gpu_center + sigma_high * gpu_spread
                else:
                    lower = cp.asarray(lower, dtype=cp.float32)
                    upper = cp.asarray(upper, dtype=cp.float32)
                valid &= ~can_clip | ((values >= lower) & (values <= upper))
            values64 = values.astype(cp.float64)
            cp.add(total, cp.where(valid, values64, 0), out=total)
            cp.add(
                square_total,
                cp.where(valid, values64 * values64, 0),
                out=square_total,
            )
            cp.add(count, valid.astype(cp.uint32), out=count)
            self._clamp_nonnegative(total)
            self._clamp_nonnegative(square_total)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping accumulation", exc) from exc

    def finish_moments_device(
        self,
        accumulator: tuple[Any, Any, Any],
    ) -> tuple[Any, Any, Any]:
        """Finalize moments staying on the device (``mean, spread, enough_samples``)."""
        cp = self._cp
        total, square_total, count = accumulator
        try:
            valid = count > 0
            safe_count = cp.where(valid, count, 1)
            mean = cp.where(valid, total / safe_count, cp.nan)
            variance = cp.where(valid, square_total / safe_count - mean * mean, 0)
            spread = cp.sqrt(cp.maximum(variance, 0))
            enough_samples = count >= 3
            mean_f32 = cp.where(enough_samples, mean, cp.nan).astype(cp.float32)
            spread_f32 = cp.where(enough_samples, spread, cp.nan).astype(cp.float32)
            spread_f32 = cp.where(
                enough_samples, cp.maximum(spread_f32, cp.float32(0.0)), cp.nan
            )
            return mean_f32, spread_f32, enough_samples
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping statistics", exc) from exc

    def finish_moments(
        self,
        accumulator: tuple[Any, Any, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        cp = self._cp
        mean_f32, spread_f32, enough_samples = self.finish_moments_device(accumulator)
        try:
            mean_host = cp.asnumpy(mean_f32)
            spread_host = cp.asnumpy(spread_f32)
            enough_host = cp.asnumpy(enough_samples)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping statistics", exc) from exc
        # Guards run outside the try block so a StackError from the guard
        # (a RuntimeError subclass) is not swallowed by CUDA error
        # translation.
        if assert_no_nans is not None:
            assert_no_nans(
                mean_host[enough_host], where="cuda-sigma-clip-finalize"
            )
        if clamp_float32 is not None:
            spread_host[enough_host] = clamp_float32(
                spread_host[enough_host], lo=0.0, hi=None
            )
        return mean_host, spread_host

    def flat_statistics(
        self,
        flat: np.ndarray,
        bias: np.ndarray | None,
    ) -> tuple[float, int]:
        cp = self._cp
        try:
            corrected = cp.asarray(flat, dtype=cp.float32)
            if bias is not None:
                corrected -= cp.asarray(bias, dtype=cp.float32)
            valid = cp.isfinite(corrected) & (corrected > 0)
            total = cp.sum(cp.where(valid, corrected, 0), dtype=cp.float64)
            count = cp.count_nonzero(valid)
            return float(total.item()), int(count.item())
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("flat normalization", exc) from exc

    def calibrate_frame(
        self,
        frame: np.ndarray,
        *,
        bias: np.ndarray | None,
        dark: np.ndarray | None,
        dark_bias_subtracted: bool,
        flat: np.ndarray | None,
        flat_mean: float | None,
    ) -> np.ndarray:
        cp = self._cp
        try:
            calibrated = cp.asarray(frame, dtype=cp.float32).copy()
            gpu_bias = None if bias is None else cp.asarray(bias, dtype=cp.float32)
            if dark is not None and not dark_bias_subtracted:
                calibrated -= cp.asarray(dark, dtype=cp.float32)
            else:
                if gpu_bias is not None:
                    calibrated -= gpu_bias
                if dark is not None:
                    calibrated -= cp.asarray(dark, dtype=cp.float32)

            if flat is not None:
                if flat_mean is None:
                    raise BackendError(
                        "Flat calibration is missing its normalization mean."
                    )
                corrected_flat = cp.asarray(flat, dtype=cp.float32)
                if gpu_bias is not None:
                    corrected_flat -= gpu_bias
                valid = cp.isfinite(corrected_flat) & (corrected_flat > 0)
                valid &= cp.isfinite(calibrated)
                safe_flat = cp.where(valid, corrected_flat, 1)
                result = calibrated * flat_mean / safe_flat
                return cp.asnumpy(
                    cp.where(valid, result, cp.nan).astype(cp.float32, copy=False)
                )
            return cp.asnumpy(calibrated)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("frame calibration", exc) from exc

    def finish(self, accumulator: tuple[Any, Any]) -> np.ndarray:
        cp = self._cp
        total, count = accumulator
        try:
            valid = count != 0
            safe_count = cp.where(valid, count, 1)
            result = total / safe_count
            out_host = cp.asnumpy(
                cp.where(valid, result, cp.nan).astype(cp.float32, copy=False)
            )
            valid_host = cp.asnumpy(valid)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("tile finalization", exc) from exc
        # The guards run outside the try block so that a StackError raised
        # by assert_no_nans (a RuntimeError subclass) is not swallowed by
        # the CUDA error translation below.
        if assert_no_nans is not None:
            # Edge pixels with zero samples are legitimately NaN; only the
            # accumulated region must be finite.
            assert_no_nans(out_host[valid_host], where="cuda-tile-finalize")
        if clamp_float32 is not None:
            # The accumulator sums non-negative counts, so its mean must be
            # non-negative. Clamp the finite region only, keeping NaN as the
            # "no samples" marker.
            out_host[valid_host] = clamp_float32(
                out_host[valid_host], lo=0.0, hi=None
            )
        return out_host

    def median(self, frames: np.ndarray) -> np.ndarray:
        try:
            gpu_frames = self._cp.asarray(frames, dtype=self._cp.float32)
            result = self._cp.nanmedian(gpu_frames, axis=0)
            return self._cp.asnumpy(result).astype(np.float32, copy=False)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("median combination", exc) from exc

    def winsorized_sigma_stack(
        self,
        frames: np.ndarray,
        *,
        sigma_low: float,
        sigma_high: float,
    ) -> np.ndarray:
        try:
            gpu_frames = self._cp.asarray(frames, dtype=self._cp.float32)
            result = _winsorized_sigma_stack(
                self._cp,
                gpu_frames,
                sigma_low=sigma_low,
                sigma_high=sigma_high,
            )
            return self._cp.asnumpy(result)
        except BackendError:
            raise
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("Winsorized sigma stacking", exc) from exc

    def weighted_sigma_clip(
        self,
        frames: np.ndarray,
        weights: np.ndarray,
        *,
        sigma_low: float = 3.0,
        sigma_high: float = 3.0,
    ) -> np.ndarray:
        """Weighted sigma clip on CUDA (device-resident hot loop).

        Same semantics as the CPU method; the median/MAD statistics are
        computed with the sort-based device median (NaN→inf) so the whole
        per-pixel loop stays on the GPU.  Falls back to the CPU reference
        only through the caller's normal backend selection; OOM surfaces
        as :class:`CudaOutOfMemoryError`.
        """
        frames, weights = _validate_weighted_sigma_clip_inputs(frames, weights)
        try:
            return _weighted_sigma_clip_gpu(
                self._cp,
                frames,
                weights,
                sigma_low=sigma_low,
                sigma_high=sigma_high,
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("weighted sigma clipping", exc) from exc

    def opt_wmean_combine(
        self,
        frames: np.ndarray,
        *,
        kappa: float = 4.0,
        gain: float = 1.0,
        bias: float = 0.0,
        read_noise: float = 0.0,
        rejection_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Winsorized optimal weighted mean on CUDA (device-resident).

        Device twin of ``_OptWMeanTileCombiner.run``'s statistic block:
        per-pixel median + 1.4826*MAD from the sort-based device median
        (NaN→inf sentinel), winsorized replacement outside ``median ± kappa
        * scale`` (count preserved), then the inverse-variance weighted mean
        with ``sigma^2 = read_noise^2 + gain * (level + bias)`` where
        ``level`` is the winsorized median (1/3 sort passes, same semantics
        as the CPU path).  Returns ``(combined, rejected, finite_total)``;
        when ``rejection_mask`` is given it receives the per-sample winsorize
        flag (bit-identical semantics to the host combiner's mask).
        """
        cp = self._cp
        try:
            flat = np.asarray(frames, dtype=np.float32).reshape(frames.shape[0], -1)
            gpu = cp.asarray(flat, dtype=cp.float32)
            finite = cp.isfinite(gpu)
            work = cp.where(finite, gpu, cp.inf).astype(cp.float32, copy=False)
            work.sort(axis=0)
            counts = finite.sum(axis=0, dtype=cp.intp)
            idx_lo = cp.maximum((counts - 1) // 2, 0)[None].astype(cp.intp)
            idx_hi = (counts // 2)[None].astype(cp.intp)
            lo = cp.take_along_axis(work, idx_lo, axis=0)[0]
            hi = cp.take_along_axis(work, idx_hi, axis=0)[0]
            median = cp.where(counts > 0, 0.5 * (lo + hi), cp.nan).astype(cp.float32)
            dev = cp.abs(gpu - median)
            finite_dev = cp.isfinite(dev)
            work_dev = cp.where(finite_dev, dev, cp.inf).astype(cp.float32, copy=False)
            work_dev.sort(axis=0)
            counts_dev = finite_dev.sum(axis=0, dtype=cp.intp)
            idx_lo_d = cp.maximum((counts_dev - 1) // 2, 0)[None].astype(cp.intp)
            idx_hi_d = (counts_dev // 2)[None].astype(cp.intp)
            lo_d = cp.take_along_axis(work_dev, idx_lo_d, axis=0)[0]
            hi_d = cp.take_along_axis(work_dev, idx_hi_d, axis=0)[0]
            scale = 1.4826 * cp.where(
                counts_dev > 0, 0.5 * (lo_d + hi_d), cp.nan
            )
            scale = cp.maximum(scale, 1e-6)
            lower = median - kappa * scale
            upper = median + kappa * scale
            clipped = cp.where(finite, cp.clip(gpu, lower, upper), cp.nan)
            rejected = finite & ((gpu < lower) | (gpu > upper))
            rejected_count = int(rejected.sum().item())
            finite_total = int(finite.sum().item())
            if rejection_mask is not None:
                rejection_mask[...] = cp.asnumpy(rejected).reshape(rejection_mask.shape)
            if gain == 0.0 and read_noise == 0.0:
                weights = cp.ones_like(clipped, dtype=cp.float32)
            else:
                work_c = cp.where(cp.isfinite(clipped), clipped, cp.inf).astype(
                    cp.float32, copy=False
                )
                work_c.sort(axis=0)
                counts_c = cp.isfinite(clipped).sum(axis=0, dtype=cp.intp)
                idx_lo_c = cp.maximum((counts_c - 1) // 2, 0)[None].astype(cp.intp)
                idx_hi_c = (counts_c // 2)[None].astype(cp.intp)
                lo_c = cp.take_along_axis(work_c, idx_lo_c, axis=0)[0]
                hi_c = cp.take_along_axis(work_c, idx_hi_c, axis=0)[0]
                level = cp.where(counts_c > 0, 0.5 * (lo_c + hi_c), cp.nan)
                raw_var = read_noise**2 + gain * cp.maximum(level + bias, 0.0)
                floor = max(read_noise**2, gain * 1e-6)
                var = cp.maximum(raw_var, floor)
                weights = cp.broadcast_to(
                    (1.0 / var)[None, :], clipped.shape
                )
            total = cp.sum(
                cp.where(finite, clipped * weights, 0.0), axis=0, dtype=cp.float64
            )
            wsum = cp.sum(cp.where(finite, weights, 0.0), axis=0, dtype=cp.float64)
            combined = cp.where(counts > 0, total / cp.maximum(wsum, 1e-12), cp.nan)
            return cp.asnumpy(combined).reshape(frames.shape[1:]).astype(np.float32), rejected_count, finite_total
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("opt_wmean combine", exc) from exc

    def opt_wmean_combine_device(
        self,
        frames_device: Any,
        *,
        kappa: float = 4.0,
        gain: float = 1.0,
        bias: float = 0.0,
        read_noise: float = 0.0,
    ) -> tuple[Any, int, int]:
        """Winsorized optimal weighted mean of a *device* frame buffer.

        Semi-fused buffered path (card 39 §2.1): identical body to
        :meth:`opt_wmean_combine` (NaN→inf sort, winsorize, PCD weights,
        float64 sums) minus the host-forcing ``np.asarray`` guard and the
        final D2H — the combined tile stays on the device.  Rejection-mask
        sidecars are unsupported here (loud :class:`BackendError`; the
        caller keeps the host path when a sidecar is requested).
        Returns ``(combined_device, rejected, finite_total)``.
        """
        cp = self._cp
        if not isinstance(frames_device, cp.ndarray):
            raise BackendError(
                "opt_wmean_combine_device requires a device (cupy) buffer."
            )
        try:
            flat = frames_device.reshape(frames_device.shape[0], -1)
            gpu = flat.astype(cp.float32, copy=False)
            finite = cp.isfinite(gpu)
            work = cp.where(finite, gpu, cp.inf).astype(cp.float32, copy=False)
            work.sort(axis=0)
            counts = finite.sum(axis=0, dtype=cp.intp)
            idx_lo = cp.maximum((counts - 1) // 2, 0)[None].astype(cp.intp)
            idx_hi = (counts // 2)[None].astype(cp.intp)
            lo = cp.take_along_axis(work, idx_lo, axis=0)[0]
            hi = cp.take_along_axis(work, idx_hi, axis=0)[0]
            median = cp.where(counts > 0, 0.5 * (lo + hi), cp.nan).astype(cp.float32)
            dev = cp.abs(gpu - median)
            finite_dev = cp.isfinite(dev)
            work_dev = cp.where(finite_dev, dev, cp.inf).astype(cp.float32, copy=False)
            work_dev.sort(axis=0)
            counts_dev = finite_dev.sum(axis=0, dtype=cp.intp)
            idx_lo_d = cp.maximum((counts_dev - 1) // 2, 0)[None].astype(cp.intp)
            idx_hi_d = (counts_dev // 2)[None].astype(cp.intp)
            lo_d = cp.take_along_axis(work_dev, idx_lo_d, axis=0)[0]
            hi_d = cp.take_along_axis(work_dev, idx_hi_d, axis=0)[0]
            scale = 1.4826 * cp.where(
                counts_dev > 0, 0.5 * (lo_d + hi_d), cp.nan
            )
            scale = cp.maximum(scale, 1e-6)
            lower = median - kappa * scale
            upper = median + kappa * scale
            clipped = cp.where(finite, cp.clip(gpu, lower, upper), cp.nan)
            rejected = finite & ((gpu < lower) | (gpu > upper))
            rejected_count = int(rejected.sum().item())
            finite_total = int(finite.sum().item())
            if gain == 0.0 and read_noise == 0.0:
                weights = cp.ones_like(clipped, dtype=cp.float32)
            else:
                work_c = cp.where(cp.isfinite(clipped), clipped, cp.inf).astype(
                    cp.float32, copy=False
                )
                work_c.sort(axis=0)
                counts_c = cp.isfinite(clipped).sum(axis=0, dtype=cp.intp)
                idx_lo_c = cp.maximum((counts_c - 1) // 2, 0)[None].astype(cp.intp)
                idx_hi_c = (counts_c // 2)[None].astype(cp.intp)
                lo_c = cp.take_along_axis(work_c, idx_lo_c, axis=0)[0]
                hi_c = cp.take_along_axis(work_c, idx_hi_c, axis=0)[0]
                level = cp.where(counts_c > 0, 0.5 * (lo_c + hi_c), cp.nan)
                raw_var = read_noise**2 + gain * cp.maximum(level + bias, 0.0)
                floor = max(read_noise**2, gain * 1e-6)
                var = cp.maximum(raw_var, floor)
                weights = cp.broadcast_to(
                    (1.0 / var)[None, :], clipped.shape
                )
            total = cp.sum(
                cp.where(finite, clipped * weights, 0.0), axis=0, dtype=cp.float64
            )
            wsum = cp.sum(cp.where(finite, weights, 0.0), axis=0, dtype=cp.float64)
            combined = cp.where(counts > 0, total / cp.maximum(wsum, 1e-12), cp.nan)
            combined = combined.reshape(frames_device.shape[1:]).astype(cp.float32)
            return combined, rejected_count, finite_total
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("opt_wmean device combine", exc) from exc

    def release(self, accumulator: Any) -> None:
        del accumulator
        try:
            self._device.synchronize()
        except RuntimeError as exc:
            raise _cuda_operation_error("synchronization", exc) from exc

    def available_memory(self) -> int:
        try:
            free_bytes, _ = self._device.mem_info
            return min(int(free_bytes), self._memory_limit_bytes)
        except RuntimeError as exc:
            raise _cuda_operation_error("memory query", exc) from exc


def create_backend(name: str) -> CpuBackend | CudaBackend:
    if name == "cpu":
        return CpuBackend()
    if name == "cuda":
        return CudaBackend()
    raise BackendError(f"Unsupported processing backend: {name}")
