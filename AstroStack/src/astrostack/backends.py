"""CPU and optional CUDA implementations of tile accumulation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np


class BackendError(RuntimeError):
    """Raised when a requested processing backend is unavailable."""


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
    return BackendError(f"CUDA {operation} failed: {detail}")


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
    ) -> None:
        total, square_total, count = accumulator
        valid = np.isfinite(frame)
        if center is not None and spread is not None:
            can_clip = np.isfinite(center) & np.isfinite(spread)
            lower = center - sigma_low * spread
            upper = center + sigma_high * spread
            valid &= ~can_clip | ((frame >= lower) & (frame <= upper))
        values = frame.astype(np.float64, copy=False)
        np.add(total, values, out=total, where=valid)
        np.add(square_total, values * values, out=square_total, where=valid)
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

    def release(self, accumulator: Any) -> None:
        del accumulator


class CudaBackend:
    name = "cuda"

    def __init__(self) -> None:
        try:
            import cupy as cp
        except ImportError as exc:
            raise BackendError(
                "CUDA was requested, but CuPy is not installed. Install the "
                "GPU extra with 'python -m pip install -e \".[gpu]\"' and "
                "ensure a compatible NVIDIA CUDA runtime is available."
            ) from exc

        try:
            device_count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise BackendError(f"CuPy could not initialize CUDA: {exc}") from exc
        if device_count < 1:
            raise BackendError("CUDA was requested, but no CUDA device was found.")

        self._cp = cp
        self._device = cp.cuda.Device()

    def create_accumulator(self, shape: tuple[int, ...]) -> tuple[Any, Any]:
        try:
            return (
                self._cp.zeros(shape, dtype=self._cp.float64),
                self._cp.zeros(shape, dtype=self._cp.uint32),
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("accumulator allocation", exc) from exc

    def add_frame(self, accumulator: tuple[Any, Any], frame: np.ndarray) -> None:
        cp = self._cp
        total, count = accumulator
        try:
            gpu_frame = cp.asarray(frame, dtype=cp.float32)
            valid = cp.isfinite(gpu_frame)
            cp.add(total, cp.where(valid, gpu_frame, 0), out=total)
            cp.add(count, valid.astype(cp.uint32), out=count)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("frame accumulation", exc) from exc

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
    ) -> None:
        cp = self._cp
        total, square_total, count = accumulator
        try:
            values = cp.asarray(frame, dtype=cp.float32)
            valid = cp.isfinite(values)
            if center is not None and spread is not None:
                gpu_center = cp.asarray(center, dtype=cp.float32)
                gpu_spread = cp.asarray(spread, dtype=cp.float32)
                can_clip = cp.isfinite(gpu_center) & cp.isfinite(gpu_spread)
                lower = gpu_center - sigma_low * gpu_spread
                upper = gpu_center + sigma_high * gpu_spread
                valid &= ~can_clip | ((values >= lower) & (values <= upper))
            values64 = values.astype(cp.float64)
            cp.add(total, cp.where(valid, values64, 0), out=total)
            cp.add(
                square_total,
                cp.where(valid, values64 * values64, 0),
                out=square_total,
            )
            cp.add(count, valid.astype(cp.uint32), out=count)
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping accumulation", exc) from exc

    def finish_moments(
        self,
        accumulator: tuple[Any, Any, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        cp = self._cp
        total, square_total, count = accumulator
        try:
            valid = count > 0
            safe_count = cp.where(valid, count, 1)
            mean = cp.where(valid, total / safe_count, cp.nan)
            variance = cp.where(valid, square_total / safe_count - mean * mean, 0)
            spread = cp.sqrt(cp.maximum(variance, 0))
            enough_samples = count >= 3
            mean = cp.where(enough_samples, mean, cp.nan)
            spread = cp.where(enough_samples, spread, cp.nan)
            return (
                cp.asnumpy(mean.astype(cp.float32)),
                cp.asnumpy(spread.astype(cp.float32)),
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("sigma-clipping statistics", exc) from exc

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
            return cp.asnumpy(
                cp.where(valid, result, cp.nan).astype(cp.float32, copy=False)
            )
        except (MemoryError, RuntimeError) as exc:
            raise _cuda_operation_error("tile finalization", exc) from exc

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

    def release(self, accumulator: Any) -> None:
        del accumulator
        try:
            self._device.synchronize()
        except RuntimeError as exc:
            raise _cuda_operation_error("synchronization", exc) from exc

    def available_memory(self) -> int:
        try:
            free_bytes, _ = self._device.mem_info
            return int(free_bytes)
        except RuntimeError as exc:
            raise _cuda_operation_error("memory query", exc) from exc


def create_backend(name: str) -> CpuBackend | CudaBackend:
    if name == "cpu":
        return CpuBackend()
    if name == "cuda":
        return CudaBackend()
    raise BackendError(f"Unsupported processing backend: {name}")
