"""Composable, validated operations for bounded FITS image tiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence

import numpy as np

from astrostack.errors import StackError


@dataclass(frozen=True)
class TileRegion:
    image_shape: tuple[int, int]
    y_start: int
    y_end: int
    x_start: int = 0
    x_end: int | None = None

    def __post_init__(self) -> None:
        height, width = self.image_shape
        x_end = width if self.x_end is None else self.x_end
        if height < 1 or width < 1:
            raise StackError("Tile image dimensions must be positive.")
        if self.y_start < 0 or self.y_end <= self.y_start or self.y_end > height:
            raise StackError(
                f"Tile rows {self.y_start}:{self.y_end} are outside image "
                f"height {height}."
            )
        if self.x_start < 0 or x_end <= self.x_start or x_end > width:
            raise StackError(
                f"Tile columns {self.x_start}:{x_end} are outside image "
                f"width {width}."
            )
        object.__setattr__(self, "x_end", x_end)

    @property
    def shape(self) -> tuple[int, int]:
        return self.y_end - self.y_start, self.x_end - self.x_start


TileTransform = Callable[[np.ndarray, TileRegion], np.ndarray]


def _validate_tile(
    data: np.ndarray,
    region: TileRegion,
    *,
    operation_name: str,
    is_result: bool = False,
) -> None:
    action = "returned" if is_result else "received"
    if not isinstance(data, np.ndarray) or data.ndim not in (2, 3):
        raise StackError(
            f"Tile operation {operation_name!r} {action} an invalid image array."
        )
    if data.shape[:2] != region.shape:
        detail = (
            f"changed the tile's spatial shape to {data.shape}"
            if is_result
            else f"received shape {data.shape}"
        )
        raise StackError(
            f"Tile operation {operation_name!r} {detail}; expected spatial "
            f"shape {region.shape}."
        )
    if not np.issubdtype(data.dtype, np.floating):
        detail = (
            f"returned non-floating data with dtype {data.dtype}"
            if is_result
            else f"requires floating-point data; received {data.dtype}"
        )
        raise StackError(
            f"Tile operation {operation_name!r} {detail}."
        )


@dataclass(frozen=True)
class TileOperation:
    name: str
    transform: TileTransform
    output_region: TileRegion | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise StackError("Tile operation names must not be empty.")


@dataclass(frozen=True)
class TilePipeline:
    operations: Sequence[TileOperation]

    def run(
        self,
        data: np.ndarray,
        region: TileRegion,
        *,
        expected_shape: tuple[int, ...],
    ) -> np.ndarray:
        current = data
        current_region = region
        _validate_tile(current, current_region, operation_name="pipeline input")
        for operation in self.operations:
            result = operation.transform(current, current_region)
            next_region = operation.output_region or current_region
            _validate_tile(
                result,
                next_region,
                operation_name=operation.name,
                is_result=True,
            )
            current = result
            current_region = next_region

        if current.shape != expected_shape:
            operation_name = (
                self.operations[-1].name if self.operations else "pipeline input"
            )
            raise StackError(
                f"Tile operation {operation_name!r} produced shape "
                f"{current.shape}; expected {expected_shape}."
            )
        return current


class TileAccumulationBackend(Protocol):
    """Required accumulation surface; optional batched variants exist too.

    Backends may additionally provide ``recommended_batch_size(shape)`` and
    ``add_frame_batch`` / ``add_moment_batch`` (getattr-optional, like the
    mean branch uses). The batched variants must be pure performance
    wrappers of the per-frame methods — identical statistics, only fewer
    H2D transfers and a different float64 summation grouping.
    """

    def create_accumulator(self, shape: tuple[int, ...]) -> Any: ...

    def add_frame(self, accumulator: Any, frame: np.ndarray) -> None: ...

    def finish(self, accumulator: Any) -> np.ndarray: ...

    def create_moment_accumulator(self, shape: tuple[int, ...]) -> Any: ...

    def add_moment_frame(
        self,
        accumulator: Any,
        frame: np.ndarray,
        *,
        center: np.ndarray | None,
        spread: np.ndarray | None,
        sigma_low: float,
        sigma_high: float,
    ) -> None: ...

    def finish_moments(self, accumulator: Any) -> tuple[np.ndarray, np.ndarray]: ...

    def winsorized_sigma_stack(
        self,
        frames: np.ndarray,
        *,
        sigma_low: float,
        sigma_high: float,
    ) -> np.ndarray: ...

    def release(self, accumulator: Any) -> None: ...


@dataclass(frozen=True)
class TileStacker:
    backend: TileAccumulationBackend
    method: str = "mean"
    sigma_low: float = 3.0
    sigma_high: float = 3.0
    sigma_iterations: int = 3

    def __post_init__(self) -> None:
        if self.method not in {"mean", "sigma-clip", "winsorized-sigma"}:
            raise StackError(f"Unsupported tile stack method: {self.method!r}.")
        if (
            not np.isfinite(self.sigma_low)
            or not np.isfinite(self.sigma_high)
            or self.sigma_low <= 0
            or self.sigma_high <= 0
        ):
            raise StackError("Sigma-clipping thresholds must be finite and positive.")
        if self.method == "sigma-clip" and self.sigma_iterations < 1:
            raise StackError("Sigma-clipping iterations must be at least 1.")

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
    ) -> np.ndarray:
        if self.method == "mean":
            accumulator = self.backend.create_accumulator(shape)
            try:
                frames = []
                batch_size = max(
                    1,
                    int(
                        getattr(
                            self.backend,
                            "recommended_batch_size",
                            lambda _shape: 1,
                        )(shape)
                    ),
                )
                add_batch = getattr(self.backend, "add_frame_batch", None)
                for frame in frame_tiles():
                    _validate_stack_frame(frame, shape)
                    frames.append(frame)
                    if add_batch is not None and len(frames) >= batch_size:
                        add_batch(
                            accumulator,
                            np.stack(frames, axis=0).astype(np.float32, copy=False),
                        )
                        frames.clear()
                    elif add_batch is None:
                        self.backend.add_frame(accumulator, frames.pop())
                if add_batch is not None and frames:
                    add_batch(
                        accumulator,
                        np.stack(frames, axis=0).astype(np.float32, copy=False),
                    )
                return self.backend.finish(accumulator)
            finally:
                self.backend.release(accumulator)

        if self.method == "winsorized-sigma":
            if frame_count is None or frame_count < 3:
                raise StackError(
                    "Winsorized sigma clipping requires at least 3 frames."
                )
            try:
                frames = np.empty((frame_count, *shape), dtype=np.float32)
            except MemoryError as exc:
                raise StackError(
                    "Insufficient host memory for a Winsorized tile; reduce "
                    "--tile-mb or choose another combination method."
                ) from exc
            received = 0
            for index, frame in enumerate(frame_tiles()):
                if index >= frame_count:
                    raise StackError(
                        "Frame-tile source returned more frames than expected."
                    )
                _validate_stack_frame(frame, shape)
                frames[index] = frame
                received += 1
            if received != frame_count:
                raise StackError(
                    f"Frame-tile source returned {received} frames; "
                    f"expected {frame_count}."
                )
            return self.backend.winsorized_sigma_stack(
                frames,
                sigma_low=self.sigma_low,
                sigma_high=self.sigma_high,
            )

        # Sigma-clip runs the same iterative global-moment loop on every
        # backend: each pass streams the full frame-tile source exactly
        # once against the previous pass's *global* per-pixel moments
        # (``sigma_iterations + 1`` passes; pass 0 accumulates unclipped).
        # frame_tiles() is consumed strictly sequentially — a pass's
        # generator is drained before the next pass creates a new one —
        # which the fits_stack saturation counting and band bookkeeping
        # depend on. Backends may opt into batched accumulation
        # (``add_moment_batch`` sized via ``recommended_batch_size``):
        # batching changes only the transfer efficiency and the float64
        # summation grouping, never the rejection statistics. There is
        # deliberately no batch-local (per-batch median/MAD) shortcut:
        # clipping against a subset of frames is a different estimator
        # and diverges from the CPU reference (frame partition must not
        # change what is rejected).
        add_moment_batch = getattr(self.backend, "add_moment_batch", None)
        batch_size = 1
        if add_moment_batch is not None:
            batch_size = max(
                1,
                int(
                    getattr(
                        self.backend,
                        "recommended_batch_size",
                        lambda _shape: 1,
                    )(shape)
                ),
            )
        center: np.ndarray | None = None
        spread: np.ndarray | None = None
        final_mean: np.ndarray | None = None
        for _iteration in range(self.sigma_iterations + 1):
            accumulator = self.backend.create_moment_accumulator(shape)
            try:
                if add_moment_batch is not None:
                    batches = _stacked_batches(frame_tiles(), batch_size, shape)
                    for batch in batches:
                        add_moment_batch(
                            accumulator,
                            batch,
                            center=center,
                            spread=spread,
                            sigma_low=self.sigma_low,
                            sigma_high=self.sigma_high,
                        )
                else:
                    for frame in frame_tiles():
                        _validate_stack_frame(frame, shape)
                        self.backend.add_moment_frame(
                            accumulator,
                            frame,
                            center=center,
                            spread=spread,
                            sigma_low=self.sigma_low,
                            sigma_high=self.sigma_high,
                        )
                center, spread = self.backend.finish_moments(accumulator)
                final_mean = center
            finally:
                self.backend.release(accumulator)
        if final_mean is None:
            raise StackError("Sigma-clipping did not produce stack statistics.")
        return final_mean


def _stacked_batches(
    frame_tiles: Iterable[np.ndarray],
    batch_size: int,
    shape: tuple[int, ...],
) -> Iterator[np.ndarray]:
    """Group validated frame tiles into stacked float32 host batches.

    Frames are validated as they stream through, so a source yielding a
    bad tile fails exactly where the per-frame path would. The iterable is
    consumed lazily and fully by the caller's loop.
    """
    batch: list[np.ndarray] = []
    for frame in frame_tiles:
        _validate_stack_frame(frame, shape)
        batch.append(frame)
        if len(batch) >= batch_size:
            yield np.stack(batch, axis=0).astype(np.float32, copy=False)
            batch.clear()
    if batch:
        yield np.stack(batch, axis=0).astype(np.float32, copy=False)


def _validate_stack_frame(frame: np.ndarray, shape: tuple[int, ...]) -> None:
    if not isinstance(frame, np.ndarray) or frame.shape != shape:
        actual = getattr(frame, "shape", None)
        raise StackError(
            f"Stack frame tile has shape {actual}; expected {shape}."
        )
    if not np.issubdtype(frame.dtype, np.floating):
        raise StackError(
            f"Stack frame tiles must use floating-point data; received {frame.dtype}."
        )
