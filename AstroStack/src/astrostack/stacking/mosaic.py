"""AP-35b: Expanded-Canvas Mosaic Compositor with Smooth Border Feather & Coverage Map.

Computes the exact union bounding box across all frame homographies (or Astropy WCS
mappings), warps each frame onto the expanded canvas without cropping the outer Seestar
2x2/NxM mosaic tiles, blends seams via distance-from-edge feather weights, and emits
an integer ``coverage`` map alongside the NaN-safe output mosaic.

Non-mosaic default stacking routes never enter this module (zero regression impact).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from astrostack.errors import StackError

DEFAULT_FEATHER_PX = 48
DEFAULT_MAX_CANVAS_SIDE = 16384


@dataclass(frozen=True)
class MosaicBounds:
    """Union canvas geometry in reference-frame pixel coordinates."""

    x_min: int
    y_min: int
    width: int
    height: int
    offset_matrix: np.ndarray  # 3x3 translation T(-x_min, -y_min)


@dataclass(frozen=True)
class MosaicResult:
    """Expanded-canvas mosaic output."""

    image: np.ndarray  # (H, W) or (3, H, W) float32; NaN where coverage == 0
    coverage: np.ndarray  # (H, W) int32 frame count per pixel
    weight_map: np.ndarray  # (H, W) float32 summed feather weights
    bounds: MosaicBounds


def homography_from_wcs(src_wcs: Any, ref_wcs: Any, src_shape: tuple[int, int]) -> np.ndarray:
    """Fit an exact 3x3 homography mapping ``src_wcs`` pixels -> ``ref_wcs`` pixels."""
    h, w = int(src_shape[0]), int(src_shape[1])
    pts_src = np.array(
        [
            [0.0, 0.0],
            [w - 1.0, 0.0],
            [w - 1.0, h - 1.0],
            [0.0, h - 1.0],
            [(w - 1.0) * 0.5, (h - 1.0) * 0.5],
        ],
        dtype=np.float64,
    )
    sky = src_wcs.all_pix2world(pts_src, 0)
    pts_ref = np.asarray(ref_wcs.all_world2pix(sky, 0), dtype=np.float64)
    H, _ = cv2.findHomography(pts_src, pts_ref, method=0)
    if H is None or not np.all(np.isfinite(H)):
        raise StackError("homography_from_wcs: failed to fit finite 3x3 transform")
    return H.astype(np.float64)


def compute_union_bounds(
    shapes: Sequence[tuple[int, int]],
    homographies: Sequence[np.ndarray],
    *,
    max_canvas_side: int = DEFAULT_MAX_CANVAS_SIDE,
) -> MosaicBounds:
    """Compute union bounding box across all transformed frame corners."""
    if not shapes or len(shapes) != len(homographies):
        raise StackError("compute_union_bounds requires non-empty matching shapes and homographies")

    xs: list[float] = []
    ys: list[float] = []
    for (h, w), H in zip(shapes, homographies):
        H_arr = np.asarray(H, dtype=np.float64)
        if H_arr.shape != (3, 3) or not np.all(np.isfinite(H_arr)):
            raise StackError(f"Invalid 3x3 homography: {H_arr.shape}")
        corners = np.array(
            [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]],
            dtype=np.float64,
        )
        warped = (H_arr @ corners.T).T
        if np.any(np.abs(warped[:, 2]) < 1e-8):
            raise StackError("Degenerate homography w ~ 0 at frame corner")
        px = warped[:, 0] / warped[:, 2]
        py = warped[:, 1] / warped[:, 2]
        if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
            raise StackError("Non-finite projected mosaic corner")
        xs.extend(px.tolist())
        ys.extend(py.tolist())

    x_min = int(math.floor(min(xs)))
    y_min = int(math.floor(min(ys)))
    x_max = int(math.ceil(max(xs))) + 1
    y_max = int(math.ceil(max(ys))) + 1
    out_w = max(1, x_max - x_min)
    out_h = max(1, y_max - y_min)
    if out_w > int(max_canvas_side) or out_h > int(max_canvas_side):
        raise StackError(
            f"Expanded mosaic canvas ({out_w}x{out_h}) exceeds max_canvas_side={max_canvas_side}"
        )
    offset = np.array(
        [[1.0, 0.0, float(-x_min)], [0.0, 1.0, float(-y_min)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return MosaicBounds(
        x_min=x_min,
        y_min=y_min,
        width=out_w,
        height=out_h,
        offset_matrix=offset,
    )


def make_feather_weight_map(height: int, width: int, feather_px: int = DEFAULT_FEATHER_PX) -> np.ndarray:
    """Create smooth ``[0, 1]`` cosine-tapered border weight map of shape ``(H, W)``."""
    f = max(1, int(feather_px))
    dy = np.minimum(np.arange(height, dtype=np.float32), (height - 1) - np.arange(height, dtype=np.float32)) + 1.0
    dx = np.minimum(np.arange(width, dtype=np.float32), (width - 1) - np.arange(width, dtype=np.float32)) + 1.0
    wy = 0.5 * (1.0 - np.cos(np.pi * np.clip(dy / float(f), 0.0, 1.0)))
    wx = 0.5 * (1.0 - np.cos(np.pi * np.clip(dx / float(f), 0.0, 1.0)))
    return np.maximum(np.outer(wy, wx), 1e-4).astype(np.float32)


def compose_expanded_mosaic(
    frames: Sequence[np.ndarray],
    homographies: Sequence[np.ndarray],
    *,
    feather_px: int = DEFAULT_FEATHER_PX,
    max_canvas_side: int = DEFAULT_MAX_CANVAS_SIDE,
) -> MosaicResult:
    """Warp and feather-blend ``(H, W)`` or channels-first ``(3, H, W)`` frames onto union canvas."""
    if not frames or len(frames) != len(homographies):
        raise StackError("compose_expanded_mosaic requires non-empty matching frames and homographies")

    norm_frames: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    is_rgb = False
    for idx, raw in enumerate(frames):
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 2:
            if idx > 0 and is_rgb:
                raise StackError("Mixed 2D/3D frames in compose_expanded_mosaic")
            shapes.append((arr.shape[0], arr.shape[1]))
            norm_frames.append(arr)
        elif arr.ndim == 3 and arr.shape[0] == 3:
            if idx > 0 and not is_rgb:
                raise StackError("Mixed 2D/3D frames in compose_expanded_mosaic")
            is_rgb = True
            shapes.append((arr.shape[1], arr.shape[2]))
            norm_frames.append(arr)
        else:
            raise StackError(f"Expected (H, W) or (3, H, W) frame, got {arr.shape}")

    bounds = compute_union_bounds(shapes, homographies, max_canvas_side=max_canvas_side)
    out_h, out_w = bounds.height, bounds.width
    weight_sum = np.zeros((out_h, out_w), dtype=np.float32)
    coverage = np.zeros((out_h, out_w), dtype=np.int32)
    accum = (
        np.zeros((3, out_h, out_w), dtype=np.float32)
        if is_rgb
        else np.zeros((out_h, out_w), dtype=np.float32)
    )

    for arr, H in zip(norm_frames, homographies):
        h, w = (arr.shape[1], arr.shape[2]) if is_rgb else arr.shape
        M = (bounds.offset_matrix @ np.asarray(H, dtype=np.float64)).astype(np.float64)
        base_w = make_feather_weight_map(h, w, feather_px=feather_px)
        valid_src = (np.all(np.isfinite(arr), axis=0) if is_rgb else np.isfinite(arr)).astype(np.float32)
        w_src = base_w * valid_src

        warped_w = cv2.warpPerspective(
            w_src, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        warped_mask = cv2.warpPerspective(
            valid_src, M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        cov_hit = (warped_mask > 0.5) & (warped_w > 0.0)
        coverage[cov_hit] += 1
        weight_sum += np.where(cov_hit, warped_w, 0.0)

        if is_rgb:
            for c in range(3):
                ch_clean = np.nan_to_num(arr[c], nan=0.0).astype(np.float32) * w_src
                warped_c = cv2.warpPerspective(
                    ch_clean, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                )
                accum[c] += np.where(cov_hit, warped_c, 0.0)
        else:
            clean = np.nan_to_num(arr, nan=0.0).astype(np.float32) * w_src
            warped_p = cv2.warpPerspective(
                clean, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            accum += np.where(cov_hit, warped_p, 0.0)

    covered = coverage > 0
    if is_rgb:
        out_img = np.full((3, out_h, out_w), np.nan, dtype=np.float32)
        for c in range(3):
            out_img[c, covered] = accum[c, covered] / np.maximum(weight_sum[covered], 1e-8)
    else:
        out_img = np.full((out_h, out_w), np.nan, dtype=np.float32)
        out_img[covered] = accum[covered] / np.maximum(weight_sum[covered], 1e-8)

    return MosaicResult(
        image=out_img,
        coverage=coverage,
        weight_map=weight_sum,
        bounds=bounds,
    )
