r"""Fair rivals on a supersampled grid, built with cv2 (what Siril calls).

Every helper here exists to answer one question without cheating: *at the same
output pixel size*, which kernel reconstructs the known truth better?  The
tempting shortcut — nearest-upsample the native-scale answer — is a lie at
``S = 2``: it multiplies the summed flux by ``S^2`` (+300 %) and leaves the PSF
width in the wrong unit, and it was measured doing exactly that before this
module existed.
"""

from __future__ import annotations

import numpy as np

from zephyr.types import WarpConfig, ZephyrError
from zephyr.weno import warp_resample

__all__ = ["CLAMPING_FACTOR", "warp_to_grid", "warp_to_grid_siril",
           "zephyr_warp_to_grid"]

CLAMPING_FACTOR = 0.98          # siril-master/src/opencv/opencv.cpp:56


def _cv2():
    try:
        import cv2
    except Exception as exc:  # pragma: no cover
        raise ZephyrError(f"the supersampled rivals need OpenCV: {exc}") from exc
    return cv2


def _grid(frame_shape, scale):
    return (int(round(frame_shape[0] * scale)), int(round(frame_shape[1] * scale)))


def warp_to_grid(frame, ax, ay, scale, flags="lanczos4", border="replicate"):
    """cv2 resample onto the ``scale``-times grid: the rival at equal pixel size.

    ``ax, ay`` is the *applied* content displacement in input pixels, so the
    src->dst matrix is ``[[S, 0, S*ax], [0, S, S*ay]]`` — the same construction
    Siril uses in ``cvPrepareH`` (``opencv.cpp:509``), where the output scale is
    folded into the homography before the warp.
    """
    cv2 = _cv2()
    flags_map = {
        "lanczos4": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC,
        "linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA,
        "nearest": cv2.INTER_NEAREST,
    }
    if flags not in flags_map:
        raise ZephyrError(f"unknown interpolation {flags!r}; want one of {sorted(flags_map)}")
    out = _grid(frame.shape, scale)
    m = np.array([[scale, 0.0, scale * ax], [0.0, scale, scale * ay]], dtype=np.float64)
    bm = cv2.BORDER_REPLICATE if border == "replicate" else cv2.BORDER_CONSTANT
    dst = np.zeros(out, np.float32)
    cv2.warpAffine(np.ascontiguousarray(frame, np.float32), m, (out[1], out[0]),
                   flags=flags_map[flags], borderMode=bm, dst=dst)
    return dst.astype(np.float64)


def warp_to_grid_siril(frame, ax, ay, scale, factor=CLAMPING_FACTOR):
    """Siril's shipped default at ``S > 1``: Lanczos-4 + AREA guide + 0.98 + 3x3 dilate.

    Transcription of ``cvTransformImage`` (``opencv.cpp:521-546``) with the
    scale folded into ``H`` — the clamp runs on the *output* grid, exactly as it
    does in the product.
    """
    cv2 = _cv2()
    out = _grid(frame.shape, scale)
    f32 = np.ascontiguousarray(frame, np.float32)
    res = warp_to_grid(frame, ax, ay, scale, "lanczos4")
    guide = warp_to_grid(frame, ax, ay, scale, "area")
    mask = res < guide * factor
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(np.uint8(mask), element).astype(bool)
    out_arr = np.where(mask, guide, res)
    del f32
    return out_arr


def zephyr_warp_to_grid(frame, ax, ay, scale, cfg: WarpConfig | None = None):
    """ZEPHYR stage 1 on the same grid: one flux-conserving box resample.

    Uses the same 7-cell FV-WENO6 kernel as the native-scale path, so the
    comparison with ``warp_to_grid_siril`` is kernel-vs-kernel at equal pixel
    size, not upsampling-method-vs-upsampling-method.
    """
    h, w = frame.shape
    oh, ow = _grid((h, w), scale)
    # output cell X covers input [ (X - S*ax)/S ... ] -> centre (X/S) - ax
    uu = (np.arange(ow, dtype=np.float64) / scale - ax)[None, :]
    vv = (np.arange(oh, dtype=np.float64) / scale - ay)[:, None]
    uu = np.broadcast_to(uu, (oh, ow))
    vv = np.broadcast_to(vv, (oh, ow))
    return warp_resample(np.asarray(frame, dtype=np.float64), uu, vv,
                         cfg or WarpConfig(block_rows=64))
