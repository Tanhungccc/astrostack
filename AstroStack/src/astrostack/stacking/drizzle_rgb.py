"""Adapter: CFA-drizzled counts -> RGB (debayer exactly once).

The v2 drizzle core returns three CFA planes (each input pixel routed to
exactly one channel) on the supersampled grid.  To compare with an RGB
stacker or write a display file, the counts of each ``S x S`` output block
belonging to one input pixel are summed back to input resolution (counts
convention; ``S²`` output pixels each carry ``input/S²``), producing a CFA
mosaic, which is then debayered **once** with the normal AstroStack
debayer.  This is deliberately not a per-frame debayer: that is the whole
point of the raw-CFA path.
"""

from __future__ import annotations

import numpy as np

from astrostack.cfa import debayer_any_pattern
from astrostack.errors import StackError

__all__ = ["cfa_planes_to_rgb"]

_LAYOUT = {
    "RGGB": ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)),
    "GRBG": ((0, 0, 1), (0, 1, 0), (1, 0, 2), (1, 1, 1)),
    "BGGR": ((0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)),
    "GBRG": ((0, 0, 1), (0, 1, 2), (1, 0, 0), (1, 1, 1)),
}


def cfa_planes_to_rgb(
    data: np.ndarray,
    scale: float,
    pattern: str,
    *,
    units: str = "counts",
    debayer: str = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rgb_channels_first, mosaic)`` from CFA drizzle planes.

    ``data`` is ``(3, H*S, W*S)``; ``S`` must be an integer.  ``counts``
    sums each ``S x S`` block (conserves input counts); ``cps`` averages.
    ``debayer`` selects the CFA interpolation (``bilinear``/``vng``/
    ``rcd``); it runs once on the stacked mosaic, never per frame.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise StackError(f"expected (3, H*S, W*S), got {arr.shape}")
    if units not in {"counts", "cps"}:
        raise StackError(f"units must be counts/cps, got {units!r}")
    pattern = str(pattern).upper()
    if pattern not in _LAYOUT:
        raise StackError(f"unknown CFA pattern {pattern!r}")
    s = int(round(float(scale)))
    if s < 1 or abs(s - float(scale)) > 1e-6:
        raise StackError(f"adapter needs an integer drizzle scale, got {scale!r}")
    if s != 1:
        raise StackError(
            f"RGB output needs scale 1, got {scale!r}: summing an S x S block "
            "of a supersampled drizzle is a box filter that costs ~3% FWHM "
            "(measured 3.193 -> 3.115 px).  Drizzle at scale 1 for RGB, or "
            "write the CFA master at S>1."
        )
    h = arr.shape[1] // s
    w = arr.shape[2] // s
    if h < 2 or w < 2 or h % 2 or w % 2:
        raise StackError(
            f"CFA mosaic must be even and >=2, got {(h, w)} from {arr.shape}"
        )
    blocks = arr[:, : h * s, : w * s].reshape(3, h, s, w, s)
    finite = np.isfinite(blocks)
    if units == "counts":
        block_value = np.where(finite, blocks, 0.0).sum(axis=(2, 4))
    else:
        block_value = np.where(finite, blocks, np.nan).mean(axis=(2, 4))
    has_data = finite.any(axis=(0, 2, 4))

    yy, xx = np.mgrid[0:h, 0:w]
    layout = np.array([c for _, _, c in _LAYOUT[pattern]], dtype=np.int8).reshape(2, 2)
    channel = layout[yy % 2, xx % 2]
    mosaic = np.full((h, w), np.nan, dtype=np.float32)
    for c in range(3):
        sel = (channel == c) & has_data
        mosaic[sel] = block_value[c][sel].astype(np.float32)

    rgb = debayer_any_pattern(mosaic, pattern, method=debayer)
    return np.moveaxis(np.asarray(rgb, dtype=np.float32), -1, 0), mosaic
