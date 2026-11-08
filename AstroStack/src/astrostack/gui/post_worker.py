"""Preview-time post-processing: background-model preview + CLAHE.

Runs the SAME background surface fitter as the FITS writer, but keeps the
result in memory for display.  The FITS on disk is never touched: Run writes
it, Preview only shows what Run would do.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def preview_postprocessed(
    path: Path,
    *,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    mtf_midtones: float = 0.12,
    cfa_pattern_override: str | None = None,
    ghs_d: float = 5.0,
    black_point: float = 0.0,
    scnr_amount: float = 0.0,
    starless: bool = False,
    starless_strength: float = 1.0,
    postprocess: dict | None = None,
    clahe: dict | None = None,
    max_dim: int = 2048,
    mono: bool = False,
    awb: bool = True,
    manual_lo_pct: float = 1.0,
    manual_hi_pct: float = 99.5,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> np.ndarray:
    """Render a uint8 display array with optional post-process preview."""
    from astrostack.gui.main_window import _load_fits_preview

    base_kwargs: dict = dict(
        stretch=stretch,
        asinh_q=asinh_q,
        mtf_midtones=mtf_midtones,
        cfa_pattern_override=cfa_pattern_override,
        ghs_d=ghs_d,
        black_point=black_point,
        scnr_amount=scnr_amount,
        starless=starless,
        starless_strength=starless_strength,
        mono=mono,
        awb=awb,
        manual_lo_pct=manual_lo_pct,
        manual_hi_pct=manual_hi_pct,
        ghs_b=ghs_b,
        ghs_lp=ghs_lp,
        ghs_hp=ghs_hp,
        rgb_blend=rgb_blend,
    )
    if not postprocess and not clahe:
        return _load_fits_preview(path, max_dim=max_dim, **base_kwargs)

    from astrostack.postprocess import preview_background_only

    bg_preview, _meta = preview_background_only(
        path,
        max_dim=max_dim,
        model=(postprocess or {}).get("model", "auto"),
        denoise=bool((postprocess or {}).get("denoise", False)),
        denoise_sigma=float((postprocess or {}).get("denoise_sigma", 0.5) or 0.5),
    )
    if clahe and bool(clahe.get("enabled", False)):
        bg_preview = _clahe_preview(bg_preview, float(clahe.get("clip", 2.5) or 2.5))

    from astrostack.gui.main_window import _array_to_qimage  # noqa: F401
    from astrostack.preview import fits_palette, render_display_uint8

    is_palette = bool(fits_palette(path))
    if is_palette:
        # Palette-mapped image: SCNR and background neutralization would
        # un-map the SII/Ha/OIII chemistry; force both off on this preview
        # path too.
        scnr_amount = 0.0

    return render_display_uint8(
        bg_preview,
        stretch=stretch,
        asinh_q=asinh_q,
        calibrate_color=not is_palette,
        scnr_amount=scnr_amount,
        black_point=black_point,
        starless=starless,
        starless_strength=starless_strength,
        ghs_d=ghs_d,
        ghs_b=ghs_b,
        ghs_lp=ghs_lp,
        ghs_hp=ghs_hp,
        rgb_blend=rgb_blend,
    )


def _clahe_preview(rgb: np.ndarray, clip: float) -> np.ndarray:
    """Display-only CLAHE on luminance (detail inspection, FITS untouched)."""
    import cv2

    arr = np.asarray(rgb, dtype=np.float32)
    mono = arr.ndim == 2
    if mono:
        lum = arr
    else:
        lum = (
            0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        ).astype(np.float32)
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return arr
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return arr
    scaled = np.clip((np.nan_to_num(lum, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    tile = cv2.createCLAHE(
        clipLimit=float(np.clip(clip, 1.0, 8.0)), tileGridSize=(8, 8)
    )
    enhanced = tile.apply((scaled * 255.0).astype(np.uint8)).astype(np.float32) / 255.0
    enhanced = enhanced * (hi - lo) + lo
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(lum > 1e-9, enhanced / np.maximum(lum, 1e-9), 0.0)
    if mono:
        return np.clip(gain * arr, lo, hi).astype(np.float32)
    return np.clip(arr * gain[..., None], lo, hi).astype(np.float32)
