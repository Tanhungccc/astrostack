"""AP-36a: Gamut-Ceiling À-Trous B3 Wavelet HDR Compression in CIE Lab.

Clean-room synthesis anchored to ``setiastrosuitepro`` ``wavescale_hdr.py``:
  1. Auto-engages on high-dynamic-range cores (e.g. M 42 Trapezium / M 31 core)
     where bright saturated cores coexist with faint outer nebulosity.
  2. Decomposes CIE ``L*`` with 5-scale separable à-trous B3-spline wavelets
     ``[1, 4, 6, 4, 1] / 16`` to compress macro-core dynamic range while
     preserving fine filament contrast.
  3. Finds the exact sRGB gamut ceiling ``L_max(a, b)`` via 12-step bisection
     on a ``4x4`` coarse grid -> ``3x3 erode`` -> Gaussian smooth -> upsample,
     then clamps the luminance update ``L' = L0 + g * (L_boost - L0)`` so
     ``0 %`` of pixels clip out of ``[0, 1]^3`` gamut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from astrostack.errors import StackError

_B3_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
_RGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_RGB_D65 = np.linalg.inv(_RGB_TO_XYZ_D65)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


@dataclass(frozen=True)
class WaveletHDRResult:
    """Result bundle from ``gamut_ceiling_wavelet_hdr``."""

    image: np.ndarray
    engaged: bool
    out_of_gamut_fraction: float
    core_fraction: float
    reason: str


def srgb_to_lab(rgb_hwc: np.ndarray) -> np.ndarray:
    """Convert ``[0, 1]`` sRGB ``(H, W, 3)`` to CIE Lab (``L* in [0, 100]``)."""
    arr = np.clip(np.asarray(rgb_hwc, dtype=np.float64), 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _RGB_TO_XYZ_D65.T
    xyz_n = xyz / _D65_WHITE[None, None, :]
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_srgb(lab_hwc: np.ndarray, *, clip: bool = True) -> np.ndarray:
    """Convert CIE Lab ``(H, W, 3)`` back to sRGB ``[0, 1]``."""
    lab = np.asarray(lab_hwc, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    xr = np.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa)

    xyz = np.stack([xr * _D65_WHITE[0], yr * _D65_WHITE[1], zr * _D65_WHITE[2]], axis=-1)
    lin = xyz @ _XYZ_TO_RGB_D65.T
    lin_pos = np.maximum(lin, 0.0)
    srgb = np.where(lin_pos <= 0.0031308, 12.92 * lin_pos, 1.055 * (lin_pos ** (1.0 / 2.4)) - 0.055)
    # Preserve negative-out-of-gamut sign for gamut-ceiling bisection when clip=False
    srgb = np.where(lin < 0.0, lin * 12.92, srgb)
    if clip:
        srgb = np.clip(srgb, 0.0, 1.0)
    return srgb.astype(np.float32)


def _atrous_step_1d(img: np.ndarray, step: int) -> np.ndarray:
    h, w = img.shape
    pad = 2 * step
    # Horizontal pass
    hp = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    horiz = (
        _B3_KERNEL[0] * hp[:, 0 : w]
        + _B3_KERNEL[1] * hp[:, step : step + w]
        + _B3_KERNEL[2] * hp[:, 2 * step : 2 * step + w]
        + _B3_KERNEL[3] * hp[:, 3 * step : 3 * step + w]
        + _B3_KERNEL[4] * hp[:, 4 * step : 4 * step + w]
    )
    # Vertical pass
    vp = np.pad(horiz, ((pad, pad), (0, 0)), mode="reflect")
    return (
        _B3_KERNEL[0] * vp[0 : h, :]
        + _B3_KERNEL[1] * vp[step : step + h, :]
        + _B3_KERNEL[2] * vp[2 * step : 2 * step + h, :]
        + _B3_KERNEL[3] * vp[3 * step : 3 * step + h, :]
        + _B3_KERNEL[4] * vp[4 * step : 4 * step + h, :]
    ).astype(np.float32)


def atrous_b3_decompose(plane: np.ndarray, n_scales: int = 5) -> tuple[list[np.ndarray], np.ndarray]:
    """Decompose 2D plane into ``n_scales`` à-trous B3 detail layers + residual."""
    cur = np.asarray(plane, dtype=np.float32)
    details: list[np.ndarray] = []
    for s in range(max(1, int(n_scales))):
        nxt = _atrous_step_1d(cur, 1 << s)
        details.append(cur - nxt)
        cur = nxt
    return details, cur


def compute_gamut_ceiling_L(a: np.ndarray, b: np.ndarray, *, n_bisect: int = 12) -> np.ndarray:
    """Compute sRGB gamut ceiling ``L_max(a, b)`` via 12-step bisection on ``4x4`` grid."""
    h, w = a.shape
    ch = max(4, h // 4)
    cw = max(4, w // 4)
    a_c = cv2.resize(a.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    b_c = cv2.resize(b.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)

    lo = np.zeros((ch, cw), dtype=np.float32)
    hi = np.full((ch, cw), 100.0, dtype=np.float32)
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        probe_lab = np.stack([mid, a_c, b_c], axis=-1)
        rgb = lab_to_srgb(probe_lab, clip=False)
        in_gamut = np.all((rgb >= 0.0) & (rgb <= 1.0), axis=-1)
        lo = np.where(in_gamut, mid, lo)
        hi = np.where(in_gamut, hi, mid)

    # Erode 3x3 + smooth to eliminate bilinear upsample overshoot at sharp chroma edges
    eroded = cv2.erode(lo, np.ones((3, 3), dtype=np.uint8), iterations=1)
    smoothed = cv2.GaussianBlur(eroded, (0, 0), sigmaX=1.5, sigmaY=1.5)
    ceil_full = cv2.resize(smoothed, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(ceil_full, 0.0, 100.0).astype(np.float32)


def should_engage_wavelet_hdr(rgb_hwc: np.ndarray) -> tuple[bool, float]:
    """Return ``(engage, core_fraction)`` strictly for super-saturated HDR cores (M42/M31).

    Requires:
      - Peak channel near saturation (``p99.9 >= 0.88``)
      - Significant contiguous HDR core area (``core_frac >= 0.0070`` AND
        largest 8-connected component ``>= 0.0035`` of finite pixels so a cluster
        of many isolated bright stars such as M45 Pleiades never triggers HDR)
      - High contrast over sky (``(p99.9 - p50) / sigma_mad >= 35`` and ratio ``>= 6.0``)
    """
    fin = np.all(np.isfinite(rgb_hwc), axis=-1)
    if not np.any(fin):
        return False, 0.0
    lum = (0.2126 * rgb_hwc[..., 0] + 0.7152 * rgb_hwc[..., 1] + 0.0722 * rgb_hwc[..., 2])[fin]
    peak_full = np.max(rgb_hwc, axis=-1)
    peak_ch = peak_full[fin]
    p50 = float(np.median(lum))
    sigma_mad = max(1.4826 * float(np.median(np.abs(lum - p50))), 1e-4)
    p999 = float(np.percentile(peak_ch, 99.9))
    core_frac = float(np.mean(peak_ch >= 0.80))
    largest_cc_frac = 0.0
    if core_frac >= 0.0070:
        core_mask = ((peak_full >= 0.80) & fin).astype(np.uint8)
        n_lbl, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            core_mask, connectivity=8
        )
        if n_lbl > 1:
            max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
            largest_cc_frac = max_area / max(1, int(fin.sum()))
    snr_peak = (p999 - p50) / sigma_mad
    engage = bool(
        p999 >= 0.88
        and core_frac >= 0.0070
        and largest_cc_frac >= 0.0035
        and snr_peak >= 35.0
        and p50 <= 0.30
        and (p999 / max(p50, 1e-4)) >= 6.0
    )
    return engage, core_frac


def gamut_ceiling_wavelet_hdr(
    rgb: np.ndarray,
    *,
    strength: float = 0.75,
    n_scales: int = 5,
    auto_only: bool = False,
) -> WaveletHDRResult:
    """Apply Gamut-Ceiling À-Trous Wavelet HDR compression preserving layout & NaNs."""
    arr = np.asarray(rgb, dtype=np.float32)
    channels_first = False
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        channels_first = True
        hwc = np.moveaxis(arr, 0, -1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        hwc = arr
    else:
        raise StackError(f"gamut_ceiling_wavelet_hdr expects (H,W,3) or (3,H,W) RGB, got {arr.shape}")

    engage, core_frac = should_engage_wavelet_hdr(hwc)
    if auto_only and not engage:
        return WaveletHDRResult(
            image=arr.copy(),
            engaged=False,
            out_of_gamut_fraction=0.0,
            core_fraction=core_frac,
            reason="hdr_not_needed",
        )

    bad = ~np.all(np.isfinite(hwc), axis=-1)
    clean_hwc = np.nan_to_num(hwc, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    lab = srgb_to_lab(clean_hwc)
    L0, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    details, residual = atrous_b3_decompose(L0, n_scales=n_scales)
    s_f = float(np.clip(strength, 0.0, 1.0))

    # Compress bright macro-residual above knee while boosting local filament details.
    # Make sub-knee boost reach 0 cleanly at `residual == knee` (C0-continuous so no
    # contour step rings ever form around bright HDR cores such as M42 Huygens).
    knee = 62.0
    res_above = np.maximum(residual, knee)
    res_denom = np.maximum(1.0 + 1.25 * s_f * ((res_above - knee) / (100.0 - knee)), 1e-6)
    res_compressed = np.where(
        residual > knee,
        knee + (res_above - knee) / res_denom,
        residual * (1.0 + 0.12 * s_f * (1.0 - np.clip(residual / knee, 0.0, 1.0))),
    )
    detail_sum = np.zeros_like(L0, dtype=np.float32)
    for sc, d_layer in enumerate(details):
        # Fine scales (0, 1, 2) boosted slightly inside bright cores for filament clarity
        w_scale = 1.0 + s_f * (0.35 if sc <= 2 else 0.12) * np.clip((L0 - 30.0) / 55.0, 0.0, 1.0)
        detail_sum += d_layer * w_scale.astype(np.float32)
    L_boost = np.clip(res_compressed + detail_sum, 0.0, 100.0).astype(np.float32)

    # Gamut-ceiling bisection clamp: only cap *upward* boost (never crush existing L0)
    L_ceil = np.maximum(compute_gamut_ceiling_L(a, b, n_bisect=12), L0)
    delta = L_boost - L0
    up = delta > 1e-5
    g = np.ones_like(L0, dtype=np.float32)
    g[up] = np.clip((L_ceil[up] - L0[up]) / delta[up], 0.0, 1.0)
    L_prime = np.clip(L0 + g * delta, 0.0, L_ceil).astype(np.float32)

    lab_out = np.stack([L_prime, a, b], axis=-1)
    rgb_unclipped = lab_to_srgb(lab_out, clip=False)
    # Exact final pixel-level gamut guard ONLY on pixels boosted above L0
    oob_mask = up & np.any((rgb_unclipped < 0.0) | (rgb_unclipped > 1.0), axis=-1)
    if np.any(oob_mask):
        lo_p = L0[oob_mask]
        hi_p = L_prime[oob_mask]
        a_p = a[oob_mask]
        b_p = b[oob_mask]
        for _ in range(12):
            mid_p = 0.5 * (lo_p + hi_p)
            probe = lab_to_srgb(np.stack([mid_p, a_p, b_p], axis=-1), clip=False)
            ok_p = np.all((probe >= 0.0) & (probe <= 1.0), axis=-1)
            lo_p = np.where(ok_p, mid_p, lo_p)
            hi_p = np.where(ok_p, hi_p, mid_p)
        L_prime[oob_mask] = lo_p
        lab_out = np.stack([L_prime, a, b], axis=-1)
        rgb_unclipped = lab_to_srgb(lab_out, clip=False)

    oog = float(np.mean(np.any((rgb_unclipped < -1e-4) | (rgb_unclipped > 1.0 + 1e-4), axis=-1)))
    rgb_out = np.clip(rgb_unclipped, 0.0, 1.0).astype(np.float32)
    if np.any(bad):
        rgb_out[bad] = np.nan

    out = np.moveaxis(rgb_out, -1, 0) if channels_first else rgb_out
    return WaveletHDRResult(
        image=out,
        engaged=True,
        out_of_gamut_fraction=oog,
        core_fraction=core_frac,
        reason="applied_gamut_ceiling_hdr",
    )
