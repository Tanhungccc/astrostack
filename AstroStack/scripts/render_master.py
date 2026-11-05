"""Deterministic master renderer for AstroStack stacks (LRGB + stretch).

Kills the guesswork: every render is fully parameterized and reproducible.

Usage:
    py -3.13 scripts/render_master.py <master.fits> <out.png> \
        [--stretch mad-asinh|sp-hp|mtf] [--window med|mad] \
        [--mad-mult 30] [--black-mad 1] [--arcsinh A] \
        [--color-asinh A] [--chroma-sigma 3.0] [--median-pre 2] \
        [--crop CROP] [--subtract-bg SIGMA] [--save-fits]

Stretch modes:
  --stretch sp-hp    (default) SP-anchored piecewise power law with highlight
                     protection.  Robust anchors: black = median - 1*MAD,
                     white = max (robustified to p99.99 when p99.99 <
                     0.75*max); SP = percentile-8 of positive normalized
                     values; gamma1 = 0.35 below SP, gamma2 = 1.8 above SP;
                     above HP = 0.85 the curve blends back to identity so
                     star flux is preserved.  Background removal is handled
                     by --subtract-bg.
  --stretch mtf     Same robust anchors as sp-hp, then the PixInsight/Siril
                     midtones transfer function with m = 0.25.
  --stretch mad-asinh  Legacy behavior: window med +/- MAD multiples, then
                     arcsinh(a*x)/arcsinh(a).

Window options (mad-asinh only):
  --window mad   lo = median - black_mad*MAD, hi = median + mad_mult*MAD
  --window med   lo = p0.1, hi = p99.9 (JPG-style)

Color options:
  --color-asinh A  After the tone curve, apply a color-preserving asinh
                     tail (A > 0): per pixel the same scale factor
                     asinh(A*lum)/(lum*asinh(A)) rescales all three
                     channels, so hue/saturation ratios survive while faint
                     midtones are lifted and the top stays identity.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy import ndimage

# sp-hp tone curve defaults (validated in reports/acceptance_825/stepcheck_v6_display.py)
GAMMA1 = 0.35
GAMMA2 = 1.8
HIGHLIGHT_PROTECT = 0.85
SP_PERCENTILE = 8.0
BLACK_MAD_SIGMAS = 1.0
MTF_MIDTONES = 0.25
ASINH_FALLBACK = 4.0


def mad_scale(a):
    med = np.median(a)
    return med, float(np.median(np.abs(a - med)) * 1.4826)


def _robust_anchors(y):
    """Black/white anchors on the shared luminance (median - MAD, robust max)."""
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return 0.0, 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) * 1.4826
    vmin = med - BLACK_MAD_SIGMAS * mad
    vmax = float(np.max(finite))
    p9999 = float(np.percentile(finite, 99.99))
    if p9999 < vmax * 0.75:
        vmax = p9999
    if not (vmax > vmin):
        vmax = vmin + 1.0
    return vmin, vmax


def _sp_value(x_unclipped):
    """Symmetry point: percentile-8 of the positive normalized values."""
    pos = x_unclipped[x_unclipped > 0]
    return float(np.percentile(pos, SP_PERCENTILE)) if pos.size else 0.05


def _sp_hp_curve(x, sp, g1=GAMMA1, g2=GAMMA2, hp=HIGHLIGHT_PROTECT):
    """Piecewise power law about SP, blended back to identity above hp."""
    x = np.asarray(x, dtype=np.float64)
    sp = max(float(sp), 1e-6)
    y = np.where(
        x <= sp,
        sp * np.power(np.clip(x / sp, 0.0, 1.0), g1),
        sp + (1.0 - sp) * np.power(
            np.clip((x - sp) / (1.0 - sp), 0.0, 1.0), g2),
    )
    t = np.clip((x - hp) / (1.0 - hp), 0.0, 1.0)
    return (1.0 - t) * y + t * x


def _mtf_curve(x, m=MTF_MIDTONES):
    """PixInsight/Siril midtones transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    mid = float(np.clip(m, 1e-6, 1.0 - 1e-6))
    num = (mid - 1.0) * x
    den = (2.0 * mid - 1.0) * x - mid
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den),
                       0.0, 1.0)


def _asinh_curve(x, a):
    """Classic arcsinh screen transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    a = float(a)
    if a <= 0:
        raise ValueError(f"asinh strength must be > 0, got {a!r}.")
    return np.arcsinh(a * x) / np.arcsinh(a)


def _color_asinh_tail(lum, a):
    """Per-pixel gain asinh(a*lum)/(lum*asinh(a)), identity where lum ~ 0."""
    lum = np.asarray(lum, dtype=np.float64)
    a = float(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.arcsinh(a * lum) / np.maximum(lum * np.arcsinh(a), 1e-12)
    return np.where(lum > 1e-9, scale, 1.0)


def _render_array(d, *, stretch="sp-hp", arcsinh=ASINH_FALLBACK,
                  color_asinh=0.0, window="mad", mad_mult=30.0,
                  black_mad=1.0, chroma_sigma=3.0, median_pre=2,
                  subtract_bg=0.0):
    """Render a (3, H, W) float stack to a display (3, H, W) float in [0, 1]."""
    d = np.asarray(d)
    if d.ndim == 2:
        d = np.stack([d, d, d])
    if d.ndim != 3 or d.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W), got {d.shape}.")

    if median_pre:
        d = np.stack([ndimage.median_filter(d[c], size=median_pre) for c in range(3)])
    if subtract_bg > 0:
        # remove the slowly-varying sky/LP gradient; the structure layer
        # (ring, stars, faint detail) then owns the full display range —
        # the same trick Siril's -output_norm applies (crush background).
        bg = np.stack(
            [ndimage.gaussian_filter(d[c], sigma=subtract_bg) for c in range(3)]
        )
        d = d - bg

    Y = d.mean(axis=0)
    if chroma_sigma > 0:
        out = np.empty_like(d)
        for c in range(3):
            out[c] = Y + ndimage.gaussian_filter(d[c] - Y, sigma=chroma_sigma)
    else:
        out = d

    if stretch in ("sp-hp", "mtf"):
        lo, hi = _robust_anchors(Y)
        x_norm = (out - lo) / (hi - lo)
        x = np.clip(x_norm, 0.0, 1.0)
        if stretch == "sp-hp":
            sp = _sp_value(x_norm[np.isfinite(x_norm)])
            x = _sp_hp_curve(x, sp)
        else:
            x = _mtf_curve(x, MTF_MIDTONES)
    else:  # mad-asinh: legacy window (subsampled shared luminance) + asinh
        if window == "med":
            lo, hi = np.percentile(Y[::4, ::4], [0.1, 99.9])
            if hi <= lo:
                hi = lo + 1.0
        else:
            med, mad = mad_scale(Y[::4, ::4])
            lo = med - black_mad * mad
            hi = med + mad_mult * mad
        x = np.clip((out - lo) / (hi - lo), 0.0, 1.0)
        x = _asinh_curve(x, arcsinh)

    if color_asinh > 0:
        lum_norm = np.clip((Y - lo) / (hi - lo), 0.0, 1.0)
        x = x * _color_asinh_tail(lum_norm, color_asinh)[None, :, :]
        x = np.clip(x, 0.0, 1.0)

    return np.nan_to_num(x)


def render(master_path, out_path, *, window="mad", mad_mult=30.0, black_mad=1.0,
           arcsinh=ASINH_FALLBACK, chroma_sigma=3.0, median_pre=2, crop=0,
           subtract_bg=0.0, stretch="sp-hp", color_asinh=0.0):
    d = fits.getdata(master_path).astype(np.float64)
    x = _render_array(
        d, stretch=stretch, arcsinh=arcsinh, color_asinh=color_asinh,
        window=window, mad_mult=mad_mult, black_mad=black_mad,
        chroma_sigma=chroma_sigma, median_pre=median_pre, subtract_bg=subtract_bg,
    )
    img = (x.transpose(1, 2, 0) * 255).astype(np.uint8)
    if crop:
        h, w = img.shape[:2]
        img = img[h // 2 - crop: h // 2 + crop, w // 2 - crop: w // 2 + crop]
    Image.fromarray(img).save(out_path)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("out")
    ap.add_argument("--stretch", default="sp-hp",
                    choices=("mad-asinh", "sp-hp", "mtf"),
                    help="tone curve: sp-hp (default) SP-anchored power law "
                         "with highlight protection; mtf same robust anchors "
                         "then MTF m=0.25; mad-asinh legacy MAD window + asinh")
    ap.add_argument("--window", default="mad", choices=("mad", "med"),
                    help="window mode (mad-asinh only)")
    ap.add_argument("--mad-mult", type=float, default=30.0)
    ap.add_argument("--black-mad", type=float, default=1.0)
    ap.add_argument("--arcsinh", type=float, default=None,
                    help="asinh strength a (implies --stretch mad-asinh; "
                         "default 4.0)")
    ap.add_argument("--color-asinh", type=float, default=0.0,
                    help="A>0: after the tone curve apply a color-preserving "
                         "asinh tail asinh(A*lum)/(lum*asinh(A)) ratio-wise "
                         "to RGB")
    ap.add_argument("--chroma-sigma", type=float, default=3.0)
    ap.add_argument("--median-pre", type=int, default=2)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--subtract-bg", type=float, default=0.0,
                    help="gaussian sigma for background subtraction before stretching")
    args = ap.parse_args()

    stretch = args.stretch
    if args.arcsinh is not None:
        stretch = "mad-asinh"
    elif stretch == "mad-asinh":
        args.arcsinh = ASINH_FALLBACK

    render(args.master, args.out, window=args.window, mad_mult=args.mad_mult,
           black_mad=args.black_mad, arcsinh=args.arcsinh,
           chroma_sigma=args.chroma_sigma, median_pre=args.median_pre,
           crop=args.crop, subtract_bg=args.subtract_bg,
           stretch=stretch, color_asinh=args.color_asinh)
    print(f"rendered {args.out} (stretch={stretch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
