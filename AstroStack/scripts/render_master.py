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
                     values; gamma1 = 0.50 below SP, gamma2 = 1.15 above SP;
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

# Tone-curve defaults (validated 2026-11-05 against the Siril source,
# `src/filters/mtf.c`): MTF m=0.25 with black = median - 2.8*MAD is the
# SIRIL AutoStretch prescription — its shadow slope (1-m)/m = 3x keeps
# faint stars bright, and it measured highest on our real frame (pair-star
# peak 0.955, ring contrast 0.0161).  sp-hp (gamma) remains available as an
# opt-in legacy curve.
GAMMA1 = 0.50
GAMMA2 = 1.15
HIGHLIGHT_PROTECT = 0.85
SP_PERCENTILE = 8.0
BLACK_MAD_SIGMAS = 1.0          # sp-hp / asinh black anchor
MTF_MIDTONES = 0.25             # Siril AutoStretch target (background -> 0.25)
MTF_BLACK_SIGMAS = 2.8          # Siril AS_DEFAULT_SHADOWS_CLIPPING
ASINH_FALLBACK = 4.0


def mad_scale(a):
    med = np.median(a)
    return med, float(np.median(np.abs(a - med)) * 1.4826)


def _robust_anchors(y, black_sigmas=BLACK_MAD_SIGMAS):
    """Black/white anchors on the shared luminance (median - k*MAD, robust max)."""
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return 0.0, 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) * 1.4826
    vmin = med - black_sigmas * mad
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


def _apply_srgb(x):
    """Linear [0,1] -> sRGB-encoded [0,1] (display EOTF inverse).

    Without this, linear code values are decoded by the monitor's ~2.2
    gamma and the whole mid-range renders crushed: 0.5 -> ~0.21 physical
    luminance, 0.9 -> ~0.79.  Encoding lifts mid-tones perceptually
    (0.5 -> ~0.735 code value) — the single biggest display-side fix for
    "stars look dim" on an sRGB screen.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055,
    )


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
                  subtract_bg=0.0, crop_margin=0, neutralize=True,
                  scnr_amount=0.5):
    """Render a (3, H, W) float stack to a display (3, H, W) float in [0, 1]."""
    d = np.asarray(d)
    if d.ndim == 2:
        d = np.stack([d, d, d])
    if d.ndim != 3 or d.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W), got {d.shape}.")
    if crop_margin > 0:
        # Drop the outer frame BEFORE background estimation/stretch: Gaussian
        # reflect padding and edge samples can bias the sky model and the MTF
        # anchors, painting a dark/concave rim on the rendered corners.
        d = d[:, crop_margin:-crop_margin or None, crop_margin:-crop_margin or None]

    if neutralize:
        # Item 27 default chain (card 54): SCNR -> single no-clip
        # neutralization.  SCNR first (it only lowers G), then the pedestal
        # subtraction with the negative tail kept — a hard floor would lift
        # the rendered sky into a grey plateau (measured on F50).
        # `--no-neutralize` opts out.
        from astrostack.stretch import neutralize_chain

        d, _ = neutralize_chain(d.transpose(1, 2, 0), scnr_amount=scnr_amount)
        d = d.transpose(2, 0, 1)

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
        if stretch == "mtf":
            # Siril AutoStretch prescription: black = median - 2.8*MAD,
            # white = robust max, and the MTF midtone m is solved so the
            # background median maps to the target 0.25 (mtf.c:336-339:
            # midtones = MTF(m2, 0.25) -> m = 3*x_med/(2*x_med+1)).
            lo, hi = _robust_anchors(Y, black_sigmas=MTF_BLACK_SIGMAS)
            x_med = (float(np.median(Y)) - lo) / (hi - lo)
            m = MTF_MIDTONES
            if x_med > 0:
                m = min(max(3.0 * x_med / (2.0 * x_med + 1.0), 0.05), 0.95)
        else:
            lo, hi = _robust_anchors(Y)
        x_norm = (out - lo) / (hi - lo)
        x = np.clip(x_norm, 0.0, 1.0)
        if stretch == "sp-hp":
            sp = _sp_value(x_norm[np.isfinite(x_norm)])
            x = _sp_hp_curve(x, sp)
        else:
            x = _mtf_curve(x, m)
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
           subtract_bg=0.0, stretch="mtf", color_asinh=0.0, no_srgb=False,
           crop_margin=0, neutralize=True, scnr_amount=0.5):
    d = fits.getdata(master_path).astype(np.float64)
    x = _render_array(
        d, stretch=stretch, arcsinh=arcsinh, color_asinh=color_asinh,
        window=window, mad_mult=mad_mult, black_mad=black_mad,
        chroma_sigma=chroma_sigma, median_pre=median_pre, subtract_bg=subtract_bg,
        crop_margin=crop_margin, neutralize=neutralize, scnr_amount=scnr_amount,
    )
    if not no_srgb:
        x = np.stack([_apply_srgb(x[c]) for c in range(3)])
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
    ap.add_argument("--stretch", default="mtf",
                    choices=("mad-asinh", "sp-hp", "mtf"),
                    help="tone curve: mtf (default, Siril AutoStretch-style) "
                         "black=median-2.8*MAD, white=robust max, midtone "
                         "solved so sky -> 0.25; sp-hp SP-anchored power law "
                         "with highlight protection (legacy); mad-asinh "
                         "legacy MAD window + asinh")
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
    ap.add_argument("--crop-margin", type=int, default=0,
                    help="drop this many px from every edge BEFORE background "
                         "subtraction & stretch (removes dark/concave rim "
                         "artifacts from edge-biased sky models)")
    ap.add_argument("--subtract-bg", type=float, default=0.0,
                    help="gaussian sigma for background subtraction before stretching")
    ap.add_argument("--no-srgb", action="store_true",
                    help="write linear code values instead of sRGB-encoded "
                         "(default: sRGB — monitors decode ~2.2 gamma, so "
                         "linear PNGs look dark)")
    ap.add_argument("--no-neutralize", action="store_true",
                    help="skip the default neutralize chain (background "
                         "neutralization -> SCNR -> neutralize)")
    ap.add_argument("--scnr-amount", type=float, default=0.5,
                    help="SCNR amount for the default neutralize chain [0,1]")
    args = ap.parse_args()

    stretch = args.stretch
    if args.arcsinh is not None:
        stretch = "mad-asinh"
    elif stretch == "mad-asinh":
        args.arcsinh = ASINH_FALLBACK

    render(args.master, args.out, window=args.window, mad_mult=args.mad_mult,
           black_mad=args.black_mad, arcsinh=args.arcsinh,
           chroma_sigma=args.chroma_sigma, median_pre=args.median_pre,
           crop=args.crop, crop_margin=args.crop_margin,
           subtract_bg=args.subtract_bg,
           stretch=stretch, color_asinh=args.color_asinh,
           no_srgb=args.no_srgb, neutralize=not args.no_neutralize,
           scnr_amount=args.scnr_amount)
    print(f"rendered {args.out} (stretch={stretch}, neutralize={not args.no_neutralize})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
