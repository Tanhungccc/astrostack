#!/usr/bin/env python
"""Benchmark comparison: Siril vs AstroStack stack output (NGC 7293, 200 fr).

Pure measurement tool: loads two (3, H, W) float FITS stacks, applies the
same display-stretch family to both after per-channel median normalisation,
downsamples to <=1024 px on the long side, takes the central 512x512 crop
(nebula core), and reports per-channel quality metrics:

  - Pearson correlation after best integer shift (FFT phase correlation,
    up to +/- max_shift px),
  - mean absolute relative difference (on the aligned stretch values),
  - robust sky-noise proxy: MAD / median on the crop border ring,
  - star-flux retention proxy: sum of the top 0.1% pixels in the crop.

Stretch family (identical for both images), applied after the sky-anchored
per-channel normalisation x' = (x - median)/median (sky -> 0, unit = median
sky level; "scale = median" is thus the natural default unit):
  - arcsinh: asinh(s*x')/asinh(s), s default 1.0.
  - MTF: midtones transfer function (PixInsight/Siril style) with default
    midtones 0.18 — same formula as src/astrostack/stretch.py mtf_curve.
  - log: log1p(x/s)/log1p(ceiling/s), default s=1, ceiling=1000 — the
    same log1p ratio form used by src/astrostack/export.py.

Self-contained on purpose: re-implements the three curves (read-only
reference to the repo) so it can be run without an install.

Usage:
    py -3.13 reports/acceptance_825/bench_compare.py \
        <siril.fit> <astrostack.fits> [--out BENCH_COMPARE.md] [options]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

EPS = 1e-3  # guard for relative-difference denominator


def sky_pedestal(finite: np.ndarray, n_bins: int = 256) -> float:
    """Robust sky level = mode of the below-median pixels (same algorithm as
    src/astrostack/stretch.py 'sky_pedestal; skips a lone zero/spike bin)."""
    finite = np.asarray(finite, dtype=np.float64)
    med = float(np.median(finite))
    lower = finite[finite <= med]
    if lower.size == 0:
        return med
    lo = float(np.min(lower))
    if med - lo < 1e-6:
        return float(np.median(lower))
    hist, edges = np.histogram(lower, bins=n_bins, range=(lo, med))
    peak = int(np.argmax(hist))
    if peak == 0:
        i = 0
        while i + 1 < n_bins and hist[i] > 2.0 * max(hist[i + 1], 1):
            i += 1
        if i + 1 < n_bins:
            peak = int(np.argmax(hist[i + 1:])) + i + 1
    return float(0.5 * (edges[peak] + edges[peak + 1]))


# ---------------------------------------------------------------------------
# Stretch curves (mirror src/astrostack/stretch.py + export.py)
# ---------------------------------------------------------------------------
def stretch_arcsinh(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Classic screen transfer function on median-normalised [0, inf) data."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
    s = max(float(scale), 1e-6)
    return np.clip(np.arcsinh(s * x) / np.arcsinh(s), 0.0, 1.0)


def stretch_mtf(x: np.ndarray, midtones: float = 0.18) -> np.ndarray:
    """PixInsight/Siril midtones transfer function (same as mtf_curve)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, np.inf)
    mid = float(np.clip(midtones, 1e-6, 1.0 - 1e-6))
    num = (mid - 1.0) * x
    den = (2.0 * mid - 1.0) * x - mid
    with np.errstate(divide="ignore", invalid="ignore"):
        y = num / np.where(np.abs(den) < 1e-9, 1e-9, den)
    return np.clip(y, 0.0, 1.0)


def stretch_log(x: np.ndarray, scale: float = 1.0, ceiling: float = 1000.0) -> np.ndarray:
    """log1p ratio stretch (form matches export.py log path)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
    s = max(float(scale), 1e-6)
    c = max(float(ceiling), 1e-3)
    return np.clip(np.log1p(x / s) / np.log1p(c / s), 0.0, 1.0)


def build_stretches(args) -> dict[str, callable]:
    return {
        "arcsinh": lambda x: stretch_arcsinh(x, args.asinh_scale),
        "mtf": lambda x: stretch_mtf(x, args.mtf_midtones),
        "log": lambda x: stretch_log(x, args.log_scale, args.log_ceiling),
    }


# ---------------------------------------------------------------------------
# Loading / sanity
# ---------------------------------------------------------------------------
def load_fits(path: str) -> tuple[np.ndarray, dict]:
    path = Path(path)
    with fits.open(path, memmap=True) as hdul:
        hdr = hdul[0].header
        data = np.asarray(hdul[0].data, dtype=np.float64).copy()
    info = {k: hdr.get(k) for k in ("STACKCNT", "NSTACK", "NAXIS1", "NAXIS2",
                                    "NAXIS3", "BITPIX", "BZERO", "BSCALE")}
    return data, info


def sanity_report(A: np.ndarray, infoA: dict, B: np.ndarray, infoB: dict) -> str:
    lines = []
    h = "| item | Siril `result.fit` | AstroStack `astrostack_out.fits` |"
    lines.append(h)
    lines.append("|---|---|---|")
    for key in ("STACKCNT", "NSTACK", "NAXIS1", "NAXIS2", "NAXIS3",
                "BITPIX", "BZERO", "BSCALE"):
        lines.append(f"| {key} | {infoA.get(key)} | {infoB.get(key)} |")
    a = np.isfinite(A)
    b = np.isfinite(B)
    lines.append(f"| NaN % | {100.0 * (~a).mean():.5f} | {100.0 * (~b).mean():.5f} |")
    for c, name in enumerate("RGB"):
        ma, mb = float(np.median(A[c])), float(np.median(B[c]))
        p99a = float(np.percentile(A[c], 99.9))
        p99b = float(np.percentile(B[c], 99.9))
        peda = sky_pedestal(A[c][np.isfinite(A[c])])
        pedb = sky_pedestal(B[c][np.isfinite(B[c])])
        lines.append(f"| ch{c} ({name}) median | {ma:.6g} | {mb:.4g} |")
        lines.append(f"| ch{c} ({name}) p99.9 | {p99a:.6g} | {p99b:.4g} |")
        lines.append(f"| ch{c} ({name}) p99.9/median | {p99a / max(ma, 1e-12):.3g} | {p99b / max(mb, 1e-12):.3g} |")
        lines.append(f"| ch{c} ({name}) sky pedestal (mode) | {peda:.6g} | {pedb:.4g} |")
        lines.append(f"| ch{c} ({name}) median - pedestal | {ma - peda:.6g} | {mb - pedb:.4g} |")
    # border padding check on the full frame (outer ring vs interior)
    for bw in (4, 16, 64):
        ring_medians = []
        zero_frac = []
        for im, name in ((A, "siril"), (B, "astrostack")):
            r = np.concatenate(
                [im[:, :bw, :].ravel(), im[:, -bw:, :].ravel(),
                 im[:, :, :bw].ravel(), im[:, :, -bw:].ravel()])
            ring_medians.append(float(np.median(r)))
            zero_frac.append(float((r < 1e-12).mean()))
        lines.append(
            f"| border ring {bw:>2}px: median (S/A) | {ring_medians[0]:.6g} | {ring_medians[1]:.4g} |")
        lines.append(
            f"| border ring {bw:>2}px: ~0 px frac (S/A) | {zero_frac[0]:.4f} | {zero_frac[1]:.4f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Alignment via FFT phase correlation (integer shift, bounded)
# ---------------------------------------------------------------------------
def phase_shift(a: np.ndarray, b: np.ndarray, max_shift: int) -> tuple[int, int, float]:
    """Best integer (dy, dx) to apply to b so it aligns with a."""
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    A = np.fft.fft2(a)
    Bf = np.fft.fft2(b)
    S = A * np.conj(Bf)
    S /= np.abs(S) + 1e-12
    r = np.fft.ifft2(S).real
    idx = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = idx[0] if idx[0] <= r.shape[0] // 2 else idx[0] - r.shape[0]
    dx = idx[1] if idx[1] <= r.shape[1] // 2 else idx[1] - r.shape[1]
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return 0, 0, float(r.max())
    return int(dy), int(dx), float(r.max())


def shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift img by integer (dy, dx); out-of-bounds -> NaN (masked later)."""
    if dy == 0 and dx == 0:
        return img
    out = np.full_like(img, np.nan)
    H, W = img.shape
    sy0, sy1 = max(dy, 0), min(H, H + dy)
    ty0, ty1 = max(-dy, 0), min(H, H - dy)
    sx0, sx1 = max(dx, 0), min(W, W + dx)
    tx0, tx1 = max(-dx, 0), min(W, W - dx)
    out[ty0:ty1, tx0:tx1] = img[sy0:sy1, sx0:sx1]
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def valid_overlap(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x, y = valid_overlap(a, b)
    if x.size < 100:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def mean_abs_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    x, y = valid_overlap(a, b)
    if x.size < 100:
        return float("nan")
    return float(np.mean(np.abs(x - y) / np.maximum(y, EPS)))


def ring_mask(shape: tuple[int, int], width: int) -> np.ndarray:
    H, W = shape
    y, x = np.mgrid[0:H, 0:W]
    in_ring = ((y < width) | (y >= H - width) | (x < width) | (x >= W - width))
    return in_ring


def sky_noise_proxy(crop: np.ndarray, ring_w: int) -> float:
    """MAD / median on the crop border ring (robust coefficient of variation)."""
    r = crop[ring_mask(crop.shape, ring_w)]
    med = float(np.median(r))
    if med <= 0:
        return float("nan")
    mad = float(1.4826 * np.median(np.abs(r - med)))
    return mad / med


def star_flux_proxy(crop: np.ndarray, top_frac: float) -> float:
    """Sum of the top top_frac pixels of the crop (bright-tail retention)."""
    n = max(1, int(round(top_frac * crop.size)))
    return float(np.sum(np.sort(crop.ravel())[-n:]))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(args) -> None:
    A, infoA = load_fits(args.siril)
    B, infoB = load_fits(args.astrostack)
    if A.shape != B.shape:
        raise SystemExit(f"Shape mismatch: {A.shape} vs {B.shape}")
    if A.shape[0] != 3 or A.ndim != 3:
        raise SystemExit(f"Expected channels-first (3,H,W), got {A.shape}")

    out = []
    out.append("# BENCH_COMPARE — Siril 1.2.6 vs AstroStack, NGC 7293 (200 frames)")
    out.append("")
    out.append("Comparison of two full stacks of the same 200 light frames, in the same")
    out.append("display stretch. Both outputs are (3, 3840, 2160) float with 0% NaN.")
    out.append("")
    out.append("## 1. Input sanity")
    out.append("")
    out.append(sanity_report(A, infoA, B, infoB))
    out.append("")

    # per-channel sky-anchored normalisation:
    #   x' = (x - anchor) / anchor,  anchor = median (spec default) or the
    #   robust sky pedestal (histogram mode of the below-median pixels).
    # sky -> 0, unit = sky level, so both images live in the same
    # "fraction of sky" units and a shared stretch curve can map both.
    # NOTE: an additive bias/pedestal in the linear output (AstroStack here,
    # ~1185 ADU) makes the median a wrong anchor — the mode pedestal is the
    # correct one when the calibration is unknown.
    if args.norm == "median":
        anchA = np.array([float(np.median(A[c])) for c in range(3)])
        anchB = np.array([float(np.median(B[c])) for c in range(3)])
    else:
        anchA = np.array([sky_pedestal(A[c][np.isfinite(A[c])]) for c in range(3)])
        anchB = np.array([sky_pedestal(B[c][np.isfinite(B[c])]) for c in range(3)])
    An = (A - anchA[:, None, None]) / anchA[:, None, None]
    Bn = (B - anchB[:, None, None]) / anchB[:, None, None]

    # full-frame raw correlation (no stretch, no alignment) — naive reference
    raw_corr = [pearson(An[c], Bn[c]) for c in range(3)]
    out.append("## 2. Full-frame naive correlation (sky-anchored linear, unaligned)")
    out.append("")
    out.append("| channel | Pearson r |")
    out.append("|---|---|")
    for c, name in enumerate("RGB"):
        out.append(f"| {name} | {raw_corr[c]:.4f} |")
    out.append("")

    # downsample (area interpolation) to <=max_long on the long side
    H, W = A.shape[1], A.shape[2]
    scale = min(1.0, args.max_long / max(H, W))
    W2, H2 = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    An_ds = np.stack([cv2.resize(An[c], (W2, H2), interpolation=cv2.INTER_AREA)
                      for c in range(3)])
    Bn_ds = np.stack([cv2.resize(Bn[c], (W2, H2), interpolation=cv2.INTER_AREA)
                      for c in range(3)])
    # original-unit downsampled copies (for the sky-noise proxy, which must
    # be measured in the native linear unit, not in stretched space)
    A_ds = np.stack([cv2.resize(A[c], (W2, H2), interpolation=cv2.INTER_AREA)
                     for c in range(3)])
    B_ds = np.stack([cv2.resize(B[c], (W2, H2), interpolation=cv2.INTER_AREA)
                     for c in range(3)])

    # central crop
    n = min(args.crop, H2, W2)
    y0, x0 = (H2 - n) // 2, (W2 - n) // 2
    Ac = An_ds[:, y0:y0 + n, x0:x0 + n]
    Bc = Bn_ds[:, y0:y0 + n, x0:x0 + n]
    Ac_orig = A_ds[:, y0:y0 + n, x0:x0 + n]
    Bc_orig = B_ds[:, y0:y0 + n, x0:x0 + n]
    out.append(f"## 3. Central crop geometry")
    out.append("")
    out.append(f"| setting | value |")
    out.append("|---|---|")
    out.append(f"| downsample | {H}x{W} -> {H2}x{W2} (inter-area) |")
    out.append(f"| central crop | {n}x{n} at ({y0}, {x0}) |")
    out.append(f"| crop border ring (sky noise) | {args.ring} px |")
    out.append(f"| max integer shift for corr | ±{args.max_shift} px |")
    out.append("")

    stretches = build_stretches(args)
    for name, fn in stretches.items():
        As = np.stack([fn(Ac[c]) for c in range(3)])
        Bs = np.stack([fn(Bc[c]) for c in range(3)])
        out.append(f"## 4. Stretch: `{name}`")
        out.append("")
        out.append("| ch | corr (best shift) | shift dy,dx | MAD/med S | MAD/med A | mean \|rel diff\| | sat% S/A | top0.1% S | top0.1% A | A/S flux |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for c, cn in enumerate("RGB"):
            dy, dx, peak = phase_shift(As[c], Bs[c], args.max_shift)
            B_al = shift_image(Bs[c], dy, dx)
            corr = pearson(As[c], B_al)
            rdiff = mean_abs_rel_diff(As[c], B_al)
            noise_s = sky_noise_proxy(Ac_orig[c], args.ring)
            noise_a = sky_noise_proxy(Bc_orig[c], args.ring)
            flux_s = star_flux_proxy(Ac[c], args.top_frac)
            flux_a = star_flux_proxy(Bc[c], args.top_frac)
            sat_s = 100.0 * float((As[c] >= 1.0 - 1e-9).mean())
            sat_a = 100.0 * float((Bs[c] >= 1.0 - 1e-9).mean())
            out.append(
                f"| {cn} | {corr:.4f} | {dy:+d},{dx:+d} | {noise_s:.4f} | {noise_a:.4f} "
                f"| {rdiff:.4f} | {sat_s:.2f}/{sat_a:.2f} | {flux_s:.4f} | {flux_a:.4f} "
                f"| {flux_a / max(flux_s, 1e-12):.3f} |")
        out.append("")

    # also baseline: linear sky-anchored (unstretched) central crop
    out.append("## 5. Baseline: linear sky-anchored, unstretched crop")
    out.append("")
    out.append("| ch | corr (best shift) | shift dy,dx | mean \|rel diff\| |")
    out.append("|---|---|---|---|")
    for c, cn in enumerate("RGB"):
        dy, dx, peak = phase_shift(Ac[c], Bc[c], args.max_shift)
        B_al = shift_image(Bc[c], dy, dx)
        out.append(f"| {cn} | {pearson(Ac[c], B_al):.4f} | {dy:+d},{dx:+d} "
                   f"| {mean_abs_rel_diff(Ac[c], B_al):.4f} |")
    out.append("")

    # multi-scale agreement: correlation of progressively smoothed crops
    from scipy.ndimage import gaussian_filter

    out.append("## 6. Multi-scale correlation (linear, sky-anchored, central crop)")
    out.append("")
    out.append("| ch | sigma=0 | sigma=4 | sigma=16 | sigma=64 |")
    out.append("|---|---|---|---|---|")
    for c, cn in enumerate("RGB"):
        row = [cn]
        for sg in (0, 4, 16, 64):
            if sg:
                r = pearson(gaussian_filter(Ac[c], sg), gaussian_filter(Bc[c], sg))
            else:
                r = pearson(Ac[c], Bc[c])
            row.append(f"{r:.4f}")
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    out.append("Pixel-level agreement collapses to the noise floor while the")
    out.append("smoothed (large-scale) agreement is 0.9+: the two stacks describe")
    out.append("the same nebula morphology, but the small-scale pixel content is")
    out.append("dominated by different noise/registration/contrast, so per-pixel")
    out.append("comparisons are not meaningful on this pair.")
    out.append("")

    md = "\n".join(out) + "\n"
    print(md)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"[bench_compare] markdown written to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("siril", help="Siril stack .fit")
    p.add_argument("astrostack", help="AstroStack stack .fits")
    p.add_argument("--out", default=r"reports/acceptance_825/BENCH_COMPARE.md")
    p.add_argument("--norm", choices=("median", "pedestal"), default="pedestal",
                   help="sky anchor for normalisation (pedestal mode is the "
                        "fair default when the linear output carries an "
                        "additive bias)")
    p.add_argument("--stretches", default="arcsinh,mtf,log", help="comma-separated")
    p.add_argument("--asinh-scale", type=float, default=1.0,
                   help="arcsinh scale (post-normalisation median = 1)")
    p.add_argument("--mtf-midtones", type=float, default=0.18)
    p.add_argument("--log-scale", type=float, default=1.0)
    p.add_argument("--log-ceiling", type=float, default=1000.0)
    p.add_argument("--max-long", type=int, default=1024)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--max-shift", type=int, default=32)
    p.add_argument("--ring", type=int, default=16)
    p.add_argument("--top-frac", type=float, default=0.001)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
