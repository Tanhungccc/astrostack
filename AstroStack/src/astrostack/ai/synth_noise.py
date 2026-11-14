"""Synthetic training-data generator for Alcyone (ne 56 §2.2, §2.4).

Forward model matched to the Seestar S50 sensor (measured):
- gain 19.42 ADU/e-, bias 1018.3 ADU, read noise ~0 -> Poisson + Gaussian.
- PSF = Moffat (beta 4.765 default), FWHM 2.4-4.5 px per star.
- Anomalies (CR / hot pixels / streaks / star knock-outs / saturation) are
  injected with GROUND-TRUTH masks; the returned ``weight`` map is 0 exactly
  on those pixels so the training loss never learns to reproduce or "repair"
  them.  Vignetting and sky gradients are *signal* (weight 1) — they are
  realistic scene variation, not artifacts to erase.

Pure numpy, device-agnostic, deterministic per seed (card 56 §5, §2.6).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SynthParams:
    """Measured sensor model + scene knobs (card 56 §6)."""

    gain: float = 19.42  # ADU / e-
    bias: float = 1018.3  # ADU pedestal
    sky_signal: float = 40.0  # ADU above bias (sky glow photoelectrons)
    read_noise: float = 0.0  # ADU (Gaussian, added after gain scaling)
    moffat_beta: float = 4.765  # Trujillo 2001 best fit
    fwhm_min: float = 2.4
    fwhm_max: float = 4.5
    amp_min: float = 8.0  # ADU above bias
    amp_max: float = 20000.0
    faint_band_hi: float = 64.0  # stars <= this are "faint" (master units)
    faint_frac: float = 0.4  # fraction of stars drawn in [amp_min, faint_band_hi]
    star_density: float = 30.0  # mean stars per 128x128 crop
    bg_gradient_max: float = 2.0  # ADU/px max linear gradient
    vignette_depth: float = 0.10  # radial falloff at corners (0 = off)
    max_adus: float = 65000.0  # saturation ceiling
    cr_rate: float = 0.35  # probability a crop gets >=1 CR
    hotpix_rate: float = 0.40
    streak_rate: float = 0.15
    dropout_rate: float = 0.20  # star knock-out (Seestar-style suppression)
    noise_mode: str = "frame_poisson"  # or "master_gaussian"
    master_sigma: float = 2.8  # ADU/pixel when noise_mode = master_gaussian
    master_noise_corr: float = 0.0  # lag-1 autocorrelation of the noise (0 = white)


def _moffat_kernel(fwhm: float, beta: float, size: int) -> np.ndarray:
    """Normalised Moffat PSF kernel (integral == 1).

    alpha = FWHM / (2 * sqrt(2^(1/beta) - 1)) — the exact Siril-inverse
    convention documented in card 30 (Moffat beta=4.765 default).
    """
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    c = size // 2
    yy, xx = np.mgrid[-c:size - c, -c:size - c]
    r2 = (xx * xx + yy * yy).astype(np.float64)
    denom = 1.0 + (r2 / (alpha * alpha))
    k = (beta - 1.0) / (math.pi * alpha * alpha) * denom ** (-beta)
    return k.astype(np.float32)


def _line_mask(shape: tuple[int, int], y0: int, x0: int,
               y1: int, x1: int, width: int) -> np.ndarray:
    """Thick-line boolean mask (Bresenham midpoint, Chebyshev dilation)."""
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    y, x, sy, sx = y0, x0, -1 if y0 > y1 else 1, -1 if x0 > x1 else 1
    err = dx - dy
    while 0 <= y < h and 0 <= x < w:
        y0l, y1l = max(0, y - width), min(h, y + width + 1)
        x0l, x1l = max(0, x - width), min(w, x + width + 1)
        mask[y0l:y1l, x0l:x1l] = True
        if err > 0:
            x += sx
            err -= 2 * dy
        else:
            y += sy
            err += 2 * dx
    return mask


@dataclass
class SynthCrop:
    noisy: np.ndarray  # (H, W, 3) float32 ADU
    clean: np.ndarray  # (H, W, 3) float32 ADU (noiseless, anomalies absent)
    weight: np.ndarray  # (H, W, 3) float32, 0 on anomaly/saturation pixels
    meta: dict


def synth_crops(
    n: int = 10000,
    crop: int = 128,
    seed: int = 0,
    params: SynthParams | None = None,
    anomalies: bool = True,
) -> Iterator[SynthCrop]:
    """Yield ``n`` deterministic (noisy, clean, weight) training crops.

    The generator is the *contract* for the pretrain stage: golden tests
    verify noise statistics, GT-mask placement and determinism (card 56
    §8 "Harness contracts").
    """
    p = params or SynthParams()
    rng = np.random.default_rng(seed)
    for idx in range(n):
        yield _one_crop(rng, crop, p, anomalies=anomalies, tag=idx)


def _one_crop(rng: np.random.Generator, crop: int, p: SynthParams,
              *, anomalies: bool, tag: int) -> SynthCrop:
    clean = np.full((crop, crop), p.bias, dtype=np.float32)
    clean += p.sky_signal

    # Sky gradient (signal, weight 1).
    if p.bg_gradient_max > 0:
        gx = (rng.random() * 2.0 - 1.0) * p.bg_gradient_max
        gy = (rng.random() * 2.0 - 1.0) * p.bg_gradient_max
        yy, xx = np.mgrid[0:crop, 0:crop]
        clean += (gx * xx + gy * yy).astype(np.float32)

    # Moffat stars (faint-heavy sampling for the master-domain regime).
    n_stars = rng.poisson(p.star_density)
    n_faint = rng.binomial(n_stars, p.faint_frac)
    amps = np.empty(n_stars, dtype=np.float64)
    if n_faint:
        amps[:n_faint] = np.exp(rng.uniform(
            math.log(p.amp_min), math.log(max(p.amp_min + 1e-3, p.faint_band_hi)),
            n_faint))
    if n_stars - n_faint:
        amps[n_faint:] = np.exp(rng.uniform(
            math.log(p.amp_min), math.log(p.amp_max), n_stars - n_faint))
    xs = rng.uniform(0, crop, n_stars)
    ys = rng.uniform(0, crop, n_stars)
    fwhms = rng.uniform(p.fwhm_min, p.fwhm_max, n_stars)
    star_boxes = []  # (y0, y1, x0, x1, amp) for knock-out + recovery
    for amp, y, x, fwhm in zip(amps, ys, xs, fwhms):
        size = int(round(max(9.0, 6.0 * fwhm)))
        if size % 2 == 0:
            size += 1
        kern = _moffat_kernel(fwhm, p.moffat_beta, size)
        # Peak-amplitude semantics (bug fix 2026-11-09, old session):
        # _moffat_kernel is integral-normalised (peak = 0.083·amp for
        # FWHM 3/β 4.765) — the "faint 8–64 ADU" band was actually sub-2σ
        # stars (amp=8 → 0.24σ peak) that Bayes-MMSE correctly erases,
        # explaining canary 0.21 / flux-ratio 0.582.  Normalise so
        # ``amp`` = PEAK ADU above sky (master-units reading of D5).
        kern = kern / kern.max()
        half = size // 2
        y0, y1 = int(max(0, y - half)), int(min(crop, y + half + 1))
        x0, x1 = int(max(0, x - half)), int(min(crop, x + half + 1))
        ky0, ky1 = y0 - int(y - half), y1 - int(y - half)
        kx0, kx1 = x0 - int(x - half), x1 - int(x - half)
        clean[y0:y1, x0:x1] += amp * kern[ky0:ky1, kx0:kx1]
        star_boxes.append((y0, y1, x0, x1, amp))

    weight = np.ones((crop, crop), dtype=np.float32)
    meta = {"star_boxes": star_boxes, "n_stars": n_stars}

    if anomalies:
        # Saturation: pixels above ceiling are masked (cannot be recovered).
        sat = clean > p.max_adus
        clean = np.minimum(clean, p.max_adus)
        weight[sat] = 0.0
        meta["saturation_px"] = int(sat.sum())

        # Cosmic rays: short bright elongated clusters.
        if rng.random() < p.cr_rate:
            y0 = rng.integers(0, crop)
            x0 = rng.integers(0, crop)
            ang = rng.uniform(0, math.pi)
            length = rng.integers(3, 11)
            y1 = int(np.clip(y0 + length * math.sin(ang), 0, crop - 1))
            x1 = int(np.clip(x0 + length * math.cos(ang), 0, crop - 1))
            m = _line_mask((crop, crop), y0, x0, y1, x1, width=1)
            clean[m] += rng.uniform(300.0, 3000.0)
            weight[m] = 0.0
            meta["cr_px"] = int(m.sum())

        # Hot pixels: 1-2 px bright spikes.
        if rng.random() < p.hotpix_rate:
            n_hot = rng.poisson(2.0)
            for _ in range(int(n_hot)):
                y = rng.integers(0, crop)
                x = rng.integers(0, crop)
                clean[y, x] += rng.uniform(500.0, 5000.0)
                y0l, y1l = max(0, y - 1), min(crop, y + 2)
                x0l, x1l = max(0, x - 1), min(crop, x + 2)
                weight[y0l:y1l, x0l:x1l] = 0.0
                meta.setdefault("hot_px", 0)
                meta["hot_px"] += 1

        # Star knock-out (Seestar-style per-frame suppression): scrub a
        # bright star's region to background and mask it.
        if rng.random() < p.dropout_rate and star_boxes:
            y0, y1, x0, x1, amp = star_boxes[rng.integers(0, len(star_boxes))]
            w = x1 - x0
            h = y1 - y0
            if w > 2 and h > 2:
                boost = rng.uniform(0.0, 5.0)
                clean[y0:y1, x0:x1] = p.bias + boost
                weight[y0:y1, x0:x1] = 0.0
                meta["knockout_px"] = w * h

        # Streak: full-crop line (airplane/transient).
        if rng.random() < p.streak_rate:
            y0 = rng.integers(0, crop)
            x0 = rng.integers(0, crop)
            ang = rng.uniform(0, math.pi)
            r = max(crop, int(crop * 1.5))
            y1 = int(np.clip(y0 + r * math.sin(ang), 0, crop - 1))
            x1 = int(np.clip(x0 + r * math.cos(ang), 0, crop - 1))
            m = _line_mask((crop, crop), y0, x0, y1, x1, width=2)
            clean[m] += rng.uniform(150.0, 1200.0)
            weight[m] = 0.0
            meta["streak_px"] = int(m.sum())

    # Vignette (signal): radial falloff toward corners, weight stays 1.
    if p.vignette_depth > 0:
        yy, xx = np.mgrid[0:crop, 0:crop]
        nx = (xx - (crop - 1) / 2.0) / ((crop - 1) / 2.0)
        ny = (yy - (crop - 1) / 2.0) / ((crop - 1) / 2.0)
        falloff = 1.0 - p.vignette_depth * np.sqrt(nx * nx + ny * ny)
        clean *= falloff.astype(np.float32)

    # Photon noise + read noise.  Signal is measured ABOVE the bias
    # pedestal: electrons = (clean - bias) / gain, then ADU = gain*e + bias.
    # (The bias is a camera offset, not a photon source.)
    # Master-domain mode: additive Gaussian at deployment stack depth
    # (CLT) — σ = master_sigma per pixel (conference D1).
    if p.noise_mode == "master_gaussian":
        noise = rng.normal(0.0, p.master_sigma, clean.shape).astype(np.float32)
        if p.master_noise_corr > 0:
            # Real master noise is NOT white: stacking plus sub-pixel
            # resampling correlates neighbouring pixels.  Measured on the v3
            # masters 2026-11-10 (high-pass on an empty-sky block):
            #   M45 lag-1 0.76 · M42 0.73 · M87 0.66, lag-2 ~0.15-0.28
            # while the synthetic noise was iid.  A separable recursive filter
            # reproduces that shape: out = (1-a)·eps + a·out(neighbour) gives
            # lag-1 = a along each axis, then renormalise to keep sigma.
            noise = _correlate_noise(noise, float(p.master_noise_corr))
            std = float(noise.std())
            if std > 0:
                noise *= p.master_sigma / std
        noisy = (clean + noise).astype(np.float32)
    else:
        signal_e = np.maximum(clean - p.bias, 0.0) / p.gain
        noisy = rng.poisson(signal_e).astype(np.float32) * p.gain
        if p.read_noise > 0:
            noisy += rng.normal(0.0, p.read_noise, noisy.shape).astype(np.float32)
        noisy += p.bias
        noisy = noisy.astype(np.float32)
    meta["sky"] = float(p.bias + p.sky_signal)
    meta["noise_mode"] = p.noise_mode
    meta["sigma"] = float(p.master_sigma if p.noise_mode == "master_gaussian"
                          else math.sqrt(p.gain * p.sky_signal))

    noisy3 = np.stack([noisy] * 3, axis=-1)
    clean3 = np.stack([clean] * 3, axis=-1)
    w3 = np.stack([weight] * 3, axis=-1)
    meta["tag"] = tag
    return SynthCrop(noisy=noisy3, clean=clean3, weight=w3, meta=meta)


# ---------------------------------------------------------------------------
# Golden stats probe (test contract)
# ---------------------------------------------------------------------------

def _correlate_noise(noise: np.ndarray, rho: float) -> np.ndarray:
    """Give white noise the lag structure measured on real stacks.

    Real master noise is correlated by stacking plus sub-pixel resampling.  On
    the v3 masters (high-pass over an empty-sky block, 2026-11-10) the lag-1
    autocorrelation is 0.76 (M45) / 0.73 (M42) / 0.66 (M87), lag-2 is
    0.15-0.28, lag-3 ~0 — while the synthetic noise was iid white.

    Blurring white noise gives autocorr(lag) = exp(-lag^2/(4 sigma^2)), so
    lag-1 = rho fixes sigma = 0.5*sqrt(-1/ln rho) (0.83 px at rho 0.66, 0.95 px
    at 0.76) and lag-2 follows as rho^4 = 0.19/0.33 (measured 0.15-0.28).
    A three-tap [c,1,c] kernel was tried first and cannot exceed lag-1 = 0.667,
    so it silently returned white noise for rho > 0.71.
    """
    rho = float(np.clip(rho, 0.0, 0.95))
    if rho <= 0.01:
        return noise
    sigma = 0.5 * math.sqrt(-1.0 / math.log(rho))
    radius = max(1, int(math.ceil(3.0 * sigma)))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps = (taps / taps.sum()).astype(np.float32)
    out = np.array(noise, dtype=np.float32, copy=True)
    for axis in (0, 1):
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0)
                              for a in (0, 1)], mode="edge")
        acc = np.zeros_like(out)
        length = out.shape[axis]
        for index, tap in enumerate(taps):
            if axis == 0:
                acc += tap * padded[index:index + length, :]
            else:
                acc += tap * padded[:, index:index + length]
        out = acc
    return out


def probe_noise_stats(noisy: np.ndarray, clean: np.ndarray, params: SynthParams):
    """Return (mean_diff, std_noisy, std_expected) on a flat crop.

    Used by the golden test to verify the injected noise matches the
    requested sensor model within tolerance.
    """
    resid = noisy - clean  # both carry the same bias — residual is pure noise
    # var(ADU) = gain^2 * var(Poisson(e)) = gain * (clean - bias)
    signal = float(np.maximum(clean - params.bias, 0.0).mean())
    expected_std = math.sqrt(params.gain * signal) + params.read_noise
    return float(resid.mean()), float(resid.std()), float(expected_std)
