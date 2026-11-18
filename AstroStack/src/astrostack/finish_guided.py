"""Catalog + photon-recurrence GUIDED finishing.

The validated recipe (chain_050 experiments, 2026-11-01):

1. Plate-solve the stack OFFLINE against the local Gaia cache
   (bright G<12 subset for triangle matching).
2. Protect mask = Gaia star stamps (radius by brightness)  OR  the
   photon-recurrence map (stack-level >2.8-sigma detections over the local
   background — the user's "tần suất photon" principle: real signal hits
   the same sky position every frame; noise does not).
3. Guided denoise: luminance wavelet shrink and chroma smoothing ONLY
   outside the protect mask — background goes velvet while stars keep
   their sparkle (measured: grain 0.55 -> 0.08 ADU, chroma 0.34 -> 0.10,
   top-star SNR 8.7k -> 59k on the 825-frame Helix stack).
4. Multiplicative white balance from Gaia WHITE stars (BP-RP 0.5-0.9,
   ~solar colour): gains make white stars render neutral, which scales the
   nebula's channel ratios photometrically (the SPCC/ColorCalibration
   behaviour Siril users get).

Everything degrades gracefully: no cache, no solve, or too few stars ->
plain (unguided) finishing with a warning in the info dict.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "guided_finish_pass",
    "build_protect_mask",
    "white_balance_from_catalog",
    "solve_stack_wcs",
]


def _gaia_cache_files(cache_dir: Path | None = None):
    cache_dir = cache_dir or (Path.home() / ".astrostack" / "gaia_cache")
    if not cache_dir.exists():
        return []
    return sorted(cache_dir.glob("gaia_*.csv"))


def solve_stack_wcs(lum: np.ndarray, cache_dir: Path | None = None):
    """Offline plate solve against the Gaia cache (bright subset).

    Returns (wcs, rms_arcsec, cache_path) or None when no cache solves.
    """
    import pandas as pd

    from astrostack.celestial.plate_solving import solve_plate

    img = np.nan_to_num(np.asarray(lum, dtype=np.float32))
    # Detect the image stars ONCE (card 73 increment 2, the D4 law at the
    # image level): every cache-file attempt used to re-detect the same
    # stars (measured 31 s per attempt — the 502 s tail on helix_825).
    # The detections are passed to solve_plate unchanged, so the matchers
    # see identical input and the solutions stay bit-exact.
    from astrostack.registration.star_alignment import detect_stars

    detected = detect_stars(img, threshold_factor=3.0, max_stars=60)
    if len(detected) < 3:
        return None
    pixels = np.array([(s.x, s.y) for s in detected[:60]], dtype=float)
    for cf in _gaia_cache_files(cache_dir):
        try:
            df = pd.read_csv(cf)
            df = df[df["phot_g_mean_mag"] < 12.0]
            if len(df) < 10:
                continue
            sol = solve_plate(
                img, df[["ra", "dec"]].to_numpy(), max_stars=60,
                image_pixels=pixels,
            )
            return sol.wcs, float(sol.rms_arcsec), cf
        except Exception:
            continue
    return None


def project_catalog(wcs, shape, cache_path, mag_limit: float = 18.0):
    """All cache stars inside the frame: (x, y, mag, bp_rp) arrays."""
    import pandas as pd

    df = pd.read_csv(cache_path)
    df = df[df["phot_g_mean_mag"] < mag_limit]
    if df.empty:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    H, W = shape[:2]
    xs, ys = wcs.all_world2pix(df["ra"].to_numpy(), df["dec"].to_numpy(), 0)
    ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)
    return (xs[ok], ys[ok], df["phot_g_mean_mag"].to_numpy()[ok],
            df["bp_rp"].to_numpy()[ok])


def build_star_mask(shape, xs, ys, mags) -> np.ndarray:
    """Per-star gaussian stamps, radius grows with brightness."""
    H, W = shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)
    for x, y, m in zip(xs, ys, mags):
        r = 4.0 + max(0.0, (16.0 - m)) * 1.2
        x0, x1 = max(int(x - r), 0), min(int(x + r) + 1, W)
        y0, y1 = max(int(y - r), 0), min(int(y + r) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (r * 0.7) ** 2))
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], g)
    from scipy.ndimage import gaussian_filter

    mask = gaussian_filter(mask, 3.0, mode="nearest")
    return np.clip(mask * 1.5, 0, 1)


def recurrence_map(lum: np.ndarray) -> tuple[np.ndarray, float]:
    """Photon-recurrence detection: pixels persistently above the LOCAL
    background by 2.8 sigma (stacking depth makes this the photon-hit
    frequency test — no catalog needed)."""
    from scipy.ndimage import gaussian_filter, uniform_filter

    L = np.asarray(lum, dtype=np.float32)
    Ls = gaussian_filter(L, 1.0, mode="nearest")
    bg_local = uniform_filter(L, 51, mode="nearest")
    dev = Ls - bg_local
    dev_in = dev[(dev > -1) & (dev < 1)]
    noise = 1.4826 * float(np.median(np.abs(dev_in))) if dev_in.size else 1.0
    det = (dev > 2.8 * max(noise, 1e-3)).astype(np.float32)
    det = gaussian_filter(det, 2.0, mode="nearest")
    return np.clip(det * 3.0, 0, 1), noise


def build_protect_mask(lum: np.ndarray, wcs=None, cache_path=None) -> tuple[np.ndarray, dict]:
    """Combined protect mask: photon recurrence  OR  catalog stars."""
    det, noise = recurrence_map(lum)
    info: dict = {"recurrence_noise_sigma": noise}
    mask = det.copy()
    if wcs is not None and cache_path is not None:
        xs, ys, mags, _bprp = project_catalog(wcs, lum.shape, cache_path)
        if len(xs) >= 10:
            cat = build_star_mask(lum.shape, xs, ys, mags)
            mask = np.maximum(mask, cat)
            info["catalog_stars"] = int(len(xs))
    info["coverage_pct"] = float(100 * (mask > 0.3).mean())
    return mask, info


def white_balance_from_catalog(rgb: np.ndarray, wcs, cache_path,
                               mag_limit: float = 12.5):
    """Multiplicative WB from Gaia WHITE stars (BP-RP 0.5-0.9).

    Gains normalise white stars to neutral; nebula channel ratios scale
    photometrically (G normalised to 1).  Returns (rgb, gains, n_used).
    """
    H, W = rgb.shape[:2]
    xs, ys, mags, bprp = project_catalog(wcs, rgb.shape, cache_path,
                                         mag_limit=mag_limit)
    G = rgb[..., 1]
    # finite-safe: NaN edges must not poison the sky estimate (card 67)
    bgG = float(np.nanmedian(G)) if np.isfinite(G).any() else 0.0
    samples = []
    for x, y, c in zip(xs, ys, bprp):
        if not np.isfinite(c) or not (0.5 <= c <= 0.9):
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < 10 or yi < 10 or xi > W - 10 or yi > H - 10:
            continue
        win = G[yi - 8:yi + 9, xi - 8:xi + 9]
        if win.shape != (17, 17):
            continue
        jy, jx = np.unravel_index(np.argmax(win), win.shape)
        if win[jy, jx] - bgG < 240:  # SNR gate (bright in G)
            continue
        px, py = xi - 8 + jx, yi - 8 + jy
        stamp = rgb[py - 2:py + 3, px - 2:px + 3]
        if stamp.shape != (5, 5, 3) or not np.isfinite(stamp).all():
            continue
        samples.append([float(np.median(stamp[..., i])) for i in range(3)])
    if len(samples) < 3:
        return rgb, (1.0, 1.0, 1.0), len(samples)
    med = np.nanmedian(np.asarray(samples), axis=0)
    gains = med[1] / np.maximum(med, 1e-6)  # G -> 1
    out = rgb.copy()
    for c, g in ((0, gains[0]), (2, gains[2])):
        out[..., c] = rgb[..., c] * g
    return out, (float(gains[0]), 1.0, float(gains[2])), len(samples)


def guided_finish_pass(rgb: np.ndarray, protect: np.ndarray) -> np.ndarray:
    """Luminance wavelet shrink + chroma smoothing OUTSIDE the protect mask.

    NaN-is-a-state handling (the star_integrity lesson, 2026-11-16): a real
    stacked master carries NaN where no input frame covered the pixel, and
    one non-finite sample poisons ``np.median`` below -> ``sig = NaN`` ->
    ``delta`` NaN EVERYWHERE -> the caller used to write an all-zero
    finish artifact from it (caught by the AP-8 self-check on its first
    day, card 67).  Non-finite pixels are therefore filled with their
    channel's finite median for the math and restored to NaN at the end —
    the state is preserved, the statistics are finite-safe.
    """
    from scipy.ndimage import convolve, gaussian_filter

    rgb = np.asarray(rgb, dtype=np.float32)
    bad = ~np.isfinite(rgb).all(axis=2)
    if bad.any():
        rgb = rgb.copy()
        for c in range(3):
            ch = rgb[..., c]
            vals = ch[np.isfinite(ch)]
            fill = float(np.median(vals)) if vals.size else 0.0
            ch[bad] = fill
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    kern = np.outer(k, k)

    def smooth(x, step):
        # à-trous: the FULL B3-spline kernel placed with holes in a
        # (4*step+1)² grid — the kernel itself must never be subsampled
        # (subsampled, it sums to 0.25 and the "residual" carries 75% of
        # the image intensity instead of the detail layer).
        kk = np.zeros((4 * step + 1, 4 * step + 1), dtype=np.float64)
        kk[::step, ::step] = kern
        return convolve(x, kk, mode="nearest")

    Lf = L.astype(np.float64)
    d1 = Lf - smooth(Lf, 2)
    inv = protect < 0.3
    if inv.sum() > 100:
        sig = 1.4826 * float(np.median(np.abs(d1[inv] - np.median(d1[inv]))))
        shrink = np.sign(d1) * np.maximum(np.abs(d1) - 2.5 * sig, 0.0)
        delta = (shrink - d1).astype(np.float32)
    else:
        delta = np.zeros_like(L, dtype=np.float32)
    out = rgb.copy()
    for c in range(3):
        out[..., c] += delta * (1 - protect)
    for c in (0, 2):
        ch = out[..., c] - out[..., 1]
        sm = gaussian_filter(ch, 3.0, mode="nearest")
        out[..., c] = out[..., 1] + protect * ch + (1 - protect) * sm
    if bad.any():
        out[bad] = np.nan  # restore the state; the caller decides the fill
    return out
