#!/usr/bin/env python3
"""ring_snr -- scale-free ring/nebula SNR metric for the AstroStack acceptance.

MISSION
-------
Formalizes the ring-SNR number that drives the "dep hon Siril" (prettier than
Siril) acceptance of NGC 7293 masters, so every pipeline change is measured,
not guessed.  Siril's master is the reference; ours must score >= 0.9 of it.

METRIC DEFINITION (per master, on the GREEN plane; R/B variants use the same
recipe on their own plane with the same blob)
-------
1. Band-pass map       D = G(plane, sigma=6) - G(plane, sigma=18).
                       Keeps compact structure, rejects the large-scale
                       light-pollution gradient.  Scale-free (linear in ADU or
                       normalized masters).
2. Noise scale         sigma_hat = 1.4826 * MAD(D) over the interior
                       (15% border excluded on every side).
3. Auto-locate blob    The spec called for argmax(D); empirically the raw
                       argmax lands on the brightest compact STAR (measured on
                       the acceptance masters), so the locator is:
                         a) components of D > 3*sigma_hat;
                         b) reject star-like components (peak > 25*sigma_hat
                            with rms radius < 25 px) and components whose
                            centroid falls in the excluded border;
                         c) integrate what is left: S = G(D_clean, sigma=40);
                         d) seed = argmax(S) in the interior;
                         e) blob = S-weighted centroid of the connected
                            half-max region (S > 0.5*S[seed]) containing the
                            seed.  For a symmetric ring this is the ring centre.
                       The raw DoG argmax is returned as 'dog_argmax' for
                       transparency.  cy/cx pin the blob and skip 3d/3e
                       (needed for masters where unsupervised location is
                       defeated by recovered-star clumps).
4. ring_med            median of the plane over {D_ch > 3*sigma_hat_ch} inside
                       the 130x130 box centred on the blob (star px removed).
                       Empty mask falls back to the plain box median.
5. Backgrounds         local annulus 150 <= r < 250 px and far annulus
                       300 <= r < 500 px around the blob: median + std each.
6. Scores              ring_snr_local = (ring_med - local_med) / local_std
                       ring_snr_far   = (ring_med - far_med)   / far_std
                       Both are invariant to gain and offset of the master.

CLI
---
    py -3.13 scripts/ring_snr.py <fits> [fits2 ...] [--cy Y --cx X]

prints one comparison row per master plus the SNRloc(G) ratio against the
first master (the reference).  Self-contained: numpy + scipy + astropy only.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

SIGMA_IN = 6.0          # DoG inner sigma (px)
SIGMA_OUT = 18.0        # DoG outer sigma (px)
BORDER_FRAC = 0.15      # excluded border fraction on every side
MASK_NSIGMA = 3.0       # structure mask threshold, in sigma_hat units
STAR_PEAK_NSIGMA = 25.0  # peak above this (and compact) => star-like
STAR_RMS_MAX = 25.0     # compactness bound for star rejection (px)
SIG_S = 40.0            # integration scale of the cleaned DoG map (px)
BOX_HALF = 65           # 130x130 measurement box half-width (px)
LOCAL_R = (150.0, 250.0)  # local background annulus (px)
FAR_R = (300.0, 500.0)    # far background annulus (px)


def _dog(plane: np.ndarray) -> np.ndarray:
    """DoG band-pass: keeps compact structure, kills the LP gradient."""
    return (ndimage.gaussian_filter(plane, SIGMA_IN)
            - ndimage.gaussian_filter(plane, SIGMA_OUT))


def _robust_sigma(a: np.ndarray) -> float:
    """1.4826 * MAD -- robust noise scale of the DoG map."""
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    med = float(np.median(a))
    return 1.4826 * float(np.median(np.abs(a - med)))


def _interior(shape):
    """Interior slices with the 15% border excluded on every side."""
    h, w = shape
    y0, y1 = int(h * BORDER_FRAC), int(math.ceil(h * (1.0 - BORDER_FRAC)))
    x0, x1 = int(w * BORDER_FRAC), int(math.ceil(w * (1.0 - BORDER_FRAC)))
    return (slice(y0, y1), slice(x0, x1))


def _star_component_mask(D: np.ndarray, sigma: float, interior) -> np.ndarray:
    """Pixel mask of star-like (compact, very peaked) DoG components plus
    components centred in the excluded border.  Extended structures (the ring
    itself) are always kept."""
    lab, n = ndimage.label(D > MASK_NSIGMA * sigma)
    out = np.zeros(D.shape, bool)
    if n == 0:
        return out
    y0, y1 = interior[0].start, interior[0].stop
    x0, x1 = interior[1].start, interior[1].stop
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        vals = D[sl][m]
        peak = float(vals.max())
        ys, xs = np.nonzero(m)
        cy = float(ys.mean()) + sl[0].start
        cx = float(xs.mean()) + sl[1].start
        inside = (y0 <= cy < y1) and (x0 <= cx < x1)
        reject = False
        if not inside:
            reject = True
        elif peak > STAR_PEAK_NSIGMA * sigma:
            yy = ys + sl[0].start - cy
            xx = xs + sl[1].start - cx
            rms = float(np.sqrt((yy * yy + xx * xx).mean()))
            reject = rms < STAR_RMS_MAX
        if reject:
            out[sl] |= m
    return out


def _locate(green: np.ndarray, cy, cx):
    """Return (blob, D_clean, sigma_hat, dog_argmax, how, star_px)."""
    D = _dog(green)
    interior = _interior(D.shape)
    sub = D[interior[0], interior[1]]
    if not np.isfinite(sub).any():
        raise ValueError("DoG map has no finite pixels inside the interior")
    f = np.nanargmax(sub)
    iy, ix = np.unravel_index(f, sub.shape)
    argmax = (int(iy + interior[0].start), int(ix + interior[1].start))
    sigma = _robust_sigma(sub)
    star_px = _star_component_mask(D, sigma, interior)
    Dc = np.where(star_px, 0.0, D)
    if cy is not None and cx is not None:
        blob = (int(cy), int(cx))
        return blob, Dc, sigma, argmax, "pinned", star_px
    S = ndimage.gaussian_filter(Dc, SIG_S)
    sy, sx = np.unravel_index(
        np.argmax(S[interior[0], interior[1]]), S[interior[0], interior[1]].shape)
    sy += interior[0].start
    sx += interior[1].start
    if S[sy, sx] <= 0.0:
        blob = (int(sy), int(sx))
        return blob, Dc, sigma, argmax, "auto", star_px
    half = 0.5 * float(S[sy, sx])
    rlab, _ = ndimage.label(S > half)
    rid = rlab[sy, sx]
    ys, xs = np.nonzero(rlab == rid)
    w = np.clip(S[ys, xs] - half, 1e-15, None)
    by = float(np.average(ys, weights=w)) + 0.0
    bx = float(np.average(xs, weights=w)) + 0.0
    # keep the blob inside the interior
    by = min(max(by, interior[0].start), interior[0].stop - 1)
    bx = min(max(bx, interior[1].start), interior[1].stop - 1)
    return (int(round(by)), int(round(bx))), Dc, sigma, argmax, "auto", star_px


def _measure_plane(plane: np.ndarray, Dclean: np.ndarray, sigma: float,
                   cy: int, cx: int, r: np.ndarray) -> dict:
    """ring_med / annulus stats / SNRs for one plane at a fixed blob."""
    T = MASK_NSIGMA * sigma
    h, w = plane.shape
    ys = slice(max(0, cy - BOX_HALF), min(h, cy + BOX_HALF + 1))
    xs = slice(max(0, cx - BOX_HALF), min(w, cx + BOX_HALF + 1))
    box_vals = plane[ys, xs]
    m = Dclean[ys, xs] > T  # NaN compares False
    if m.any():
        ring_med = float(np.nanmedian(box_vals[m]))
    else:
        ring_med = float(np.nanmedian(box_vals))
    lm = (r >= LOCAL_R[0]) & (r < LOCAL_R[1])
    fm = (r >= FAR_R[0]) & (r < FAR_R[1])
    lv = plane[lm]
    fv = plane[fm]
    lv = lv[np.isfinite(lv)]
    fv = fv[np.isfinite(fv)]
    lmed = float(np.median(lv)) if lv.size else float("nan")
    lstd = float(np.std(lv)) if lv.size else float("nan")
    fmed = float(np.median(fv)) if fv.size else float("nan")
    fstd = float(np.std(fv)) if fv.size else float("nan")

    def _snr(num_med: float, bg_med: float, bg_std: float) -> float:
        if not np.isfinite(bg_std) or bg_std <= 0.0:
            return float("nan")
        return (num_med - bg_med) / bg_std

    return {
        "ring_med": ring_med,
        "n_ring_mask": int(m.sum()),
        "local_med": lmed, "local_std": lstd, "n_local": int(lv.size),
        "far_med": fmed, "far_std": fstd, "n_far": int(fv.size),
        "ring_snr_local": _snr(ring_med, lmed, lstd),
        "ring_snr_far": _snr(ring_med, fmed, fstd),
    }


_GREEN_KEYS = ("ring_med", "n_ring_mask", "local_med", "local_std", "n_local",
               "far_med", "far_std", "n_far", "ring_snr_local", "ring_snr_far")


def _first_data_hdu(path) -> np.ndarray:
    with fits.open(str(path)) as hdul:
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                return np.asarray(hdu.data, dtype=np.float64)
    raise ValueError(f"no image data found in {path}")


def _to_planes(data: np.ndarray):
    """({R,G,B} planes, mode) from (3,H,W)/(1,H,W)/(H,W,3)/(H,W)."""
    if data.ndim == 2:
        return {"R": data, "G": data, "B": data}, "mono"
    if data.ndim == 3:
        if data.shape[0] == 1:
            p = data[0]
            return {"R": p, "G": p, "B": p}, "mono"
        if data.shape[0] == 3:
            return {"R": data[0], "G": data[1], "B": data[2]}, "color"
        if data.shape[2] == 1:
            p = data[:, :, 0]
            return {"R": p, "G": p, "B": p}, "mono"
        if data.shape[2] == 3:
            t = np.moveaxis(data, 2, 0)
            return {"R": t[0], "G": t[1], "B": t[2]}, "color"
    raise ValueError(f"unsupported master shape {data.shape}")


def ring_snr(master_path, cy=None, cx=None) -> dict:
    """Ring-SNR of a stacked master.

    master_path : FITS path; channels-first (3,H,W) RGB (AstroStack CLI and
        Siril RGB saves) or mono (H,W); (H,W,3) and (1,H,W) also accepted.
    cy, cx      : optional blob position (row, col).  When omitted, the blob is
        auto-located on the green plane (see module docstring).

    Returns a dict; scale-free (identical scores for ADU or normalized
    masters).  Keys: ring_snr_local, ring_snr_far, blob=(cy,cx), local_std,
    plus ring_med/local_med/far_med/far_std, per-channel ring_snr_local_R/B,
    ring_snr_far_R/B, local_std_R/B, and diagnostics (dog_argmax, mode,
    locate, n_* counts).
    """
    data = _first_data_hdu(master_path)
    planes, mode = _to_planes(data)
    green = planes["G"]
    h, w = green.shape
    blob, Dc, sig_g, argmax, how, star_px = _locate(green, cy, cx)
    by, bx = blob

    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - by, xx - bx).astype(np.float32)

    out = {
        "blob": (int(by), int(bx)),
        "dog_argmax": argmax,
        "mode": mode,
        "locate": how,
    }
    g = _measure_plane(green, Dc, sig_g, by, bx, r)
    for k in _GREEN_KEYS:
        out[k] = g[k]
    if mode == "mono":
        # R/B variants are the same pixels: report identical values.
        for k in _GREEN_KEYS:
            out[k + "_R"] = g[k]
            out[k + "_B"] = g[k]
        return out
    interior = _interior(green.shape)
    for ch, suffix in (("R", "_R"), ("B", "_B")):
        Dch = _dog(planes[ch])
        Dch[star_px] = 0.0
        sig_ch = _robust_sigma(Dch[interior[0], interior[1]])
        st = _measure_plane(planes[ch], Dch, sig_ch, by, bx, r)
        for k in _GREEN_KEYS:
            out[k + suffix] = st[k]
    return out


def _short(path: str, width: int = 42) -> str:
    s = str(path)
    if len(s) <= width:
        return s
    return "..." + s[-(width - 3):]


def _fmt(x: float, spec: str) -> str:
    try:
        return format(x, spec)
    except (TypeError, ValueError):
        return str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="ring_snr.py",
        description="Ring-SNR acceptance metric for stacked masters (see module docstring).")
    ap.add_argument("masters", nargs="+", help="master FITS files (RGB or mono)")
    ap.add_argument("--cy", type=int, default=None,
                    help="pin blob row (skips auto-location)")
    ap.add_argument("--cx", type=int, default=None,
                    help="pin blob column (skips auto-location)")
    args = ap.parse_args(argv)

    rows = []
    for p in args.masters:
        try:
            rows.append((p, ring_snr(p, cy=args.cy, cx=args.cx)))
        except Exception as exc:  # keep going; report at the end
            print(f"ERROR reading {p}: {exc}", file=sys.stderr)
    if not rows:
        return 1

    print("# ring-SNR: ring_med = median of green over DoG(6,18) > 3*sigma_hat in a"
          " 130x130 box at the blob;")
    print("# SNRloc/far = (ring_med - annulus median) / annulus std, annuli 150-250"
          " / 300-500 px; scale-free.")
    hdr = (f"{'master':<42} {'mode':<4} {'blob(cy,cx)':>13} {'SNRloc(G)':>10} "
           f"{'SNRfar(G)':>10} {'SNRloc(R)':>10} {'SNRloc(B)':>10} {'locStd(G)':>11} {'nmask':>7}")
    print(hdr)
    for p, d in rows:
        by, bx = d["blob"]
        print(f"{_short(p):<42} {d['mode']:<4} {f'({by},{bx})':>13} "
              f"{_fmt(d['ring_snr_local'], '10.3f')} {_fmt(d['ring_snr_far'], '10.3f')} "
              f"{_fmt(d['ring_snr_local_R'], '10.3f')} {_fmt(d['ring_snr_local_B'], '10.3f')} "
              f"{_fmt(d['local_std'], '11.4g')} {d['n_ring_mask']:>7d}")
    ref = rows[0][1]["ring_snr_local"]
    print("")
    print("SNRloc(G) ratio vs first master (first = reference; acceptance target >= 0.90):")
    for p, d in rows:
        v = d["ring_snr_local"] / ref if ref and np.isfinite(ref) else float("nan")
        print(f"    {_short(p):<42} {_fmt(v, '.3f')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
