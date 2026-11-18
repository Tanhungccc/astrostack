"""verify_local_bayes.py — the analytic-denoise acceptance gate (card 61).

Ported from `alcyone_lab/eval_frontier.py` on 2026-11-18 at the user's direction:
"any PR that wants to merge into master must pass this wall".  Self-contained on
purpose — it depends on nothing but numpy/scipy/astropy plus the estimator module, so
it can gate a branch without the lab's other files.

Four axes + one injection test, all measured on the image being tested:

  noise   high-pass MAD ratio on sky pixels          <= 0.35
  faint   band (1.5-5 sigma above sky) mean ratio    0.98 .. 1.05
  star    aperture flux ratio at PINNED positions    0.98 .. 1.02
  fwhm    PSF width ratio at PINNED positions        0.95 .. 1.05
  P8@4s   paired-injection recovery at peak=4*sigma  1 +- 0.15

`star` and `fwhm` are pinned to the input's own star catalog: comparing auto-selected
samples is how a "+11 % PSF damage" was reported once when nothing had been touched
(lesson S35).  NaN means "not computable on this crop" and never fails a gate.

Usage:
    PYTHONPATH=<snapshot>/src py -3.13 scripts/verify_local_bayes.py \
        --estimator-path D:/tapcode/alcyone_lab \
        --masters-dir D:/tapcode/astro_masters \
        --fields M42_master_v3 M45_master_v3 Eagle_master_v3 M87_master_v3 \
        --report out.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

GATE = {"noise_max": 0.35, "faint": (0.98, 1.05), "star": (0.98, 1.02),
        "fwhm": (0.95, 1.05), "p8_tol": 0.15, "p8_sigma": 4.0}


def luma(a: np.ndarray) -> np.ndarray:
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def rs(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def peaks_of(a: np.ndarray, k: float = 20.0) -> np.ndarray:
    from scipy.ndimage import maximum_filter

    lum = luma(a) if a.ndim == 3 else a
    sky, sig = float(np.median(lum)), rs(lum)
    pk = (lum == maximum_filter(lum, 5)) & (lum > sky + k * sig)
    return np.argwhere(pk)


def flux_at(a: np.ndarray, ys, xs, ap: float = 5.0) -> np.ndarray:
    lum = luma(a) if a.ndim == 3 else a
    rad = 16
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    dist = np.hypot(xx, yy)
    core = dist <= ap
    ann = (dist > ap + 3) & (dist <= ap + 7)
    out = []
    for y, x in zip(ys, xs):
        if y < rad or x < rad or y >= lum.shape[0] - rad or x >= lum.shape[1] - rad:
            continue
        sub = lum[y - rad:y + rad + 1, x - rad:x + rad + 1]
        bg = float(np.median(sub[ann]))
        f = float((sub[core] - bg).sum())
        if f > 0:
            out.append(f)
    return np.asarray(out)


def fwhm_at(a_in: np.ndarray, a_out: np.ndarray, min_sep: float = 30.0):
    """Median FWHM via 9x9 moments at the INPUT's peak positions (pinned)."""
    import astrostack.qc.beauty_metrics as bm

    def plane(arr):
        return bm.as_planes(arr, pattern="GRBG")[0]

    def measure(plane_arr, pts, iso):
        vals = []
        for i, (y, x) in enumerate(pts):
            y, x = int(y), int(x)
            sky = bm._annulus_sky(plane_arr, y, x)
            if not np.isfinite(sky):
                continue
            sigma, _r, _p, _c = bm._moments(plane_arr, y, x, sky)
            if np.isfinite(sigma) and iso[i]:
                vals.append(bm.FWHM_PER_SIGMA * sigma)
        return np.asarray(vals)

    pa, pb = plane(a_in), plane(a_out)
    pts = bm._candidate_peaks(pa, bm.robust_sky(pa))
    iso = bm._isolation_mask(pts, min_sep)
    vi, vo = measure(pa, pts, iso), measure(pb, pts, iso)
    n = min(len(vi), len(vo))
    if n < 8:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(vi[:n])), float(np.median(vo[:n])), float(np.median(vo[:n] / vi[:n]))


def p8_recovery(crop: np.ndarray, denoise, k_sigma: float, n_src: int = 30,
                seed: int = 11) -> float:
    """Paired injection, peak amplitude = k_sigma * sigma_field (card 61 §14)."""
    from scipy.ndimage import convolve1d

    yy, xx = np.mgrid[-12:13, -12:13]
    kern = (1.0 + (np.hypot(xx, yy) / 3.0) ** 2) ** -3.0
    kern = kern / kern.max()
    rad = 14
    yy2, xx2 = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    d = np.hypot(xx2, yy2)
    core, ann = d <= 7.0, (d > 10.0) & (d <= 14.0)

    def ap(plane, y, x):
        sub = plane[y - rad:y + rad + 1, x - rad:x + rad + 1]
        bg = float(np.median(sub[ann]))
        return float((sub[core] - bg).sum())

    lum = luma(crop)
    sky, sig = float(np.median(lum)), rs(lum)
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(np.abs(lum - sky) < 1.0 * sig)
    idx = rng.choice(len(ys), size=400, replace=False)
    inj, pos = crop.copy(), []
    amp = k_sigma * sig
    for i in idx:
        y, x = int(ys[i]), int(xs[i])
        if y < 20 or x < 20 or y >= crop.shape[0] - 20 or x >= crop.shape[1] - 20:
            continue
        for ch in range(3):
            inj[y - 12:y + 13, x - 12:x + 13, ch] += amp * kern
        pos.append((y, x))
        if len(pos) >= n_src:
            break
    if len(pos) < 8:
        return float("nan")
    out_a, out_b = denoise(crop), denoise(inj)
    la, lb_, oa, ob = (luma(t) for t in (crop, inj, out_a, out_b))
    raw = np.array([ap(lb_, y, x) - ap(la, y, x) for y, x in pos])
    den = np.array([ap(ob, y, x) - ap(oa, y, x) for y, x in pos])
    return float(np.median(den / np.maximum(raw, 1e-9)))


def measure(crop: np.ndarray, out: np.ndarray, denoise) -> dict:
    from scipy.ndimage import gaussian_filter

    li, lo = luma(crop), luma(out)
    sky, sig = float(np.median(li)), rs(li)
    smi, smo = gaussian_filter(li, 40.0), gaussian_filter(lo, 40.0)
    band = (smi - sky >= 1.5 * sig) & (smi - sky <= 5.0 * sig)
    skym = (smi - sky) < 1.0 * sig
    hp_i, hp_o = li - gaussian_filter(li, 8.0), lo - gaussian_filter(lo, 8.0)
    res = {
        "faint": (float((lo[band] - sky).mean() / (li[band] - sky).mean())
                  if band.sum() > 1000 else float("nan")),
        "noise": (float(rs(hp_o[skym]) / max(rs(hp_i[skym]), 1e-9))
                  if skym.sum() > 1000 else float("nan")),
    }
    pk = peaks_of(crop)
    fi, fo = flux_at(crop, pk[:, 0], pk[:, 1]), flux_at(out, pk[:, 0], pk[:, 1])
    n = min(len(fi), len(fo))
    res["star"] = float(np.median(fo[:n] / np.maximum(fi[:n], 1e-9))) if n >= 5 else float("nan")
    _f0, _f1, res["fwhm_ratio"] = fwhm_at(crop, out)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator-path", type=Path, default=None,
                    help="directory holding lab_local_bayes.py; omit when --module is "
                         "importable from PYTHONPATH (e.g. astrostack.ai.local_bayes)")
    ap.add_argument("--module", default="lab_local_bayes")
    ap.add_argument("--masters-dir", type=Path, default=Path("D:/tapcode/astro_masters"))
    ap.add_argument("--fields", nargs="*",
                    default=["M42_master_v3", "M45_master_v3", "Eagle_master_v3", "M87_master_v3"])
    ap.add_argument("--crop", type=int, default=1024)
    ap.add_argument("--p8", action="store_true", help="also run the 4-sigma injection test")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    from astropy.io import fits

    if args.estimator_path is not None:
        sys.path.insert(0, str(args.estimator_path))
    est = importlib.import_module(args.module)
    denoise = lambda c: est.denoise_rgb_fast(c)  # noqa: E731

    rows, all_ok = [], True
    print(f"{'field':18s} {'noise':>6s} {'faint':>7s} {'star':>7s} {'fwhm_r':>7s} "
          f"{'P8@4s':>7s}  gate")
    for name in args.fields:
        m = fits.getdata(args.masters_dir / f"{name}.fits").astype(np.float32)
        if m.ndim == 3 and m.shape[0] == 3:
            m = np.moveaxis(m, 0, -1)
        c = min(args.crop, m.shape[0] // 2, m.shape[1] // 2)
        y0, x0 = m.shape[0] // 3, m.shape[1] // 3
        crop = np.ascontiguousarray(m[y0:y0 + c, x0:x0 + c, :])
        out = denoise(crop)
        r = measure(crop, out, denoise)
        if args.p8:
            r["p8_4sigma"] = p8_recovery(crop, denoise, GATE["p8_sigma"])
        checks = {
            "noise": not np.isfinite(r["noise"]) or r["noise"] <= GATE["noise_max"],
            "faint": not np.isfinite(r["faint"]) or GATE["faint"][0] <= r["faint"] <= GATE["faint"][1],
            "star": not np.isfinite(r["star"]) or GATE["star"][0] <= r["star"] <= GATE["star"][1],
            "fwhm": not np.isfinite(r["fwhm_ratio"]) or GATE["fwhm"][0] <= r["fwhm_ratio"] <= GATE["fwhm"][1],
        }
        if args.p8:
            checks["p8"] = (not np.isfinite(r.get("p8_4sigma", float("nan")))
                            or abs(r["p8_4sigma"] - 1.0) <= GATE["p8_tol"])
        ok = all(checks.values())
        all_ok &= ok
        rows.append({"field": name, **{k: v for k, v in r.items()}, "checks": checks, "pass": ok})
        p8s = f"{r['p8_4sigma']:7.3f}" if args.p8 else f"{'-':>7s}"
        print(f"{name:18s} {r['noise']:6.3f} {r['faint']:7.4f} {r['star']:7.4f} "
              f"{r['fwhm_ratio']:7.3f} {p8s}  {'PASS' if ok else 'FAIL ' + str(checks)}")
    verdict = {"gate": GATE, "rows": rows, "ALL_PASS": bool(all_ok)}
    if args.report:
        args.report.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        print(f"-> {args.report}")
    print(f"\nOVERALL: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
