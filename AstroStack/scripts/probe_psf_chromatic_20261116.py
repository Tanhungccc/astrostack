#!/usr/bin/env python
"""Probe: chromatic-PSF/COG reality check + master star-integrity + PCC estimator A/B.

Why (card 47, 2026-11-16): a proposal to prioritise "PSF Diagnostics" claimed the Blue
channel PSF is broader than Red (Seestar blue bloat / chromatic aberration) and that this
bias is baked into PCC fluxes.  This script measures that claim and, in the same pass,
answers two questions the claim depends on:

1. how big is the per-channel width / curve-of-growth difference, with identical aperture
   masks and ONE common background annulus so background handling cannot masquerade as
   chromatism, and
2. how much does the photometric *estimator* move PCC (K and scatter) compared with that
   chromatic term — plus whether the master even contains intact stars
   (``--frames`` adds a per-frame registration truth check and a star-flux retention
   measurement, because a smeared master invalidates every photometric conclusion).

Read-only: never writes frames, caches or config; JSON output is opt-in with --json.

Usage::

    PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_psf_chromatic_20261116.py \
        --master D:/tapcode/astro_masters/M45_master_v3.fits --name M45 \
        --max-stars 60 --mag-limit 13

    PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_psf_chromatic_20261116.py \
        --master D:/tapcode/astro_masters/NGC7293_master_v3.fits --name NGC7293 \
        --frames "D:/tapcode/AstroStack/bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit"

Exit codes: 0 = measurements completed; 2 = a field produced no usable sample
(star-poor / no catalog coverage) — that is itself a finding, not a crash.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("ASTROSTACK_GAIA_OFFLINE", "1")

from astropy.io import fits                                    # noqa: E402
from astropy.wcs import WCS                                    # noqa: E402
from scipy.ndimage import maximum_filter                       # noqa: E402
from scipy.spatial import cKDTree                              # noqa: E402

from astrostack.celestial.calib import pcc_v2, psf_photometry as pp, synphot   # noqa: E402
from astrostack.celestial.calib.synphot import XP_GRID_NM as GRID              # noqa: E402
from astrostack.celestial.catalogs.siril_pack import SirilXpPackCollection     # noqa: E402
from astrostack.cfa import debayer_any_pattern                                 # noqa: E402
from astrostack.photometric_calib import field_geometry_from_wcs               # noqa: E402
from astrostack.registration.phase import extract_registration_plane           # noqa: E402
from astrostack.registration.phase import star_map_translation                 # noqa: E402

BENCH = "data/calib/spcc_response_bench"
HALF = 24
BG_IN, BG_OUT = 14.0, 20.0        # common annulus: strictly outside every measured radius
RGROW = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
R_APO = 6.0                       # aperture-estimator radius
SIGMAS = np.arange(0.8, 8.01, 0.2)
MIN_SNR = 8.0                     # amplitude/noise gate: width work needs precision


def responses(profile=f"{BENCH}/seestar.json", lp=f"{BENCH}/seestar_lp.json"):
    """RED/GREEN/BLUE curves on the xp grid, sensor x filter (card 44 §2.3)."""
    sensor, filt = synphot.load_sensor_profile(profile)
    out = {ch: curve.on(GRID).astype(float).copy() for ch, curve in sensor.items()}
    for c in list(filt) + synphot.load_curve_json(lp):
        mult = c.on(GRID).astype(float)
        for ch in out:
            out[ch] *= mult
    return out


def chan_scan(cut, gx, gy, xx, yy, rwin):
    """Per-channel best Gaussian sigma in a FIXED window + flux A*2*pi*sigma^2 + S/N.

    Fixed window is the point: a sigma-dependent window makes the channel comparison
    meaningless (measured 2026-11-16: the sigma-scaled window of
    ``psf_photometry.estimate_psf_sigma`` returns medians that disagree with moments).
    """
    rr2 = (xx - gx) ** 2 + (yy - gy) ** 2
    m = rr2 <= rwin * rwin
    x = xx[m].astype(float); y = yy[m].astype(float); d = rr2[m]
    sig = np.full(3, np.nan); flux = np.full(3, np.nan); snr = np.full(3, np.nan)
    for c in range(3):
        v = cut[..., c][m]
        best = None
        for s in SIGMAS:
            g = np.exp(-d / (2.0 * s * s))
            A = np.stack([g, np.ones(g.size), x, y], 1)
            coef = np.linalg.solve(A.T @ A + 1e-9 * np.eye(4), A.T @ v)
            resid = v - A @ coef
            cost = float(resid @ resid)
            if best is None or cost < best[0]:
                mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
                best = (cost, float(s), float(coef[0]), mad)
        if best and best[2] > 0:
            sig[c] = best[1]; flux[c] = best[2] * 2.0 * np.pi * best[1] ** 2
            snr[c] = best[2] / max(best[3], 1e-12)
    return sig, flux, snr


def growth(cut, xx, yy, gx, gy):
    """F_channel(r) for every r in RGROW with ONE common plane background."""
    rr = np.hypot(xx - gx, yy - gy)
    ann = (rr >= BG_IN) & (rr <= BG_OUT)
    if ann.sum() < 30:
        return None
    A = np.stack([np.ones(int(ann.sum())), xx[ann].astype(float), yy[ann].astype(float)], 1)
    coef = [np.linalg.lstsq(A, cut[ann, c], rcond=None)[0] for c in range(3)]
    F = np.zeros((3, len(RGROW)))
    for k, r in enumerate(RGROW):
        m = rr <= r
        for c in range(3):
            F[c, k] = float((cut[m, c] - (coef[c][0] + coef[c][1] * xx[m] + coef[c][2] * yy[m])).sum())
    return F


def paired(v):
    """robust median +- SE of a median (1.2533*MAD/sqrt(n)) — doctrine: no naked means."""
    med = float(np.median(v))
    se = 1.2533 * float(np.median(np.abs(v - med))) / np.sqrt(len(v))
    return [round(med, 4), round(se, 4)]


def slope(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 12:
        return None
    return {"n": int(m.sum()), "slope": round(float(np.polyfit(x[m], y[m], 1)[0]), 4),
            "corr": round(float(np.corrcoef(x[m], y[m])[0, 1]), 2)}


def psf_and_colours(rgb, wcs, mag_limit, pack_dir):
    ra0, dec0, rad = field_geometry_from_wcs(wcs, rgb.shape[:2])
    cat = SirilXpPackCollection(pack_dir).cone_search_decoded(
        ra0, dec0, rad * 1.05, mag_limit=mag_limit)
    if cat is None or int(cat["ra"].size) == 0:
        return None, None, None
    px, py = wcs.all_world2pix(cat["ra"], cat["dec"], 0)
    resp = responses()
    crg, cbg = synphot.expected_channel_ratios(np.clip(cat["xp_flux"], 0.0, None), GRID, resp)
    return {"px": np.asarray(px, float), "py": np.asarray(py, float), "cat": cat}, (crg, cbg), resp


def fit_k(flux, crg, cbg, wrg, wbg):
    irg = flux[:, 0] / flux[:, 1]; ibg = flux[:, 2] / flux[:, 1]
    v = np.isfinite(irg) & np.isfinite(ibg) & (irg > 0) & (ibg > 0) & (crg > 0) & (cbg > 0)
    a_r, b_r, _, dex_r, _ = pcc_v2._robust_fit(crg[v], irg[v])
    a_b, b_b, _, dex_b, _ = pcc_v2._robust_fit(cbg[v], ibg[v])
    K = np.array([1.0 / (a_r + b_r * wrg), 1.0, 1.0 / (a_b + b_b * wbg)])
    res_b = np.full(len(flux), np.nan)
    res_b[v] = np.log10(ibg[v]) - np.log10(np.clip(a_b + b_b * cbg[v], 1e-12, None))
    return K, (dex_r, dex_b), res_b, int(v.sum())


def probe_master(path, name, args):
    d = fits.getdata(path).astype(np.float64); h = fits.getheader(path)
    rgb = np.moveaxis(d, 0, -1) if d.ndim == 3 and d.shape[0] == 3 else d
    H, W = rgb.shape[:2]
    clip = np.array([np.percentile(rgb[..., c], 99.9999) for c in range(3)])
    sky = float(np.median(rgb[..., 1]))
    w = WCS(h); w = w.sub([1, 2]) if w.pixel_n_dim > 2 else w
    out = {"name": name, "master": path, "shape": [H, W], "scale_arcsec_px": round(
        float(abs(h.get("CD1_1", h.get("PC1_1", 0.0))) * abs(h.get("CDELT1", 1.0)) * 3600.0), 3),
        "sky": round(sky, 1), "max_over_sky": round(float(rgb.max() / sky), 2)}
    loc = maximum_filter(rgb[..., 1], size=9)
    mad = 1.4826 * float(np.median(np.abs(rgb[..., 1] - sky)))
    out["n_peaks_gt10mad"] = int(((rgb[..., 1] == loc) & (rgb[..., 1] > sky + 10 * mad)).sum())

    got, colours, _ = psf_and_colours(rgb, w, args.mag_limit, args.xp_pack_dir)
    if got is None:
        return {**out, "error": "no_catalog_coverage"}
    px, py, cat = got["px"], got["py"], got["cat"]
    crg, cbg = colours
    inb = np.where((px > HALF + 1) & (px < W - HALF - 1) & (py > HALF + 1) & (py < H - HALF - 1))[0]
    tree = cKDTree(np.stack([px[inb], py[inb]], 1))
    near = np.zeros(len(inb), bool)
    for i, j in tree.query_pairs(args.min_sep_px):
        near[i] = near[j] = True
    iso = inb[~near]
    sg = pp.estimate_psf_sigma(rgb, px, py, params=pp.PSFPhotParams())
    phot = pp.forced_psf_photometry(rgb, px, py, pp.PSFPhotParams(psf_sigma_px=sg))
    yy, xx = np.mgrid[0:2 * HALF + 1, 0:2 * HALF + 1]
    pk = np.array([rgb[int(round(py[i])) - HALF:int(round(py[i])) + HALF + 1,
                        int(round(px[i])) - HALF:int(round(px[i])) + HALF + 1, 1].max() for i in iso])
    S, FC, FA, E0, G, used = [], [], [], [], [], []
    for k in np.argsort(-pk):
        if len(S) >= args.max_stars:
            break
        i = iso[k]
        if not (np.isfinite(phot.fluxes[i]).all() and (phot.fluxes[i] > 0).all()):
            continue
        xi, yi = int(round(px[i])), int(round(py[i]))
        cut = rgb[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1, :]
        if (cut[HALF - 3:HALF + 4, HALF - 3:HALF + 4, :].max(axis=(0, 1)) >= 0.98 * clip).any():
            continue
        gx, gy, _ = pp._refine_centroid(cut.sum(2), HALF, HALF, 4.0)
        sc, fc, snr = chan_scan(cut, gx, gy, xx, yy, 12.0)
        fg = growth(cut, xx, yy, gx, gy)
        if not (np.isfinite(sc).all() and np.isfinite(fc).all() and snr.min() >= MIN_SNR):
            continue
        if fg is None or not (np.isfinite(fg).all() and (fg > 0).all()):
            continue
        S.append(sc); FC.append(fc); G.append(fg); FA.append(fg[:, RGROW.index(R_APO)])
        E0.append(phot.fluxes[i]); used.append(i)
    if len(S) < args.min_sample:
        return {**out, "error": f"too_few_usable_stars({len(S)})"}
    S = np.array(S); FC = np.array(FC); G = np.array(G); FA = np.array(FA); E0 = np.array(E0)
    conc = np.log10(G[:, :, RGROW.index(2.0)] / G[:, :, RGROW.index(6.0)])
    cog = np.log10(G[:, :, RGROW.index(6.0)] / G[:, :, RGROW.index(12.0)])
    dBR = S[:, 2] - S[:, 0]; dGR = S[:, 1] - S[:, 0]
    white = synphot.white_reference_spectrum(f"sed:{BENCH}/wb_avg_spiral.json", GRID)
    wrg, wbg = synphot.white_reference_ratios(white, responses(), GRID)
    used = np.array(used, int)
    K0, dex0, res0, n0 = fit_k(E0, crg[used], cbg[used], wrg, wbg)
    K1, dex1, _, n1 = fit_k(FC, crg[used], cbg[used], wrg, wbg)
    K2, dex2, _, n2 = fit_k(FA, crg[used], cbg[used], wrg, wbg)
    out.update({
        "n_star": int(len(S)), "n_cat": int(len(px)), "sigma_engine": round(float(sg), 3),
        "sigma_scan_med_RGB": [round(float(v), 3) for v in np.median(S, 0)],
        "chromatism": {
            "dBR_sigma_px": paired(dBR), "dGR_sigma_px": paired(dGR),
            "frac_B_gt_R": round(float(np.mean(dBR > 0)), 3),
            "dconc_BR_dex": paired(conc[:, 2] - conc[:, 0]),
            "dconc_GR_dex": paired(conc[:, 1] - conc[:, 0]),
            "dcog_BR_dex": paired(cog[:, 2] - cog[:, 0]),
            "conc_med_dex_RGB": [round(float(np.median(conc[:, c])), 4) for c in range(3)],
        },
        "estimators": {
            "E0_psf_shared_sigma": {"K_G1": [round(float(v), 3) for v in K0],
                                     "dex": [round(float(dex0[0]), 3), round(float(dex0[1]), 3)], "n": n0},
            "C1_psf_per_channel_sigma": {"K_G1": [round(float(v), 3) for v in K1],
                                          "dex": [round(float(dex1[0]), 3), round(float(dex1[1]), 3)], "n": n1},
            "A1_aperture_r6": {"K_G1": [round(float(v), 3) for v in K2],
                                "dex": [round(float(dex2[0]), 3), round(float(dex2[1]), 3)], "n": n2},
        },
        "residual_drivers": {
            "residB_vs_dBR": slope(dBR, res0), "residB_vs_sigmaG": slope(S[:, 1], res0),
            "residB_vs_dconcBR": slope(conc[:, 2] - conc[:, 0], res0),
        },
    })
    return out


def star_retention(frames_glob, master_path, n=16):
    """Aperture-flux retention master/frame at the brightest frame-star positions.

    ~1.0 = the stack preserved the stars.  <0.5 = stellar signal was smeared or
    deleted (registration failure, over-aggressive rejection) — every photometric
    conclusion from that master is then void.
    """
    fl = sorted(glob.glob(frames_glob))
    if len(fl) < 3:
        return {"error": f"frames not found ({len(fl)})"}
    raw0 = fits.getdata(fl[0]).astype(np.float64)
    h0 = fits.getheader(fl[0])
    pat = (h0.get("BAYERPAT") or "RGGB").upper()
    img0 = debayer_any_pattern(raw0.astype(np.float32), pat)[..., 1].astype(np.float64) \
        if raw0.ndim == 2 else np.moveaxis(raw0, 0, -1)[..., 1]
    d = fits.getdata(master_path).astype(np.float64)
    mas = np.moveaxis(d, 0, -1)[..., 1] if d.ndim == 3 and d.shape[0] == 3 else d[..., 1]
    sky = float(np.median(img0)); mad = 1.4826 * float(np.median(np.abs(img0 - sky)))
    loc = maximum_filter(img0, size=9)
    ys, xs = np.nonzero((img0 == loc) & (img0 > sky + 10 * mad))
    cand = [(int(x), int(y), float(img0[y, x])) for x, y in zip(xs, ys)
            if HALF + 2 < x < img0.shape[1] - HALF - 2 and HALF + 2 < y < img0.shape[0] - HALF - 2]
    cand.sort(key=lambda t: -t[2]); cand = cand[:n]

    def apflux(img, x, y, r=8.0, rin=10.0, rout=16.0):
        xi, yi = int(round(x)), int(round(y))
        if not (rout + 2 <= xi < img.shape[1] - rout - 2 and rout + 2 <= yi < img.shape[0] - rout - 2):
            return np.nan
        cut = img[yi - int(rout) - 1:yi + int(rout) + 2, xi - int(rout) - 1:xi + int(rout) + 2]
        yy, xx = np.mgrid[0:cut.shape[0], 0:cut.shape[1]]
        gx, gy, _ = pp._refine_centroid(cut, int(rout) + 1, int(rout) + 1, 3.0)
        rr = np.hypot(xx - gx, yy - gy)
        ap = rr <= r; ann = (rr >= rin) & (rr <= rout)
        A = np.stack([np.ones(int(ann.sum())), xx[ann].astype(float), yy[ann].astype(float)], 1)
        coef = np.linalg.lstsq(A, cut[ann], rcond=None)[0]
        return float((cut[ap] - (coef[0] + coef[1] * xx[ap] + coef[2] * yy[ap])).sum())

    ratios = []
    for x, y, _pk in cand:
        f0 = apflux(img0, x, y)
        f1 = apflux(mas, x, y)
        if f0 > 0 and np.isfinite(f1):
            ratios.append(f1 / f0)
    if not ratios:
        return {"error": "no measurable stars in first frame"}
    ratios = np.array(ratios)
    return {"n_stars": len(ratios), "retention_median": round(float(np.median(ratios)), 3),
            "retention_p25": round(float(np.percentile(ratios, 25)), 3),
            "retention_p75": round(float(np.percentile(ratios, 75)), 3),
            "frame0_sky": round(sky, 1), "frame0_max_over_sky": round(float(img0.max() / sky), 2)}


def registration_truth(frames_glob, n=20):
    """Shipped translation estimate vs star-matching truth, for the first n frames."""
    fl = sorted(glob.glob(frames_glob))
    if len(fl) < 3:
        return {"error": "frames not found"}
    from astrostack.cfa import estimate_translation_hierarchical
    h0 = fits.getheader(fl[0]); pat = (h0.get("BAYERPAT") or "RGGB").upper()

    def green(f):
        raw = fits.getdata(f)
        if raw.ndim == 2:
            return extract_registration_plane(debayer_any_pattern(raw.astype(np.float32), pat))
        return extract_registration_plane(raw.astype(np.float64))
    ref = green(fl[0]); rows = []
    for k in range(1, min(n, len(fl))):
        mov = green(fl[k])
        truth = star_map_translation(ref, mov)
        est = estimate_translation_hierarchical(ref, mov)
        if truth is None:
            continue
        err = float(np.hypot(est.dx - truth[0], est.dy - truth[1]))
        rows.append({"frame": k, "truth": [round(float(truth[0]), 2), round(float(truth[1]), 2)],
                     "shipped": [round(float(est.dx), 2), float(est.dy)], "err_px": round(err, 2)})
    bad = [r for r in rows if r["err_px"] > 2.0]
    return {"n_pairs": len(rows), "n_misregistered": len(bad),
            "median_err_px": round(float(np.median([r["err_px"] for r in rows])), 2) if rows else None,
            "max_err_px": round(max((r["err_px"] for r in rows), default=0.0), 1),
            "worst": bad[-6:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", action="append", required=True, help="linear master FITS (repeatable)")
    ap.add_argument("--name", action="append", default=[], help="label per --master, same order")
    ap.add_argument("--frames", default=None, help="glob of the source frames for integrity checks")
    ap.add_argument("--mag-limit", type=float, default=13.0)
    ap.add_argument("--max-stars", type=int, default=60)
    ap.add_argument("--min-sep-px", type=float, default=30.0)
    ap.add_argument("--min-sample", type=int, default=20)
    ap.add_argument("--xp-pack-dir", default="data/catalogs/siril")
    ap.add_argument("--json", type=argparse.FileType("w"), default=None)
    args = ap.parse_args(argv)
    names = list(args.name) + [os.path.splitext(os.path.basename(p))[0] for p in args.master[len(args.name):]]
    rc = 0
    results = []
    for path, name in zip(args.master, names):
        r = probe_master(path, name, args)
        if args.frames:
            r["star_retention"] = star_retention(args.frames, path)
            r["registration_audit"] = registration_truth(args.frames)
        results.append(r)
        if "error" in r:
            rc = 2
            print(f"\n### {name}: {r['error']}  (max/sky={r.get('max_over_sky')}, "
                  f"peaks={r.get('n_peaks_gt10mad')})")
            if "star_retention" in r:
                print(f"  star retention {r['star_retention']}")
                print(f"  registration audit {r['registration_audit']}")
            continue
        ch = r["chromatism"]
        print(f"\n### {name}  n_star={r['n_star']}/{r['n_cat']}  max/sky={r['max_over_sky']} "
              f"peaks>10MAD={r['n_peaks_gt10mad']}  scale={r['scale_arcsec_px']}\"/px  sigma_engine={r['sigma_engine']}")
        print(f"  widths(scan, fixed 12px window) R,G,B = {r['sigma_scan_med_RGB']}")
        print(f"  CHROMATISM  d(B-R)sigma={ch['dBR_sigma_px']} px  d(G-R)sigma={ch['dGR_sigma_px']} px  "
              f"frac(B>R)={ch['frac_B_gt_R']:.0%}")
        print(f"              dconc(B-R)={ch['dconc_BR_dex']} dex  dcog(B-R)={ch['dcog_BR_dex']} dex  "
              f"conc med R,G,B={ch['conc_med_dex_RGB']}")
        for k, v in r["estimators"].items():
            print(f"  {k:26s} K(G=1)={tuple(v['K_G1'])} dex={tuple(v['dex'])} n={v['n']}")
        print(f"  residual drivers {r['residual_drivers']}")
        if "star_retention" in r:
            print(f"  star retention {r['star_retention']}")
            ra = r["registration_audit"]
            print(f"  registration audit {ra}")
    if args.json:
        json.dump(results, args.json, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
