#!/usr/bin/env py -3.13
"""Head-to-head SPCC-reimplementation bench (card 43 §12, 2026-11-15).

Reimplements Siril 1.4.5's SPCC white-balance algorithm
(src/algos/photometric_cc.c::get_spcc_white_balance_coeffs, read for spec)
on top of OUR offline catalog ladder (L1x xp_sampled chunks), then runs it
on the 4 canon masters and compares against:
  - Siril 1.4.5 `pcc -catalog=localgaia` measured factors (same masters,
    offline, logged 2026-11-15 — Siril's own `spcc` crashes in headless CLI
    on Windows at the aperture-photometry stage, issues #1772/#1302 class);
  - our current production PCC (bench_pcc_offline_20261115.json).

Siril SPCC algorithm per source (file:line):
  1. Per catalog star: aperture photometry per channel (photometric_cc.c:437).
  2. Star spectrum = xp_sampled, converted to relative photon count
     (flux × λ, normalised at 550 nm — spcc.c:88 flux_to_relcount).
  3. Expected flux = ∫ spectrum × response[chan] over the sampled range;
     response = sensor × filter (spcc.c:230 integrate_xpsampled).
  4. Catalog ratios crg = F_R/F_G, cbg = F_B/F_G (photometric_cc.c:506).
  5. Repeated-median linear fit  image_ratio = a + b·catalog_ratio
     (photometric_cc.c:552, repeated_median_fit).
  6. White reference spectrum × response → wrg, wbg (photometric_cc.c:529).
  7. kr = 1/(a_rg + b_rg·wrg), kb = 1/(a_bg + b_bg·wbg), kg = 1,
     normalised so max = 1 (photometric_cc.c:583).

Instrument response curves are read from data/calib/spcc_response_bench/
(Siril spcc-database JSONs, GPLv3 — BENCHMARK ONLY, see ATTRIBUTION.md
there; a production implementation must not ship them).

Offline: catalog strictly from Siril packs (ASTROSTACK_GAIA_OFFLINE=1).
"""

import json
import logging
import os
import warnings
from pathlib import Path

logging.disable(logging.INFO)
warnings.filterwarnings("ignore")
os.environ["ASTROSTACK_GAIA_OFFLINE"] = "1"

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from astrostack.celestial.catalogs.siril_pack import SirilXpPackCollection

MASTERS = Path("D:/tapcode/astro_masters")
RESP_DIR = Path("data/calib/spcc_response_bench")
PACK_DIR = Path("data/catalogs/siril")
OUT = Path("reports/research_20261106/bench_spcc_reimpl_20261115.json")

# Siril 1.4.5 `pcc -catalog=localgaia` factors, logged 2026-11-15 (same
# machine, same masters; see card 43 §12 for the per-master logs).
SIRIL_PCC = {
    "M45": (0.745, 1.000, 0.922),
    "NGC7293": (0.750, 1.000, 0.558),
    "NGC7023": (0.669, 0.554, 1.000),
    "M33": (0.786, 1.000, 0.842),
}

# Masters without a header WCS use the offline solve from the earlier bench
# (card 43 §10; solved WCS files were written for the Siril head-to-head).

# (data file, wcs file): NGC 7023 / M33 masters carry a degenerate header
# (CRVAL 0,0), so they use the offline-solve WCS copies written for the
# Siril head-to-head (card 43 §10 config, zero-network).
FIELDS = {
    "M45": ("M45_master_v3.fits", "M45_master_v3.fits"),
    "NGC7293": ("NGC7293_master_v3.fits", "NGC7293_master_v3.fits"),
    "NGC7023": (
        "ngc7023_821_fused_kappa_star.fits",
        "siril_h2h/ngc7023_821_fused_kappa_star.fits",
    ),
    "M33": (
        "m33_987_fused_kappa_star.fits",
        "siril_h2h/m33_987_fused_kappa_star.fits",
    ),
}

SOLVED_WCS_DIR = Path("C:/Users/LENOVO/AppData/Local/Temp")

# --- instrument response (benchmark copies of Siril spcc-database JSONs) ---


def _curve(fname: str, channel: str) -> tuple[np.ndarray, np.ndarray]:
    recs = json.loads((RESP_DIR / fname).read_text(encoding="utf-8"))
    rec = next(r for r in recs if r["channel"] == channel)
    wl = rec["wavelength"]
    v = rec["values"]
    wl_v = np.asarray(wl["value"] if isinstance(wl, dict) else wl, float)
    v_v = np.asarray(v["value"] if isinstance(v, dict) else v, float)
    return wl_v, v_v


def _load_responses() -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Sample grid + per-channel response (sensor × filter) on that grid."""
    x = np.arange(336.0, 1020.01, 2.0)  # xp_sampled grid, nm (spec §3)
    sensor = {
        ch: np.interp(x, *_curve("seestar.json", ch), left=0.0, right=0.0)
        for ch in ("RED", "GREEN", "BLUE")
    }
    wl_f, v_f = _curve("seestar_lp.json", None) if False else next(
        (np.asarray(r["wavelength"]["value"], float),
         np.asarray(r["values"]["value"], float))
        for r in json.loads((RESP_DIR / "seestar_lp.json").read_text(encoding="utf-8"))
    )
    lpf = np.interp(x, wl_f, v_f, left=0.0, right=0.0)
    resp = {ch: sensor[ch] * lpf for ch in sensor}
    return x, resp, None


def _white_ref_ratios(x: np.ndarray, resp: dict[str, np.ndarray]) -> tuple[float, float]:
    wr = json.loads((RESP_DIR / "wb_avg_spiral.json").read_text(encoding="utf-8"))[0]
    wlv = np.asarray(wr["wavelength"]["value"], float) / 10.0  # Å -> nm
    vvw = np.asarray(wr["values"]["value"], float)
    sw = np.interp(x, wlv, vvw, left=0.0, right=0.0)
    f = {ch: np.trapezoid(sw * resp[ch], x) for ch in resp}
    return f["RED"] / f["GREEN"], f["BLUE"] / f["GREEN"]


def _repeated_median_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Siril's repeated_median_fit (algos/photometry.c): median of pairwise
    slope medians for b, then a = median(y − b·x)."""
    n = len(x)
    slopes = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (y[m] - y[i]) / (x[m] - x[i])
        s = s[np.isfinite(s)]
        slopes[i] = np.median(s) if len(s) else np.nan
    b = float(np.median(slopes[np.isfinite(slopes)]))
    a = float(np.median(y - b * x))
    return a, b


def _apertures(radius_px: float = 10.0, ann_in: float = 14.0, ann_out: float = 20.0):
    yy, xx = np.mgrid[-25:26, -25:26]
    rr = np.hypot(xx, yy)
    return (rr <= radius_px), ((rr >= ann_in) & (rr <= ann_out))


def run_field(name: str, fits_name: str, wcs_file: Path) -> dict:
    with fits.open(MASTERS / fits_name) as h:
        data = np.asarray(h[0].data, dtype=np.float32)
        hdr = h[0].header.copy()
    with fits.open(wcs_file) as h2:
        hdr2 = h2[0].header.copy()
    for key in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2",
                "CDELT1", "CDELT2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
                "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "PC1_1", "PC1_2",
                "PC2_1", "PC2_2"):
        if key in hdr2:
            hdr[key] = hdr2[key]
    w = WCS(hdr)
    w = w.sub([1, 2]) if w.pixel_n_dim > 2 else w
    rgb = data  # (3, H, W), channels-first
    H, Wp = rgb.shape[1:]

    # field geometry from the (solved) WCS — cone centre and radius
    from astrostack.photometric_calib import field_geometry_from_wcs

    ra0, dec0, radius = field_geometry_from_wcs(w, (H, Wp))
    radius = float(radius) * 1.05

    col = SirilXpPackCollection(PACK_DIR)
    d = col.cone_search_decoded(ra0, dec0, radius, mag_limit=14.0)
    n_cat = int(d["ra"].size)
    x = np.asarray(d["xp_wavelengths_nm"], float)
    x_grid, resp, _ = _load_responses()
    flux = np.clip(np.asarray(d["xp_flux"], float), 0.0, None)
    ph = flux * x_grid[None, :]                      # photon weighting
    i550 = int(np.argmin(np.abs(x_grid - 550.0)))
    ph = ph / ph[:, i550:i550 + 1]                   # normalise at 550 nm
    exp_int = {
        ch: np.trapezoid(ph * resp[ch][None, :], x_grid, axis=-1)
        for ch in ("RED", "GREEN", "BLUE")
    }
    crg = exp_int["RED"] / np.clip(exp_int["GREEN"], 1e-30, None)
    cbg = exp_int["BLUE"] / np.clip(exp_int["GREEN"], 1e-30, None)
    wrg, wbg = _white_ref_ratios(x_grid, resp)

    px, py = w.all_world2pix(d["ra"], d["dec"], 0)
    xi = np.round(np.asarray(px, float)).astype(int)
    yi = np.round(np.asarray(py, float)).astype(int)
    inframe = (xi >= 25) & (xi < Wp - 25) & (yi >= 25) & (yi < H - 25)
    idx = np.where(inframe)[0]
    ap, ann = _apertures()
    ap_area = float(ap.sum())
    irg, ibg, c_rg, c_bg = [], [], [], []
    for i in idx:
        cut = rgb[:, yi[i] - 25:yi[i] + 26, xi[i] - 25:xi[i] + 26]
        bg = np.median(cut[:, ann].reshape(3, -1), axis=1)
        s = cut[:, ap].reshape(3, -1).sum(axis=1) - bg * ap_area
        if s[1] <= 0 or not (np.isfinite(crg[i]) and crg[i] > 0
                             and np.isfinite(cbg[i]) and cbg[i] > 0):
            continue
        irg.append(s[0] / s[1])
        ibg.append(s[2] / s[1])
        c_rg.append(crg[i])
        c_bg.append(cbg[i])
    irg, ibg, c_rg, c_bg = map(np.asarray, (irg, ibg, c_rg, c_bg))
    ok = np.isfinite(irg) & np.isfinite(c_rg)
    arg, brg = _repeated_median_fit(c_rg[ok], irg[ok])
    abg, bbg = _repeated_median_fit(c_bg[ok], ibg[ok])
    kr, kg, kb = 1.0 / (arg + brg * wrg), 1.0, 1.0 / (abg + bbg * wbg)
    mx = max(kr, kg, kb)
    kw = (kr / mx, kg / mx, kb / mx)
    # fit scatter (Siril prints 'sigma' = deviation of the median fit)
    res_rg = irg[ok] - (arg + brg * c_rg[ok])
    res_bg = ibg[ok] - (abg + bbg * c_bg[ok])
    out = {
        "master": fits_name,
        "wcs_source": "header" if wcs_file == MASTERS / fits_name else "offline-solve",
        "cone": [round(ra0, 4), round(dec0, 4), round(radius, 2)],
        "n_catalog_xp": n_cat,
        "n_phot": int(ok.sum()),
        "fit_rg": [round(arg, 4), round(brg, 4)],
        "fit_bg": [round(abg, 4), round(bbg, 4)],
        "fit_scatter_rg": round(float(np.std(res_rg)), 4),
        "fit_scatter_bg": round(float(np.std(res_bg)), 4),
        "whiteref_rg_bg": [round(wrg, 3), round(wbg, 3)],
        "K_spcc_reimpl": [round(v, 3) for v in kw],
        "K_siril_pcc_measured": list(SIRIL_PCC[name]),
        "delta_vs_siril_pct": [
            round(100.0 * (a - b) / b, 1)
            for a, b in zip(kw, SIRIL_PCC[name])
        ],
    }
    print(name, json.dumps(out))
    return out


def run_engine() -> dict:
    """Card 44 v2 ENGINE on the same masters (forced PSF photometry)."""
    os.environ.setdefault("ASTROSTACK_GAIA_OFFLINE", "1")
    from astropy.wcs import WCS

    from astrostack.celestial.calib import pcc_v2, synphot
    from astrostack.photometric_calib import field_geometry_from_wcs

    seestar = str(RESP_DIR / "seestar.json")
    lpf = synphot.load_curve_json(RESP_DIR / "seestar_lp.json")
    out = {}
    for name, (fits_name, wcs_name) in FIELDS.items():
        wcs_path = MASTERS / wcs_name
        if not wcs_path.exists():
            wcs_path = SOLVED_WCS_DIR / wcs_name
        with fits.open(MASTERS / fits_name) as h:
            data = np.asarray(h[0].data, dtype=np.float32)
        with fits.open(wcs_path) as h2:
            hdr = h2[0].header.copy()
        w = WCS(hdr)
        w = w.sub([1, 2]) if w.pixel_n_dim > 2 else w
        rgb = np.moveaxis(data, 0, -1) if data.shape[0] == 3 else data
        try:
            r = pcc_v2.compute_pcc_v2(
                rgb, w,
                params=pcc_v2.PCCv2Params(
                    white_ref=f"sed:{RESP_DIR / 'wb_avg_spiral.json'}"
                ),
                sensor_profile=seestar, filter_curves=lpf,
            )
            out[name] = {
                "K_engine": [round(v, 3) for v in r.gains],
                "sigma_K": [round(float(v), 4) for v in r.sigma_gains],
                "scatter_dex": [round(v, 3) for v in r.scatter_dex],
                "n_good": r.n_good,
            }
        except pcc_v2.PCCv2Error as e:
            out[name] = {"error": str(e)}
        print("engine", name, out[name])
    return out


def main() -> None:
    results = {}
    for name, (fits_name, wcs_name) in FIELDS.items():
        wcs_path = MASTERS / wcs_name
        if not wcs_path.exists():
            wcs_path = SOLVED_WCS_DIR / wcs_name
        results[name] = run_field(name, fits_name, wcs_path)
    results["_engine_v2"] = run_engine()
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
