"""Offline Siril Gaia DR3 catalog lookup (pure-NumPy HEALPix) + aperture Planck PCC."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from astrostack.celestial.calib import psf_photometry, star_integrity
from astrostack.celestial.catalogs.siril_pack import (
    ANGLE_SCALE_DEG,
    G_MAG_SCALE,
    SirilCatalogFile,
    _angular_sep_deg,
    decode_astro_records,
)
from astrostack.celestial.plate_solving import solve_plate
from astrostack.finish_guided import detect_solve_stars_cached

_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)

_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)

_BUILTIN_RADEC: dict[str, tuple[float, float]] = {
    "M31": (10.6847, 41.2687),
    "M33": (23.4621, 30.6602),
    "M42": (83.8221, -5.3911),
    "M45": (56.7500, 24.1167),
    "M87": (187.7059, 12.3911),
    "C34": (311.4250, 30.7083),
    "NGC6960": (311.4250, 30.7083),
    "NGC7023": (315.3992, 68.1633),
    "NGC7293": (337.4106, -20.8371),
}


def nest2vec(nside: int, pix: np.ndarray) -> np.ndarray:
    """Compute ICRS unit vectors for nested HEALPix pixel indices (Gorski et al. 2005)."""
    npface = nside * nside
    face = pix // npface
    ipf = pix % npface
    ix = np.zeros_like(ipf)
    iy = np.zeros_like(ipf)
    for b in range(13):
        ix |= ((ipf >> (2 * b)) & 1) << b
        iy |= ((ipf >> (2 * b + 1)) & 1) << b
    jr = (_JRLL[face] * nside) - ix - iy - 1
    jp_off = _JPLL[face]
    nr = np.full_like(jr, nside)
    z = np.empty(pix.shape, dtype=np.float64)
    kshift = np.zeros_like(jr)
    north = jr < nside
    south = jr > 3 * nside
    eq = (~north) & (~south)
    if np.any(north):
        nr[north] = jr[north]
        z[north] = 1.0 - (nr[north] * nr[north]) / (3.0 * npface)
    if np.any(south):
        nr[south] = 4 * nside - jr[south]
        z[south] = (nr[south] * nr[south]) / (3.0 * npface) - 1.0
    if np.any(eq):
        z[eq] = (2.0 * nside - jr[eq]) * (2.0 / (3.0 * nside))
        kshift[eq] = (jr[eq] - nside) & 1
    jp = (jp_off * nr + (ix - iy) + 1 + kshift) // 2
    jp = np.where(jp > 4 * nr, jp - 4 * nr, jp)
    jp = np.where(jp < 1, jp + 4 * nr, jp)
    phi = np.where(eq, (jp - (kshift + 1) * 0.5) * (np.pi / (2.0 * nside)), (jp - 0.5) * (np.pi / (2.0 * nr)))
    sth = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    return np.stack([sth * np.cos(phi), sth * np.sin(phi), z], axis=-1)


def cone_search_siril_astro(
    astro_path: Path,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    mag_limit: float = 15.5,
) -> dict[str, np.ndarray]:
    """Query `siril_cat_healpix8_astro.dat` without external `astropy_healpix`."""
    cat = SirilCatalogFile(astro_path)
    v0 = np.array(
        [
            math.cos(math.radians(dec_deg)) * math.cos(math.radians(ra_deg)),
            math.cos(math.radians(dec_deg)) * math.sin(math.radians(ra_deg)),
            math.sin(math.radians(dec_deg)),
        ],
        dtype=np.float64,
    )
    p16 = np.arange(12 * 16 * 16, dtype=np.int64)
    v16 = nest2vec(16, p16)
    cos_thr = math.cos(math.radians(min(180.0, float(radius_deg) + 4.5)))
    keep16 = p16[(v16 @ v0) >= cos_thr]
    chunks = [cat._pixel_range_records(int(p) * 256, int(p) * 256 + 255) for p in keep16]
    nonempty = [r for r in chunks if r.size]
    if not nonempty:
        return {}
    recs = np.concatenate(nonempty)
    rr = (recs["ra_scaled"].astype(np.float64) * ANGLE_SCALE_DEG) % 360.0
    dd = recs["dec_scaled"].astype(np.float64) * ANGLE_SCALE_DEG
    mags = recs["g_mag_raw"].astype(np.float64) / G_MAG_SCALE
    sep = _angular_sep_deg(rr, dd, ra_deg, dec_deg)
    mask = (sep <= float(radius_deg)) & (mags < float(mag_limit))
    return decode_astro_records(recs[mask])


def planck_srgb_ratios(teff_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kim et al. cubic-spline Planckian locus to linear D65 sRGB ratios `(R/G, B/G)` (Siril PCC)."""
    t = np.clip(np.asarray(teff_k, dtype=np.float64), 1667.0, 25000.0)
    x = np.where(
        t < 4000.0,
        (-0.2661239e9 / (t**3)) - (0.2343589e6 / (t**2)) + (0.8776956e3 / t) + 0.179910,
        (-3.0258469e9 / (t**3)) + (2.1070379e6 / (t**2)) + (0.2226347e3 / t) + 0.240390,
    )
    y = np.where(
        t < 2222.0,
        -1.1063814 * x**3 - 1.3481102 * x**2 + 2.18555832 * x - 0.20219683,
        np.where(
            t < 4000.0,
            -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867,
            3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483,
        ),
    )
    X = x / np.clip(y, 1e-6, None)
    Y = np.ones_like(x)
    Z = (1.0 - x - y) / np.clip(y, 1e-6, None)
    rgb = np.stack([X, Y, Z], axis=-1) @ _XYZ_TO_SRGB.T
    return (
        np.clip(rgb[:, 0] / np.clip(rgb[:, 1], 1e-9, None), 1e-6, None),
        np.clip(rgb[:, 2] / np.clip(rgb[:, 1], 1e-9, None), 1e-6, None),
    )


def _mad_clipped_med(vals: np.ndarray, clip_mad: float = 2.5) -> tuple[float, int]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0.05) & (v < 20.0)]
    if v.size == 0:
        return 1.0, 0
    for _ in range(2):
        med = float(np.median(v))
        mad = 1.4826 * float(np.median(np.abs(v - med)))
        if mad <= 1e-12:
            break
        keep = np.abs(v - med) <= float(clip_mad) * mad
        if int(keep.sum()) < 5:
            break
        v = v[keep]
    return float(np.median(v)), int(v.size)


def resolve_radec_any(header: Any) -> tuple[float, float] | None:
    if header is None:
        return None
    for rk, dk in (("CRVAL1", "CRVAL2"), ("RA", "DEC")):
        if rk in header and dk in header:
            rv, dv = float(header[rk]), float(header[dk])
            if np.isfinite(rv) and np.isfinite(dv) and 0.0 <= rv <= 360.0 and -90.0 <= dv <= 90.0:
                return (rv, dv)
    obj = str(header.get("OBJECT", "") or "").upper()
    key = "".join(ch for ch in obj if ch.isalnum())
    return _BUILTIN_RADEC.get(key)


def solve_wcs_with_siril_catalog(
    hwc: np.ndarray,
    header: Any,
    astro_path: Path,
) -> tuple[Any, dict[str, np.ndarray]] | None:
    """Resolve RA/Dec, query local Siril Gaia DR3 catalog (no astropy_healpix), validate CRPIX or plate-solve."""
    from astropy.wcs import WCS

    h, w, _ = hwc.shape
    wcs_cand = None
    hint = resolve_radec_any(header)
    if header is not None and "CRVAL1" in header and "CD1_1" in header:
        cand = WCS(header, naxis=2)
        if getattr(cand, "has_celestial", False):
            wcs_cand = cand
            hint = (float(cand.wcs.crval[0]), float(cand.wcs.crval[1]))

    if hint is None:
        return None
    cat_d = cone_search_siril_astro(astro_path, hint[0], hint[1], 2.75, mag_limit=15.5)
    if not cat_d or int(cat_d["ra"].size) < 30:
        return None

    lum = (0.299 * hwc[..., 0] + 0.587 * hwc[..., 1] + 0.114 * hwc[..., 2]).astype(np.float32)
    det = detect_solve_stars_cached(lum, threshold_factor=3.0, max_stars=80)
    if len(det) < 10:
        return None
    px0 = np.array([(s.x, s.y) for s in det[:80]], dtype=np.float64)
    order_cat = np.argsort(cat_d["g_mag"], kind="stable")[:280]
    radec_sub = np.column_stack([cat_d["ra"][order_cat], cat_d["dec"][order_cat]])

    wcs_use = None
    if wcs_cand is not None:
        c_px, c_py = wcs_cand.all_world2pix(radec_sub[:, 0], radec_sub[:, 1], 0)
        in_im = np.isfinite(c_px) & np.isfinite(c_py) & (c_px >= 0) & (c_px < w) & (c_py >= 0) & (c_py < h)
        if int(in_im.sum()) >= 8:
            c_pts = np.column_stack([c_px[in_im], c_py[in_im]])
            d2 = np.sum((px0[:, None, :] - c_pts[None, :, :]) ** 2, axis=2)
            if int(np.sum(np.min(d2, axis=1) <= 25.0)) >= 8:
                wcs_use = wcs_cand

    if wcs_use is None:
        psol = solve_plate(lum, radec_sub, max_stars=80, image_pixels=px0)
        if psol is None or len(psol.matches) < 10:
            return None
        wcs_use = psol.wcs

    return wcs_use, cat_d


def run_siril_planck_aperture_pcc(
    rgb_ped0_hwc: np.ndarray,
    header: Any,
    astro_path: Path,
    *,
    is_lp: bool,
) -> tuple[np.ndarray, tuple[float, float, float], str] | None:
    """Solve WCS via local Gaia DR3 pack + calibrate with aperture photometry & Siril Planck PCC."""
    del is_lp
    hwc = np.asarray(rgb_ped0_hwc, dtype=np.float32)
    h, w, _ = hwc.shape
    integrity = star_integrity.measure_star_integrity(hwc, min_peak_sky_ratio=1.5)
    if not integrity.ok:
        return None

    solved = solve_wcs_with_siril_catalog(hwc, header, astro_path)
    if solved is None:
        return None
    wcs_use, cat_d = solved

    px, py = wcs_use.all_world2pix(cat_d["ra"], cat_d["dec"], 0)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    teff = np.asarray(cat_d.get("teff_k", np.zeros_like(px)), dtype=np.float64)
    gmag = np.asarray(cat_d["g_mag"], dtype=np.float64)
    margin = 26
    inb = (
        np.isfinite(px) & np.isfinite(py)
        & (px >= margin) & (px < w - margin)
        & (py >= margin) & (py < h - margin)
        & np.isfinite(teff) & (teff >= 3000.0) & (teff <= 25000.0)
        & (gmag >= 9.5) & (gmag <= 15.2)
    )
    if int(inb.sum()) < 20:
        return None

    idx = np.where(inb)[0]
    if idx.size > 600:
        idx = idx[np.argsort(gmag[idx], kind="mergesort")[:600]]
    px_i, py_i, tf_i = px[idx], py[idx], teff[idx]

    sig_est = float(psf_photometry.estimate_psf_sigma(hwc, px_i, py_i))
    psf_p = psf_photometry.PSFPhotParams(psf_sigma_px=max(sig_est, 1.4))
    phot = psf_photometry.forced_aperture_plane_photometry(hwc, px_i, py_i, psf_p)
    good = np.all(np.isfinite(phot.fluxes) & (phot.fluxes > 0.0), axis=1)
    if int(good.sum()) < 15:
        return None

    irg = phot.fluxes[good, 0] / phot.fluxes[good, 1]
    ibg = phot.fluxes[good, 2] / phot.fluxes[good, 1]
    prg, pbg = planck_srgb_ratios(tf_i[good])
    kr, nr = _mad_clipped_med(prg / irg, clip_mad=2.5)
    kb, nb = _mad_clipped_med(pbg / ibg, clip_mad=2.5)
    if min(nr, nb) < 15:
        return None

    kr = float(np.clip(kr, 0.40, 2.50))
    kb = float(np.clip(kb, 0.40, 2.50))
    mx = max(kr, 1.0, kb)
    gains = (float(kr / mx), float(1.0 / mx), float(kb / mx))

    out = hwc.copy()
    fin = np.isfinite(out).all(axis=2)
    for c, g_val in enumerate(gains):
        out[..., c] = np.where(fin, out[..., c] * np.float32(g_val), np.nan)
    return out, tuple(round(x, 4) for x in gains), f"SIRIL-PLANCK-PCC(n={min(nr, nb)})"
