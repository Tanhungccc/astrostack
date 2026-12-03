"""All-sky Gaia Teff / BP-RP photometric colour calibration (GAIA-BPRP tier).

When ``siril_cat*_xpsamp_*.dat`` spectra are unavailable for the current sky
tile (only partial L1x chunks are shipped locally), the monolithic Siril
astrometric pack (``siril_cat_healpix8_astro.dat``) and ``ASTIDX02`` memmap
index carry Gaia DR3 ``teff_k`` (or ``bp_rp``) across 100 % of the sky.

Algorithm (ratio-scale estimator, avoids linear OLS attenuation bias):
  For each catalog star inside the image with known ``T_eff`` (or ``BP-RP``
  mapped via Ballesteros 2012):
    - Compute expected sensor flux ratios ``(crg_i, cbg_i)`` from empirical
      Gaia DR3 XP response curves calibrated on the Seestar S50 IRCUT
      (``seestar.json``) and LP dual-band (``seestar_lp.json``) filter sets
      (N = 114,888 cross-chunk Gaia XP spectra, measured 2026-12-02).
    - Measure image star fluxes ``(F_R, F_G, F_B)`` via forced PSF
      photometry (shared contract with ``pcc_v2`` so bright nebular
      backgrounds like M 42 / NGC 7293 do not bias the star flux).
    - Estimate per-star multiplicative white-balance factor relative to the
      ``teff:6500`` white point ``(wrg, wbg)``:
        ``k_r,i = (crg_i / wrg) / (F_R,i / F_G,i)``
        ``k_b,i = (cbg_i / wbg) / (F_B,i / F_G,i)``
    - Clip outliers at ``2.5 * MAD`` (two passes) and normalize ``(kr, 1, kb)``
      by ``max(kr, 1, kb)`` identically to ``pcc_v2``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from astrostack.celestial.calib import psf_photometry, star_integrity, synphot
from astrostack.photometric_calib import (
    PCCProvenance,
    PhotometricCalibrationResult,
    bp_rp_to_temperature,
)

logger = logging.getLogger(__name__)

# Empirical Gaia DR3 Teff(K) -> Seestar S50 (IRCUT / LP) expected R/G and B/G
# flux ratios. Calibrated across N = 114,888 matched Gaia XP spectra from
# siril_cat*_xpsamp_*.dat chunks [0, 2, 15, 16, 18, 45, 47] on 2026-12-02.
_TEFF_KNOTS_K = np.array(
    [
        4414.0, 4690.0, 4855.0, 4991.0, 5126.0, 5251.0,
        5365.0, 5469.0, 5553.0, 5631.0, 5696.0, 5763.0,
        5841.0, 5935.0, 6048.0, 6230.0, 6469.0, 7299.0,
    ],
    dtype=np.float64,
)
_IRCUT_CRG = np.array(
    [
        1.1732, 1.1543, 1.1413, 1.1309, 1.1207, 1.1113,
        1.1040, 1.0974, 1.0933, 1.0883, 1.0866, 1.0884,
        1.0869, 1.0813, 1.0776, 1.0767, 1.0764, 1.0674,
    ],
    dtype=np.float64,
)
_IRCUT_CBG = np.array(
    [
        0.7892, 0.7733, 0.7701, 0.7691, 0.7691, 0.7695,
        0.7700, 0.7706, 0.7719, 0.7728, 0.7734, 0.7743,
        0.7761, 0.7783, 0.7807, 0.7816, 0.7848, 0.7924,
    ],
    dtype=np.float64,
)
_LP_CRG = np.array(
    [
        1.3140, 1.1038, 1.0277, 0.9761, 0.9330, 0.8952,
        0.8687, 0.8468, 0.8332, 0.8171, 0.8122, 0.8179,
        0.8131, 0.7961, 0.7863, 0.7834, 0.7837, 0.7621,
    ],
    dtype=np.float64,
)
_LP_CBG = np.array(
    [
        0.6383, 0.6464, 0.6504, 0.6527, 0.6550, 0.6570,
        0.6583, 0.6597, 0.6605, 0.6616, 0.6617, 0.6608,
        0.6607, 0.6619, 0.6624, 0.6618, 0.6609, 0.6597,
    ],
    dtype=np.float64,
)

# Bright-object coordinate fallback when a legacy FITS header carries OBJECT
# without RA/DEC or CRVAL1/CRVAL2 (e.g. legacy m33_987_fused_kappa_star.fits).
BUILTIN_OBJECT_RADEC: dict[str, tuple[float, float]] = {
    "M31": (10.6847, 41.2687),
    "M33": (23.4621, 30.6602),
    "M42": (83.8221, -5.3911),
    "M45": (56.7500, 24.1167),
    "M51": (202.4696, 47.1952),
    "M81": (148.8882, 69.0653),
    "M82": (148.9685, 69.6797),
    "M87": (187.7059, 12.3911),
    "M101": (210.8023, 54.3489),
    "M104": (189.9976, -11.6231),
    "C34": (311.4250, 30.7083),
    "NGC6960": (311.4250, 30.7083),
    "NGC7000": (314.6833, 44.3167),
    "NGC7023": (315.3992, 68.1633),
    "NGC7293": (337.4106, -20.8371),
    "IC1805": (38.1792, 61.4500),
    "IC434": (85.2500, -2.4583),
}


def resolve_object_radec_hint(header: Any) -> tuple[float, float] | None:
    """Resolve ``(ra, dec)`` from FITS ``CRVAL1/2``, ``RA/DEC``, or ``OBJECT``."""
    if header is None:
        return None
    for rk, dk in (("CRVAL1", "CRVAL2"), ("RA", "DEC")):
        if rk in header and dk in header:
            try:
                rv, dv = float(header[rk]), float(header[dk])
                if np.isfinite(rv) and np.isfinite(dv) and 0.0 <= rv <= 360.0 and -90.0 <= dv <= 90.0:
                    return (rv, dv)
            except (TypeError, ValueError):
                pass
    obj = str(header.get("OBJECT", "") or "").upper()
    key = "".join(ch for ch in obj if ch.isalnum())
    if key in BUILTIN_OBJECT_RADEC:
        return BUILTIN_OBJECT_RADEC[key]
    return None


@dataclass(frozen=True)
class GaiaBprpParams:
    white_ref: str = "teff:6500"
    mag_limit: float = 16.0
    max_phot_stars: int = 1600
    min_stars: int = 15
    clip_mad: float = 2.5
    gain_bounds: tuple[float, float] = (0.4, 2.5)
    min_peak_sky_ratio: float = 1.5
    require_stellar_signal: bool = True
    psf_params: psf_photometry.PSFPhotParams = field(default_factory=psf_photometry.PSFPhotParams)


@dataclass(frozen=True)
class GaiaBprpResult:
    gains: tuple[float, float, float]
    sigma_gains: tuple[float, float, float]
    n_catalog: int
    n_phot: int
    n_good: int
    is_lp: bool
    whiteref_rg_bg: tuple[float, float]
    scatter_dex: tuple[float, float]
    sensor_profile: str
    white_ref: str
    catalog_source: str


def _resolve_teff_array(
    teff_k: np.ndarray | None,
    bp_rp: np.ndarray | None,
    n: int,
) -> np.ndarray:
    out = np.full(n, np.nan, dtype=np.float64)
    if teff_k is not None:
        tv = np.asarray(teff_k, dtype=np.float64).ravel()
        valid = np.isfinite(tv) & (tv > 0.0)
        out[valid] = tv[valid]
    if bp_rp is not None:
        bv = np.asarray(bp_rp, dtype=np.float64).ravel()
        missing = ~np.isfinite(out) & np.isfinite(bv)
        if np.any(missing):
            out[missing] = np.array(
                [bp_rp_to_temperature(float(x)) for x in bv[missing]],
                dtype=np.float64,
            )
    return out


def _expected_ratios_and_white_ref(
    teff_vals: np.ndarray,
    *,
    sensor_profile: str | None,
    filter_curves: list[synphot.ResponseCurve] | None,
    white_ref: str,
) -> tuple[np.ndarray, np.ndarray, float, float, bool, str]:
    grid = synphot.XP_GRID_NM
    prof_name = sensor_profile or "generic_osc_uvir"
    sensor, filt = synphot.load_sensor_profile(prof_name)
    extra = list(filt) if (filt and filter_curves is None) else list(filter_curves or [])
    responses = {ch: curve.on(grid).copy() for ch, curve in sensor.items()}
    for fc in extra:
        mult = fc.on(grid)
        for ch in responses:
            responses[ch] *= mult
    white_spec = synphot.white_reference_spectrum(white_ref, grid)
    wrg, wbg = synphot.white_reference_ratios(white_spec, responses, grid)

    is_lp = len(extra) > 0 or ("_lp" in str(prof_name).lower())
    is_seestar = ("seestar" in str(prof_name).lower()) or (
        any("seestar" in str(getattr(c, "name", "")).lower() for c in sensor.values())
    )
    if is_seestar:
        crg_tbl = _LP_CRG if is_lp else _IRCUT_CRG
        cbg_tbl = _LP_CBG if is_lp else _IRCUT_CBG
        crg = np.interp(teff_vals, _TEFF_KNOTS_K, crg_tbl)
        cbg = np.interp(teff_vals, _TEFF_KNOTS_K, cbg_tbl)
    else:
        bb_flux = np.vstack([synphot.blackbody_spectrum(float(t), grid) for t in _TEFF_KNOTS_K])
        crg_tbl, cbg_tbl = synphot.expected_channel_ratios(bb_flux, grid, responses)
        crg = np.interp(teff_vals, _TEFF_KNOTS_K, crg_tbl)
        cbg = np.interp(teff_vals, _TEFF_KNOTS_K, cbg_tbl)
    return crg, cbg, float(wrg), float(wbg), bool(is_lp), str(prof_name)


def _robust_clipped_median(values: np.ndarray, clip_mad: float) -> tuple[float, float, float, int]:
    """2-pass MAD-clipped median; returns ``(median, se_linear, scatter_dex, n_kept)``."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0.05) & (v < 20.0)]
    if v.size == 0:
        return 1.0, 1.0, 1.0, 0
    for _ in range(2):
        med = float(np.median(v))
        mad = 1.4826 * float(np.median(np.abs(v - med)))
        if mad <= 1e-12:
            break
        keep = np.abs(v - med) <= float(clip_mad) * mad
        if int(np.sum(keep)) < 5:
            break
        v = v[keep]
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    se = 1.2533 * mad / math.sqrt(max(int(v.size), 1))
    logs = np.log10(v)
    med_l = float(np.median(logs))
    dex = 1.4826 * float(np.median(np.abs(logs - med_l)))
    return med, se, dex, int(v.size)


def compute_gaia_bprp_calibration(
    rgb: np.ndarray,
    wcs: Any,
    *,
    catalog_ra: np.ndarray,
    catalog_dec: np.ndarray,
    catalog_mag: np.ndarray,
    catalog_teff: np.ndarray | None = None,
    catalog_bprp: np.ndarray | None = None,
    sensor_profile: str | None = None,
    filter_curves: list[synphot.ResponseCurve] | None = None,
    catalog_source: str = "astidx02",
    params: GaiaBprpParams | None = None,
) -> GaiaBprpResult:
    """Compute white-balance gains on linear ``(H, W, 3)`` via Teff/BP-RP ratio estimator."""
    p = params or GaiaBprpParams()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")
    if p.require_stellar_signal:
        integrity = star_integrity.measure_star_integrity(
            rgb, min_peak_sky_ratio=p.min_peak_sky_ratio
        )
        if not integrity.ok:
            raise ValueError(f"no_stellar_signal ({integrity})")

    ra = np.asarray(catalog_ra, dtype=np.float64).ravel()
    dec = np.asarray(catalog_dec, dtype=np.float64).ravel()
    mag = np.asarray(catalog_mag, dtype=np.float64).ravel()
    teff = _resolve_teff_array(catalog_teff, catalog_bprp, ra.size)

    valid = (
        np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
        & np.isfinite(teff) & (mag <= float(p.mag_limit))
        & (teff >= 2500.0) & (teff <= 35000.0)
    )
    if int(np.sum(valid)) < p.min_stars:
        raise ValueError(f"too_few_color_catalog_stars ({int(np.sum(valid))} < {p.min_stars})")

    ra, dec, mag, teff = ra[valid], dec[valid], mag[valid], teff[valid]
    H, W = rgb.shape[:2]
    px, py = wcs.all_world2pix(ra, dec, 0)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    margin = max(25, int(p.psf_params.half_box))
    inb = (
        np.isfinite(px) & np.isfinite(py)
        & (px >= margin) & (px < W - margin)
        & (py >= margin) & (py < H - margin)
    )
    if int(np.sum(inb)) < p.min_stars:
        raise ValueError(f"too_few_in_frame_stars ({int(np.sum(inb))} < {p.min_stars})")

    px, py, mag, teff = px[inb], py[inb], mag[inb], teff[inb]
    # Prefer unsaturated stars (G >= 9.5) when plenty exist so flat-topped cores do not bias flux ratios.
    unsat = mag >= 9.5
    if int(np.sum(unsat)) >= max(p.min_stars * 2, 40):
        px, py, mag, teff = px[unsat], py[unsat], mag[unsat], teff[unsat]
    order = np.argsort(mag, kind="mergesort")
    if p.max_phot_stars > 0 and order.size > p.max_phot_stars:
        order = order[: p.max_phot_stars]
    px, py, teff = px[order], py[order], teff[order]

    sig_est = float(psf_photometry.estimate_psf_sigma(rgb, px, py, params=p.psf_params))
    sigma_px = max(sig_est, float(p.psf_params.psf_sigma_px))
    psf_params = psf_photometry.PSFPhotParams(
        half_box=p.psf_params.half_box,
        psf_sigma_px=sigma_px,
        fit_radius_sigma=p.psf_params.fit_radius_sigma,
        max_shift_px=p.psf_params.max_shift_px,
        clip_sigma=p.psf_params.clip_sigma,
        min_amplitude_snr=p.psf_params.min_amplitude_snr,
    )
    phot = psf_photometry.forced_psf_photometry(rgb, px, py, psf_params)
    fluxes = phot.fluxes
    good = np.all(np.isfinite(fluxes) & (fluxes > 0.0), axis=1)
    n_phot = int(np.sum(good))
    if n_phot < p.min_stars:
        raise ValueError(f"too_few_phot_stars ({n_phot} < {p.min_stars})")

    irg = fluxes[good, 0] / fluxes[good, 1]
    ibg = fluxes[good, 2] / fluxes[good, 1]
    crg, cbg, wrg, wbg, is_lp, prof_name = _expected_ratios_and_white_ref(
        teff[good],
        sensor_profile=sensor_profile,
        filter_curves=filter_curves,
        white_ref=p.white_ref,
    )
    kr_raw, se_r, dex_r, nr = _robust_clipped_median((crg / wrg) / irg, p.clip_mad)
    kb_raw, se_b, dex_b, nb = _robust_clipped_median((cbg / wbg) / ibg, p.clip_mad)
    n_good = min(nr, nb)
    if n_good < p.min_stars:
        raise ValueError(f"too_few_good_stars ({n_good} < {p.min_stars})")

    mx = max(kr_raw, 1.0, kb_raw)
    gains = (float(kr_raw / mx), float(1.0 / mx), float(kb_raw / mx))
    sig = (float(se_r / mx), 0.0, float(se_b / mx))
    return GaiaBprpResult(
        gains=gains,
        sigma_gains=sig,
        n_catalog=int(ra.size),
        n_phot=n_phot,
        n_good=n_good,
        is_lp=is_lp,
        whiteref_rg_bg=(wrg, wbg),
        scatter_dex=(dex_r, dex_b),
        sensor_profile=prof_name,
        white_ref=p.white_ref,
        catalog_source=catalog_source,
    )


def photometric_color_calibration_bprp(
    rgb: np.ndarray,
    wcs: Any,
    *,
    catalog_ra: np.ndarray,
    catalog_dec: np.ndarray,
    catalog_mag: np.ndarray,
    catalog_teff: np.ndarray | None = None,
    catalog_bprp: np.ndarray | None = None,
    sensor_profile: str | None = None,
    filter_curves: list[synphot.ResponseCurve] | None = None,
    catalog_source: str = "astidx02",
    params: GaiaBprpParams | None = None,
) -> PhotometricCalibrationResult:
    """Apply gated all-sky ``GAIA-BPRP`` calibration to linear ``(H, W, 3)`` RGB."""
    p = params or GaiaBprpParams()
    res = compute_gaia_bprp_calibration(
        rgb,
        wcs,
        catalog_ra=catalog_ra,
        catalog_dec=catalog_dec,
        catalog_mag=catalog_mag,
        catalog_teff=catalog_teff,
        catalog_bprp=catalog_bprp,
        sensor_profile=sensor_profile,
        filter_curves=filter_curves,
        catalog_source=catalog_source,
        params=p,
    )
    lo, hi = p.gain_bounds
    if not all(lo <= float(g) <= hi for g in res.gains):
        raise ValueError(f"gain_outside_sanity_bounds {res.gains} not within [{lo}, {hi}]")

    calibrated = np.asarray(rgb, dtype=np.float32).copy()
    for c in range(3):
        calibrated[..., c] *= np.float32(res.gains[c])
    prov = PCCProvenance(
        catalog_source=res.catalog_source,
        n_detected=0,
        n_catalog=res.n_catalog,
        n_pairs=res.n_phot,
        n_usable=res.n_good,
        gains=res.gains,
        fallback_reason=None,
        linear_input=True,
        engine="gaia_bprp",
        scatter_dex=res.scatter_dex,
        sigma_gains=res.sigma_gains,
        sensor_profile=res.sensor_profile,
        white_ref=res.white_ref,
    )
    return PhotometricCalibrationResult(
        rgb=calibrated,
        gains=res.gains,
        offsets=(0.0, 0.0, 0.0),
        n_matches=res.n_good,
        n_outliers_removed=res.n_phot - res.n_good,
        r_squared=(0.0, 0.0),
        method="photometric_gaia_bprp",
        provenance=prov,
    )


def query_color_catalog_for_wcs(
    wcs: Any,
    shape: tuple[int, ...],
    *,
    cache_path: str | Path | None = None,
    siril_astro_path: str | Path | None = None,
    mag_limit: float = 16.0,
    min_color_stars: int = 25,
) -> tuple[dict[str, np.ndarray], str] | None:
    """Fetch ``{ra, dec, mag, bp_rp, teff_k}`` for WCS FOV from ``ASTIDX02``, CSV, or Siril ``astro.dat``."""
    from astrostack.photometric_calib import field_geometry_from_wcs

    ra0, dec0, radius = field_geometry_from_wcs(wcs, shape[:2])
    radius = max(0.8, float(radius) * 1.1)

    def _has_enough_color(teff: np.ndarray, bprp: np.ndarray) -> bool:
        n_c = int(np.sum((np.isfinite(teff) & (teff > 0.0)) | np.isfinite(bprp)))
        return n_c >= min_color_stars

    # 1. Explicit cache_path (.astidx or .csv)
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.is_file() and cp.suffix.lower() == ".astidx":
            from astrostack.celestial.plate_solving.memmap_index import query_star_index_cone_color

            arr = query_star_index_cone_color(cp, ra0, dec0, radius, max_stars=8000)
            if arr.shape[0] > 0 and _has_enough_color(arr[:, 4], arr[:, 3]):
                return (
                    {
                        "ra": arr[:, 0],
                        "dec": arr[:, 1],
                        "mag": arr[:, 2],
                        "bp_rp": arr[:, 3],
                        "teff_k": arr[:, 4],
                    },
                    f"astidx02:{cp.name}",
                )
        elif cp.is_file() and cp.suffix.lower() == ".csv":
            import pandas as pd

            df = pd.read_csv(cp)
            if "ra" in df.columns and "dec" in df.columns:
                mag_col = "phot_g_mean_mag" if "phot_g_mean_mag" in df.columns else "mag"
                m = df[mag_col].to_numpy(dtype=np.float64) if mag_col in df.columns else np.full(len(df), 12.0)
                bp = df["bp_rp"].to_numpy(dtype=np.float64) if "bp_rp" in df.columns else np.full(len(df), np.nan)
                tf = df["teff_k"].to_numpy(dtype=np.float64) if "teff_k" in df.columns else np.full(len(df), np.nan)
                if _has_enough_color(tf, bp):
                    return (
                        {
                            "ra": df["ra"].to_numpy(dtype=np.float64),
                            "dec": df["dec"].to_numpy(dtype=np.float64),
                            "mag": m,
                            "bp_rp": bp,
                            "teff_k": tf,
                        },
                        f"csv_cache:{cp.name}",
                    )

    # 2. Default user ASTIDX02 index in ~/.astrostack/gaia_cache/ (auto-built once if absent)
    default_cache = Path.home() / ".astrostack" / "gaia_cache"
    from astrostack.celestial.plate_solving.memmap_index import (
        ensure_allsky_siril_astidx,
        query_star_index_cone_color,
    )

    if siril_astro_path is not None:
        ensure_allsky_siril_astidx(default_cache, siril_astro_path)
    if default_cache.is_dir():
        for idxf in sorted(default_cache.glob("*.astidx")):
            try:
                arr = query_star_index_cone_color(idxf, ra0, dec0, radius, max_stars=8000)
            except Exception:
                continue
            if arr.shape[0] > 0 and _has_enough_color(arr[:, 4], arr[:, 3]):
                return (
                    {
                        "ra": arr[:, 0],
                        "dec": arr[:, 1],
                        "mag": arr[:, 2],
                        "bp_rp": arr[:, 3],
                        "teff_k": arr[:, 4],
                    },
                    f"astidx02:{idxf.name}",
                )

    # 3. Monolithic Siril all-sky astrometric pack (carries teff_k across 48/48 sky pixels)
    if siril_astro_path is not None:
        ap = Path(siril_astro_path)
        if ap.is_file():
            from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile, decode_astro_records

            cat = SirilCatalogFile(ap)
            dec = decode_astro_records(cat.cone_search(ra0, dec0, radius, mag_limit=float(mag_limit)))
            tf = dec.get("teff_k", np.zeros(dec["ra"].size, dtype=np.float64))
            tf = np.where(tf > 0.0, tf, np.nan)
            bp = np.full(tf.shape, np.nan, dtype=np.float64)
            if _has_enough_color(tf, bp):
                return (
                    {
                        "ra": dec["ra"],
                        "dec": dec["dec"],
                        "mag": dec["g_mag"],
                        "bp_rp": bp,
                        "teff_k": tf,
                    },
                    f"siril_astro:{ap.name}",
                )
    return None
