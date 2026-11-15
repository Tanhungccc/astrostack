"""Photometric color calibration using Gaia DR3 catalog.

This module implements spectrophotometric calibration similar to Siril's SPCC,
matching detected stars to Gaia catalog entries and deriving RGB gains from
their known BP-RP color indices and G magnitudes.

Workflow:
1. Plate solve the image to get WCS (World Coordinate System)
2. Query Gaia DR3 for stars in the field of view
3. Match detected stars to catalog entries
4. Derive expected RGB ratios from Gaia BP-RP color index
5. Fit linear model: measured_flux vs expected_flux
6. Apply calibration gains

References:
- Gaia DR3: https://www.cosmos.esa.int/web/gaia/dr3
- SPCC: https://github.com/Steffenhir/SpectrophotometricColorCalibration
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def field_geometry_from_wcs(
    wcs, image_shape: tuple[int, ...]
) -> tuple[float, float, float]:
    """Field center (RA, Dec deg) and half-diagonal radius (deg) from a WCS.

    Same corner-separation geometry that :func:`photometric_color_calibration`
    uses to choose its query cone; CLI/GUI preflight consumers call this so
    the coverage assessment covers exactly the cone PCC will query.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    h, w = int(image_shape[0]), int(image_shape[1])
    ra_center, dec_center = wcs.all_pix2world(w / 2.0, h / 2.0, 0)
    corner_ra, corner_dec = wcs.all_pix2world(w, h, 0)
    center = SkyCoord(ra=float(ra_center) * u.deg, dec=float(dec_center) * u.deg)
    corner = SkyCoord(ra=float(corner_ra) * u.deg, dec=float(corner_dec) * u.deg)
    return float(ra_center), float(dec_center), float(center.separation(corner).deg)


@dataclass
class GaiaStar:
    """Gaia DR3 catalog entry."""
    source_id: int
    ra: float  # degrees
    dec: float  # degrees
    phot_g_mean_mag: float
    phot_bp_mean_mag: float
    phot_rp_mean_mag: float
    bp_rp: float  # color index
    parallax: Optional[float] = None


@dataclass
class StarMatch:
    """Matched star: image position + catalog data."""
    x: float
    y: float
    gaia: GaiaStar
    measured_flux: tuple[float, float, float]  # R, G, B


@dataclass
class PhotometricCalibrationResult:
    """Result of photometric calibration."""
    rgb: np.ndarray
    gains: tuple[float, float, float]  # R, G, B multiplicative factors
    offsets: tuple[float, float, float]  # R, G, B additive offsets
    n_matches: int
    n_outliers_removed: int
    r_squared: tuple[float, float]  # R/G and B/G fit quality
    method: str  # "photometric_gaia", "star_wb", or "gray_world"
    # P1.3 hardening (plan R-PCC-3/4, R-INFRA-2): provenance + labeled fallback.
    # Defaults keep existing constructors/callers compatible.
    fallback_reason: Optional[str] = None
    provenance: Optional["PCCProvenance"] = None


@dataclass(frozen=True)
class PCCGateConfig:
    """Quality gates for photometric color calibration (plan R-PCC-3).

    Sources for defaults (report 40_research_card_p1_pcc_gates_preflight §6):
    - ``min_matches``: current behavior (10) in ``photometric_color_calibration``.
    - ``max_outlier_ratio``: repeated-median (Theil-Sen family) fits have a
      50% breakdown point, so rejecting more than ~1/3 of the matches leaves
      too little margin for a trustworthy estimate; >1/3 rejected matches
      implies inconsistent geometry/photometry (measured band; refine when
      real-field r²/outlier stats are collected).
    - ``gain_bounds``: gains are max-normalized white-balance multipliers; a
      balanced field measures gain ~1.0 (NGC 7293 canon F42 channel means
      1153/1160/1162), so a gain beyond ±2x cannot be a sane linear
      correction and indicates wrong matches/photometry.
    - ``min_r_squared_warn``: warning only — Siril SPCC does not gate on r².
    """

    min_matches: int = 10
    max_outlier_ratio: float = 1.0 / 3.0
    gain_bounds: tuple[float, float] = (0.5, 2.0)
    min_r_squared_warn: float = 0.5

    def __post_init__(self) -> None:
        if self.min_matches < 3:
            raise ValueError(f"min_matches must be >= 3, got {self.min_matches}")
        if not (0.0 <= self.max_outlier_ratio <= 1.0):
            raise ValueError(
                f"max_outlier_ratio must be in [0, 1], got {self.max_outlier_ratio}"
            )
        lo, hi = self.gain_bounds
        if not (0.0 < lo <= hi):
            raise ValueError(f"gain_bounds must satisfy 0 < lo <= hi, got {self.gain_bounds}")


@dataclass(frozen=True)
class PCCProvenance:
    """Provenance/telemetry record for one PCC run (plan R-INFRA-2)."""

    catalog_source: Optional[str] = None  # provider coverage source label
    n_detected: int = 0
    n_catalog: int = 0
    n_pairs: int = 0
    n_usable: int = 0
    flags_rejected: tuple[tuple[str, int], ...] = ()
    outlier_ratio: Optional[float] = None
    r_squared: tuple[float, float] = (0.0, 0.0)
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    fallback_reason: Optional[str] = None
    linear_input: bool = True  # assumption recorded per plan R-PCC-4
    # v2 engine (card 44): detection-free forced PSF photometry + XP-spectra
    # physics.  All optional with defaults so v1 constructors stay valid.
    engine: Optional[str] = None  # "spcc_v2"
    scatter_dex: Optional[tuple[float, float]] = None  # robust log10 scatter
    sigma_gains: Optional[tuple[float, float, float]] = None
    sensor_profile: Optional[str] = None  # e.g. "generic_osc_uvir"
    white_ref: Optional[str] = None  # e.g. "teff:6500"


def bp_rp_to_temperature(bp_rp: float) -> float:
    """Convert Gaia BP-RP color index to effective temperature (Kelvin).

    Uses the empirical relation from Ballesteros (2012) / Gray & Corbally (2009)
    for main-sequence stars:
        T_eff = 4600 * (1/(0.92*BP-RP + 1.7) + 1/(0.92*BP-RP + 0.62))

    Valid for roughly -0.4 < BP-RP < 4.0, covering O5V through M8V stars.
    """
    x = float(bp_rp)
    # Clamp to physical range for stellar photospheres
    x = max(-0.4, min(x, 4.0))
    denom_a = 0.92 * x + 1.7
    denom_b = 0.92 * x + 0.62
    if abs(denom_a) < 1e-9 or abs(denom_b) < 1e-9:
        return 5800.0  # solar fallback
    temp = 4600.0 * (1.0 / denom_a + 1.0 / denom_b)
    return max(2400.0, min(temp, 40000.0))


def temperature_to_rgb(temp_k: float) -> tuple[float, float, float]:
    """Convert blackbody temperature to normalized RGB ratios.

    Uses Planckian locus approximation (Kim et al. 2002) for color temperature.
    Returns RGB normalized so max(R,G,B) = 1.0.
    """
    t = temp_k

    # Calculate CIE xy chromaticity from temperature
    if t < 1667:
        x = 0.0
        y = 0.0
    elif t < 4000:
        x = (-0.2661239e9 / (t * t * t)) - (0.2343589e6 / (t * t)) + (0.8776956e3 / t) + 0.179910
        y = (-1.1063814 * x * x * x) - (1.34811020 * x * x) + (2.18555832 * x) - 0.20219683
    elif t <= 25000:
        x = (-3.0258469e9 / (t * t * t)) + (2.1070379e6 / (t * t)) + (0.2226347e3 / t) + 0.240390
        y = (3.0817580 * x * x * x) - (5.87338670 * x * x) + (3.75112997 * x) - 0.37001483
    else:
        x = 0.244063
        y = 0.351921

    if x == 0.0 or y == 0.0:
        return (1.0, 1.0, 1.0)

    # Convert xy to XYZ (assuming Y=1)
    z = 1.0 - x - y
    X = x / y
    Y = 1.0
    Z = z / y

    # XYZ to sRGB (D65 white point, simplified matrix)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

    # Normalize to [0, 1] with max = 1
    max_val = max(r, g, b)
    if max_val > 1e-6:
        r /= max_val
        g /= max_val
        b /= max_val
    else:
        r, g, b = 1.0, 1.0, 1.0

    return (max(0.0, r), max(0.0, g), max(0.0, b))


def _fetch_gaia_field_network(
    ra_center: float,
    dec_center: float,
    radius_deg: float,
    mag_limit: float,
    min_bp_rp: float,
    max_bp_rp: float,
    cache_dir: Path,
    cache_file: Path,
    fields: str,
) -> list[GaiaStar]:
    """Network fetch (Gaia TAP) with chunking fallback and CSV cache write.

    Internal helper used by :func:`query_gaia_field` and
    :class:`~astrostack.celestial.catalog_provider.GaiaCatalogProvider`.
    Returns ``[]`` on failure to preserve legacy ``query_gaia_field`` behavior.
    """
    try:
        from astroquery.gaia import Gaia
    except ImportError:
        logger.error("astroquery not installed. Install: pip install astroquery")
        return []

    try:
        logger.info(
            "Querying Gaia DR3: RA=%.4f, Dec=%.4f, radius=%.3f°, mag<%.1f, bp_rp in (%.2f,%.2f)",
            ra_center, dec_center, radius_deg, mag_limit, min_bp_rp, max_bp_rp,
        )

        query = f"""
        SELECT TOP 100000
            {fields}
        FROM gaiadr3.gaia_source
        WHERE CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra_center}, {dec_center}, {radius_deg})
        ) = 1
        AND phot_g_mean_mag < {mag_limit}
        AND phot_bp_mean_mag IS NOT NULL
        AND phot_rp_mean_mag IS NOT NULL
        AND bp_rp IS NOT NULL
        AND bp_rp > {min_bp_rp}
        AND bp_rp < {max_bp_rp}
        ORDER BY phot_g_mean_mag ASC
        """

        Gaia.ROW_LIMIT = 50000
        from time import sleep

        def _run_query(sql: str, attempts: int = 2):
            last_exc = None
            for attempt in range(attempts):
                try:
                    job = Gaia.launch_job_async(sql)
                    return job.get_results()
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Gaia TAP attempt %d failed: %s", attempt + 1, exc)
                    sleep(2 + attempt * 3)
            raise last_exc

        try:
            table = _run_query(query)
        except Exception as big_exc:
            logger.warning("Full-field Gaia query failed (%s) — chunking", big_exc)
            import math as _m

            r_sub = radius_deg / 2.0
            d = r_sub * _m.sqrt(3)
            dec_r = _m.radians(dec_center)
            offsets = [(0.0, 0.0)] + [
                (d * _m.cos(a) / max(_m.cos(dec_r), 1e-3), d * _m.sin(a))
                for a in [i * _m.pi / 3 for i in range(6)]
            ]
            merged, seen_ids = [], set()
            for dra, ddec in offsets:
                cra = ra_center + dra
                cdec = max(-89.5, min(89.5, dec_center + ddec))
                sub = query.replace(
                    f"CIRCLE('ICRS', {ra_center}, {dec_center}, {radius_deg})",
                    f"CIRCLE('ICRS', {cra}, {cdec}, {radius_deg / 2 + 0.01})",
                )
                for row in _run_query(sub):
                    sid = int(row["source_id"])
                    if sid in seen_ids:
                        continue
                    seen_ids.add(sid)
                    merged.append(row)
            table = merged

        stars = []
        rows_for_cache = []
        for row in table:
            # chunked results may be plain dict-like from astroquery table rows
            try:
                par = row['parallax']
            except Exception:
                par = None
            if par is None or par == '':
                par_val = None
            else:
                try:
                    par_val = float(par)
                except Exception:
                    par_val = None
            star = GaiaStar(
                source_id=int(row['source_id']),
                ra=float(row['ra']),
                dec=float(row['dec']),
                phot_g_mean_mag=float(row['phot_g_mean_mag']),
                phot_bp_mean_mag=float(row['phot_bp_mean_mag']),
                phot_rp_mean_mag=float(row['phot_rp_mean_mag']),
                bp_rp=float(row['bp_rp']),
                parallax=par_val,
            )
            stars.append(star)
            rows_for_cache.append({
                "source_id": star.source_id, "ra": star.ra, "dec": star.dec,
                "phot_g_mean_mag": star.phot_g_mean_mag,
                "phot_bp_mean_mag": star.phot_bp_mean_mag,
                "phot_rp_mean_mag": star.phot_rp_mean_mag,
                "bp_rp": star.bp_rp, "parallax": star.parallax if star.parallax is not None else "",
            })

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            import csv as _csv

            if rows_for_cache:
                with open(cache_file, "w", newline="", encoding="utf-8") as f:
                    writer = _csv.DictWriter(f, fieldnames=list(rows_for_cache[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows_for_cache)
                logger.info("Gaia results cached to %s", cache_file)
        except Exception as exc:
            logger.warning("Gaia cache write failed: %s", exc)

        logger.info("Retrieved %d Gaia stars", len(stars))
        return stars

    except Exception as e:
        logger.error("Gaia query failed: %s", e)
        return []


def query_gaia_field(
    ra_center: float,
    dec_center: float,
    radius_deg: float,
    mag_limit: float = 18.0,
    min_bp_rp: float = -0.5,
    max_bp_rp: float = 3.5,
    cache_dir: "Path | None" = None,
) -> list[GaiaStar]:
    """Query Gaia DR3 catalog for stars in a field.

    Compatibility wrapper over :class:`~astrostack.celestial.catalog_provider.GaiaCatalogProvider`
    (vendored patch + local CSV cache precedence) with legacy sparse-cache
    refresh semantics: an online request treats a covering CSV cache with
    <20 stars as stale and re-queries the network (chunked on 500s). Offline
    mode (``ASTROSTACK_GAIA_OFFLINE``) never contacts the network and returns
    the sparse local cache as the honest answer.

    Args:
        ra_center: Field center RA (degrees, ICRS)
        dec_center: Field center Dec (degrees, ICRS)
        radius_deg: Search radius (degrees)
        mag_limit: Magnitude limit (G-band)
        min_bp_rp: Minimum BP-RP color (network query filter)
        max_bp_rp: Maximum BP-RP color (network query filter)
        cache_dir: Directory for caching Gaia queries (default: ~/.astrostack/gaia_cache)

    Returns:
        List of GaiaStar objects with photometry
    """
    if cache_dir is None:
        cache_dir = Path.home() / ".astrostack" / "gaia_cache"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_key = f"gaia_{ra_center:.4f}_{dec_center:.4f}_{radius_deg:.3f}_{mag_limit:.1f}"
    cache_file = cache_dir / f"{cache_key}.csv"
    fields = "source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, parallax"

    from astrostack.celestial.catalog_provider import GaiaCatalogProvider, is_gaia_offline

    offline = is_gaia_offline()
    provider = GaiaCatalogProvider(csv_cache_dir=cache_dir, allow_network=False)
    try:
        local_res = provider.query_cone(
            ra_center, dec_center, radius_deg, mag_limit=mag_limit, allow_empty=True,
        )
    except Exception:
        local_res = None

    if local_res is not None:
        src = getattr(local_res.provenance, "source", None)
        if src in ("vendored_patch", "vendored"):
            logger.info(
                "Gaia query served from vendored patch (%d stars, %s)",
                len(local_res.records), local_res.provenance.patch_keys,
            )
            return local_res.to_gaia_stars()
        if src == "siril_pack":
            # L1 pack (card 42): even-density local extract — always a hit.
            stars = local_res.to_gaia_stars()
            logger.info("Gaia query served from Siril pack (%d stars)", len(stars))
            return stars
        if src in ("csv_cache", "local_csv_cache"):
            stars = local_res.to_gaia_stars()
            cache_name = "cache"
            paths = getattr(local_res.provenance, "cache_paths", None) or getattr(local_res.provenance, "paths", None) or ()
            if paths:
                try:
                    cache_name = Path(paths[0]).name
                except Exception:
                    cache_name = str(paths[0])
            if len(stars) >= 20:
                logger.info("Gaia cache hit: %d stars from %s", len(stars), cache_name)
                return stars
            if offline:
                logger.info("Gaia cache hit (offline, %d stars) from %s", len(stars), cache_name)
                return stars
            logger.info("Gaia cache has only %d stars — re-querying with wider field", len(stars))
            # fall through to network fetch (sparse-refresh)

    if offline:
        logger.warning(
            "Gaia offline and no local coverage for RA=%.4f Dec=%.4f r=%.3f mag<%.1f",
            ra_center, dec_center, radius_deg, mag_limit,
        )
        return []

    return _fetch_gaia_field_network(
        ra_center, dec_center, radius_deg, mag_limit,
        min_bp_rp, max_bp_rp, cache_dir, cache_file, fields,
    )


def _auto_match_radius_arcsec(wcs) -> float:
    """3x the mean pixel scale of ``wcs``, floored at the legacy 3.0".

    The match tolerance must cover centroid + WCS error (~1 px typical);
    a fixed 3.0" is sub-pixel at 3.74"/px and starves the pair fit
    (measured 2026-11-15, card 43 §9).
    """
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        scales_deg = np.asarray(proj_plane_pixel_scales(wcs), dtype=np.float64)
        scale_arcsec = float(np.mean(scales_deg)) * 3600.0
    except Exception:
        return 3.0
    if not math.isfinite(scale_arcsec) or scale_arcsec <= 0:
        return 3.0
    return max(3.0, 3.0 * scale_arcsec)


def match_stars_to_catalog(
    detected_stars: list[tuple[float, float]],  # (x, y) image coords
    gaia_stars: list[GaiaStar],
    wcs,  # astropy.wcs.WCS object
    match_radius_arcsec: float = 3.0,
) -> list[tuple[int, int]]:  # (detected_idx, gaia_idx) pairs
    """Match detected stars to Gaia catalog using WCS transformation.

    Returns list of (detected_index, gaia_index) pairs within match_radius.
    """
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
    except ImportError:
        logger.error("astropy not installed. Install: pip install astropy")
        return []

    if wcs is None:
        logger.error("WCS required for catalog matching")
        return []

    # Convert detected stars to RA/Dec
    detected_coords = []
    for x, y in detected_stars:
        try:
            ra, dec = wcs.all_pix2world(x, y, 0)  # 0-indexed
            detected_coords.append(SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs'))
        except Exception as e:
            logger.warning("Failed to convert pixel (%.1f, %.1f) to WCS: %s", x, y, e)
            continue

    if not detected_coords or not gaia_stars:
        return []

    # Gaia catalog coordinates — a single SkyCoord ARRAY.  A Python list
    # of SkyCoord objects made ``separation()`` raise
    # "is_equivalent_frame on something that isn't a frame" (astropy needs
    # a proper frame array, not a list).
    gaia_coords = SkyCoord(
        ra=np.array([s.ra for s in gaia_stars]) * u.deg,
        dec=np.array([s.dec for s in gaia_stars]) * u.deg,
        frame='icrs',
    )

    # Match using nearest neighbor within radius
    matches = []
    match_radius = match_radius_arcsec * u.arcsec

    for i, det_coord in enumerate(detected_coords):
        separations = det_coord.separation(gaia_coords)
        min_sep_idx = int(np.argmin(separations))
        min_sep = separations[min_sep_idx]

        if min_sep < match_radius:
            matches.append((i, min_sep_idx))

    logger.info("Matched %d/%d detected stars to Gaia catalog", len(matches), len(detected_stars))
    return matches


def _repeated_median_fit(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Repeated-median robust linear fit (Siegel 1982), as used by Siril's SPCC.

    Fits y = a + b*x. For each i computes median of slopes through pairs
    (i, j), then the overall slope b is the median of those medians.
    Intercept a is the median of (y_i - b*x_i).

    Returns (a, b, deviation, inlier_mask).
    """
    n = len(x)
    if n < 3:
        return 0.0, 1.0, 0.0, np.ones(n, dtype=bool)

    # Median of pairwise slopes through each point, then median of those
    slopes = np.empty(n)
    for i in range(n):
        dx = x - x[i]
        dy = y - y[i]
        valid = np.abs(dx) > 1e-12
        if not np.any(valid):
            slopes[i] = 0.0
            continue
        slopes[i] = float(np.median(dy[valid] / dx[valid]))
    b = float(np.median(slopes))
    a = float(np.median(y - b * x))

    residuals = y - (a + b * x)
    dev = float(np.median(np.abs(residuals)) * 1.4826)
    inliers = np.abs(residuals) <= 2.5 * max(dev, 1e-9)
    return a, b, dev, inliers


def fit_photometric_model(
    star_matches: list[StarMatch],
    white_reference: tuple[float, float] = (1.0, 1.0),  # (R/G, B/G) of reference
) -> tuple[tuple[float, float, float], tuple[float, float, float], int, tuple[float, float]]:
    """Fit Siril-style SPCC model: image_ratio = a + b * catalog_ratio.

    Repeated-median linear fit of measured (R/G, B/G) against catalog
    (R/G, B/G) derived from BP-RP. Gains come from the fit evaluated at the
    white-reference ratios: k_r = 1/(a_rg + b_rg * w_rg), k_b similarly,
    normalized so G = 1 — exactly Siril's formulation.

    Returns:
        gains: (R, G, B) multiplicative factors, max-normalized
        offsets: (R, G, B) additive offsets (0 for this model)
        n_outliers: stars rejected as non-inliers
        r_squared: (R/G, B/G) fit quality
    """
    if len(star_matches) < 3:
        logger.warning("Too few matches (%d) for robust fitting", len(star_matches))
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 0, (0.0, 0.0)

    measured = np.array([m.measured_flux for m in star_matches])  # (N,3)
    catalog_rgb = np.array([
        temperature_to_rgb(bp_rp_to_temperature(m.gaia.bp_rp))
        for m in star_matches
    ])  # (N,3)

    g_meas = np.maximum(measured[:, 1], 1e-12)
    g_cat = np.maximum(catalog_rgb[:, 1], 1e-12)
    irg = measured[:, 0] / g_meas          # image R/G
    ibg = measured[:, 2] / g_meas          # image B/G
    crg = catalog_rgb[:, 0] / g_cat        # catalog R/G
    cbg = catalog_rgb[:, 2] / g_cat        # catalog B/G

    valid = (np.isfinite(irg) & np.isfinite(ibg) & np.isfinite(crg)
             & np.isfinite(cbg))
    irg, ibg, crg, cbg = irg[valid], ibg[valid], crg[valid], cbg[valid]
    n_invalid = len(star_matches) - int(valid.sum())
    if irg.size < 3:
        logger.warning("Too few valid ratio pairs (%d)", irg.size)
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), n_invalid, (0.0, 0.0)

    arg, brg, dev_rg, mask_rg = _repeated_median_fit(crg, irg)
    abg, bbg, dev_bg, mask_bg = _repeated_median_fit(cbg, ibg)
    inliers = mask_rg & mask_bg
    n_outliers = n_invalid + int((~inliers).sum())

    w_rg, w_bg = white_reference
    kr = 1.0 / max(arg + brg * w_rg, 1e-9)
    kg = 1.0
    kb = 1.0 / max(abg + bbg * w_bg, 1e-9)
    maxk = max(kr, kg, kb)
    gains = (kr / maxk, kg / maxk, kb / maxk)

    def r2(x, y, a, b, m):
        xv, yv = x[m], y[m]
        if xv.size < 2:
            return 0.0
        pred = a + b * xv
        ss_res = float(np.sum((yv - pred) ** 2))
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    r2_rg = r2(crg, irg, arg, brg, mask_rg)
    r2_bg = r2(cbg, ibg, abg, bbg, mask_bg)

    logger.info(
        "SPCC fits: R/G = %.4f + %.4f*x (sigma %.4f), "
        "B/G = %.4f + %.4f*x (sigma %.4f)",
        arg, brg, dev_rg, abg, bbg, dev_bg,
    )
    return gains, (0.0, 0.0, 0.0), n_outliers, (r2_rg, r2_bg)


def apply_photometric_calibration(
    rgb: np.ndarray,
    gains: tuple[float, float, float],
    offsets: tuple[float, float, float],
) -> np.ndarray:
    """Apply photometric calibration: out = rgb * gains + offsets."""
    out = rgb.astype(np.float32, copy=True)
    for c in range(3):
        out[..., c] = out[..., c] * gains[c] + offsets[c]
    return out


def _pcc_catalog_source(
    ra_center: float, dec_center: float, radius_deg: float, mag_limit: float
) -> Optional[str]:
    """Coverage provenance label for the PCC field (cheap, offline-only)."""
    try:
        from astrostack.celestial.catalog_provider import GaiaCatalogProvider

        return GaiaCatalogProvider().coverage(
            float(ra_center), float(dec_center), float(radius_deg), mag_limit=mag_limit
        ).source
    except Exception:
        return None


def _pcc_measure(
    rgb: np.ndarray,
    detected_stars: list[tuple[float, float]],
    gaia_stars: list[GaiaStar],
    matches_idx: list[tuple[int, int]],
) -> tuple[list[StarMatch], dict[str, int]]:
    """Measure matched stars via the shared photometry contract.

    Returns ``(star_matches, flags_rejected)`` where ``flags_rejected`` counts
    measurement flags of matched-but-unusable stars (plan R-INFRA-2).
    """
    from astrostack.photometry import PhotometryParams, measure_star_photometry

    params = PhotometryParams()  # r_ap=6, r_in=6, r_out=12
    det_indices = [det_idx for det_idx, _ in matches_idx]
    det_coords = [detected_stars[i] for i in det_indices]
    measurements = measure_star_photometry(rgb, det_coords, params=params)
    star_matches: list[StarMatch] = []
    flags_rejected: dict[str, int] = {}
    for (_det_idx, gaia_idx), m in zip(matches_idx, measurements):
        if not m.usable:
            for f in m.flags:
                flags_rejected[f] = flags_rejected.get(f, 0) + 1
            continue
        if any((not np.isfinite(f)) or f <= 0.0 for f in m.flux):
            flags_rejected["nonpositive_flux"] = flags_rejected.get("nonpositive_flux", 0) + 1
            continue
        star_matches.append(
            StarMatch(
                x=m.x,
                y=m.y,
                gaia=gaia_stars[gaia_idx],
                measured_flux=tuple(float(f) for f in m.flux),
            )
        )
    return star_matches, flags_rejected


def photometric_color_calibration(
    rgb: np.ndarray,
    wcs,  # astropy.wcs.WCS object
    detected_stars: Optional[list[tuple[float, float]]] = None,
    gaia_mag_limit: float = 18.0,
    match_radius_arcsec: Optional[float] = None,
    fallback_method: str = "star_wb",  # "star_wb" or "gray_world"
    *,
    gates: Optional[PCCGateConfig] = None,
    assume_linear: bool = True,
) -> PhotometricCalibrationResult:
    """Full photometric color calibration using Gaia catalog.

    Workflow:
    1. Query Gaia for field stars
    2. Match detected stars to catalog
    3. Measure fluxes via shared aperture-photometry contract
    4. Fit linear model
    5. Gate quality (matches, outlier ratio, gain sanity) and apply

    Falls back to star_white_balance or gray_world when quality gates fail;
    every fallback is labeled via ``fallback_reason`` + ``provenance``.

    Args:
        rgb: Input RGB image (H, W, 3). Assumed linear (see ``assume_linear``).
        wcs: WCS transformation (from plate solving)
        detected_stars: Pre-detected star list (x, y). If None, auto-detect.
        gaia_mag_limit: Maximum G magnitude for catalog query
        match_radius_arcsec: Matching tolerance in arcseconds; ``None``
            (default) auto-derives 3× the WCS pixel scale (≈11" at Seestar
            3.74"/px — measured: the fixed 3.0" default caught only 0-5 of
            126 solver matches on the canon masters whose WCS rms is
            6-8", card 43 §9).  An explicit value is used as-is.
        fallback_method: Method if Gaia fails ("star_wb", "gray_world" or
            "none" — "none" raises a typed :class:`StackError` instead of
            silently degrading, for ``--no-fallback`` CLI callers)
        gates: Quality gates; defaults to :class:`PCCGateConfig`.
        assume_linear: Records the linear-input assumption (plan R-PCC-4);
            a uint8 input cannot be linear astro data and is warned about.

    Returns:
        PhotometricCalibrationResult with calibrated image, provenance and
        labeled fallback reason.
    """
    from astrostack import color_calib

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")
    if not assume_linear:
        raise ValueError(
            "photometric_color_calibration requires linear input; "
            "stretch/undo the stretch before PCC (plan R-PCC-4)"
        )
    if rgb.dtype == np.uint8:
        # Typed telemetry, not silent: display-range data is not linear.
        logger.warning(
            "PCC linear-input contract: input is uint8 (display range); "
            "gains may be systematically wrong — convert to linear float first"
        )
    if gates is None:
        gates = PCCGateConfig()
    n_detected = 0

    # Step 1: Detect stars if not provided
    if detected_stars is None:
        logger.info("Auto-detecting stars for photometry")
        luminance = rgb[..., 1].copy()
        detected_stars = color_calib._detect_bright_stars(luminance, n_stars=200, bg_sigma=4.0)
    n_detected = len(detected_stars)

    if n_detected < gates.min_matches:
        reason = f"too_few_detected_stars ({n_detected} < {gates.min_matches})"
        logger.warning("Too few detected stars (%d), falling back to %s", n_detected, fallback_method)
        return _fallback_calibration(rgb, fallback_method, reason=reason, n_detected=n_detected)

    # Step 2: Query Gaia catalog
    catalog_source: Optional[str] = None
    try:
        ra_center, dec_center, radius_deg = field_geometry_from_wcs(wcs, rgb.shape)
        catalog_source = _pcc_catalog_source(ra_center, dec_center, radius_deg, gaia_mag_limit)
        gaia_stars = query_gaia_field(ra_center, dec_center, radius_deg, mag_limit=gaia_mag_limit)

        if len(gaia_stars) < gates.min_matches:
            reason = f"too_few_catalog_stars ({len(gaia_stars)} < {gates.min_matches})"
            logger.warning("Too few Gaia stars (%d), falling back", len(gaia_stars))
            return _fallback_calibration(
                rgb, fallback_method, reason=reason,
                n_detected=n_detected, n_catalog=len(gaia_stars),
                catalog_source=catalog_source,
            )

    except Exception as e:
        reason = f"gaia_query_failed ({e})"
        logger.error("Gaia query failed: %s, falling back", e)
        return _fallback_calibration(
            rgb, fallback_method, reason=reason,
            n_detected=n_detected, catalog_source=catalog_source,
        )

    # Step 3: Match stars (radius auto = 3x pixel scale when not given).
    if match_radius_arcsec is None:
        match_radius_arcsec = _auto_match_radius_arcsec(wcs)
        logger.info("PCC match radius auto = %.1f arcsec (3x pixel scale)", match_radius_arcsec)
    matches_idx = match_stars_to_catalog(detected_stars, gaia_stars, wcs, match_radius_arcsec)

    if len(matches_idx) < gates.min_matches:
        reason = f"too_few_matches ({len(matches_idx)} < {gates.min_matches})"
        logger.warning("Too few matches (%d), falling back", len(matches_idx))
        return _fallback_calibration(
            rgb, fallback_method, reason=reason,
            n_detected=n_detected, n_catalog=len(gaia_stars),
            catalog_source=catalog_source, n_pairs=len(matches_idx),
        )

    # Step 4: Measure fluxes (shared photometry contract, legacy geometry).
    star_matches, flags_rejected = _pcc_measure(rgb, detected_stars, gaia_stars, matches_idx)

    if len(star_matches) < gates.min_matches:
        reason = f"too_few_photometric_matches ({len(star_matches)} < {gates.min_matches})"
        logger.warning("Too few photometric matches (%d), falling back", len(star_matches))
        return _fallback_calibration(
            rgb, fallback_method, reason=reason,
            n_detected=n_detected, n_catalog=len(gaia_stars),
            catalog_source=catalog_source, n_pairs=len(matches_idx),
            n_usable=len(star_matches), flags_rejected=flags_rejected,
        )

    # Step 5: Fit model
    gains, offsets, n_outliers, r_squared = fit_photometric_model(star_matches)
    outlier_ratio = float(n_outliers) / float(len(star_matches))

    logger.info("Photometric fit: %d stars, %d outliers, R²=(%.3f, %.3f)",
               len(star_matches), n_outliers, r_squared[0], r_squared[1])
    logger.info("Gains: R=%.3f, G=%.3f, B=%.3f", gains[0], gains[1], gains[2])

    # Quality gates (plan R-PCC-3): labeled downgrade, never silent.
    lo, hi = gates.gain_bounds
    if outlier_ratio > gates.max_outlier_ratio:
        reason = (
            f"outlier_ratio {outlier_ratio:.2f} > {gates.max_outlier_ratio:.2f} "
            f"({n_outliers}/{len(star_matches)})"
        )
        logger.error("PCC gate failed: %s — falling back to %s", reason, fallback_method)
        return _fallback_calibration(
            rgb, fallback_method, reason=reason,
            n_detected=n_detected, n_catalog=len(gaia_stars),
            catalog_source=catalog_source, n_pairs=len(matches_idx),
            n_usable=len(star_matches), flags_rejected=flags_rejected,
            outlier_ratio=outlier_ratio, r_squared=r_squared, gains=gains,
        )
    if not all(lo <= float(g) <= hi for g in gains):
        reason = f"gain_outside_sanity_bounds {tuple(round(float(g), 3) for g in gains)} not within [{lo}, {hi}]"
        logger.error("PCC gate failed: %s — falling back to %s", reason, fallback_method)
        return _fallback_calibration(
            rgb, fallback_method, reason=reason,
            n_detected=n_detected, n_catalog=len(gaia_stars),
            catalog_source=catalog_source, n_pairs=len(matches_idx),
            n_usable=len(star_matches), flags_rejected=flags_rejected,
            outlier_ratio=outlier_ratio, r_squared=r_squared, gains=gains,
        )
    if max(r_squared) < gates.min_r_squared_warn:
        logger.warning(
            "PCC fit r² low (%.3f, %.3f) < %.2f: gains may be unreliable "
            "(warning only, no gate — refine threshold with real-field stats)",
            r_squared[0], r_squared[1], gates.min_r_squared_warn,
        )

    # Step 6: Apply calibration
    calibrated = apply_photometric_calibration(rgb, gains, offsets)
    provenance = PCCProvenance(
        catalog_source=catalog_source,
        n_detected=n_detected,
        n_catalog=len(gaia_stars),
        n_pairs=len(matches_idx),
        n_usable=len(star_matches),
        flags_rejected=tuple(sorted(flags_rejected.items())),
        outlier_ratio=outlier_ratio,
        r_squared=r_squared,
        gains=tuple(float(g) for g in gains),
        fallback_reason=None,
        linear_input=True,
    )

    return PhotometricCalibrationResult(
        rgb=calibrated,
        gains=gains,
        offsets=offsets,
        n_matches=len(star_matches),
        n_outliers_removed=n_outliers,
        r_squared=r_squared,
        method="photometric_gaia",
        provenance=provenance,
    )


def _fallback_calibration(
    rgb: np.ndarray,
    method: str,
    *,
    reason: Optional[str] = None,
    n_detected: int = 0,
    n_catalog: int = 0,
    catalog_source: Optional[str] = None,
    n_pairs: int = 0,
    n_usable: int = 0,
    flags_rejected: Optional[dict[str, int]] = None,
    outlier_ratio: Optional[float] = None,
    r_squared: tuple[float, float] = (0.0, 0.0),
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> PhotometricCalibrationResult:
    """Fallback to non-photometric calibration (labeled, plan R-PCC-3).

    ``method == "none"`` disables degradation entirely (no-silent-fallback
    doctrine): raises a typed :class:`StackError` carrying the labeled
    reason so CLI ``--no-fallback`` surfaces a real failure with exit code 2.
    """
    from astrostack import color_calib

    if method == "none":
        from astrostack.errors import StackError

        raise StackError(
            "photometric color calibration failed and fallback is disabled "
            f"(method=none): {reason or 'unspecified'}"
        )

    provenance = PCCProvenance(
        catalog_source=catalog_source,
        n_detected=n_detected,
        n_catalog=n_catalog,
        n_pairs=n_pairs,
        n_usable=n_usable,
        flags_rejected=tuple(sorted((flags_rejected or {}).items())),
        outlier_ratio=outlier_ratio,
        r_squared=r_squared,
        gains=tuple(float(g) for g in gains),
        fallback_reason=reason,
        linear_input=True,
    )
    if method == "star_wb":
        logger.info("Using star white balance fallback (reason: %s)", reason)
        calibrated, gains, n_stars = color_calib.star_white_balance(
            rgb, n_stars=200, enable_fallback=True
        )
        return PhotometricCalibrationResult(
            rgb=calibrated,
            gains=gains,
            offsets=(0.0, 0.0, 0.0),
            n_matches=n_stars,
            n_outliers_removed=0,
            r_squared=(0.0, 0.0),
            method="star_wb",
            fallback_reason=reason,
            provenance=provenance,
        )
    else:  # gray_world
        logger.info("Using gray world fallback (reason: %s)", reason)
        gains = color_calib._gray_world_fallback(rgb)
        calibrated = rgb.astype(np.float32, copy=True)
        for c in range(3):
            calibrated[..., c] *= gains[c]
        return PhotometricCalibrationResult(
            rgb=calibrated,
            gains=gains,
            offsets=(0.0, 0.0, 0.0),
            n_matches=0,
            n_outliers_removed=0,
            r_squared=(0.0, 0.0),
            method="gray_world",
            fallback_reason=reason,
            provenance=provenance,
        )


__all__ = [
    "GaiaStar",
    "StarMatch",
    "PhotometricCalibrationResult",
    "PCCGateConfig",
    "PCCProvenance",
    "bp_rp_to_temperature",
    "temperature_to_rgb",
    "field_geometry_from_wcs",
    "query_gaia_field",
    "match_stars_to_catalog",
    "fit_photometric_model",
    "apply_photometric_calibration",
    "photometric_color_calibration",
]
