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
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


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


def query_gaia_field(
    ra_center: float,
    dec_center: float,
    radius_deg: float,
    mag_limit: float = 18.0,
    min_bp_rp: float = -0.5,
    max_bp_rp: float = 3.5,
    cache_dir: "Path | None" = None,
) -> list[GaiaStar]:
    """Query Gaia DR3 catalog for stars in a circular field.

    Args:
        ra_center: Right ascension of field center (degrees)
        dec_center: Declination of field center (degrees)
        radius_deg: Search radius (degrees)
        mag_limit: Maximum G magnitude
        min_bp_rp: Minimum BP-RP color (filter out hot/blue stars)
        max_bp_rp: Maximum BP-RP color (filter out cool/red giants)
        cache_dir: Override the Gaia cache directory (tests only)

    Returns:
        List of GaiaStar objects
    """
    try:
        from astroquery.gaia import Gaia
    except ImportError:
        logger.error("astroquery not installed. Install: pip install astroquery")
        return []

    query = f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag,
           bp_rp, parallax
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {ra_center}, {dec_center}, {radius_deg})
    ) = 1
    AND phot_g_mean_mag < {mag_limit}
    AND bp_rp BETWEEN {min_bp_rp} AND {max_bp_rp}
    AND phot_bp_mean_mag IS NOT NULL
    AND phot_rp_mean_mag IS NOT NULL
    ORDER BY phot_g_mean_mag
    """

    logger.info("Querying Gaia DR3: RA=%.4f, Dec=%.4f, radius=%.4f deg",
                ra_center, dec_center, radius_deg)

    # --- local cache: query online once per field, offline forever after ---
    # Tolerant lookup: ANY cached field whose centre is within 0.3 deg and
    # whose radius/mag-limit cover the request satisfies it (cached rows are
    # then filtered to the requested circle/magnitude).  This keeps PCC
    # offline even when the caller's centre/radius differ slightly from the
    # original query.
    if cache_dir is None:
        cache_dir = Path.home() / ".astrostack" / "gaia_cache"
    cache_dir = Path(cache_dir)
    cache_file = (
        cache_dir / f"gaia_{ra_center:.4f}_{dec_center:.4f}_"
        f"{radius_deg:.3f}_{mag_limit:.1f}.csv"
    )
    candidates_cache = sorted(cache_dir.glob("gaia_*.csv")) if cache_dir.exists() else []
    chosen = None
    if cache_file.exists():
        chosen = cache_file
    else:
        # Pick the DENSEST cached field that fully covers the request
        # (largest mag limit, then largest radius) — with several caches on
        # disk, name-order could otherwise pick a sparser one.  Coverage
        # needs true angular separation: the old planar hypot() ignored
        # cos(dec) and the RA wrap, so it both wrongly rejected valid
        # off-axis caches and accepted non-covering far-away ones.
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        want = SkyCoord(ra_center * u.deg, dec_center * u.deg)
        best = None  # (cmag, crad, path)
        for cf in candidates_cache:
            try:
                parts = cf.stem.split("_")
                cra, cdec, crad, cmag = (
                    float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                )
            except Exception:
                continue
            offset = want.separation(SkyCoord(cra * u.deg, cdec * u.deg)).deg
            if offset + radius_deg <= crad and cmag >= mag_limit:
                if best is None or (cmag, crad) > best[:2]:
                    best = (cmag, crad, cf)
        if best is not None:
            chosen = best[2]
    if chosen is not None:
        try:
            import csv as _csv

            cosr = float(np.cos(np.deg2rad(max(abs(dec_center), 1e-6))))
            stars = []
            with open(chosen, newline="", encoding="utf-8") as f:
                for row in _csv.DictReader(f):
                    sra, sdec = float(row["ra"]), float(row["dec"])
                    dra = (sra - ra_center + 180.0) % 360.0 - 180.0  # RA wrap
                    off = float(np.hypot(dra * cosr, sdec - dec_center))
                    if off > radius_deg or float(row["phot_g_mean_mag"]) >= mag_limit:
                        continue
                    stars.append(GaiaStar(
                        source_id=int(row["source_id"]),
                        ra=sra, dec=sdec,
                        phot_g_mean_mag=float(row["phot_g_mean_mag"]),
                        phot_bp_mean_mag=float(row["phot_bp_mean_mag"]),
                        phot_rp_mean_mag=float(row["phot_rp_mean_mag"]),
                        bp_rp=float(row["bp_rp"]),
                        parallax=float(row["parallax"]) if row["parallax"] else None,
                    ))
            if len(stars) >= 20:
                logger.info("Gaia cache hit: %d stars from %s", len(stars), chosen.name)
                return stars
            # Offline mode (truthy ASTROSTACK_GAIA_OFFLINE): the sparse cache is
            # the honest answer — never fall through to the network (the TAP
            # fallback would otherwise turn a deterministic offline test into
            # a rate-limit 429, i.e. order-dependent flakiness).
            from astrostack.celestial.catalog_provider import is_gaia_offline

            if is_gaia_offline():
                logger.warning(
                    "Gaia offline mode: returning the %d cached stars as-is",
                    len(stars),
                )
                return stars
            logger.warning("Gaia cache too sparse (%d) — re-querying", len(stars))
        except Exception as exc:
            logger.warning("Gaia cache unreadable (%s) — re-querying", exc)

    def _run_query(sql: str, attempts: int = 2):
        """Launch a TAP job with one retry — the Gaia server intermittently
        500s under load."""
        last: Exception = RuntimeError("unreachable")
        for i in range(attempts):
            try:
                return Gaia.launch_job_async(sql).get_results()
            except Exception as exc:
                last = exc
                logger.warning("Gaia query attempt %d failed: %s", i + 1, exc)
        raise last

    try:
        try:
            table = _run_query(query)
        except Exception as big_exc:
            # Wide+faint queries blow the TAP server up (HTTP 500).  Cover
            # the circle with a hexagonal 7-cell pattern — centre + 6 cells
            # at R/2 offset, each of radius R/2, reaching exactly R — and
            # merge; every chunk stays small enough to serve.
            logger.warning("Full-field Gaia query failed (%s) — chunking", big_exc)
            cosd = max(float(np.cos(np.deg2rad(dec_center))), 0.2)
            cells = [(ra_center, dec_center)]
            for k in range(6):
                ang = np.deg2rad(60.0 * k)
                cells.append((
                    ra_center + radius_deg / 2 * float(np.cos(ang)) / cosd,
                    dec_center + radius_deg / 2 * float(np.sin(ang)),
                ))
            merged = []
            seen_ids: set[int] = set()
            for cra, cdec in cells:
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
            star = GaiaStar(
                source_id=int(row['source_id']),
                ra=float(row['ra']),
                dec=float(row['dec']),
                phot_g_mean_mag=float(row['phot_g_mean_mag']),
                phot_bp_mean_mag=float(row['phot_bp_mean_mag']),
                phot_rp_mean_mag=float(row['phot_rp_mean_mag']),
                bp_rp=float(row['bp_rp']),
                parallax=float(row['parallax']) if row['parallax'] else None,
            )
            stars.append(star)
            rows_for_cache.append({
                "source_id": star.source_id, "ra": star.ra, "dec": star.dec,
                "phot_g_mean_mag": star.phot_g_mean_mag,
                "phot_bp_mean_mag": star.phot_bp_mean_mag,
                "phot_rp_mean_mag": star.phot_rp_mean_mag,
                "bp_rp": star.bp_rp, "parallax": star.parallax or "",
            })

        # persist for offline reuse
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            import csv as _csv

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


def photometric_color_calibration(
    rgb: np.ndarray,
    wcs,  # astropy.wcs.WCS object
    detected_stars: Optional[list[tuple[float, float]]] = None,
    gaia_mag_limit: float = 18.0,
    match_radius_arcsec: float = 3.0,
    fallback_method: str = "star_wb",  # "star_wb" or "gray_world"
) -> PhotometricCalibrationResult:
    """Full photometric color calibration using Gaia catalog.

    Workflow:
    1. Query Gaia for field stars
    2. Match detected stars to catalog
    3. Measure fluxes via aperture photometry
    4. Fit linear model
    5. Apply calibration

    Falls back to star_white_balance or gray_world if insufficient matches.

    Args:
        rgb: Input RGB image (H, W, 3)
        wcs: WCS transformation (from plate solving)
        detected_stars: Pre-detected star list (x, y). If None, auto-detect.
        gaia_mag_limit: Maximum G magnitude for catalog query
        match_radius_arcsec: Matching tolerance in arcseconds
        fallback_method: Method if Gaia fails ("star_wb" or "gray_world")

    Returns:
        PhotometricCalibrationResult with calibrated image and metadata
    """
    from astrostack import color_calib

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    # Step 1: Detect stars if not provided
    if detected_stars is None:
        logger.info("Auto-detecting stars for photometry")
        luminance = rgb[..., 1].copy()
        detected_stars = color_calib._detect_bright_stars(luminance, n_stars=200, bg_sigma=4.0)

    if len(detected_stars) < 10:
        logger.warning("Too few detected stars (%d), falling back to %s",
                      len(detected_stars), fallback_method)
        return _fallback_calibration(rgb, fallback_method)

    # Step 2: Query Gaia catalog
    try:
        # Get field center from WCS
        h, w = rgb.shape[:2]
        ra_center, dec_center = wcs.all_pix2world(w/2, h/2, 0)

        # Estimate radius (diagonal / 2)
        corner_ra, corner_dec = wcs.all_pix2world(w, h, 0)
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        center = SkyCoord(ra=ra_center*u.deg, dec=dec_center*u.deg)
        corner = SkyCoord(ra=corner_ra*u.deg, dec=corner_dec*u.deg)
        radius_deg = center.separation(corner).deg

        gaia_stars = query_gaia_field(ra_center, dec_center, radius_deg, mag_limit=gaia_mag_limit)

        if len(gaia_stars) < 10:
            logger.warning("Too few Gaia stars (%d), falling back", len(gaia_stars))
            return _fallback_calibration(rgb, fallback_method)

    except Exception as e:
        logger.error("Gaia query failed: %s, falling back", e)
        return _fallback_calibration(rgb, fallback_method)

    # Step 3: Match stars
    matches_idx = match_stars_to_catalog(detected_stars, gaia_stars, wcs, match_radius_arcsec)

    if len(matches_idx) < 10:
        logger.warning("Too few matches (%d), falling back", len(matches_idx))
        return _fallback_calibration(rgb, fallback_method)

    # Step 4: Measure fluxes (shared photometry contract, legacy geometry).
    from astrostack.photometry import PhotometryParams, measure_star_photometry

    params = PhotometryParams()  # r_ap=6, r_in=6, r_out=12
    det_indices = [det_idx for det_idx, _ in matches_idx]
    det_coords = [detected_stars[i] for i in det_indices]
    measurements = measure_star_photometry(rgb, det_coords, params=params)
    star_matches = []
    for (det_idx, gaia_idx), m in zip(matches_idx, measurements):
        if not m.usable:
            continue
        if any((not np.isfinite(f)) or f <= 0.0 for f in m.flux):
            continue
        star_matches.append(StarMatch(
            x=m.x, y=m.y,
            gaia=gaia_stars[gaia_idx],
            measured_flux=tuple(float(f) for f in m.flux),
        ))

    if len(star_matches) < 10:
        logger.warning("Too few photometric matches (%d), falling back", len(star_matches))
        return _fallback_calibration(rgb, fallback_method)

    # Step 5: Fit model
    gains, offsets, n_outliers, r_squared = fit_photometric_model(star_matches)

    logger.info("Photometric fit: %d stars, %d outliers, R²=(%.3f, %.3f)",
               len(star_matches), n_outliers, r_squared[0], r_squared[1])
    logger.info("Gains: R=%.3f, G=%.3f, B=%.3f", gains[0], gains[1], gains[2])

    # Step 6: Apply calibration
    calibrated = apply_photometric_calibration(rgb, gains, offsets)

    return PhotometricCalibrationResult(
        rgb=calibrated,
        gains=gains,
        offsets=offsets,
        n_matches=len(star_matches),
        n_outliers_removed=n_outliers,
        r_squared=r_squared,
        method="photometric_gaia"
    )


def _fallback_calibration(rgb: np.ndarray, method: str) -> PhotometricCalibrationResult:
    """Fallback to non-photometric calibration."""
    from astrostack import color_calib

    if method == "star_wb":
        logger.info("Using star white balance fallback")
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
            method="star_wb"
        )
    else:  # gray_world
        logger.info("Using gray world fallback")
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
            method="gray_world"
        )


__all__ = [
    "GaiaStar",
    "StarMatch",
    "PhotometricCalibrationResult",
    "bp_rp_to_temperature",
    "temperature_to_rgb",
    "query_gaia_field",
    "match_stars_to_catalog",
    "fit_photometric_model",
    "apply_photometric_calibration",
    "photometric_color_calibration",
]
