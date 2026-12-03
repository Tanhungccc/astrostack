"""PCC v2 engine — XP spectra × instrument response (card 44).

Reimplements Siril 1.4.5's SPCC white-balance physics from source spec
(``src/algos/photometric_cc.c:372-665``, read 2026-11-15 — clean-room
reimplementation, no GPL code copied) on top of OUR offline L1x packs:

1. per-star expected colour from xp_sampled spectra × response
   (:func:`astrostack.celestial.calib.synphot.expected_channel_ratios`),
2. forced PSF photometry at catalog positions
   (:func:`...calib.psf_photometry.forced_psf_photometry`) — measured
   2026-11-15: aperture+annulus collapses on bright-background nebula
   fields (NGC 7293 scatter ≈ 46 ratio units; card 43 §12),
3. repeated-median linear fit ``image_ratio = a + b·catalog_ratio``
   (same estimator as v1, Siril photometric_cc.c:552),
4. white reference: ``K = 1/(a + b·wref)`` per channel, max-normalised
   (Siril :583); default Teff 6500 K blackbody, user-selectable,
5. **uncertainty per gain** (new vs Siril, card 44 §2.8): delta-method
   from the robust residual scatter at the evaluation point —
   ``σ_K ≈ K² · 1.2533·σ_robust/√n`` (1.2533 = SE of a median).

Gates live in :func:`photometric_color_calibration_v2` (labelled
fallback, no-silent doctrine).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from astrostack.celestial.calib import psf_photometry, star_integrity, synphot
from astrostack.celestial.catalogs.siril_pack import SirilXpPackCollection

logger = logging.getLogger(__name__)


class PCCv2Error(RuntimeError):
    """Typed failure of the v2 engine (no-silent-fallback doctrine)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"pcc v2 failed [{reason}]: {message}")
        self.reason = reason


@dataclass(frozen=True)
class PCCv2Params:
    """Gates + knobs, all with measured sources (card 44 §4)."""

    mag_limit: float = 14.0  # card 43 §8 verified config
    min_phot_stars: int = 20  # Siril warns < 20, errors < 5 (photometric_cc.c:660)
    warn_scatter_dex: float = 0.15  # measured M45 R/G 0.155 dex → warn band
    fail_scatter_dex: float = 0.35  # NGC 7293-class collapse is ≥ 1 dex
    gain_bounds: tuple[float, float] = (0.5, 2.0)  # card 40, unchanged
    white_ref: str = "teff:6500"  # card 44 §3 default
    # Input-integrity gate (card 47 §3.4): masters whose registration collapsed to
    # zero shift keep a clean sky but lose ~95% of their stellar flux (measured
    # peak/sky 1.14–1.75 vs 10.5–17.8 for healthy stacks of the same sessions).
    # Calibrating one produces confident, meaningless gains, so refuse the input.
    min_peak_sky_ratio: float = 2.0  # midpoint of the two measured clusters
    require_stellar_signal: bool = True  # False = diagnostics on a known-bad master
    psf_params: psf_photometry.PSFPhotParams = field(
        default_factory=psf_photometry.PSFPhotParams
    )


@dataclass
class PCCv2Result:
    """Raw engine output before gate/fallback mapping."""

    gains: tuple[float, float, float]  # max-normalised (R, G, B)
    sigma_gains: tuple[float, float, float]
    n_catalog: int
    n_phot: int
    n_good: int
    fit_rg: tuple[float, float]
    fit_bg: tuple[float, float]
    scatter_dex: tuple[float, float]  # robust log10 scatter (R/G, B/G)
    flags_rejected: dict[str, int]
    whiteref_rg_bg: tuple[float, float]
    sensor_profile: str
    white_ref: str
    catalog_source: str = "siril_xp_pack"


def _robust_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Repeated-median linear fit + robust residual stats (Siril contract).

    The fit itself is LINEAR — ``image_ratio = a + b·catalog_ratio`` —
    because the K evaluation ``K = 1/(a + b·wref)`` plugs the white
    reference's linear ratio in (Siril photometric_cc.c:552,583; a log
    fit broke this — measured 2026-11-15: K_B collapsed to 0.07-0.10 on
    all masters).  Scatter is reported in dex (robust log10 residual
    scale) so gates are comparable across channels.
    """
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = np.asarray(x[ok], float), np.asarray(y[ok], float)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), float("inf"), 0.0, float(n)
    slopes = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (y[m] - y[i]) / (x[m] - x[i])
        s = s[np.isfinite(s)]
        slopes[i] = np.median(s) if len(s) else np.nan
    b = float(np.median(slopes[np.isfinite(slopes)]))
    a = float(np.median(y - b * x))
    resid = y - (a + b * x)
    q1, q3 = np.percentile(resid, [25.0, 75.0])
    sigma_rob = float((q3 - q1) / 1.349)
    log_resid = np.log10(np.clip(y, 1e-12, None)) - np.log10(
        np.clip(a + b * x, 1e-12, None)
    )
    lq1, lq3 = np.percentile(log_resid, [25.0, 75.0])
    dex = float((lq3 - lq1) / 1.349)
    return a, b, sigma_rob, dex, float(n)


def compute_pcc_v2(
    rgb: np.ndarray,
    wcs,
    *,
    params: PCCv2Params | None = None,
    sensor_profile: str | None = None,
    filter_curves: list[synphot.ResponseCurve] | None = None,
    xp_pack_dir: str | Path = "data/catalogs/siril",
) -> PCCv2Result:
    """Run the v2 engine on a linear (H, W, 3) image with a solved WCS.

    Args:
        rgb: linear image, channels-last.
        wcs: solved WCS (celestial).
        params: gates/knobs.
        sensor_profile: short name of a user-installed profile
            (``data/calib/sensor_profiles/<name>.json``).  ``None`` uses
            the bundled generic OSC curve (model, not measured —
            provenance says so).
        filter_curves: extra transmission curves multiplied in (loaded
            with the profile when present).
        xp_pack_dir: Siril L1x chunk directory.

    Returns:
        PCCv2Result.

    Raises:
        PCCv2Error: typed failures (no stellar signal in the master; L1x pack
            absent/empty for the field).
    """
    p = params or PCCv2Params()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    if p.require_stellar_signal:
        integrity = star_integrity.measure_star_integrity(
            rgb, min_peak_sky_ratio=p.min_peak_sky_ratio
        )
        if not integrity.ok:
            raise PCCv2Error(
                "no_stellar_signal",
                f"{integrity} — the master has no intact stellar PSF (registration or "
                "combine destroyed the stars, card 47 §3.4). Re-stack with "
                "--register-grbg --registration-model star and verify with "
                "scripts/probe_psf_chromatic_20261116.py --frames <raw glob>; "
                "params.require_stellar_signal=False bypasses this gate for diagnostics.",
            )
        logger.info("PCC v2 input: %s", integrity)

    from astrostack.photometric_calib import field_geometry_from_wcs

    ra0, dec0, radius = field_geometry_from_wcs(wcs, rgb.shape[:2])
    radius = float(radius) * 1.05

    col = SirilXpPackCollection(xp_pack_dir)
    d = col.cone_search_decoded(ra0, dec0, radius, mag_limit=p.mag_limit)
    if d is None or int(d["ra"].size) == 0:
        raise PCCv2Error(
            "l1x_unavailable",
            f"no xp_sampled pack coverage at ({ra0:.3f}, {dec0:.3f}) r={radius:.2f}°",
        )

    # responses on the xp grid
    grid = synphot.XP_GRID_NM
    if sensor_profile is None:
        sensor_profile = "generic_osc_uvir"
    sensor, filt = synphot.load_sensor_profile(sensor_profile)
    extra = list(filt) if (filt and filter_curves is None) else list(filter_curves or [])
    responses = {
        ch: curve.on(grid).copy() for ch, curve in sensor.items()
    }
    for fcurve in extra:
        mult = fcurve.on(grid)
        for ch in responses:
            responses[ch] *= mult

    crg, cbg = synphot.expected_channel_ratios(
        np.clip(np.asarray(d["xp_flux"], float), 0.0, None), grid, responses
    )
    white_spec = synphot.white_reference_spectrum(p.white_ref, grid)
    wrg, wbg = synphot.white_reference_ratios(white_spec, responses, grid)

    # forced photometry at projected catalog positions; σ is estimated
    # per image from the brightest positions (fixed 1.6 px starved the 4K
    # masters — measured 2026-11-15: NGC 7293 recovered 2/900 stars).
    px, py = wcs.all_world2pix(d["ra"], d["dec"], 0)
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    sigma_px = psf_photometry.estimate_psf_sigma(rgb, px, py, params=p.psf_params)
    psf_params = psf_photometry.PSFPhotParams(
        half_box=p.psf_params.half_box,
        psf_sigma_px=sigma_px,
        fit_radius_sigma=p.psf_params.fit_radius_sigma,
        max_shift_px=p.psf_params.max_shift_px,
        clip_sigma=p.psf_params.clip_sigma,
        min_amplitude_snr=p.psf_params.min_amplitude_snr,
    )
    phot = psf_photometry.forced_aperture_plane_photometry(rgb, px, py, psf_params)
    fluxes, flags = phot.fluxes, phot.flags
    flags_rejected: dict[str, int] = {}
    for fl in flags:
        for f in fl:
            flags_rejected[f] = flags_rejected.get(f, 0) + 1

    good = np.isfinite(fluxes).all(axis=1) & (fluxes[:, 1] > 0)
    irg = fluxes[:, 0] / fluxes[:, 1]
    ibg = fluxes[:, 2] / fluxes[:, 1]
    ok = good & (crg > 0) & (cbg > 0)
    n_phot = int(np.isfinite(fluxes).all(axis=1).sum())
    n_good_pre = int(ok.sum())

    a_r, b_r, s_r, dex_r, _ = _robust_fit(crg[ok], irg[ok])
    a_b, b_b, s_b, dex_b, _ = _robust_fit(cbg[ok], ibg[ok])

    kr, kg, kb = 1.0 / (a_r + b_r * wrg), 1.0, 1.0 / (a_b + b_b * wbg)
    mx = max(kr, kg, kb)
    gains = (kr / mx, kg / mx, kb / mx)
    # delta-method SE at the white point (median estimator, card 44 §2.8):
    # σ_K = K² · 1.2533·σ_rob/√n  (K = 1/L ⇒ dK/dL = −K²), linear space.
    n_eff = max(int(ok.sum()), 1)
    s_kr = kr * kr * 1.2533 * s_r / np.sqrt(n_eff)
    s_kb = kb * kb * 1.2533 * s_b / np.sqrt(n_eff)
    # rescale σ into the max-normalised frame (linear rescale by mx)
    sig = (float(s_kr / mx), 0.0, float(s_kb / mx))
    dex_out = (dex_r, dex_b)

    return PCCv2Result(
        gains=gains,
        sigma_gains=sig,
        n_catalog=int(d["ra"].size),
        n_phot=n_phot,
        n_good=n_good_pre,
        fit_rg=(a_r, b_r),
        fit_bg=(a_b, b_b),
        scatter_dex=dex_out,
        flags_rejected=flags_rejected,
        whiteref_rg_bg=(wrg, wbg),
        sensor_profile=sensor_profile,
        white_ref=p.white_ref,
    )


def photometric_color_calibration_v2(
    rgb: np.ndarray,
    wcs,
    fallback_method: str = "star_wb",
    *,
    params: PCCv2Params | None = None,
    sensor_profile: str | None = None,
    filter_curves: list[synphot.ResponseCurve] | None = None,
    xp_pack_dir: str | Path = "data/catalogs/siril",
):
    """Gated v2 → :class:`PhotometricCalibrationResult` (labelled fallback).

    Same contract as ``photometric_color_calibration`` (v1): returns the
    calibrated image with provenance; every downgrade is labeled via
    ``fallback_reason``; ``fallback_method="none"`` raises StackError.
    """
    # late import: photometric_calib owns the shared result/provenance types
    from astrostack.photometric_calib import (
        PCCProvenance,
        PhotometricCalibrationResult,
        _fallback_calibration,
    )

    try:
        res = compute_pcc_v2(
            rgb, wcs, params=params, sensor_profile=sensor_profile,
            filter_curves=filter_curves, xp_pack_dir=xp_pack_dir,
        )
    except PCCv2Error as e:
        logger.warning("PCC v2: %s", e)
        return _fallback_calibration(
            rgb, fallback_method, reason=f"{e.reason} ({e})", n_catalog=0,
            catalog_source="siril_xp_pack",
        )
    par = params or PCCv2Params()

    def _fail(reason: str):
        logger.warning("PCC v2 gate failed: %s — falling back to %s", reason, fallback_method)
        return _fallback_calibration(
            rgb, fallback_method, reason=reason, n_catalog=res.n_catalog,
            catalog_source=res.catalog_source, n_pairs=res.n_phot,
            n_usable=res.n_good, flags_rejected=res.flags_rejected,
            gains=tuple(float(g) for g in res.gains),
        )

    if res.n_good < par.min_phot_stars:
        return _fail(f"too_few_phot_stars ({res.n_good} < {par.min_phot_stars})")
    sc = max(res.scatter_dex)
    if sc > par.fail_scatter_dex:
        return _fail(
            f"fit_scatter_too_high ({res.scatter_dex[0]:.3f}, {res.scatter_dex[1]:.3f} dex "
            f"> {par.fail_scatter_dex} — bright-background field, PSF fit unreliable)"
        )
    lo, hi = par.gain_bounds
    if not all(lo <= float(g) <= hi for g in res.gains):
        return _fail(
            f"gain_outside_sanity_bounds {tuple(round(float(g), 3) for g in res.gains)} "
            f"not within [{lo}, {hi}]"
        )
    g_ref = max(float(res.gains[1]), 1e-12)
    kr_g = float(res.gains[0]) / g_ref
    kb_g = float(res.gains[2]) / g_ref
    sr_g = float(res.sigma_gains[0]) / g_ref
    sb_g = float(res.sigma_gains[2]) / g_ref
    if (
        abs(kr_g - 1.0) < 2.0 * max(sr_g, 1e-12)
        and abs(kb_g - 1.0) < 2.0 * max(sb_g, 1e-12)
    ):
        return _fail(
            f"gain_not_significant (R/G {kr_g:.3f} ± {sr_g:.3f}, "
            f"B/G {kb_g:.3f} ± {sb_g:.3f} — |K−1| < 2σ; "
            "the field needs no photometric correction beyond noise)"
        )
    if sc > par.warn_scatter_dex:
        logger.warning(
            "PCC v2 fit scatter (%.3f, %.3f dex) > %.2f — gains may be imprecise "
            "(warning only; see provenance.scatter_dex)",
            res.scatter_dex[0], res.scatter_dex[1], par.warn_scatter_dex,
        )

    calibrated = rgb.astype(np.float32, copy=True)
    for c in range(3):
        calibrated[..., c] *= res.gains[c]

    provenance = PCCProvenance(
        catalog_source=res.catalog_source,
        n_detected=0,  # v2 is detection-free (forced photometry)
        n_catalog=res.n_catalog,
        n_pairs=res.n_phot,
        n_usable=res.n_good,
        flags_rejected=tuple(sorted(res.flags_rejected.items())),
        outlier_ratio=None,
        r_squared=(0.0, 0.0),
        gains=tuple(float(g) for g in res.gains),
        fallback_reason=None,
        linear_input=True,
        engine="spcc_v2",
        scatter_dex=tuple(float(v) for v in res.scatter_dex),
        sigma_gains=tuple(float(s) for s in res.sigma_gains),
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
        method="photometric_spcc_v2",
        provenance=provenance,
    )


__all__ = [
    "PCCv2Error",
    "PCCv2Params",
    "PCCv2Result",
    "compute_pcc_v2",
    "photometric_color_calibration_v2",
]
