"""Auto-PCC — the autopilot's photometric calibration policy (card 65, AP-5).

One entry point decides between **PCC v2** (forced-PSF photometry × XP
spectra, :mod:`astrostack.celestial.calib.pcc_v2`) and **PCC v1**
(detection × Gaia match, :func:`astrostack.photometric_calib.photometric_color_calibration`)
from two measured gates — and records the decision.  *Policy, not a
selector*: there is no user knob here by design (roadmap AP-5 "không thêm
selector").

The policy (roadmap AP-5, verbatim)::

    v2  when  star_integrity.ok  AND  assess_catalog_readiness == "ok"
    v1  otherwise

Gate evidence and why each is the right gate:

1. ``star_integrity.measure_star_integrity`` — the master must HAVE stellar
   signal (card 47 signature: ``peak/sky >= 2.0``; the two measured clusters
   are 1.14–1.75 for collapsed stacks vs 10.5–17.8 for healthy ones).  A
   master without stars cannot be calibrated by EITHER engine; v2 refuses
   such input outright (``no_stellar_signal``) and v1 would confidently fit
   noise.
2. ``catalog_provider.assess_catalog_readiness`` — the field must be covered
   by LOCAL catalog data (offline preflight, never networked).  v2 reads the
   Siril XP pack, v1 reads the Gaia provider; readiness failing means the
   photometric databases cannot answer for this field at all.

Every outcome that is not a clean v2 carries a ``PCCFALLBACK=<reason>``
stamp (policy reason, inner-engine reason, or both — the inner reason is
more specific and is kept, never replaced).  The white reference is chosen
*automatically* — the module default in :class:`PCCv2Params` (``teff:6500``,
card 44 §3) — and recorded (``provenance.white_ref`` / ``PCCWHITE``), so
the choice is auditable without becoming a selector.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutoPCCDecision:
    """Pure policy output — which engine, and the ``PCCFALLBACK`` reason."""

    engine: str  # "spcc_v2" | "photometric_spcc_v1"
    reason: str | None  # None = clean v2


def decide_auto_pcc(
    *,
    integrity_ok: bool,
    integrity_detail: str,
    readiness: str,
    readiness_detail: str,
) -> AutoPCCDecision:
    """The AP-5 policy as a pure function (no pixels, no I/O, fully pinned).

    ``readiness`` is ``CatalogPreflight.readiness`` (``"ok"`` / ``"uncovered"``
    / ``"insufficient_stars"``); anything else than ``"ok"`` degrades to v1
    with a ``catalog_<readiness>`` reason, so a new preflight label can never
    pass this gate by accident.
    """
    if not integrity_ok:
        return AutoPCCDecision(
            "photometric_spcc_v1", f"no_stellar_signal ({integrity_detail})"
        )
    if readiness != "ok":
        return AutoPCCDecision(
            "photometric_spcc_v1", f"catalog_{readiness} ({readiness_detail})"
        )
    return AutoPCCDecision("spcc_v2", None)


def _field_readiness(wcs, shape, mag_limit: float, provider, min_catalog_stars: int):
    """Offline catalog readiness for the field the WCS describes.

    Returns ``(readiness_label, detail)``; a WCS/cone problem is labelled
    ``"wcs_unusable"`` (a gate failure, not a crash) — the policy then picks
    v1, whose own labelled fallback chain decides what the image gets.
    """
    if wcs is None:
        return "wcs_unusable", "no WCS: sky cone cannot be derived"
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        ra = float(wcs.wcs.crval[0])
        dec = float(wcs.wcs.crval[1])
        scale = float(np.max(proj_plane_pixel_scales(wcs)))  # deg / px
        radius = 0.5 * scale * float(max(shape[:2]))
        if provider is None:
            from astrostack.celestial.catalog_provider import GaiaCatalogProvider

            provider = GaiaCatalogProvider(allow_network=False)
        from astrostack.celestial.catalog_provider import assess_catalog_readiness

        pre = assess_catalog_readiness(
            provider, ra, dec, radius, mag_limit=mag_limit,
            min_stars=int(min_catalog_stars),
        )
        return str(pre.readiness), str(pre.detail)
    except Exception as exc:  # labelled gate failure, never a silent pass
        logger.warning("Auto-PCC readiness probe failed (%s)", exc)
        return "wcs_unusable", f"readiness probe failed: {exc}"


def auto_pcc(
    rgb: np.ndarray,
    wcs,
    *,
    params=None,
    sensor_profile: str | None = None,
    filter_curves=None,
    xp_pack_dir: str | Path = "data/catalogs/siril",
    fallback_method: str = "star_wb",
    provider=None,
    min_catalog_stars: int = 20,
    min_peak_sky_ratio: float = 2.0,
    header=None,
    detected_radec: tuple[np.ndarray, np.ndarray] | None = None,
    catalog_radec: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Run the AP-5 policy (+ AP-32 Decoy-Poisson & focal-length gate) and return
    a :class:`PhotometricCalibrationResult`.

    The returned result's ``fallback_reason`` (and its
    ``provenance.fallback_reason``) is the ``PCCFALLBACK`` stamp: ``None``
    only for a clean v2.  Channels-last ``(H, W, 3)`` linear input, same as
    the two engines.
    """
    from astrostack.photometric_calib import (
        _fallback_calibration,
        photometric_color_calibration,
    )
    from astrostack.celestial.calib.star_integrity import measure_star_integrity
    from astrostack.celestial.wcs_check import (
        check_focal_length_consistency,
        decoy_poisson_wcs_check,
    )

    if params is None:
        from astrostack.celestial.calib.pcc_v2 import PCCv2Params

        params = PCCv2Params()

    rgb3 = np.asarray(rgb, dtype=np.float32)
    fl_note: str | None = None
    if wcs is not None and header is not None:
        fl_chk = check_focal_length_consistency(wcs, header)
        if not fl_chk["ok"]:
            fl_note = f"FLMISMATCH ({fl_chk['detail']})"
            logger.warning("Auto-PCC optical gate: %s", fl_note)

    decoy_reason: str | None = None
    if wcs is not None and detected_radec is not None and catalog_radec is not None:
        chk = decoy_poisson_wcs_check(
            detected_radec[0],
            detected_radec[1],
            catalog_radec[0],
            catalog_radec[1],
        )
        if chk["verdict"] == "bad":
            decoy_reason = (
                f"wcs_decoy_rejected (matched={chk['matched']}, "
                f"chance={chk['chance']:.2f}, p={chk['p']:.3g})"
            )
            logger.warning("Auto-PCC Decoy-Poisson gate rejected WCS: %s", decoy_reason)

    integrity = measure_star_integrity(
        rgb3, min_peak_sky_ratio=float(min_peak_sky_ratio)
    )
    readiness, readiness_detail = _field_readiness(
        wcs, rgb3.shape, float(params.mag_limit), provider, min_catalog_stars
    )
    if decoy_reason is not None:
        decision = AutoPCCDecision("photometric_spcc_v1", decoy_reason)
    else:
        decision = decide_auto_pcc(
            integrity_ok=bool(integrity.ok),
            integrity_detail=str(integrity),
            readiness=readiness,
            readiness_detail=readiness_detail,
        )
    logger.info(
        "Auto-PCC: engine=%s reason=%s white_ref=%s",
        decision.engine, decision.reason, params.white_ref,
    )

    if decision.engine == "spcc_v2":
        from astrostack.celestial.calib.pcc_v2 import photometric_color_calibration_v2

        res = photometric_color_calibration_v2(
            rgb3, wcs, fallback_method=fallback_method, params=params,
            sensor_profile=sensor_profile, filter_curves=filter_curves,
            xp_pack_dir=xp_pack_dir,
        )
    elif wcs is None or decoy_reason is not None:
        res = _fallback_calibration(
            rgb3, fallback_method,
            reason=f"{decision.reason}: WCS refused; degraded to {fallback_method}",
        )
    else:
        res = photometric_color_calibration(
            rgb3, wcs, fallback_method=fallback_method
        )

    # Stamp: policy reason (why not v2) + optical FLMISMATCH + inner reason,
    # inner kept, never replaced.  `None` only when all are empty (= clean v2).
    inner = res.fallback_reason
    parts = []
    if decision.reason and not (inner and str(inner).startswith(str(decision.reason))):
        parts.append(decision.reason)
    if fl_note:
        parts.append(fl_note)
    if inner:
        parts.append(inner)
    final = "; ".join(parts) or None
    if final != inner:
        prov = res.provenance
        if prov is not None and getattr(prov, "fallback_reason", None) != final:
            if dataclasses.is_dataclass(prov):
                prov = dataclasses.replace(prov, fallback_reason=final)
            else:
                setattr(prov, "fallback_reason", final)
        if dataclasses.is_dataclass(res):
            res = dataclasses.replace(res, fallback_reason=final, provenance=prov)
        else:
            setattr(res, "fallback_reason", final)
            setattr(res, "provenance", prov)
    return res


__all__ = ["AutoPCCDecision", "auto_pcc", "decide_auto_pcc"]
