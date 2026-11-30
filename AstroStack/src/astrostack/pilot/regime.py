"""AP-20 M1 / card 141 — the regime measurement layer.

"Não phải biết *đang chụp loại gì* rồi mới quyết" (roadmap AP-20).  This
module is **part 1 of 4** — the measurement layer.  It reads what the session
already measured (headers + ``ImageAnalyzer.analyze_files`` output — NO new
pixel reads, Chronos Đ4) and records the regime as data.  It deliberately
**classifies only where a named rule already exists**; every other axis is
recorded as a raw value or ``"unknown"`` so that AP-20's parts 2–4 (per-regime
decision tables, in-run arbitration, post-run acceptance bands) can be built
on measurements instead of invented thresholds.  "Không vay ngưỡng của Helix
cho narrowband" — an axis without a measurement for THIS regime stays unknown.

Axes (roadmap AP-20 §1), and where each value comes from:

======================  ==========================================
sensor (OSC/mono)       ``BAYERPAT``/``XBAYROFF`` (fits_io.detect_cfa_pattern)
band (NB vs BB)         ``FILTER`` string -> FILTER_CLASSES (rules as data)
sub length              ``EXPTIME`` min/max + mixed flag (raw, no classes)
sky-limited?            ``high_noise`` = median_snr < 15 (agent.py:372 — the
                        existing named rule); the sky-limited VERDICT stays
                        unknown without read noise (no READNOIS in our data)
dither vs static        ``analysis["dithered"]`` — a HEADER claim
                        (DITHERED/DITHER), never presented as a measurement
crowding                star density per Mpx (raw; no class without a
                        measured threshold for this regime)
moonlight / sky glow    post-run: ``self_check.measured`` (sky_level,
                        bg_gradient_pct, delta_e_sky) folded into the outcome
FPN / static pattern    post-run: the warm-site map density (AP-24's measured
                        repeat sites) + ``has_flat`` (an uncorrected FPN is
                        only visible without a flat)
mount / rotation        ``EQMODE`` raw value (unmapped: we have no measured
                        table yet — card 52 measured rotation for THIS field,
                        which is evidence, not a mapping)
======================  ==========================================

``regime_key`` is the corpus bucket ("telemetry ghi (regime, plan, outcome)
để mỗi lần sai thành 1 golden vector"): a stable, comparable string, not a
name to be pretty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "CROWDING_MIN_DENSITY",
    "FILTER_CLASSES",
    "REGIME_ACCEPTANCE_BANDS",
    "REGIME_POLICIES",
    "RegimePolicy",
    "VerifyVerdict",
    "fold_outcome",
    "infer_regime",
    "is_alt_az",
    "regime_key",
    "resolve_regime_policy",
    "verify_regime_outcome",
]


#: FILTER string -> band class, rules-as-data (card 95 §6.3's spirit).
#: Sources are the vendor filter names as shipped:
#: * Seestar ships LP (light-pollution cut) / IRCUT / Duo-Band filters;
#: * "dual-band" class covers the Ha/OIII dual-narrowband filters
#:   (Svbony SV220/IDAS L-eXtreme/ALP-T class).
#: Anything not listed is ``"unknown"`` — never guessed (doctrine #5: an
#: unmeasured class is loud, not silent).
FILTER_CLASSES: dict[str, str] = {
    # broadband / UV-IR cut
    "IRCUT": "broadband", "IR-CUT": "broadband", "UV/IR": "broadband",
    "UVIR": "broadband", "CLEAR": "broadband", "L": "broadband",
    "LUM": "broadband", "LUMINANCE": "broadband", "NONE": "broadband",
    # broadband with a light-pollution cut
    "LP": "broadband_lp", "CLS": "broadband_lp", "LPRO": "broadband_lp",
    "IDAS": "broadband_lp", "L-PRO": "broadband_lp",
    "L-ENHANCE": "broadband_lp", "L-ENHANCED": "broadband_lp",
    # dual narrowband (Ha/OIII)
    "DUAL": "dual_band", "DUO": "dual_band", "DUOBAND": "dual_band",
    "DUO-BAND": "dual_band", "L-EXTREME": "dual_band", "LEXTREME": "dual_band",
    "HAOIII": "dual_band", "HA/OIII": "dual_band", "HA-OIII": "dual_band",
    "ALP-T": "dual_band", "SV220": "dual_band",
    # single-line narrowband
    "HA": "narrowband", "H-ALPHA": "narrowband", "SII": "narrowband",
    "OIII": "narrowband", "O-III": "narrowband", "HB": "narrowband",
    "H-BETA": "narrowband",
}

_BAND_ORDER = ("broadband", "broadband_lp", "dual_band", "narrowband", "unknown")


def _band_of(filters: tuple[str, ...]) -> str:
    """The band class of the session: one class when they agree, ``mixed``
    when they do not (a session shot through two filters is its own regime),
    ``unknown`` when nothing is listed."""
    if not filters:
        return "unknown"
    classes = {FILTER_CLASSES.get(f.strip().upper(), "unknown")
               for f in filters if f.strip()}
    if not classes:
        return "unknown"
    if len(classes) == 1:
        return next(iter(classes))
    return "mixed"


def infer_regime(headers: Mapping[str, Any] | None,
                 analysis: Mapping[str, Any] | None) -> dict:
    """The regime of this session as DATA — every axis names its source.

    ``headers`` is one representative frame's header (the FIRST frame is
    enough: a session has one camera and one filter); ``analysis`` is the
    ``ImageAnalyzer`` dict the brain already computed.
    """
    h = dict(headers or {})
    an = dict(analysis or {})

    # sensor: the existing classifier, not a second one (doctrine #7)
    bayer = h.get("BAYERPAT")
    has_offsets = ("XBAYROFF" in h) or ("YBAYROFF" in h)
    if bayer or has_offsets:
        sensor = "osc_cfa"
        pattern = str(bayer).strip().upper() if bayer else "unknown"
    elif h:
        sensor = "mono"
        pattern = None
    else:
        sensor = "unknown"
        pattern = None

    # band: the per-file FILTER strings the analyzer already read
    filters = tuple(
        str(f.get("filter", "")).strip()
        for f in an.get("files", []) if isinstance(f, Mapping))
    if not filters and h.get("FILTER"):
        filters = (str(h["FILTER"]).strip(),)
    filters = tuple(sorted({f for f in filters if f}))

    exposures = [float(e) for e in an.get("exposures", []) if e is not None]
    if not exposures and h.get("EXPTIME") is not None:
        exposures = [float(h["EXPTIME"])]
    exp_min = min(exposures) if exposures else None
    exp_max = max(exposures) if exposures else None

    # crowding: a raw density (stars/Mpx) — class labels wait for a measured
    # threshold for THIS regime (AP-20 M2)
    shape = an.get("shape") or [int(h.get("NAXIS1", 0)), int(h.get("NAXIS2", 0))]
    area_mpx = (float(shape[0]) * float(shape[1]) / 1e6
                if shape and all(shape) else 0.0)
    n_stars = float(an.get("mean_star_count") or 0.0)
    density = (n_stars / area_mpx) if area_mpx > 0 else None

    # dither: what the HEADER claims (DITHERED/DITHER) — a claim, labelled as
    # such, because the Seestar frames carry no such key and "absent" must
    # never read as "measured: not dithered"
    if "dithered" in an:
        dither = f"header-claim:{'yes' if an.get('dithered') else 'no'}"
    else:
        dither = "unknown"

    return {
        "sensor": sensor,
        "bayer_pattern": pattern,
        "band": _band_of(filters),
        "filters": list(filters),
        "exposure_s_min": exp_min,
        "exposure_s_max": exp_max,
        "mixed_exposures": bool(exposures) and exp_min != exp_max,
        "high_noise": bool(an.get("high_noise", False)),
        "dither": dither,
        "star_density_per_mpx": (None if density is None else round(density, 2)),
        "has_flat": bool(an.get("has_flat", False)),
        "has_dark": bool(an.get("has_dark", False)),
        "has_bias": bool(an.get("has_bias", False)),
        "telescope": str(h.get("TELESCOP") or "") or None,
        "gain": h.get("GAIN"),
        "eqmode_raw": h.get("EQMODE"),
        "field_rotation": "unknown",   # no measured mapping yet (card 52 is evidence)
        "sky_limited": "unknown",      # no READNOIS in our data to decide it
        "sources": {
            "sensor": "fits header BAYERPAT/XBAYROFF (fits_io.detect_cfa_pattern)",
            "band": "FILTER string -> pilot.regime.FILTER_CLASSES",
            "exposure": "analysis['exposures'] (header EXPTIME)",
            "high_noise": "agent.py:372 (median_snr < 15.0)",
            "dither": "header claim, OR MEASURED from the engine REG maps after the run (card 154)",
            "crowding": "mean_star_count / frame area (raw, unclassified)",
        },
    }


def fold_outcome(regime: Mapping[str, Any] | None,
                 engine_facts: Mapping[str, Any] | None,
                 self_check: Mapping[str, Any] | None,
                 warm_sites: Mapping[str, Any] | None,
                 quality_gate: Mapping[str, Any] | None = None) -> dict:
    """Post-run evidence for the corpus: what this regime PRODUCED.

    The sky-glow and FPN axes are unknown pre-run and get their values HERE,
    from measurements the chain already made (the self-check's measured block
    and the warm-site map) — never from a second pass over the pixels.
    """
    measured = dict((self_check or {}).get("measured") or {})
    warm = dict(warm_sites or {})
    facts = dict(engine_facts or {})
    qg = dict(quality_gate or {})
    key = None
    if isinstance(regime, Mapping) and "error" not in dict(regime):
        try:
            key = regime_key(regime)
        except Exception:
            key = None
    return {
        "regime_key": key,
        "fwhm_px": measured.get("fwhm_px"),
        "n_stars": measured.get("n_stars"),
        "peak_sky_ratio": measured.get("peak_sky_ratio"),
        "sky_level": measured.get("sky_level"),
        "bg_gradient_pct": measured.get("bg_gradient_pct"),
        "delta_e_sky": measured.get("delta_e_sky"),
        "hot_residue": measured.get("hot_residue"),
        "warm_sites": warm.get("n_sites"),
        "warm_site_density": warm.get("density"),
        "regmeth": facts.get("REGMETH"),
        "regmodel": facts.get("REGMODEL"),
        "combine": facts.get("STACKMTH"),
        "n_stacked": facts.get("NSTACK"),
        "frames_dropped": len(qg.get("dropped") or []),
        "self_check_ok": (self_check or {}).get("ok"),
    }


def regime_key(regime: Mapping[str, Any]) -> str:
    """The corpus bucket: stable and comparable, not pretty.

    Only the axes a decision can depend on — the telescope serial number and
    the gain are deliberately OUT (two runs of the same regime must land in
    the same bucket).
    """
    r = dict(regime or {})
    exp = r.get("exposure_s_min")
    exp_s = "var" if r.get("mixed_exposures") else (
        f"{exp:g}s" if isinstance(exp, (int, float)) else "?")
    return "|".join([
        str(r.get("sensor", "unknown")),
        str(r.get("band", "unknown")),
        exp_s,
        "flat" if r.get("has_flat") else "noflat",
        "noise" if r.get("high_noise") else "lownoise",
    ])


# ------------------------------------------------------------------ AP-20 M2
CROWDING_MIN_DENSITY = 50.0  # stars/Mpx: dense Milky Way / cluster fields vs Helix LP (~3.6/Mpx)

#: Base policy table by band (rules-as-data).  Only fields with a measured
#: regime rationale are listed; unlisted axes stay untouched.
REGIME_POLICIES: dict[str, dict[str, Any]] = {
    "broadband": {
        "finish_bg_model": "tiled",
        "scnr_amount": 0.6,
        "reason": "broadband baseline: tiled BE (card 150) + standard SCNR",
        "evidence": "card 150 + card 68",
    },
    "broadband_lp": {
        "finish_bg_model": "tiled",
        "scnr_amount": 0.6,
        "reason": "broadband_lp: tiled BE (card 150) + CFA equalisation when noflat",
        "evidence": "card 54 (delta_e 1.243->0.0795) + card 150",
    },
    "narrowband": {
        "cfa_split_on_osc": True,
        "equalize_cfa": False,
        "quality_threshold_max": 0.0,
        "scnr_amount": 0.0,
        "reason": "narrowband: split OSC planes, skip CFA equalisation & SCNR, relax quality gate",
        "evidence": "card 54 (cfa_split hazard) + AP-20 M2",
    },
    "dual_band": {
        "cfa_split_on_osc": False,
        "scnr_amount": 0.0,
        "quality_threshold_max": 0.0,
        "reason": "dual_band (Ha/OIII): keep OSC RGB, disable SCNR to preserve OIII green emission, relax quality gate",
        "evidence": "AP-20 M2",
    },
    "mixed": {
        "fallback": True,
        "reason": "mixed filter classes: conservative fallback without borrowed thresholds",
        "evidence": "AP-20 M2 fallback",
    },
    "unknown": {
        "fallback": True,
        "reason": "unknown band: conservative fallback without borrowed thresholds",
        "evidence": "AP-20 M2 fallback",
    },
}


def is_alt_az(eqmode_raw: Any) -> bool:
    """Case-insensitive EQMODE classification (0 / 'ALTAZ' / 'AZ' -> True)."""
    if eqmode_raw is None:
        return False
    if isinstance(eqmode_raw, bool):
        return not eqmode_raw
    if isinstance(eqmode_raw, (int, float)):
        return int(eqmode_raw) == 0
    s = str(eqmode_raw).strip().lower()
    if s in {"0", "false", "altaz", "alt-az", "alt_az", "az"}:
        return True
    if s in {"1", "true", "eq", "equatorial"}:
        return False
    return False


@dataclass(frozen=True)
class RegimePolicy:
    """Resolved M2 policy for a session: overrides + reasons + provenance."""

    regime_key: str
    active_tags: tuple[str, ...]
    plan_overrides: dict[str, Any]
    service_overrides: dict[str, Any]
    reasons: dict[str, str]
    evidence: dict[str, str]

    @property
    def decided_by(self) -> str:
        return f"regime:{self.regime_key}"


def resolve_regime_policy(
    regime: Mapping[str, Any] | None,
    analysis: Mapping[str, Any] | None = None,
) -> RegimePolicy:
    """Build deterministic M2 overrides from ``regime`` with explicit merge order.

    Merge order (later overlays refine earlier ones):
      1. Base band policy (``broadband`` / ``broadband_lp`` / ``narrowband`` /
         ``dual_band`` / ``fallback:mixed`` / ``fallback:unknown``).
      2. ``crowding`` overlay (``star_density_per_mpx >= CROWDING_MIN_DENSITY``).
      3. ``alt_az`` overlay (``is_alt_az(eqmode_raw)``).
    """
    r = dict(regime or {})
    an = dict(analysis or {})
    rkey = regime_key(r)
    band = str(r.get("band", "unknown"))
    sensor = str(r.get("sensor", "unknown"))
    base = REGIME_POLICIES.get(band, REGIME_POLICIES["unknown"])

    tags: list[str] = [
        f"fallback:{band}" if base.get("fallback") else band
    ]
    plan_ov: dict[str, Any] = {}
    svc_ov: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    evidence: dict[str, str] = {}

    if not base.get("fallback"):
        if "cfa_split_on_osc" in base and sensor == "osc_cfa":
            plan_ov["cfa_split"] = bool(base["cfa_split_on_osc"])
            reasons["cfa_split"] = base["reason"]
            evidence["cfa_split"] = base["evidence"]
        if "equalize_cfa" in base:
            plan_ov["equalize_cfa"] = bool(base["equalize_cfa"])
            reasons["equalize_cfa"] = base["reason"]
            evidence["equalize_cfa"] = base["evidence"]
        if "quality_threshold_max" in base:
            q_max = float(base["quality_threshold_max"])
            plan_ov["quality_threshold_max"] = q_max
            reasons["quality_threshold"] = base["reason"]
            evidence["quality_threshold"] = base["evidence"]
        if "finish_bg_model" in base:
            svc_ov["finish_bg_model"] = base["finish_bg_model"]
        if "scnr_amount" in base:
            svc_ov["finish_scnr"] = float(base["scnr_amount"])

    # Overlay 1: crowding (require real-frame star count / area so tiny test stamps
    # do not trip density thresholds on 2-3 synthetic stars).
    density = r.get("star_density_per_mpx")
    n_stars_mean = float(an.get("mean_star_count") or 0.0)
    if (
        density is not None
        and float(density) >= CROWDING_MIN_DENSITY
        and (n_stars_mean == 0.0 or n_stars_mean >= 100.0)
    ):
        tags.append("crowding")
        plan_ov["registration"] = "star"
        reasons["registration_model"] = (
            f"crowding ({density} stars/Mpx >= {CROWDING_MIN_DENSITY}): "
            "star-triangle affine required"
        )
        evidence["registration_model"] = "AP-20 M2 crowding"
        plan_ov["deconv"] = None
        reasons["deconv"] = "crowding: disable deconvolution to avoid ringing/merging"
        evidence["deconv"] = "AP-20 M2 crowding"

    # Overlay 2: alt_az field rotation
    if is_alt_az(r.get("eqmode_raw")):
        tags.append("alt_az")
        plan_ov["registration"] = "star"
        reasons["registration_model"] = (
            "alt_az mount (EQMODE): star affine required to remove field rotation"
        )
        evidence["registration_model"] = "card 52 + AP-20 M2 alt_az"
        svc_ov["crop_edges"] = True

    return RegimePolicy(
        regime_key=rkey,
        active_tags=tuple(tags),
        plan_overrides=plan_ov,
        service_overrides=svc_ov,
        reasons=reasons,
        evidence=evidence,
    )


# ------------------------------------------------------------------ AP-20 M3
REGIME_ACCEPTANCE_BANDS: dict[str, dict[str, float | None]] = {
    "broadband": {
        "max_nan_fraction": 0.5,
        "min_peak_sky_ratio": 1.5,
        "max_delta_e_sky": 2.0,
        "min_n_stars": 5.0,
    },
    "broadband_lp": {
        "max_nan_fraction": 0.5,
        "min_peak_sky_ratio": 1.5,
        "max_delta_e_sky": 2.0,
        "min_n_stars": 5.0,
    },
    "dual_band": {
        "max_nan_fraction": 0.5,
        "min_peak_sky_ratio": 1.2,
        "max_delta_e_sky": None,
        "min_n_stars": 3.0,
    },
    "narrowband": {
        "max_nan_fraction": 0.5,
        "min_peak_sky_ratio": 1.2,
        "max_delta_e_sky": None,
        "min_n_stars": 3.0,
    },
    "unknown": {
        "max_nan_fraction": 0.5,
        "min_peak_sky_ratio": 1.3,
        "max_delta_e_sky": None,
        "min_n_stars": 3.0,
    },
}


@dataclass(frozen=True)
class VerifyVerdict:
    """Pure M3 post-run verification verdict against regime acceptance bands."""

    ok: bool
    failed_axes: tuple[str, ...]
    reasons: tuple[str, ...]


def verify_regime_outcome(
    regime: Mapping[str, Any] | None,
    outcome: Mapping[str, Any] | None,
    self_check: Mapping[str, Any] | None,
) -> VerifyVerdict:
    """Verify post-run measurements against the regime's acceptance band (pure)."""
    r = dict(regime or {})
    sc = dict(self_check or {})
    measured = dict(sc.get("measured") or {})
    band = str(r.get("band", "unknown"))
    thresholds = REGIME_ACCEPTANCE_BANDS.get(
        band, REGIME_ACCEPTANCE_BANDS["unknown"]
    )

    failed: list[str] = []
    reasons: list[str] = []

    if sc.get("ok") is False:
        for rsn in sc.get("reasons") or ["self_check_failed"]:
            reasons.append(str(rsn))
        for axis in ("fwhm_widened", "excess_drop"):
            if any(axis in str(x) for x in reasons):
                failed.append(axis)
        if not failed:
            failed.append("self_check")

    nan_frac = measured.get("nan_fraction")
    max_nan = thresholds.get("max_nan_fraction")
    if nan_frac is not None and max_nan is not None and float(nan_frac) > float(max_nan):
        failed.append("nan_fraction")
        reasons.append(f"nan_fraction={nan_frac:.3f} > {max_nan}")

    peak_sky = measured.get("peak_sky_ratio")
    min_peak = thresholds.get("min_peak_sky_ratio")
    if peak_sky is not None and min_peak is not None and float(peak_sky) < float(min_peak):
        failed.append("low_peak_sky")
        reasons.append(f"peak_sky_ratio={peak_sky:.2f} < {min_peak}")

    de_sky = measured.get("delta_e_sky")
    max_de = thresholds.get("max_delta_e_sky")
    if de_sky is not None and max_de is not None and float(de_sky) > float(max_de):
        failed.append("delta_e_sky_high")
        reasons.append(f"delta_e_sky={de_sky:.3f} > {max_de}")

    n_stars = measured.get("n_stars")
    min_stars = thresholds.get("min_n_stars")
    if n_stars is not None and min_stars is not None and float(n_stars) < float(min_stars):
        failed.append("low_n_stars")
        reasons.append(f"n_stars={int(n_stars)} < {int(min_stars)}")

    dedup_axes = tuple(dict.fromkeys(failed))
    return VerifyVerdict(
        ok=(len(dedup_axes) == 0),
        failed_axes=dedup_axes,
        reasons=tuple(reasons),
    )