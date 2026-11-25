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

from typing import Any, Mapping

__all__ = ["FILTER_CLASSES", "infer_regime", "fold_outcome", "regime_key"]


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