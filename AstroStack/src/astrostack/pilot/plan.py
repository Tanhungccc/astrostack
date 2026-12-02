"""Pilot plan — the autopilot's decisions as data (card 51, step M1).

Research card: ``reports/research_20261106/51_research_card_one_brain_one_pipe.md``

Why this file exists
--------------------
The recommendation engine (``astrostack.ai.agent.recommend_config``) already
produces 19 fields, and ``auto_configure`` quietly **ignores 7 of them**
(``debayer_method``, ``denoise_method``, ``deconv_method``,
``source_extraction``, ``quality_mask``, ``device``, ``tile_mb``).  Meanwhile the
gated engines that actually decide image quality live behind
``fits_stack.stack_fits``, whose ~50 parameters the brain never addresses, and
the drizzle-v2 eligibility rule sits inside a CLI branch
(``cli.py:1713-1741``).

This module closes that gap as *pure data*: one ``Plan`` per run, one
``EngineChoice`` per decision, each carrying the reason and the evidence id that
produced it, plus the explicit list of fields nothing consumes yet.  Nothing here
calls the pipeline — wiring happens in card 51 M2/M3, and step M1 is provably
behaviour-neutral because no production code imports this package yet.

The no-silent-drop rule (card 51 §5.1)
--------------------------------------
``RECOMMENDATION_KEYS`` is the contract with ``recommend_config``.  A key that is
neither routed nor listed in ``DEFERRED_KEYS`` makes ``build_plan`` raise, so
adding a recommendation forces a conscious decision here instead of vanishing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import math

__all__ = ["EngineChoice", "Plan", "RECOMMENDATION_KEYS", "DEFERRED_KEYS",
           "DECISION_FIELDS", "PANEL_PINS", "route_user_choices",
           "build_plan", "to_stack_kwargs",
           "choose_drizzle_engine"]

#: Keys ``recommend_config`` returns (agent.py:616-635, verified 2026-11-16).
RECOMMENDATION_KEYS = frozenset({
    "mode", "stacking", "registration", "quality_threshold", "warm_fraction",
    "equalize_cfa",
    "cfa_split", "palette", "drizzle", "drizzle_cfa",
    "catalog_assisted_registration", "device", "tile_mb", "debayer_method",
    "denoise_method", "deconv_method", "source_extraction", "quality_mask",
    "reasons",
    # card 68 / AP-16: measurements the post-process policy reasons over
    "mean_star_count", "median_fwhm",
})

#: Routed by a later step of card 51, not by M1.  Each entry says which step.
DEFERRED_KEYS: dict[str, str] = {
    "debayer_method": "M4 (post-stack debayer policy; RAM path only today)",
    "source_extraction": "M4 (AP-15 detector contract)",
    "quality_mask": "M4 (needs an out-of-core consumer in stack_fits)",
}

#: rec ``stacking`` -> ``stack_fits(combine=...)``.  The target surface has 9
#: values (mean, median, sigma-clip, hybrid, winsorized-sigma, weighted,
#: weighted_sigma_clip, opt_wmean, linear-fit); the brain could reach 4.
_COMBINE_MAP = {
    "average": "mean",
    "mean": "mean",
    "median": "median",
    "sigma_clip": "sigma-clip",
    "sigma-clip": "sigma-clip",
    "hybrid": "hybrid",
    "winsorized": "winsorized-sigma",
    "winsorized-sigma": "winsorized-sigma",
    "weighted": "weighted",
    "weighted_sigma_clip": "weighted_sigma_clip",
    "opt_wmean": "opt_wmean",
    "linear_fit": "linear-fit",
    "linear-fit": "linear-fit",
}

#: rec ``registration`` -> ``stack_fits(registration_model=...)``.
#: ``auto``/``dft`` land on the phase path, which is the one the star-support
#: gate arbitrates (cards 48b/49/S24); ``star`` asks the star alignment model.
_REGISTRATION_MAP = {
    "auto": "translation",
    "dft": "translation",
    "translation": "translation",
    "star": "star",
    "similarity": "similarity",
    "homography": "homography",
}


@dataclass(frozen=True)
class EngineChoice:
    """One decision: value, the sentence that justifies it, and its evidence."""

    value: Any
    reason: str
    evidence: str = "card 51 §3.2"
    #: AP-31(b) / card 139: WHO signed this decision — "user pin" (the pin
    #: contract, never overridden), "rule" (a named rule + its evidence) or
    #: "engine default" (no rule claimed it; the engine's own default runs).
    #: Provenance only: value/reason/evidence remain the decision.
    source: str = "rule"

    def as_line(self) -> str:
        return f"{self.reason} [{self.evidence}]"


#: label -> Plan attribute, listed ONCE (doctrine #7).  The report, the audit
#: sidecar that ``pilot.run`` writes, and the tests all read this instead of
#: re-listing the fourteen decision fields in three files — a field added to
#: ``Plan`` but not here would silently stop being audited.
DECISION_FIELDS: dict[str, str] = {
    "combine": "combine",
    "normalize": "normalize",
    "registration": "registration_model",
    "engine": "engine",
    "tile_mb": "tile_mb",
    "device": "device",
    "warm_fraction": "warm_fraction",
    "equalize_cfa": "equalize_cfa",
    "cfa_split": "cfa_split",
    "quality_threshold": "quality_threshold",
    "auto_exclude": "auto_exclude",
    "drizzle": "drizzle",
    "drizzle_engine": "drizzle_engine",
    "colour": "colour",
    "finish": "finish",
    "deconv": "deconv",
}


#: Labels whose **value physically reaches** ``stack_fits`` through
#: ``to_stack_kwargs``.  Everything else in ``DECISION_FIELDS`` is a decision the
#: plan records honestly but the current executor does not act on — and the audit
#: must say so, because a sidecar reading ``finish = noise2astro`` next to a
#: master that was never denoised is the same class of self-deception that
#: ``NORMALIZ`` was missing for (card 51 M2).
#:
#: Why each gap exists (and where it closes):
#:   ``engine``            — fused is dispatched by ``cli.py:1563-1664``, not by
#:                           ``stack_fits``; ``pilot.run`` is therefore tiled-only
#:                           until the route selection moves (AP-21/Chronos).
#:   ``drizzle_engine``    — v2 clause evaluation lives in ``cli.py`` too.
#:   ``quality_threshold`` — the engine auto-excludes by its own policy
#:                           (``auto_exclude``/``quality_from``); a numeric
#:                           threshold has no consumer in ``stack_fits``.
#:   ``colour``, ``finish`` — post-stack services (PCC/palette, N2V denoise) that
#:                           today exist only inside ``IntegratedPipeline``.
#: ``tests/test_pilot_plan.py`` derives this tuple from ``to_stack_kwargs`` itself,
#: so widening the executor without updating the claim fails the suite.
EXECUTED_LABELS: tuple[str, ...] = (
    "combine",
    "normalize",
    "registration",
    "tile_mb",
    "device",
    "warm_fraction",
    "equalize_cfa",
    "cfa_split",
    "auto_exclude",
    "drizzle",
)

#: Labels ``pilot.run`` consumes ITSELF, before/instead of the engine call
#: (card 64 / M4): ``quality_threshold`` gates the frame list and
#: ``drizzle_engine`` picks the stacking route.  ``engine`` is deliberately
#: absent — fused dispatch is still cli-only (N-49a family) and the audit
#: must keep saying so.
PILOT_EXECUTED_LABELS: tuple[str, ...] = (
    "quality_threshold",
    "drizzle_engine",
)


# ---------------------------------------------------------------- AP-16
# ---------------------------------------------------------------- card 68

#: Star white balance needs a star sample to be trustworthy.  PROVISIONAL —
#: source: the AP-16 acceptance run (3 fields, 0 parameters, every choice
#: reasoned).  ``color_calib.star_white_balance`` samples n_stars=200 and
#: falls back on its own, so this floor only guards the MEANING of the gain.
STAR_WB_MIN_STARS = 5.0
#: RL iteration count when the policy enables deconvolution — the engine's
#: own default (``pipeline.improved_rl_deconvolution``, iterations=15).
RL_ITERS_DEFAULT = 15


def recommend_postprocess(
    recommendation: Mapping[str, Any],
) -> dict[str, tuple[Any, str]]:
    """AP-16 post-process policy: measured choices, every one with a reason.

    Single source of truth for ``build_plan`` (the ``colour``/``finish``
    decisions) AND the doors (``ServiceOptions`` mapping).  The brain's own
    measured rules decide — ``deconv_method`` (``recommend_config``:
    ``richardson_lucy`` only when the measured PSF fwhm > 4 px) is consumed
    here instead of being produced-and-dropped (card 51 §1).  Returns
    ``{name: (value, reason)}`` for ``colour``, ``finish``, ``rl``,
    ``denoise``, ``stretch``.
    """
    stars = float(recommendation.get("mean_star_count") or 0.0)
    fwhm = recommendation.get("median_fwhm")
    deconv = str(recommendation.get("deconv_method") or "none")
    denoise = str(recommendation.get("denoise_method") or "none")

    # Standalone colour_calibrate clips negative sky near 0 (Pha 3: dE_sky
    # 8.57-43.51 standalone); neutralisation + Gaia/star WB + FINPED run inside
    # auto_finish instead, so standalone color_calibrate stays OFF by default.
    colour = ("none",
              f"standalone color_calibrate OFF by default (stars={stars:g}; "
              "background neutralisation + WB run safely inside auto_finish)")

    if deconv == "richardson_lucy":
        rl = (RL_ITERS_DEFAULT,
              f"measured PSF fwhm {fwhm} > 4 px (recommend_config's rule): "
              "RL sharpens a well-sampled PSF; TV-regularised with early stop")
    else:
        rl = (None,
              f"PSF fwhm {fwhm} <= 4 px or unmeasured: RL on a thin or "
              "undersampled PSF sharpens artifacts, not stars")

    finish = ("noise2astro",
              "the finish chain always denoises with named fallbacks "
              "(N2V-GPU -> N2V-CPU -> NL-means, S25/card 57): the AP-16 "
              "acceptance demands output that needs no manual finishing")
    denoise_out = (denoise,
                   "brain's denoise recommendation reaches the executor "
                   "through the finish chain")
    stretch = ("auto_ghs",
               "AutoGHS3 display stretch on EXPORT/preview — the master stays linear")
    return {
        "colour": colour,
        "finish": finish,
        "rl": rl,
        "denoise": denoise_out,
        "stretch": stretch,
    }


def select_frames_by_quality(
    scores: Sequence[float | None],
    threshold: float,
    *,
    shapes: Sequence[Mapping[str, Any] | None] | None = None,
    ab_hard: float = 1.32,
    coh_hard: float = 0.65,
    mad_k: float = 3.0,
    out_reasons: dict[int, str] | None = None,
) -> list[int]:
    """Indices kept by the plan's quality gate (card 64 / M4a + wind-elongation guard).

    ``threshold`` is on the SAME scale as ``assess_image_quality``'s score —
    the brain computes it from that scale's sampled distribution
    (``agent.recommend_config``).  A frame whose score cannot be measured is
    KEPT, never silently dropped (S31's honesty rule applied to the gate).
    ``threshold <= 0`` keeps everything — the decision "quality_threshold=0"
    is applied faithfully as a no-op.

    When ``shapes`` is supplied (each entry carrying ``median_ab``,
    ``theta_coh``, ``central_ab``, ``shape_n_stars``), rejects wind/tracking-trailed
    outliers WITHOUT dropping frames due to isotropic Seestar optical corner coma:
      1) Coherent wind hard guard: ``median_ab > ab_hard`` AND ``theta_coh > coh_hard``.
      2) Session-relative coherent MAD outlier: ``median_ab > max(1.26, med_ab + mad_k * mad_ab)``
         AND elevated coherence (``theta_coh > 0.55``).
    """
    if threshold <= 0:
        return list(range(len(scores)))

    # Session baseline (median + MAD of a/b) from measurable shapes
    sess_med_ab: float | None = None
    sess_mad_ab: float = 0.0
    if shapes is not None:
        ab_vals = []
        for sh in shapes:
            if not isinstance(sh, Mapping):
                continue
            n_st = int(sh.get("shape_n_stars", 0) or 0)
            ab = sh.get("median_ab")
            if n_st >= 5 and ab is not None and math.isfinite(float(ab)):
                ab_vals.append(float(ab))
        if len(ab_vals) >= 4:
            ab_vals_sorted = sorted(ab_vals)
            mid = len(ab_vals_sorted) // 2
            sess_med_ab = (
                ab_vals_sorted[mid]
                if len(ab_vals_sorted) % 2 == 1
                else 0.5 * (ab_vals_sorted[mid - 1] + ab_vals_sorted[mid])
            )
            devs = sorted(abs(v - sess_med_ab) for v in ab_vals_sorted)
            raw_mad = (
                devs[mid] if len(devs) % 2 == 1 else 0.5 * (devs[mid - 1] + devs[mid])
            )
            sess_mad_ab = 1.4826 * raw_mad

    kept = []
    for i, score in enumerate(scores):
        if score is not None and not math.isfinite(float(score)):
            pass
        elif score is not None and float(score) < float(threshold):
            if out_reasons is not None:
                out_reasons[i] = "rule:quality_threshold"
            continue

        if shapes is not None and i < len(shapes) and isinstance(shapes[i], Mapping):
            sh = shapes[i]
            n_st = int(sh.get("shape_n_stars", 0) or 0)
            ab = sh.get("median_ab")
            coh = sh.get("theta_coh")
            if (
                n_st >= 5
                and ab is not None
                and coh is not None
                and math.isfinite(float(ab))
                and math.isfinite(float(coh))
            ):
                ab_f = float(ab)
                coh_f = float(coh)
                wind_hard = ab_f > float(ab_hard) and coh_f > float(coh_hard)
                mad_outlier = (
                    sess_med_ab is not None
                    and coh_f > 0.55
                    and ab_f > max(1.26, sess_med_ab + float(mad_k) * max(sess_mad_ab, 0.03))
                )
                if wind_hard or mad_outlier:
                    if out_reasons is not None:
                        out_reasons[i] = "rule:wind_elongation"
                    continue
        kept.append(i)
    return kept


def stack_route(plan: "Plan") -> str:
    """Which stacking call the executor makes (card 64 / M4b).

    The drizzle-v2 ENGINE decision was recorded but never dispatched from
    ``pilot.run`` (the CLI honoured it, the pilot ran legacy) — the same
    decided≠applied class as ``finish=noise2astro``.  Returns the route
    name the executor must take; ``stack_fits`` remains the default.
    """
    if plan.drizzle.value and str(plan.drizzle_engine.value) == "v2":
        return "drizzle_v2"
    return "stack_fits"


@dataclass(frozen=True)
class Plan:
    """Everything the executor needs, as data the report can print verbatim."""

    combine: EngineChoice
    normalize: EngineChoice
    registration_model: EngineChoice
    engine: EngineChoice
    tile_mb: EngineChoice
    device: EngineChoice
    warm_fraction: EngineChoice
    equalize_cfa: EngineChoice
    cfa_split: EngineChoice
    quality_threshold: EngineChoice
    auto_exclude: EngineChoice
    drizzle: EngineChoice
    drizzle_engine: EngineChoice
    colour: EngineChoice
    finish: EngineChoice
    #: card 68 / AP-16: post-process deconvolution (rl_iters reached the
    #: executor via the RL service — decided AND applied, S31).
    deconv: EngineChoice
    pinned: frozenset[str] = frozenset()
    deferred: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    regime_policy: tuple[str, ...] = ()
    service_overrides: tuple[tuple[str, Any], ...] = ()

    def decision_lines(self) -> tuple[str, ...]:
        return tuple(f"{label}={getattr(self, attr).value} :: "
                     f"{getattr(self, attr).as_line()}"
                     for label, attr in DECISION_FIELDS.items())

    def decisions(self) -> dict[str, EngineChoice]:
        """label -> EngineChoice, the same single list (card 51 §3.4)."""
        return {label: getattr(self, attr)
                for label, attr in DECISION_FIELDS.items()}


def _choice(name: str, value: Any, why: str, *, pinned: frozenset[str],
            evidence: str = "card 51 §3.2") -> EngineChoice:
    if name in pinned:
        return EngineChoice(value, f"{name} pinned by the user; not overridden",
                            "card 51 §3.3 (pinned contract)", "user pin")
    return EngineChoice(value, why, evidence, "rule")


#: Door-level panel/flag vocabulary → ``(recommendation key, plan label)``,
#: listed ONCE (card 60 §2 / doctrine #7): ``cli_advanced.cmd_stack`` and the
#: GUI ``ProcessWorker`` translate their user controls through this map, so a
#: new door cannot invent a second, diverging translation.  ``use_gpu`` is a
#: door bool and deliberately absent — the door resolves it to a ``device``
#: token ("cpu"/"cuda") before routing.
PANEL_PINS: dict[str, tuple[str, str]] = {
    "stacking": ("stacking", "combine"),
    "stacking_method": ("stacking", "combine"),
    "registration": ("registration", "registration_model"),
    "registration_method": ("registration", "registration_model"),
    "quality_threshold": ("quality_threshold", "quality_threshold"),
    "drizzle": ("drizzle", "drizzle"),
    "use_drizzle": ("drizzle", "drizzle"),
    "warm_fraction": ("warm_fraction", "warm_fraction"),
    "cfa_split": ("cfa_split", "cfa_split"),
    "device": ("device", "device"),
}

#: ``quick_stack``'s documented mode semantics (pipeline.quick_stack): used
#: by both doors' fast/best controls, applied ONLY to controls the user did
#: not choose.
_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "fast": {"stacking": "average", "quality_threshold": 30.0},
    "best": {"stacking": "sigma_clip", "quality_threshold": 70.0,
             "drizzle": False},
}


def route_user_choices(recommendation: Mapping[str, Any],
                       choices: Mapping[str, Any],
                       pinned: Any = (),
                       *,
                       mode: str | None = None) -> tuple[dict, frozenset]:
    """Apply a door's user decisions onto a recommendation (card 60 §2).

    For every pinned control the VALUE copies onto the recommendation and the
    mapped plan label is pinned — card 51 §3.3: a pin is the user deciding,
    so the plan's reason must say so instead of pretending the brain chose
    the value.  ``mode`` (fast/best) fills only the controls the user did NOT
    choose, from ``_MODE_DEFAULTS``.  An unknown control raises (extend
    ``PANEL_PINS`` consciously; never drop a decision silently).

    Returns ``(recommendation copy, plan-label pin set)``.
    """
    rec = dict(recommendation)
    pins: set[str] = set()
    chosen = set(pinned or ())
    mode = (mode or "").strip().lower() or None
    if mode in _MODE_DEFAULTS:
        for key, value in _MODE_DEFAULTS[mode].items():
            if key in chosen:
                continue  # an explicit control always wins over the mode
            rec_key, label = PANEL_PINS[key]
            rec[rec_key] = value
            pins.add(label)
    for key in chosen:
        if key == "mode":
            continue  # its effects arrive through _MODE_DEFAULTS above
        if key not in PANEL_PINS:
            raise KeyError(
                f"route_user_choices: unknown control {key!r} — extend "
                "PANEL_PINS (card 60 §2), do not drop it")
        if key not in choices:
            raise KeyError(
                f"route_user_choices: control {key!r} is pinned but no value "
                "was given — fix the caller")
        rec_key, label = PANEL_PINS[key]
        rec[rec_key] = choices[key]
        pins.add(label)
    return rec, frozenset(pins)


def build_plan(recommendation: Mapping[str, Any], *,
               pinned: Any = (), palette_hint: str | None = None,
               rotation_decision: Any = None,
               regime: Mapping[str, Any] | None = None,
               analysis: Mapping[str, Any] | None = None) -> Plan:
    """Turn a ``recommend_config`` mapping into a :class:`Plan`.

    Raises on an unknown key (silent drop is the failure mode this module
    exists to prevent) and on an unmappable value rather than defaulting.

    ``rotation_decision`` is a ``registration.model.ModelDecision`` from a
    measured session preflight (card 52).  When the recommendation says ``auto``
    and no measurement was supplied, the plan asks the same rule with an empty
    sample, so the answer is the rule's own ``unmeasured`` sentence -- one
    implementation, and the reason field never claims a measurement that did not
    happen (doctrine #7, #9).
    """
    pins = frozenset(pinned or ())
    unknown = set(recommendation) - RECOMMENDATION_KEYS
    if unknown:
        raise KeyError(
            f"recommend_config produced keys the pilot does not route: "
            f"{sorted(unknown)} — extend plan.py (card 51 §5.1), do not ignore")
    missing = RECOMMENDATION_KEYS - set(recommendation)
    if missing:
        raise KeyError(f"recommend_config did not produce {sorted(missing)}")

    stacking = str(recommendation["stacking"])
    if stacking not in _COMBINE_MAP:
        raise ValueError(f"unrouted stacking method {stacking!r}")
    registration = str(recommendation["registration"])
    if registration not in _REGISTRATION_MAP:
        raise ValueError(f"unrouted registration method {registration!r}")
    if rotation_decision is not None and registration != "auto":
        raise ValueError(
            f"a measured rotation decision was supplied but the recommendation "
            f"already fixed registration={registration!r}; pin it or let the "
            "brain say auto (card 52)")

    combine = _choice(
        "combine", _COMBINE_MAP[stacking],
        f"recommendation said stacking={stacking!r}", pinned=pins)
    normalize = _choice(
        "normalize", "addscale",
        "IKSS additive-with-scale: the normalization class Siril runs by "
        "default, pinned for comparability and for the measured colour result",
        pinned=pins, evidence="card 50 §2.2; AP-18")
    if registration == "auto":
        decision = rotation_decision
        if decision is None:
            # No preflight ran: ask the rule for an empty sample instead of
            # inventing a sentence here, so "translation because unmeasured"
            # is worded exactly as the module that owns the rule words it.
            from astrostack.registration.model import choose_registration_model

            decision = choose_registration_model(())
        if "registration_model" in pins:
            # F48/pin contract: a pin means the user decided, so the measurement
            # reports but does not override.  The value comes from the
            # recommendation's own route (card 51 §3.3, same shape as the
            # combine pin test); what the measurement said stays in the reason so
            # the audit trail does not lose it.
            reg = EngineChoice(
                _REGISTRATION_MAP[registration],
                f"registration_model pinned by the user; not overridden "
                f"(a card 52 measurement would have said "
                f"{_REGISTRATION_MAP[decision.value]!r}: {decision.reason})",
                "card 51 §3.3 (pinned contract); card 52")
        else:
            reg = _choice(
                "registration_model", _REGISTRATION_MAP[decision.value],
                decision.reason, pinned=pins,
                evidence=f"card 52 (measured corners vs gate r_max_px); "
                         f"usable={decision.evidence.get('usable')} "
                         f"max_corner_px={decision.evidence.get('max_corner_px')} "
                         f"limit_px={decision.evidence.get('limit_px')}")
    else:
        reg = _choice(
            "registration_model", _REGISTRATION_MAP[registration],
            f"recommendation said registration={registration!r}",
            pinned=pins, evidence="card 48 §1; card 52 (auto route replaced the "
                                   "hardcoded 'star' at agent.py:472)")
    engine = _choice("engine", "auto",
                     "ADR 33: fused when eligible, tiled otherwise; never a "
                     "silent device downgrade", pinned=pins,
                     evidence="docs/21_ADR_ENGINE_DEFAULT.md")
    tile_mb = _choice("tile_mb", recommendation["tile_mb"],
                      "recommendation now reaches the executor (was dropped by "
                      "auto_configure)", pinned=pins, evidence="card 51 §1")
    device = _choice("device", recommendation["device"],
                     "recommendation now reaches the executor (was dropped)",
                     pinned=pins, evidence="card 51 §1")
    warm = _choice("warm_fraction", float(recommendation["warm_fraction"]),
                   f"SNR-scaled cosmetic gate (rec warm="
                   f"{recommendation['warm_fraction']:g})", pinned=pins,
                   evidence="AP-7 (threshold not yet sourced)")
    cfa_split = _choice("cfa_split", bool(recommendation["cfa_split"]),
                        "narrowband super-pixel planes"
                        if recommendation["cfa_split"] else "bayer lights are debayered",
                        pinned=pins)
    # AP-18 / card 54: the measured cure for our worst metric.  Its cost is part
    # of the record, because it changes what the route selection can promise.
    equalize = _choice(
        "equalize_cfa", bool(recommendation["equalize_cfa"]),
        "Siril -equalize_cfa parity; measured delta_e_sky 1.243 -> 0.0795 (Helix LP) "
        "and 1.739 -> 0.2551 (M45) with fwhm unchanged"
        if recommendation["equalize_cfa"] else
        "a master flat already carries the channel response (no double correction)",
        pinned=pins, evidence="card 54 §3")
    quality = _choice("quality_threshold", float(recommendation["quality_threshold"]),
                      "relative to measured scores, not an absolute floor",
                      pinned=pins, evidence="AP-7 (rule unsourced)")
    auto_exclude = _choice("auto_exclude", True,
                           "ramp/corrupt frame screening with provenance",
                           pinned=pins, evidence="quality/auto_exclusion.py ramp-v1")
    drizzle = _choice("drizzle", bool(recommendation["drizzle"]),
                      "recommended by dataset size/scale", pinned=pins)
    palette = str(palette_hint or recommendation.get("palette") or "RGB").upper()
    post = recommend_postprocess(recommendation)
    colour = _choice(
        "colour", post["colour"][0], post["colour"][1],
        pinned=pins, evidence="card 68 / AP-16; pipeline.py:1183")
    finish = _choice(
        "finish", post["finish"][0], post["finish"][1],
        pinned=pins, evidence="card 51 §1; AP-17; card 68 / AP-16")
    deconv = _choice(
        "deconv", post["rl"][0], post["rl"][1],
        pinned=pins, evidence="card 68 / AP-16; pipeline.improved_rl_deconvolution")

    regime_tags: tuple[str, ...] = ()
    svc_overrides: tuple[tuple[str, Any], ...] = ()
    if regime is not None:
        from astrostack.pilot.regime import resolve_regime_policy

        rpol = resolve_regime_policy(regime, analysis)
        regime_tags = rpol.active_tags
        svc_overrides = tuple(sorted(rpol.service_overrides.items()))
        pov = rpol.plan_overrides
        if "cfa_split" in pov and "cfa_split" not in pins:
            cfa_split = EngineChoice(
                bool(pov["cfa_split"]),
                rpol.reasons["cfa_split"],
                rpol.evidence["cfa_split"],
                rpol.decided_by,
            )
        if "equalize_cfa" in pov and "equalize_cfa" not in pins:
            equalize = EngineChoice(
                bool(pov["equalize_cfa"]),
                rpol.reasons["equalize_cfa"],
                rpol.evidence["equalize_cfa"],
                rpol.decided_by,
            )
        if "quality_threshold_max" in pov and "quality_threshold" not in pins:
            qmax = float(pov["quality_threshold_max"])
            if float(quality.value) > qmax:
                quality = EngineChoice(
                    qmax,
                    rpol.reasons["quality_threshold"],
                    rpol.evidence["quality_threshold"],
                    rpol.decided_by,
                )
        if "registration" in pov and "registration_model" not in pins:
            reg = EngineChoice(
                _REGISTRATION_MAP[str(pov["registration"])],
                rpol.reasons["registration_model"],
                rpol.evidence["registration_model"],
                rpol.decided_by,
            )
        if "deconv" in pov and "deconv" not in pins:
            deconv = EngineChoice(
                pov["deconv"],
                rpol.reasons["deconv"],
                rpol.evidence["deconv"],
                rpol.decided_by,
            )

    request = {
        "drizzle": bool(drizzle.value),
        "register_grbg": True,
        "cfa_split": bool(cfa_split.value),
        # Was hardcoded False here — the same self-lock shape card 51 §1 found for
        # registration: the brain's choice must be what the clause evaluates.
        "equalize_cfa": bool(equalize.value),
        "dark_optim": False,
        "reject_saturated": False,
        "rejection_map": None,
        "sentinel_map": None,
        "sentinel_repair": False,
        "quality_from": None,
        "weight": "none",
        "combine": str(combine.value),
        "drizzle_kernel": "square",
        "registration_model": str(reg.value),
        "filters": None,
    }
    drizzle_engine = choose_drizzle_engine(request)

    notes = []
    if palette in ("SHO", "HOO") and not cfa_split.value:
        notes.append(f"palette {palette} ignored: only valid on cfa_split planes")
    deferred = tuple(f"{key} -> {DEFERRED_KEYS[key]}"
                     for key in sorted(set(recommendation) & set(DEFERRED_KEYS)))
    return Plan(combine=combine, normalize=normalize, registration_model=reg,
                engine=engine, tile_mb=tile_mb, device=device, warm_fraction=warm,
                equalize_cfa=equalize,
                cfa_split=cfa_split, quality_threshold=quality,
                auto_exclude=auto_exclude, drizzle=drizzle,
                drizzle_engine=drizzle_engine, colour=colour, finish=finish,
                deconv=deconv,
                pinned=frozenset(pins), deferred=deferred,
                notes=tuple(notes),
                regime_policy=regime_tags,
                service_overrides=svc_overrides)


def to_stack_kwargs(plan: Plan) -> dict:
    """The ``stack_fits`` keyword arguments a Plan implies.

    Deliberately excludes I/O policy (``input_paths``, ``output_path``,
    ``overwrite``, ``resume``) — those belong to the caller, not to a decision.
    ``tests/test_pilot_plan.py`` asserts every produced key is a real parameter of
    ``stack_fits``, so a renamed engine argument fails here, not in production.
    """
    kwargs = {
        "combine": plan.combine.value,
        "normalize": plan.normalize.value,
        "registration_model": plan.registration_model.value,
        "device": plan.device.value,
        "warm_fraction": plan.warm_fraction.value,
        "equalize_cfa": bool(plan.equalize_cfa.value),
        "cfa_split": plan.cfa_split.value,
        "auto_exclude": plan.auto_exclude.value,
        # The pilot path stacks Bayer lights, which is what the gated
        # registration + drizzle engines expect; a pre-debayered input stays on
        # the manual CLI path.
        "register_grbg": True,
    }
    if plan.tile_mb.value is not None:
        kwargs["tile_mb"] = int(plan.tile_mb.value)
    if plan.drizzle.value:
        kwargs["drizzle"] = True
        kwargs["drizzle_kernel"] = "square"
    return kwargs


def choose_drizzle_engine(request: Mapping[str, Any]) -> EngineChoice:
    """v2 or legacy, as a first-class decision with a named blocker.

    Same clauses as the inline rule in ``cli.py:1713-1741`` (verified 2026-11-16),
    relocated so the pilot can reason about it — and so the answer says *why*.
    Clause 7 (``registration_model != "star"``) used to be a self-lock: while
    ``recommend_config`` hardcoded ``registration = "star"``, every drizzle
    recommendation blocked the structure-invariant engine with the same breath
    (card 51 §1).  Card 52 replaced the constant with ``auto`` resolved from
    measured corner displacement, so the clause now fires only when rotation was
    actually measured past the gate's own 1.5 px tolerance — a real constraint,
    stated with its number.
    """
    blockers = []
    if not request.get("drizzle"):
        return EngineChoice("legacy", "drizzle not requested", "card 51 §3.2",
                            "engine default")
    checks = [
        ("register_grbg", bool(request.get("register_grbg")),
         "drizzle v2 needs the GRBG registration path"),
        ("cfa_split", not request.get("cfa_split"), "cfa_split is unsupported"),
        ("dark_optim", not request.get("dark_optim"), "dark optimization unsupported"),
        ("reject_saturated", not request.get("reject_saturated"),
         "saturated rejection unsupported"),
        ("rejection_map", request.get("rejection_map") is None, "rejection map given"),
        ("sentinel_map", request.get("sentinel_map") is None, "sentinel map given"),
        ("sentinel_repair", not request.get("sentinel_repair"), "sentinel repair on"),
        ("quality_from", request.get("quality_from") is None, "external quality file"),
        ("weight", request.get("weight") != "auto", "auto-weight unsupported"),
        ("combine", request.get("combine") == "mean", "only mean combine is parity-tested"),
        ("drizzle_kernel", request.get("drizzle_kernel") == "square",
         "only the square kernel is implemented"),
        ("registration_model", request.get("registration_model") != "star",
         "star registration model unsupported on v2"),
        ("filters", request.get("filters") is None,
         "quality filters unsupported (the CLI tests six filter flags "
         "individually; the pilot passes them as one group)"),
    ]
    for name, ok, why in checks:
        if not ok:
            blockers.append(f"{name}: {why}")
    if blockers:
        return EngineChoice("legacy", "v2 blocked by " + "; ".join(blockers),
                            "cli.py:1713-1741")
    return EngineChoice("v2", "all 14 clauses satisfied", "cli.py:1713-1741")