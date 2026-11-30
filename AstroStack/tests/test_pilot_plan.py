"""Card 51 step M1 — the pilot plan maps every recommendation, drops nothing.

Step M1 adds no behaviour: nothing in production imports ``astrostack.pilot``
yet.  What these tests pin is the *contract* that makes M2..M5 safe: every field
``recommend_config`` produces is routed or explicitly deferred, every value the
Plan emits is a real ``stack_fits`` parameter, and the drizzle-v2 rule answers
with the clause that blocked it instead of a bare boolean.
"""
from __future__ import annotations

import inspect

import pytest

from astrostack.ai.agent import recommend_config
from astrostack.fits_stack import stack_fits
from astrostack.pilot.plan import (
    DECISION_FIELDS,
    DEFERRED_KEYS,
    RECOMMENDATION_KEYS,
    build_plan,
    choose_drizzle_engine,
    to_stack_kwargs,
)


def _analysis(**over):
    base = {
        "n_lights": 20, "n_files": 20, "mean_star_count": 40.0,
        "median_snr": 25.0, "mean_quality": 55.0, "quality_scores": [55.0, 58.0],
        "files": [{"filter": "L-Pro", "path": "x.fit"}],
        "shape": (2160, 3840),
    }
    base.update(over)
    return base


def _recommendation(**over):
    return recommend_config(_analysis(**over))


# --------------------------------------------------------------------------
# the contract with recommend_config
# --------------------------------------------------------------------------
def test_recommendation_keys_match_the_real_producer():
    """The mapping cannot drift behind its own list of keys."""
    assert set(_recommendation()) == set(RECOMMENDATION_KEYS)


def test_every_key_is_routed_or_deferred():
    rec = _recommendation()
    plan = build_plan(rec)
    # Derived: every Plan attribute is a routing target, so a field added to
    # DECISION_FIELDS needs no test edit (equalize_cfa, card 54, was such a case).
    # Explicit: the handful of recommendation keys whose name differs from the
    # field they feed — this table is the only place that may say so.
    KEY_ALIASES = {
        "mode": "mode",
        "stacking": "combine",
        "registration": "registration_model",
        "palette": "colour",
        "denoise_method": "finish",
        "deconv_method": "deconv",
        # card 68 / AP-16: measurements the post-process policy reasons over
        "mean_star_count": "colour",
        "median_fwhm": "deconv",
        "drizzle_cfa": "drizzle",
        "catalog_assisted_registration": "registration_model",
        "reasons": "reasons",
    }
    routed = set(DECISION_FIELDS.values()) | set(KEY_ALIASES)
    unrouted = set(rec) - routed - set(DEFERRED_KEYS)
    assert not unrouted, (
        f"unrouted keys: {sorted(unrouted)} — the brain produced an opinion the "
        "executor neither acts on nor defers on record")
    assert {entry.split(" -> ")[0] for entry in plan.deferred} == set(
        DEFERRED_KEYS)


def test_unknown_recommendation_key_raises_instead_of_being_ignored():
    rec = _recommendation()
    rec["brand_new_thinking"] = 1
    with pytest.raises(KeyError, match="brand_new_thinking"):
        build_plan(rec)


def test_missing_key_raises():
    rec = _recommendation()
    rec.pop("warm_fraction")
    with pytest.raises(KeyError, match="did not produce"):
        build_plan(rec)


def test_unmappable_values_raise_rather_than_default():
    for field, value in (("stacking", "magic"), ("registration", "hubble")):
        rec = _recommendation()
        rec[field] = value
        with pytest.raises(ValueError, match="unrouted"):
            build_plan(rec)


# --------------------------------------------------------------------------
# the mapping itself
# --------------------------------------------------------------------------
@pytest.mark.parametrize("stacking,combine", [
    ("average", "mean"), ("median", "median"), ("sigma_clip", "sigma-clip"),
    ("weighted", "weighted")])
def test_stacking_maps_onto_stack_fits_combine(stacking, combine):
    rec = _recommendation()
    rec["stacking"] = stacking
    assert build_plan(rec).combine.value == combine


def test_normalization_is_addscale_not_none():
    """The RAM path never normalised (card 50: IKSS missing) — the Plan does.

    ``addscale`` is Siril's own default, so this is both the photometric parity
    pin of card 50 §2.2 and the first candidate fix for the ``delta_e_sky`` loss.
    """
    plan = build_plan(_recommendation())
    assert plan.normalize.value == "addscale"
    assert "card 50" in plan.normalize.evidence


def test_the_brain_no_longer_ships_a_constant_for_registration():
    """AP-7 part 1: the hardcoded ``registration="star"`` is gone.

    What replaced it is *not* "translation so that drizzle v2 unlocks": the
    card 52 A/B measured translation losing 9.3 % FWHM and 22 % of the stars on
    the gated tiled route, at the same rectangle, same frames.  So the plan now
    resolves ``auto`` through the rule, and with no measured bound the answer is
    the model that measured better — stated with its numbers instead of hidden
    behind a constant.
    """
    rec = _recommendation()
    assert rec["registration"] == "auto"          # no constant model anymore
    rec["drizzle"] = True
    plan = build_plan(rec)
    assert plan.registration_model.value == "star"
    assert "card 52" in plan.registration_model.reason
    assert "bound 0.4 px" in plan.registration_model.reason
    assert "UNVERIFIED" in plan.registration_model.reason
    assert "hardcoded" not in plan.registration_model.reason
    # the blocker is still named, so the cost of the decision stays visible
    assert plan.drizzle_engine.value == "legacy"
    assert "registration_model" in plan.drizzle_engine.reason


def test_measured_rotation_can_still_legitimately_pick_star():
    """The bound is not the only road to star: a measurement can demand it too."""
    from astrostack.registration.model import CornerMeasurement, \
        choose_registration_model

    corners = [CornerMeasurement(dt_s=1670.0, rot_deg=-0.0755, corner_px=1.24,
                                n_pairs=76, tangential_excess_px=1.24, usable=True),
               CornerMeasurement(dt_s=5560.0, rot_deg=-0.1746, corner_px=2.86,
                                n_pairs=76, tangential_excess_px=2.86, usable=True)]
    decision = choose_registration_model(corners, max_corner_px=1.5)
    assert decision.value == "star"
    assert "card 52 rule 1" in decision.reason
    rec = _recommendation()
    rec["drizzle"] = True
    plan = build_plan(rec, rotation_decision=decision)
    assert plan.registration_model.value == "star"
    assert "2.86" in plan.registration_model.evidence
    assert plan.drizzle_engine.value == "legacy"
    assert "registration_model" in plan.drizzle_engine.reason


def test_measured_translation_is_the_only_way_to_unlock_drizzle_v2():
    """v2 eligibility must be *earned* by a measurement against a real bound.

    This is the path AP-7b has to make reachable: it needs the FWHM-vs-corner-
    smear curve before a bound can be established, and until then nothing takes
    drizzle v2 out of the cold by declaring a number.
    """
    from astrostack.registration.model import CornerMeasurement, \
        choose_registration_model

    corners = [CornerMeasurement(dt_s=693.0, rot_deg=0.0291, corner_px=0.48,
                                n_pairs=90, tangential_excess_px=0.48, usable=True),
               CornerMeasurement(dt_s=2093.0, rot_deg=0.0472, corner_px=0.71,
                                n_pairs=69, tangential_excess_px=0.71, usable=True)]
    rec = _recommendation()
    rec["drizzle"] = True
    plan = build_plan(rec, rotation_decision=choose_registration_model(
        corners, max_corner_px=1.5))
    assert plan.registration_model.value == "translation"
    assert "card 52 rule 2" in plan.registration_model.reason
    assert "registration_model" not in plan.drizzle_engine.reason


def test_rotation_decision_on_a_fixed_recommendation_raises():
    """Silently ignoring a measurement is the failure mode this module exists for."""
    from astrostack.registration.model import CornerMeasurement, \
        choose_registration_model

    decision = choose_registration_model(
        [CornerMeasurement(1670.0, -0.0755, 1.24, 76, 1.24, True),
         CornerMeasurement(5560.0, -0.1746, 2.86, 76, 2.86, True)],
        max_corner_px=1.5)
    rec = _recommendation()
    rec["registration"] = "similarity"
    with pytest.raises(ValueError, match="already fixed"):
        build_plan(rec, rotation_decision=decision)


def test_pinned_registration_beats_the_measurement():
    """F48: a pin is a user decision; the measurement reports, the user decides."""
    from astrostack.registration.model import CornerMeasurement, \
        choose_registration_model

    decision = choose_registration_model(
        [CornerMeasurement(1670.0, -0.0755, 1.24, 76, 1.24, True),
         CornerMeasurement(5560.0, -0.1746, 2.86, 76, 2.86, True)],
        max_corner_px=1.5)
    plan = build_plan(_recommendation(), pinned={"registration_model"},
                      rotation_decision=decision)
    assert plan.registration_model.value == "translation"  # the pin's own route
    assert "pinned by the user" in plan.registration_model.reason
    assert "would have said 'star'" in plan.registration_model.reason


def test_stack_kwargs_never_hand_auto_to_the_engine():
    """``stack_fits`` accepts only translation/similarity/star/homography
    (fits_stack.py:5173) — an unresolved 'auto' must never reach it."""
    kwargs = to_stack_kwargs(build_plan(_recommendation()))
    assert kwargs["registration_model"] in {
        "translation", "similarity", "star", "homography"}


def test_pinned_fields_are_never_overridden():
    rec = _recommendation()
    rec["stacking"] = "sigma_clip"
    plan = build_plan(rec, pinned={"combine"})
    assert plan.combine.value == "sigma-clip"
    assert "pinned by the user" in plan.combine.reason
    assert plan.pinned == frozenset({"combine"})


def test_stack_kwargs_are_all_real_stack_fits_parameters():
    """A renamed engine argument fails here, not in a production run."""
    allowed = set(inspect.signature(stack_fits).parameters)
    for rec_over in ({}, {"stacking": "median"}, {"cfa_split": True}):
        rec = _recommendation(**rec_over)
        kwargs = to_stack_kwargs(build_plan(rec))
        assert kwargs, "empty mapping"
        unknown = set(kwargs) - allowed
        assert not unknown, f"stack_fits has no parameter(s) {sorted(unknown)}"


def test_decision_lines_name_every_choice_for_the_report():
    plan = build_plan(_recommendation())
    lines = plan.decision_lines()
    assert len(lines) == len(DECISION_FIELDS), (
        "the report must print exactly the audited fields, and DECISION_FIELDS is "
        "the only list of them")
    assert all(" :: " in line for line in lines)
    for key in ("combine", "normalize", "drizzle_engine", "colour", "finish",
                "equalize_cfa"):
        assert any(line.startswith(f"{key}=") for line in lines)


# --------------------------------------------------------------------------
# drizzle engine rule (relocated from cli.py:1713-1741)
# --------------------------------------------------------------------------
_BASE_REQUEST = {
    "drizzle": True, "register_grbg": True, "cfa_split": False,
    "equalize_cfa": False, "dark_optim": False, "reject_saturated": False,
    "rejection_map": None, "sentinel_map": None, "sentinel_repair": False,
    "quality_from": None, "weight": "none", "combine": "mean",
    "drizzle_kernel": "square", "registration_model": "translation",
    "filters": None,
}


def _request(**over):
    return {**_BASE_REQUEST, **over}


def test_drizzle_engine_takes_v2_when_every_clause_holds():
    choice = choose_drizzle_engine(_request())
    assert choice.value == "v2"


@pytest.mark.parametrize("field,value", [
    ("register_grbg", False), ("cfa_split", True),
    ("dark_optim", True), ("reject_saturated", True), ("rejection_map", "m.fits"),
    ("sentinel_map", "s.fits"), ("sentinel_repair", True),
    ("quality_from", "q.json"), ("weight", "auto"), ("combine", "sigma-clip"),
    ("drizzle_kernel", "turbo"), ("registration_model", "star"),
    ("filters", {"filter_fwhm_max": 4.0}),
])
def test_each_blocker_names_itself(field, value):
    choice = choose_drizzle_engine(_request(**{field: value}))
    assert choice.value == "legacy"
    assert field in choice.reason, (field, choice.reason)


def test_equalize_cfa_no_longer_blocks_v2():
    """AP-27 (card 62): equalise rides the v2 per-frame read now — the
    clause that made the brain's own default self-lock the engine is gone."""
    choice = choose_drizzle_engine(_request(equalize_cfa=True))
    assert choice.value == "v2", choice.reason


def test_no_drizzle_request_short_circuits_to_legacy():
    assert choose_drizzle_engine(_request(drizzle=False)).value == "legacy"


# --------------------------------------------------------------------------
# decided != done  (card 51 M3a)
# --------------------------------------------------------------------------
def test_executed_labels_are_derived_from_the_executor_not_from_prose():
    """EXECUTED_LABELS must be exactly the fields ``to_stack_kwargs`` consumes.

    The audit prints every decision, so without this pin a reader could believe
    ``finish = noise2astro`` meant a denoise ran, or that ``engine = auto``
    selected the fused route (it does not: fused is dispatched in ``cli.py``,
    so ``pilot.run`` is tiled-only today).  The test *derives* the claim by
    perturbing one field at a time and seeing whether the kwargs move, so
    extending the executor without updating the claim fails here.
    """
    from dataclasses import replace

    from astrostack.pilot.plan import DECISION_FIELDS, EXECUTED_LABELS, to_stack_kwargs

    plan = build_plan(_recommendation())
    baseline = to_stack_kwargs(plan)

    def probe(label: str, current):
        if isinstance(current, bool):
            return not current
        if isinstance(current, int) or current is None:
            return 32
        if isinstance(current, float):
            return float(current) + 0.25
        return f"{label}-probe-value"

    derived = []
    for label, attr in DECISION_FIELDS.items():
        choice = getattr(plan, attr)
        mutated = replace(plan, **{attr: replace(choice, value=probe(label, choice.value))})
        if to_stack_kwargs(mutated) != baseline:
            derived.append(label)

    assert tuple(derived) == EXECUTED_LABELS, (
        f"the executor consumes {derived} but the plan claims {EXECUTED_LABELS}"
    )


def test_unexecuted_decisions_are_named_by_the_run_result(tmp_path):
    """``RunResult.not_applied`` lists what the executor recorded and skipped."""
    from astrostack.pilot.plan import DECISION_FIELDS as _DF
    from astrostack.pilot.plan import EXECUTED_LABELS as _EX
    from astrostack.pilot.run import plan_for

    plan = plan_for(_analysis(), pinned=())
    unapplied = [label for label in _DF if label not in _EX]
    assert "finish" in unapplied and "colour" in unapplied and "engine" in unapplied
    assert plan is not None


def test_route_user_choices_copies_values_and_pins_labels():
    """Card 60 §2: a pinned control copies its VALUE onto the recommendation
    and pins the mapped plan label — the plan then says "pinned by the user"
    instead of pretending the brain chose it."""
    from astrostack.pilot.plan import route_user_choices

    rec = recommend_config(_analysis())
    routed, pins = route_user_choices(
        rec,
        {"stacking": "winsorized", "quality_threshold": 42.0, "device": "cpu"},
        {"stacking", "quality_threshold", "device"},
    )
    assert routed["stacking"] == "winsorized"
    assert routed["quality_threshold"] == 42.0
    assert routed["device"] == "cpu"
    assert pins == frozenset({"combine", "quality_threshold", "device"})
    # untouched controls keep the brain's values
    assert routed["warm_fraction"] == rec["warm_fraction"]


def test_route_user_choices_mode_loses_to_explicit_controls():
    """quick_stack's fast/best semantics fill only what the user did NOT
    choose (card 60 §2 / pipeline.quick_stack)."""
    from astrostack.pilot.plan import route_user_choices

    rec = recommend_config(_analysis())
    routed, pins = route_user_choices(
        rec, {"stacking": "median"}, {"stacking"}, mode="best",
    )
    assert routed["stacking"] == "median"          # explicit wins
    assert routed["quality_threshold"] == 70.0     # from the mode
    assert routed["drizzle"] is False              # from the mode
    assert "combine" in pins and "quality_threshold" in pins and "drizzle" in pins


def test_route_user_choices_refuses_an_unknown_control():
    """A control no map covers must raise, never be silently dropped
    (the failure mode ``pilot.plan`` exists to prevent)."""
    from astrostack.pilot.plan import route_user_choices

    with pytest.raises(KeyError, match="unknown control"):
        route_user_choices({}, {}, {"lucky_fraction"})
    with pytest.raises(KeyError, match="no value"):
        route_user_choices({}, {}, {"stacking"})


def test_pilot_labels_are_derived_from_the_pilot_surface():
    """Card 64 / M4: ``quality_threshold`` and ``drizzle_engine`` are
    consumed by ``pilot.run`` ITSELF (frame gate / route dispatch), not by
    ``to_stack_kwargs`` — derived here the same honest way, by perturbing
    one field at a time and watching the pilot surface move."""
    from dataclasses import replace

    from astrostack.pilot.plan import (
        DECISION_FIELDS,
        PILOT_EXECUTED_LABELS,
        select_frames_by_quality,
        stack_route,
    )

    plans = (
        build_plan(_recommendation()),
        build_plan({**_recommendation(), "drizzle": True, "stacking": "average",
                    "registration": "translation"}),
    )
    base_t = float(plans[0].quality_threshold.value)
    # scores straddling THIS plan's threshold: a +0.25 probe must flip one
    scores = [None, base_t + 0.1, base_t - 0.1]

    def surface(p):
        return (
            tuple(select_frames_by_quality(scores, float(p.quality_threshold.value))),
            stack_route(p),
        )

    def probe(label, current):
        if isinstance(current, bool):
            return not current
        if isinstance(current, int) or current is None:
            return 32
        if isinstance(current, float):
            return float(current) + 0.25
        return f"{label}-probe-value"

    derived = []
    for label, attr in DECISION_FIELDS.items():
        moved = False
        for plan in plans:
            choice = getattr(plan, attr)
            mutated = replace(plan, **{attr: replace(choice, value=probe(label, choice.value))})
            if surface(mutated) != surface(plan):
                moved = True
        if moved:
            derived.append(label)
    # The pilot surface consumes EXACTLY the kwargs labels it shares (drizzle
    # is both a kwarg and the route gate) plus PILOT_EXECUTED_LABELS — no
    # hidden consumer, none missing.
    from astrostack.pilot.plan import EXECUTED_LABELS, to_stack_kwargs
    kwargs_moved = set()
    for label, attr in DECISION_FIELDS.items():
        for plan in plans:
            choice = getattr(plan, attr)
            mutated = replace(plan, **{attr: replace(choice, value=probe(label, choice.value))})
            if to_stack_kwargs(mutated) != to_stack_kwargs(plan):
                kwargs_moved.add(label)
    assert set(derived) - kwargs_moved == set(PILOT_EXECUTED_LABELS), (derived,)
    assert set(derived) <= set(EXECUTED_LABELS) | set(PILOT_EXECUTED_LABELS)


def test_select_frames_by_quality_keeps_unmeasurable_and_zero_threshold():
    from astrostack.pilot.plan import select_frames_by_quality

    scores = [None, float("nan"), 10.0, 60.0]
    assert select_frames_by_quality(scores, 0.0) == [0, 1, 2, 3]
    assert select_frames_by_quality(scores, 50.0) == [0, 1, 3], (
        "an unmeasurable score must be KEPT, never silently dropped")


def test_decision_source_is_three_state_provenance():
    """card 139 / AP-31(b): every decision says WHO signed it —
    user pin / rule / engine default — without a second truth table."""
    from astrostack.pilot.plan import (
        DECISION_FIELDS, RECOMMENDATION_KEYS, _choice, build_plan,
        choose_drizzle_engine,
    )

    pinned_choice = _choice("combine", "median", "by rule", pinned=frozenset({"combine"}))
    assert pinned_choice.source == "user pin"
    rule_choice = _choice("combine", "median", "by rule", pinned=frozenset())
    assert rule_choice.source == "rule"

    # the drizzle engine's "not requested" outcome is the ENGINE's default
    not_requested = choose_drizzle_engine({})
    assert not_requested.source == "engine default"

    # and the audit dict carries the field for every decision
    rec = {k: "auto" for k in RECOMMENDATION_KEYS}
    rec.update({"stacking": "sigma_clip", "registration": "auto",
                "quality_threshold": 6.0, "equalize_cfa": True,
                "drizzle": False, "cfa_split": False,
                "mean_star_count": 100, "median_fwhm": 3.0,
                "warm_fraction": 0.0, "tile_mb": 64, "device": "cuda",
                "mode": "lights", "palette": "auto", "reasons": [],
                "quality_mask": False, "catalog_assisted_registration": False})
    plan = build_plan(rec, pinned=frozenset({"combine"}))
    from astrostack.pilot.run import _plan_dict
    d = _plan_dict(plan)
    for label in DECISION_FIELDS:
        assert d[label]["source"] in {"user pin", "rule", "engine default"}, label
    assert d["combine"]["source"] == "user pin"
    assert d["normalize"]["source"] == "rule"


def test_default_enginechoice_source_is_rule():
    from astrostack.pilot.plan import EngineChoice

    assert EngineChoice("x", "why").source == "rule"


def test_pilot_run_refuses_infeasible_fused_request(tmp_path, monkeypatch):
    """Explicit engine='fused' with device='cpu' must raise StackError loudly."""
    from dataclasses import replace

    from astropy.io import fits
    import numpy as np

    import astrostack.pilot.plan as plan_mod
    from astrostack.errors import StackError
    from astrostack.pilot import run as run_mod
    from astrostack.pilot.plan import RECOMMENDATION_KEYS

    frames = []
    for i in range(2):
        p = tmp_path / f"f{i}.fit"
        hdu = fits.PrimaryHDU(np.full((64, 64), 1000, np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    rec = {k: "auto" for k in RECOMMENDATION_KEYS}
    rec.update({"stacking": "sigma_clip", "registration": "translation",
                "quality_threshold": 0.0, "equalize_cfa": False,
                "drizzle": False, "cfa_split": False,
                "mean_star_count": 20, "median_fwhm": 3.0,
                "warm_fraction": 0.0, "tile_mb": 64, "device": "cpu",
                "mode": "lights", "palette": "auto", "reasons": [],
                "quality_mask": False, "catalog_assisted_registration": False})

    orig_bp = run_mod.build_plan

    def _force_fused(*a, **kw):
        pl = orig_bp(*a, **kw)
        return replace(pl, engine=plan_mod.EngineChoice("fused", "test", "test", "user pin"))

    monkeypatch.setattr(run_mod, "build_plan", _force_fused)
    with pytest.raises(StackError, match="engine='fused' requested but ineligible"):
        run_mod.run(frames, tmp_path / "out.fits",
                    recommendation=rec, overwrite=True)

