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
    routed_by_hand = {
        "mode", "stacking", "registration", "quality_threshold", "warm_fraction",
        "cfa_split", "palette", "drizzle", "drizzle_cfa",
        "catalog_assisted_registration", "device", "tile_mb", "denoise_method",
        "reasons",
    }
    assert set(rec) == routed_by_hand | set(DEFERRED_KEYS)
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


def test_registration_star_is_carried_honestly_and_explains_the_drizzle_loop():
    """recommend_config hardcodes registration="star" (agent.py:472), and "star"
    is one of the drizzle-v2 blockers — so whenever drizzle *is* recommended,
    following the registration default silently keeps the structure-invariant
    engine out of reach.  The Plan must state that, not hide it behind a bool.
    """
    rec = _recommendation()
    assert rec["registration"] == "star"            # the upstream hardcode
    rec["drizzle"] = True                           # the case the loop applies to
    plan = build_plan(rec)
    assert plan.registration_model.value == "star"
    assert "hardcoded" in plan.registration_model.reason
    assert plan.drizzle_engine.value == "legacy"
    assert "registration_model" in plan.drizzle_engine.reason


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
    assert len(lines) == 14
    assert all(" :: " in line for line in lines)
    for key in ("combine", "normalize", "drizzle_engine", "colour", "finish"):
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
    ("register_grbg", False), ("cfa_split", True), ("equalize_cfa", True),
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


def test_no_drizzle_request_short_circuits_to_legacy():
    assert choose_drizzle_engine(_request(drizzle=False)).value == "legacy"
