"""Rules tests for the AI auto-config recommender."""

import numpy as np

from astrostack.ai.agent import recommend_config


def _analysis(**overrides):
    base = {
        "n_files": 30,
        "n_lights": 30,
        "has_bias": True,
        "has_dark": True,
        "has_flat": False,
        "shape": [3840, 2160],
        "mean_quality": 50.0,
        "median_snr": 25.0,
        "median_fwhm": 3.0,
        "mean_star_count": 40,
        "quality_scores": [50.0] * 10,
        "files": [{"filter": ""} for _ in range(30)],
    }
    base.update(overrides)
    return base


def _resolves_to_star_today(rec):
    """Both routes that consume the recommendation, asserted to reach ``star``.

    Card 52 removed the hardcoded ``registration = "star"`` (AP-7). The guarantee
    these tests used to pin -- "a normal broadband session registers on stars" --
    did not disappear, it moved: the RAM engine maps ``auto`` to STAR_BASED
    because the A/B measured AUTO losing 18 % of peak/sky there, and the plan
    maps ``auto`` through ``registration.model``, which refuses ``translation``
    until a resolution-vs-smear bound has been measured (AP-7b). Asserting the
    route's *result* instead of the token is what keeps these tests honest.
    """
    from astrostack.ai.agent import _registration_method_for_ram
    from astrostack.integration.pipeline import RegistrationMethod
    from astrostack.pilot.plan import build_plan

    ram = _registration_method_for_ram(rec["registration"], None)
    plan_value = build_plan(rec).registration_model.value
    return ram is RegistrationMethod.STAR_BASED and plan_value == "star"


def test_broadband_widefield_defaults():
    rec = recommend_config(_analysis(n_files=60, n_lights=60))
    assert rec["stacking"] == "sigma_clip"
    assert rec["registration"] == "auto"          # card 52: no constant
    assert _resolves_to_star_today(rec)           # ...and it still lands on star
    assert rec["cfa_split"] is False
    assert rec["warm_fraction"] == 0.0      # card 53: never guess on sky noise
    assert rec["mode"] == "balanced"
    # Frame/star counts do not prove sub-pixel dither diversity.
    assert rec["drizzle"] is False


def test_narrowband_filter_enables_cfa_split():
    files = [{"filter": "Ha"} for _ in range(30)]
    rec = recommend_config(_analysis(files=files))
    assert rec["cfa_split"] is True


def test_sparse_stars_keep_star_registration():
    """A star-poor session must still register on stars, not on a bare phase peak.

    The mechanism changed at card 52 (the token is ``auto`` now), the requirement
    did not: sparse fields are exactly where an unrepaired translation does the
    most damage, and both routes still answer ``star``.
    """
    rec = recommend_config(_analysis(mean_star_count=5))
    assert rec["registration"] == "auto"
    assert _resolves_to_star_today(rec)


def test_low_snr_does_not_raise_warm_repair():
    """Card 53 / lesson S28: the old rule was backwards.

    It raised warm_fraction as median SNR fell, which repaired the noise tail
    (1.78 % of a real frame) and cost fwhm +14.6 %, detections -50 %.
    Low SNR is the reason to be MORE conservative, not less.
    """
    for snr in (1.0, 5.0, 15.0, 40.0, 200.0):
        assert recommend_config(_analysis(median_snr=snr))["warm_fraction"] == 0.0, (
            f"median_snr={snr}: warm repair must stay off — a per-frame "
            f"statistic cannot separate warm sites from the noise tail"
        )


def test_quality_spread_sets_threshold():
    rec = recommend_config(_analysis(mean_quality=60.0, quality_scores=[60, 40, 55, 70, 45, 65, 50, 75, 35, 60]))
    assert rec["quality_threshold"] >= 20.0
    # uniform quality -> 80% of mean
    rec2 = recommend_config(_analysis(mean_quality=50.0, quality_scores=[50.0] * 10))
    assert rec2["quality_threshold"] == 40.0


def test_low_scoring_dataset_keeps_threshold_below_mean():
    # A dataset scoring ~10-12 must keep a threshold BELOW the mean so
    # frames pass — the old absolute floor of 20 rejected everything.
    rec = recommend_config(
        _analysis(mean_quality=12.0, median_snr=10.0,
                  quality_scores=[11.5, 12.0, 11.8, 12.2, 11.9,
                                  12.1, 11.7, 12.3, 11.6, 12.0])
    )
    assert rec["quality_threshold"] < 12.0
    assert rec["quality_threshold"] > 0.0


def test_small_set_uses_median_and_no_threshold():
    rec = recommend_config(_analysis(n_files=4, n_lights=4, quality_scores=[]))
    assert rec["stacking"] == "median"
    assert rec["quality_threshold"] == 0.0
    assert rec["mode"] == "best"


def test_huge_set_switches_to_fast_mode_and_drizzle():
    rec = recommend_config(
        _analysis(n_files=200, n_lights=200, mean_quality=70.0, dithered=True)
    )
    assert rec["mode"] == "fast"
    assert rec["drizzle"] is True


def test_drizzle_requires_dither_evidence():
    rec = recommend_config(
        _analysis(n_files=30, n_lights=30, dithered=False)
    )
    assert rec["drizzle"] is False
    rec = recommend_config(
        _analysis(n_files=30, n_lights=30, dithered=True)
    )
    assert rec["drizzle"] is True


def test_cfa_equalisation_is_on_without_a_flat_and_off_with_one():
    """Card 54 / AP-18: the measured cure for delta_e_sky, gated on calibration.

    Measured with the card-50 harness on the same frames, both sides at defaults:
    delta_e_sky 1.243 -> 0.0795 (Helix LP) and 1.739 -> 0.2551 (M45), fwhm
    unchanged (3.4734 -> 3.4720), snr +1..+3 %.  A master flat already carries the
    channel response, so with one present the brain must stop guessing.
    """
    rec = recommend_config(_analysis())
    assert rec["equalize_cfa"] is True
    assert any("equaliz" in r.lower() or "equalisation" in r.lower()
               for r in rec["reasons"]), "the decision must be reported, not implicit"

    with_flat = _analysis()
    with_flat["has_flat"] = True
    assert recommend_config(with_flat)["equalize_cfa"] is False


def test_cfa_equalisation_never_runs_in_cfa_split_mode():
    """Hazard guard (card 54): with cfa_split, each Bayer class IS a different
    filter — equalising the classes to the green level would delete exactly the
    signal that mode exists to separate.  Narrowband must switch it off."""
    rec = recommend_config(_analysis(files=[{"filter": "Ha 7nm", "path": "x.fit"}]))
    assert rec["cfa_split"] is True
    assert rec["equalize_cfa"] is False, (
        "equalise + cfa_split would flatten the per-filter planes to one level")
    assert any("cfa_split" in r for r in rec["reasons"]), "the refusal must be reported"
