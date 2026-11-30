"""Card 68 / AP-16: the post-process policy — measured choices with reasons.

Single source of truth: ``pilot.plan.recommend_postprocess`` feeds BOTH the
plan's ``colour``/``finish`` decisions and the doors' ``ServiceOptions``
mapping, so the audit and the pixels cannot drift apart (S31).  What is
pinned here: every choice and its reason, the plan derivation, and the
agent-door consistency (the summary's postprocess block agrees with the
services actually requested).
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.pilot.plan import (
    RL_ITERS_DEFAULT,
    STAR_WB_MIN_STARS,
    recommend_postprocess,
)


# ------------------------------------------------------------------ pure


def test_colour_choice_and_reason_defaults_off_standalone():
    """Standalone color_calibrate is OFF by default (WB runs inside auto_finish)."""
    on = recommend_postprocess({"mean_star_count": STAR_WB_MIN_STARS + 5})
    assert on["colour"][0] == "none"
    assert "auto_finish" in on["colour"][1]
    off = recommend_postprocess({"mean_star_count": STAR_WB_MIN_STARS - 1})
    assert off["colour"][0] == "none"
    assert "auto_finish" in off["colour"][1]


def test_rl_follows_the_brains_measured_fwhm_rule():
    """deconv_method is produced-and-dropped no more (card 51 §1)."""
    on = recommend_postprocess({"deconv_method": "richardson_lucy",
                                "fwhm": 5.2})
    assert on["rl"][0] == RL_ITERS_DEFAULT
    assert "fwhm" in on["rl"][1]
    off = recommend_postprocess({"deconv_method": "none", "fwhm": 2.1})
    assert off["rl"][0] is None
    assert "artifacts" in off["rl"][1]
    # unmeasured PSF: never guess
    unk = recommend_postprocess({})
    assert unk["rl"][0] is None


def test_finish_is_always_on_and_every_choice_has_a_reason():
    post = recommend_postprocess({"mean_star_count": 50, "fwhm": 6.0,
                                  "deconv_method": "richardson_lucy",
                                  "denoise_method": "noise2astro"})
    assert post["finish"][0] == "noise2astro", (
        "the acceptance demands output that needs no manual finishing")
    assert set(post) == {"colour", "finish", "rl", "denoise", "stretch"}
    for name, (value, reason) in post.items():
        assert reason, f"{name} has no reason"
        assert value is not None or name == "rl"


# ------------------------------------------------------- single source


def test_the_plan_decisions_come_from_the_policy():
    from astrostack.ai.agent import recommend_config
    from astrostack.pilot.plan import build_plan

    rec = recommend_config({"n_lights": 20, "mean_star_count": 20.0,
                            "median_snr": 25.0, "mean_quality": 55.0,
                            "quality_scores": [55.0] * 20, "files": [],
                            "shape": [64, 64], "median_fwhm": 5.0})
    plan = build_plan(rec)
    post = recommend_postprocess(rec)
    assert plan.colour.value == post["colour"][0]
    assert plan.colour.reason == post["colour"][1]
    assert plan.finish.value == post["finish"][0]
    assert plan.finish.reason == post["finish"][1]
    assert plan.deconv.value == post["rl"][0]
    assert plan.deconv.reason == post["rl"][1]


# ------------------------------------------------------- the door


def _session(tmp_path, n=4):
    rng = np.random.default_rng(23)
    session = tmp_path / "in"
    session.mkdir()
    yy, xx = np.mgrid[0:96, 0:96]
    frames = []
    for i in range(n):
        arr = 1200 + rng.normal(0, 30, (96, 96))
        for cy, cx in ((24, 30), (48, 60), (70, 20)):
            arr = arr + 2500 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0))
        hdu = fits.PrimaryHDU(data=arr.clip(0, 65535).astype(np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        p = session / f"f_{i:03d}.fit"
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    return session, frames


def test_agent_door_reports_every_choice_with_its_reason(tmp_path):
    from astrostack.ai.agent import AstroStackAgent

    session, _frames = _session(tmp_path)
    summary = AstroStackAgent().auto_process(
        session, tmp_path / "out", on_self_check="record")
    assert summary["status"] == "ok", summary.get("error")
    post = summary["postprocess"]
    assert set(post) == {"colour", "finish", "rl", "denoise", "stretch"}
    for name, entry in post.items():
        assert entry["reason"], f"{name} has no reason in the summary"
    # consistency, not a value pin: the service actually requested must match
    # the policy's choice (one source of truth, S31).
    s = summary["services"]
    assert (s["color_cal"] is not None) == (post["colour"]["value"] == "star_wb")
    assert bool(s["finish_path"]) == (post["finish"]["value"] == "noise2astro")
