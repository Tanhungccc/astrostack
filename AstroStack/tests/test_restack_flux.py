"""compare_star_flux: apertures from the reference, flux measured in both.

The gate question is "did the stack keep the star light". Peak collapses
whenever registration is imperfect, so the number must come from apertures
placed on the REFERENCE and measured in both images (re-detecting stars in
the master finds different, smeared peaks and biases the ratio).

These are analytic anchors: copying the reference must give exactly 1.0, and
scaling every star's amplitude must give that scale back.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "restack_master_v3.py"
_spec = importlib.util.spec_from_file_location("restack_master_v3", SCRIPT)
restack = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(restack)

STARS = ((40.0, 50.0), (90.0, 120.0), (150.0, 60.0), (200.0, 180.0), (60.0, 200.0))
PSF_SIGMA = 1.6


def _scene(scale: float = 1.0, seed: int = 4, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 1200.0, dtype=np.float64)
    for index, (y, x) in enumerate(STARS):
        amp = (4000.0 + 1500.0 * index) * scale
        img += amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * PSF_SIGMA ** 2))
    return (img + rng.normal(0.0, 3.0, img.shape)).astype(np.float64)


def test_identical_images_give_ratio_one():
    ref = _scene()
    result = restack.compare_star_flux(ref, ref.copy())
    assert result["flux_n"] >= 5
    assert result["flux_ratio"] == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("scale", [0.8, 0.5, 0.25])
def test_flux_scale_is_recovered(scale):
    ref = _scene()
    master = _scene(scale=scale)
    result = restack.compare_star_flux(ref, master)
    assert result["flux_ratio"] == pytest.approx(scale, abs=0.05)


def test_star_depleted_master_reports_near_zero():
    ref = _scene()
    blank = np.full_like(ref, 1200.0)
    result = restack.compare_star_flux(ref, blank)
    assert result["flux_ratio"] is not None
    assert result["flux_ratio"] < 0.05


def test_no_stars_in_reference_is_pending_not_zero():
    flat = np.full((128, 128), 1200.0)
    flat += np.random.default_rng(0).normal(0.0, 3.0, flat.shape)
    result = restack.compare_star_flux(flat, flat.copy())
    assert result["flux_ratio"] is None
    assert result["flux_n"] == 0


def test_gate_fails_below_half_flux():
    """A master that keeps 30% of the star light must FAIL the gate."""
    ref = {"sky_level": 1200.0, "sigma_image_mad": 12.0, "sigma_highpass_mad": 3.0,
           "max_adu": 4000.0, "count_gt_2000": 100, "count_saturated": 0,
           "star_count": 100, "frame_pixels": 100_000}
    master = dict(ref, sigma_highpass_mad=0.2)
    flux = {"flux_ratio": 0.3, "flux_n": 60, "ref_flux": 1.0e6, "master_flux": 3.0e5}
    ok, problems = restack._gate(ref, master, 100, flux=flux)
    assert not ok
    assert any("star flux ratio" in p for p in problems)


def test_gate_passes_with_good_flux():
    ref = {"sky_level": 1200.0, "sigma_image_mad": 12.0, "sigma_highpass_mad": 3.0,
           "max_adu": 4000.0, "count_gt_2000": 100, "count_saturated": 0,
           "star_count": 100, "frame_pixels": 100_000}
    master = dict(ref, sigma_highpass_mad=0.2)
    flux = {"flux_ratio": 0.92, "flux_n": 60, "ref_flux": 1.0e6,
            "master_flux": 9.2e5}
    ok, problems = restack._gate(ref, master, 100, flux=flux)
    assert ok, problems
