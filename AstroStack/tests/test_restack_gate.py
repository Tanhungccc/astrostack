"""restack_master_v3 gate: saturated fields are gated on star counts.

Measured 2026-11-10: M87 single frames have ~3.5M px > 2000 (saturated
galaxy core) and every MilkyWay frame is 100% > 2000 (sky glow), so
"max >= 0.85 x single frame" and "count>2000 >= 0.5 x single" are
meaningless there. The number of 6-sigma point sources still says whether
the stack kept its stars.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "restack_master_v3.py"
_spec = importlib.util.spec_from_file_location("restack_master_v3", SCRIPT)
restack = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(restack)


def _stats(**kw):
    base = {
        "sky_level": 1200.0, "sigma_image_mad": 12.0, "sigma_highpass_mad": 3.0,
        "max_adu": 4000.0, "count_gt_2000": 100, "count_saturated": 0,
        "star_count": 200, "frame_pixels": 100_000,
    }
    base.update(kw)
    return base


def test_normal_field_uses_peak_and_area():
    ref = _stats()
    ok, problems = restack._gate(ref, _stats(max_adu=3000.0), 100)
    assert not ok and any("max ratio" in p for p in problems)


def test_normal_field_passes_at_full_levels():
    # A correct stack: high-pass sigma falls as 1/sqrt(N) and stars survive.
    ref = _stats()
    ok, problems = restack._gate(ref, _stats(sigma_highpass_mad=0.3), 100)
    assert ok, problems


def test_saturated_field_switches_to_star_counts():
    ref = _stats(count_gt_2000=60_000, count_saturated=5_000, star_count=200)
    # A star-preserving stack whose max dropped (core averages down) must pass.
    ok, problems = restack._gate(
        ref, _stats(max_adu=900.0, count_gt_2000=10, star_count=190), 400)
    assert ok, problems


def test_saturated_field_still_detects_star_loss():
    ref = _stats(count_gt_2000=60_000, count_saturated=5_000, star_count=200)
    ok, problems = restack._gate(
        ref, _stats(max_adu=900.0, count_gt_2000=10, star_count=20), 400)
    assert not ok
    assert any("star-count ratio" in p for p in problems)


def test_saturated_reference_without_stars_is_loud():
    ref = _stats(count_gt_2000=90_000, count_saturated=5_000, star_count=3)
    ok, problems = restack._gate(ref, _stats(star_count=3), 10)
    assert not ok
    assert any("cannot gate" in p for p in problems)


def test_star_count_is_measured_on_the_high_pass():
    import numpy as np

    rng = np.random.default_rng(5)
    img = np.full((256, 256), 1000.0, dtype=np.float32)
    img += rng.normal(0.0, 3.0, img.shape).astype(np.float32)
    yy, xx = np.mgrid[0:256, 0:256]
    for y, x in ((40, 50), (120, 80), (200, 190)):
        img += 2500.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.2 ** 2))
    stats = restack._stats(img)
    assert stats["star_count"] >= 3


def test_stale_registration_cache_is_cleared(tmp_path):
    """A registration fix must not be defeated by the persisted shift cache."""
    (tmp_path / ".astrostack-abc.registration.json").write_text("{}")
    (tmp_path / ".astrostack-def.work.dat").write_text("x")
    (tmp_path / "keep_me.fits").write_text("fits")
    removed = restack.clear_stale_registration_cache(tmp_path)
    assert len(removed) == 2
    assert (tmp_path / "keep_me.fits").exists()
    assert not list(tmp_path.glob("*.registration.json"))
    assert not list(tmp_path.glob("*.work.dat"))
