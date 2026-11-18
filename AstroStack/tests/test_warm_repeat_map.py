"""Card 70 / AP-24: the warm repeat-site map — noise does not repeat.

The card 53 rule in code: a site flagged in >= 75 % of the frames at the
same DETECTOR coordinate is thermal (measured: 845 sites / 8 frames =
1.0e-4 of the frame area; noise never repeats, stars drift with the
dither).  Pins: the rule's boundaries, its premises (dither guard), and
the site repair through ``cosmetic_correction(site_map=...)`` — which
rides the CPU reference path only, so the four kernel copies of the
detection rule are untouched.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.cosmetic import (
    REPEAT_MAP_MIN_FRAMES,
    cosmetic_correction,
    repeat_site_map,
    warm_excess_flags,
    warm_site_map_from_frames,
)


# ------------------------------------------------------------- pure rule


def _noise_flags(rng, n=8, shape=(64, 64), p=0.02):
    return [rng.random(shape) < p for _ in range(n)]


def test_fixed_sites_recovered_and_noise_never_repeats():
    rng = np.random.default_rng(41)
    sites = [(10, 20), (33, 44)]
    flags = _noise_flags(rng, n=8)
    for f in flags:
        for y, x in sites:
            f[y, x] = True
    site_map, stats = repeat_site_map(flags)
    assert site_map[10, 20] and site_map[33, 44]
    assert int(site_map.sum()) == 2, "noise flags must never reach 75 %"
    assert stats["n_sites"] == 2 and stats["n_frames"] == 8
    assert stats["density"] == pytest.approx(2 / (64 * 64))


def test_boundary_is_exactly_seventyfive_percent():
    flags = [np.zeros((8, 8), bool) for _ in range(4)]
    for f in flags[:3]:
        f[4, 4] = True          # 3 of 4 = 75 % exactly -> kept (>=)
    flags[0][1, 1] = True        # 1 of 4 -> dropped
    site_map, _ = repeat_site_map(flags)
    assert site_map[4, 4]
    assert not site_map[1, 1]


def test_drifting_stars_never_alias_as_warm_sites():
    """The rule's premise: stars drift with the dither."""
    flags = []
    for i in range(8):
        f = np.zeros((64, 64), bool)
        f[10 + 2 * i:13 + 2 * i, 10:13] = True   # a star footprint moving
        flags.append(f)
    site_map, stats = repeat_site_map(flags)
    assert stats["n_sites"] == 0
    assert not site_map.any()


def test_pure_guards():
    with pytest.raises(ValueError):
        repeat_site_map([])
    with pytest.raises(ValueError):
        repeat_site_map([np.zeros((4, 4), bool), np.zeros((5, 5), bool)])
    with pytest.raises(ValueError):
        repeat_site_map([np.zeros((4, 4), bool)], min_fraction=0.0)


# --------------------------------------------------------- site repair


def _frame_with_hot(rng, shape=(64, 64), hot=((20, 30),)):
    m = 1200 + rng.normal(0, 30, shape)
    for y, x in hot:
        m[y, x] += 2000
    return m.astype(np.float32)


def test_warm_excess_flags_finds_a_planted_hot_site():
    rng = np.random.default_rng(7)
    flags = warm_excess_flags(_frame_with_hot(rng))
    assert flags[20, 30]
    assert int(flags.sum()) <= 5, "a clean frame flags almost nothing"


def test_site_map_repair_touches_only_the_mapped_pixels():
    rng = np.random.default_rng(8)
    mosaic = _frame_with_hot(rng, hot=())
    # a MARGINAL warm site: ~5 robust sigma — escapes the per-frame hot
    # rule (8 sigma) with warm_fraction=0, and is exactly the population
    # card 53 §5 says only repetition can find
    mosaic[20, 30] += 150.0
    site_map = np.zeros(mosaic.shape, bool)
    site_map[20, 30] = True
    _fixed0, mask0 = cosmetic_correction(mosaic, sigma=8.0)
    fixed, mask = cosmetic_correction(mosaic, sigma=8.0, site_map=site_map)
    assert not mask0[20, 30], "the marginal site must escape the per-frame rule"
    assert mask[20, 30]
    extra = mask & ~mask0
    assert extra[20, 30] and int(extra.sum()) == 1, (
        "the map must add exactly its own site, nothing else")
    # same-colour median semantics: the repair equals the gate's own repair
    ys, xs = np.mgrid[-2:3, -2:3]
    keep = ((np.abs(ys) + np.abs(xs)) > 0) & ((ys % 2 == 0) & (xs % 2 == 0))
    neigh = [mosaic[20 + dy, 30 + dx] for dy, xs_ in zip(ys[keep], xs[keep])
             for dx in [xs_] if 0 <= 20 + dy < 64 and 0 <= 30 + dx < 64]
    assert fixed[20, 30] == pytest.approx(float(np.median(neigh)), abs=1e-3)


def test_site_map_shape_mismatch_raises():
    with pytest.raises(ValueError):
        cosmetic_correction(np.zeros((64, 64), np.float32),
                            site_map=np.zeros((32, 32), bool))


# ------------------------------------------------------- session entry


def test_session_guards_premise_and_size(tmp_path):
    from astrostack.errors import StackError

    frames = []
    for i in range(3):
        p = tmp_path / f"f{i}.fit"
        np.save(p, np.zeros((8, 8)))          # reader is caller-supplied
        frames.append(p)
    with pytest.raises(StackError, match=">= 4 frames"):
        warm_site_map_from_frames(frames, np.load, shifts=[(0, 0)] * 3)
    for i in range(3, 5):
        p = tmp_path / f"f{i}.fit"
        np.save(p, np.zeros((8, 8)))
        frames.append(p)
    with pytest.raises(StackError, match="no measurable dither"):
        warm_site_map_from_frames(frames, np.load, shifts=[(0, 0)] * 5)


def test_session_map_recovers_the_planted_site(tmp_path):
    rng = np.random.default_rng(11)
    frames, shifts = [], []
    for i in range(6):
        dy, dx = 0, 3 * i
        m = np.zeros((64, 64), np.float32)
        m += 1200 + rng.normal(0, 30, (64, 64))
        # a drifting star
        yy, xx = np.mgrid[0:64, 0:64]
        m += 2500 * np.exp(-(((yy - (30 + dy)) ** 2 + (xx - (30 + dx)) ** 2) / 8))
        m[50, 50] += 1500 + rng.normal(0, 30)   # the warm site: fixed, marginal
        p = tmp_path / f"f{i}.npy"
        np.save(p, m)
        frames.append(p)
        shifts.append((dy, dx))
    site_map, stats = warm_site_map_from_frames(frames, np.load, shifts=shifts)
    assert site_map[50, 50], "the repeating warm site must be mapped"
    assert stats["n_sites"] == 1, site_map.sum()
