"""Card 89 — per-frame colour-class MAD floors for the cosmetic gates.

The S27-remainder root cause (card 88 s2c): `cosmetic_correction`'s
colour-class MAD floor was computed FROM THE WINDOW and clamped the
hot/warm thresholds (`same_mad = max(same_mad, class_floor)`), so the
thresholds moved with the tile geometry and borderline pixels flipped
(39.7k px of 24.9 M between `tile_mb` 64 and 16 on the star path).

The floors are now per-FRAME statistics (`_class_mads_from`, whole-frame)
supplied by the caller — the screening pass computes them on its own read
(Chronos D4) and a lazy per-frame provider covers the rest.  Pinned here
(CPU):

- `_class_mads_from` golden values;
- `cosmetic_correction(class_mads=...)` is bit-exact against the
  window-local computation when the supplied floors equal it;
- THE CONTRACT: with shared per-frame floors, two overlapping windows
  repair their shared pixels IDENTICALLY (max |d| = 0); with the old
  window-local floors the same windows disagree — the disease itself,
  pinned as the negative case.
"""
from __future__ import annotations

import numpy as np

from astrostack.cosmetic import _class_mads_from, cosmetic_correction


def test_class_mads_from_golden_values():
    arr = np.zeros((4, 4), dtype=np.float32)
    arr[0::2, 0::2] = 100.0                       # class (0,0): constant
    arr[0::2, 1::2] = np.array([[10.0, 20.0], [30.0, 40.0]])
    arr[1::2, 0::2] = 7.0                         # class (1,0): constant
    arr[1::2, 1::2] = np.array([[0.0, 0.0], [0.0, 100.0]])
    got = _class_mads_from(arr)
    assert got.shape == (2, 2)
    assert got[0, 0] == 0.0 and got[1, 0] == 0.0 and got[1, 1] == 0.0
    # class (0,1): {10,20,30,40} -> median 25, |dev| {15,5,5,15}, MAD 10
    assert got[0, 1] == np.float32(10.0 * 1.4826)


def test_supplied_floors_equal_the_window_computation_bit_exact():
    rng = np.random.default_rng(3)
    arr = (1000.0 + rng.normal(0.0, 12.0, (64, 64))).astype(np.float32)
    floors = _class_mads_from(arr)
    ref, _ = cosmetic_correction(arr, sigma=8.0, warm_fraction=0.35)
    got, _ = cosmetic_correction(
        arr, sigma=8.0, warm_fraction=0.35, class_mads=floors)
    assert np.array_equal(got, ref, equal_nan=True)


def test_shared_floors_make_overlapping_windows_agree_exactly():
    """THE contract (tile-invariance at unit level): with per-frame floors
    two overlapping windows repair their shared pixels identically; with
    window-local floors they disagree (the pinned disease)."""
    rng = np.random.default_rng(11)
    frame = (1000.0 + rng.normal(0.0, 12.0, (96, 96))).astype(np.float32)
    # a high-noise block that dominates window B's classes (56 % of win_b)
    # but not window A's (25 %) nor the whole frame (25 %) — it diverges
    # the two windows' LOCAL floors exactly like tile geometry does
    frame[32:80, 32:80] = (
        1000.0 + rng.normal(0.0, 60.0, (48, 48))).astype(np.float32)
    frame[40, 30] += 120.0     # warm-ish site inside the shared interior
    floors = _class_mads_from(frame)

    win_a = frame[0:64, 0:64]
    win_b = frame[16:80, 16:80]

    fix_a, _ = cosmetic_correction(
        win_a, sigma=8.0, warm_fraction=0.35, class_mads=floors)
    fix_b, _ = cosmetic_correction(
        win_b, sigma=8.0, warm_fraction=0.35, class_mads=floors)
    a_sub = fix_a[16:48, 16:48]   # frame[16:48, 16:48]
    b_sub = fix_b[0:32, 0:32]    # the same pixels
    assert np.array_equal(a_sub, b_sub, equal_nan=True), (
        "shared pixels must be repaired identically with per-frame floors"
    )

    # negative case — the pinned disease: window-local floors disagree
    old_a, _ = cosmetic_correction(win_a, sigma=8.0, warm_fraction=0.35)
    old_b, _ = cosmetic_correction(win_b, sigma=8.0, warm_fraction=0.35)
    assert not np.array_equal(old_a[16:48, 16:48], old_b[0:32, 0:32]), (
        "window-local floors are expected to disagree — if this ever "
        "passes, the disease is gone and this negative case can be retired"
    )