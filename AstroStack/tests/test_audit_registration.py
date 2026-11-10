"""audit_registration: the truth estimator must not be fooled by the pattern.

The audit exists because the phase-correlation path returns (0,0) on real
dithered frames (static sensor pattern dominates zero lag).  These tests pin
that the AUDIT's own truth is immune to that trap, so the numbers it reports
can be trusted to classify a frame as bad.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_registration.py"
_spec = importlib.util.spec_from_file_location("audit_registration", SCRIPT)
audit = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(audit)


def _scene(seed: int = 7, size: int = 512, n_stars: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 1000.0)
    for _ in range(n_stars):
        y, x = rng.uniform(15, size - 15), rng.uniform(15, size - 15)
        amp = rng.uniform(300, 3000)
        img += amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.5 ** 2))
    img += rng.normal(0.0, 3.0, img.shape)
    return img.astype(np.float64)


def _static_pattern(size: int = 512, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 30.0, (size, size))


def _shift(img, dy, dx):
    from scipy.ndimage import shift as nd_shift
    return nd_shift(img, (dy, dx), order=3, mode="nearest")


@pytest.mark.parametrize("dy,dx", [(-39.0, -26.0), (-17.0, 20.0), (12.0, -8.0)])
def test_truth_is_immune_to_a_static_pattern(dy, dx):
    base = _scene()
    pattern = _static_pattern()
    ref_stars = audit.star_peaks(base + pattern)
    mov_stars = audit.star_peaks(_shift(base, dy, dx) + pattern)
    truth_dy, truth_dx, votes = audit.truth_shift(ref_stars, mov_stars)
    assert votes >= 10
    assert abs(truth_dy - dy) <= 0.5, f"dy {truth_dy:.2f} vs {dy}"
    assert abs(truth_dx - dx) <= 0.5, f"dx {truth_dx:.2f} vs {dx}"


def test_truth_is_zero_for_identical_frames():
    stars = audit.star_peaks(_scene())
    truth_dy, truth_dx, _ = audit.truth_shift(stars, stars.copy())
    assert abs(truth_dy) <= 0.5 and abs(truth_dx) <= 0.5


def test_match_fraction_peaks_at_the_true_shift():
    base = _scene()
    ref_stars = audit.star_peaks(base)
    mov_stars = audit.star_peaks(_shift(base, 8.0, -11.0))
    at_truth = audit.match_fraction(ref_stars, mov_stars, 8.0, -11.0)
    at_zero = audit.match_fraction(ref_stars, mov_stars, 0.0, 0.0)
    assert at_truth > at_zero
    assert at_truth > 0.8


def test_summary_counts_bad_frames():
    rows = [{"frame": "a", "err_px": 0.1}, {"frame": "b", "err_px": 4.0},
            {"frame": "c", "err_px": 0.9}]
    summary = audit.summarise(rows, 1.0)
    assert summary["n_frames"] == 3
    assert summary["n_err_gt_1.0px"] == 1
    assert summary["bad_frames"] == ["b"]
    assert summary["err_max"] == 4.0
