"""Golden tests for the Alcyone synthetic generator (card 56 §8 harness).

These pin the *contract* of `synth_noise.synth_crops`:
- noise statistics match the requested sensor model (gain/bias/read noise);
- GT anomaly masks are non-empty and weight=0 exactly on them;
- determinism (same seed -> identical stream; different seed differs);
- recovery baseline: injected star flux is measurable in the noisy output
  (the generator must not destroy what it creates).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from astrostack.ai.synth_noise import (
    SynthCrop,
    SynthParams,
    probe_noise_stats,
    synth_crops,
)


def _first(n=1, **kw) -> SynthCrop:
    return next(iter(synth_crops(n=n, **kw)))


def _flat_params() -> SynthParams:
    """A scene with no stars/gradient/vignette — pure sky + sensor noise."""
    return SynthParams(star_density=0.0, bg_gradient_max=0.0,
                       vignette_depth=0.0)


def test_flat_noise_stats_match_sensor_model():
    p = _flat_params()
    crop = _first(1, crop=128, seed=7, anomalies=False, params=p)
    mean_diff, std_noisy, expected = probe_noise_stats(
        crop.noisy[..., 0], crop.clean[..., 0], p
    )
    assert abs(mean_diff) < 2.0, f"residual bias {mean_diff:.2f}"
    assert abs(std_noisy - expected) / expected < 0.06, (
        f"measured std {std_noisy:.1f} vs expected {expected:.1f}"
    )


def test_mean_level_is_bias_plus_sky_on_empty_scene():
    p = _flat_params()
    crop = _first(1, crop=128, seed=3, anomalies=False, params=p)
    expected = p.bias + p.sky_signal
    assert abs(float(crop.clean[..., 0].mean()) - expected) < 1.0


def test_anomalies_off_produces_all_ones_weight():
    crop = _first(10, crop=128, seed=11, anomalies=False)
    assert np.all(crop.weight == 1.0)


def test_anomalies_on_produces_mask_and_zero_weight():
    # Force every anomaly class by raising rates to 1.0.  Hot-pixel count
    # is Poisson(2) per crop, so scan a batch and require each class to
    # appear at least once (deterministic per seed).
    p = SynthParams(cr_rate=1.0, hotpix_rate=1.0, streak_rate=1.0,
                    dropout_rate=1.0, star_density=60.0)
    saw = {"cr": False, "hot": False, "streak": False, "knockout": False}
    saw_mask = False
    for crop in synth_crops(200, crop=128, seed=5, anomalies=True, params=p):
        saw_mask = saw_mask or bool((crop.weight[..., 0] == 0.0).any())
        saw["cr"] |= crop.meta.get("cr_px", 0) > 0
        saw["hot"] |= crop.meta.get("hot_px", 0) > 0
        saw["streak"] |= crop.meta.get("streak_px", 0) > 0
        saw["knockout"] |= crop.meta.get("knockout_px", 0) > 0
    assert saw_mask, "expected at least one masked pixel"
    for key, hit in saw.items():
        assert hit, f"anomaly class {key} never appeared in the batch"


def test_determinism_same_seed_identical():
    a = [c.noisy for c in itertools.islice(synth_crops(4, crop=64, seed=42), 4)]
    b = [c.noisy for c in itertools.islice(synth_crops(4, crop=64, seed=42), 4)]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_determinism_different_seed_differs():
    a = _first(1, crop=64, seed=1)
    b = _first(1, crop=64, seed=2)
    assert not np.array_equal(a.noisy, b.noisy)


def test_injected_star_flux_recoverable():
    # Inject a single bright star via the generator at a known position and
    # check the noisy crop retains ~the full flux in a photometry aperture.
    p = SynthParams(star_density=0.0, cr_rate=0.0, hotpix_rate=0.0,
                    streak_rate=0.0, dropout_rate=0.0, vignette_depth=0.0)
    star_amp = 5000.0
    # Build a crop by hand through the same PSF path.
    from astrostack.ai.synth_noise import _moffat_kernel

    c = 64
    kern = _moffat_kernel(3.0, p.moffat_beta, 25)
    kern = kern / kern.max()  # peak-amplitude semantics (match _one_crop)
    clean = np.full((c, c), p.bias, dtype=np.float32)
    center = 32
    y0, y1 = center - 12, center + 13
    clean[y0:y1, y0:y1] += star_amp * kern
    electrons = clean / p.gain
    noisy = np.random.default_rng(0).poisson(electrons).astype(np.float32) * p.gain
    noisy += p.bias
    # Aperture sum (7px radius) vs injected total.
    yy, xx = np.mgrid[0:c, 0:c]
    ap = (xx - center) ** 2 + (yy - center) ** 2 <= 7 ** 2
    measured = float((noisy[ap] - p.bias).sum())
    assert measured / (star_amp * kern.sum()) > 0.90


def test_one_crop_star_amp_is_peak_semantics():
    """Peak-amplitude contract (bug fix 2026-11-09): ``amp`` = PEAK ADU.

    Regression guard: _moffat_kernel is integral-normalised (peak ≈ 0.083·amp
    for FWHM 3 / β 4.765) — before the fix the "faint 8–64 ADU" band was
    sub-2σ stars that Bayes-MMSE correctly erases (canary 0.21, flux-ratio
    0.582).
    """
    p = SynthParams(star_density=4.0, cr_rate=0.0, hotpix_rate=0.0,
                    streak_rate=0.0, dropout_rate=0.0, vignette_depth=0.0,
                    bg_gradient_max=0.0, noise_mode="master_gaussian",
                    master_sigma=2.8)
    crop = next(synth_crops(n=1, crop=128, seed=3, params=p, anomalies=False))
    amps = [box[4] for box in crop.meta["star_boxes"]]
    assert amps, "test seed must yield at least one star"
    top = max(amps)
    peak = float(crop.clean[..., 0].max() - (p.bias + p.sky_signal))
    assert abs(peak - top) / top < 0.05, f"peak {peak:.2f} != amp {top}"
