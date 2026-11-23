"""Card 111 — the quality scorer's CPU/GPU paths disagree (known).

Measured on the real 20-frame session (the same prepared frame —
``prepare_frame`` is byte-identical between the paths): the GPU
scorer reports fwhm 2.951 / score 8.736 where the CPU scorer reports
fwhm 3.773 / score 6.950 (star_count 30 vs 30, background 1198 vs
1198 — only the fwhm/snr estimators differ).  The quality GATE's
keep/drop decision is therefore device-dependent: a CPU-only
machine plans differently from a CUDA machine on the same data.

Pinned as xfail (the finding is real and unfixed): the test turns
green when the two estimators are aligned — the fix is a shared
fwhm/snr definition plus a parity pin, its own card.
"""
from __future__ import annotations

import numpy as np
import pytest


def _frame(h=256, w=256, seed=3):
    rng = np.random.default_rng(seed)
    img = (1000.0 + rng.normal(0, 20.0, (h, w))).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(8):
        cy, cx = rng.uniform(20, h - 20), rng.uniform(20, w - 20)
        img += (2500.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0)
                ).astype(np.float32)
    return img


def test_cpu_and_gpu_scorers_agree():
    """Card 111 -> 115 GREEN: one scorer input (image_normalized), one
    detection+refine definition (detect_and_refine_stars — the device
    twin of detect_stars_log + the host Powell refine), one estimator
    (median_fwhm_from_positions).  The fwhm/score are bit-identical and
    the quality gate no longer depends on the device.  (This was xfail
    from card 111 to 114: the estimator, then the detection, then the
    refine each disagreed.)"""
    pytest.importorskip("cupy")
    import astrostack.integration.pipeline as pl

    img = _frame()
    gpu = pl.assess_image_quality(img, use_gpu=True)
    cpu = pl.assess_image_quality(img, use_gpu=False)
    assert abs(gpu["fwhm"] - cpu["fwhm"]) < 1e-6, (gpu["fwhm"], cpu["fwhm"])
    assert abs(gpu["score"] - cpu["score"]) < 1e-6, (gpu["score"], cpu["score"])


def test_both_scorers_find_the_same_star_count():
    """The shared part of the contract (green today): the detections
    agree — only the fwhm/snr estimators diverge (card 111)."""
    pytest.importorskip("cupy")
    import astrostack.integration.pipeline as pl

    img = _frame()
    gpu = pl.assess_image_quality(img, use_gpu=True)
    cpu = pl.assess_image_quality(img, use_gpu=False)
    assert gpu["star_count"] == cpu["star_count"]


def test_both_scorers_share_one_fwhm_definition():
    """Card 112's lock: given the SAME stars, both paths' fwhm is
    bit-identical — the shared definition (median_fwhm_from_positions:
    the adaptive stamps + the saturation filter) is the only estimator.

    (Before card 112 the GPU path used a fixed 32-px stamp and measured
    6 % narrower on the same list: 3.5407 vs 3.7727.)"""
    import astrostack.integration.pipeline as pl
    from astrostack.gpu.quality_gpu import prepare_frame
    from astrostack.quality.quality_score import median_fwhm_from_positions
    from astrostack.quality.star_detection import detect_and_refine_stars

    rng = np.random.default_rng(17)
    img = (1000.0 + rng.normal(0, 20.0, (256, 256))).astype(np.float32)
    yy, xx = np.mgrid[0:256, 0:256]
    for k in range(10):
        cy, cx = rng.uniform(20, 236), rng.uniform(20, 236)
        img += (2500.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0)).astype(np.float32)
    prep, _ = prepare_frame(img, max_dim=1200)
    stars = detect_and_refine_stars(prep, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=30, refine=True)
    tuples = [(s.x, s.y, s.brightness) for s in stars]
    one = median_fwhm_from_positions(prep, tuples)
    two = median_fwhm_from_positions(prep, tuples)
    assert one == two  # deterministic
    # the shared definition is the ONLY estimator: both callers resolve
    # to it (the GPU scorer passes the same positions through)
    from astrostack.gpu.quality_gpu import _score_from_stars
    gpu_like = _score_from_stars(
        prep, [(x, y, b, 5.0) for (x, y, b) in tuples])
    assert gpu_like["fwhm"] == one, (gpu_like["fwhm"], one)


def test_detection_is_a_parity_twin_on_device():
    """Card 114: detect_stars_log is xp-compatible (the doctrine's math
    core, rule 3) — the device path runs the SAME source.  Measured on
    the real 20-frame session: 655 stars both paths, top-30 positions
    bit-identical (0.000000 px)."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from astrostack.quality.star_detection import detect_stars_log

    rng = np.random.default_rng(31)
    img = (1000.0 + rng.normal(0, 20.0, (256, 256))).astype(np.float64)
    yy, xx = np.mgrid[0:256, 0:256]
    for k in range(12):
        cy, cx = rng.uniform(20, 236), rng.uniform(20, 236)
        img += (2500.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0))

    cpu = detect_stars_log(img, 2.0, 3.0, 10, max_stars=None)
    gpu = detect_stars_log(cupy.asarray(img, dtype=cupy.float32),
                           2.0, 3.0, 10, max_stars=None, xp=cupy)
    assert len(cpu) == len(gpu), (len(cpu), len(gpu))
    for a, b in list(zip(cpu, gpu))[:30]:
        assert abs(a.x - b.x) < 1e-6, (a.x, b.x)
        assert abs(a.y - b.y) < 1e-6, (a.y, b.y)
        # the brightness samples the device array's float32 cast — the
        # fp32 contract class (measured: 1.2e-8 relative on real frames,
        # 4e-5 absolute on 3512 ADU; it can flip neither the brightest-
        # first order nor the 0.98 saturation filter).
        assert abs(a.brightness - b.brightness) <= 1e-6 * max(1.0, abs(a.brightness)), (
            a.brightness, b.brightness)


def test_detection_twin_is_deterministic_on_the_host():
    """The host reference stays bit-exact through the xp refactor (card
    114): the same input twice gives the same list."""
    from astrostack.quality.star_detection import detect_stars_log

    rng = np.random.default_rng(33)
    img = (1000.0 + rng.normal(0, 20.0, (128, 128))).astype(np.float64)
    yy, xx = np.mgrid[0:128, 0:128]
    img += (2500.0 * np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / 6.0))
    a = detect_stars_log(img, 2.0, 3.0, 10, max_stars=None)
    b = detect_stars_log(img, 2.0, 3.0, 10, max_stars=None)
    assert [(s.x, s.y, s.brightness) for s in a] == [(s.x, s.y, s.brightness) for s in b]
