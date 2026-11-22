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


@pytest.mark.xfail(reason="card 111: the CPU and GPU scorers' fwhm/snr estimators disagree on the same prepared frame — the quality gate is device-dependent until they share one definition", strict=True)
def test_cpu_and_gpu_scorers_agree():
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
