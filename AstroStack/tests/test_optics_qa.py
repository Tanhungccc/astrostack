"""Optics QA backend: tilt plane-fit, coma, streak detection.

Synthetic star fields with KNOWN geometry — discriminating tests:
- uniform round stars -> tilt ~0, no streaks;
- stars growing towards +x -> tilt L-R positive, gradient direction ~0°;
- one elongated star -> streak flagged;
- star-poor field -> graceful verdict, no exception.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.quality.optics_qa import analyze_optics_qa


def make_field(tmp_path, fx_of_x=lambda x: 6.0, elongate_one=False,
               n=36, size=512, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 100.0, dtype=np.float32)
    img += rng.normal(0, 2, img.shape).astype(np.float32)
    yy, xx = np.mgrid[:size, :size]
    # jittered grid with 64px min spacing: too-close stars blend into
    # elongated blobs (genuine streaks!) and break the uniform-field case
    pos = []
    nx = int((size - 80) // 64)
    for iy in range(nx):
        for ix in range(nx):
            if len(pos) >= n:
                break
            x = 40 + ix * 64 + float(rng.uniform(-16, 16))
            y = 40 + iy * 64 + float(rng.uniform(-16, 16))
            pos.append((x, y))
    for k, (x, y) in enumerate(pos):
        fx = fx_of_x(x)
        fy = 6.0
        if elongate_one and k == 0:
            fx, fy = 14.0, 5.0
        amp = 3000.0
        sig_x = fx / 2.3548
        sig_y = fy / 2.3548
        img += (amp * np.exp(-((xx - x) ** 2 / (2 * sig_x ** 2)
                               + (yy - y) ** 2 / (2 * sig_y ** 2)))).astype(np.float32)
    return img


class TestOpticsQa:
    def test_uniform_field_no_tilt(self):
        img = make_field(None)
        res = analyze_optics_qa(img)
        assert res["n_stars"] >= 8
        assert abs(res["tilt"]["lr_pct"]) < 8
        assert abs(res["tilt"]["tb_pct"]) < 8
        assert res["streaks"] == []
        assert res["fwhm_med"] == pytest.approx(6.0, abs=1.0)

    def test_lr_gradient_detected(self):
        img = make_field(None, fx_of_x=lambda x: 5.0 + 6.0 * x / 512.0)
        res = analyze_optics_qa(img)
        assert res["tilt"]["lr_pct"] > 25  # right side much softer
        # theoretical slope 11.7 px/kpx; stamp truncation on the widest
        # stars (FWHM 11 in a 17px window) flattens the fit — still clear
        assert res["tilt"]["grad_px_per_kpx"] > 5

    def test_streak_flagged(self):
        img = make_field(None, elongate_one=True)
        res = analyze_optics_qa(img)
        assert len(res["streaks"]) >= 1

    def test_star_poor_field_degrades(self):
        img = make_field(None, n=3)
        res = analyze_optics_qa(img)
        assert "verdict" in res
        assert "zones" not in res or res.get("n_stars", 0) < 8

    def test_verdict_mentions_tilt(self):
        img = make_field(None)
        res = analyze_optics_qa(img)
        assert "TILT" in res["verdict"]
