"""AP-35a: Fast Binned Radon Satellite Trail Detection + Chronos D4 Zero-Extra-Read Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.agent import ImageAnalyzer
from astrostack.integration.pipeline import assess_image_quality
from astrostack.quality.satellite import (
    _rust_quality,
    apply_satellite_trail_policy,
    detect_satellite_trail,
)


def _synthetic_nebula_starfield(h: int = 512, w: int = 640, *, seed: int = 35, with_trail: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nebula = 120.0 * np.exp(-(((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / (0.15 * w * w)))
    img = (100.0 + nebula + rng.normal(0.0, 4.0, size=(h, w))).astype(np.float32)

    # Inject 45 stars including very bright ones (must NOT trigger satellite detector)
    for k in range(45):
        sx = int(rng.integers(20, w - 20))
        sy = int(rng.integers(20, h - 20))
        amp = float(400.0 if k >= 5 else 8000.0)
        y0, y1 = max(0, sy - 6), min(h, sy + 7)
        x0, x1 = max(0, sx - 6), min(w, sx + 7)
        r2 = (yy[y0:y1, x0:x1] - sy) ** 2 + (xx[y0:y1, x0:x1] - sx) ** 2
        img[y0:y1, x0:x1] += amp * np.exp(-r2 / 3.5)

    if with_trail:
        # Thin diagonal satellite trail spanning frame (~28 ADU peak -> ~7 sigma)
        x_coords = np.arange(15, w - 15)
        y_line = 30.0 + 0.72 * x_coords
        for x, yc in zip(x_coords, y_line):
            y_i = int(round(yc))
            for dy in range(-3, 4):
                yy_i = y_i + dy
                if 0 <= yy_i < h:
                    img[yy_i, x] += float(36.0 * np.exp(-((yy_i - yc) ** 2) / 1.2))
    return img


def test_ap35a_satellite_detector_zero_copy_rust_vs_python_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clean = _synthetic_nebula_starfield(with_trail=False)
    trailed = _synthetic_nebula_starfield(with_trail=True)

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    assert _rust_quality() is not None, "astrostack_core_rs.quality must be available"
    res_clean_rs = detect_satellite_trail(clean)
    res_trail_rs = detect_satellite_trail(trailed)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    assert _rust_quality() is None
    res_clean_py = detect_satellite_trail(clean)
    res_trail_py = detect_satellite_trail(trailed)

    assert res_clean_rs["has_satellite_trail"] is False
    assert res_clean_py["has_satellite_trail"] is False
    assert res_trail_rs["has_satellite_trail"] is True
    assert res_trail_py["has_satellite_trail"] is True
    assert res_trail_rs["angle_deg"] == pytest.approx(res_trail_py["angle_deg"], abs=1.5)
    assert res_trail_rs["seg_hits"] == res_trail_py["seg_hits"]
    assert res_trail_rs["trail_score"] == pytest.approx(res_trail_py["trail_score"], rel=1e-4, abs=1e-3)


def test_ap35a_satellite_policy_n_thresholds() -> None:
    names15 = [f"f{i:02d}.fits" for i in range(15)]
    flags15 = [i == 4 for i in range(15)]
    pol15 = apply_satellite_trail_policy(names15, flags15)
    assert pol15["action"] == "kept_for_sigma_clip"
    assert pol15["flagged_names"] == ["f04.fits"]
    assert pol15["excluded_names"] == []

    names4 = [f"f{i:02d}.fits" for i in range(4)]
    flags4 = [i == 1 for i in range(4)]
    pol4 = apply_satellite_trail_policy(names4, flags4)
    assert pol4["action"] == "auto_excluded_low_n"
    assert pol4["excluded_names"] == ["f01.fits"]

    # Never drop 100% silently if N < 6 and all frames carry a trail
    pol4_all = apply_satellite_trail_policy(names4, [True] * 4)
    assert pol4_all["action"] == "kept_all_trailed_fallback"
    assert pol4_all["excluded_names"] == []


def test_ap35a_chronos_d4_zero_extra_reads_and_pilot_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = _synthetic_nebula_starfield(256, 320, seed=11, with_trail=False)
    trailed = _synthetic_nebula_starfield(256, 320, seed=11, with_trail=True)

    q_clean = assess_image_quality(clean, compute_background=False)
    q_trailed = assess_image_quality(trailed, compute_background=False)
    assert q_clean["has_satellite_trail"] is False
    assert q_trailed["has_satellite_trail"] is True

    # Write 4 FITS files (N < 6), 1 trailed, count fits.open reads in analyze_files + quality_gate_scores
    files: list[Path] = []
    for i in range(4):
        p = tmp_path / f"light_{i:02d}.fits"
        arr = trailed if i == 2 else _synthetic_nebula_starfield(256, 320, seed=20 + i, with_trail=False)
        hdu = fits.PrimaryHDU(arr)
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(p, overwrite=True)
        files.append(p)

    open_counts: dict[str, int] = {}
    orig_open = fits.open

    def _counting_open(name, *args, **kwargs):
        key = Path(name).name
        open_counts[key] = open_counts.get(key, 0) + 1
        return orig_open(name, *args, **kwargs)

    monkeypatch.setattr(fits, "open", _counting_open)
    agent = ImageAnalyzer(max_quality_files=4)
    analysis = agent.analyze_files(files)
    assert analysis["satellite_trail_files"] == ["light_02.fits"]
    # Phase 1 header inspection + Phase 2 quality sample = at most 2 opens (0 extra reads for AP-35a!)
    assert all(cnt <= 2 for cnt in open_counts.values())

    from astrostack.pilot.run import quality_gate_scores

    open_counts.clear()
    out_trails: dict[int, dict] = {}
    scores = quality_gate_scores(files, analysis, out_trails=out_trails)
    assert len(scores) == 4
    # All 4 frames came from analysis cache -> ZERO disk reads in quality_gate_scores!
    assert sum(open_counts.values()) == 0
    assert out_trails[2]["has_satellite_trail"] is True
    assert out_trails[0]["has_satellite_trail"] is False
