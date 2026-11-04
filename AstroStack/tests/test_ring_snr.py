"""Deterministic synthetic tests for the ring-SNR acceptance metric.

Synthetic master (3, 512, 512): background 1000 + gaussian noise, a ring
structure (annulus radius 60 +- (6 + 2*sin(3*theta)) px centred at (256, 256),
amplitude +30 in the green plane only) and a few bright point stars (central
star + 4 field stars, all channels).  The degraded variant uses ring amplitude
+8 and noise 12; the metric must discriminate between the two.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ring_snr import ring_snr  # noqa: E402

CY = CX = 256
SEED = 20261105

REQUIRED_KEYS = {
    "ring_snr_local",
    "ring_snr_far",
    "blob",
    "local_std",
    "ring_snr_local_R",
    "ring_snr_far_R",
    "ring_snr_local_B",
    "ring_snr_far_B",
}

# (row, col, amplitude): central star + 4 field stars, all kept well inside
# r < 150 px so the 150-250 px local annulus stays pure background.
STARS = (
    (CY, CX, 150.0),
    (150, 180, 140.0),
    (320, 200, 120.0),
    (180, 330, 160.0),
    (340, 340, 130.0),
)
PSF_SIGMA = 1.5


def _make_master(ring_amp: float, noise_sigma: float, seed: int = SEED,
                 color: bool = True) -> np.ndarray:
    """Synthetic master: bg 1000 + ring (green only) + stars + gaussian noise."""
    rng = np.random.default_rng(seed)
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - CY, xx - CX)
    theta = np.arctan2(yy - CY, xx - CX)
    half_width = 6.0 + 2.0 * np.sin(3.0 * theta)  # sinusoidal thickness 4..8 px
    ring = ring_amp * ((r > 60.0 - half_width) & (r < 60.0 + half_width))
    stars = np.zeros((n, n))
    for sy, sx, amp in STARS:
        stars += amp * np.exp(-(((yy - sy) ** 2 + (xx - sx) ** 2)
                                / (2.0 * PSF_SIGMA ** 2)))
    green = 1000.0 + ring + stars + rng.normal(0.0, noise_sigma, (n, n))
    if not color:
        return green.astype(np.float32)
    red = 1000.0 + stars + rng.normal(0.0, noise_sigma, (n, n))
    blue = 1000.0 + stars + rng.normal(0.0, noise_sigma, (n, n))
    return np.stack([red, green, blue]).astype(np.float32)


def _write(path: Path, data: np.ndarray) -> Path:
    fits.PrimaryHDU(data).writeto(str(path), overwrite=True)
    return path


def test_good_master_locates_ring_and_scores(tmp_path):
    path = _write(tmp_path / "good_master.fits", _make_master(30.0, 8.0))
    d = ring_snr(path)
    missing = REQUIRED_KEYS - set(d)
    assert not missing, f"missing keys: {missing}"
    assert d["mode"] == "color"
    assert d["locate"] == "auto"
    assert d["ring_snr_local"] > 2.0
    by, bx = d["blob"]
    assert math.hypot(by - CY, bx - CX) <= 15.0
    # R/B planes carry no ring here, but the variants must be plain numbers
    for k in ("ring_snr_local_R", "ring_snr_far_R", "ring_snr_local_B", "ring_snr_far_B"):
        assert isinstance(d[k], float)


def test_degraded_master_scores_lower(tmp_path):
    good = ring_snr(_write(tmp_path / "good.fits", _make_master(30.0, 8.0)))
    bad = ring_snr(_write(tmp_path / "degraded.fits", _make_master(8.0, 12.0)))
    assert bad["ring_snr_local"] < good["ring_snr_local"]
    ratio = good["ring_snr_local"] / bad["ring_snr_local"]
    assert ratio > 1.5, f"metric does not discriminate: ratio={ratio:.3f}"


def test_metric_is_scale_free(tmp_path):
    base = _make_master(30.0, 8.0)
    a = ring_snr(_write(tmp_path / "adu.fits", base))
    b = ring_snr(_write(tmp_path / "normalized.fits", base * 0.01))
    tol = max(0.02 * abs(a["ring_snr_local"]), 0.05)
    assert abs(b["ring_snr_local"] - a["ring_snr_local"]) < tol
    by_a, bx_a = a["blob"]
    by_b, bx_b = b["blob"]
    assert math.hypot(by_a - by_b, bx_a - bx_b) <= 2.0


def test_mono_master(tmp_path):
    path = _write(tmp_path / "mono_master.fits", _make_master(30.0, 8.0, color=False))
    d = ring_snr(path)
    assert d["mode"] == "mono"
    assert d["ring_snr_local"] > 2.0
    by, bx = d["blob"]
    assert math.hypot(by - CY, bx - CX) <= 15.0
    # mono: R/B variants mirror the green measurement
    assert d["ring_snr_local_R"] == pytest.approx(d["ring_snr_local"])
    assert d["ring_snr_far_B"] == pytest.approx(d["ring_snr_far"])


def test_pinned_blob_skips_auto_location(tmp_path):
    path = _write(tmp_path / "good_master.fits", _make_master(30.0, 8.0))
    d = ring_snr(path, cy=CY, cx=CX)
    assert d["locate"] == "pinned"
    assert d["blob"] == (CY, CX)
    assert d["ring_snr_local"] > 2.0
