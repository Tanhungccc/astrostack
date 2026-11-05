"""Unit tests for the render_master.py display stretches (sp-hp / mtf /
mad-asinh, optional color-preserving asinh tail).

The synthetic master is a (3, 256, 256) frame with a uniform sky, a faint
annulus (ring amplitude ~5% of the brightest star peak) and five bright wide-
halo stars.  The wide halos matter: the reference asinh (a=300) lifts the
halo/sky floor inside the local background box, over-subtracting the star
apertures, while sp-hp's highlight protection keeps the halos near-linear.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from render_master import (  # noqa: E402
    _asinh_curve,
    _color_asinh_tail,
    _mtf_curve,
    _render_array,
    _robust_anchors,
    _sp_hp_curve,
    _sp_value,
)

SIZE = 256
SEED = 20261105
CY = CX = SIZE // 2

# ring band and sky annulus for the contrast check (star-free)
RING0, RING1 = 40, 60
ANN0, ANN1 = 85, 115

STARS = (
    (48, 48), (208, 48), (48, 208), (208, 208), (96, 244),
)
STAR_AMP = (1200.0, 900.0, 800.0, 700.0, 600.0)


def _scene() -> np.ndarray:
    """(3, SIZE, SIZE) synthetic master: sky 100 + noise, faint annulus,
    bright wide-halo stars (all three channels)."""
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r2 = (yy - CY) ** 2 + (xx - CX) ** 2
    ring = 60.0 * np.exp(-((np.sqrt(r2) - 50.0) ** 2) / (2.0 * 10.0 ** 2))
    base = 100.0 + ring + rng.normal(0.0, 2.0, (SIZE, SIZE))
    for (sy, sx), amp in zip(STARS, STAR_AMP):
        base = base + amp * np.exp(
            -((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 8.0 ** 2)
        )
    return np.stack([base, base, base])


def _aperture_flux(img, pts, r=5, bgr=12) -> float:
    """Star aperture flux: sum over r-patch minus local median * area."""
    tot = 0.0
    H, W = img.shape
    for cy, cx in pts:
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        patch = img[y0:y1, x0:x1]
        by0, by1 = max(0, cy - bgr), min(H, cy + bgr + 1)
        bx0, bx1 = max(0, cx - bgr), min(W, cx + bgr + 1)
        bgt = float(np.median(img[by0:by1, bx0:bx1]))
        tot += float(patch.sum()) - bgt * patch.size
    return tot


def _ring_contrast(img) -> float:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r2 = (yy - CY) ** 2 + (xx - CX) ** 2
    ring = img[(r2 >= RING0 ** 2) & (r2 < RING1 ** 2)]
    ann = img[(r2 >= ANN0 ** 2) & (r2 < ANN1 ** 2)]
    return float(np.median(ring) - np.median(ann))


def test_stretch_curves_are_monotonic_and_bounded_in_01() -> None:
    grey = _scene()
    Y = grey.mean(axis=0)
    vmin, vmax = _robust_anchors(Y)
    x_norm = (grey - vmin) / (vmax - vmin)
    sp = _sp_value(x_norm[np.isfinite(x_norm)])

    grid = np.linspace(0.0, 1.0, 4097)
    curves = {
        "sp-hp": _sp_hp_curve(grid, sp),
        "mtf": _mtf_curve(grid, 0.25),
        "asinh300": _asinh_curve(grid, 300.0),
    }
    for name, y in curves.items():
        assert np.isfinite(y).all(), f"{name} produced non-finite values"
        assert y.min() >= 0.0 and y.max() <= 1.0
        assert (np.diff(y) > 0).all(), f"{name} is not strictly increasing"
        assert y[0] == 0.0 and y[-1] == 1.0

    # full render path keeps bounds on a real frame
    rendered = _render_array(
        grey, stretch="sp-hp", median_pre=0, chroma_sigma=0, subtract_bg=0
    )
    assert rendered.shape == (3, SIZE, SIZE)
    assert rendered.min() >= 0.0 and rendered.max() <= 1.0

    # color-asinh tail: identity at lum ~ 0, no division blowups
    lum = np.array([[0.0, 1e-12, 0.5, 1.0]], dtype=np.float64)
    scale = _color_asinh_tail(lum, 4.0)
    assert np.isfinite(scale).all()
    assert scale[0, 0] == 1.0 and scale[0, 1] == 1.0
    assert np.isclose(scale[0, 3], 1.0)  # identity at lum = 1


def test_sp_hp_keeps_star_flux_and_ring_contrast() -> None:
    grey = _scene()
    Y = grey.mean(axis=0)
    vmin, vmax = _robust_anchors(Y)
    x_norm = (grey - vmin) / (vmax - vmin)
    x = np.clip(x_norm, 0.0, 1.0)
    sp = _sp_value(x_norm[np.isfinite(x_norm)])

    img_sp = _sp_hp_curve(x, sp)
    img_asinh = _asinh_curve(x, 300.0)

    flux_sp = _aperture_flux(img_sp[1], STARS)
    flux_asinh = _aperture_flux(img_asinh[1], STARS)
    assert flux_asinh > 0.0
    ratio = flux_sp / flux_asinh
    assert ratio > 1.5, f"sp-hp star flux ratio {ratio:.3f} not > 1.5"

    rc = _ring_contrast(img_sp[1])
    assert rc > 1e-4, f"sp-hp ring contrast {rc:.6f} too small"
