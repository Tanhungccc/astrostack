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


def test_neutralize_chain_makes_sky_neutral_and_preserves_star() -> None:
    """Item 27: SCNR -> single neutralize (no-clip) returns sky to ~0 per
    channel while keeping star chromaticity, and preserves the negative
    tail (Siril float path) instead of clipping it."""
    from astrostack.stretch import background_neutralization, neutralize_chain

    rng = np.random.default_rng(27)
    h = w = 128
    sky = np.array([1000.0, 1010.0, 1030.0])
    rgb = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = sky[c] + rng.normal(0, 2.0, (h, w))
    # a warm-ish star bump
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (yy - 64) ** 2 + (xx - 64) ** 2
    star = np.exp(-r2 / 8.0)
    rgb[..., 0] += 4000.0 * star
    rgb[..., 1] += 3200.0 * star
    rgb[..., 2] += 3600.0 * star

    clean, pedestals = neutralize_chain(rgb, scnr_amount=0.5)

    for c in range(3):
        med = float(np.median(clean[..., c]))
        assert abs(med) < 1.0, f"channel {c} sky not ~0: {med:.4f}"
    assert abs(medians_diff(clean, 0, 1)) < 0.6
    assert abs(medians_diff(clean, 2, 1)) < 0.6
    # star survives and keeps its hue order (R > B > G)
    peak = clean[64, 64]
    assert peak[0] > peak[2] > peak[1] > 0.0
    assert len(pedestals) == 3

    # The negative tail must survive below the pedestal (no hard clip).
    clipped, _ = background_neutralization(rgb)
    assert clipped.min() >= 0.0
    noclipped, _ = background_neutralization(rgb, clip_negative=False)
    assert float(noclipped.min()) < -1.0


def medians_diff(rgb, a, b) -> float:
    return float(
        np.median(rgb[..., a]) - np.median(rgb[..., b])
    )


def test_render_default_neutralize_kills_sky_tint() -> None:
    """Default render path (neutralize=True) yields neutral sky in the
    rendered output; --no-neutralize would keep the tint."""
    rng = np.random.default_rng(28)
    h = w = 128
    # strong cast: R/G/B pedestals far apart (much larger than the noise)
    sky = np.array([1000.0, 1300.0, 1600.0])
    d = np.empty((3, h, w), dtype=np.float64)
    for c in range(3):
        d[c] = sky[c] + rng.normal(0, 2.0, (h, w))
    def _sky_ratios(neutralize: bool):
        rendered = _render_array(d, stretch="mtf", median_pre=0,
                                 chroma_sigma=0, subtract_bg=0,
                                 neutralize=neutralize)
        sky_r = float(np.median(rendered[0, :40, :40]))
        sky_g = float(np.median(rendered[1, :40, :40]))
        sky_b = float(np.median(rendered[2, :40, :40]))
        eps = 1e-6
        return sky_b / max(sky_g, eps), sky_g / max(sky_r, eps)

    bg_bg, bg_gr = _sky_ratios(True)
    raw_bg, raw_gr = _sky_ratios(False)
    # The default neutralize chain must materially flatten the sky tint
    # versus rendering the raw pedestal offsets directly.
    tint_neutral = abs(np.log(bg_bg)) + abs(np.log(bg_gr))
    tint_raw = abs(np.log(raw_bg)) + abs(np.log(raw_gr))
    # On a strong cast the chain must cut the tint to a small fraction of
    # the raw render's tint (the raw cast dominates the scene, so its
    # log-ratio sum is large; a neutral chain reduces it >= 10x).
    assert tint_raw > 1.0, f"raw tint unexpectedly small: {tint_raw:.3f}"
    assert tint_neutral < tint_raw * 0.1, (
        f"neutralize tint {tint_neutral:.3f} not < 10% of raw "
        f"{tint_raw:.3f} (B/G {bg_bg:.3f}, G/R {bg_gr:.3f})"
    )
