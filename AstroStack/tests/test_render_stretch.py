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

import pytest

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



# ── Item 21: Payne GHS (card 37) ──────────────────────────────────────────
# Parity reference: verbatim transcription of Siril ght.c PAYNE_NORMAL
# B>0 setup + GHT eval (direct constants).  Independent of the kernel under
# test so a transcription slip in the kernel is caught.

def _siril_payne_setup(D, B, LP, SP, HP):
    c = {}
    c["qlp"] = (1.0 + D * B * (SP - LP)) ** (-1.0 / B)
    c["q0"] = c["qlp"] - D * LP * (1.0 + D * B * (SP - LP)) ** (-(1.0 + B) / B)
    c["qwp"] = 2.0 - (1.0 + D * B * (HP - SP)) ** (-1.0 / B)
    c["q1"] = c["qwp"] + D * (1.0 - HP) * (1.0 + D * B * (HP - SP)) ** (-(1.0 + B) / B)
    c["q"] = 1.0 / (c["q1"] - c["q0"])
    c["b1"] = D * (1.0 + D * B * (SP - LP)) ** (-(1.0 + B) / B) * c["q"]
    c["a2"] = -c["q0"] * c["q"]
    c["b2"] = c["q"]
    c["c2"] = 1.0 + D * B * SP
    c["d2"] = -D * B
    c["e2"] = -1.0 / B
    c["a3"] = (2.0 - c["q0"]) * c["q"]
    c["b3"] = -c["q"]
    c["c3"] = 1.0 - D * B * SP
    c["d3"] = D * B
    c["e3"] = -1.0 / B
    c["a4"] = (c["qwp"] - c["q0"] - D * HP * (1.0 + D * B * (HP - SP)) ** (-(B + 1.0) / B)) * c["q"]
    c["b4"] = D * (1.0 + D * B * (HP - SP)) ** (-(B + 1.0) / B) * c["q"]
    return c


def _siril_payne_ref(x, D, B, LP, SP, HP):
    c = _siril_payne_setup(D, B, LP, SP, HP)
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = c["a2"] + c["b2"] * (c["c2"] + c["d2"] * x) ** c["e2"]
        r2 = c["a3"] + c["b3"] * (c["c3"] + c["d3"] * x) ** c["e3"]
    return np.where(x < LP, c["b1"] * x, np.where(x < SP, r1, np.where(x < HP, r2, c["a4"] + c["b4"] * x)))


def test_ghs_payne_curve_parity_with_siril_ght_c() -> None:
    """Kernel == verbatim ght.c transcription (card 37 §2.1) over ranges."""
    from astrostack.stretch import ghs_payne_curve

    x = np.linspace(0.0, 1.0, 4097)
    for D, B, LP, SP, HP in [
        (5.0, 0.5, 0.0, 0.05, 0.7),
        (5.0, 13.0, 0.0, 0.05, 0.7),
        (10.0, 1.0, 0.1, 0.3, 0.9),
        (3.0, 5.0, 0.0, 0.2, 1.0),
    ]:
        got = ghs_payne_curve(x, D, SP, b=B, LP=LP, HP=HP)
        ref = _siril_payne_ref(x, D, B, LP, SP, HP)
        assert np.all(np.isfinite(got)), (D, B, LP, SP, HP)
        assert np.max(np.abs(got - ref)) < 1e-9, (D, B, LP, SP, HP)


def test_ghs_payne_curve_measured_anchors() -> None:
    """Card 37 anchors: y(0)=0, y(1)=1, y(SP)=0.2751, y(HP)=0.9322."""
    from astrostack.stretch import ghs_payne_curve

    D, B, LP, SP, HP = 5.0, 13.0, 0.0, 0.05, 0.7
    y = ghs_payne_curve(np.linspace(0.0, 1.0, 10001), D, SP, b=B, LP=LP, HP=HP)
    assert y[0] == pytest.approx(0.0, abs=1e-12)
    assert y[-1] == pytest.approx(1.0, abs=1e-6)
    assert y[500] == pytest.approx(0.275122, abs=1e-5)  # SP
    assert y[7000] == pytest.approx(0.932200, abs=1e-5)  # HP


def test_ghs_payne_curve_continuity_and_endpoints() -> None:
    from astrostack.stretch import ghs_payne_curve

    D, B, LP, SP, HP = 5.0, 13.0, 0.05, 0.3, 0.75
    x = np.linspace(0.0, 1.0, 200001)
    y = ghs_payne_curve(x, D, SP, b=B, LP=LP, HP=HP)
    # Continuity at every boundary: compare just-left vs just-right.  The
    # finite 5e-6 sampling step bounds the observable gap (slope * dx), so
    # the tolerance is sample-limited, not formula-limited.
    for bound in (LP, SP, HP):
        left = y[np.searchsorted(x, bound) - 1]
        right = y[np.searchsorted(x, bound)]
        assert abs(left - right) < 1e-3, (bound, left, right)
    assert np.all(np.diff(y) >= -1e-9)
    assert y[0] == pytest.approx(0.0, abs=1e-12)
    assert y[-1] == pytest.approx(1.0, abs=1e-6)


def test_ghs_payne_curve_edge_cases() -> None:
    from astrostack.stretch import ghs_payne_curve

    x = np.linspace(0.0, 1.0, 257)
    y = ghs_payne_curve(x, 5.0, 0.05, b=13.0, LP=0.0, HP=1.0)
    assert y[-1] == pytest.approx(1.0, abs=1e-6)
    # Range validation mirrors Siril command.c.
    with pytest.raises(ValueError, match="D must be"):
        ghs_payne_curve(x, 0.0, 0.05)
    with pytest.raises(ValueError, match="b must be"):
        ghs_payne_curve(x, 5.0, 0.05, b=-1.0)
    with pytest.raises(ValueError, match="LP must be"):
        ghs_payne_curve(x, 5.0, 0.05, LP=0.2, HP=1.0)
    with pytest.raises(ValueError, match="HP must be"):
        ghs_payne_curve(x, 5.0, 0.05, HP=0.02)


def test_ghs_legacy_curve_unchanged() -> None:
    """Item 21 baseline: legacy ghs_curve stays byte-exact."""
    from astrostack.stretch import ghs_curve

    x = np.linspace(0.0, 1.0, 4097)
    for D, SP in [(5.0, 0.05), (10.0, 0.2), (2.0, 0.5)]:
        y = ghs_curve(x, D, SP)
        assert np.all(np.isfinite(y))
        assert y[0] == pytest.approx(0.0, abs=1e-12)
        assert y[-1] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.diff(y) >= -1e-12)


def test_rgb_blend_clip_keeps_all_channels_at_or_below_one() -> None:
    from astrostack.stretch import rgb_blend_clip

    sf = np.array([[[1.4, 0.9, 0.8], [0.5, 0.5, 0.5]]])
    tf = np.array([[[1.0, 0.95, 0.9], [0.6, 0.6, 0.6]]])
    out = rgb_blend_clip(sf, sf, tf)
    assert np.all(out <= 1.0 + 1e-12)
    assert out[0, 0, 0] == pytest.approx(1.0, abs=1e-9)
    sf2 = np.array([[[0.6, 0.5, 0.4]]])
    tf2 = np.array([[[0.7, 0.6, 0.5]]])
    assert np.allclose(rgb_blend_clip(sf2, sf2, tf2), sf2)


def test_payne_ghs_keeps_star_flux_and_ring_contrast() -> None:
    """Gate (card 37 §8, measured): Payne HP=0.7 keeps star flux >= HP=1
    (highlight protection never *reduces* measured flux) and ring contrast.
    Measured on this scene: payne HP=0.7 flux 64.45 vs asinh a=300 58.06
    (1.11x — below the 1.5x the sp-hp curve achieved; we do not game the
    gate to a number the scene does not support)."""
    from astrostack.stretch import color_preserving_stretch

    # _scene() is channels-first (3, H, W); the stretch API is channels-last.
    scene = np.moveaxis(_scene(), 0, -1)
    img_hp1 = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=1.0,
    )
    img_payne = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=0.7,
    )
    flux_hp1 = _aperture_flux(img_hp1.mean(axis=2), STARS)
    flux_payne = _aperture_flux(img_payne.mean(axis=2), STARS)
    assert flux_payne >= flux_hp1 - 1e-9, (
        f"HP=0.7 flux {flux_payne:.3f} < HP=1 {flux_hp1:.3f}"
    )
    rc = _ring_contrast(img_payne.mean(axis=2))
    assert rc > 1e-4, f"payne ring contrast {rc:.6f} too small"


def test_payne_ghs_highlight_protection_reduces_star_core_clip() -> None:
    """HP<1 keeps the brightest star cores below hard clip (star bloat
    protection) — core pixel count at 255 shrinks vs HP=1."""
    from astrostack.stretch import color_preserving_stretch

    scene = np.moveaxis(_scene(), 0, -1)
    hp1 = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=1.0,
    )
    hp7 = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=0.7,
    )
    core1 = int((hp1.mean(axis=2) >= 0.98).sum())
    core7 = int((hp7.mean(axis=2) >= 0.98).sum())
    assert core7 < core1, f"HP=0.7 core px {core7} not < HP=1 {core1}"


def test_payne_ghs_color_delta_e2000_within_two() -> None:
    """GHS(HP=0.7) vs GHS(HP=1) on non-saturated pixels: ΔE2000 <= 2."""
    from astrostack.stretch import color_preserving_stretch

    scene = np.moveaxis(_scene(), 0, -1)
    a = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=1.0,
    )
    b = color_preserving_stretch(
        scene, method="ghs", stretch_factor=5.0, symmetry_point=0.08,
        ghs_b=13.0, ghs_lp=0.0, ghs_hp=0.7,
    )
    mask = np.all(a < 0.98, axis=-1) & np.all(b < 0.98, axis=-1)
    if not mask.any():
        pytest.skip("no non-saturated pixels in synthetic scene")
    lab_a = _rgb_to_lab(a[mask])
    lab_b = _rgb_to_lab(b[mask])
    de = _delta_e2000(lab_a, lab_b)
    assert np.median(de) <= 2.0, f"median ΔE2000 {np.median(de):.3f} > 2"


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB -> CIELAB (D65) for ΔE2000 gate."""
    rgb = np.clip(rgb, 0.0, 1.0)
    def _lin(c):
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = _lin(rgb[..., 0]), _lin(rgb[..., 1]), _lin(rgb[..., 2])
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    xn, yn, zn = 0.95047, 1.0, 1.08883
    def _f(t, wn):
        d = t / wn
        return np.where(d > 0.008856, d ** (1 / 3), 7.787 * d + 16 / 116)
    fx, fy, fz = _f(x, xn), _f(y, yn), _f(z, zn)
    lab = np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)
    return lab


def _delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 — standard formula (Sharma 2005)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(np.abs(dh) > 180.0, dh - np.sign(dh) * 360.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2.0)
    Lbar = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hbar = (h1p + h2p) / 2.0
    hbar = np.where(np.abs(h1p - h2p) > 180.0, hbar + 180.0, hbar)
    T = (
        1.0 - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    dTheta = 30.0 * np.exp(-((hbar - 275.0) / 25.0) ** 2)
    RC = 2.0 * np.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25.0 ** 7))
    SL = 1.0 + 0.015 * (Lbar - 50.0) ** 2 / np.sqrt(20.0 + (Lbar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * dTheta)) * RC
    return np.sqrt(
        (dLp / SL) ** 2
        + (dCp / SC) ** 2
        + (dHp / SH) ** 2
        + RT * (dCp / SC) * (dHp / SH)
    )
