"""Tests for the 1-click AI auto-optimize pipeline (auto_optimize.py)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.auto_optimize import auto_optimize


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_master(
    path,
    seed: int = 0,
    size: tuple[int, int] = (128, 160),
    border: int = 8,
) -> np.ndarray:
    """Synthetic linear master: steep gradient background + bright star blob
    + 8-px black borders.  Returns the channels-first float32 array."""
    h, w = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = 250.0 + 400.0 * (yy / (h - 1)) + 0.3 * 400.0 * (xx / (w - 1))
    cy, cx = h // 2, w // 2
    star = 2000.0 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0**2)))
    img = bg + star + rng.normal(0.0, 0.1, (h, w))
    if border:
        img[:border] = 0.0
        img[-border:] = 0.0
        img[:, :border] = 0.0
        img[:, -border:] = 0.0
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)
    fits.PrimaryHDU(data=np.moveaxis(rgb, -1, 0)).writeto(path, overwrite=True)
    return np.moveaxis(rgb, -1, 0)


def _star_flux(plane2d: np.ndarray, cy: int, cx: int,
               r: int = 12, ann_in: int = 14, ann_out: int = 18) -> float:
    """Aperture-style flux of the central blob: core sum minus annulus bg."""
    yy, xx = np.ogrid[:plane2d.shape[0], :plane2d.shape[1]]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    core = d2 <= r * r
    ann = (d2 > ann_in * ann_in) & (d2 <= ann_out * ann_out)
    bg = float(np.median(plane2d[ann]))
    return float(np.sum(plane2d[core] - bg))


@pytest.fixture
def master(tmp_path):
    path = tmp_path / "master.fits"
    _make_master(path)
    return path


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def test_end_to_end_optimizes_synthetic_master(master, tmp_path):
    before = master.read_bytes()
    out_dir = tmp_path / "out"

    # Legacy percentile window: the synthetic star (2000 ADU over a ~0.1 ADU
    # noise floor) intentionally saturates under the sky-anchored default
    # window, so the ADU-range flux-retention assertion is pinned to the
    # percentile path (kept available via the API).
    result = auto_optimize(master, out_dir, window="percentile")
    out_path = result["output_path"]

    assert out_path.is_file()
    assert out_path.parent == out_dir
    assert out_path.name == "master_AI_optimized.fits"

    with fits.open(out_path) as hdul:
        data = hdul[0].data
        hdr = hdul[0].header

    # channels-first FITS layout, no NaN explosion, never below 0
    assert data.ndim == 3 and data.shape[0] == 3
    nonfinite = float(np.isnan(data).mean()) + float(np.isinf(data).mean())
    assert nonfinite < 0.01
    assert data.min() >= -1e-6

    # input byte-identical (non-destructive)
    assert master.read_bytes() == before

    # provenance: pipe flag, per-step statuses, crop bbox
    assert hdr["AIOPTPIPE"] == "1"
    for i in range(1, 6):
        assert hdr[f"AIOPE{i}"] in {"ok", "skip", "fallback"}
    assert hdr["AIOWIN"] == "PERCENTILE"  # window mode is recorded
    y0, y1, x0, x1 = hdr["CROPY0"], hdr["CROPY1"], hdr["CROPX0"], hdr["CROPX1"]
    in_h, in_w = 128, 160
    assert 0 <= y0 < y1 <= in_h
    assert 0 <= x0 < x1 <= in_w
    # black borders (8 px) + default margin 8 -> crop 16 px each side
    assert (y0, x0) == (16, 16)
    assert (y1, x1) == (in_h - 16, in_w - 16)
    assert data.shape[1:] == (y1 - y0, x1 - x0)

    # background flattened: std of an interior region drops vs the same
    # physical region in the input (crop removes 16 px top/left)
    in_plane = fits.getdata(master).mean(axis=0)
    in_region = in_plane[46:66, 46:66]
    out_region = data.mean(axis=0)[30:50, 30:50]
    assert in_region.std() > 1.0
    assert out_region.std() < 0.5 * in_region.std()

    # star flux retained (>80% of input) despite ABE + stretch
    in_flux = _star_flux(in_plane, 64, 80)
    out_flux = _star_flux(data.mean(axis=0), 64 - 16, 80 - 16)
    assert out_flux > 0.8 * in_flux


# ---------------------------------------------------------------------------
# Deconv fallback
# ---------------------------------------------------------------------------

def test_deconv_nan_fallback(master, tmp_path, monkeypatch):
    import astrostack.auto_optimize as ao

    def fake_rl(rgb, iterations=15, psf_size=15):
        return np.full(rgb.shape, np.nan, dtype=np.float32)

    monkeypatch.setattr(ao, "apply_rl_deconvolution", fake_rl)
    result = ao.auto_optimize(master, tmp_path / "out")

    assert result["steps"]["aiope5"] == "fallback"
    with fits.open(result["output_path"]) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data
    assert hdr["AIOPE5"] == "fallback"
    # the stretch result is kept — output stays clean
    assert float(np.isnan(data).mean()) < 0.01
    assert float(np.isinf(data).mean()) == 0.0


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------

def test_cli_optimize_smoke(master, tmp_path):
    from astrostack.cli import main

    out_dir = tmp_path / "out"
    rc = main(["optimize", str(master), str(out_dir)])
    assert rc == 0
    assert (out_dir / "master_AI_optimized.fits").is_file()

    # flags variant: --out-dir, --no-deconv, --crop-margin, --sigma
    out_dir2 = tmp_path / "out2"
    rc2 = main(
        [
            "optimize",
            str(master),
            "--no-deconv",
            "--crop-margin", "4",
            "--sigma", "2.0",
            "--out-dir", str(out_dir2),
        ]
    )
    assert rc2 == 0
    out2 = out_dir2 / "master_AI_optimized.fits"
    assert out2.is_file()
    with fits.open(out2) as hdul:
        assert hdul[0].header["AIOPE5"] == "skip"


def test_smart_stretch_all_nan_returns_input_unchanged():
    """G4: a degenerate (all-NaN) master must not abort the pipeline; the
    stretch step keeps the pre-stretch image untouched."""
    from astrostack.auto_optimize import smart_stretch

    nan_img = np.full((3, 16, 16), np.nan, dtype=np.float32)
    out = smart_stretch(nan_img)
    np.testing.assert_array_equal(out, nan_img)


def test_auto_optimize_all_nan_master_does_not_abort(tmp_path):
    """End-to-end: an all-NaN master still completes, writing an output file
    and marking the stretch step as a fallback."""
    import astrostack.auto_optimize as ao
    from pathlib import Path

    inp = tmp_path / "master.fits"
    fits.PrimaryHDU(data=np.full((3, 32, 32), np.nan, dtype=np.float32)).writeto(inp)
    result = ao.auto_optimize(inp, tmp_path)
    out = Path(result["output_path"])
    assert out.exists()
    assert result["steps"]["aiope4"] in ("ok", "fallback", "skip")
    assert out.stat().st_size > 0


def test_abe_clip_guard_keeps_98_percent_positive():
    """ABE must not over-subtract: on an uncalibrated pedestal-dominated
    gradient frame the surface is scaled down until >=98% samples stay
    positive (no mass clipping at 0)."""
    from astrostack.auto_optimize import abe_background_subtract

    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w]
    bg = 1200.0 + 0.5 * xx + 0.3 * yy  # smooth pedestal + gradient
    rng = np.random.default_rng(3)
    rgb = (bg[..., None] + rng.normal(0, 3, (h, w, 3))).astype(np.float32)
    out, info = abe_background_subtract(rgb)
    frac = float((out > 0).mean())
    assert frac >= 0.98, f"frac positive {frac:.3f} < 0.98"
    assert all(0.0 <= s <= 1.0 for s in info["clip_scale"])


# ---------------------------------------------------------------------------
# Sky-anchored stretch window
# ---------------------------------------------------------------------------

def test_smart_stretch_sky_window_lifts_nebula_out_of_black():
    """window='sky' anchors the histogram limits on a robust sky estimate
    (median + sky_sigma*MAD): with a star-dominated bright tail (recovered
    stars), the 1st/99.9th-percentile window crushes the faint nebula toward
    black while the sky window keeps it in a visible band.  Stars saturate
    (acceptable) but stay finite."""
    from astrostack.auto_optimize import smart_stretch

    rng = np.random.default_rng(7)
    h = w = 256
    yy, xx = np.mgrid[0:h, 0:w]
    sky = 1000.0
    neb = 40.0 * np.exp(-(((yy - 128) ** 2 + (xx - 128) ** 2) / (2 * 20.0**2)))
    star = 2000.0 * np.exp(-(((yy - 60) ** 2 + (xx - 200) ** 2) / (2 * 3.0**2)))
    img = sky + neb + star + rng.normal(0.0, 1.0, (h, w))
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)

    out_pct = smart_stretch(rgb, window="percentile")
    out_sky = smart_stretch(rgb, window="sky")

    assert out_pct.shape == rgb.shape and out_sky.shape == rgb.shape
    assert np.isfinite(out_pct).all()
    assert np.isfinite(out_sky).all()
    assert (out_pct >= 0).all() and (out_sky >= 0).all()

    nebula_roi = (slice(112, 144), slice(112, 144))

    def _norm_brightness(out):
        lo, hi = float(out.min()), float(out.max())
        return float((out[nebula_roi].mean() - lo) / (hi - lo))

    b_pct = _norm_brightness(out_pct)
    b_sky = _norm_brightness(out_sky)
    assert b_sky > 1.5 * b_pct, (
        f"sky-window nebula brightness {b_sky:.3f} not above "
        f"1.5x percentile-window {b_pct:.3f}"
    )


def test_smart_stretch_rejects_unknown_window():
    from astrostack.auto_optimize import smart_stretch

    rng = np.random.default_rng(1)
    rgb = rng.normal(100.0, 1.0, (64, 64, 3)).astype(np.float32)
    with pytest.raises(ValueError):
        smart_stretch(rgb, window="bogus")


# ---------------------------------------------------------------------------
# Speckle-calming denoise (pre-stretch)
# ---------------------------------------------------------------------------

def test_calm_speckle_preserves_cores_and_calms_surroundings():
    """_calm_speckle keeps star cores bit-identical while the median-2 +
    gaussian-0.6 pass calms single-frame speckle in the surroundings."""
    from astrostack.auto_optimize import _calm_speckle

    rng = np.random.default_rng(11)
    h = w = 200
    sky = 500.0
    img = sky + rng.normal(0.0, 1.0, (h, w))
    # Sharp star cores: 3x3 blobs ~300 sigma-MAD above sky (far above the
    # sky + 8*MAD core threshold), on noisy surroundings.
    cores = [(40, 40), (100, 150), (160, 60)]
    for cy, cx in cores:
        img[cy - 1:cy + 2, cx - 1:cx + 2] += 300.0
    # Single-frame speckle: hot pixels a few sigma above sky — BELOW the
    # sky + 8*MAD core threshold (a pixel above it is by definition a core
    # and is intentionally preserved).
    speckles = [(70, 90), (120, 30), (150, 170), (30, 160)]
    for sy, sx in speckles:
        img[sy, sx] += 5.0
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)

    out = _calm_speckle(rgb)

    assert out.shape == rgb.shape
    assert np.isfinite(out).all()

    # Star cores stay bit-identical.
    for cy, cx in cores:
        np.testing.assert_array_equal(
            out[cy - 1:cy + 2, cx - 1:cx + 2], rgb[cy - 1:cy + 2, cx - 1:cx + 2]
        )

    # Speckle hot pixels are calmed: deviation from sky shrinks sharply.
    for sy, sx in speckles:
        before = abs(float(rgb[sy, sx, 0]) - sky)
        after = abs(float(out[sy, sx, 0]) - sky)
        assert after < 0.5 * before, (
            f"speckle at ({sy},{sx}) only {before:.2f} -> {after:.2f}"
        )

    # Clean surroundings: local std drops by more than 30%.
    roi = (slice(90, 110), slice(60, 90))  # far from cores and speckles
    std_before = float(rgb[roi].std())
    std_after = float(out[roi].std())
    assert std_after < 0.7 * std_before, (
        f"surrounding std {std_before:.3f} -> {std_after:.3f} "
        f"(drop {(1 - std_after / std_before) * 100:.1f}% < 30%)"
    )


def test_calm_speckle_degenerate_input_passthrough():
    """All-NaN input passes through unchanged (mirrors smart_stretch)."""
    from astrostack.auto_optimize import _calm_speckle

    nan_img = np.full((16, 16, 3), np.nan, dtype=np.float32)
    out = _calm_speckle(nan_img)
    np.testing.assert_array_equal(out, nan_img)


# ---------------------------------------------------------------------------
# End-to-end defaults: sky window + speckle calm
# ---------------------------------------------------------------------------

def test_auto_optimize_defaults_sky_window_and_speckle_calm(master, tmp_path):
    """The pipeline defaults to the sky-anchored window and the speckle
    calm; provenance cards record both and the output stays finite."""
    result = auto_optimize(master, tmp_path / "out")
    out_path = result["output_path"]

    assert out_path.is_file()
    assert result["steps"]["aiope4"] == "ok"
    assert result["steps"]["aiospek"] == "ok"

    with fits.open(out_path) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data

    assert hdr["AIOWIN"] == "SKY"
    assert hdr["AIOSPEK"] == "ok"
    assert hdr["AIOPE4"] == "ok"
    nonfinite = float(np.isnan(data).mean()) + float(np.isinf(data).mean())
    assert nonfinite == 0.0, f"non-finite fraction {nonfinite}"
    assert data.min() >= -1e-6
