"""Opt-in faint-star detection tests (research theory #2).

Covers the three scientific primitives in ``astrostack.faint_detection``
(SExtractor-style mesh background, PSF-matched significance, Benjamini-
Hochberg FDR) plus the end-to-end ``detect_mode="psf_fdr"`` integration in
``astrostack.star_recovery``: a 3-frame consistent star is recovered, a
single-frame hot-pixel spike is not, and the legacy default is unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.faint_detection import (
    default_psf_kernel,
    fdr_threshold,
    mesh_background,
    psf_area,
    psf_matched_significance,
)
from astrostack.star_recovery import (
    WcsMappingError,
    _gaia_position_candidates,
    recover_suppressed_stars,
)


# --------------------------------------------------------------------------
# mesh_background
# --------------------------------------------------------------------------

def test_mesh_background_preserves_large_annulus_on_gradient():
    """A large synthetic annulus (extended structure) must NOT be absorbed by
    the mesh background: after subtraction its contrast stays >90%."""
    h = w = 256
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    grad = 1000.0 + 0.5 * yy + 0.2 * xx  # smooth background gradient
    d2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    ring = (d2 >= 40.0**2) & (d2 <= 48.0**2)  # large annulus (width 8)
    image = grad.copy()
    image[ring] += 800.0  # annulus amplitude

    bg = mesh_background(image, box=64, filter_size=3)
    resid = image - bg

    contrast = float(np.mean(resid[ring]) / 800.0)
    assert contrast > 0.90, f"annulus contrast {contrast:.3f} not preserved"
    # background away from the annulus still tracks the gradient (interior:
    # outside the mesh grid the SExtractor-style model extends constantly)
    interior = (yy >= 40) & (yy < 216) & (xx >= 40) & (xx < 216) & ~ring
    err = np.abs(bg - grad)[interior]
    assert err.max() < 30.0, f"background drifted far from gradient: {err.max():.1f}"


def test_mesh_background_reproduces_clean_gradient():
    h = w = 192
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    grad = 500.0 + 0.8 * yy - 0.3 * xx  # span ~ 210 ADU
    bg = mesh_background(grad, box=32, filter_size=3)
    interior = (yy >= 40) & (yy < 152) & (xx >= 40) & (xx < 152)
    err = np.abs(bg - grad)[interior]
    assert err.mean() < 12.0  # bicubic spline bias on coarse meshes (~5%)
    assert err.max() < 45.0


def test_mesh_background_small_image_order_fallback():
    # single-cell / tiny meshes must not raise (low-order spline fallback)
    img = np.full((16, 16), 1000.0, dtype=np.float64)
    bg = mesh_background(img, box=64, filter_size=3)
    assert bg.shape == img.shape
    assert np.abs(bg - 1000.0).max() < 1e-6


# --------------------------------------------------------------------------
# psf_matched_significance
# --------------------------------------------------------------------------

def _gaussian_psf(sigma=1.0, radius=4):
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    k = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    return k / k.sum()


def test_matched_filter_gain_over_peak_pixel():
    """A 2-sigma PSF-shaped source must score higher with the matched filter
    than with the single peak pixel; the gain is ~ sqrt(pi) for a Gaussian
    PSF of width 1."""
    sigma_noise = 10.0
    n = 128
    kern = default_psf_kernel(sigma=1.0)
    # inject a Gaussian star whose PEAK equals 2 sigma: unit-flux profile g
    # (same shape as the kernel) scaled so amp * g.max() == 2*sigma_noise
    yy, xx = np.mgrid[:n, :n]
    g = np.exp(-0.5 * ((xx - 64.0) ** 2 + (yy - 64.0) ** 2))
    g /= g.sum()
    amp = 2.0 * sigma_noise / g.max()
    smap = np.full((n, n), sigma_noise, dtype=np.float64)

    # noise-only control: no 5-sigma phantom over a 128x128 field
    rng = np.random.default_rng(17)
    noise_only = psf_matched_significance(
        rng.normal(0.0, sigma_noise, (n, n)), smap, kern
    )
    assert noise_only.max() < 5.0

    # median gain over 16 independent noise realizations (single-realization
    # peak-pixel noise makes the raw comparison unstable)
    gains = []
    for seed in range(3, 19):
        resid = np.random.default_rng(seed).normal(0.0, sigma_noise, (n, n))
        resid += amp * g
        z_mf = psf_matched_significance(resid, smap, kern)
        gains.append(float(z_mf[64, 64]) / 2.0)  # expected raw peak z = 2
    gain = float(np.median(gains))
    # theoretical sqrt(pi) ~ 1.772 for sigma_g = 1; a single realization may
    # land lower because the convolved noise at the source pixel fluctuates
    assert 1.4 < gain < 2.2, f"median gain {gain:.2f} outside sqrt(pi) band"
    assert min(gains) > 0.9


def test_psf_kernel_helpers():
    k = default_psf_kernel()
    assert abs(k.sum() - 1.0) < 1e-9
    assert k.shape == (9, 9)
    area = psf_area(k)
    assert 25 <= area <= 35  # ~5x5 effective footprint for sigma=1, 1% cutoff


# --------------------------------------------------------------------------
# fdr_threshold
# --------------------------------------------------------------------------

def test_fdr_on_pure_noise_stays_below_q():
    """BH/FDR on pure-noise candidate z's must keep <5% false positives at
    q=0.05.  Candidates are decimated to one per PSF footprint (as the
    pipeline does) before the BH family is formed."""
    from scipy import ndimage

    from astrostack.star_recovery import _decimate_candidates

    rng = np.random.default_rng(5)
    n = 256
    kern = default_psf_kernel()
    n_pix = n * n
    m_eff = max(n_pix // max(int(psf_area(kern)), 1), 1)
    for seed in (5, 11, 42):
        noise = rng.normal(0.0, 1.0, (n, n))
        lmax = ndimage.maximum_filter(noise, size=5, mode="nearest")
        cand = (noise >= lmax) & (noise > 0.0)
        ys, xs = np.nonzero(cand)
        keep = _decimate_candidates(noise, ys, xs, m_eff)
        z_vals = noise[ys[keep], xs[keep]]
        assert z_vals.size <= m_eff
        cut = fdr_threshold(
            z_vals, q=0.05, m_eff=m_eff, multiplicity=int(psf_area(kern))
        )
        accepted = float((z_vals >= cut).mean()) if np.isfinite(cut) else 0.0
        assert accepted < 0.05, f"seed {seed}: {accepted:.4f} false positives"


def test_fdr_keeps_true_positives_and_caps_noise():
    """With sparse real signals the top candidates pass while noise-only
    candidates stay below the q=0.05 budget."""
    rng = np.random.default_rng(9)
    n = 2000
    z = rng.normal(0.0, 1.0, n)
    z[:20] = rng.normal(5.0, 0.2, 20)  # 20 true positives at 5 sigma
    cut = fdr_threshold(z, q=0.05, m_eff=n)
    assert np.isfinite(cut)
    accepted = z >= cut
    assert accepted[:20].all()  # all true positives above cut
    assert float(accepted[20:].mean()) < 0.05


# --------------------------------------------------------------------------
# end-to-end integration (star_recovery.recover_suppressed_stars)
# --------------------------------------------------------------------------

def _mosaic(value_r, value_g, value_b, star_val=0.0):
    """GRBG 32x32 mosaic with one red-site star at (8, 9)."""
    m = np.full((32, 32), float(value_g), dtype=np.float32)
    m[0::2, 1::2] = value_r
    m[1::2, 0::2] = value_b
    m[8, 9] = star_val
    return m


def _grbg_fits(path: Path, mosaic: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _build_dataset(tmp_path: Path, intact_frames, spike_frame=None, seed=7):
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(40):
        m = _mosaic(1200.0, 1200.0, 1200.0, star_val=4000.0 if i in intact_frames else 0.0)
        if spike_frame is not None and i == spike_frame:
            m[20, 4] = 50000.0  # single-frame hot pixel (G site)
        m = m + rng.normal(0, 5, (32, 32)).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m.astype(np.float32))
        paths.append(p)
    from astrostack.cfa import split_cfa_planes

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)
    return paths, mean_path, mean


def test_psf_fdr_mode_recovers_consistent_star_rejects_spike(tmp_path):
    # star survives in 3 frames spread across the sequence; a hot pixel is
    # single-frame (must not be recovered)
    paths, mean_path, mean = _build_dataset(
        tmp_path, intact_frames={5, 18, 33}, spike_frame=0
    )
    stats = recover_suppressed_stars(
        mean_path, paths, cfa_pattern="GRBG", workers=4, detect_mode="psf_fdr"
    )
    after = fits.getdata(mean_path).astype(np.float32)

    assert stats["detect_mode"] == "psf_fdr"
    star_after = float(after[0, 4, 4])  # star (mosaic 8,9) -> R plane 4,4
    assert star_after > 3000, f"consistent star not recovered: {star_after:.0f}"
    # single-frame spike (G plane (10,2)) must be untouched
    spike_before = float(mean[1, 10, 2])
    spike_after = float(after[1, 10, 2])
    assert abs(spike_after - spike_before) < 1e-3, "single-frame spike blended"
    assert stats["n_stars"] >= 1
    assert stats["gaia_candidates"] == [0, 0, 0]
    hdr = fits.getheader(mean_path)
    assert hdr["STARNSRC"] == stats["n_stars"]


def test_legacy_default_unchanged(tmp_path):
    """Default detect_mode stays 'legacy' and still recovers the star; the
    psf_fdr path runs on the same data without breaking recovery."""
    paths, mean_path, _ = _build_dataset(tmp_path, intact_frames={5, 18, 33})

    # separate master copies: recovery writes in place, so each call gets
    # its own pristine "erased" master
    legacy_path = tmp_path / "master_legacy.fits"
    explicit_path = tmp_path / "master_explicit.fits"
    fits.PrimaryHDU(data=fits.getdata(mean_path).astype(np.float32)).writeto(legacy_path)
    fits.PrimaryHDU(data=fits.getdata(mean_path).astype(np.float32)).writeto(explicit_path)

    stats_legacy = recover_suppressed_stars(
        legacy_path, paths, cfa_pattern="GRBG", workers=4
    )
    assert stats_legacy["detect_mode"] == "legacy"
    after = fits.getdata(legacy_path).astype(np.float32)
    assert float(after[0, 4, 4]) > 3000
    assert stats_legacy["n_stars"] >= 1

    # explicit legacy flag behaves identically
    stats_explicit = recover_suppressed_stars(
        explicit_path, paths, cfa_pattern="GRBG", workers=4, detect_mode="legacy"
    )
    assert stats_explicit["n_stars"] == stats_legacy["n_stars"]
    assert stats_explicit["sources"] == stats_legacy["sources"]


def test_gaia_forced_photometry_fixed_positions():
    """Catalog positions admitted without a trials penalty (z_mf >= 1.5 at
    the fixed pixel); out-of-frame positions and sub-threshold positions are
    excluded; no network / header WCS needed."""
    rng = np.random.default_rng(2)
    sigma = 10.0
    n = 128
    kern = default_psf_kernel()
    resid = rng.normal(0.0, sigma, (n, n))
    # a faint PSF-shaped source with peak ~ 2 sigma at (64, 64)
    yy, xx = np.mgrid[:n, :n]
    g = np.exp(-0.5 * ((xx - 64.0) ** 2 + (yy - 64.0) ** 2))
    g /= g.sum()
    amp = 2.0 * sigma / g.max()
    resid += amp * g
    smap = np.full_like(resid, sigma)
    z_mf = psf_matched_significance(resid, smap, kern)
    assert z_mf[64, 64] >= 1.5  # precondition: catalog star passes the floor

    class WcsAll:
        def world_to_pixel(self, ra, dec):
            return (64.0, 64.0)

    class WcsOneOutside(WcsAll):
        def world_to_pixel(self, ra, dec):
            return (64.0, 64.0) if ra < 150.5 else (500.0, 500.0)

    header = fits.Header()  # no WCS keywords -> header fallback yields nothing

    cands = _gaia_position_candidates(
        [(150.0, 2.0)], WcsAll(), header, [resid], [z_mf], kern
    )
    assert cands[0] == [(64, 64)]
    assert all(len(c) == 0 for c in cands[1:])

    # out-of-frame position excluded
    cands = _gaia_position_candidates(
        [(150.0, 2.0), (151.0, 2.0)], WcsOneOutside(), header, [resid], [z_mf], kern
    )
    assert cands[0] == [(64, 64)]

    # sub-threshold position excluded (no star)
    weak = np.full_like(resid, 0.0)
    z_weak = psf_matched_significance(weak, smap, kern)
    cands = _gaia_position_candidates(
        [(150.0, 2.0)], WcsAll(), header, [weak], [z_weak], kern
    )
    assert all(len(c) == 0 for c in cands)

    # no WCS available -> structural failure fails LOUD (card 50 S4: a
    # broken/mismatched WCS must never silently empty the Gaia set)
    with pytest.raises(WcsMappingError):
        _gaia_position_candidates(
            [(150.0, 2.0)], None, header, [resid], [z_mf], kern
        )
    # all mapped positions off-frame -> loud, not an empty admission
    with pytest.raises(WcsMappingError):
        _gaia_position_candidates(
            [(151.0, 2.0)], WcsOneOutside(), header, [resid], [z_mf], kern
        )
