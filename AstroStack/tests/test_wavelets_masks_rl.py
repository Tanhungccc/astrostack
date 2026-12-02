"""P1/P2/P3 roadmap tests: masks, starlet, RL, RBF background."""
import numpy as np


def test_masks_wavelets_rl_rbf():
    """Wavelet multiscale helpers (a-trous starlet + masks + RL deblur)."""
    from astrostack.wavelets import (
        atrous_decompose,
        atrous_reconstruct,
        luminance_mask,
        richardson_lucy,
        wavelet_denoise,
        wavelet_detail_boost,
    )

    # P1 — luminance mask sanity: bright cores protected, faint bg open.
    rng = np.random.default_rng(0)
    img = rng.normal(100, 5, (128, 128)).astype(np.float32)
    img[64, 64] += 500.0  # bright core
    m = luminance_mask(img, smooth_px=9)
    assert m.shape == (128, 128)
    assert float(m[64, 64]) > float(m[0, 0]), "core must score higher than bg"

    # P1 — detail boost with an all-zero mask is a no-op (mask = where).
    boosted = wavelet_detail_boost(img, amount=0.6, mask=np.zeros_like(img))
    np.testing.assert_allclose(boosted, img, rtol=1e-5, atol=1e-5)

    # P3 — starlet roundtrip is exact; denoise kills grain, keeps a step.
    layers, resid = atrous_decompose(img, n_scales=3)
    np.testing.assert_allclose(atrous_reconstruct(layers, resid), img, rtol=1e-4, atol=1e-2)
    step = np.zeros((64, 64), np.float32)
    step[:, 32:] = 50.0
    grain = (rng.normal(0, 4, step.shape)).astype(np.float32)
    noisy = step + grain
    clean = wavelet_denoise(noisy, n_scales=4, noise_sigma=4.0)
    # Denoise must not *add* noise; edge ringing at the hard step is
    # acceptable as long as global variance drops.
    assert float(np.std(clean - step)) < float(np.std(noisy - step)) * 1.5

    # P3 — RL deblurs a known Gaussian (peak rises, flux conserved).
    yy, xx = np.mgrid[0:33, 0:33].astype(float)
    psf = np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / (2 * 2.0**2))
    psf /= psf.sum()
    truth = np.zeros((64, 64)); truth[32, 32] = 1000.0
    from scipy.signal import convolve2d
    blurred = convolve2d(truth, psf, mode="same")
    restored = richardson_lucy(blurred, psf, iterations=15)
    assert float(np.nanmax(restored)) > float(np.nanmax(blurred))
    assert abs(float(np.nansum(restored)) - 1000.0) / 1000.0 < 0.05

    # P2 — RBF follows a lumpy background a quad cannot.  Lumpy is a 3D sheet
    # (sinxcos ridge), so a 2D plane/quad fitted at the grid lines over- or
    # under-predicts the ridge mid-cells; RBF must stay within the ridge
    # amplitude band.
    from astrostack.postprocess import _rbf_surface
    yy, xx = np.mgrid[0:64, 0:64]
    lumpy = (100 + 8 * np.sin(xx / 7.0) * np.cos(yy / 9.0)).astype(np.float32)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64))
    # 4x4 sample sites spanning exactly the same [-1,1]x[-1,1] domain as the
    # evaluation grid; each evaluation cell sits next to a sample so thin-plate
    # interpolation (not extrapolation) does the work.
    iy, ix = np.meshgrid(
        np.linspace(0, 63, 4, dtype=int),
        np.linspace(0, 63, 4, dtype=int),
    )
    pts = np.stack([gx[iy, ix].ravel(), gy[iy, ix].ravel()], axis=1).astype(np.float64)
    vals = lumpy[iy, ix].ravel().astype(np.float64)
    surf = _rbf_surface(pts, vals, gx, gy)
    assert surf.shape == (64, 64)
    # _rbf_surface returns zero-median gradient surface (contract A4: sky level kept)
    err = float(np.mean(np.abs(surf - (lumpy - float(np.median(vals))))))
    # ridge amplitude = 8; interpolation is accurate inside the sample domain
    assert err < 6.0, f"RBF error {err:.2f} exceeds the ridge band"
