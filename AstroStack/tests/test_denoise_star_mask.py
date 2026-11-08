"""Star-protection masks for denoise (research B3 P1)."""
import numpy as np
import pytest

from astrostack.denoise import bm3d_denoise, make_star_mask
from astrostack.postprocess import epf_denoise, nlmeans_denoise


def _scene_with_star(size: int = 256, star_amp: float = 3000.0) -> np.ndarray:
    rng = np.random.default_rng(19)
    img = 1000.0 + rng.normal(0.0, 15.0, (size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    img += star_amp * np.exp(
        -((yy - size / 2) ** 2 + (xx - size / 2) ** 2) / (2.0 * 4.0 ** 2)
    )
    return img.astype(np.float32)


def _star_flux(img: np.ndarray) -> float:
    h, w = img.shape
    cy, cx = h // 2, w // 2
    patch = img[cy - 12 : cy + 13, cx - 12 : cx + 13]
    bg = float(np.median(img[cy - 30 : cy + 31, cx - 30 : cx + 31]))
    return float(patch.sum() - bg * patch.size)


def test_make_star_mask_marks_star_core() -> None:
    img = _scene_with_star()
    mask = make_star_mask(img)
    assert mask.shape == img.shape
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    assert mask[cy, cx] == pytest.approx(1.0, abs=0.01)
    # Away from the star the mask must be ~0 (background).
    assert mask[10, 10] < 0.05


def test_make_star_mask_empty_field_no_crash() -> None:
    rng = np.random.default_rng(3)
    img = (1000.0 + rng.normal(0, 15, (128, 128))).astype(np.float32)
    mask = make_star_mask(img)
    assert mask.shape == img.shape
    assert mask.min() >= 0.0 and mask.max() <= 1.0


def test_star_mask_protects_flux_across_denoisers() -> None:
    """Protected denoise keeps star flux; unprotected dims it."""
    img = _scene_with_star()
    truth = _star_flux(img)
    for denoise in (nlmeans_denoise, epf_denoise, bm3d_denoise):
        protected = denoise(img)
        unprotected = denoise(img, protect_stars=False)
        flux_p = _star_flux(protected)
        flux_u = _star_flux(unprotected)
        assert flux_p >= truth * 0.97, (
            f"{denoise.__name__}: protected flux {flux_p:.0f} dropped >3%"
        )
        assert flux_p > flux_u, (
            f"{denoise.__name__}: protected {flux_p:.0f} <= unprotected {flux_u:.0f}"
        )


def test_star_mask_background_still_denoised() -> None:
    img = _scene_with_star()
    protected = nlmeans_denoise(img)
    bg = protected[10:40, 10:40]
    assert float(bg.std()) < float(img[10:40, 10:40].std())
