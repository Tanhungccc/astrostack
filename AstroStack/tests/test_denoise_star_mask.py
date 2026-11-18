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


def _reference_full_grid_mask(image, *, star_radius=6.0, dilate=3, feather=2.0):
    """The pre-optimisation full-mgrid implementation, kept as the
    bit-exactness oracle for the bounding-box rasterisation (Chang 2 /
    card 73): same predicate on the same float64 coordinates, so the two
    masks MUST agree elementwise (S27 gate: max |delta| = 0)."""
    from astrostack.denoise.star_mask import _luminance
    from astrostack.quality.star_detection import detect_and_refine_stars

    lum = _luminance(np.asarray(image, dtype=np.float32))
    stars = detect_and_refine_stars(
        lum.astype(np.float32), threshold=5.0,
        min_separation=8, refine=False, max_stars=500,
    )
    mask = np.zeros(lum.shape, dtype=np.float32)
    if not stars:
        return mask
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    for s in stars:
        r2 = (yy - s.y) ** 2 + (xx - s.x) ** 2
        mask += (r2 <= star_radius ** 2).astype(np.float32)
    mask = np.clip(mask, 0.0, 1.0)
    if dilate > 0:
        from scipy.ndimage import binary_dilation, gaussian_filter
        struct = np.ones((3, 3), dtype=bool)
        mask = binary_dilation(mask > 0, structure=struct, iterations=dilate)
        mask = mask.astype(np.float32)
        if feather > 0:
            mask = gaussian_filter(mask, sigma=feather)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def test_star_mask_bbox_rasterisation_is_bit_exact() -> None:
    # stars mid-frame, at the four corners and one overlapping pair
    rng = np.random.default_rng(7)
    size = 128
    img = (1000.0 + rng.normal(0.0, 15.0, (size, size))).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for (cy, cx, amp) in ((64.0, 64.0, 3000.0), (2.0, 2.0, 2500.0),
                          (2.0, 125.0, 2500.0), (125.0, 2.0, 2500.0),
                          (125.0, 125.0, 2500.0),
                          (50.25, 50.75, 2800.0), (52.5, 51.0, 2600.0)):
        img = img + amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.5 ** 2))
    got = make_star_mask(img)
    want = _reference_full_grid_mask(img)
    assert np.array_equal(got, want), (
        f"star mask changed: max |delta| = {np.abs(got - want).max()}")
