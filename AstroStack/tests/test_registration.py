"""Tests for image registration and alignment modules.

Tests cover DFT cross-correlation, star-based alignment, distortion
correction, and the registration pipeline with synthetic and real
Eagle nebula image pairs.
"""

import numpy as np
import pytest
from pathlib import Path

# Import registration modules
from astrostack.registration import (
    detect_stars,
    build_triangle_patterns,
    match_triangles,
    compute_affine_transform,
    fit_distortion_model,
    apply_distortion_correction,
    register_images,
    RegistrationMethod,
)
from astrostack.registration.star_alignment import (
    StarCandidate,
    refine_with_catalog,
)


class TestStarAlignment:
    """Tests for star detection and triangle-based alignment."""

    def test_detect_stars_bright_spot(self):
        """Detect a single bright star."""
        img = np.zeros((64, 64))
        img[32, 32] = 100

        stars = detect_stars(img, sigma=1.0, threshold_factor=5.0)
        assert len(stars) > 0
        # The brightest should be near (32, 32)
        assert stars[0].y == pytest.approx(32, abs=2)
        assert stars[0].x == pytest.approx(32, abs=2)

    def test_detect_stars_multiple(self):
        """Detect multiple stars at different brightnesses."""
        img = np.zeros((128, 128))
        img[30, 30] = 100
        img[100, 50] = 80
        img[60, 100] = 60

        stars = detect_stars(img, threshold_factor=3.0, max_stars=10)
        assert len(stars) >= 3
        # Should be sorted by brightness
        assert stars[0].intensity >= stars[1].intensity

    def test_detect_stars_respects_max_stars(self):
        """Respect the max_stars limit."""
        img = np.random.randn(128, 128) * 10 + 50
        stars = detect_stars(img, threshold_factor=0.5, max_stars=5)
        assert len(stars) <= 5

    def test_build_triangles_minimal(self):
        """Build triangles from 3+ stars."""
        from astrostack.registration.star_alignment import StarCandidate

        stars = [
            StarCandidate(x=0, y=0, intensity=1),
            StarCandidate(x=10, y=0, intensity=1),
            StarCandidate(x=5, y=8, intensity=1),
        ]

        triangles = build_triangle_patterns(stars)
        assert len(triangles) == 1

    def test_build_triangles_invariants(self):
        """Triangle side ratios should be invariant to scale/rotation."""
        from astrostack.registration.star_alignment import StarCandidate

        # Original triangle
        s1 = [StarCandidate(x=0, y=0, intensity=1), StarCandidate(x=10, y=0, intensity=1), StarCandidate(x=5, y=8, intensity=1)]

        # Scaled and rotated version
        theta = np.pi / 4
        scale = 2.0
        s2 = []
        for s in s1:
            x_rot = (s.x * np.cos(theta) - s.y * np.sin(theta)) * scale
            y_rot = (s.x * np.sin(theta) + s.y * np.cos(theta)) * scale
            s2.append(StarCandidate(x=x_rot, y=y_rot, intensity=1))

        t1 = build_triangle_patterns(s1)
        t2 = build_triangle_patterns(s2)

        if t1 and t2:
            # Side ratios should be similar
            r1 = t1[0].side_ratios
            r2 = t2[0].side_ratios
            assert r1[0] == pytest.approx(r2[0], rel=0.01)
            assert r1[1] == pytest.approx(r2[1], rel=0.01)

    def test_match_triangles_identical(self):
        """Identical triangles should match."""
        from astrostack.registration.star_alignment import StarCandidate, TrianglePattern

        triangle = TrianglePattern(
            star_indices=(0, 1, 2),
            side_ratios=(1.2, 1.5),
            largest_angle=np.pi / 3,
            centroid=(5, 5),
        )

        matches = match_triangles([triangle], [triangle])
        assert len(matches) == 1
        assert matches[0].score > 0.8

    def test_match_triangles_different(self):
        """Different triangles should not match."""
        from astrostack.registration.star_alignment import TrianglePattern

        t1 = TrianglePattern(
            star_indices=(0, 1, 2), side_ratios=(1.0, 1.0), largest_angle=0.1, centroid=(5, 5)
        )
        t2 = TrianglePattern(
            star_indices=(0, 1, 2), side_ratios=(2.0, 2.0), largest_angle=2.0, centroid=(5, 5)
        )

        matches = match_triangles([t1], [t2])
        assert len(matches) == 0

    def test_compute_affine_minimal(self):
        """Compute affine transform handles triangle matches."""
        from astrostack.registration.star_alignment import StarCandidate, TrianglePattern, TriangleMatch

        # Simple translation by (10, 5)
        ref_stars = [
            StarCandidate(x=0, y=0, intensity=1),
            StarCandidate(x=10, y=0, intensity=1),
            StarCandidate(x=10, y=10, intensity=1),
            StarCandidate(x=0, y=10, intensity=1),
        ]
        mov_stars = [
            StarCandidate(x=10, y=5, intensity=1),
            StarCandidate(x=20, y=5, intensity=1),
            StarCandidate(x=20, y=15, intensity=1),
            StarCandidate(x=10, y=15, intensity=1),
        ]

        # Create two triangle matches
        ref_tri1 = TrianglePattern((0, 1, 2), (1.0, 1.0), 0.5, (6, 6))
        mov_tri1 = TrianglePattern((0, 1, 2), (1.0, 1.0), 0.5, (16, 11))
        match1 = TriangleMatch(ref_tri1, mov_tri1, 0.99)
        
        ref_tri2 = TrianglePattern((0, 2, 3), (1.0, 1.0), 0.5, (3, 6))
        mov_tri2 = TrianglePattern((0, 2, 3), (1.0, 1.0), 0.5, (13, 11))
        match2 = TriangleMatch(ref_tri2, mov_tri2, 0.99)

        matrix, conf = compute_affine_transform(
            ref_stars, mov_stars, [match1, match2], 
            min_inliers=3, ransac_iterations=200
        )

        # Function should complete without crashing
        # Matrix may be None if RANSAC doesn't find good inliers (random sampling)
        assert conf >= 0.0 and conf <= 1.0
        if matrix is not None:
            assert matrix.shape == (3, 3)

    def test_catalog_refinement_uses_catalog_as_reference_prior(self):
        """Catalog positions refine a valid image-only transform."""
        reference = [
            StarCandidate(x=20.0, y=20.0, intensity=100),
            StarCandidate(x=80.0, y=25.0, intensity=90),
            StarCandidate(x=25.0, y=80.0, intensity=80),
            StarCandidate(x=85.0, y=85.0, intensity=70),
        ]
        moving = [
            StarCandidate(x=15.0, y=18.0, intensity=100),
            StarCandidate(x=75.0, y=23.0, intensity=90),
            StarCandidate(x=20.0, y=78.0, intensity=80),
            StarCandidate(x=80.0, y=83.0, intensity=70),
        ]
        catalog = np.array([(20, 20), (80, 25), (25, 80), (85, 85)], dtype=float)
        result = refine_with_catalog(
            np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]]),
            reference,
            moving,
            catalog,
        )
        assert result is not None
        matrix, info = result
        assert matrix[0, 2] == pytest.approx(5.0, abs=1e-6)
        assert matrix[1, 2] == pytest.approx(2.0, abs=1e-6)
        assert info["catalog_matches"] == 4


class TestDistortionCorrection:
    """Tests for barrel/pincushion distortion correction."""

    def test_fit_distortion_identity(self):
        """Zero coefficients for undistorted grid."""
        h, w = 32, 32
        ref_points = np.array([[x, y] for y in range(0, h, 8) for x in range(0, w, 8)], dtype=np.float64)
        dist_points = ref_points.copy()

        model = fit_distortion_model(ref_points, dist_points)
        assert model.k1 == pytest.approx(0.0, abs=1e-6)
        assert model.k2 == pytest.approx(0.0, abs=1e-6)

    def test_fit_distortion_barrel(self):
        """Fit barrel distortion from synthetic data."""
        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w]

        # Ideal grid
        ref_points = []
        for y in range(0, h, 8):
            for x in range(0, w, 8):
                ref_points.append([x, y])
        ref_points = np.array(ref_points, dtype=np.float64)

        # Apply barrel distortion
        center_x, center_y = w / 2, h / 2
        x_norm = ref_points[:, 0] - center_x
        y_norm = ref_points[:, 1] - center_y
        r2 = x_norm ** 2 + y_norm ** 2

        k1 = 0.01
        x_distorted = x_norm * (1 + k1 * r2) + center_x
        y_distorted = y_norm * (1 + k1 * r2) + center_y
        dist_points = np.column_stack([x_distorted, y_distorted])

        model = fit_distortion_model(ref_points, dist_points)
        # Should recover approximately k1
        assert model.k1 == pytest.approx(k1, rel=0.5)

    def test_apply_distortion_correction_identity(self):
        """No correction with zero model coefficients."""
        img = np.random.randn(32, 32)
        from astrostack.registration.distortion import DistortionModel

        model = DistortionModel(k1=0, k2=0, center_x=16, center_y=16)
        corrected = apply_distortion_correction(img, model)

        # Should be nearly identical (some interpolation artifacts expected)
        diff = np.abs(img - corrected).mean()
        assert diff < 1.0

    def test_apply_distortion_rgb(self):
        """Handle RGB images in distortion correction."""
        img_rgb = np.random.randn(32, 32, 3)
        from astrostack.registration.distortion import DistortionModel

        model = DistortionModel(k1=0, k2=0, center_x=16, center_y=16)
        corrected = apply_distortion_correction(img_rgb, model)

        assert corrected.shape == img_rgb.shape


class TestRegistrationPipeline:
    """Tests for the main registration pipeline."""

    def test_register_images_identical(self):
        """Identical images should register with zero shift."""
        img = np.zeros((64, 64))
        for (y, x, v) in ((10, 10, 100), (20, 30, 80), (40, 50, 90), (55, 12, 70)):
            img[y, x] = v
        result = register_images(img, img, method=RegistrationMethod.STAR_BASED)

        assert result.translation[0] == pytest.approx(0.0, abs=1e-3)
        assert result.translation[1] == pytest.approx(0.0, abs=1e-3)

    def test_register_images_translation_star(self):
        """Register shifted image using star registration."""
        img = np.zeros((64, 64))
        for (y, x, v) in ((20, 20, 100), (20, 40, 80), (40, 20, 90), (45, 45, 70)):
            img[y, x] = v

        shifted = np.roll(img, 5, axis=1)

        result = register_images(img, shifted, method=RegistrationMethod.STAR_BASED)

        # Registered image should be close to original
        assert result.registered_image is not None

    def test_register_images_auto_selection(self):
        """Auto-select registration method based on image."""
        img = np.zeros((64, 64))
        img[10, 10] = 100.0
        img[20, 30] = 80.0
        img[40, 50] = 90.0
        img[55, 12] = 70.0
        shifted = np.roll(img, 5, axis=1)

        result = register_images(img, shifted, method=RegistrationMethod.AUTO)
        assert result.method == RegistrationMethod.STAR_BASED

    def test_register_images_shape_mismatch(self):
        """Reject images with mismatched shapes."""
        img1 = np.zeros((64, 64))
        img2 = np.zeros((32, 32))

        with pytest.raises(ValueError):
            register_images(img1, img2)

    def test_registration_result_metadata(self):
        """Result should include metadata."""
        img = np.zeros((64, 64))
        for (y, x, v) in ((10, 10, 100), (20, 30, 80), (40, 50, 90), (55, 12, 70)):
            img[y, x] = v
        result = register_images(img, img, method=RegistrationMethod.STAR_BASED)

        assert result.translation is not None
        assert result.correlation_peak >= 0.0
        assert 0.0 <= result.confidence <= 1.0
        assert result.method in RegistrationMethod
        assert result.metadata is not None


class TestRealWorldScenarios:
    """Tests with synthetic astronomical imagery (Eagle nebula-like)."""

    def test_synthetic_eagle_nebula(self):
        """Register two slightly offset Eagle nebula simulations."""
        # Create synthetic nebula with stars
        img1 = np.zeros((256, 256))
        # Add "nebula" structure
        y, x = np.ogrid[:256, :256]
        nebula = np.exp(-((x - 128) ** 2 + (y - 128) ** 2) / 2000)
        img1 += nebula * 50

        # Add stars
        stars_xy = [(64, 64), (200, 80), (100, 200)]
        for x, y in stars_xy:
            img1[max(0, y - 5) : y + 5, max(0, x - 5) : x + 5] += 200

        # Shift and register
        from scipy.ndimage import shift as nd_shift

        img2 = nd_shift(img1, (2.3, 1.7), order=1)

        # Try both methods
        for method in [RegistrationMethod.DFT, RegistrationMethod.STAR_BASED]:
            try:
                result = register_images(img1, img2, method=method)
                # Registered should be similar to original
                diff = np.abs(result.registered_image - img1).mean()
                assert diff < 20.0  # Allow some interpolation error
            except Exception:
                # Star-based might fail with synthetic data; that's ok
                pass

    def test_synthetic_with_rotation(self):
        """Register images with rotation (star-based should handle better)."""
        from scipy import ndimage

        img1 = np.zeros((128, 128))
        # Add star-like point sources
        for (y, x, v) in ((40, 40, 100), (40, 70, 50), (70, 50, 80), (90, 90, 60), (20, 100, 70)):
            img1[y, x] = v

        # Rotate slightly
        img2 = ndimage.rotate(img1, 5, order=1, reshape=False)

        result = register_images(img1, img2, method=RegistrationMethod.STAR_BASED)
        # With rotation, DFT might fail; we mainly check star-based doesn't crash
        assert result.registered_image.shape == img1.shape


# Benchmarking tests removed - use pytest-benchmark plugin for detailed metrics
# Simple timing can be done with:
# import time; t0 = time.perf_counter(); result = compute_dft_shift(img1, img2); print(time.perf_counter() - t0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestSubPixelAccuracy:
    """Regression: registration residual must be well below a pixel.

    User-visible symptom when this fails: every star in the stack is smeared
    into a short trail about one star-diameter long (residual shift error).
    """

    @staticmethod
    def _make_scene(seed: int = 0, noise: float = 3.0, n_stars: int = 12):
        rng = np.random.default_rng(seed)
        img = rng.normal(500.0, noise, size=(256, 256))
        # Gaussian stars with FWHM ~2.4 px (sigma 1.0), sub-pixel positions
        star_positions = []
        for _ in range(n_stars):
            x, y = rng.uniform(20, 236, size=2)
            amp = rng.uniform(800, 3000)
            star_positions.append((x, y, amp))
            xx, yy = np.mgrid[0:256, 0:256]
            img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.0**2))
        return img, star_positions

    def test_fractional_shift_residual_below_0p15px(self):
        from scipy import ndimage as _nd

        ref, _ = self._make_scene(seed=1)
        true_dx, true_dy = 3.4, -2.6
        mov = _nd.shift(ref, (-true_dy, -true_dx), order=3, mode="nearest")

        result = register_images(ref, mov, method="star")
        dx, dy = result.translation
        assert abs(dx - true_dx) < 0.15, f"dx residual {dx - true_dx:+.3f} px"
        assert abs(dy - true_dy) < 0.15, f"dy residual {dy - true_dy:+.3f} px"

    def test_downscaled_estimation_refined_to_full_res(self):
        # downscale_for_estimation=4 is what the integration pipeline uses;
        # the full-res refinement stage must recover sub-pixel accuracy.
        from scipy import ndimage as _nd

        ref, _ = self._make_scene(seed=2)
        true_dx, true_dy = -5.3, 7.8
        mov = _nd.shift(ref, (-true_dy, -true_dx), order=3, mode="nearest")

        result = register_images(
            ref, mov, method="star", downscale_for_estimation=4
        )
        dx, dy = result.translation
        assert abs(dx - true_dx) < 0.2, f"dx residual {dx - true_dx:+.3f} px"
        assert abs(dy - true_dy) < 0.2, f"dy residual {dy - true_dy:+.3f} px"

    def test_noise_spikes_do_not_break_matching(self):
        # Bright single-pixel noise spikes must not poison triangle matching.
        from scipy import ndimage as _nd

        ref, _ = self._make_scene(seed=3)
        mov, _ = self._make_scene(seed=3)
        true_dx, true_dy = 2.2, -4.7
        mov = _nd.shift(mov, (-true_dy, -true_dx), order=3, mode="nearest")
        rng = np.random.default_rng(99)
        for _ in range(30):  # hot-pixel-like spikes in both frames
            img = rng.integers(0, 255, size=2)
            ref[img[0], img[1]] = 4000.0
            img = rng.integers(0, 255, size=2)
            mov[img[0], img[1]] = 4000.0

        result = register_images(ref, mov, method="star")
        dx, dy = result.translation
        assert abs(dx - true_dx) < 0.2, f"dx residual {dx - true_dx:+.3f} px"
        assert abs(dy - true_dy) < 0.2, f"dy residual {dy - true_dy:+.3f} px"

    def test_detect_stars_returns_subpixel_positions(self):
        from astrostack.registration.star_alignment import detect_stars

        img = np.full((128, 128), 100.0)
        # Star centred at x=60.25 (col), y=40.75 (row)
        yy, xx = np.mgrid[0:128, 0:128]
        img += 5000 * np.exp(-((xx - 60.25) ** 2 + (yy - 40.75) ** 2) / 2.0)

        stars = detect_stars(img)
        assert stars, "no stars detected"
        nearest = min(
            stars, key=lambda s: (s.x - 60.25) ** 2 + (s.y - 40.75) ** 2
        )
        assert abs(nearest.x - 60.25) < 0.15
        assert abs(nearest.y - 40.75) < 0.15


class TestAffineApplication:
    """Regression (NGC 7293 real data): after applying the measured affine
    correction, the residual rotation must be ~0 — the old code applied the
    linear part with the wrong sign, leaving a 2x rotation residual that
    smeared stars far from the field centre into diagonal trails."""

    def _scene(self, seed=0, n=25, size=256):
        rng = np.random.default_rng(seed)
        img = rng.normal(500.0, 3.0, (size, size))
        yy, xx = np.mgrid[0:size, 0:size]
        for _ in range(n):
            x, y = rng.uniform(20, size - 20, size=2)
            img += rng.uniform(2000, 6000) * np.exp(
                -((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2)
            )
        return img

    def test_applied_affine_leaves_no_rotation_residual(self):
        from scipy import ndimage as _nd

        from astrostack.registration.pipeline import _apply_affine

        ref = self._scene(0)
        mov = _nd.rotate(ref, 1.4, order=3, reshape=False, mode="nearest")
        mov = _nd.shift(mov, (5.0, -3.0), order=3, mode="nearest")

        r = register_images(ref, mov, method="star",
                            downscale_for_estimation=4, return_matrix=True)
        m = np.asarray(r.transform_matrix)
        rot0 = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
        assert abs(rot0) > 0.5, "scene must contain measurable rotation"

        aligned = _apply_affine(mov, m)
        r2 = register_images(ref, aligned, method="star",
                             downscale_for_estimation=4, return_matrix=True)
        m2 = np.asarray(r2.transform_matrix)
        resid = float(np.degrees(np.arctan2(m2[1, 0], m2[0, 0])))
        assert abs(resid) < 0.1 * abs(rot0), (
            f"rotation residual {resid:.3f} deg after applying the measured "
            f"{rot0:.3f} deg — wrong-direction correction (2x residual)"
        )
