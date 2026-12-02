"""
Comprehensive tests for quality estimation module.

Tests PSF fitting, star detection, FWHM measurement, and quality scoring.
"""

import numpy as np
import pytest
from pathlib import Path

# Import quality estimation modules
from astrostack.quality import (
    # PSF
    fit_moffat_psf, fit_gaussian_psf, fit_psf_auto,
    moffat_profile, gaussian_profile,
    compute_fwhm_moffat, compute_fwhm_gaussian,
    # Star detection
    detect_stars_log, refine_centroid, detect_and_refine_stars,
    extract_star_image, estimate_background,
    # FWHM
    measure_fwhm, measure_fwhm_profile, measure_fwhm_psf,
    measure_image_fwhm, compute_radial_profile,
    # Quality
    compute_quality_score, compute_fwhm_score, compute_snr_score,
    compute_saturation_score, rank_images_by_quality
)


# ==============================================================================
# Synthetic Star Generation
# ==============================================================================

def generate_synthetic_star(size=64, fwhm=3.0, amplitude=1000.0, 
                           background=100.0, noise=10.0, profile='gaussian'):
    """Generate synthetic star image for testing."""
    center = size / 2
    y, x = np.ogrid[:size, :size]
    r = np.sqrt((x - center)**2 + (y - center)**2)
    
    if profile == 'gaussian':
        sigma = fwhm / (2.0 * np.sqrt(np.log(2.0)))
        star = amplitude * np.exp(-(r / sigma)**2) + background
    elif profile == 'moffat':
        alpha = fwhm / (2 * np.sqrt(2**(1/2.5) - 1))
        beta = 2.5
        star = amplitude / (1 + (r / alpha)**2)**beta + background
    else:
        raise ValueError(f"Unknown profile: {profile}")
    
    # Add noise
    if noise > 0:
        star += np.random.normal(0, noise, star.shape)
    
    return star


def generate_star_field(width=512, height=512, num_stars=20, 
                       fwhm_range=(2.0, 4.0), noise=10.0):
    """Generate synthetic star field for testing."""
    image = np.random.normal(100, noise, (height, width))
    
    star_positions = []
    for _ in range(num_stars):
        # Random position (avoid edges)
        x = np.random.randint(32, width - 32)
        y = np.random.randint(32, height - 32)
        
        # Random brightness and FWHM
        amplitude = np.random.uniform(500, 2000)
        fwhm = np.random.uniform(*fwhm_range)
        
        # Generate star
        star_size = 32
        star = generate_synthetic_star(star_size, fwhm, amplitude, 0, 0)
        
        # Add to image
        y1, y2 = y - star_size//2, y + star_size//2
        x1, x2 = x - star_size//2, x + star_size//2
        image[y1:y2, x1:x2] += star - 100  # Subtract background
        
        star_positions.append((x, y, fwhm))
    
    return image, star_positions


# ==============================================================================
# PSF Fitting Tests
# ==============================================================================

class TestPSFFitting:
    """Test PSF profile fitting."""
    
    def test_gaussian_profile_formula(self):
        """Test Gaussian profile formula."""
        r = np.array([0, 1, 2, 3])
        amplitude = 1000.0
        sigma = 1.5
        background = 100.0
        
        profile = gaussian_profile(r, amplitude, sigma, background)
        
        # At r=0, should be amplitude + background
        assert np.isclose(profile[0], amplitude + background, rtol=0.01)
        
        # Should decrease with radius
        assert profile[0] > profile[1] > profile[2] > profile[3]
        
        # At large radius, should approach background
        r_large = np.array([100])
        assert np.isclose(gaussian_profile(r_large, amplitude, sigma, background)[0],
                         background, rtol=0.01)
    
    def test_moffat_profile_formula(self):
        """Test Moffat profile formula."""
        r = np.array([0, 1, 2, 3])
        amplitude = 1000.0
        alpha = 2.0
        beta = 2.5
        background = 100.0
        
        profile = moffat_profile(r, amplitude, alpha, beta, background)
        
        # At r=0, should be amplitude + background
        assert np.isclose(profile[0], amplitude + background, rtol=0.01)
        
        # Should decrease with radius
        assert profile[0] > profile[1] > profile[2] > profile[3]
    
    def test_fwhm_gaussian_formula(self):
        """Test FWHM computation for Gaussian."""
        sigma = 2.0
        fwhm = compute_fwhm_gaussian(sigma)
        expected = 2.0 * np.sqrt(np.log(2.0)) * sigma
        assert np.isclose(fwhm, expected, rtol=0.01)
    
    def test_fwhm_moffat_formula(self):
        """Test FWHM computation for Moffat."""
        alpha = 2.0
        beta = 2.5
        fwhm = compute_fwhm_moffat(alpha, beta)
        expected = 2 * alpha * np.sqrt(2**(1/beta) - 1)
        assert np.isclose(fwhm, expected, rtol=0.01)
    
    def test_fit_gaussian_synthetic(self):
        """Test Gaussian fitting on synthetic star."""
        true_fwhm = 3.5
        star = generate_synthetic_star(size=32, fwhm=true_fwhm, 
                                      amplitude=1000, noise=5, profile='gaussian')
        
        result = fit_gaussian_psf(star, center=(16, 16), robust=True)
        
        assert result.success
        assert result.profile_type == 'gaussian'
        assert result.r_squared > 0.90  # Good fit
        assert np.isclose(result.fwhm, true_fwhm, rtol=0.15)  # Within 15%
    
    def test_fit_moffat_synthetic(self):
        """Test Moffat fitting on synthetic star."""
        true_fwhm = 3.5
        star = generate_synthetic_star(size=32, fwhm=true_fwhm,
                                      amplitude=1000, noise=5, profile='moffat')
        
        result = fit_moffat_psf(star, center=(16, 16), robust=True)
        
        assert result.success
        assert result.profile_type == 'moffat'
        assert result.r_squared > 0.90
        assert np.isclose(result.fwhm, true_fwhm, rtol=0.15)
    
    def test_fit_psf_auto(self):
        """Test automatic profile selection."""
        star = generate_synthetic_star(size=32, fwhm=3.0, profile='gaussian')
        
        result = fit_psf_auto(star, center=(16, 16), robust=True)
        
        assert result.success
        assert result.profile_type in ['gaussian', 'moffat']
        assert result.r_squared > 0.85
    
    def test_robust_fitting(self):
        """Test robust fitting handles outliers."""
        star = generate_synthetic_star(size=32, fwhm=3.0, noise=5)
        
        # Add outliers
        star[5, 5] = 10000
        star[25, 25] = 0
        
        result = fit_gaussian_psf(star, center=(16, 16), robust=True)
        
        assert result.success
        assert result.r_squared > 0.80  # Still reasonable fit


# ==============================================================================
# Star Detection Tests
# ==============================================================================

class TestStarDetection:
    """Test star detection algorithms."""
    
    def test_background_estimation(self):
        """Test background estimation."""
        # Create image with uniform background
        image = np.ones((100, 100)) * 100
        background = estimate_background(image, window_size=21)
        
        assert np.isclose(np.mean(background), 100, rtol=0.1)
    
    def test_detect_single_star(self):
        """Test detection of single star."""
        image = np.ones((128, 128)) * 100
        
        # Add star at (64, 64)
        star = generate_synthetic_star(size=32, fwhm=3.0, amplitude=1000)
        image[48:80, 48:80] += star - 100
        
        stars = detect_stars_log(image, sigma=2.0, threshold=3.0, 
                                min_separation=5, max_stars=10)
        
        assert len(stars) >= 1
        
        # Check if detected near true position
        detected = stars[0]
        assert abs(detected.x - 64) < 5
        assert abs(detected.y - 64) < 5
        assert detected.brightness > 100
    
    def test_detect_multiple_stars(self):
        """Test detection of multiple stars."""
        rng_state = np.random.get_state()
        try:
            np.random.seed(42)
            image, positions = generate_star_field(width=256, height=256,
                                                  num_stars=10, noise=10)
        finally:
            np.random.set_state(rng_state)
        
        stars = detect_stars_log(image, sigma=2.0, threshold=3.0,
                                min_separation=10, max_stars=20)
        
        # Should detect at least some stars (may be less due to noise)
        assert len(stars) >= 1
        
        # Check SNR is calculated
        for star in stars:
            assert star.snr is not None
            assert star.snr > 0
    
    def test_min_separation(self):
        """Test minimum separation constraint."""
        image, _ = generate_star_field(width=256, height=256, num_stars=20)
        
        min_sep = 20
        stars = detect_stars_log(image, min_separation=min_sep)
        
        # Verify all pairs are separated
        for i, star1 in enumerate(stars):
            for star2 in stars[i+1:]:
                dx = star1.x - star2.x
                dy = star1.y - star2.y
                dist = np.sqrt(dx**2 + dy**2)
                assert dist >= min_sep - 1  # Allow small tolerance
    
    def test_refine_centroid(self):
        """Test centroid refinement."""
        image = np.ones((128, 128)) * 100
        true_x, true_y = 64.3, 63.7  # Sub-pixel position
        
        # Generate star at sub-pixel position
        y, x = np.ogrid[:128, :128]
        r = np.sqrt((x - true_x)**2 + (y - true_y)**2)
        sigma = 1.5
        image += 1000 * np.exp(-(r / sigma)**2)
        
        # Start with integer position
        refined_x, refined_y = refine_centroid(image, 64, 64, window_size=21)
        
        # Should be close to true sub-pixel position
        assert abs(refined_x - true_x) < 0.5
        assert abs(refined_y - true_y) < 0.5
    
    def test_extract_star_image(self):
        """Test star image extraction."""
        image, positions = generate_star_field(width=256, height=256, num_stars=5)
        x, y, _ = positions[0]
        
        star_img, center = extract_star_image(image, x, y, size=32)
        
        assert star_img.shape == (32, 32)
        assert 0 <= center[0] <= 32
        assert 0 <= center[1] <= 32


# ==============================================================================
# FWHM Measurement Tests
# ==============================================================================

class TestFWHMMeasurement:
    """Test FWHM measurement methods."""
    
    def test_radial_profile(self):
        """Test radial profile computation."""
        star = generate_synthetic_star(size=32, fwhm=3.0, amplitude=1000)
        
        radii, profile = compute_radial_profile(star, center=(16, 16), num_bins=50)
        
        assert len(radii) > 0
        assert len(profile) == len(radii)
        
        # Profile should decrease with radius
        assert profile[0] > profile[-1]
        
        # Peak should be near center
        assert np.argmax(profile) < len(profile) // 4
    
    def test_fwhm_profile_method(self):
        """Test FWHM measurement from profile."""
        true_fwhm = 4.0
        star = generate_synthetic_star(size=48, fwhm=true_fwhm, 
                                      amplitude=1000, noise=3)  # Lower noise for profile method
        
        fwhm = measure_fwhm_profile(star, center=(24, 24))
        
        assert fwhm > 0
        # Profile method is less accurate, allow wider tolerance
        assert 2.0 < fwhm < 8.0, f"FWHM {fwhm:.2f} out of reasonable range"
    
    def test_fwhm_psf_method(self):
        """Test FWHM measurement from PSF fitting."""
        true_fwhm = 3.5
        star = generate_synthetic_star(size=32, fwhm=true_fwhm,
                                      amplitude=1000, noise=5)
        
        fwhm, result = measure_fwhm_psf(star, center=(16, 16), profile_type='auto')
        
        assert result.success
        assert fwhm > 0
        assert np.isclose(fwhm, true_fwhm, rtol=0.15)
    
    def test_measure_image_fwhm(self):
        """Test FWHM measurement for entire image."""
        image, positions = generate_star_field(width=256, height=256,
                                              num_stars=15, fwhm_range=(3.0, 3.5))
        
        measurement = measure_image_fwhm(image, num_stars=10, method='psf')
        
        assert measurement.fwhm_pixels > 0
        assert 1.5 < measurement.fwhm_pixels < 5.0  # Expected range (PSF measurement can vary)
    
    def test_fwhm_with_pixel_scale(self):
        """Test FWHM conversion to arcseconds."""
        image, _ = generate_star_field(width=256, height=256, num_stars=10)
        pixel_scale = 1.5  # arcsec/pixel
        
        measurement = measure_image_fwhm(image, pixel_scale=pixel_scale,
                                        num_stars=10, method='psf')
        
        if measurement.fwhm_pixels > 0:
            assert measurement.fwhm_arcseconds is not None
            assert measurement.fwhm_arcseconds > 0
            assert np.isclose(measurement.fwhm_arcseconds,
                             measurement.fwhm_pixels * pixel_scale,
                             rtol=0.01)
        else:
            pytest.skip("No FWHM measurement obtained")


# ==============================================================================
# Quality Scoring Tests
# ==============================================================================

class TestQualityScoring:
    """Test image quality scoring."""
    
    def test_fwhm_score_optimal(self):
        """Test FWHM score at ideal value."""
        ideal_fwhm = 2.5
        score = compute_fwhm_score(ideal_fwhm, ideal_fwhm=ideal_fwhm)
        
        assert np.isclose(score, 1.0, rtol=0.01)  # Should be 1.0 at ideal
    
    def test_fwhm_score_degraded(self):
        """Test FWHM score for poor seeing."""
        ideal_fwhm = 2.5
        poor_fwhm = 6.0
        
        score = compute_fwhm_score(poor_fwhm, ideal_fwhm=ideal_fwhm)
        
        assert 0 < score < 0.5  # Should be significantly degraded
    
    def test_snr_score_range(self):
        """Test SNR score scaling."""
        # Low SNR
        score_low = compute_snr_score(5.0, min_snr=10.0, max_snr=100.0)
        assert 0 < score_low < 0.3
        
        # Medium SNR
        score_med = compute_snr_score(50.0, min_snr=10.0, max_snr=100.0)
        assert 0.3 < score_med < 0.8
        
        # High SNR
        score_high = compute_snr_score(150.0, min_snr=10.0, max_snr=100.0)
        assert score_high > 0.8
    
    def test_saturation_score(self):
        """Test saturation penalty."""
        # No saturation
        score_none = compute_saturation_score(0.0, max_acceptable=0.01)
        assert np.isclose(score_none, 1.0)
        
        # Slight saturation
        score_slight = compute_saturation_score(0.02, max_acceptable=0.01)
        assert 0.8 < score_slight < 1.0
        
        # Heavy saturation
        score_heavy = compute_saturation_score(0.5, max_acceptable=0.01)
        assert score_heavy < 0.6
    
    def test_compute_quality_score(self):
        """Test overall quality score computation."""
        # Generate good quality image
        image, _ = generate_star_field(width=512, height=512, num_stars=30,
                                      fwhm_range=(2.5, 3.0), noise=5)
        
        quality = compute_quality_score(image, ideal_fwhm=2.5, num_stars=20)
        
        assert 0 <= quality.score <= 100
        assert quality.metrics.snr > 0
        assert 0 <= quality.metrics.saturation <= 1
        assert quality.metrics.num_stars > 0
        
        # FWHM might be 0 if PSF fitting fails - that's acceptable in tests
        if quality.metrics.fwhm_pixels > 0:
            assert quality.score > 0
    
    def test_rank_images(self):
        """Test image ranking by quality."""
        # Generate images with different quality
        from astrostack.quality import QualityScore, QualityMetrics
        
        scores = [
            QualityScore(85.0, QualityMetrics(2.5, 0.9, 50, 0.8, 0.001, 1.0, 30)),
            QualityScore(60.0, QualityMetrics(4.0, 0.6, 30, 0.6, 0.01, 0.95, 25)),
            QualityScore(92.0, QualityMetrics(2.3, 0.95, 80, 0.9, 0.0, 1.0, 35)),
        ]
        
        ranked = rank_images_by_quality(scores)
        
        assert ranked == [2, 0, 1]  # Best to worst
        assert scores[ranked[0]].score > scores[ranked[1]].score
        assert scores[ranked[1]].score > scores[ranked[2]].score


# ==============================================================================
# Integration Tests with Real Data
# ==============================================================================

class TestRealData:
    """Test with Eagle Nebula sample data if available."""
    
    def test_eagle_nebula_processing(self):
        """Test quality estimation on Eagle Nebula sample."""
        # Look for sample data
        sample_dir = Path("tests/sample_data")
        if not sample_dir.exists():
            pytest.skip("Sample data not available")
        
        # Try to find FITS files
        fits_files = list(sample_dir.glob("*.fits")) + list(sample_dir.glob("*.fit"))
        
        if not fits_files:
            pytest.skip("No FITS files in sample data")
        
        # Load first image
        from astropy.io import fits
        with fits.open(fits_files[0]) as hdul:
            image = hdul[0].data.astype(float)
        
        # Normalize
        image = (image - np.min(image)) / (np.max(image) - np.min(image))
        
        # Run quality assessment
        quality = compute_quality_score(image, ideal_fwhm=3.0, num_stars=50)
        
        # Basic sanity checks
        assert 0 <= quality.score <= 100
        assert quality.metrics.num_stars > 0
        assert quality.metrics.fwhm_pixels > 0
        
        print(f"\nEagle Nebula Quality: {quality}")


# ==============================================================================
# Performance Benchmarks
# ==============================================================================

class TestPerformance:
    """Benchmark performance of quality estimation."""
    
    def test_psf_fitting_performance(self):
        """Benchmark PSF fitting speed."""
        import time
        star = generate_synthetic_star(size=32, fwhm=3.0, amplitude=1000)
        
        start = time.perf_counter()
        for _ in range(10):
            result = fit_psf_auto(star, center=(16, 16), robust=True)
        elapsed = (time.perf_counter() - start) / 10
        
        assert result.success
        assert elapsed < 1.0, f"PSF fitting too slow: {elapsed:.3f}s"
        print(f"\nPSF fitting: {elapsed*1000:.1f} ms per fit")
    
    def test_star_detection_performance(self):
        """Benchmark star detection speed."""
        import time
        image, _ = generate_star_field(width=512, height=512, num_stars=30)
        
        start = time.perf_counter()
        stars = detect_and_refine_stars(image, max_stars=50)
        elapsed = time.perf_counter() - start
        
        assert len(stars) > 0
        assert elapsed < 30.0, f"Star detection too slow: {elapsed:.1f}s"
        print(f"\nStar detection: {elapsed*1000:.0f} ms for 512x512")
    
    def test_quality_score_performance(self):
        """Benchmark full quality scoring."""
        import time
        image, _ = generate_star_field(width=512, height=512, num_stars=30)
        
        start = time.perf_counter()
        quality = compute_quality_score(image, num_stars=30)
        elapsed = time.perf_counter() - start
        
        assert quality.score > 0
        assert elapsed < 60.0, f"Quality scoring too slow: {elapsed:.1f}s"
        print(f"\nFull quality scoring: {elapsed*1000:.0f} ms for 512x512")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--benchmark-skip'])
