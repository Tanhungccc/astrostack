#!/usr/bin/env python3
"""
Demo script for quality estimation module.

Demonstrates PSF fitting, star detection, FWHM measurement, and quality scoring.
"""

import numpy as np
import matplotlib.pyplot as plt
from astrostack.quality import (
    detect_and_refine_stars,
    extract_star_image,
    fit_psf_auto,
    measure_image_fwhm,
    compute_quality_score,
    rank_images_by_quality,
)


def generate_synthetic_star(size=64, fwhm=3.0, amplitude=1000.0, 
                           background=100.0, noise=10.0):
    """Generate synthetic star for demonstration."""
    center = size / 2
    y, x = np.ogrid[:size, :size]
    r = np.sqrt((x - center)**2 + (y - center)**2)
    
    sigma = fwhm / 2.355
    star = amplitude * np.exp(-(r / sigma)**2) + background
    
    if noise > 0:
        star += np.random.normal(0, noise, star.shape)
    
    return star


def generate_star_field(width=512, height=512, num_stars=20, 
                       fwhm_range=(2.0, 4.0), noise=10.0):
    """Generate synthetic star field."""
    image = np.random.normal(100, noise, (height, width))
    
    positions = []
    for _ in range(num_stars):
        x = np.random.randint(32, width - 32)
        y = np.random.randint(32, height - 32)
        amplitude = np.random.uniform(500, 2000)
        fwhm = np.random.uniform(*fwhm_range)
        
        star_size = 32
        star = generate_synthetic_star(star_size, fwhm, amplitude, 0, 0)
        
        y1, y2 = y - star_size//2, y + star_size//2
        x1, x2 = x - star_size//2, x + star_size//2
        image[y1:y2, x1:x2] += star - 100
        
        positions.append((x, y, fwhm))
    
    return image, positions


def demo_star_detection():
    """Demonstrate star detection."""
    print("=" * 60)
    print("DEMO 1: Star Detection")
    print("=" * 60)
    
    # Generate star field
    image, true_positions = generate_star_field(width=256, height=256, 
                                               num_stars=15, noise=10)
    
    # Detect stars
    stars = detect_and_refine_stars(image, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=20)
    
    print(f"\nGenerated {len(true_positions)} synthetic stars")
    print(f"Detected {len(stars)} stars")
    print("\nTop 5 brightest stars:")
    for i, star in enumerate(stars[:5]):
        print(f"  {i+1}. Position: ({star.x:.2f}, {star.y:.2f}), "
              f"Brightness: {star.brightness:.1f}, SNR: {star.snr:.1f}")


def demo_psf_fitting():
    """Demonstrate PSF fitting."""
    print("\n" + "=" * 60)
    print("DEMO 2: PSF Fitting")
    print("=" * 60)
    
    # Generate single star
    star_image = generate_synthetic_star(size=32, fwhm=3.5, 
                                        amplitude=1000, noise=5)
    
    # Fit PSF
    result = fit_psf_auto(star_image, center=(16, 16), robust=True)
    
    print(f"\nTrue FWHM: 3.5 pixels")
    print(f"\nFit result:")
    print(f"  Profile type: {result.profile_type}")
    print(f"  FWHM: {result.fwhm:.2f} pixels")
    print(f"  R²: {result.r_squared:.4f}")
    print(f"  Success: {result.success}")
    
    if result.parameters:
        print(f"  Parameters:")
        for key, value in result.parameters.items():
            print(f"    {key}: {value:.3f}")


def demo_fwhm_measurement():
    """Demonstrate FWHM measurement."""
    print("\n" + "=" * 60)
    print("DEMO 3: FWHM Measurement")
    print("=" * 60)
    
    # Generate image with known FWHM
    image, _ = generate_star_field(width=512, height=512, num_stars=25,
                                   fwhm_range=(3.0, 3.5), noise=8)
    
    # Measure FWHM
    measurement = measure_image_fwhm(image, pixel_scale=1.5, 
                                     num_stars=20, method='psf')
    
    print(f"\nTrue FWHM range: 3.0-3.5 pixels")
    print(f"Measured median FWHM: {measurement.fwhm_pixels:.2f} pixels")
    
    if measurement.fwhm_arcseconds:
        print(f"FWHM in arcseconds: {measurement.fwhm_arcseconds:.2f}\"")
        print(f"(using plate scale: 1.5 arcsec/pixel)")


def demo_quality_scoring():
    """Demonstrate quality scoring."""
    print("\n" + "=" * 60)
    print("DEMO 4: Quality Scoring")
    print("=" * 60)
    
    # Generate three images with different quality
    print("\nGenerating images with different quality...")
    
    # Good quality
    good_image, _ = generate_star_field(width=512, height=512, num_stars=30,
                                       fwhm_range=(2.3, 2.7), noise=5)
    
    # Medium quality
    medium_image, _ = generate_star_field(width=512, height=512, num_stars=25,
                                         fwhm_range=(3.5, 4.5), noise=10)
    
    # Poor quality
    poor_image, _ = generate_star_field(width=512, height=512, num_stars=15,
                                       fwhm_range=(5.0, 7.0), noise=20)
    
    # Score each image
    images = [
        ("Good (sharp, low noise)", good_image),
        ("Medium (moderate FWHM, noise)", medium_image),
        ("Poor (poor seeing, high noise)", poor_image)
    ]
    
    scores = []
    for label, image in images:
        quality = compute_quality_score(image, ideal_fwhm=2.5, num_stars=20)
        scores.append(quality)
        
        print(f"\n{label}:")
        print(f"  Overall score: {quality.score:.1f}/100")
        print(f"  FWHM: {quality.metrics.fwhm_pixels:.2f} px (score: {quality.metrics.fwhm_score:.3f})")
        print(f"  SNR: {quality.metrics.snr:.1f} (score: {quality.metrics.snr_score:.3f})")
        print(f"  Saturation: {quality.metrics.saturation*100:.1f}% (score: {quality.metrics.saturation_score:.3f})")
        print(f"  Stars detected: {quality.metrics.num_stars}")
    
    # Rank images
    ranked = rank_images_by_quality(scores)
    print(f"\nRanked order (best to worst): {[i+1 for i in ranked]}")


def demo_workflow():
    """Demonstrate typical stacking workflow."""
    print("\n" + "=" * 60)
    print("DEMO 5: Image Selection Workflow")
    print("=" * 60)
    
    # Simulate 10 frames with varying quality
    print("\nSimulating 10 frames with varying quality...")
    
    frames = []
    scores = []
    
    for i in range(10):
        # Random quality variations
        fwhm_base = np.random.uniform(2.5, 5.0)
        noise = np.random.uniform(5, 15)
        num_stars = np.random.randint(20, 40)
        
        image, _ = generate_star_field(
            width=256, height=256,
            num_stars=num_stars,
            fwhm_range=(fwhm_base, fwhm_base + 0.5),
            noise=noise
        )
        
        quality = compute_quality_score(image, ideal_fwhm=2.5, num_stars=15)
        
        frames.append(image)
        scores.append(quality)
        
        print(f"  Frame {i+1:2d}: Quality={quality.score:5.1f}, "
              f"FWHM={quality.metrics.fwhm_pixels:.2f}px, "
              f"SNR={quality.metrics.snr:.1f}")
    
    # Select best 50%
    from astrostack.quality import select_best_images
    best_indices = select_best_images(scores, fraction=0.5)
    
    print(f"\nSelected {len(best_indices)} best frames for stacking:")
    print(f"  Frame indices: {sorted([i+1 for i in best_indices])}")
    print(f"  Average quality: {np.mean([scores[i].score for i in best_indices]):.1f}")
    print(f"  Rejected frames: {sorted([i+1 for i in range(10) if i not in best_indices])}")


def main():
    """Run all demonstrations."""
    print()
    print("=" * 60)
    print("  AstroStack Quality Estimation Module Demo")
    print("=" * 60)
    
    np.random.seed(42)  # Reproducible results
    
    demo_star_detection()
    demo_psf_fitting()
    demo_fwhm_measurement()
    demo_quality_scoring()
    demo_workflow()
    
    print("\n" + "=" * 60)
    print("All demonstrations complete!")
    print("=" * 60)
    print("\nFor real data, use:")
    print("  from astropy.io import fits")
    print("  image = fits.open('your_image.fits')[0].data")
    print("  quality = compute_quality_score(image)")
    print()


if __name__ == '__main__':
    main()
