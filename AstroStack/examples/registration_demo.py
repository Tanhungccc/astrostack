"""Example usage of the registration module.

Demonstrates DFT and star-based registration on synthetic images.
"""

import numpy as np
from astrostack.registration import (
    compute_dft_shift,
    register_images,
    RegistrationMethod,
    detect_stars,
)


def create_synthetic_star_field(size=(256, 256), num_stars=20):
    """Create a synthetic star field for testing."""
    img = np.zeros(size, dtype=np.float32)
    
    # Add random stars
    for _ in range(num_stars):
        x = np.random.randint(10, size[1] - 10)
        y = np.random.randint(10, size[0] - 10)
        brightness = np.random.uniform(50, 200)
        
        # Add Gaussian star
        yy, xx = np.ogrid[max(0, y-5):min(size[0], y+6), 
                          max(0, x-5):min(size[1], x+6)]
        star = brightness * np.exp(-((xx - x)**2 + (yy - y)**2) / 4.0)
        
        y_slice = slice(max(0, y-5), min(size[0], y+6))
        x_slice = slice(max(0, x-5), min(size[1], x+6))
        img[y_slice, x_slice] += star
    
    # Add background
    img += np.random.randn(*size) * 5 + 30
    
    return np.clip(img, 0, 255).astype(np.float32)


def example_dft_registration():
    """Demonstrate DFT cross-correlation registration."""
    print("=== DFT Registration Example ===\n")
    
    # Create reference image
    ref_img = create_synthetic_star_field()
    print(f"Reference image shape: {ref_img.shape}")
    
    # Create shifted version
    from scipy.ndimage import shift as nd_shift
    mov_img = nd_shift(ref_img, shift=(3.5, 2.7), order=1)
    print(f"Applied shift: (dx=2.7, dy=3.5)")
    
    # Compute DFT shift
    result = compute_dft_shift(ref_img, mov_img)
    print(f"\nDetected shift:")
    print(f"  Integer: dx={result.dx:.1f}, dy={result.dy:.1f}")
    print(f"  Sub-pixel: dx={result.subpixel_dx:.2f}, dy={result.subpixel_dy:.2f}")
    print(f"  Correlation peak: {result.correlation_peak:.4f}")
    
    # Register using pipeline
    reg_result = register_images(ref_img, mov_img, method=RegistrationMethod.DFT)
    print(f"\nRegistered with method: {reg_result.method}")
    print(f"  Translation: {reg_result.translation}")
    print(f"  Confidence: {reg_result.confidence:.3f}")
    
    # Measure alignment error
    error = np.mean(np.abs(reg_result.registered_image - ref_img))
    print(f"  Mean absolute error: {error:.2f}")


def example_star_based_registration():
    """Demonstrate star-based triangle matching registration."""
    print("\n\n=== Star-Based Registration Example ===\n")
    
    # Create reference with distinct stars
    ref_img = create_synthetic_star_field(num_stars=30)
    print(f"Reference image shape: {ref_img.shape}")
    
    # Create rotated and shifted version
    from scipy import ndimage
    mov_img = ndimage.rotate(ref_img, angle=5, reshape=False, order=1)
    mov_img = ndimage.shift(mov_img, shift=(5, 3), order=1)
    print("Applied transformation: 5° rotation + (3, 5) translation")
    
    # Detect stars in both images
    ref_stars = detect_stars(ref_img, max_stars=50)
    mov_stars = detect_stars(mov_img, max_stars=50)
    print(f"\nDetected stars:")
    print(f"  Reference: {len(ref_stars)} stars")
    print(f"  Moving: {len(mov_stars)} stars")
    
    # Register using star-based method
    try:
        reg_result = register_images(
            ref_img, mov_img, 
            method=RegistrationMethod.STAR_BASED,
            return_matrix=True
        )
        print(f"\nRegistered with method: {reg_result.method}")
        print(f"  Translation: ({reg_result.translation[0]:.2f}, {reg_result.translation[1]:.2f})")
        print(f"  Confidence: {reg_result.confidence:.3f}")
        
        if reg_result.transform_matrix is not None:
            print(f"\nTransformation matrix:")
            print(reg_result.transform_matrix)
    except Exception as e:
        print(f"\nStar-based registration failed (expected with synthetic data): {e}")
        print("Falling back to DFT...")
        reg_result = register_images(ref_img, mov_img, method=RegistrationMethod.DFT)
        print(f"  DFT translation: {reg_result.translation}")


def example_auto_registration():
    """Demonstrate automatic method selection."""
    print("\n\n=== Auto-Select Registration Example ===\n")
    
    # Create reference
    ref_img = create_synthetic_star_field(num_stars=15)
    
    # Create slightly shifted version
    from scipy.ndimage import shift as nd_shift
    mov_img = nd_shift(ref_img, shift=(4.2, 1.8), order=1)
    
    # Auto-select method
    reg_result = register_images(ref_img, mov_img, method=RegistrationMethod.AUTO)
    
    print(f"Auto-selected method: {reg_result.method}")
    print(f"  Translation: ({reg_result.translation[0]:.2f}, {reg_result.translation[1]:.2f})")
    print(f"  Confidence: {reg_result.confidence:.3f}")
    
    error = np.mean(np.abs(reg_result.registered_image - ref_img))
    print(f"  Alignment error: {error:.2f} intensity units")


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run examples
    example_dft_registration()
    example_star_based_registration()
    example_auto_registration()
    
    print("\n" + "="*50)
    print("Registration examples completed successfully!")
    print("="*50)
