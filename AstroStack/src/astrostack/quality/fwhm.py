"""
FWHM (Full Width at Half Maximum) measurement module.

Computes FWHM from star profiles with sub-pixel accuracy.
Reference: Siril quality.c - FWHM computation
"""

import numpy as np
from typing import Tuple, Optional
from .psf import fit_psf_auto, PSFFitResult


def compute_radial_profile(star_image: np.ndarray, center: Tuple[float, float],
                          num_bins: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial profile around star centroid.
    
    Parameters:
    - star_image: 2D array containing star
    - center: (x, y) centroid position in image coordinates
    - num_bins: number of radial bins
    
    Returns:
    - (radii, profile) where radii are bin centers and profile is averaged intensity
    """
    h, w = star_image.shape
    cx, cy = center  # Note: center is (x, y) not (y, x)
    
    # Create coordinate grids
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    # Maximum radius
    max_r = min(cx, cy, w - cx, h - cy)
    max_r = max(max_r, 1.0)  # Ensure at least 1 pixel radius
    
    # Create radial bins
    bin_edges = np.linspace(0, max_r, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Average intensity in each bin
    profile = np.zeros(num_bins)
    counts = np.zeros(num_bins)
    
    for i in range(num_bins):
        mask = (r >= bin_edges[i]) & (r < bin_edges[i + 1])
        if np.any(mask):
            profile[i] = np.mean(star_image[mask])
            counts[i] = np.sum(mask)
    
    # Filter out empty bins
    valid = counts > 0
    return bin_centers[valid], profile[valid]


def measure_fwhm_profile(star_image: np.ndarray, center: Tuple[float, float]) -> float:
    """
    Measure FWHM directly from radial profile.
    
    Parameters:
    - star_image: 2D array containing star
    - center: (x, y) centroid position in image coordinates
    
    Returns:
    - FWHM in pixels
    """
    radii, profile = compute_radial_profile(star_image, center, num_bins=80)
    
    if len(profile) < 3:
        return 0.0
    
    # Find maximum and background
    peak = np.max(profile)
    background = np.percentile(profile[-5:] if len(profile) > 5 else profile, 50)
    
    # Half maximum above background
    half_max = background + (peak - background) / 2
    
    # Find first crossing going above half max, then last crossing going below
    above_half = profile >= half_max
    
    if np.sum(above_half) < 2:
        return 0.0
    
    # Find the transitions
    diff = np.diff(above_half.astype(int))
    
    # Rising edges (transition from False to True)
    rising = np.where(diff == 1)[0]
    # Falling edges (transition from True to False)  
    falling = np.where(diff == -1)[0]
    
    fwhm_measurements = []
    
    # Use each pair of rising/falling edges
    for r_idx, f_idx in zip(rising, falling):
        if r_idx < f_idx:
            # Linear interpolation at rising edge
            if r_idx + 1 < len(profile):
                r1, p1 = radii[r_idx], profile[r_idx]
                r2, p2 = radii[r_idx + 1], profile[r_idx + 1]
                if abs(p2 - p1) > 1e-6:
                    r_left = r1 + (half_max - p1) * (r2 - r1) / (p2 - p1)
                else:
                    r_left = radii[r_idx]
            else:
                r_left = radii[r_idx]
            
            # Linear interpolation at falling edge
            if f_idx + 1 < len(profile):
                r1, p1 = radii[f_idx], profile[f_idx]
                r2, p2 = radii[f_idx + 1], profile[f_idx + 1]
                if abs(p2 - p1) > 1e-6:
                    r_right = r1 + (half_max - p1) * (r2 - r1) / (p2 - p1)
                else:
                    r_right = radii[f_idx]
            else:
                r_right = radii[f_idx]
            
            fwhm = 2 * (r_right - r_left)
            if fwhm > 0:
                fwhm_measurements.append(fwhm)
    
    if fwhm_measurements:
        return np.median(fwhm_measurements)
    
    # Fallback: use points closest to half max
    idx = np.argmin(np.abs(profile - half_max))
    return 2 * radii[idx]


def measure_fwhm_psf(star_image: np.ndarray, center: Tuple[float, float],
                    profile_type: str = 'auto') -> Tuple[float, PSFFitResult]:
    """
    Measure FWHM using PSF fitting.
    
    Parameters:
    - star_image: 2D array containing star
    - center: (x, y) centroid position in image coordinates
    - profile_type: 'moffat', 'gaussian', or 'auto'
    
    Returns:
    - (fwhm, fit_result)
    """
    from .psf import fit_moffat_psf, fit_gaussian_psf
    
    if profile_type == 'moffat':
        result = fit_moffat_psf(star_image, center, robust=True)
    elif profile_type == 'gaussian':
        result = fit_gaussian_psf(star_image, center, robust=True)
    else:  # auto
        result = fit_psf_auto(star_image, center, robust=True)
    
    if result.success:
        return result.fwhm, result
    else:
        return 0.0, result


def measure_fwhm(star_image: np.ndarray, center: Tuple[float, float],
                method: str = 'psf') -> float:
    """
    Measure FWHM using specified method.
    
    Parameters:
    - star_image: 2D array containing star
    - center: (x, y) centroid position in image coordinates
    - method: 'profile' for direct measurement, 'psf' for fitting
    
    Returns:
    - FWHM in pixels
    """
    if method == 'profile':
        return measure_fwhm_profile(star_image, center)
    elif method == 'psf':
        fwhm, _ = measure_fwhm_psf(star_image, center)
        return fwhm
    else:
        raise ValueError(f"Unknown method: {method}")


def fwhm_to_arcseconds(fwhm_pixels: float, pixel_scale: float) -> float:
    """
    Convert FWHM from pixels to arcseconds.
    
    Parameters:
    - fwhm_pixels: FWHM in pixels
    - pixel_scale: plate scale in arcseconds per pixel
    
    Returns:
    - FWHM in arcseconds
    """
    return fwhm_pixels * pixel_scale


def estimate_seeing(fwhm_arcseconds: float, airmass: float = 1.0) -> float:
    """
    Estimate atmospheric seeing from FWHM.
    
    Seeing scales with airmass: FWHM ∝ (airmass)^0.6
    
    Parameters:
    - fwhm_arcseconds: measured FWHM in arcseconds
    - airmass: observing airmass (1.0 = zenith)
    
    Returns:
    - seeing at zenith in arcseconds
    """
    return fwhm_arcseconds / (airmass ** 0.6)


class FWHMMeasurement:
    """Result of FWHM measurement."""
    
    def __init__(self, fwhm_pixels: float, pixel_scale: Optional[float] = None,
                 method: str = 'psf', psf_result: Optional[PSFFitResult] = None):
        self.fwhm_pixels = fwhm_pixels
        self.pixel_scale = pixel_scale
        self.method = method
        self.psf_result = psf_result
        
        # Compute arcseconds if scale provided
        if pixel_scale is not None:
            self.fwhm_arcseconds = fwhm_to_arcseconds(fwhm_pixels, pixel_scale)
        else:
            self.fwhm_arcseconds = None
    
    def __repr__(self):
        if self.fwhm_arcseconds is not None:
            return (f"FWHM(pixels={self.fwhm_pixels:.2f}, "
                   f"arcsec={self.fwhm_arcseconds:.2f})")
        else:
            return f"FWHM(pixels={self.fwhm_pixels:.2f})"


def measure_image_fwhm(image: np.ndarray, pixel_scale: Optional[float] = None,
                      num_stars: int = 50, method: str = 'psf') -> FWHMMeasurement:
    """
    Measure median FWHM from multiple stars in image.
    
    Parameters:
    - image: input image
    - pixel_scale: plate scale in arcseconds/pixel (optional)
    - num_stars: number of stars to use for measurement
    - method: 'profile' or 'psf'
    
    Returns:
    - FWHMMeasurement with median FWHM
    """
    from .star_detection import detect_and_refine_stars, extract_star_image
    
    # Detect stars
    stars = detect_and_refine_stars(image, sigma=2.0, threshold=3.0,
                                    min_separation=10, max_stars=num_stars)
    
    if len(stars) == 0:
        return FWHMMeasurement(0.0, pixel_scale, method)
    
    # Measure FWHM for each star
    fwhm_values = []
    for star in stars:
        star_img, center = extract_star_image(image, star.x, star.y, size=32)
        
        try:
            # Try PSF method first, fall back to profile
            if method == 'psf':
                fwhm, result = measure_fwhm_psf(star_img, center, profile_type='auto')
                if fwhm == 0 or not result.success:
                    # Fallback to profile method
                    fwhm = measure_fwhm_profile(star_img, center)
            else:
                fwhm = measure_fwhm_profile(star_img, center)
            
            if fwhm > 0.5 and fwhm < 50:  # Sanity check
                fwhm_values.append(fwhm)
        except Exception as e:
            continue
    
    if len(fwhm_values) == 0:
        return FWHMMeasurement(0.0, pixel_scale, method)
    
    # Use median to be robust to outliers
    median_fwhm = np.median(fwhm_values)
    
    return FWHMMeasurement(median_fwhm, pixel_scale, method)
