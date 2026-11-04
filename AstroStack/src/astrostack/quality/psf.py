"""
PSF (Point Spread Function) fitting module for astrophotography.

Implements Moffat and Gaussian profile fitting for star PSF analysis.
Reference: Siril quality.c
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, Dict, Optional
import warnings


class PSFFitResult:
    """Result of PSF fitting operation."""
    
    def __init__(self, profile_type: str, parameters: Dict[str, float], 
                 r_squared: float, fwhm: float, success: bool):
        self.profile_type = profile_type
        self.parameters = parameters
        self.r_squared = r_squared
        self.fwhm = fwhm
        self.success = success
    
    def __repr__(self):
        return (f"PSFFitResult(type={self.profile_type}, FWHM={self.fwhm:.2f}, "
                f"R²={self.r_squared:.4f}, success={self.success})")


def moffat_profile(r: np.ndarray, amplitude: float, alpha: float, beta: float, 
                   background: float) -> np.ndarray:
    """
    Moffat profile function: PSF(r) = A / (1 + (r/alpha)^2)^beta + bg
    
    Parameters:
    - r: radial distance from center
    - amplitude: peak amplitude above background
    - alpha: scale parameter (related to FWHM)
    - beta: power index (typically 2-4 for astronomical seeing)
    - background: background level
    
    Returns:
    - Profile values at radii r
    """
    return amplitude / (1 + (r / alpha) ** 2) ** beta + background


def gaussian_profile(r: np.ndarray, amplitude: float, sigma: float, 
                     background: float) -> np.ndarray:
    """
    Gaussian profile function: PSF(r) = A * exp(-(r/sigma)^2) + bg
    
    Parameters:
    - r: radial distance from center
    - amplitude: peak amplitude above background
    - sigma: scale parameter (FWHM = 2 * sqrt(ln(2)) * sigma ≈ 1.665 * sigma)
    - background: background level
    
    Returns:
    - Profile values at radii r
    """
    return amplitude * np.exp(-(r / sigma) ** 2) + background


def compute_fwhm_moffat(alpha: float, beta: float) -> float:
    """
    Compute FWHM from Moffat parameters.
    
    FWHM = 2 * alpha * sqrt(2^(1/beta) - 1)
    """
    return 2 * alpha * np.sqrt(2 ** (1 / beta) - 1)


def compute_fwhm_gaussian(sigma: float) -> float:
    """
    Compute FWHM from Gaussian sigma.
    
    FWHM = 2 * sqrt(ln(2)) * sigma (profile exp(-(r/sigma)^2))
    """
    return 2.0 * float(np.sqrt(np.log(2.0))) * float(sigma)


def fit_moffat_psf(star_data: np.ndarray, center: Tuple[float, float],
                   robust: bool = True) -> PSFFitResult:
    """
    Fit Moffat profile to star image.
    
    Parameters:
    - star_data: 2D array containing star image
    - center: (x, y) centroid position in star_data coordinates
    - robust: use robust fitting to handle outliers
    
    Returns:
    - PSFFitResult with fit parameters and quality metrics
    """
    height, width = star_data.shape
    cx, cy = center
    
    # Create coordinate grids
    y, x = np.ogrid[:height, :width]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    
    # Flatten arrays for fitting
    r_flat = r.ravel()
    data_flat = star_data.ravel()
    
    # Initial parameter estimates
    background = np.percentile(star_data, 25)
    amplitude = np.max(star_data) - background
    alpha_init = 3.0  # typical seeing ~3 pixels FWHM
    beta_init = 2.5   # typical atmospheric turbulence
    
    p0 = [amplitude, alpha_init, beta_init, background]
    
    # Parameter bounds
    bounds = (
        [0, 0.5, 1.0, 0],  # lower bounds
        [np.inf, width / 2, 10.0, np.max(star_data)]  # upper bounds
    )
    
    try:
        if robust:
            # Robust fitting with sigma clipping
            popt, pcov, inliers = _robust_fit(
                moffat_profile, r_flat, data_flat, p0, bounds, sigma=3.0
            )
            r_squared = _compute_r_squared(
                data_flat[inliers], moffat_profile(r_flat[inliers], *popt)
            )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, pcov = curve_fit(
                    moffat_profile, r_flat, data_flat, p0=p0, bounds=bounds,
                    maxfev=5000
                )
            r_squared = _compute_r_squared(data_flat, moffat_profile(r_flat, *popt))
        
        amplitude, alpha, beta, background = popt
        fwhm = compute_fwhm_moffat(alpha, beta)
        
        parameters = {
            'amplitude': amplitude,
            'alpha': alpha,
            'beta': beta,
            'background': background
        }
        
        return PSFFitResult('moffat', parameters, r_squared, fwhm, True)
    
    except (RuntimeError, ValueError) as e:
        # Fitting failed
        return PSFFitResult('moffat', {}, 0.0, 0.0, False)


def fit_gaussian_psf(star_data: np.ndarray, center: Tuple[float, float],
                     robust: bool = True) -> PSFFitResult:
    """
    Fit Gaussian profile to star image.
    
    Parameters:
    - star_data: 2D array containing star image
    - center: (x, y) centroid position in star_data coordinates
    - robust: use robust fitting to handle outliers
    
    Returns:
    - PSFFitResult with fit parameters and quality metrics
    """
    height, width = star_data.shape
    cx, cy = center
    
    # Create coordinate grids
    y, x = np.ogrid[:height, :width]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    
    # Flatten arrays for fitting
    r_flat = r.ravel()
    data_flat = star_data.ravel()
    
    # Initial parameter estimates
    background = np.percentile(star_data, 25)
    amplitude = np.max(star_data) - background
    sigma_init = 1.5  # typical seeing ~3.5 pixels FWHM
    
    p0 = [amplitude, sigma_init, background]
    
    # Parameter bounds
    bounds = (
        [0, 0.1, 0],  # lower bounds
        [np.inf, width / 2, np.max(star_data)]  # upper bounds
    )
    
    try:
        if robust:
            # Robust fitting with sigma clipping
            popt, pcov, inliers = _robust_fit(
                gaussian_profile, r_flat, data_flat, p0, bounds, sigma=3.0
            )
            r_squared = _compute_r_squared(
                data_flat[inliers], gaussian_profile(r_flat[inliers], *popt)
            )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, pcov = curve_fit(
                    gaussian_profile, r_flat, data_flat, p0=p0, bounds=bounds,
                    maxfev=5000
                )
            r_squared = _compute_r_squared(data_flat, gaussian_profile(r_flat, *popt))
        
        amplitude, sigma, background = popt
        fwhm = compute_fwhm_gaussian(sigma)
        
        parameters = {
            'amplitude': amplitude,
            'sigma': sigma,
            'background': background
        }
        
        return PSFFitResult('gaussian', parameters, r_squared, fwhm, True)
    
    except (RuntimeError, ValueError) as e:
        # Fitting failed
        return PSFFitResult('gaussian', {}, 0.0, 0.0, False)


def fit_psf_auto(star_data: np.ndarray, center: Tuple[float, float],
                 robust: bool = True) -> PSFFitResult:
    """
    Automatically select best PSF profile (Moffat or Gaussian).
    
    Tries both profiles and returns the one with better R² fit.
    
    Parameters:
    - star_data: 2D array containing star image
    - center: (x, y) centroid position in star_data coordinates
    - robust: use robust fitting to handle outliers
    
    Returns:
    - Best PSFFitResult
    """
    moffat_result = fit_moffat_psf(star_data, center, robust)
    gaussian_result = fit_gaussian_psf(star_data, center, robust)
    
    # Return best fit based on R²
    if moffat_result.success and gaussian_result.success:
        if moffat_result.r_squared > gaussian_result.r_squared:
            return moffat_result
        else:
            return gaussian_result
    elif moffat_result.success:
        return moffat_result
    elif gaussian_result.success:
        return gaussian_result
    else:
        # Both failed
        return PSFFitResult('none', {}, 0.0, 0.0, False)


def _robust_fit(func, x, y, p0, bounds, sigma: float = 3.0, max_iter: int = 5):
    """
    Robust curve fitting with sigma clipping to handle outliers.
    
    Parameters:
    - func: function to fit
    - x, y: data points
    - p0: initial parameters
    - bounds: parameter bounds
    - sigma: clipping threshold in standard deviations
    - max_iter: maximum iterations
    
    Returns:
    - popt: optimal parameters
    - pcov: covariance matrix
    - inliers: boolean mask of inlier points
    """
    inliers = np.ones(len(x), dtype=bool)
    
    for iteration in range(max_iter):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, pcov = curve_fit(
                func, x[inliers], y[inliers], p0=p0, bounds=bounds, maxfev=5000
            )
        
        # Compute residuals
        residuals = y - func(x, *popt)
        std = np.std(residuals[inliers])
        
        # Update inliers
        new_inliers = np.abs(residuals) < sigma * std
        
        # Check convergence
        if np.array_equal(inliers, new_inliers):
            break
        
        inliers = new_inliers
        
        # Need minimum points for fitting
        if np.sum(inliers) < len(p0) + 1:
            break
    
    return popt, pcov, inliers


def _compute_r_squared(y_true, y_pred) -> float:
    """
    Compute R² (coefficient of determination).
    
    R² = 1 - (SS_res / SS_tot)
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    
    if ss_tot == 0:
        return 0.0
    
    r_squared = 1 - (ss_res / ss_tot)
    return max(0.0, min(1.0, r_squared))  # Clamp to [0, 1]
