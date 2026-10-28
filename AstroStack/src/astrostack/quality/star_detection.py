"""
Star detection module using LoG (Laplacian of Gaussian).

Detects point sources (stars) and refines centroids to sub-pixel accuracy.
Reference: Siril quality.c - blob detection algorithms
"""

import numpy as np
from scipy.ndimage import laplace, gaussian_filter, median_filter
from scipy.optimize import minimize
from typing import List, Tuple, Optional
import warnings


class StarDetection:
    """Result of star detection."""
    
    def __init__(self, x: float, y: float, brightness: float, background: float,
                 snr: Optional[float] = None):
        self.x = x
        self.y = y
        self.brightness = brightness
        self.background = background
        self.snr = snr  # Signal-to-noise ratio
    
    def __repr__(self):
        return f"Star(x={self.x:.2f}, y={self.y:.2f}, brightness={self.brightness:.1f}, SNR={self.snr:.2f})"


def estimate_background(image: np.ndarray, window_size: int = 50) -> np.ndarray:
    """
    Estimate background using median filtering.
    
    Parameters:
    - image: input image
    - window_size: size of median filter window
    
    Returns:
    - background map
    """
    background = median_filter(image, size=window_size)
    return background


def detect_stars_log(image: np.ndarray, sigma: float = 2.0, 
                     threshold: float = 3.0, min_separation: int = 5,
                     max_stars: Optional[int] = None) -> List[StarDetection]:
    """
    Detect stars using Laplacian of Gaussian (LoG).
    
    Parameters:
    - image: input image
    - sigma: standard deviation of Gaussian kernel
    - threshold: detection threshold in units of background standard deviation
    - min_separation: minimum pixel separation between detected stars
    - max_stars: maximum number of stars to return (brightest first)
    
    Returns:
    - list of StarDetection objects
    """
    # Estimate background
    background = estimate_background(image, window_size=int(sigma * 5) * 2 + 1)
    background_std = np.std(image - background)

    # Subtract background
    image_sub = image - background

    # Compute Laplacian of Gaussian
    # LoG = -d²G/dr² where G is Gaussian
    gaussian = gaussian_filter(image_sub, sigma=sigma)
    log = -laplace(gaussian)

    # Threshold relative to LoG statistics (not image-sub statistics):
    # the LoG response is much smaller than the raw image residuals, so
    # using background_std here would miss every real detection.
    log_median = np.median(log)
    log_std = np.median(np.abs(log - log_median)) / 0.6744897501960817
    if log_std <= 0:
        # Uniform background (MAD == 0): fall back to the image noise floor so a
        # synthetic flat field with a star still registers.
        log_std = max(np.std(log), 1e-6)
    detection_threshold = log_median + threshold * log_std
    detected = log > detection_threshold
    
    # Find connected components and their vectorised statistics
    from scipy.ndimage import label

    labeled, num_features = label(detected)

    if num_features == 0:
        return []

    h, w = log.shape
    flat_labels = labeled.ravel()
    weights = log.ravel()
    size = num_features + 1

    counts = np.bincount(flat_labels, minlength=size)[1:]
    sum_w = np.bincount(flat_labels, weights=weights, minlength=size)[1:]
    pixel_idx = np.arange(flat_labels.size, dtype=np.float64)
    sum_wy = np.bincount(flat_labels, weights=weights * (pixel_idx // w),
                         minlength=size)[1:]
    sum_wx = np.bincount(flat_labels, weights=weights * (pixel_idx % w),
                         minlength=size)[1:]

    valid = (counts > 0) & (sum_w != 0)
    safe_w = np.where(sum_w == 0, 1.0, sum_w)
    y_com = sum_wy / safe_w
    x_com = sum_wx / safe_w

    y_int = np.clip(np.rint(y_com).astype(np.int64), 0, h - 1)
    x_int = np.clip(np.rint(x_com).astype(np.int64), 0, w - 1)
    brightness_arr = image[y_int, x_int]
    bg_arr = background[y_int, x_int]
    if background_std > 0:
        snr_arr = (brightness_arr - bg_arr) / background_std
    else:
        snr_arr = np.zeros(num_features)

    stars = [
        StarDetection(
            float(x_com[i]), float(y_com[i]),
            float(brightness_arr[i]), float(bg_arr[i]), float(snr_arr[i]),
        )
        for i in range(num_features) if valid[i]
    ]

    # Sort by brightness (descending)
    stars.sort(key=lambda s: s.brightness, reverse=True)

    # Apply minimum separation
    filtered_stars = []
    for star in stars:
        too_close = False
        for detected_star in filtered_stars:
            dx = star.x - detected_star.x
            dy = star.y - detected_star.y
            if dx * dx + dy * dy < min_separation * min_separation:
                too_close = True
                break
        if not too_close:
            filtered_stars.append(star)
            if max_stars is not None and len(filtered_stars) >= max_stars:
                break

    return filtered_stars


def refine_centroid(image: np.ndarray, x: float, y: float, 
                    window_size: int = 15) -> Tuple[float, float]:
    """
    Refine star centroid to sub-pixel accuracy using 2D Gaussian fit.
    
    Parameters:
    - image: input image
    - x, y: initial centroid estimate (pixels)
    - window_size: size of window around centroid for refinement
    
    Returns:
    - refined (x, y) centroid
    """
    h, w = image.shape
    half_size = window_size // 2
    
    # Extract window
    y_min = max(0, int(y) - half_size)
    y_max = min(h, int(y) + half_size + 1)
    x_min = max(0, int(x) - half_size)
    x_max = min(w, int(x) + half_size + 1)
    
    window = image[y_min:y_max, x_min:x_max]
    
    if window.size < 9:  # Need at least 3x3 window
        return x, y
    
    # Create coordinate grids for window
    wy, wx = window.shape
    wgrid_y, wgrid_x = np.ogrid[:wy, :wx]
    
    # Offset to original image coordinates
    grid_y = wgrid_y + y_min
    grid_x = wgrid_x + x_min
    
    # Fit 2D Gaussian
    try:
        # Initial estimates
        amplitude = np.max(window)
        background = np.percentile(window, 25)
        sigma_x = window_size / 4
        sigma_y = window_size / 4
        x_center = x - x_min
        y_center = y - y_min
        
        # Use optimization to refine
        params_init = [amplitude, background, x_center, y_center, sigma_x, sigma_y]
        
        def gaussian_2d(params):
            amp, bg, xc, yc, sx, sy = params
            model = amp * np.exp(-((wgrid_x - xc)**2 / (2*sx**2) + 
                                    (wgrid_y - yc)**2 / (2*sy**2))) + bg
            return np.sum((window - model)**2)
        
        result = minimize(gaussian_2d, params_init, method='Powell',
                         options={'maxiter': 100, 'ftol': 1e-6})
        
        if result.success:
            amp, bg, xc, yc, sx, sy = result.x
            refined_x = xc + x_min
            refined_y = yc + y_min
            
            # Ensure refined centroid is within original window bounds
            refined_x = np.clip(refined_x, x_min + 1, x_max - 2)
            refined_y = np.clip(refined_y, y_min + 1, y_max - 2)
            
            return refined_x, refined_y
    
    except Exception:
        pass
    
    return x, y


def detect_and_refine_stars(image: np.ndarray, sigma: float = 2.0,
                           threshold: float = 3.0, min_separation: int = 5,
                           max_stars: Optional[int] = None,
                           refine: bool = True) -> List[StarDetection]:
    """
    Detect stars and optionally refine centroids.

    When ``refine`` is True and ``max_stars`` is set, detection is first run
    without a cap and the brightest ``max_stars`` candidates are refined;
    this bounds the per-star Powell fit cost.
    """
    if refine and max_stars is not None:
        candidates = detect_stars_log(image, sigma, threshold, min_separation,
                                      max_stars=None)
        candidates = candidates[:max_stars]
    else:
        candidates = detect_stars_log(image, sigma, threshold, min_separation,
                                      max_stars=max_stars)

    if refine:
        for star in candidates:
            refined_x, refined_y = refine_centroid(image, star.x, star.y,
                                                    window_size=15)
            star.x = refined_x
            star.y = refined_y

    return candidates


def extract_star_image(image: np.ndarray, x: float, y: float, 
                      size: int = 32) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Extract a square region around a star centroid.
    
    Parameters:
    - image: input image
    - x, y: centroid coordinates
    - size: size of square region (should be even)
    
    Returns:
    - (star_image, center_in_image) where center_in_image is the centroid position
      relative to the extracted region
    """
    h, w = image.shape
    half_size = size // 2
    
    y_min = max(0, int(y) - half_size)
    y_max = min(h, y_min + size)
    x_min = max(0, int(x) - half_size)
    x_max = min(w, x_min + size)
    
    # Pad if at edge
    star_image = image[y_min:y_max, x_min:x_max]
    
    if star_image.shape != (size, size):
        padded = np.pad(star_image, 
                       ((max(0, y_min), max(0, size - (h - y_min))),
                        (max(0, x_min), max(0, size - (w - x_min)))),
                       mode='edge')
        star_image = padded[:size, :size]
    
    # Center position in extracted image
    center_x = x - x_min
    center_y = y - y_min
    
    return star_image, (center_x, center_y)
