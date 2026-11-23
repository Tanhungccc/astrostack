"""
Star detection module using LoG (Laplacian of Gaussian).

Detects point sources (stars) and refines centroids to sub-pixel accuracy.
Reference: Siril quality.c - blob detection algorithms
"""

import numpy as np
from scipy.ndimage import laplace, gaussian_filter, median_filter, zoom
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


def estimate_background(image: np.ndarray, window_size: int = 50,
                        *, coarse: bool | None = None) -> np.ndarray:
    """
    Estimate background using median filtering.

    Parameters:
    - image: input image
    - window_size: size of median filter window
    - coarse: None = the environment default (on, card 77)

    ``coarse=True`` (card 77, 2026-11-19): the median filter runs on a
    2x2-blockmean grid with half the window and interpolates back — the
    background is low-frequency by construction.  Measured on a 3840x2160
    luminance: 28.1 s -> 2.6 s (11x) with 98.9 % of detections within
    1.5 px and a 0.1 % star-count difference (925 vs 924 at 5 sigma — the
    flipped stars are all threshold-marginal).  Kill switch:
    ``ASTROSTACK_BG_COARSE=0`` runs the exact full-resolution filter.
    NaN semantics follow the exact filter (scipy's rank filter sorts NaN
    last, so a single NaN does not poison an odd-sized median window; a
    NaN-majority region poisons both paths) — callers should pre-fill
    finite values for a clean map (the production consumers all do).
    """
    if coarse is None:
        import os

        coarse = os.environ.get(
            "ASTROSTACK_BG_COARSE", "1").strip() not in {"0", "off", "false"}
    image = np.asarray(image)
    if not coarse or min(image.shape) < 64:
        return median_filter(image, size=window_size)
    height, width = image.shape[:2]
    h2, w2 = height // 2 * 2, width // 2 * 2
    small = image[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    bg_small = median_filter(small, size=max(3, window_size // 2))
    background = zoom(bg_small, 2.0, order=1, mode="nearest")
    if background.shape[0] < height or background.shape[1] < width:
        background = np.pad(
            background,
            ((0, max(0, height - background.shape[0])),
             (0, max(0, width - background.shape[1]))),
            mode="edge",
        )
    background = background[:height, :width]
    if image.dtype.kind == "f":
        return background.astype(image.dtype, copy=False)
    return background.astype(np.float32, copy=False)


def detect_stars_log(image: np.ndarray, sigma: float = 2.0,
                     threshold: float = 3.0, min_separation: int = 5,
                     max_stars: Optional[int] = None,
                     *, xp=None) -> List[StarDetection]:
    """
    Detect stars using Laplacian of Gaussian (LoG).

    Parameters:
    - image: input image
    - sigma: standard deviation of Gaussian kernel
    - threshold: detection threshold in units of background standard deviation
    - min_separation: minimum pixel separation between detected stars
    - max_stars: maximum number of stars to return (brightest first)
    - xp: array module — ``None``/numpy (the reference) or cupy.  Card
      114: THIS is the one detection definition for both quality
      scorers (doctrine rule 3: a math core is xp-compatible), so the
      GPU quality path cannot drift from the CPU's.  The background
      estimate runs on the host for BOTH (its ``zoom(order=1)`` coarse
      path has no device equivalent, and the frame is small) — parity
      by construction there, transfers at the boundary.

    Returns:
    - list of StarDetection objects
    """
    if xp is None:
        xp = np

    # Estimate background (host code for both modules — see the docstring)
    host_image = image if xp is np else xp.asnumpy(image)
    background = estimate_background(host_image,
                                     window_size=int(sigma * 5) * 2 + 1)
    background_std = float(np.std(host_image - background))
    if xp is not np:
        background = xp.asarray(background)

    # Subtract background
    image_sub = image - background

    # Compute Laplacian of Gaussian
    # LoG = -d²G/dr² where G is Gaussian
    if xp is np:
        from scipy.ndimage import gaussian_filter as _gauss
        from scipy.ndimage import laplace as _laplace
    else:
        from cupyx.scipy.ndimage import gaussian_filter as _gauss
        from cupyx.scipy.ndimage import laplace as _laplace
    gaussian = _gauss(image_sub, sigma=sigma)
    log = -_laplace(gaussian)

    # Threshold relative to LoG statistics (not image-sub statistics):
    # the LoG response is much smaller than the raw image residuals, so
    # using background_std here would miss every real detection.
    log_median = xp.median(log)
    log_std = xp.median(xp.abs(log - log_median)) / 0.6744897501960817
    if log_std <= 0:
        # Uniform background (MAD == 0): fall back to the image noise floor so a
        # synthetic flat field with a star still registers.
        log_std = max(float(xp.std(log)), 1e-6)
    detection_threshold = log_median + threshold * log_std
    detected = log > detection_threshold

    # Find connected components and their vectorised statistics
    if xp is np:
        from scipy.ndimage import label
    else:
        from cupyx.scipy.ndimage import label

    labeled, num_features = label(detected)
    num_features = int(num_features)

    if num_features == 0:
        return []

    h, w = log.shape
    flat_labels = labeled.ravel()
    weights = log.ravel()
    size = num_features + 1

    counts = xp.bincount(flat_labels, minlength=size)[1:]
    sum_w = xp.bincount(flat_labels, weights=weights, minlength=size)[1:]
    pixel_idx = xp.arange(flat_labels.size, dtype=xp.float64)
    sum_wy = xp.bincount(flat_labels, weights=weights * (pixel_idx // w),
                         minlength=size)[1:]
    sum_wx = xp.bincount(flat_labels, weights=weights * (pixel_idx % w),
                         minlength=size)[1:]

    # Back to host for the small star list (both paths: identical code)
    if xp is not np:
        counts = xp.asnumpy(counts)
        sum_w = xp.asnumpy(sum_w)
        sum_wx = xp.asnumpy(sum_wx)
        sum_wy = xp.asnumpy(sum_wy)
        host_image = xp.asnumpy(image)
        background = xp.asnumpy(background)

    valid = (counts > 0) & (sum_w != 0)
    safe_w = np.where(sum_w == 0, 1.0, sum_w)
    y_com = sum_wy / safe_w
    x_com = sum_wx / safe_w

    y_int = np.clip(np.rint(y_com).astype(np.int64), 0, h - 1)
    x_int = np.clip(np.rint(x_com).astype(np.int64), 0, w - 1)
    brightness_arr = host_image[y_int, x_int]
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
                           refine: bool = True,
                           *, xp=None) -> List[StarDetection]:
    """
    Detect stars and optionally refine centroids.

    When ``refine`` is True and ``max_stars`` is set, detection is first run
    without a cap and the brightest ``max_stars`` candidates are refined;
    this bounds the per-star Powell fit cost.

    Card 115: THIS is the one detection+refine definition for BOTH
    quality scorers (the doctrine's rule 3).  ``xp`` reaches the
    detection (card 114's device twin); the refine is
    :func:`refine_centroid` — scipy's Powell Gaussian fit — on the host
    image for both paths, so the star lists (and therefore the fwhm the
    shared estimator reads from them) are identical by construction.
    """
    if refine and max_stars is not None:
        candidates = detect_stars_log(image, sigma, threshold, min_separation,
                                      max_stars=None, xp=xp)
        candidates = candidates[:max_stars]
    else:
        candidates = detect_stars_log(image, sigma, threshold, min_separation,
                                      max_stars=max_stars, xp=xp)

    if refine:
        # The Powell fit runs on the HOST float64 values for BOTH paths
        # (card 115): scipy's optimizer converges differently on float32
        # windows — one star's centroid moved 0.18 px and the median fwhm
        # 3.77 -> 4.58 when the device path fed its float32 array.
        if xp is None:
            host_image = np.asarray(image, dtype=np.float64)
        else:
            host_image = xp.asnumpy(image).astype(np.float64)
        for star in candidates:
            refined_x, refined_y = refine_centroid(host_image, star.x, star.y,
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

    y_min = int(round(y)) - half_size
    x_min = int(round(x)) - half_size
    # Shift the window fully inside the image; padding with edge values would
    # fabricate a flat shoulder and corrupt FWHM/eccentricity near borders.
    y_min = min(max(y_min, 0), max(h - size, 0))
    x_min = min(max(x_min, 0), max(w - size, 0))
    y_max = y_min + size
    x_max = x_min + size

    star_image = image[y_min:y_max, x_min:x_max]

    # Center position in extracted image
    center_x = x - x_min
    center_y = y - y_min

    return star_image, (center_x, center_y)
