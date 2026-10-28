"""
AstroStack Python Statistics Module

Wraps native C/CUDA statistics implementations for use in Python.
"""

import numpy as np
from typing import Optional, Tuple
import warnings


class Statistics:
    """High-level statistics interface"""
    
    def __init__(self, use_native: bool = True):
        """
        Initialize statistics module
        
        Args:
            use_native: Try to use native C implementation
        """
        self.use_native = use_native
        self.native_available = False
        
        if use_native:
            try:
                import astrostack_native
                self.native = astrostack_native
                self.native_available = True
            except ImportError:
                warnings.warn(
                    "Native astrostack_native module not available, "
                    "using pure Python fallback",
                    UserWarning
                )
    
    def compute_mad(self, data: np.ndarray, 
                    median: Optional[float] = None) -> float:
        """
        Compute Median Absolute Deviation
        
        MAD = median(|x - median(x)|)
        Normalized to sigma scale: MAD_sigma = MAD * 1.4826
        
        Args:
            data: Input array
            median: Pre-computed median or None
            
        Returns:
            MAD value normalized to sigma scale
        """
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan
        
        if median is None:
            median = np.median(data)
        
        if self.native_available:
            try:
                return self.native.compute_mad(data, median)
            except Exception:
                warnings.warn("Native MAD failed, using Python fallback")
        
        # Python fallback
        deviations = np.abs(data - median)
        return np.median(deviations) * 1.4826
    
    def compute_bwmv(self, data: np.ndarray,
                     center: Optional[float] = None,
                     mad: Optional[float] = None) -> float:
        """
        Compute BiWeight Midvariance
        
        Robust scale estimator resistant to outliers.
        
        Args:
            data: Input array
            center: Center value (median) or None
            mad: MAD value or None
            
        Returns:
            BWMV value
        """
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan
        
        if center is None:
            center = np.median(data)
        
        if self.native_available:
            try:
                return self.native.compute_bwmv(data, center, mad)
            except Exception:
                warnings.warn("Native BWMV failed, using Python fallback")
        
        # Python fallback
        if mad is None:
            mad = self.compute_mad(data, center) / 1.4826
        
        if mad < np.finfo(np.float32).eps:
            return 0.0
        
        c = 9.0  # tuning constant
        u = (data - center) / (c * mad)
        mask = np.abs(u) < 1.0
        
        u_m = u[mask]
        u2_m = u_m * u_m
        weight = (1.0 - u2_m)
        weight2 = weight * weight
        
        numerator = np.sum(((data[mask] - center) ** 2) * (weight ** 4))
        denominator = np.sum(weight * (1.0 - 5.0 * u2_m))
        
        if np.abs(denominator) < np.finfo(np.float64).eps:
            return np.nan
        
        bwmv = np.sqrt(data.size * numerator / (denominator ** 2))
        return float(bwmv)
    
    def compute_ikss_lite(self, data: np.ndarray) -> Tuple[float, float, int]:
        """
        IKSSlite: Single-pass 6-sigma clipping + BWMV scale
        
        Args:
            data: Input array
            
        Returns:
            Tuple of (location, scale, n_clipped)
        """
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan, np.nan, 0
        
        if self.native_available:
            try:
                location, scale, n_clipped = self.native.compute_ikss_lite(data)
                return float(location), float(scale), int(n_clipped)
            except Exception:
                warnings.warn("Native IKSS-lite failed, using Python fallback")
        
        # Python fallback
        median = np.median(data)
        mad = self.compute_mad(data, median) / 1.4826
        threshold = mad * 6.0
        
        mask = np.abs(data - median) <= threshold
        clipped = data[mask]
        
        if clipped.size < 3:
            return float(median), float(mad * 1.4826), int(clipped.size)
        
        new_median = np.median(clipped)
        bwmv = self.compute_bwmv(clipped, new_median, None)
        
        return float(new_median), float(bwmv * 0.991), int(clipped.size)
    
    def compute_ikss_full(self, data: np.ndarray) -> Tuple[float, float, int]:
        """
        Full IKSS: Iterative 4-sigma clipping until convergence
        
        Args:
            data: Input array
            
        Returns:
            Tuple of (location, scale, n_iterations)
        """
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan, np.nan, 0
        
        if self.native_available:
            try:
                location, scale, iterations = self.native.compute_ikss_full(data)
                return float(location), float(scale), int(iterations)
            except Exception:
                warnings.warn("Native IKSS-full failed, using Python fallback")
        
        # Python fallback
        working = data.copy()
        prev_scale = np.inf
        
        for iteration in range(10):
            median = np.median(working)
            bwmv = self.compute_bwmv(working, median, None)
            
            scale_change = np.abs(bwmv - prev_scale) / (prev_scale + 1e-6)
            if scale_change < 0.001:
                return float(median), float(bwmv * 0.991), iteration + 1
            
            prev_scale = bwmv
            threshold = bwmv * 4.0
            
            mask = np.abs(working - median) <= threshold
            if np.sum(mask) < 3 or np.sum(mask) == working.size:
                return float(median), float(bwmv * 0.991), iteration + 1
            
            working = working[mask]
        
        median = np.median(working)
        bwmv = self.compute_bwmv(working, median, None)
        return float(median), float(bwmv * 0.991), 10


# Convenience functions
_stats = Statistics()

def compute_mad(data: np.ndarray, median: Optional[float] = None) -> float:
    """Compute MAD (default instance)"""
    return _stats.compute_mad(data, median)

def compute_bwmv(data: np.ndarray, center: Optional[float] = None,
                 mad: Optional[float] = None) -> float:
    """Compute BWMV (default instance)"""
    return _stats.compute_bwmv(data, center, mad)

def compute_ikss_lite(data: np.ndarray) -> Tuple[float, float, int]:
    """IKSSlite (default instance)"""
    return _stats.compute_ikss_lite(data)

def compute_ikss_full(data: np.ndarray) -> Tuple[float, float, int]:
    """Full IKSS (default instance)"""
    return _stats.compute_ikss_full(data)
