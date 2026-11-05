"""
AstroStack Python Statistics Module

Wraps native C/CUDA statistics implementations for use in Python.
"""

import numpy as np
from typing import Optional, Tuple
import warnings

try:
    from .fast_kernels import (
        _NUMBA_AVAILABLE,
        fast_mad_1d,
        fast_ikss_lite_1d,
    )
except Exception:  # pragma: no cover - numba unavailable
    _NUMBA_AVAILABLE = False
    fast_mad_1d = None  # type: ignore[assignment]
    fast_ikss_lite_1d = None  # type: ignore[assignment]


def _numba_path_ok(data: np.ndarray) -> bool:
    """True when the numba 1-D kernels can serve this input."""
    if not _NUMBA_AVAILABLE:
        return False
    arr = np.asarray(data)
    return arr.ndim == 1 and arr.size > 0 and (
        arr.dtype in (np.float32, np.float64, np.int16, np.int32, np.int64,
                      np.uint16, np.uint32, np.uint64)
    )


class Statistics:
    """High-level statistics interface (pure NumPy; the legacy native C
    extension was removed)."""

    def __init__(self, use_native: bool = False, use_numba: bool = True):
        self.use_native = False
        self.native_available = False
        self.use_numba = bool(use_numba)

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
        if self.use_numba and _numba_path_ok(data):
            try:
                return fast_mad_1d(data, median)
            except Exception:
                pass
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan
        
        if median is None:
            median = np.median(data)
        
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
        if self.use_numba and _numba_path_ok(data):
            try:
                return fast_ikss_lite_1d(data)
            except Exception:
                pass
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return np.nan, np.nan, 0
        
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


def fast_mad(data: np.ndarray, median: Optional[float] = None) -> float:
    """MAD via the Numba kernel when available; numpy fallback otherwise.

    Equivalent to ``compute_mad`` (sigma-scaled by 1.4826).
    """
    if _numba_path_ok(data):
        try:
            return fast_mad_1d(data, median)
        except Exception:
            pass
    return _stats.compute_mad(data, median)


def fast_ikss_lite(data: np.ndarray) -> Tuple[float, float, int]:
    """IKSS-lite via the Numba kernel when available; numpy fallback."""
    if _numba_path_ok(data):
        try:
            return fast_ikss_lite_1d(data)
        except Exception:
            pass
    return _stats.compute_ikss_lite(data)
