"""
Unit tests for statistics algorithms
"""

import pytest
import numpy as np
from astrostack.algorithms.statistics import (
    Statistics, compute_mad, compute_bwmv, 
    compute_ikss_lite, compute_ikss_full
)


class TestMAD:
    """Test MAD computation"""
    
    def test_constant_array(self):
        """MAD of constant array should be 0"""
        data = np.array([5.0, 5.0, 5.0, 5.0])
        mad = compute_mad(data)
        
        assert mad == pytest.approx(0.0, abs=1e-6)
    
    def test_simple_array(self):
        """Test MAD on simple array"""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        mad = compute_mad(data)
        
        # MAD = median(|x - median|) * 1.4826
        # median = 3.0
        # deviations = [2, 1, 0, 1, 2] → median = 1.0
        # MAD_sigma = 1.0 * 1.4826 ≈ 1.4826
        assert mad == pytest.approx(1.4826, rel=0.01)


class TestBWMV:
    """Test BiWeight Midvariance"""
    
    def test_constant_array(self):
        """BWMV of constant array should be 0"""
        data = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        bwmv = compute_bwmv(data, center=5.0, mad=0.0)
        
        assert bwmv == pytest.approx(0.0, abs=1e-6)


class TestIKSSLite:
    """Test IKSS-lite normalization"""
    
    def test_with_outliers(self):
        """Test IKSS-lite with outliers"""
        # Create data with outliers
        data = np.concatenate([
            np.random.normal(100, 10, 100),
            np.array([1000.0, 2000.0])  # Outliers
        ])
        
        stats = Statistics()
        location, scale, n_clipped = stats.compute_ikss_lite(data.astype(np.float32))
        
        # Should reject outliers
        assert n_clipped < len(data)
        assert location > 90 and location < 110


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
