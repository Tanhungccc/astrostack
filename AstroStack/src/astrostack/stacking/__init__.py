"""
AstroStack Advanced Stacking Module

Provides multiple stacking methods with intelligent rejection and weighting:
- Sigma rejection: Per-pixel outlier rejection
- Median stacking: Robust to outliers
- Weighted stacking: Quality-based frame weighting
- Drizzle resampling: Sub-pixel resolution enhancement
"""

from astrostack.stacking.sigma_rejection import (
    SigmaRejection,
    RejectionResult,
    sigma_reject,
)

from astrostack.stacking.median import (
    MedianStacker,
    MedianResult,
    median_stack,
)

from astrostack.stacking.weighted import (
    WeightedStacker,
    WeightedResult,
    weighted_stack,
)

from astrostack.stacking.drizzle import (
    DrizzleResampler,
    DrizzleResult,
    drizzle,
)

from astrostack.stacking.pipeline import (
    StackingPipeline,
    StackingConfig,
    StackingResult,
    StackMethod,
    stack_images,
)

__all__ = [
    # Sigma rejection
    'SigmaRejection',
    'RejectionResult',
    'sigma_reject',
    
    # Median
    'MedianStacker',
    'MedianResult',
    'median_stack',
    
    # Weighted
    'WeightedStacker',
    'WeightedResult',
    'weighted_stack',
    
    # Drizzle
    'DrizzleResampler',
    'DrizzleResult',
    'drizzle',
    
    # Pipeline
    'StackingPipeline',
    'StackingConfig',
    'StackingResult',
    'StackMethod',
    'stack_images',
]
