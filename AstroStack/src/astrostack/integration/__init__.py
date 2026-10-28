"""
AstroStack Integration Layer

Provides unified interface for complete image processing workflows.
"""

from .pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
    ProcessingMode,
    StackingMethod,
    RegistrationMethod,
    ProcessingResult,
    ImageMetadata,
    quick_stack
)

__all__ = [
    'IntegratedPipeline',
    'ProcessingConfig',
    'ProcessingMode',
    'StackingMethod',
    'RegistrationMethod',
    'ProcessingResult',
    'ImageMetadata',
    'quick_stack'
]
