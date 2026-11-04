import numpy as np
import pytest

from astrostack.gpu.registration_gpu import translate_image
from astrostack.registration.pipeline import _apply_affine


def _delta(shape=(160, 160), y=50, x=40):
    probe = np.zeros(shape, dtype=np.float32)
    probe[y, x] = 1.0
    return probe


def test_apply_affine_uses_backward_mapping() -> None:
    """A correction translation of +delta moves content by +delta (A1)."""
    probe = _delta()
    matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, 6.0], [0.0, 0.0, 1.0]])
    peak = np.unravel_index(np.argmax(_apply_affine(probe, matrix)), probe.shape)
    assert peak == (56, 46)


def test_translate_image_is_forward() -> None:
    """translate_image(mov, dx, dy) applies the correction (content by +delta).

    Convention (Siril backward resampling): the correction (dx, dy) moves
    content by +(dx, dy); it is already the negated measured shift.
    """
    probe = _delta()
    peak = np.unravel_index(np.argmax(translate_image(probe, 6.0, 6.0)), probe.shape)
    assert peak == (56, 46)


def test_translate_image_and_apply_affine_disagree_in_sign() -> None:
    """Pipeline helper, GPU helper and _apply_affine share one convention (A1)."""
    probe = _delta()
    matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, 6.0], [0.0, 0.0, 1.0]])
    assert np.unravel_index(np.argmax(_apply_affine(probe, matrix)), probe.shape) == (56, 46)
    peak = np.unravel_index(np.argmax(translate_image(probe, 6.0, 6.0)), probe.shape)
    assert peak == (56, 46)


def test_translate_image_matches_negated_warpaffine() -> None:
    """Guard: gpu/translate_image passes (dx, dy) straight to OpenCV.

    The negation lives in the callers (_register_dft negates the measured
    shift); the helper itself must not negate a second time (A1).
    """
    import cv2

    probe = _delta()
    expected = cv2.warpAffine(
        probe,
        np.array([[1.0, 0.0, -3.0], [0.0, 1.0, 2.0]], dtype=np.float32),
        (160, 160),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    np.testing.assert_allclose(translate_image(probe, -3.0, 2.0), expected, rtol=0, atol=0)
