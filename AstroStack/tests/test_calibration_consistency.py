import numpy as np

from astrostack.backends import CpuBackend


def test_cpu_calibration_preserves_flat_normalization_semantics() -> None:
    backend = CpuBackend()
    frame = np.array([[12.0, 20.0]], dtype=np.float32)
    bias = np.array([[2.0, 2.0]], dtype=np.float32)
    dark = np.array([[1.0, 1.0]], dtype=np.float32)
    flat = np.array([[3.0, 5.0]], dtype=np.float32)
    result = backend.calibrate_frame(
        frame,
        bias=bias,
        dark=dark,
        dark_bias_subtracted=False,
        flat=flat,
        flat_mean=3.0,
    )
    np.testing.assert_allclose(result, [[33.0, 19.0]])
