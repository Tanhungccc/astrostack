import numpy as np
import pytest

from astrostack.gpu.stacking_gpu import StreamingStack


def test_sigma_clip_can_protect_catalog_star_pixels():
    frames = []
    for index in range(10):
        frame = np.full((8, 8), 10.0, dtype=np.float32)
        frame[3, 4] = 100.0
        frame[1, 1] = 100.0 if index == 0 else 10.0
        frames.append(frame)

    plain = StreamingStack((8, 8), method="sigma_clip", sigma=0.5, use_gpu=False)
    protected = StreamingStack(
        (8, 8),
        method="sigma_clip",
        sigma=0.5,
        use_gpu=False,
        protected_mask=np.pad(
            np.array([[True]], dtype=bool),
            ((1, 6), (1, 6)),
        ),
    )
    for frame in frames:
        plain.add(frame)
        protected.add(frame)
    plain.finalize_stats()
    protected.finalize_stats()
    for frame in frames:
        plain.add_pass2(frame)
        protected.add_pass2(frame)

    assert float(plain.result()[1, 1]) == 10.0
    assert float(protected.result()[1, 1]) == pytest.approx(19.0)
    assert float(protected.result()[3, 4]) == 100.0


def test_catalog_mask_broadcasts_for_rgb_stack():
    mask = np.zeros((4, 5), dtype=bool)
    mask[2, 3] = True
    stack = StreamingStack((4, 5, 3), method="sigma_clip", use_gpu=False,
                           protected_mask=mask)
    assert stack._protected_mask.shape == (4, 5, 3)
