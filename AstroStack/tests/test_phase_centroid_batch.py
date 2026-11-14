"""Batched centroid (speed S1/A2): must equal the per-star reference."""

from __future__ import annotations

import numpy as np

from astrostack.registration.phase import (
    _centroid,
    _centroids_batch,
    star_centroids,
)


def _image(seed=2, shape=(48, 56)):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    img = np.full(shape, 100.0, dtype=np.float32)
    for _ in range(12):
        cy, cx = rng.uniform(3, shape[0] - 3), rng.uniform(3, shape[1] - 3)
        img += rng.uniform(500, 2000) * np.exp(
            -(((y - cy) ** 2 + (x - cx) ** 2) / (2 * 1.2 ** 2))
        )
    img += rng.normal(0.0, 1.0, shape).astype(np.float32)
    return img


def test_batch_centroid_matches_per_star_including_borders():
    image = _image()
    ys = np.array([0, 1, 2, 10, 20, 30, 46, 47, 5, 40], dtype=np.int64)
    xs = np.array([0, 1, 54, 2, 25, 50, 55, 10, 53, 3], dtype=np.int64)
    cys, cxs = _centroids_batch(image, ys, xs)
    for i, (y, x) in enumerate(zip(ys, xs)):
        expected = _centroid(image, int(y), int(x))
        if expected is None:
            assert not (np.isfinite(cys[i]) and np.isfinite(cxs[i]))
        else:
            assert cys[i] == expected[0]
            assert cxs[i] == expected[1]


def test_star_centroids_matches_manual_loop():
    image = _image(seed=4)
    points = star_centroids(image, max_stars=8)
    assert points.shape[1] == 2
    # Recompute the same ordering/loop explicitly.
    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    sky = float(np.median(values[finite]))
    spread = 1.4826 * float(np.median(np.abs(values[finite] - sky)))
    import cv2

    peaks = (values >= cv2.dilate(values, np.ones((5, 5), np.uint8))) & (
        values > sky + 6.0 * max(spread, 1e-6)
    )
    ys, xs = np.nonzero(peaks)
    order = np.argsort(values[ys, xs])[::-1][:8]
    expected = []
    for i in order:
        centroid = _centroid(values, int(ys[i]), int(xs[i]))
        if centroid is not None:
            expected.append(centroid)
    np.testing.assert_array_equal(points, np.asarray(expected))
