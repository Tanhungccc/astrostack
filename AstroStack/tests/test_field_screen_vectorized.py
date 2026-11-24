"""Card 131 — the vectorised field screen is bit-identical to the
historical per-seed loop.

The oracles below are the pre-131 implementations copied verbatim into
the test (a test fixture, not a second production implementation —
doctrine #7): `_triangle_signatures` was a Python triple loop with a
``np.hypot`` per side (11.6 ms for a 30-star catalogue) and
`_field_screen_score` computed its seed distances one seed at a time.
The vectorised forms must produce the same values, the same rows and
the same integer scores.
"""
from __future__ import annotations

import numpy as np

from astrostack.finish_guided import (
    FIELD_SCREEN_EPS,
    FIELD_SCREEN_TOL,
    _field_screen_score,
    _triangle_signatures,
)


def _oracle_sigs(xy):
    """Pre-131 `_triangle_signatures` (triple loop)."""
    xy = np.asarray(xy, dtype=np.float64)
    n = int(xy.shape[0])
    rows: list = []
    idx: list = []
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            d_ij = float(np.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]))
            for k in range(j + 1, n):
                sides = sorted((
                    d_ij,
                    float(np.hypot(xy[k, 0] - xy[i, 0], xy[k, 1] - xy[i, 1])),
                    float(np.hypot(xy[k, 0] - xy[j, 0], xy[k, 1] - xy[j, 1])),
                ))
                if sides[2] <= 0.0:
                    continue
                rows.append((sides[1] / sides[2], sides[0] / sides[2]))
                idx.append((i, j, k))
    return (np.asarray(rows, dtype=np.float64).reshape(-1, 2),
            np.asarray(idx, dtype=np.int64).reshape(-1, 3))


def _oracle_score(img_xy, cat_xy, *, tol, eps):
    """Pre-131 `_field_screen_score` (per-seed dist/argsort)."""
    img_xy = np.asarray(img_xy, dtype=np.float64)
    cat_xy = np.asarray(cat_xy, dtype=np.float64)
    if img_xy.shape[0] < 4 or cat_xy.shape[0] < 3:
        return 10**6
    img_sig, img_idx = _oracle_sigs(img_xy[:7])
    cat_sig, cat_idx = _oracle_sigs(cat_xy)
    if img_sig.size == 0 or cat_sig.size == 0:
        return 10**6
    best = 0
    for srow in range(int(img_sig.shape[0])):
        dist = np.abs(cat_sig - img_sig[srow]).max(axis=1)
        near = np.argsort(dist, kind="stable")[:5]
        close = [int(r) for r in near if dist[r] <= tol]
        seed = tuple(int(v) for v in img_idx[srow])
        for row in close:
            tri = tuple(int(v) for v in cat_idx[row])
            p = img_xy[list(seed)]
            q = cat_xy[list(tri)]
            pc = p - p.mean(axis=0)
            qc = q - q.mean(axis=0)
            denom = float((pc * pc).sum())
            if denom <= 0.0:
                continue
            z = (qc[:, 0] + 1j * qc[:, 1]) @ (pc[:, 0] - 1j * pc[:, 1])
            rot_scale = z / denom
            if not np.isfinite(rot_scale) or rot_scale == 0:
                continue
            p_mean = p.mean(axis=0)
            q_mean = q.mean(axis=0)
            mapped = (rot_scale * (img_xy[:, 0] + 1j * img_xy[:, 1])
                      + (q_mean[0] + 1j * q_mean[1])
                      - rot_scale * (p_mean[0] + 1j * p_mean[1]))
            mapped_xy = np.column_stack([mapped.real, mapped.imag])
            d = np.hypot(
                mapped_xy[:, None, 0] - cat_xy[None, :, 0],
                mapped_xy[:, None, 1] - cat_xy[None, :, 1],
            )
            w_abs = abs(rot_scale)
            if w_abs <= 0.0:
                continue
            others = np.ones(img_xy.shape[0], dtype=bool)
            others[list(seed)] = False
            hits = int((d.min(axis=1)[others] / w_abs <= eps).sum())
            if hits > best:
                best = hits
            if best >= 7:
                return best
    return best


def _points(seed, n, spread=3000.0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * spread


def test_signatures_bit_identical_random_and_small():
    for n in (3, 4, 5, 7, 12, 30):
        xy = _points(1000 + n, n)
        sigs, idx = _triangle_signatures(xy)
        osigs, oidx = _oracle_sigs(xy)
        assert np.array_equal(idx, oidx), n
        assert np.array_equal(sigs, osigs), n
        assert np.array_equal(np.isnan(sigs), np.isnan(osigs)), n


def test_signatures_bit_identical_with_degenerate_triangles():
    xy = _points(7, 9)
    xy[4] = xy[3]          # a repeated point -> degenerate triangles
    xy[6] = xy[5]
    sigs, idx = _triangle_signatures(xy)
    osigs, oidx = _oracle_sigs(xy)
    assert np.array_equal(idx, oidx)
    assert np.array_equal(sigs, osigs)


def test_signatures_empty_and_tiny_inputs():
    for n in (0, 1, 2):
        sigs, idx = _triangle_signatures(_points(3, n))
        assert sigs.shape == (0, 2)
        assert idx.shape == (0, 3)


def test_score_bit_identical_true_field():
    """A field that IS in the image (similarity transform + noise)."""
    cat = _points(42, 30)
    img = np.random.default_rng(7).random((12, 2)) * 3000.0
    img[:12] = cat[:12] * 0.9 + np.array([137.0, -42.0])   # same sky
    got = _field_screen_score(img, cat, tol=FIELD_SCREEN_TOL,
                              eps=FIELD_SCREEN_EPS)
    expect = _oracle_score(img, cat, tol=FIELD_SCREEN_TOL, eps=FIELD_SCREEN_EPS)
    assert got == expect
    assert got >= 4, "the fixture must clear the accept gate"


def test_score_bit_identical_wrong_field_and_edges():
    cat = _points(43, 30)
    img = _points(44, 12)                     # unrelated field
    for tol, eps in ((FIELD_SCREEN_TOL, FIELD_SCREEN_EPS), (0.02, 3.0),
                     (0.20, 12.0)):
        got = _field_screen_score(img, cat, tol=tol, eps=eps)
        expect = _oracle_score(img, cat, tol=tol, eps=eps)
        assert got == expect, (tol, eps)
    # degenerate inputs: the never-pre-filter sentinel
    assert (_field_screen_score(_points(1, 3), cat, tol=0.04, eps=6.0)
            == _oracle_score(_points(1, 3), cat, tol=0.04, eps=6.0))
    assert (_field_screen_score(img, _points(1, 2), tol=0.04, eps=6.0)
            == _oracle_score(img, _points(1, 2), tol=0.04, eps=6.0))


def test_score_early_exit_at_seven_hits_is_kept():
    cat = _points(45, 30)
    img = cat[:12] + np.array([5.0, 5.0])
    got = _field_screen_score(img, cat, tol=FIELD_SCREEN_TOL,
                              eps=FIELD_SCREEN_EPS)
    assert got >= 7

def test_identity_hit_counts_match_the_scalar_fit():
    """The batched fit loop == the historical per-candidate arithmetic."""
    from astrostack.finish_guided import _identity_hit_counts

    rng = np.random.default_rng(20261123)
    cat = rng.random((30, 2)) * 3000.0
    img = cat[:12] * 0.9 + np.array([137.0, -42.0])
    img[7] = img[7] + rng.random(2) * 500.0     # some outliers
    seed_tris = rng.integers(0, 12, size=(40, 3))
    cat_tris = rng.integers(0, 30, size=(40, 3))
    # force a few degenerate candidates (repeated stars)
    seed_tris[0] = [4, 4, 5]
    cat_tris[1] = [3, 3, 3]
    got = _identity_hit_counts(img, cat, seed_tris, cat_tris, eps=6.0)

    def scalar(img_xy, cat_xy, seed, tri, eps):
        p = img_xy[list(seed)]
        q = cat_xy[list(tri)]
        pc = p - p.mean(axis=0)
        qc = q - q.mean(axis=0)
        denom = float((pc * pc).sum())
        if denom <= 0.0:
            return 0
        z = (qc[:, 0] + 1j * qc[:, 1]) @ (pc[:, 0] - 1j * pc[:, 1])
        rot_scale = z / denom
        if not np.isfinite(rot_scale) or rot_scale == 0:
            return 0
        p_mean = p.mean(axis=0)
        q_mean = q.mean(axis=0)
        mapped = (rot_scale * (img_xy[:, 0] + 1j * img_xy[:, 1])
                  + (q_mean[0] + 1j * q_mean[1])
                  - rot_scale * (p_mean[0] + 1j * p_mean[1]))
        mapped_xy = np.column_stack([mapped.real, mapped.imag])
        d = np.hypot(
            mapped_xy[:, None, 0] - cat_xy[None, :, 0],
            mapped_xy[:, None, 1] - cat_xy[None, :, 1],
        )
        w_abs = abs(rot_scale)
        if w_abs <= 0.0:
            return 0
        others = np.ones(img_xy.shape[0], dtype=bool)
        others[list(seed)] = False
        return int((d.min(axis=1)[others] / w_abs <= eps).sum())

    expect = np.array([
        scalar(img, cat, seed_tris[i], cat_tris[i], 6.0) for i in range(40)
    ], dtype=np.int64)
    assert np.array_equal(got, expect), (
        [(i, int(got[i]), int(expect[i])) for i in range(40)
         if got[i] != expect[i]][:5])
