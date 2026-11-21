"""Card 91 — the plate matcher's top-200 candidate selection contract.

The matcher's accepted matches were materialised as ~3.9 M Python
candidate tuples (measured: ~3 s of the 5.2 s solve at the real default
`triangle_tolerance=0.04`), then stable-sorted by error and TRUNCATED to
200 for the verify stage.  `_grid_hash_candidates` collects flat arrays
and selects the top-200 with one lexsort.

Pinned here (CPU, pure): the selection is EXACTLY the old
`candidates.sort(key=error)[:200]` — same errors (same fp64 ops), same
insertion order (ii-major, bin-probe order), ties broken by insertion
order — including the truncation case with deliberate error ties.
"""
from __future__ import annotations

import numpy as np

from astrostack.celestial.plate_solving.triangle import _grid_hash_candidates


def _legacy_top200(image_triangles, catalog_triangles, tol):
    """The pre-card-91 construction, copied verbatim as the oracle."""
    from collections import defaultdict

    bin_size = max(tol, 1e-3)
    cat_hash: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ci, (_, cat_sig) in enumerate(catalog_triangles):
        cat_hash[
            (int(cat_sig[0] / bin_size), int(cat_sig[1] / bin_size))
        ].append(ci)
    candidates = []
    for ii, (_, img_sig) in enumerate(image_triangles):
        bx = int(img_sig[0] / bin_size)
        by = int(img_sig[1] / bin_size)
        idxs: list[int] = []
        for dbx in (-1, 0, 1):
            for dby in (-1, 0, 1):
                idxs.extend(cat_hash.get((bx + dbx, by + dby), ()))
        if not idxs:
            continue
        cat_sigs = np.asarray(
            [catalog_triangles[ci][1] for ci in idxs], dtype=np.float64)
        denom = np.maximum(
            np.maximum(np.abs(cat_sigs[:, 0]), np.abs(cat_sigs[:, 1])), 1e-9)
        errors = np.max(np.abs(img_sig - cat_sigs) / denom[:, None], axis=1)
        for ci, error in zip(idxs, errors):
            if error <= tol:
                candidates.append(
                    (float(error), img_sig,
                     image_triangles[ii][0], catalog_triangles[ci][0]))
    candidates.sort(key=lambda item: item[0])
    return candidates[:200]


def _synthetic(seed=7, n_img=120, n_cat=90):
    rng = np.random.default_rng(seed)
    img = [
        ((i, i + 1, i + 2), (float(rng.uniform(0, 1)), float(rng.uniform(0, 1))))
        for i in range(n_img)
    ]
    cat = [
        ((j, j + 1, j + 2), (float(rng.uniform(0, 1)), float(rng.uniform(0, 1))))
        for j in range(n_cat)
    ]
    # deliberate exact ties: duplicate the same signature on both sides so
    # many pairs share the same error value and the stable order decides
    for k in range(30):
        sig = (0.5 + 0.001 * k, 0.5)
        img.append(((1000 + k, 1001 + k, 1002 + k), sig))
        cat.append(((2000 + k, 2001 + k, 2002 + k), sig))
    return img, cat


def test_top200_selection_matches_the_stable_sort_contract():
    img, cat = _synthetic()
    tol = 0.04
    expected = _legacy_top200(img, cat, tol)
    got = _grid_hash_candidates(img, cat, tol)
    assert len(got) == len(expected) >= 200, (
        "the synthetic set must overflow the 200-cap to exercise truncation"
    )
    for (e_new, sig_new, ids_new, cids_new), (e_old, sig_old, ids_old, cids_old) in zip(got, expected):
        assert e_new == e_old, "errors must be bit-identical"
        assert sig_new is sig_old, "the same signature object must pass through"
        assert ids_new == ids_old and cids_new == cids_old


def test_empty_inputs_yield_no_candidates():
    assert _grid_hash_candidates([], [], 0.04) == []
    img, cat = _synthetic()
    assert _grid_hash_candidates(img, [], 0.04) == []
    assert _grid_hash_candidates([], cat, 0.04) == []