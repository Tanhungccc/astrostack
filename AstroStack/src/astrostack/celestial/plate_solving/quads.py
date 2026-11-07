"""Pure quad-hash machinery for plate solving (card 34 §2, ASTAP-derived).

Self-implemented per the ASTAP algorithm description (attribution: ASTAP by
Han Kleijn, MPL-2.0 — algorithm re-implemented from the card's source study,
no code copied).  Everything here is pure numpy, xp-agnostic on the host
backend, no I/O (doctrine 26 §3):

- :func:`build_quads` — 4-star quads from the k nearest neighbours per star
  (card §2.1; ``find_quads`` unit_star_align.pas:591 + the sparse-field
  ``find_many_quads`` :269 mode-7 expansion), 6 distances sorted descending,
  scale-invariant signature ``[d1, d2/d1 .. d6/d1]`` + quad centre, dedup by
  the rounded position-sum key (:628-681).
- :func:`hash_match` — 1-D hash on ratio[1] (d2/d1) with ±``neighbor_bins``
  probing, all-5-ratio gate, and the median longest-ratio filter
  (:1007/:1160-1180, card §2.2).
- :func:`lsq_fit` — Givens-rotation least squares for the 3 plate constants
  per axis (:73, card §2.3); pinned to ``numpy.linalg.lstsq`` by parity test.

Deviations from ASTAP (documented, card 34 report):
- The X-band neighbour restriction for >= 150 stars (``bandw``, :625) is NOT
  ported: at the capped ``max_stars`` (500) the full (500, 500) distance
  matrix costs ~0.1 ms, so the band saves nothing and only risks missing
  neighbours in sparse fields.
- The sparse-field 5/6-star modes (:269) are subsumed by the single mode-7
  expansion (C(7,4) = 35 quads per anchor contains every C(5,4)/C(6,4)
  subset of the same 7 neighbours), so only mode 7 is implemented.
- The dedup XOR-bucket table (:628-681) is replaced by an exact
  rounded-position-sum key set (same dedup semantics, no fixed grid size).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

__all__ = ["build_quads", "hash_match", "lsq_fit"]

# Stars closer than this squared distance (1 px^2) never form a quad pair
# (ASTAP find_quads pre-check `distance > 1` on squared distances, :627).
MIN_PAIR_SQ_DIST_PX2 = 1.0

# Below this star count the quad density is boosted with the mode-7
# nearest-neighbour expansion (card §2.1.6; ASTAP :597-616).
SPARSE_STAR_COUNT = 60

# Neighbours per anchor in the sparse mode (mode 7 -> C(7,4) quads/anchor).
SPARSE_NEIGHBORS = 7

# Standard-mode neighbours per anchor (ASTAP: the 3 nearest stars).
DENSE_NEIGHBORS = 3

# Distance columns of the quad signature row: [d1, r2 .. r6, cx, cy].
_QUAD_ROW_LEN = 8


def _quad_rows(anchors: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Build quad index rows from anchor/neighbour id pairs (deduped later).

    ``anchors`` (A,) and ``neighbours`` (A, K) pair each anchor with its K
    nearest star ids; every C(K, 4) selection of (anchor + 3 of K) becomes a
    candidate quad.
    """
    rows = []
    for combo in combinations(range(neighbours.shape[1]), 3):
        quad = np.column_stack(
            (
                anchors,
                neighbours[:, combo[0]],
                neighbours[:, combo[1]],
                neighbours[:, combo[2]],
            )
        )
        rows.append(quad)
    return np.concatenate(rows, axis=0)


def build_quads(
    stars: np.ndarray, *, max_stars: int = 500, neighbors: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Build ASTAP-style 4-star quads from star pixel positions.

    ``stars``: (N, >=2) array, columns 0/1 are the x/y pixel positions (the
    caller passes the brightest stars first — the cap keeps the first
    ``max_stars``).  Returns ``(quads, star_ids)`` where ``quads`` is (Q, 8)
    = ``[d1, r2..r6, cx, cy]`` (d1 the longest side in pixels, r2..r6 the
    side ratios d_k/d1, cx/cy the mean star position) and ``star_ids`` is
    (Q, 4) indices into the input star list.

    ``neighbors`` pins the per-anchor neighbour count K (C(K,4) candidate
    quads per anchor).  The card rule keys the sparse boost on the IMAGE
    star count (card §2.1.6); a solver that matches image quads against a
    DENSITY-MATCHED database subset must use the SAME K on both sides (the
    quad sets only coincide when the mutual-neighbourhood depth matches),
    so the solver passes ``neighbors`` explicitly.
    """
    pts = np.asarray(stars, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("build_quads expects an (N, >=2) star array.")
    pts = pts[: max(0, int(max_stars)), :2]
    n = len(pts)
    empty_q = np.zeros((0, _QUAD_ROW_LEN), dtype=np.float64)
    empty_ids = np.zeros((0, 4), dtype=np.int64)
    if n < 4:
        return empty_q, empty_ids

    # Pairwise SQUARED distances; self-distance poisoned so a star never
    # neighbours itself.
    diffs = pts[:, None, :] - pts[None, :, :]
    d2 = (diffs ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)

    k = SPARSE_NEIGHBORS if n < SPARSE_STAR_COUNT else DENSE_NEIGHBORS
    if neighbors is not None:
        k = int(neighbors)
    k = max(3, min(k, n - 1))
    k = min(k, n - 1)
    # K nearest per anchor (order inside the quad is irrelevant — the
    # signature sorts the 6 distances).
    neighbours = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    anchors = np.arange(n)
    quad_ids = _quad_rows(anchors, neighbours)

    # Coincident-star filter (squared separation > 1 px^2, ASTAP :627).
    min_sq = np.full(len(quad_ids), np.inf)
    for a, b in combinations(range(4), 2):
        min_sq = np.minimum(min_sq, d2[quad_ids[:, a], quad_ids[:, b]])
    quad_ids = quad_ids[min_sq > MIN_PAIR_SQ_DIST_PX2]
    if len(quad_ids) == 0:
        return empty_q, empty_ids

    # Dedup by the rounded position-sum key (order-invariant, ASTAP :628-681;
    # exact set instead of the XOR bucket — same semantics).
    sums = pts[quad_ids].sum(axis=1)
    keys = np.round(sums).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    quad_ids = quad_ids[np.sort(first)]

    # 6 pairwise distances, sorted DESCENDING (longest first, card §2.1.4).
    pairs = list(combinations(range(4), 2))
    dist = np.stack(
        [np.sqrt(d2[quad_ids[:, a], quad_ids[:, b]]) for a, b in pairs], axis=1
    )
    dist = np.sort(dist, axis=1)[:, ::-1]
    d1 = dist[:, 0]
    ratios = dist[:, 1:] / d1[:, None]
    centres = pts[quad_ids].mean(axis=1)
    quads = np.concatenate((d1[:, None], ratios, centres), axis=1)
    return quads, quad_ids.astype(np.int64)


def hash_match(
    db_quads: np.ndarray,
    img_quads: np.ndarray,
    *,
    tolerance: float = 0.007,
    min_matches: int = 3,
    neighbor_bins: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Match image quads against catalog quads via the 1-D ratio hash.

    Hash key is ratio[1] (d2/d1) binned at ``tolerance`` (card §2.2.1,
    unit_star_align.pas:1041-1062 — truncation binning, no wrap-around);
    each image quad probes ``±neighbor_bins`` bins (:1017) and must agree
    with a catalog quad on ALL 5 ratios within ``tolerance`` (:1100-1139).
    Survivors pass the median longest-ratio filter (:1160-1180, card
    §2.2.4): ``ratio_k = db_d1/img_d1`` must sit within ``tolerance`` of the
    median scale — this rejects matches at an inconsistent size.

    Returns ``(db_idx, img_idx)`` index pairs (empty arrays when fewer than
    ``min_matches`` survive).
    """
    db_quads = np.asarray(db_quads, dtype=np.float64)
    img_quads = np.asarray(img_quads, dtype=np.float64)
    if len(db_quads) == 0 or len(img_quads) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if db_quads.shape[1] < 7 or img_quads.shape[1] < 7:
        raise ValueError("hash_match expects (Q, 8) quad signatures.")

    tol = float(tolerance)
    if tol <= 0:
        raise ValueError("tolerance must be positive.")
    # 1-D hash on ratio[1] on BOTH sides; every (img_bin, db_bin) pair within
    # ±neighbor_bins is compared in one vectorised all-5-ratio gate (the
    # ASTAP short-circuit chain is a Python-loop optimisation — the array
    # predicate is identical).
    db_keys = (db_quads[:, 1] / tol).astype(np.int64)
    img_keys = (img_quads[:, 1] / tol).astype(np.int64)
    db_bins: dict[int, np.ndarray] = {
        int(key): np.nonzero(db_keys == key)[0] for key in np.unique(db_keys)
    }
    img_bins: dict[int, np.ndarray] = {
        int(key): np.nonzero(img_keys == key)[0] for key in np.unique(img_keys)
    }
    out_db: list[int] = []
    out_img: list[int] = []
    db_ratio_block = db_quads[:, 1:6]
    for img_bin, img_ids in img_bins.items():
        cand_img = []
        cand_db = []
        for db_bin in range(img_bin - neighbor_bins, img_bin + neighbor_bins + 1):
            db_ids = db_bins.get(db_bin)
            if db_ids is None:
                continue
            # broadcast (n_img_in_bin, n_db_in_bin, 5) ratio gate
            deltas = np.abs(
                db_ratio_block[db_ids][None, :, :] - img_quads[img_ids, 1:6][:, None, :]
            )
            hit_img, hit_db = np.nonzero((deltas <= tol).all(axis=2))
            cand_img.append(img_ids[hit_img])
            cand_db.append(db_ids[hit_db])
        if not cand_img:
            continue
        out_img.extend(int(v) for v in np.concatenate(cand_img))
        out_db.extend(int(v) for v in np.concatenate(cand_db))

    db_idx = np.asarray(out_db, dtype=np.int64)
    img_idx = np.asarray(out_img, dtype=np.int64)
    if len(db_idx) == 0:
        return db_idx, img_idx

    # Median longest-ratio filter (card §2.2.4): one consistent scale only.
    ratio_k = db_quads[db_idx, 0] / img_quads[img_idx, 0]
    median = float(np.median(ratio_k))
    keep = np.abs(ratio_k - median) <= tol * median
    db_idx, img_idx = db_idx[keep], img_idx[keep]
    if len(db_idx) < min_matches:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return db_idx, img_idx


def lsq_fit(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Givens-rotation least squares ``min ||design @ s - target||``.

    Port of ASTAP ``lsq_fit`` (unit_star_align.pas:73, card §2.3): the
    sub-diagonal is eliminated with Givens rotations (``h = hypot(a_kk,
    a_ik)``, rotation ``(c, s) = (a_kk/h, a_ik/h)`` applied to rows k and i)
    followed by back substitution — numerically stabler than normal
    equations for the few-match cases.  ``design``: (n, m <= 3); ``target``:
    (n,).  Returns the solution ``s`` (m,).  Raises ``ValueError`` on a
    rank-deficient design (a 3-match solve with collinear quad centres).
    """
    A = np.array(design, dtype=np.float64, copy=True)
    b = np.array(target, dtype=np.float64, copy=True)
    if A.ndim != 2 or b.ndim != 1 or len(A) != len(b):
        raise ValueError("lsq_fit expects design (n, m) and target (n,).")
    n, m = A.shape
    if m > 3:
        raise ValueError("lsq_fit ports the ASTAP 3-constant solver (m <= 3).")
    for k in range(m):
        for i in range(k + 1, n):
            aik, akk = A[i, k], A[k, k]
            if aik == 0.0:
                continue
            h = np.hypot(akk, aik)
            if h == 0.0:
                continue
            c, s = akk / h, aik / h
            for j in range(k, m):
                akj, aij = A[k, j], A[i, j]
                A[k, j] = c * akj + s * aij
                A[i, j] = -s * akj + c * aij
            bk, bi = b[k], b[i]
            b[k] = c * bk + s * bi
            b[i] = -s * bk + c * bi
    sol = np.zeros(m, dtype=np.float64)
    for k in reversed(range(m)):
        if abs(A[k, k]) < 1e-12:
            raise ValueError("lsq_fit: rank-deficient design (collinear matches).")
        sol[k] = (b[k] - A[k, k + 1 :] @ sol[k + 1 :]) / A[k, k]
    return sol
