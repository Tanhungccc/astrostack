"""Catalog + photon-recurrence GUIDED finishing.

The validated recipe (chain_050 experiments, 2026-11-01):

1. Plate-solve the stack OFFLINE against the local Gaia cache
   (bright G<12 subset for triangle matching).
2. Protect mask = Gaia star stamps (radius by brightness)  OR  the
   photon-recurrence map (stack-level >2.8-sigma detections over the local
   background — the user's "tần suất photon" principle: real signal hits
   the same sky position every frame; noise does not).
3. Guided denoise: luminance wavelet shrink and chroma smoothing ONLY
   outside the protect mask — background goes velvet while stars keep
   their sparkle (measured: grain 0.55 -> 0.08 ADU, chroma 0.34 -> 0.10,
   top-star SNR 8.7k -> 59k on the 825-frame Helix stack).
4. Multiplicative white balance from Gaia WHITE stars (BP-RP 0.5-0.9,
   ~solar colour): gains make white stars render neutral, which scales the
   nebula's channel ratios photometrically (the SPCC/ColorCalibration
   behaviour Siril users get).

Everything degrades gracefully: no cache, no solve, or too few stars ->
plain (unguided) finishing with a warning in the info dict.
"""
from __future__ import annotations
import itertools

from pathlib import Path

import numpy as np

__all__ = [
    "guided_finish_pass",
    "build_protect_mask",
    "white_balance_from_catalog",
    "solve_stack_wcs",
]


def _gaia_cache_files(cache_dir: Path | None = None):
    cache_dir = cache_dir or (Path.home() / ".astrostack" / "gaia_cache")
    if not cache_dir.exists():
        return []
    return sorted(cache_dir.glob("gaia_*.csv"))


# Card 101: the file-level quality gate.  Measured on the real 20-frame
# Helix LP master against all 106 cached fields (the anatomy probe in
# card 101 §1): EVERY cache file "solves" the image, but the false
# positives carry 4-8 inlier matches (median 5 — they pile up on
# solve_plate's min_matches=4 floor) while the true field and its
# overlapping neighbours carry 13-34.  The old code returned the FIRST
# file that produced any solution, so the alphabetically-first cache
# file (a wrong sky area entirely: RA 185 for a RA 337 image) fed the
# guided finish's protect mask and the WB's white stars.  The gate sits
# at 10 inliers: 25 % above the measured false-positive ceiling (8) and
# 3 below the weakest true-field solution (13).  Asymmetric by design —
# a rejected field falls through to the named "Guided finish skipped"
# path, a false accept corrupts pixels silently.
SOLVE_MIN_INLIERS = 10

# The pre-screen tolerances (card 101 §3, measured on the 106-file
# anatomy): the signature tolerance for the seed triangle and the
# star-position residual (image px) for the consistency count.  Biased
# to accept — SOLVE_MIN_INLIERS is the correctness boundary.  The
# confusion matrix is stamped in card 101 §3's table.
FIELD_SCREEN_TOL = 0.04
FIELD_SCREEN_EPS = 6.0

# The accept floor for the screen's hit count (card 101 §3, measured on
# the 106-file anatomy): strong true fields score 5, every real wrong
# field scores <= 1.  Files below the floor are still attempted in the
# second pass.
FIELD_SCREEN_MIN_HITS = 4


def _triangle_signatures(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape invariants of every triangle among ``xy`` (M, 2): the two
    shorter sides normalized by the longest (rotation/translation/scale
    free — the same normalization class as the matcher's signatures).
    Returns ``(sigs, idx)`` — ``(C(M,3), 2)`` rows of sorted sides
    ``(s1/s2, s0/s2)`` and the matching ``(i, j, k)`` rows (built
    together so the row correspondence cannot drift).

    Card 131: vectorised — the historical form was a Python triple loop
    with a ``np.hypot`` per side (measured 11.6 ms for a 30-star
    catalogue = 4060 triangles, 40 % of the plate solve's field screen).
    The per-triangle values are the SAME np.hypot/sort/divide on the
    same inputs in the same (i, j, k) lexicographic row order, so the
    output is bit-identical: pinned against the old loop in
    ``tests/test_field_screen_vectorized.py`` (the oracle lives in the
    test, doctrine #7).
    """
    xy = np.asarray(xy, dtype=np.float64)
    n = int(xy.shape[0])
    if n < 3:
        return (np.empty((0, 2), dtype=np.float64),
                np.empty((0, 3), dtype=np.int64))
    # pairwise distances in one ufunc pass (element-wise hypot is the
    # same value the per-pair float() calls computed)
    dx = xy[:, 0][:, None] - xy[:, 0][None, :]
    dy = xy[:, 1][:, None] - xy[:, 1][None, :]
    dist = np.hypot(dx, dy)
    idx = np.asarray(
        list(itertools.combinations(range(n), 3)), dtype=np.int64)
    i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]
    sides = np.sort(
        np.stack([dist[i, j], dist[i, k], dist[j, k]], axis=1), axis=1)
    longest = sides[:, 2]
    keep = longest > 0.0
    idx = idx[keep]
    sides = sides[keep]
    sigs = np.empty((sides.shape[0], 2), dtype=np.float64)
    sigs[:, 0] = sides[:, 1] / sides[:, 2]
    sigs[:, 1] = sides[:, 0] / sides[:, 2]
    return sigs, idx


def _identity_hit_counts(img_xy, cat_xy, seed_tris, cat_tris, *, eps):
    """Hit counts for MANY (seed, catalogue-triangle) candidates at once.

    The per-candidate similarity fit + star-hit count of the field
    screen, vectorised over the candidate axis (card 132 companion).
    Bit-identical to the historical scalar form, by construction:
    the 3-point means are the same in-order reductions, the fit sum is
    the same flat 6-element reduction, the complex dot is written as the
    same left-to-right sum of 3 products, hypot/compare are element-wise
    and min/integer-sum are order-independent.  Degenerate candidates
    (denom <= 0, non-finite or zero rot_scale, w_abs <= 0) return 0 —
    exactly what the old ``continue`` left ``best`` unchanged with.
    Pinned against the scalar loop in
    ``tests/test_field_screen_vectorized.py``.
    """
    img_xy = np.asarray(img_xy, dtype=np.float64)
    cat_xy = np.asarray(cat_xy, dtype=np.float64)
    seed_tris = np.asarray(seed_tris, dtype=np.int64).reshape(-1, 3)
    cat_tris = np.asarray(cat_tris, dtype=np.int64).reshape(-1, 3)
    n = int(seed_tris.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    p = img_xy[seed_tris]            # (N, 3, 2)
    q = cat_xy[cat_tris]             # (N, 3, 2)
    p_mean = p.mean(axis=1)          # (N, 2)
    q_mean = q.mean(axis=1)
    pc = p - p_mean[:, None, :]
    qc = q - q_mean[:, None, :]
    denom = (pc * pc).reshape(n, 6).sum(axis=1)
    with np.errstate(all="ignore"):
        z = (qc[:, :, 0] + 1j * qc[:, :, 1])
        zb = (pc[:, :, 0] - 1j * pc[:, :, 1])
        # the same left-to-right sum of 3 products np.dot performed
        zsum = z[:, 0] * zb[:, 0] + z[:, 1] * zb[:, 1] + z[:, 2] * zb[:, 2]
        rot_scale = zsum / denom
    valid = (denom > 0.0) & np.isfinite(rot_scale) & (rot_scale != 0)
    mapped = (
        rot_scale[:, None] * (img_xy[:, 0] + 1j * img_xy[:, 1])[None, :]
        + (q_mean[:, 0] + 1j * q_mean[:, 1])[:, None]
        - rot_scale[:, None] * (p_mean[:, 0] + 1j * p_mean[:, 1])[:, None]
    )
    mapped_xy = np.stack([mapped.real, mapped.imag], axis=2)
    with np.errstate(all="ignore"):
        d = np.hypot(
            mapped_xy[:, :, None, 0] - cat_xy[None, :, 0],
            mapped_xy[:, :, None, 1] - cat_xy[None, :, 1],
        )
        w_abs = np.abs(rot_scale)
        valid &= w_abs > 0.0
        ratio = d.min(axis=2) / w_abs[:, None]
        hit_plane = ratio <= float(eps)
    rows = np.arange(n)[:, None]
    hit_plane[rows, seed_tris] = False      # seeds are never evidence
    hits = hit_plane.sum(axis=1).astype(np.int64)
    hits[~valid] = 0
    return hits


def _field_screen_score(img_xy: np.ndarray, cat_xy: np.ndarray,
                        *, tol: float, eps: float) -> int:
    """Identity-consistent asterism pre-screen for one cache field:
    the BEST non-seed star-hit count over all seed triangles (card 101 §3).

    The first version compared ALL triangle pairs and accepted on
    ``any()`` — with 220 x 4060 pairs the minimum distance is tiny for
    EVERY field (the extreme-value effect): 0 discrimination measured at
    tolerances 0.03-0.12.  The screen that discriminates is
    identity-consistent: a seed triangle from the image's top stars must
    map onto a catalogue triangle through a similarity transform that
    ALSO places the image's other bright stars on catalogue stars.  The
    seed stars themselves are never counted as evidence (the similarity
    is fit to them — they always "hit"), and the residuals are converted
    back to IMAGE pixels (the catalogue plane is degrees).

    The score is used both as the accept gate (>= FIELD_SCREEN_MIN_HITS)
    and as the attempt ORDER — the strongest asterism file is tried
    first, so the true field is usually the first real match.

    Card 131: the seed distances/top-5 are one array expression and the
    signatures are vectorised.  Card 132 companion: the fit loop is
    batched through :func:`_identity_hit_counts`, and the historical
    scan (``best = max(best, hits)`` with the ``best >= 7`` early exit)
    runs over the batched counts IN THE SAME VISIT ORDER, so the
    returned score is the same integer the scalar loop produced.
    """
    img_xy = np.asarray(img_xy, dtype=np.float64)
    cat_xy = np.asarray(cat_xy, dtype=np.float64)
    if img_xy.shape[0] < 4 or cat_xy.shape[0] < 3:
        return 10**6        # cannot screen: never pre-filter the field
    img_sig, img_idx = _triangle_signatures(img_xy[:7])
    cat_sig, cat_idx = _triangle_signatures(cat_xy)
    if img_sig.size == 0 or cat_sig.size == 0:
        return 10**6
    dist_all = np.abs(
        cat_sig[None, :, :] - img_sig[:, None, :]).max(axis=2)
    n_cat = int(dist_all.shape[1])
    k_near = min(5, n_cat)
    row_has = (dist_all <= tol).any(axis=1)
    seed_rows: list[int] = []
    tri_rows: list[int] = []
    if row_has.any():
        if n_cat > k_near:
            # O(N) argpartition per hitting row, tie-broken stably on the top-k.
            part = np.argpartition(dist_all[row_has], kth=k_near - 1, axis=1)[:, :k_near]
            hit_rows = np.nonzero(row_has)[0]
            for pos, srow in enumerate(hit_rows):
                cols = part[pos]
                vals = dist_all[srow, cols]
                order = np.lexsort((cols, vals))
                for r in cols[order]:
                    if vals[order[0]] > tol:
                        break
                    if dist_all[srow, r] <= tol:
                        seed_rows.append(int(srow))
                        tri_rows.append(int(r))
        else:
            near_all = np.argsort(dist_all, axis=1, kind="stable")[:, :k_near]
            for srow in np.nonzero(row_has)[0]:
                dist = dist_all[srow]
                for r in near_all[srow]:
                    if dist[r] <= tol:
                        seed_rows.append(int(srow))
                        tri_rows.append(int(r))
    counts = _identity_hit_counts(
        img_xy, cat_xy,
        img_idx[np.asarray(seed_rows, dtype=np.int64)] if seed_rows
        else np.zeros((0, 3), dtype=np.int64),
        cat_idx[np.asarray(tri_rows, dtype=np.int64)] if tri_rows
        else np.zeros((0, 3), dtype=np.int64),
        eps=eps,
    )
    best = 0
    for hits in counts:
        if hits > best:
            best = int(hits)
        if best >= 7:
            return best      # strong enough — stop scoring early
    return best


def _parse_gaia_cache_radec(path: Path) -> tuple[float, float, float] | None:
    """Parse ``(ra_deg, dec_deg, radius_deg)`` from ``gaia_<ra>_<dec>_<rad>_<mag>.csv``."""
    parts = path.stem.split("_")
    if len(parts) < 5 or parts[0] != "gaia":
        return None
    try:
        ra = float(parts[1])
        dec = float(parts[2])
        rad = float(parts[3])
    except ValueError:
        return None
    if not (0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0 and rad >= 0.0):
        return None
    return ra, dec, rad


def _angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle angular separation in degrees (haversine)."""
    r1, d1, r2, d2 = np.deg2rad([ra1, dec1, ra2, dec2])
    dr = r2 - r1
    dd = d2 - d1
    a = np.sin(dd * 0.5) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(dr * 0.5) ** 2
    return float(np.rad2deg(2.0 * np.arcsin(min(1.0, np.sqrt(max(0.0, a))))))


_SOLVE_DETECT_CACHE: dict[tuple, list] = {}


def detect_solve_stars_cached(img: np.ndarray, *, threshold_factor: float = 3.0, max_stars: int = 60):
    """Single-entry memoized star detector for solve_stack_wcs -> fallback reuse (Đ4)."""
    import hashlib
    from astrostack.registration.star_alignment import detect_stars

    arr = np.nan_to_num(np.asarray(img, dtype=np.float32))
    step = max(1, min(arr.shape) // 32)
    sig = hashlib.sha1(arr[::step, ::step].tobytes()).hexdigest()
    key = (arr.shape, float(threshold_factor), int(max_stars), sig)
    if key in _SOLVE_DETECT_CACHE:
        return _SOLVE_DETECT_CACHE[key]
    det = detect_stars(arr, threshold_factor=threshold_factor, max_stars=max_stars)
    _SOLVE_DETECT_CACHE.clear()
    _SOLVE_DETECT_CACHE[key] = det
    return det


def solve_stack_wcs(
    lum: np.ndarray,
    cache_dir: Path | None = None,
    *,
    hint_radec: tuple[float, float] | None = None,
    deadline_ms: float = 1500.0,
):
    """Offline plate solve against the Gaia cache (bright subset).

    Returns (wcs, rms_arcsec, cache_path) or None when no cache solves.
    A candidate solution must clear :data:`SOLVE_MIN_INLIERS` (card 101):
    the match count, not the rms — spurious fits on the wrong field
    measure BETTER rms (0.04-0.11") than the true field (2-6") because
    their few inliers are fit exactly.

    When ``hint_radec=(ra_deg, dec_deg)`` is provided, cache files whose
    filename coordinates lie within ``max(5.0, radius + 3.0)`` deg are
    attempted first; if none solve, all remaining cache files are tried
    as a 100 % fallback.
    """
    import math

    import pandas as pd

    from astrostack.celestial.plate_solving import solve_plate

    img = np.nan_to_num(np.asarray(lum, dtype=np.float32))
    detected = detect_solve_stars_cached(img, threshold_factor=3.0, max_stars=60)
    if len(detected) < 3:
        return None
    pixels = np.array([(s.x, s.y) for s in detected[:60]], dtype=float)
    intensities = np.array([s.intensity for s in detected[:60]], dtype=float)
    order = np.argsort(-intensities, kind="stable")
    img_top = pixels[order[:12]]

    def _score_cat_subset(sub_radec: np.ndarray) -> int:
        cat = sub_radec[:30]
        if cat.shape[0] < 3:
            return 10**6
        dec0 = np.deg2rad(float(np.median(cat[:, 1])))
        cat_xy = np.column_stack(
            [np.deg2rad(cat[:, 0]) * np.cos(dec0),
             np.deg2rad(cat[:, 1])]
        ) * (180.0 / np.pi)
        return _field_screen_score(
            img_top, cat_xy,
            tol=FIELD_SCREEN_TOL, eps=FIELD_SCREEN_EPS,
        )

    def _screen_for(
        cf: Path,
        df: pd.DataFrame,
        *,
        local_hint: tuple[float, float] | None = None,
    ) -> int:
        radec = df[["ra", "dec"]].to_numpy(dtype=float)
        best = _score_cat_subset(radec)
        if best >= FIELD_SCREEN_MIN_HITS:
            return best
        parsed = _parse_gaia_cache_radec(cf)
        if parsed is None or parsed[2] <= 1.2 or radec.shape[0] <= 30:
            return best
        # Wide-cone caches (>1.2 deg, e.g. 1.8 deg NGC 7023) pack 4x area, so
        # only ~3 of top-30 catalog stars fall inside a Seestar FOV.  Probe
        # 0.95-deg sub-cones (hint-centered first, then 8 overlapping offsets)
        # so true wide fields clear FIELD_SCREEN_MIN_HITS without relaxing it.
        c_ra, c_dec, c_rad = parsed
        ra_col, dec_col = radec[:, 0], radec[:, 1]
        r2_lim = 0.95 * 0.95
        centers: list[tuple[float, float]] = []
        if local_hint is not None:
            centers.append(local_hint)
        cos_d = max(math.cos(math.radians(c_dec)), 0.1)
        step = 0.55 * c_rad
        for dra, ddec in (
            (step / cos_d, 0.0), (-step / cos_d, 0.0),
            (0.0, step), (0.0, -step),
            (0.7 * step / cos_d, 0.7 * step), (-0.7 * step / cos_d, 0.7 * step),
            (0.7 * step / cos_d, -0.7 * step), (-0.7 * step / cos_d, -0.7 * step),
        ):
            centers.append(((c_ra + dra) % 360.0, max(-89.9, min(89.9, c_dec + ddec))))
        for t_ra, t_dec in centers:
            dx = ((ra_col - t_ra + 180.0) % 360.0 - 180.0) * math.cos(math.radians(t_dec))
            dy = dec_col - t_dec
            sub = radec[(dx * dx + dy * dy) <= r2_lim]
            if sub.shape[0] < 3:
                continue
            sc = _score_cat_subset(sub)
            if sc > best:
                best = sc
            if best >= FIELD_SCREEN_MIN_HITS:
                return best
        return best

    def _solve_from_files(
        files: list[Path],
        *,
        local_hint: tuple[float, float] | None = None,
        allow_below_gate_if_small: bool = False,
    ):
        scored: list[tuple[int, int, Path, pd.DataFrame]] = []
        for cf in files:
            try:
                df = pd.read_csv(cf)
                df = df[df["phot_g_mean_mag"] < 18.0]
                if len(df) < 10:
                    continue
                if "phot_g_mean_mag" in df.columns:
                    df = df.sort_values("phot_g_mean_mag", kind="stable")
                sc = _screen_for(cf, df, local_hint=local_hint)
                scored.append((sc, len(df), cf, df))
            except Exception:
                continue

        # Sort by screen hits descending, then catalog depth descending (card 101).
        scored.sort(key=lambda c: (-c[0], -c[1], str(c[2])))
        # `_field_screen_score` excludes the 3 seed stars from `img_top[:7]`, so
        # the hit ceiling is `min(7, len(img_top)) - 3` (4 for >=7 stars, smaller
        # only for tiny <7-star inputs).
        min_hits = min(FIELD_SCREEN_MIN_HITS, max(1, min(7, int(img_top.shape[0])) - 3))
        gated = [item for item in scored if item[0] >= min_hits]
        candidates = gated
        if not candidates and allow_below_gate_if_small and len(scored) <= 4:
            candidates = scored

        for _score, _depth, cf, cat_df in candidates:
            try:
                sol = solve_plate(
                    img, cat_df[["ra", "dec"]].to_numpy(), max_stars=60,
                    image_pixels=pixels,
                )
                if sol is None or len(sol.matches) < SOLVE_MIN_INLIERS:
                    continue
                # AP-32: reject dense false-field Card 101 solutions via Decoy-Poisson
                if hasattr(sol.wcs, "all_pix2world"):
                    from astrostack.celestial.wcs_check import decoy_poisson_wcs_check

                    _sky = sol.wcs.all_pix2world(pixels, 0)
                    _decoy = decoy_poisson_wcs_check(
                        _sky[:, 0],
                        _sky[:, 1],
                        cat_df["ra"].to_numpy(),
                        cat_df["dec"].to_numpy(),
                    )
                    if _decoy["verdict"] == "bad":
                        log.info(
                            "solve_stack_wcs rejected %s via Decoy-Poisson "
                            "(matched=%d chance=%.2f p=%.3g)",
                            cf.name, _decoy["matched"], _decoy["chance"], _decoy["p"],
                        )
                        continue
                return sol.wcs, float(sol.rms_arcsec), cf
            except Exception:
                continue
        return None

    all_files = list(_gaia_cache_files(cache_dir))
    # AP-33: try pre-built `.astidx` memmap indices first when hint_radec is known
    if hint_radec is not None:
        from astrostack.celestial.plate_solving.memmap_index import (
            ensure_allsky_siril_astidx,
            solve_plate_memmap,
        )

        idx_root = cache_dir if cache_dir is not None else (Path.home() / ".astrostack" / "gaia_cache")
        if cache_dir is None:
            ensure_allsky_siril_astidx(idx_root)
        astidx_files = (
            sorted(Path(idx_root).glob("*.astidx"))
            if (idx_root is not None and Path(idx_root).is_dir())
            else []
        )
        for idxf in astidx_files:
            try:
                sol = solve_plate_memmap(
                    idxf,
                    pixels,
                    intensities,
                    (int(img.shape[0]), int(img.shape[1])),
                    seed_radec=(float(hint_radec[0]), float(hint_radec[1])),
                    deadline_ms=float(deadline_ms),
                )
                if sol is not None and len(sol.matches) >= SOLVE_MIN_INLIERS:
                    return sol.wcs, float(sol.rms_arcsec), idxf
            except Exception as exc:
                import logging

                logging.getLogger(__name__).debug("solve_stack_wcs memmap %s: %s", idxf.name, exc)

    if hint_radec is not None:
        h_ra, h_dec = float(hint_radec[0]), float(hint_radec[1])
        if np.isfinite(h_ra) and np.isfinite(h_dec) and -90.0 <= h_dec <= 90.0:
            near_files: list[Path] = []
            far_files: list[Path] = []
            for cf in all_files:
                parsed = _parse_gaia_cache_radec(cf)
                if parsed is not None:
                    c_ra, c_dec, c_rad = parsed
                    if _angular_sep_deg(h_ra, h_dec, c_ra, c_dec) <= max(5.0, c_rad + 3.0):
                        near_files.append(cf)
                        continue
                far_files.append(cf)
            if near_files:
                sol = _solve_from_files(
                    near_files, local_hint=(h_ra, h_dec), allow_below_gate_if_small=True,
                )
                if sol is not None:
                    return sol
            return _solve_from_files(far_files) if far_files else None
    return _solve_from_files(all_files)


def project_catalog(wcs, shape, cache_path, mag_limit: float = 18.0):
    """All cache stars inside the frame: (x, y, mag, bp_rp) arrays (CSV, `.astidx`, or Siril `.dat`)."""
    H, W = shape[:2]
    cp = Path(cache_path) if cache_path is not None else None
    if cp is not None and cp.is_file() and cp.suffix.lower() == ".astidx":
        from astrostack.celestial.plate_solving.memmap_index import query_star_index_cone_color
        from astrostack.photometric_calib import field_geometry_from_wcs

        ra0, dec0, rad = field_geometry_from_wcs(wcs, shape[:2])
        arr = query_star_index_cone_color(cp, ra0, dec0, max(0.8, rad * 1.1), max_stars=8000)
        if arr.shape[0] == 0:
            return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        m_ok = arr[:, 2] < mag_limit
        if not np.any(m_ok):
            return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        ra_v, dec_v, mag_v, bprp_v = arr[m_ok, 0], arr[m_ok, 1], arr[m_ok, 2], arr[m_ok, 3]
        xs, ys = wcs.all_world2pix(ra_v, dec_v, 0)
        ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)
        return xs[ok], ys[ok], mag_v[ok], bprp_v[ok]
    if cp is not None and cp.is_file() and cp.suffix.lower() == ".dat":
        from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile, decode_astro_records
        from astrostack.celestial.plate_solving.memmap_index import _teff_to_bp_rp_arr
        from astrostack.photometric_calib import field_geometry_from_wcs

        ra0, dec0, rad = field_geometry_from_wcs(wcs, shape[:2])
        dec = decode_astro_records(SirilCatalogFile(cp).cone_search(ra0, dec0, max(0.8, rad * 1.1), mag_limit=mag_limit))
        if dec["ra"].size == 0:
            return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        xs, ys = wcs.all_world2pix(dec["ra"], dec["dec"], 0)
        ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)
        tf = dec.get("teff_k", np.zeros(dec["ra"].size, dtype=np.float64))
        bprp = _teff_to_bp_rp_arr(np.where(tf > 0, tf, np.nan))
        return xs[ok], ys[ok], dec["g_mag"][ok], bprp[ok]

    import pandas as pd

    df = pd.read_csv(cache_path)
    df = df[df["phot_g_mean_mag"] < mag_limit]
    if df.empty:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0)
    xs, ys = wcs.all_world2pix(df["ra"].to_numpy(), df["dec"].to_numpy(), 0)
    ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)
    bprp = df["bp_rp"].to_numpy() if "bp_rp" in df.columns else np.full(int(len(df)), np.nan)
    return (xs[ok], ys[ok], df["phot_g_mean_mag"].to_numpy()[ok], bprp[ok])


def snap_catalog_stars(lum, xs, ys, *, max_offset: float = 12.0,
                       min_peak_sigma: float = 20.0):
    """Snap blind WCS projections onto the real image stars (card 143).

    The plate fit is not the field: measured on the 20-frame Helix LP master
    (2026-01-24), the solved CD matrix was ANISOTROPIC — x 3.942"/px vs y
    3.675"/px where the optics (XPIXSZ 2.9 µm / FOCALLEN 160 mm) give
    3.740"/px on both axes — so a blind ``all_world2pix`` projection drifts
    up to ~59 px across the frame (offset slope measured 0.0273 px/px) while
    the fit's own rms only reports its inliers (5.3").  Every downstream use
    of the projection — the protect-mask stamps and the Gaia white-balance
    samples — must therefore land on a DETECTED peak, not on the raw
    projection.  A projected star whose window finds no real peak is
    DROPPED (and counted): a wrong stamp protects nothing and a wrong WB
    sample poisons the colour.

    Returns ``(xs, ys, kept, info)`` with ``info`` naming the counts and the
    measured snap offsets — the audit shows how blind the projection was.
    """
    lum = np.asarray(lum)
    finite = lum[np.isfinite(lum)]
    bg = float(np.median(finite)) if finite.size else 0.0
    mad = float(np.median(np.abs(finite - bg))) if finite.size else 0.0
    floor = min_peak_sigma * 1.4826 * mad if mad > 0 else 0.0
    win = int(max_offset)
    H, W = lum.shape[:2]
    out_x, out_y, kept = [], [], []
    offsets = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        xi, yi = int(round(float(x))), int(round(float(y)))
        x0, x1 = max(xi - win, 0), min(xi + win + 1, W)
        y0, y1 = max(yi - win, 0), min(yi + win + 1, H)
        if x1 <= x0 or y1 <= y0:
            kept.append(False)
            continue
        patch = lum[y0:y1, x0:x1]
        if not np.isfinite(patch).any():
            kept.append(False)
            continue
        jy, jx = np.unravel_index(np.nanargmax(patch), patch.shape)
        px, py = float(x0 + jx), float(y0 + jy)
        if float(patch[jy, jx]) - bg <= floor:
            kept.append(False)      # no real star here: drop, never fake it
            continue
        if float(np.hypot(px - float(x), py - float(y))) > max_offset:
            kept.append(False)      # the peak found is not THIS star
            continue
        out_x.append(px)
        out_y.append(py)
        kept.append(True)
        offsets.append(float(np.hypot(px - float(x), py - float(y))))
    info = {
        "catalog_projected": int(len(xs)),
        "catalog_snapped": int(len(out_x)),
        "catalog_dropped": int(len(xs) - len(out_x)),
        "snap_offset_median_px": (round(float(np.median(offsets)), 2)
                                  if offsets else None),
        "snap_max_offset_px": float(max_offset),
    }
    return (np.asarray(out_x, dtype=float), np.asarray(out_y, dtype=float),
            np.asarray(kept, dtype=bool), info)


def build_star_mask(shape, xs, ys, mags) -> np.ndarray:
    """Per-star gaussian stamps, radius grows with brightness."""
    H, W = shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)
    for x, y, m in zip(xs, ys, mags):
        r = 4.0 + max(0.0, (16.0 - m)) * 1.2
        x0, x1 = max(int(x - r), 0), min(int(x + r) + 1, W)
        y0, y1 = max(int(y - r), 0), min(int(y + r) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (r * 0.7) ** 2))
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], g)
    from scipy.ndimage import gaussian_filter

    mask = gaussian_filter(mask, 3.0, mode="nearest")
    return np.clip(mask * 1.5, 0, 1)


def _gauss_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 2D Gaussian smoothing (OpenCV when available, else SciPy)."""
    try:
        import cv2 as _cv2

        return _cv2.GaussianBlur(
            arr.astype(np.float32, copy=False),
            (0, 0),
            float(sigma),
            borderType=_cv2.BORDER_REFLECT101,
        )
    except Exception:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr, float(sigma), mode="nearest")


def _atrous_smooth_1d(arr: np.ndarray, step: int) -> np.ndarray:
    """Separable 1D à-trous B3-spline [1, 4, 6, 4, 1]/16 with step dilation."""
    h, w = arr.shape
    py = 2 * step
    p = np.pad(arr, ((py, py), (0, 0)), mode="edge")
    y = (
        0.0625 * (p[:h] + p[4 * step : 4 * step + h])
        + 0.25 * (p[step : step + h] + p[3 * step : 3 * step + h])
        + 0.375 * p[2 * step : 2 * step + h]
    )
    p2 = np.pad(y, ((0, 0), (py, py)), mode="edge")
    return (
        0.0625 * (p2[:, :w] + p2[:, 4 * step : 4 * step + w])
        + 0.25 * (p2[:, step : step + w] + p2[:, 3 * step : 3 * step + w])
        + 0.375 * p2[:, 2 * step : 2 * step + w]
    )


def recurrence_map(lum: np.ndarray) -> tuple[np.ndarray, float]:
    """Photon-recurrence detection: pixels persistently above the LOCAL
    background by 2.8 sigma (stacking depth makes this the photon-hit
    frequency test — no catalog needed)."""
    L = np.asarray(lum, dtype=np.float32)
    Ls = _gauss_2d(L, 1.0)
    try:
        import cv2 as _cv2

        bg_local = _cv2.boxFilter(L, -1, (51, 51), borderType=_cv2.BORDER_REPLICATE)
    except Exception:
        from scipy.ndimage import uniform_filter

        bg_local = uniform_filter(L, 51, mode="nearest")
    dev = Ls - bg_local
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None:
        med_d, mad_d = _rs.median_mad_f32_rs(np.ascontiguousarray(dev, dtype=np.float32))
        if np.isfinite(med_d):
            thr_in = 2.5 * max(float(mad_d), 1e-6)
            inl_arr = np.where(np.isfinite(dev) & (np.abs(dev - float(med_d)) <= thr_in), dev, np.nan)
            _m_i, _s_i = _rs.median_mad_f32_rs(np.ascontiguousarray(inl_arr, dtype=np.float32))
            noise = float(_s_i) if np.isfinite(_m_i) else max(float(mad_d), 1e-6)
        else:
            noise = 1.0
    else:
        fin = np.isfinite(dev)
        vals = dev[fin]
        if vals.size:
            med_d = float(np.median(vals))
            mad_d = 1.4826 * float(np.median(np.abs(vals - med_d)))
            inliers = vals[np.abs(vals - med_d) <= 2.5 * max(mad_d, 1e-6)]
            noise = (
                1.4826 * float(np.median(np.abs(inliers - float(np.median(inliers)))))
                if inliers.size
                else max(mad_d, 1e-6)
            )
        else:
            noise = 1.0
    det = (dev > 2.8 * max(noise, 1e-6)).astype(np.float32)
    det = _gauss_2d(det, 2.0)
    return np.clip(det * 3.0, 0, 1).astype(np.float32), float(noise)


def build_protect_mask(lum: np.ndarray, wcs=None, cache_path=None) -> tuple[np.ndarray, dict]:
    """Combined protect mask: photon recurrence  OR  catalog stars."""
    det, noise = recurrence_map(lum)
    info: dict = {"recurrence_noise_sigma": noise}
    mask = det.copy()
    if wcs is not None and cache_path is not None:
        xs, ys, mags, _bprp = project_catalog(wcs, lum.shape, cache_path)
        if len(xs) >= 10:
            # card 143: snap the BLIND projection onto real image peaks —
            # the fit's CD matrix was measured anisotropic (up to ~59 px of
            # drift), so an un-snapped stamp protects the wrong pixels.
            xs, ys, kept, snap_info = snap_catalog_stars(lum, xs, ys)
            mags = mags[kept]
            cat = build_star_mask(lum.shape, xs, ys, mags) if len(xs) else np.zeros_like(det)
            mask = np.maximum(mask, cat)
            info["catalog_stars"] = int(len(xs))
            info.update(snap_info)
    info["coverage_pct"] = float(100 * (mask > 0.3).mean())
    return mask, info


def white_balance_from_catalog(rgb: np.ndarray, wcs, cache_path,
                               mag_limit: float = 12.5):
    """Multiplicative WB from Gaia WHITE stars (BP-RP 0.5-0.9).

    Gains normalise white stars to neutral; nebula channel ratios scale
    photometrically (G normalised to 1).  Returns (rgb, gains, n_used).
    """
    H, W = rgb.shape[:2]
    xs, ys, mags, bprp = project_catalog(wcs, rgb.shape, cache_path,
                                         mag_limit=mag_limit)
    G = rgb[..., 1]
    # card 143: snap the BLIND projection onto real peaks before sampling —
    # the old ±8 px argmax trusted the fit, which was measured off by up to
    # ~59 px across the frame (anisotropic CD scale).
    xs, ys, kept, _snap = snap_catalog_stars(G, xs, ys)
    bprp = bprp[kept]
    # finite-safe: NaN edges must not poison the sky estimate (card 67)
    bgG = float(np.nanmedian(G)) if np.isfinite(G).any() else 0.0
    samples = []
    img_max = float(np.nanmax(rgb)) if np.isfinite(rgb).any() else 0.0
    sat_cut = 48000.0 if img_max > 50000.0 else float("inf")
    for x, y, c in zip(xs, ys, bprp):
        if not np.isfinite(c) or not (0.5 <= c <= 0.9):
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < 12 or yi < 12 or xi > W - 13 or yi > H - 13:
            continue
        # card 153 (user audit 2026-11-24): the colour must come from the
        # SKY-SUBTRACTED star signal (aperture minus local annulus), never
        # from raw pixels that still carry the ~1200-ADU pedestal.  The old
        # raw 5x5 medians diluted a real 10-15 % colour signal about 50x
        # ((1200+20)/(1200+23) = 0.9975) so the gains read as identity and
        # the WB was a no-op wearing a measurement's clothes.
        big = rgb[yi - 11:yi + 12, xi - 11:xi + 12]
        if big.shape != (23, 23, 3) or not np.isfinite(big).all():
            continue
        yy, xx = np.mgrid[yi - 11:yi + 12, xi - 11:xi + 12]
        rr = np.hypot(yy - yi, xx - xi)
        annulus = (rr >= 6.0) & (rr <= 11.0)
        aperture = rr <= 2.5
        if int(annulus.sum()) < 20 or int(aperture.sum()) < 5:
            continue
        if float(np.max(big[aperture])) >= sat_cut:
            continue  # skip saturated/clipped cores (e.g. HD 200775 in NGC 7023)
        sky_c = [float(np.median(big[..., ch][annulus])) for ch in range(3)]
        sig = [float(np.median(big[..., ch][aperture])) - sky_c[ch]
               for ch in range(3)]
        if not np.isfinite(sig).all() or min(sig) <= 0:
            continue                       # no real signal across all 3 channels
        samples.append((float(c), sig))
    if len(samples) < 3:
        return rgb, (1.0, 1.0, 1.0), len(samples)
    # Prefer tighter solar-white stars (0.50..0.80) when >= 5 exist to reduce
    # interstellar dust reddening bias (E(B-V) in dusty fields like NGC 7023).
    core_samples = [s for c_val, s in samples if c_val <= 0.80]
    used = core_samples if len(core_samples) >= 5 else [s for _, s in samples]
    arr_s = np.asarray(used, dtype=np.float64)
    # Per-star normalized G/R and G/B ratios, bounded against dust reddening
    gr = float(np.clip(np.nanmedian(arr_s[:, 1] / np.maximum(arr_s[:, 0], 1e-6)), 0.75, 1.20))
    gb = float(np.clip(np.nanmedian(arr_s[:, 1] / np.maximum(arr_s[:, 2], 1e-6)), 0.75, 1.20))
    gains = (gr, 1.0, gb)
    out = rgb.copy()
    for c, g in ((0, gains[0]), (2, gains[2])):
        out[..., c] = rgb[..., c] * g
    return out, (float(gains[0]), 1.0, float(gains[2])), len(used)


def guided_finish_pass(rgb: np.ndarray, protect: np.ndarray) -> np.ndarray:
    """3-scale Starlet luminance shrink + chroma smoothing OUTSIDE protect mask.

    NaN-is-a-state handling (the star_integrity lesson, 2026-11-16): a real
    stacked master carries NaN where no input frame covered the pixel, and
    one non-finite sample poisons ``np.median`` below -> ``sig = NaN`` ->
    ``delta`` NaN EVERYWHERE -> the caller used to write an all-zero
    finish artifact from it (caught by the AP-8 self-check on its first
    day, card 67).  Non-finite pixels are therefore filled with their
    channel's finite median for the math and restored to NaN at the end —
    the state is preserved, the statistics are finite-safe.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    bad = ~np.isfinite(rgb).all(axis=2)
    if bad.any():
        rgb = rgb.copy()
        for c in range(3):
            ch = rgb[..., c]
            vals = ch[np.isfinite(ch)]
            fill = float(np.median(vals)) if vals.size else 0.0
            ch[bad] = fill
    L = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    inv = protect < 0.3
    c_cur = L
    delta = np.zeros_like(L, dtype=np.float32)
    # 2-scale Starlet wavelet shrink (step 1 & step 2) outside `protect`:
    # cleans 1-2 px salt/pepper and 2-4 px Bayer grain without widening FWHM.
    _rs_g = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs_g = get_finish_rust()
    except Exception:
        _rs_g = None
    if int(inv.sum()) > 100:
        for step, k_thr, amount in ((1, 3.0, 0.70), (2, 2.3, 1.0)):
            c_next = _atrous_smooth_1d(c_cur, step)
            w = c_cur - c_next
            if _rs_g is not None:
                _wm, _ws = _rs_g.median_mad_f32_rs(
                    np.ascontiguousarray(np.where(inv, w, np.nan), dtype=np.float32)
                )
                sig = float(_ws) if np.isfinite(_ws) else 0.0
            else:
                wi = w[inv]
                med_w = float(np.median(wi))
                sig = 1.4826 * float(np.median(np.abs(wi - med_w)))
            shrink = np.sign(w) * np.maximum(np.abs(w) - k_thr * sig, 0.0)
            delta += np.float32(amount) * (shrink - w)
            c_cur = c_next
    out = rgb.copy()
    mask_sky = (1.0 - protect).astype(np.float32)
    for c in range(3):
        out[..., c] += delta * mask_sky
    for c in (0, 2):
        ch = out[..., c] - out[..., 1]
        sm = _gauss_2d(ch, 3.0)
        out[..., c] = out[..., 1] + protect * ch + mask_sky * sm
    if bad.any():
        out[bad] = np.nan  # restore the state; the caller decides the fill
    return out
