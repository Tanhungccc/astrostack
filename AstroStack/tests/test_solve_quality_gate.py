"""Card 101 — the plate-solve file-selection gate + the asterism pre-screen.

Measured anatomy (the real 20-frame Helix LP master, all 106 cached
fields): EVERY cache file "solves" the image — the false positives carry
4-8 inlier matches (median 5, piling on solve_plate's min_matches=4
floor) while the true field and its overlapping neighbours carry 13-34.
The old loop returned the FIRST file with any solution, so the
alphabetically-first cache file (RA 185 for a RA 337 image) fed the
guided finish's protect mask and the WB's white stars.

Locked here:
- a low-inlier solution is SKIPPED and the scan continues (decoy-first);
- the gate boundary is SOLVE_MIN_INLIERS (9 rejected, 10 accepted);
- all-low-inlier input yields NO solve (the named fallback);
- the pre-screen scores a consistent field through any similarity
  above the accept floor (the 90/90 wrong-field rejection lives in the
  card-101 anatomy probe; a uniform-random decoy is a harder case than
  any real wrong field and may pass the screen — the gate then kills it,
  which the decoy-first test pins).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from astrostack.celestial.plate_solving.triangle import PlateSolution
from astrostack.finish_guided import SOLVE_MIN_INLIERS, solve_stack_wcs


def _lum_with_stars(h=256, w=256, n=12, seed=11):
    rng = np.random.default_rng(seed)
    lum = np.full((h, w), 100.0, dtype=np.float32) + rng.normal(
        0, 2.0, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(n):
        cy, cx = rng.uniform(20, h - 20), rng.uniform(20, w - 20)
        lum += (800.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
                ).astype(np.float32)
    return lum


def _file_key(name: str) -> float:
    return float(abs(hash(name)) % 1000)


def _cache_file(tmp: Path, name: str, rows: int = 30) -> None:
    rng = abs(hash(name)) % (2 ** 32)
    r = np.random.default_rng(rng)
    lines = ["phot_g_mean_mag,ra,dec"]
    for i in range(rows):
        lines.append(
            f"{8.0 + 0.1 * i},{_file_key(name) + r.uniform(0, 1e-3)},"
            f"{-10.0 + r.uniform(0, 1)}"
        )
    (tmp / name).write_text("\n".join(lines), encoding="utf-8")


def _solution(n_inliers: float) -> PlateSolution:
    from astropy.wcs import WCS

    return PlateSolution(
        wcs=WCS(naxis=2),
        matches=tuple(range(int(n_inliers))),
        rms_arcsec=0.1,
        confidence=0.5,
    )


def _patch_solve_plate(monkeypatch, by_file: dict):
    """Fake solve_plate keyed on the catalogue's own coordinates (the
    scan reads every file before matching — card 101's scored ordering).
    The pre-screen is disabled so these tests pin the SELECTION GATE."""
    from astrostack.celestial import plate_solving
    import astrostack.finish_guided as fg

    keys = {_file_key(name): sol for name, sol in by_file.items()}

    def fake(img, catalog, max_stars=60, image_pixels=None, **kw):
        key = round(float(np.asarray(catalog)[0, 0]))
        return keys.get(float(key), _solution(0))

    monkeypatch.setattr(plate_solving, "solve_plate", fake)
    monkeypatch.setattr(fg, "_field_screen_score", lambda *a, **k: 100)


def test_decoy_first_file_is_skipped_and_the_true_field_wins(monkeypatch, tmp_path):
    _cache_file(tmp_path, "gaia_100.0_10.0_1.0_12.0.csv")   # alphabetically first
    _cache_file(tmp_path, "gaia_200.0_10.0_1.0_12.0.csv")   # the "true" field
    _patch_solve_plate(monkeypatch, {
        "gaia_100.0_10.0_1.0_12.0.csv": _solution(5),        # false positive
        "gaia_200.0_10.0_1.0_12.0.csv": _solution(34),       # true field
    })
    res = solve_stack_wcs(_lum_with_stars(), cache_dir=tmp_path)
    assert res is not None
    wcs, rms, cf = res
    assert Path(cf).name == "gaia_200.0_10.0_1.0_12.0.csv"


def test_gate_boundary_is_solve_min_inliers(monkeypatch, tmp_path):
    assert SOLVE_MIN_INLIERS == 10
    _cache_file(tmp_path, "gaia_100.0_10.0_1.0_12.0.csv")
    _cache_file(tmp_path, "gaia_200.0_10.0_1.0_12.0.csv")

    # 9 inliers: rejected -> the scan continues -> the second file wins
    _patch_solve_plate(monkeypatch, {
        "gaia_100.0_10.0_1.0_12.0.csv": _solution(SOLVE_MIN_INLIERS - 1),
        "gaia_200.0_10.0_1.0_12.0.csv": _solution(SOLVE_MIN_INLIERS),
    })
    res = solve_stack_wcs(_lum_with_stars(), cache_dir=tmp_path)
    assert res is not None and Path(res[2]).name.startswith("gaia_200")

    # exactly at the gate: the FIRST file is accepted
    _patch_solve_plate(monkeypatch, {
        "gaia_100.0_10.0_1.0_12.0.csv": _solution(SOLVE_MIN_INLIERS),
        "gaia_200.0_10.0_1.0_12.0.csv": _solution(100),
    })
    res = solve_stack_wcs(_lum_with_stars(), cache_dir=tmp_path)
    assert res is not None and Path(res[2]).name.startswith("gaia_100")


def test_all_low_inlier_solutions_yield_no_solve(monkeypatch, tmp_path):
    _cache_file(tmp_path, "gaia_100.0_10.0_1.0_12.0.csv")
    _patch_solve_plate(monkeypatch, {
        "gaia_100.0_10.0_1.0_12.0.csv": _solution(8),   # the measured false ceiling
    })
    assert solve_stack_wcs(_lum_with_stars(), cache_dir=tmp_path) is None


def test_pre_screen_scores_a_consistent_field_through_a_similarity():
    """The screen's contract (card 101 §3): a field whose stars share the
    image's asterisms through ANY rotation/scale/shift scores at or above
    the accept floor."""
    from astrostack.finish_guided import (
        FIELD_SCREEN_EPS, FIELD_SCREEN_MIN_HITS, FIELD_SCREEN_TOL,
        _field_screen_score,
    )

    rng = np.random.default_rng(5)
    img = rng.uniform(30, 220, (12, 2))
    for angle, scale, shift in ((0.6, 2.3, (1200.0, -400.0)),
                                (-1.2, 0.4, (-80.0, 55.0)),
                                (0.0, 1.0, (0.0, 0.0))):
        rot = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]]) * scale
        cat_true = img @ rot.T + np.asarray(shift)
        score = _field_screen_score(
            img, cat_true, tol=FIELD_SCREEN_TOL, eps=FIELD_SCREEN_EPS)
        assert score >= FIELD_SCREEN_MIN_HITS, (angle, scale, score)


def test_solve_stack_wcs_hint_radec_prioritizes_near_and_falls_back(tmp_path, monkeypatch):
    """Hint RA/DEC tries near catalogs first and falls back 100% if none solve."""
    from types import SimpleNamespace
    import astrostack.finish_guided as fg
    import astrostack.registration.star_alignment as sa
    import astrostack.celestial.plate_solving as ps

    near = tmp_path / "gaia_337.7700_-20.7000_0.900_18.0.csv"
    far = tmp_path / "gaia_56.7500_24.1100_0.900_18.0.csv"
    rows = "ra,dec,phot_g_mean_mag\n" + "\n".join(
        f"{10.0 + i * 0.01},{10.0 + i * 0.01},12.0" for i in range(15)
    )
    near.write_text(rows, encoding="utf-8")
    far.write_text(rows, encoding="utf-8")

    monkeypatch.setattr(
        sa, "detect_stars",
        lambda *a, **kw: [SimpleNamespace(x=10.0 + i, y=10.0 + i, intensity=100.0 - i) for i in range(5)],
    )
    tried: list[str] = []

    def fake_solve(img, cat, **kw):
        tried.append("called")
        # Succeed only on the second file when testing fallback, else on first
        if len(tried) == 1 and fail_first[0]:
            return None
        return SimpleNamespace(wcs="WCS_OK", rms_arcsec=0.5, matches=[1] * 20)

    monkeypatch.setattr(ps, "solve_plate", fake_solve)

    # Case 1: hint near 'near' -> solves on near without touching far
    fail_first = [False]
    tried.clear()
    res = fg.solve_stack_wcs(np.zeros((32, 32), dtype=np.float32), cache_dir=tmp_path, hint_radec=(337.77, -20.71))
    assert res is not None and res[2] == near and len(tried) == 1

    # Case 2: hint near 'near' but near fails -> 100% fallback to 'far'
    fail_first = [True]
    tried.clear()
    res2 = fg.solve_stack_wcs(np.zeros((32, 32), dtype=np.float32), cache_dir=tmp_path, hint_radec=(337.77, -20.71))
    assert res2 is not None and res2[2] == far and len(tried) == 2