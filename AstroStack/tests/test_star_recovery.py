"""Star-recovery tests: suppressed-star frames must not lose their stars.

Scenario (mirrors the measured Seestar behaviour): a star pixel is bright in
only ~12% of frames; a mean/sigma stack erases it; the recovery pass blends
the max-projection excess back in.  A single-frame hot pixel must NOT be
blended (despike).

Both master layouts are covered: cfa-split super-pixel planes (3, H/2, W/2)
and registered full-resolution RGB (3, H, W) from ``--register-grbg`` runs,
with ``master_layout="auto"`` detection.

With ``psf_sharp=True`` (default) the recovery is PSF-shaped: the recovered
star must be a single compact source at the right position and amplitude
(peak within +/-30% of the injected amplitude, > 60% of the recovered flux
within 4 px of the centroid), not a fragment swarm.  ``psf_sharp=False``
keeps the legacy per-pixel blend contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.star_recovery import (
    _frame_patch_evidence,
    recover_suppressed_stars,
)


def _mosaic(value_r, value_g, value_b, star_val=0.0, hot=False):
    """GRBG mosaic (32x32) with one red-site star at (8, 9)."""
    m = np.full((32, 32), float(value_g), dtype=np.float32)
    m[0::2, 1::2] = value_r  # R sites
    m[1::2, 0::2] = value_b  # B sites
    m[8, 9] = star_val       # R site
    if hot:
        m[20, 4] = 50000.0   # single-frame hot pixel (R site)
    return m


def _grbg_fits(path: Path, mosaic: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def test_recovery_restores_suppressed_star(tmp_path):
    rng = np.random.default_rng(7)
    # intact frames are SPREAD across the sequence (random ~13% survival),
    # not a trailing block: the temporal gates (spread / median gap) must
    # not reject a star whose detections happen to be consecutive.
    n_frames, intact = 40, {3, 17, 24, 31, 39}
    paths = []
    for i in range(n_frames):
        if i in intact:
            # intact frame: star at 4000 ADU
            m = _mosaic(1200, 1200, 1200, star_val=4000.0) + rng.normal(0, 5, (32, 32)).astype(np.float32)
        else:
            # suppressed frame: star eaten, only noise remains
            m = _mosaic(1200, 1200, 1200) + rng.normal(0, 5, (32, 32)).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m.astype(np.float32))
        paths.append(p)

    # mean stack = the "erased" master the way sigma-clip leaves it,
    # converted to the same (3,H/2,W/2) plane layout as the recovery input
    from astrostack.cfa import split_cfa_planes

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    mean_mosaic = cube.mean(axis=0)
    planes = split_cfa_planes(mean_mosaic, "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)

    # star flux before: near background
    py, px = 4, 4  # plane coords of mosaic (8, 9)
    before = float(mean[0, py, px])
    assert before < 1400, f"precondition: mean stack should be star-less, got {before}"

    stats = recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=4)
    after = fits.getdata(mean_path).astype(np.float32)

    recovered = float(after[0, py, px])
    assert recovered > 3000, f"star not recovered: {recovered:.0f}"
    # background pixels untouched (outside the star's fit/blend patch:
    # plane (4,4) with half-size 8 covers rows/cols 0..12)
    assert abs(float(after[0, 14, 2]) - float(mean[0, 14, 2])) < 1e-3
    assert abs(float(after[0, 2, 14]) - float(mean[0, 2, 14])) < 1e-3
    assert stats["sources"] > 0
    assert stats["n_stars"] >= 1
    assert stats["psf_model"] in ("moffat", "gaussian")
    hdr = fits.getheader(mean_path)
    assert hdr["STARREC"] is True
    assert hdr["STARNSRC"] == stats["n_stars"]


def test_despike_single_hot_pixel_not_blended(tmp_path):
    rng = np.random.default_rng(11)
    paths = []
    for i in range(12):
        m = _mosaic(1200, 1200, 1200)
        if i == 0:
            m = m + 0  # hot pixel only in frame 0
            m[20, 4] = 50000.0
        m = m + rng.normal(0, 5, (32, 32)).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m.astype(np.float32))
        paths.append(p)

    from astrostack.cfa import split_cfa_planes

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)

    recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=2)
    after = fits.getdata(mean_path).astype(np.float32)
    py, px = 10, 2  # plane coords of mosaic (20, 4)
    hot_after = float(after[0, py, px])
    # a one-frame spike must be despiked: recovery must not lift it far
    assert hot_after < 1200 + 100, f"hot pixel was blended in: {hot_after:.0f}"


def test_cli_stack_with_star_recovery(tmp_path, capsys):
    """End-to-end: stack --cfa-split --star-recovery blends suppressed stars
    and stamps STARREC."""
    from astrostack.cli import main

    rng = np.random.default_rng(3)
    indir = tmp_path / "in"
    indir.mkdir()
    paths = []
    intact = {0, 5, 11}
    for i in range(12):
        if i in intact:
            m = _mosaic(1200, 1200, 1200, star_val=4000.0)
        else:
            m = _mosaic(1200, 1200, 1200)
        m = (m + rng.normal(0, 5, (32, 32))).astype(np.float32)
        p = indir / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    out = tmp_path / "stack.fits"
    rc = main([
        "stack", str(indir), str(out),
        "--cfa-split", "--star-recovery", "--star-recovery-min-frames", "2",
        "--star-recovery-min-color-planes", "1",
        "--device", "cpu", "--overwrite",
    ])
    assert rc == 0
    hdr = fits.getheader(out)
    assert hdr.get("STARREC") is True
    assert hdr.get("STARNCON") == 1
    data = fits.getdata(out).astype(np.float32)
    # star site (mosaic 8,9 -> plane 4,4 in R plane) must be lifted above bg
    assert float(data[0, 4, 4]) > float(np.median(data[0])) + 500


def _mosaic64(value_r, value_g, value_b, star_val=0.0, star_y=16, star_x=17):
    """GRBG mosaic (64x64) with one red-site star at (star_y, star_x)."""
    m = np.full((64, 64), float(value_g), dtype=np.float32)
    m[0::2, 1::2] = value_r  # R sites (even row, odd col)
    m[1::2, 0::2] = value_b  # B sites
    m[star_y, star_x] = star_val     # R site
    return m


def test_recovery_restores_suppressed_star_registered_rgb(tmp_path):
    """Registered path: a full-resolution (3, H, W) RGB master (mean of
    debayered frames, the erased-star analogue) gets its star back with
    master_layout auto-detected; a single-frame hot pixel stays rejected."""
    from astrostack.cfa import debayer_any_pattern

    rng = np.random.default_rng(23)
    paths = []
    intact = {1, 7, 11}
    for i in range(12):
        if i in intact:
            m = _mosaic64(1200, 1200, 1200, star_val=4000.0)
        else:
            m = _mosaic64(1200, 1200, 1200)
        if i == 0:
            m = m.copy()
            m[40, 21] = 50000.0  # hot pixel, this frame only (R site)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    # master = mean of debayered frames: registered (3, 64, 64) channels-first
    debayered = np.stack(
        [debayer_any_pattern(fits.getdata(p).astype(np.float32), "GRBG")
         for p in paths]
    )
    mean = debayered.mean(axis=0).transpose(2, 0, 1).astype(np.float32)
    mean_path = tmp_path / "master_rgb.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)

    bg = float(np.median(mean[0]))
    # star site (16, 17) is an R site: same coords in the R plane
    before = float(mean[0, 16, 17])
    assert before < bg + 900, (
        f"precondition: master star should be mostly erased, got {before:.0f}"
    )
    hot_before = float(mean[0, 40, 21])
    assert hot_before > bg + 3000, (
        "precondition: the one hot frame leaks into the mean master"
    )

    stats = recover_suppressed_stars(
        mean_path, paths, cfa_pattern="GRBG", master_layout="auto", workers=4
    )
    assert stats["master_layout"] == "rgb"
    assert stats["n_frames"] == 12
    assert stats["sources"] > 0

    after = fits.getdata(mean_path).astype(np.float32)
    bg_after = float(np.median(after[0]))
    recovered = float(after[0, 16, 17])
    assert recovered > bg_after + 500, f"star not recovered: {recovered:.0f}"
    # hot pixel: the second-max statistic sees only clean frames there, so
    # the recovery must not lift it beyond what the master already holds
    assert abs(float(after[0, 40, 21]) - hot_before) < 1e-3
    # background untouched outside the mask
    assert abs(float(after[0, 2, 2]) - float(mean[0, 2, 2])) < 1e-3
    hdr = fits.getheader(mean_path)
    assert hdr["STARREC"] is True
    assert hdr["STARNSRC"] == stats["n_stars"]
    assert stats["n_stars"] >= 1
    assert stats["psf_model"] in ("moffat", "gaussian")


def test_cli_stack_registered_with_star_recovery(tmp_path):
    """End-to-end smoke: a registered RGB stack (--register-grbg, no
    --cfa-split) with --star-recovery auto-detects the rgb layout and
    stamps STARREC + the audit sidecar.  (The registered-evidence
    position contract is exercised deterministically in
    ``test_registered_evidence_recovers_star_at_true_position``; on flat
    synthetic mosaics the phase-correlation registration is noise-driven,
    so no star-placement assertion belongs here.)"""
    from astrostack.cli import main

    rng = np.random.default_rng(9)
    indir = tmp_path / "in"
    indir.mkdir()
    for i in range(12):
        m = _mosaic64(1200, 1200, 1200)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        _grbg_fits(indir / f"f{i}.fit", m)

    out = tmp_path / "stack.fits"
    rc = main([
        "stack", str(indir), str(out),
        "--register-grbg", "--cfa-pattern", "GRBG",
        "--star-recovery", "--star-recovery-min-color-planes", "1",
        "--device", "cpu", "--overwrite",
    ])
    assert rc == 0
    hdr = fits.getheader(out)
    assert hdr.get("STARREC") is True
    data = fits.getdata(out).astype(np.float32)
    assert data.shape == (3, 64, 64)
    # The sidecar audit artifact exists.
    sidecar = tmp_path / "stack_starrrec.json"
    assert sidecar.exists()
    import json as _json

    payload = _json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["requested"] is True
    assert payload["version"] == "2-minimal"


def test_registered_evidence_recovers_star_at_true_position(tmp_path):
    """Card 50 T2-core: with registration estimates supplied, recovery
    measures evidence on frames warped into the master reference frame, so
    a suppressed star is recovered at its TRUE master-frame position (the
    S3 class: raw evidence would have found it at the raw-cell position and
    placed a phantom)."""
    from astrostack.cfa import RegistrationEstimate, debayer_any_pattern
    from astrostack.star_recovery import _warp_planes_to_master

    rng = np.random.default_rng(13)
    target = (31, 33)
    translations = {
        0: (0.0, 0.0),
        1: (-6.0, 4.0),
        2: (5.0, -7.0),
        3: (-3.0, -5.0),
        4: (8.0, 6.0),
        5: (8.0, 6.0),
        6: (-7.0, -2.0),
        7: (4.0, 9.0),
        8: (-9.0, 3.0),
        9: (-4.0, 8.0),
        10: (3.0, -6.0),
        11: (-5.0, 5.0),
    }
    survivors = {1, 5, 9}
    n_frames = 12
    paths = []
    warped = []
    for i in range(n_frames):
        m = np.full((64, 64), 1000.0, dtype=np.float32)
        m[0::2, 1::2] = 1150.0  # R sites -> mild channel bias
        m[1::2, 0::2] = 1050.0  # B sites
        tx, ty = translations[i]
        if i in survivors:
            # Star sits at source (target + shift): after the warp it lands
            # exactly on ``target`` in the master frame.
            m[target[0] + int(round(ty)), target[1] + int(round(tx))] = 4000.0
        m = (m + rng.normal(0, 2, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)
        rgb = debayer_any_pattern(m, "GRBG")  # (H,W,3)
        planes = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
        source_map = np.asarray(
            ((1.0, 0.0, tx), (0.0, 1.0, ty)), dtype=np.float32
        )
        warped.append(_warp_planes_to_master(planes, source_map))
    master = np.mean(np.stack(warped), axis=0).astype(np.float32)
    master_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=master).writeto(master_path)

    estimates = []
    for i in range(n_frames):
        tx, ty = translations[i]
        estimates.append(
            RegistrationEstimate(
                source_map=(
                    (1.0, 0.0, tx),
                    (0.0, 1.0, ty),
                ),
                response=1.0,
                method="TRANSLATION",
                dx=-tx,
                dy=-ty,
            )
        )
    stats = recover_suppressed_stars(
        master_path,
        paths,
        cfa_pattern="GRBG",
        cross_frame_min=2,
        min_color_planes=1,
        registrations=estimates,
        workers=4,
    )
    assert stats["n_stars"] >= 1, stats
    assert stats["sources"] > 0
    assert stats["scale_mismatch_detected"] is False
    # Position sidecar: blended star must be within 1.5 px of the true
    # master-frame position (falsification gate clause i).
    assert "sidecar" in stats
    payload = json.loads(Path(stats["sidecar"]).read_text(encoding="utf-8"))
    positions = payload["positions"]
    assert positions, payload
    y, x = positions[0]["y"], positions[0]["x"]
    assert (y - target[0]) ** 2 + (x - target[1]) ** 2 <= 1.5 ** 2
    # Flux sanity: amplitude blend is bounded (no ×1108 window-sum path).
    amps = [a for _c, a in positions[0]["planes"]]
    assert max(amps) < 3.0 * 4000.0


def test_raw_evidence_mismatch_raises_loud(tmp_path):
    """Card 50 S1: raw evidence on a different scale than the master (the
    bias pedestal case) must fail loud instead of silently recovering
    nothing."""
    rng = np.random.default_rng(5)
    paths = []
    for i in range(12):
        m = np.full((32, 32), 1200.0, dtype=np.float32)
        m[0::2, 1::2] = 1300.0
        m[1::2, 0::2] = 1100.0
        m = (m + rng.normal(0, 3, (32, 32))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)
    # Calibrated master: bias-subtracted (the raw frames keep the pedestal).
    master_r = np.full((16, 16), 182.0, dtype=np.float32)
    master_g = np.full((16, 16), 120.0, dtype=np.float32)
    master_b = np.full((16, 16), 80.0, dtype=np.float32)
    master_path = tmp_path / "master.fits"
    fits.PrimaryHDU(
        data=np.stack([master_r, master_g, master_b])
    ).writeto(master_path)
    with pytest.raises(Exception) as excinfo:
        recover_suppressed_stars(
            master_path, paths, cfa_pattern="GRBG", workers=4
        )
    assert "scale" in str(excinfo.value).lower() or "normalize" in str(
        excinfo.value
    ).lower()


def test_world_to_pixel_typed_failures():
    """Card 50 S4: a structural WCS absence raises WcsMappingError; a
    per-coordinate conversion miss is benign (None)."""
    from astrostack.star_recovery import (
        WcsMappingError,
        _world_to_pixel,
    )

    empty_header = fits.Header()
    with pytest.raises(WcsMappingError):
        _world_to_pixel(10.0, 20.0, None, empty_header)
    # A minimal WCS header maps a position; off-frame coordinate may
    # produce NaN (benign None) or a number — must not raise.
    import astropy.wcs as pywcs

    wcs = pywcs.WCS(naxis=2)
    wcs.wcs.crpix = [16.0, 16.0]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [-0.01, 0.01]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    # Parsing WCS from a header with the required keywords gives a mapping.
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = 16.0
    hdr["CRPIX2"] = 16.0
    hdr["CD1_1"] = -0.01
    pix = _world_to_pixel(0.0, 0.0, None, hdr)
    assert pix is None or len(pix) == 2


def test_master_layout_contradiction_raises(tmp_path):
    """An explicit master_layout that contradicts the shapes must fail loudly
    instead of silently blending nothing."""
    p = tmp_path / "f0.fit"
    _grbg_fits(p, _mosaic64(1200, 1200, 1200))

    rgb_master = tmp_path / "rgb_master.fits"
    fits.PrimaryHDU(data=np.zeros((3, 64, 64), np.float32)).writeto(rgb_master)
    split_master = tmp_path / "split_master.fits"
    fits.PrimaryHDU(data=np.zeros((3, 32, 32), np.float32)).writeto(split_master)

    with pytest.raises(ValueError, match="contradicts"):
        recover_suppressed_stars(
            rgb_master, [p], cfa_pattern="GRBG", master_layout="cfa-split"
        )
    with pytest.raises(ValueError, match="contradicts"):
        recover_suppressed_stars(
            split_master, [p], cfa_pattern="GRBG", master_layout="rgb"
        )
    with pytest.raises(ValueError, match="master_layout"):
        recover_suppressed_stars(
            rgb_master, [p], cfa_pattern="GRBG", master_layout="planar"
        )


def _add_r_star(mosaic: np.ndarray, amp: float, cy: int, cx: int,
                sigma: float = 2.4) -> None:
    """Add a Gaussian star (peak ``amp``) sampled at the R sites only.

    (cy, cx) must be an R site (even row, odd col).  At the 2-px mosaic site
    spacing this is a well-sampled sigma = sigma/2 PSF in the R plane.
    """
    yy, xx = np.mgrid[0 : mosaic.shape[0], 0 : mosaic.shape[1]].astype(np.float32)
    psf = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma)))
    sites = np.zeros(mosaic.shape, dtype=bool)
    sites[0::2, 1::2] = True
    mosaic[sites] += psf[sites]


def test_psf_sharp_recovery_compact_and_accurate(tmp_path):
    """psf_sharp=True: each suppressed star comes back as one compact
    PSF-shaped source at the right amplitude — not a fragment swarm.

    (a) recovered peak within +/-30% of the injected amplitude;
    (b) > 60% of the star's recovered flux within 4 px of its centroid and
        > 95% of ALL recovered flux near the injected stars;
    (c) a single-frame hot pixel is rejected bit-for-bit;
    (d) background outside the blended patches stays bit-identical.
    """
    from astrostack.cfa import split_cfa_planes

    rng = np.random.default_rng(41)
    n_frames, intact = 20, {4, 12, 19}
    paths = []
    for i in range(n_frames):
        m = _mosaic64(1200, 1200, 1200)
        if i in intact:
            _add_r_star(m, 2800.0, 16, 17)   # plane (8, 8)
            _add_r_star(m, 1800.0, 48, 33)   # plane (24, 16)
        if i == 0:
            m[56, 9] = 50000.0               # single-frame hot pixel -> plane (28, 4)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    master = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    master_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=master).writeto(master_path)

    stats = recover_suppressed_stars(
        master_path, paths, cfa_pattern="GRBG", workers=4, psf_sharp=True
    )
    after = fits.getdata(master_path).astype(np.float32)

    assert stats["n_stars"] == 2, f"expected 2 stars, got {stats['n_stars']}"
    assert stats["psf_model"] in ("moffat", "gaussian")
    hdr = fits.getheader(master_path)
    assert hdr["STARREC"] is True
    assert hdr["STARNSRC"] == stats["n_stars"]

    bg = float(np.median(master[0]))
    excess = np.clip(after[0] - master[0], 0.0, None)
    yy, xx = np.mgrid[0:32, 0:32]
    centers = ((8, 8), 2800.0), ((24, 16), 1800.0)
    own_total = 0.0
    for (cy, cx), amp in centers:
        # (a) peak within +/-30% of the injected amplitude (max near the
        # injection, tolerant of the fitted centroid moving <= 2 px)
        near = (yy - cy) ** 2 + (xx - cx) ** 2 <= 4
        peak = float(after[0][near].max()) - bg
        assert 0.7 * amp < peak < 1.3 * amp, (
            f"recovered peak {peak:.0f} not within +/-30% of injected {amp:.0f}"
        )
        # (b) compactness around the excess centroid
        own = np.where((yy - cy) ** 2 + (xx - cx) ** 2 <= 36, excess, 0.0)
        own_total += float(own.sum())
        cy_f = float((own * yy).sum() / own.sum())
        cx_f = float((own * xx).sum() / own.sum())
        core = float(excess[(yy - cy_f) ** 2 + (xx - cx_f) ** 2 <= 16].sum())
        frac_core = core / float(own.sum())
        assert frac_core > 0.6, (
            f"star at {(cy, cx)} not compact: {frac_core:.2f} of flux within 4 px"
        )
    total = float(excess.sum())
    assert own_total / total > 0.95, (
        f"fragment swarm: only {own_total / total:.2f} of recovered flux sits "
        "near the injected stars"
    )

    # (c) the one-frame hot pixel is untouched bit-for-bit
    assert float(after[0, 28, 4]) == float(master[0, 28, 4])
    # (d) G/B planes carry no R-site stars -> fully bit-identical; every
    # changed R pixel lies within 13 px of an injected star (the widest
    # clamped patch reaches sqrt(2)*9 ~ 12.7 px)
    assert np.array_equal(after[1], master[1])
    assert np.array_equal(after[2], master[2])
    changed = after[0] != master[0]
    dist2 = np.min(
        np.stack([((yy - cy) ** 2 + (xx - cx) ** 2) for cy, cx in ((8, 8), (24, 16))]),
        axis=0,
    )
    assert not changed[dist2 > 169].any()


def _plane_with_star(cy=8, cx=41, amp=3000.0, sigma=1.6, bg=1200.0,
                     size=64):
    """Full-resolution plane with one compact Gaussian star (units of the
    plane itself — used for the per-frame verification unit tests)."""
    rng = np.random.default_rng(5)
    plane = np.full((size, size), bg, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    psf = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
    plane += psf
    return plane + rng.normal(0, 5, (size, size)).astype(np.float32)


def test_frame_patch_evidence_verifies_star_rejects_streak():
    """The cross-frame consistency gate's per-frame evidence: a compact
    roundish source (star) passes; a thin vertical streak (satellite trail)
    fails the elongation test; pure noise never reaches the z gate."""
    star = _plane_with_star()
    ok = _frame_patch_evidence(star, [(8, 41)])
    assert ok.shape == (1,) and bool(ok[0]), "star must pass per-frame evidence"

    streak = np.full((64, 64), 1200.0, dtype=np.float32)
    streak[:, 16] = 65535.0
    ok = _frame_patch_evidence(streak, [(32, 16)])
    assert ok.shape == (1,) and not bool(ok[0]), (
        "thin streak must fail per-frame evidence (elongation gate)"
    )

    rng = np.random.default_rng(9)
    noise = rng.normal(1200, 5, (64, 64)).astype(np.float32)
    ok = _frame_patch_evidence(noise, [(32, 32)])
    assert ok.shape == (1,) and not bool(ok[0]), (
        "noise must fail per-frame evidence (z gate)"
    )


def test_psf_sharp_consistency_keeps_star_and_stamps_header(tmp_path):
    """The default cross-frame gate keeps a star that shows up in >= 2
    frames (3 of 12 here), stamps STARNCON, and reports verified/raw cell
    counts."""
    from astrostack.cfa import split_cfa_planes

    rng = np.random.default_rng(77)
    n_frames, intact = 12, {1, 6, 11}
    paths = []
    for i in range(n_frames):
        m = _mosaic64(1200, 1200, 1200)
        if i in intact:
            _add_r_star(m, 2800.0, 16, 17)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    master = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    master_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=master).writeto(master_path)

    stats = recover_suppressed_stars(
        master_path, paths, cfa_pattern="GRBG", workers=4, psf_sharp=True
    )
    assert stats["cross_frame_min"] == 2
    assert stats["n_stars"] == 1
    assert stats["verified_cells"] == [1, 0, 0]
    assert stats["raw_cells"] == [1, 0, 0]
    hdr = fits.getheader(master_path)
    assert hdr["STARNCON"] == 1
    assert hdr["STARNSRC"] == 1

    after = fits.getdata(master_path).astype(np.float32)
    assert float(after[0, 8, 8]) > 2500  # star still recovered


# --- Color-coherent recovery (S5 chromatic-blob regression) -----------------
# The S5 build measured chroma_blobs=6810 (vs 209 at S4): per-plane candidate
# lists blended single-channel-only PSFs and per-channel position mismatches,
# painting red/magenta/blue speckle onto the master.  Recovery now detects on
# a shared excess field, fits one geometry, and gates each plane's blend on
# its own amplitude evidence — these tests pin the color coherence.


def _chromatic_blobs(data):
    """Metric used by the S5 acceptance runs (red/magenta/blue speckle away
    from bright star cores)."""
    r, g, b = data
    lum = (r + g + b) / 3.0
    sky = float(np.median(lum))
    blob = ((np.abs(r - g) > 250) | (np.abs(b - g) > 250)) & (lum <= sky + 2500)
    return int(blob.sum())


def _add_rg_star(mosaic, amp, cy, cx, sigma=1.6):
    """Add a Gaussian star sampled at the R and G sites only (B untouched)."""
    yy, xx = np.mgrid[0:mosaic.shape[0], 0:mosaic.shape[1]].astype(np.float32)
    psf = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma)))
    sites = np.zeros(mosaic.shape, dtype=bool)
    sites[0::2, 1::2] = True   # R sites (even row, odd col)
    sites[0::2, 0::2] = True   # G sites (even row, even col)
    sites[1::2, 1::2] = True   # G sites (odd row, odd col)
    mosaic[sites] += psf[sites]


def _add_star_all_channels(mosaic, amp, cy, cx, sigma=1.6):
    """Add a Gaussian star sampled at EVERY mosaic site (a white star: the
    debayered planes all see the same bump at the same position)."""
    yy, xx = np.mgrid[0:mosaic.shape[0], 0:mosaic.shape[1]].astype(np.float32)
    psf = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma)))
    mosaic += psf


def _rgb_mean_master(paths, tmp_path, name="master_rgb.fits"):
    """Registered (3, H, W) channels-first mean master from raw mosaics."""
    from astrostack.cfa import debayer_any_pattern

    debayered = np.stack(
        [debayer_any_pattern(fits.getdata(p).astype(np.float32), "GRBG")
         for p in paths]
    )
    mean = debayered.mean(axis=0).transpose(2, 0, 1).astype(np.float32)
    mean_path = tmp_path / name
    fits.PrimaryHDU(data=mean).writeto(mean_path)
    return mean_path, mean


def test_recovery_does_not_blend_single_channel_blue_blob(tmp_path):
    """A star present in R and G but NOT B must be recovered without blending
    single-channel-only flux into B: the B plane stays bit-identical, and
    the recovered R/G profiles share one position with a balanced |R-G| (no
    red/blue fringe at the star)."""
    rng = np.random.default_rng(31)
    n_frames, intact = 12, {1, 7, 11}
    paths = []
    for i in range(n_frames):
        m = _mosaic64(1200, 1200, 1200, star_val=1200.0)
        if i in intact:
            _add_rg_star(m, 3000.0, 16, 17)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    mean_path, master = _rgb_mean_master(paths, tmp_path)

    stats = recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=4)
    after = fits.getdata(mean_path).astype(np.float32)

    # the star is recovered in R and G (the planes that actually carry it)
    assert stats["n_stars"] >= 1
    assert float(after[0, 16 - 1:16 + 2, 17 - 1:17 + 2].max()) > float(np.median(after[0])) + 500
    assert float(after[1, 16 - 1:16 + 2, 17 - 1:17 + 2].max()) > float(np.median(after[1])) + 500
    # B must receive NO recovered flux: the plane is bit-identical, so no
    # blue/magenta single-channel blob can be created
    assert np.array_equal(after[2], master[2])
    # and the two blended channels share one coherent profile (no fringe)
    patch = after[0, 8:24, 9:25] - after[1, 8:24, 9:25]
    assert float(np.abs(patch).max()) < 250


def test_recovery_preserves_color_ratios_of_white_star(tmp_path):
    """A white star (equal amplitudes in all three channels at one position)
    must come back with balanced colors: the star is recovered in every
    channel and no |R-G|>250 / |B-G|>250 is introduced at its center."""
    rng = np.random.default_rng(37)
    n_frames, intact = 12, {2, 6, 10}
    paths = []
    for i in range(n_frames):
        m = _mosaic64(1200, 1200, 1200, star_val=1200.0)
        if i in intact:
            _add_star_all_channels(m, 3000.0, 48, 33)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    mean_path, _ = _rgb_mean_master(paths, tmp_path)
    stats = recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=4)
    after = fits.getdata(mean_path).astype(np.float32)

    assert stats["n_stars"] >= 1
    # the star is recovered in every channel
    for c in range(3):
        assert float(after[c, 48, 33]) > float(np.median(after[c])) + 500, (
            f"channel {c} not recovered"
        )
    # and its recovered color ratios stay balanced at the core
    assert abs(float(after[0, 48, 33]) - float(after[1, 48, 33])) < 250
    assert abs(float(after[2, 48, 33]) - float(after[1, 48, 33])) < 250


def test_chroma_blob_metric_unchanged_after_recovery(tmp_path):
    """The chroma-blob metric on a synthetic 64x64 field does not grow when
    recovery blends real (multi-channel) stars back."""
    rng = np.random.default_rng(43)
    n_frames, intact = 12, {0, 5, 9}
    paths = []
    for i in range(n_frames):
        m = _mosaic64(1200, 1200, 1200, star_val=1200.0)
        if i in intact:
            for cy, cx, amp in ((16, 17, 2800), (48, 33, 1900)):
                _add_star_all_channels(m, amp, cy, cx)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    mean_path, master = _rgb_mean_master(paths, tmp_path)
    before = _chromatic_blobs(master)

    stats = recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=4)
    after = fits.getdata(mean_path).astype(np.float32)

    assert stats["n_stars"] >= 1
    assert _chromatic_blobs(after) <= before


def test_psf_sharp_false_keeps_legacy_pixel_blend(tmp_path):
    """psf_sharp=False: the proven per-pixel blend — sources counts blended
    pixels, STARNSRC records pixels, no PSF stars are reported."""
    from astrostack.cfa import split_cfa_planes

    rng = np.random.default_rng(7)
    paths = []
    for i in range(40):
        if i < 35:
            m = _mosaic64(1200, 1200, 1200, star_val=1200.0)
        else:
            m = _mosaic64(1200, 1200, 1200, star_val=4000.0)
        m = (m + rng.normal(0, 5, (64, 64))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    master_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(master_path)

    stats = recover_suppressed_stars(
        master_path, paths, cfa_pattern="GRBG", workers=4, psf_sharp=False
    )
    after = fits.getdata(master_path).astype(np.float32)

    assert float(after[0, 8, 8]) > 3000, "legacy blend lost the star"
    assert stats["sources"] > 0
    assert stats["n_stars"] == 0
    assert stats["psf_model"] == "none"
    hdr = fits.getheader(master_path)
    assert hdr["STARNSRC"] == stats["sources"]
    # background pixels outside the mask stay bit-identical
    assert abs(float(after[0, 2, 2]) - float(mean[0, 2, 2])) < 1e-3


def test_residual_gate_reverts_blend_without_evidence():
    """The post-blend residual gate must revert a blend placed where the
    evidence field (max2) is empty — a misplaced phantom class — and keep a
    blend that covers real evidence."""
    from astrostack.star_recovery import _apply_blend
    from astrostack.star_removal import _star_shape

    h = w = 48
    yy, xx = np.mgrid[0:h, 0:w]
    # master is flat background; evidence (max2) has one star at (24, 24)
    master = np.full((h, w), 100.0, dtype=np.float32)
    evidence = master.copy()
    evidence += 2000.0 * np.exp(-((yy - 24) ** 2 + (xx - 24) ** 2) / 8.0)
    geom = {"kind": "gaussian", "A": 2000.0, "sigma": 2.0,
            "xc": 5.0, "yc": 5.0, "B": 0.0}
    gx, gy = np.mgrid[0:11, 0:11].astype(np.float64)
    shape = _star_shape(geom, gx, gy)
    params = {"A": 2000.0, "patch_peak": 2000.0, "shape": shape,
              "finite": np.isfinite(shape), "kind": "gaussian"}

    # (a) correct placement: blend centered on the evidence -> kept
    out_ok = master.copy()
    res_ok = _apply_blend(
        out_ok, evidence, 1.0, 1e-3, (19, 30, 19, 30), params, 2000.0
    )
    assert res_ok is not None, "correct blend must be kept"

    # (b) misplaced placement: blend at (8, 8) where evidence is empty -> revert
    out_bad = master.copy()
    geom_bad = dict(geom, xc=5.0, yc=5.0)
    shape_bad = _star_shape(geom_bad, gx, gy)
    params_bad = dict(params, shape=shape_bad, finite=np.isfinite(shape_bad))
    res_bad = _apply_blend(
        out_bad, evidence, 1.0, 1e-3, (3, 14, 3, 14), params_bad, 2000.0
    )
    assert res_bad is None, "misplaced blend with no evidence must revert"
    assert np.array_equal(out_bad, master), "revert must restore original pixels"


def test_normalize_guard_raises_when_stack_fell_back_per_tile(tmp_path):
    """Card 54 hotfix: recovery must refuse to re-estimate global
    normalization when the stack fell back to per-tile."""
    rng = np.random.default_rng(41)
    paths = []
    for i in range(8):
        m = np.full((32, 32), 1000.0, dtype=np.float32)
        m[0::2, 1::2] = 1100.0
        m[1::2, 0::2] = 900.0
        m = (m + rng.normal(0, 2, (32, 32))).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)
    from astrostack.cfa import RegistrationEstimate, debayer_any_pattern

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    mean = np.mean(np.stack([debayer_any_pattern(f, "GRBG") for f in cube]), axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=np.ascontiguousarray(mean.transpose(2, 0, 1))).writeto(mean_path)

    identity = RegistrationEstimate(
        source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        response=1.0, method="IDENTITY", dx=0.0, dy=0.0,
    )
    with pytest.raises(Exception) as excinfo:
        recover_suppressed_stars(
            mean_path, paths, cfa_pattern="GRBG", normalize="addscale",
            registrations=[identity] * len(paths),
            normalize_global=False, workers=2,
        )
    assert "per-tile" in str(excinfo.value)
