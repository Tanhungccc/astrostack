"""Wave-3 deblending tests (PAIS wiring: watershed + partial attribution)."""
import numpy as np
import pytest
from astropy.io import fits as pyfits

from astrostack.deblending.pais import watershed_deblend, partial_attribution_masks


# --- synthetic helpers (shared with test_wave3_lucky_rl.py) ----------------

def _two_source_field(size=128):
    yy, xx = np.mgrid[:size, :size]
    img = 10.0 * np.ones((size, size), dtype=np.float32)
    img += 120.0 * np.exp(-(((xx - 48) ** 2 + (yy - 48) ** 2) / (2 * 4.0 ** 2)))
    img += 90.0 * np.exp(-(((xx - 80) ** 2 + (yy - 80) ** 2) / (2 * 4.0 ** 2)))
    return img.astype(np.float32)


def _star_field(size=64, n_stars=5, blur=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    img = 8.0 + rng.normal(0, 1.5, (size, size))
    stars = [(12, 20), (40, 14), (30, 34), (50, 44), (18, 50)]
    for s in range(min(n_stars, len(stars))):
        cy, cx = stars[s]
        img += 250.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.5 ** 2)))
    if blur > 0:
        from scipy import ndimage

        img = ndimage.gaussian_filter(img, blur)
    return img.astype(np.float32)


def _write_synthetic_frames(tmp_path, n=4, blur_first=True):
    d = tmp_path / "frames"
    d.mkdir(exist_ok=True)
    for i in range(n):
        blur = 3.0 if (blur_first and i == 0) else 0.0
        img = _star_field(blur=blur, seed=i)
        shifted = np.roll(
            img, (i % 3, (i // 3) % 3), axis=(0, 1)
        ).astype(np.float32)
        hdu = pyfits.PrimaryHDU(data=shifted)
        hdu.header["BAYERPAT"] = "GRBG"  # the pilot door stacks Bayer mosaics (card 57)
        hdu.writeto(d / f"frame{i:02d}.fits", overwrite=True)
    return d


def _run_cli(argv):
    from astrostack.cli_advanced import main

    return main(argv)


# --- unit tests ------------------------------------------------------------

def test_watershed_deblend_splits_two_sources():
    seg = watershed_deblend(_two_source_field(), min_distance=8)
    labels = set(np.unique(seg).tolist()) - {0}
    assert labels == {1, 2}


def test_partial_attribution_masks_sum_at_most_one():
    img = _two_source_field()
    com, masks = partial_attribution_masks(
        img, [(48, 48), (80, 80)], n_nearest=3
    )
    assert masks.shape[:2] == img.shape
    assert masks.shape[2] == 2
    assert float(masks.min()) >= -1e-6
    assert float(masks.sum(axis=-1).max()) <= 1.0 + 1e-6
    assert com.shape == img.shape


def test_watershed_deblend_empty_field_yields_no_sources():
    img = np.full((64, 64), 5.0, dtype=np.float32)
    seg = watershed_deblend(img, min_distance=5)
    assert np.all(seg == 0)


# --- CLI smoke (--deblend flag) --------------------------------------------

def _pin_self_check(monkeypatch):
    """AP-8 pin: these CLI tests' contracts are flag routing, not image
    quality -- the micro-fixture finish chain legitimately degrades stars
    (BE on a 128x128 field), so the self-check evidence is stubbed."""
    import astrostack.qc.self_check as sc

    monkeypatch.setattr(
        sc, "measure_master_evidence",
        lambda *a, **k: sc.SelfCheckEvidence(
            nan_fraction=0.0, peak_sky_ratio=10.0, sky_level=100.0,
            n_stars=10, sat_fraction=0.0, fwhm_px=3.0,
            session_fwhm_px=None, delta_e_sky=0.1))


def test_cli_deblend_flag_writes_sources_and_counts(tmp_path, capsys, monkeypatch):
    _pin_self_check(monkeypatch)
    d = _write_synthetic_frames(tmp_path)
    out = tmp_path / "stack.fits"
    rc = _run_cli(
        ["stack", str(d), "-o", str(out), "--deblend",
         "--no-auto-config", "--no-gpu"]
    )
    assert rc == 0
    assert out.exists()
    src = tmp_path / "stack_sources.fits"
    assert src.exists()
    with pyfits.open(src) as h:
        assert h[0].header.get("DEBLND") == 1
        data = np.asarray(h[0].data)
    assert len(set(np.unique(data).tolist()) - {0}) >= 1
    with pyfits.open(out) as h:
        assert h[0].header.get("DEBLND") == 1
    assert "Deblend:" in capsys.readouterr().out
