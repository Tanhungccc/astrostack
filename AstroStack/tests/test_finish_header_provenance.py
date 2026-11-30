"""Card 143 — the three audit fixes from the user's B4 review (2026-11-24).

1. the Gaia white-balance gains and the WCS cards must be STAMPED (a gain
   nobody can read is a gain nobody can check);
2. ``NOISE*`` describes the data, so it is refreshed at write time, and the
   ``BG*`` provenance says what it is (the surface removed at stage 1);
3. blind WCS projections must SNAP onto real image peaks before they are used
   as masks or photometric samples — the solved CD matrix was measured
   anisotropic (x 3.94"/px vs y 3.67"/px where the optics give 3.74"/px), so
   a raw ``all_world2pix`` lands up to ~59 px off (card 143 §3).
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.finish_guided import snap_catalog_stars


def _image_with_stars():
    """Two stars at known peaks, far apart, on a flat sky of 100."""
    img = np.full((128, 128), 100.0, dtype=np.float32)
    img[20, 20] = 5000.0
    img[20, 21] = 4800.0
    img[21, 20] = 4800.0
    img[100, 100] = 3000.0
    img[100, 101] = 2900.0
    return img


def test_snap_lands_on_the_real_peak_and_reports_the_offset():
    img = _image_with_stars()
    # projections offset by (7, -6) and (-9, 5): both inside the 12 px window
    xs = np.array([27.0, 91.0])
    ys = np.array([14.0, 105.0])
    X, Y, kept, info = snap_catalog_stars(img, xs, ys)
    assert kept.all()
    assert list(X) == [20.0, 100.0]       # the true peaks, bit-exact
    assert list(Y) == [20.0, 100.0]
    assert info["catalog_projected"] == 2
    assert info["catalog_snapped"] == 2
    assert info["catalog_dropped"] == 0
    assert info["snap_offset_median_px"] == pytest.approx(9.76, abs=0.01)
    assert info["snap_max_offset_px"] == 12.0


def test_snap_drops_projections_with_no_real_star_and_never_fakes_one():
    img = _image_with_stars()
    xs = np.array([27.0, 64.0])           # 2nd points at genuine flat sky
    ys = np.array([14.0, 64.0])
    X, Y, kept, info = snap_catalog_stars(img, xs, ys)
    assert kept.tolist() == [True, False]
    assert len(X) == 1                    # the sky one is DROPPED, not kept
    assert info["catalog_dropped"] == 1
    # beyond the window: also dropped, never snapped to a far star
    X2, Y2, kept2, _ = snap_catalog_stars(img, np.array([100.0]),
                                          np.array([94.0]), max_offset=5.0)
    assert kept2.tolist() == [False]      # 6 px off, window 5: dropped


def test_snap_tolerates_nan_edges_and_empty_input():
    img = _image_with_stars()
    img[:5, :] = np.nan
    X, Y, kept, info = snap_catalog_stars(img, np.array([27.0, 2.0]),
                                          np.array([14.0, 2.0]))
    assert kept.tolist()[0] is True       # the star is found despite NaN rows
    assert info["catalog_projected"] == 2
    X0, Y0, kept0, info0 = snap_catalog_stars(img, np.empty(0), np.empty(0))
    assert info0["catalog_snapped"] == 0
    assert info0["snap_offset_median_px"] is None


def test_build_protect_mask_info_carries_the_snap_counts(tmp_path):
    """The mask's info must say HOW blind the projection was (card 143 §3)."""
    import pandas as pd
    from astropy.wcs import WCS

    from astrostack.finish_guided import build_protect_mask

    img = _image_with_stars()
    w = WCS(naxis=2)
    w.wcs.crpix = [64.0, 64.0]
    w.wcs.cdelt = [-0.001, 0.001]          # deg/px
    w.wcs.crval = [180.0, 0.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    # 12 catalog rows (production guard needs >= 10): 2 land NEAR the real
    # peaks (snapped), 10 land on flat sky (dropped, never faked)
    rows = []
    near = [(27.0, 14.0), (91.0, 105.0)]
    far = [(64.0, 64.0), (60.0, 30.0), (30.0, 60.0), (90.0, 30.0),
           (30.0, 90.0), (64.0, 90.0), (90.0, 64.0), (45.0, 45.0),
           (55.0, 75.0), (75.0, 55.0)]
    for x, y in near + far:
        ra, dec = w.wcs_pix2world([[x, y]], 0)[0]
        rows.append({"ra": ra, "dec": dec, "phot_g_mean_mag": 10.0,
                     "bp_rp": 0.5, "source_id": len(rows)})
    cache = tmp_path / "cat.csv"
    pd.DataFrame(rows).to_csv(cache, index=False)

    mask, info = build_protect_mask(img, w, cache)
    assert info["catalog_projected"] == 12
    assert info["catalog_snapped"] == 2
    assert info["catalog_dropped"] == 10
    assert info["snap_offset_median_px"] == pytest.approx(9.76, abs=0.5)
    assert mask.shape == img.shape


def test_finish_header_stamps_noise_refresh_and_provenance(tmp_path):
    """The auto-finish write must leave NO cards that describe other pixels."""
    from astropy.io import fits

    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(7)
    # 256x256 so the chroma flatten has real tiles (its tile is 128 px; on a
    # smaller frame the step is SKIPPED by design and the cards must not be
    # expected -- card 147's pin needs the step to actually run)
    data = (np.full((3, 256, 256), 1000.0, dtype=np.float32)
            + rng.normal(0, 5.0, size=(3, 256, 256)).astype(np.float32))
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(data).writeto(master)

    out = run_auto_finish(master, data.shape)
    assert out.name.endswith("_finish.fits")
    with fits.open(out) as hdul:
        h = hdul[0].header
        # (2) the noise cards describe THIS data and say so
        for c in (1, 2, 3):
            assert np.isfinite(h[f"NOISE{c}"])
        assert h["NOISEAT"] == "finish-write"
        # (1) the WB block is absent without a Gaia cache — and that is
        # NAMED (the card simply must not exist rather than lie)
        assert "WBGAINR" not in h
        assert "FINCHAIN" in h
        # the chain-tag semantics are on the record
        assert any("ACCUMULATE" in str(card) for card in h["HISTORY"])
        # card 147: the chroma record is SCALAR cards, never a dict string
        # (a dict string truncates at the 68-char card limit and loses values).
        # On this tiny synthetic the flatten fits no surface ("too few
        # background tiles") -- CHRTILES is stamped from whatever it measured,
        # and the per-channel rms cards appear only when a surface was fitted
        # (pinned separately in test_chroma_record_cards_are_scalars).
        assert h["CHRTILES"] >= 1   # the record exists; the count is data-dependent
        # the checksum the write claims is VALID (S32-family integrity)
        assert hdul[0].verify_checksum() == 1


def test_finish_header_stamps_wb_gains_when_the_guided_pass_engages(
        tmp_path, monkeypatch):
    """WBGAIN*/WBSTARS/WCS cards appear exactly when the pass ran (card 143)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    import astrostack.integration.services as services
    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(11)
    data = (np.full((3, 96, 96), 1000.0, dtype=np.float32)
            + rng.normal(0, 5.0, size=(3, 96, 96)).astype(np.float32))
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(data).writeto(master)

    w = WCS(naxis=2)
    w.wcs.crpix = [48.0, 48.0]
    w.wcs.cdelt = [-0.001, 0.001]
    w.wcs.crval = [180.0, 0.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    import astrostack.finish_guided as fg
    monkeypatch.setattr(fg, "solve_stack_wcs",
                        lambda lum, cache_dir=None: (w, 5.318, tmp_path/"c.csv"))
    monkeypatch.setattr(fg, "build_protect_mask",
                        lambda lum, wcs=None, cache_path=None: (
                            np.zeros(lum.shape, dtype=np.float32),
                            {"catalog_snapped": 2, "catalog_dropped": 1}))
    monkeypatch.setattr(fg, "guided_finish_pass",
                        lambda rgb, protect: rgb)
    monkeypatch.setattr(fg, "white_balance_from_catalog",
                        lambda rgb, wcs, cache_path: (rgb, (0.9901, 1.0, 0.9944), 11))
    # run_auto_finish imports the names into its own scope
    monkeypatch.setattr(services, "solve_stack_wcs", fg.solve_stack_wcs, raising=False)

    out = run_auto_finish(master, data.shape)
    with fits.open(out) as hdul:
        h = hdul[0].header
        assert h["WBGAINR"] == pytest.approx(0.9901)
        assert h["WBGAING"] == 1.0
        assert h["WBGAINB"] == pytest.approx(0.9944)
        assert h["WBSTARS"] == 11
        assert h["WCSRMS"] == pytest.approx(5.318)
        assert h["WCSFIELD"] == "c.csv"
        assert h["CTYPE1"] == "RA---TAN"      # the projection itself, stamped
        assert hdul[0].verify_checksum() == 1

def test_chroma_record_cards_are_scalars():
    """card 147: every value of the record gets its own readable card."""
    from astropy.io import fits

    from astrostack.integration.services import stamp_chroma_record

    h = fits.Header()
    stamp_chroma_record(h, {"tiles": 264, "ch0_rms_before": 0.3411,
                            "ch0_rms_after": 0.3218,
                            "ch2_rms_before": 0.5047,
                            "ch2_rms_after": 0.4262})
    assert h["CHRTILES"] == 264
    assert h["CHR0BEF"] == pytest.approx(0.3411)
    assert h["CHR0AFT"] == pytest.approx(0.3218)
    assert h["CHR2BEF"] == pytest.approx(0.5047)
    assert h["CHR2AFT"] == pytest.approx(0.4262)
    # every card is a scalar FITS value, not a truncated dict string
    for k in ("CHRTILES", "CHR0BEF", "CHR0AFT", "CHR2BEF", "CHR2AFT"):
        assert isinstance(h[k], float)
        assert len(str(h[k])) < 20
    # a partial record stamps only what exists (a skipped fit is honest)
    h2 = fits.Header()
    stamp_chroma_record(h2, {"tiles": 2, "status": "too few background tiles"})
    assert h2["CHRTILES"] == 2
    assert "CHR0BEF" not in h2


def test_scnrnpro_is_stamped_on_the_written_artifact(tmp_path):
    """Card 155 (user): SCNRNPRO -- the protected-pixel count the user asked
    for in card 145 -- was NOT on the exported header (grep found it nowhere
    in the product).  This pins it on the actual .fits artefact, and pins the
    UNIT of the G-shift cards: ADU, not percent (a table of mine labelled
    them % again -- the header comment is the contract)."""
    from astropy.io import fits as _fits

    from astrostack.integration.services import run_auto_finish

    main = tmp_path / "m.fits"
    rng = np.random.default_rng(11)
    data = np.full((3, 256, 256), 900.0, dtype=np.float32)
    data += rng.normal(0.0, 3.0, data.shape).astype(np.float32)   # real noise
    data[0] += 2.0
    data[1, 20, 20] = 5000.0      # a star so the protect mask is non-empty
    _fits.writeto(main, data, overwrite=True)
    finish_path = run_auto_finish(main, None)
    h = _fits.getheader(finish_path)
    assert h["SCNRNPRO"] >= 0                      # the evidence card exists
    # the G-shift cards are ADU (the header comment is the unit contract)
    for key in ("SCNRGPRO", "SCNRGSKY"):
        if h.get(key) is not None:
            assert "ADU" in str(_fits.getheader(finish_path).comments[key])


def test_finish_neutralizes_before_wb_and_sets_uniform_positive_finped(
    tmp_path, monkeypatch
):
    """2026-11-27 quality fix: WB runs on sky-subtracted signal (not on the
    ~1200 ADU pedestal), and the output finish image carries a uniform positive
    FINPED across all 3 channels (no negative sky median, low delta_e_sky)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    import astrostack.finish_guided as fg
    import astrostack.integration.services as services
    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(42)
    data = (
        np.full((3, 96, 96), 1200.0, dtype=np.float32)
        + rng.normal(0.0, 4.0, size=(3, 96, 96)).astype(np.float32)
    )
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(data).writeto(master)

    w = WCS(naxis=2)
    w.wcs.crpix = [48.0, 48.0]
    w.wcs.cdelt = [-0.001, 0.001]
    w.wcs.crval = [180.0, 0.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    wb_input_medians = []

    def _spy_wb(rgb, wcs, cache_path):
        wb_input_medians.append([float(np.median(rgb[..., c])) for c in range(3)])
        out = rgb.copy()
        out[..., 0] *= 0.78
        out[..., 2] *= 1.25
        return out, (0.78, 1.0, 1.25), 15

    monkeypatch.setattr(
        fg, "solve_stack_wcs", lambda lum, cache_dir=None: (w, 1.2, tmp_path / "c.csv")
    )
    monkeypatch.setattr(
        fg,
        "build_protect_mask",
        lambda lum, wcs=None, cache_path=None: (
            np.zeros(lum.shape, dtype=np.float32),
            {"catalog_snapped": 5, "catalog_dropped": 0},
        ),
    )
    monkeypatch.setattr(fg, "guided_finish_pass", lambda rgb, protect: rgb)
    monkeypatch.setattr(fg, "white_balance_from_catalog", _spy_wb)
    monkeypatch.setattr(services, "solve_stack_wcs", fg.solve_stack_wcs, raising=False)

    out_path = run_auto_finish(master, data.shape)
    assert wb_input_medians, "WB must have executed"
    # Pedestal (~1200) was already subtracted before WB ran
    assert all(abs(m) < 20.0 for m in wb_input_medians[0]), wb_input_medians[0]

    with fits.open(out_path) as hdul:
        fin = hdul[0].data.astype(np.float32)
        hdr = hdul[0].header
    assert "FINPED" in hdr and float(hdr["FINPED"]) > 10.0
    meds = [float(np.median(fin[c])) for c in range(3)]
    assert all(m > 10.0 for m in meds), meds
    assert max(meds) - min(meds) < 1.0, meds

