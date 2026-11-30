"""Card 67 regression: NaN edges must not poison the guided finish chain.

The AP-8 self-check caught this on its first day: a real stacked master
carries NaN where no input frame covered the pixel; ``guided_finish_pass``
took ``np.median`` of a NaN-containing selection, ``sig = NaN``, and the
wavelet delta became NaN EVERYWHERE — the finish chain then wrote an
ALL-ZERO artifact through its ``isfinite -> 0`` fill.  Same disease family
as the star_integrity NaN statistic (AGENTS: "NaN is a state, not a value").
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits


def _nan_edged_rgb(rng=None):
    rng = rng or np.random.default_rng(11)
    yy, xx = np.mgrid[0:96, 0:96]
    base = 1200 + rng.normal(0, 30, (96, 96))
    for cy, cx in ((24, 30), (60, 66)):
        base = base + 2500 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))
    rgb = np.stack([base] * 3, axis=-1).astype(np.float32)
    rgb[:2, :, :] = np.nan  # uncovered stack edge
    return rgb


def test_guided_finish_pass_keeps_the_state_and_stays_finite():
    from astrostack.finish_guided import guided_finish_pass

    rgb = _nan_edged_rgb()
    protect = np.zeros(rgb.shape[:2], dtype=np.float32)
    out = guided_finish_pass(rgb, protect)
    interior = np.isfinite(out[2:])
    assert interior.all(), "the finite interior must stay finite"
    assert np.isnan(out[:2]).all(), "the NaN state must be preserved at the edge"
    # the stars must survive the shrink (not flattened by a NaN median)
    assert float(np.nanmax(out)) > 2500.0


def test_white_balance_from_catalog_survives_nan_edges(monkeypatch):
    """The WB sky estimate and stamps must be finite-safe too."""
    import astrostack.finish_guided as fg

    rgb = _nan_edged_rgb()
    monkeypatch.setattr(fg, "project_catalog",
                        lambda *a, **k: (np.empty(0), np.empty(0),
                                         np.empty(0), np.empty(0)))
    out, gains, n = fg.white_balance_from_catalog(rgb, None, "unused.csv")
    assert n == 0 and gains == (1.0, 1.0, 1.0)
    assert np.isnan(out[:2]).all() and np.isfinite(out[2:]).all()


def test_run_auto_finish_writes_a_usable_artifact_not_zeros(tmp_path, monkeypatch):
    """End to end: the finish artifact of a NaN-edged master must contain
    the image — the exact regression the AP-8 self-check caught."""
    from astrostack.integration import services

    rgb = np.transpose(_nan_edged_rgb(), (2, 0, 1))  # channels-first master
    master = tmp_path / "m.fits"
    fits.PrimaryHDU(data=rgb).writeto(master, overwrite=True)
    # force the NL-means branch: no ONNX model on the test machine
    out = services.run_auto_finish(master, rgb.shape,
                                   finish_denoiser="nlmeans")
    fin = np.asarray(fits.getdata(out), dtype=np.float32)
    assert float(np.nanmax(fin)) > 0.0, (
        "the finish chain wrote an all-zero artifact from a NaN-edged master")
    assert float(np.mean(np.isfinite(fin))) > 0.9


def test_run_auto_finish_cleans_tmp_dir_on_error(tmp_path, monkeypatch):
    """AP-30: run_auto_finish must clean astrostack-finish-* temp dir on error."""
    import tempfile
    import pytest
    from astropy.io import fits
    import astrostack.integration.services as services

    master = tmp_path / "m.fits"
    fits.PrimaryHDU(np.ones((3, 16, 16), dtype=np.float32)).writeto(master)
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(temp_root))
    monkeypatch.setattr(
        "astrostack.postprocess.process_background_and_noise",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        services.run_auto_finish(master, (3, 16, 16), crop_edges=False)
    assert list(temp_root.glob("astrostack-finish-*")) == []
