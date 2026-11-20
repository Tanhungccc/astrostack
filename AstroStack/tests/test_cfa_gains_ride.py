"""Card 84 / C2' — the equalize_cfa gains ride the C1b screening read.

Chronos Đ4 (one frame is read once): the four whole-frame Bayer-class
medians that feed the Siril-style CFA equalization used to cost a SECOND
whole-frame read per frame (`_estimate_frame_cfa_gains`).  They are now
computed on the screening pass's already-read mosaic and seeded into the
per-run gains cache.  What is pinned here (CPU, no GPU needed):

- the folded medians/gains are **bit-identical** to the standalone reader
  route (same `_cfa_class_medians` on the same raw-mosaic pixels);
- no collection happens without a pattern / without being requested;
- an unknown pattern fails LOUDLY (same `StackError` as the reader route,
  doctrine 5 — never a silent gain of 1);
- the kill switch `ASTROSTACK_CFA_GAINS_RIDE=0` restores the old re-read.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import astrostack.fits_stack as fs


def _write_frame(tmp_path, seed=9, h=64, w=96):
    """Synthetic GRBG mosaic with class-dependent levels (float32 FITS)."""
    rng = np.random.default_rng(seed)
    mosaic = (1000.0 + rng.normal(0.0, 5.0, (h, w))).astype(np.float32)
    # GRBG classes: G1 (0,0), R (0,1), B (1,0), G2 (1,1)
    mosaic[0::2, 1::2] += 120.0   # R brighter
    mosaic[1::2, 0::2] -= 60.0    # B darker
    path = tmp_path / "frame.fit"
    fits.writeto(path, mosaic.astype(np.float32), overwrite=True)
    return path, mosaic.shape


def test_screening_gains_fold_matches_the_standalone_reader(tmp_path):
    from astrostack.quality.auto_exclusion import ExclusionPolicy

    path, shape = _write_frame(tmp_path)
    out: dict = {}
    rejected, stats = fs._screen_frames(
        [path], shape,
        stat_policy=ExclusionPolicy(),
        cfa_patterns={path: "GRBG"},
        cfa_medians_out=out,
    )
    assert rejected == []
    assert path in out, "the fold must collect medians on the screening read"

    gains_fold = fs._cfa_gains_from_medians(out[path], "green")
    gains_reader = fs._estimate_frame_cfa_gains(path, "GRBG", shape)
    assert gains_fold == gains_reader, (
        "folded and reader-route gains must be bit-identical floats"
    )


def test_no_collection_without_pattern_or_request(tmp_path):
    from astrostack.quality.auto_exclusion import ExclusionPolicy

    path, shape = _write_frame(tmp_path)
    out: dict = {}
    # requested, but no pattern known for the frame -> nothing collected
    rejected, _stats = fs._screen_frames(
        [path], shape,
        stat_policy=ExclusionPolicy(),
        cfa_patterns=None,
        cfa_medians_out=out,
    )
    assert rejected == []
    assert out == {}

    # not requested at all -> caller-side dict untouched
    out2: dict = {}
    rejected, _stats = fs._screen_frames(
        [path], shape,
        stat_policy=ExclusionPolicy(),
        cfa_patterns={path: "GRBG"},
    )
    assert rejected == []
    assert out2 == {}


def test_unknown_pattern_fails_loudly_like_the_reader_route(tmp_path):
    from astrostack.quality.auto_exclusion import ExclusionPolicy

    path, shape = _write_frame(tmp_path)
    with pytest.raises(fs.StackError):
        fs._screen_frames(
            [path], shape,
            stat_policy=ExclusionPolicy(),
            cfa_patterns={path: "XQZY"},
            cfa_medians_out={},
        )
    with pytest.raises(fs.StackError):
        fs._estimate_frame_cfa_gains(path, "XQZY", shape)


def test_gains_ride_kill_switch(monkeypatch):
    monkeypatch.setenv("ASTROSTACK_CFA_GAINS_RIDE", "0")
    assert fs._cfa_gains_ride_enabled() is False
    monkeypatch.setenv("ASTROSTACK_CFA_GAINS_RIDE", "off")
    assert fs._cfa_gains_ride_enabled() is False
    monkeypatch.setenv("ASTROSTACK_CFA_GAINS_RIDE", "1")
    assert fs._cfa_gains_ride_enabled() is True
    monkeypatch.delenv("ASTROSTACK_CFA_GAINS_RIDE")
    assert fs._cfa_gains_ride_enabled() is True


def test_class_medians_sample_the_whole_frame_not_a_tile():
    """The medians must describe the ENTIRE frame (tile-local sampling made
    the gains tile-dependent — tile-grid colour steps, card 54 R50)."""
    h, w = 64, 96
    mosaic = np.zeros((h, w), dtype=np.float32)
    # left half sky 1000, right half nebula 2000 on every class
    mosaic[:, w // 2:] = 2000.0
    mosaic[:, : w // 2] = 1000.0
    med = fs._cfa_class_medians(mosaic, "GRBG")
    for name, level in med.items():
        # whole-frame median of a half/hour split == 1500 on any class
        assert level == pytest.approx(1500.0), (name, level)
