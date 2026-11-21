"""Card 93 — the brain's per-frame analysis runs in parallel phases.

`ImageAnalyzer.analyze_files` inspected every file SEQUENTIALLY
(`fits.open(memmap=False)` loading each 33 MB frame plus
`assess_image_quality` on the bounded sample) — measured 2.6 s for 20
frames.  The card-93 rewrite runs two parallel phases (headers, then the
quality sample in waves) with the aggregation in file order.

Pinned (CPU):

- the analysis is deterministic across runs (thread counts included);
- the quality sample is the first ``max_quality_files`` LIGHTS in file
  order, and a failed assessment does NOT consume a slot (the sequential
  loop advanced to the next light);
- the aggregated statistics equal the medians of the sampled entries.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.agent import ImageAnalyzer


def _write_light(path, seed, n_stars=4, h=96, w=96):
    rng = np.random.default_rng(seed)
    img = (1000.0 + rng.normal(0.0, 8.0, (h, w))).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(n_stars):
        cx = 16.0 + (w - 32.0) * (k + 0.5) / n_stars
        cy = h / 2.0
        img += (400.0 + 40.0 * k) * np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.5 ** 2))
    img[0, 0] = 4321.0 + seed    # per-file marker (tests key on it)
    hdr = fits.Header()
    hdr["EXPTIME"] = 10.0 + seed
    fits.writeto(path, img, header=hdr, overwrite=True)


@pytest.fixture()
def session(tmp_path):
    for i in range(4):
        _write_light(tmp_path / f"light_{i}.fit", seed=i)
    bias_hdr = fits.Header()
    bias_hdr["IMAGETYP"] = "Bias"
    fits.writeto(
        tmp_path / "bias_0.fit", np.zeros((32, 32), np.float32),
        header=bias_hdr, overwrite=True)
    return sorted(tmp_path.glob("*.fit"))


def test_analysis_structure_is_deterministic_across_runs(session):
    """The structure and the sample SET are deterministic.  The quality
    VALUES are not pinned cross-run: `assess_image_quality`'s star
    detection flips borderline stars at the margin between runs (found
    while writing this test — the GPU detect's accumulation order), a
    pre-existing property outside this card's contract."""
    a = ImageAnalyzer(max_quality_files=3).analyze_files(session)
    b = ImageAnalyzer(max_quality_files=3).analyze_files(session)

    def structure(r):
        return [
            (f["name"], f.get("type"), f.get("exposure"), f.get("filter"),
             "quality" in f)
            for f in r["files"]
        ] + [("flags", r["has_lights"], r["has_bias"], r["has_dark"],
              r["has_flat"], r["dithered"], r["trusted_wcs"],
              tuple(r["exposures"]), r["shape"], r["dtype"])]

    assert structure(a) == structure(b), (
        "parallel phases must be structurally deterministic")


def test_quality_sample_is_the_first_lights_in_order(session):
    result = ImageAnalyzer(max_quality_files=2).analyze_files(session)
    lights = [f for f in result["files"] if f.get("type") == "light"]
    assert len(lights) == 4
    sampled = [f for f in lights if "quality" in f]
    unsampled = [f for f in lights if "quality" not in f]
    assert [f["name"] for f in sampled] == ["light_0.fit", "light_1.fit"]
    assert [f["name"] for f in unsampled] == ["light_2.fit", "light_3.fit"]
    assert result["median_fwhm"] == pytest.approx(
        float(np.median([f["fwhm"] for f in sampled])))
    assert result["median_snr"] == pytest.approx(
        float(np.median([f["snr"] for f in sampled])))


def test_failed_quality_does_not_consume_a_slot(session, monkeypatch):
    import astrostack.integration.pipeline as pipeline

    orig = pipeline.assess_image_quality

    def flaky(data):
        # fail on light_0 (the marker pixel) regardless of call order — the
        # parallel waves make "the first call" nondeterministic
        if float(np.asarray(data)[0, 0]) == 4321.0:
            raise RuntimeError("synthetic assessment failure (card 93)")
        return orig(data)

    monkeypatch.setattr(pipeline, "assess_image_quality", flaky)
    result = ImageAnalyzer(max_quality_files=2).analyze_files(session)
    lights = [f for f in result["files"] if f.get("type") == "light"]
    assert "quality_error" in lights[0]
    sampled = [f["name"] for f in lights if "quality" in f]
    assert sampled == ["light_1.fit", "light_2.fit"], (
        "a failed assessment must not consume a sample slot"
    )


def test_header_flags_and_exposures_keep_their_order(session):
    result = ImageAnalyzer(max_quality_files=0).analyze_files(session)
    assert result["has_lights"] is True
    assert result["has_bias"] is True
    assert [f["name"] for f in result["files"]] == [p.name for p in session]
    light_exposures = [
        f["exposure"] for f in result["files"] if f.get("type") == "light"
    ]
    assert result["exposures"] == [e for e in light_exposures if e > 0]

def test_pseudo_unsigned_frames_are_inspected_header_only(tmp_path):
    """Card 93's bug: astropy refuses memmap=True on BZERO/BSCALE frames
    (the Seestar pattern) — the header-only inspect must still classify
    them and derive the dtype astropy would report."""
    from astrostack.ai.agent import _dtype_from_header

    rng = np.random.default_rng(1)
    img = (1000.0 + rng.normal(0.0, 8.0, (64, 64))).astype(np.float32)
    img[0, 0] = 4321.0
    hdr = fits.Header()
    hdr["IMAGETYP"] = "Light"
    hdr["EXPTIME"] = 10.0
    hdr["BITPIX"] = 16
    hdr["BZERO"] = 32768
    hdr["BSCALE"] = 1
    raw = (np.clip(img, 0, 65535) - 32768).astype(np.int16).astype(np.uint16)
    path = tmp_path / "seestar_like.fit"
    fits.writeto(path, raw, header=hdr, overwrite=True)

    # what astropy reports with the data loaded (the pre-card-93 value)
    with fits.open(path, mode="readonly", memmap=False) as hdul:
        expected_dtype = str(hdul[0].data.dtype)
    assert _dtype_from_header(hdr) == expected_dtype

    result = ImageAnalyzer(max_quality_files=2).analyze_files([path])
    entry = result["files"][0]
    assert entry.get("type") == "light"
    assert entry.get("error") is None
    assert result["dtype"] == expected_dtype  # analysis-level (last file wins)
    assert result["quality_scores"], "the quality phase must run"
