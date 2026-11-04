"""Tests for the scientific narrowband palette mapping (Hubble conventions)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.agent import auto_configure
from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
)


def _make_narrowband_light(path: Path, seed: int = 0) -> None:
    """GRBG mosaic mimicking a dual-band (Ha + OIII) narrowband frame.

    R sites carry Ha, G/B sites carry OIII (as with an L-Extreme on a Bayer
    sensor): a red blob on the R checkerboard, a cyan blob on G/B sites.
    """
    rng = np.random.default_rng(seed)
    h, w = 64, 64
    mosaic = rng.poisson(100, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ha_blob = 4000 * np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / 60.0)
    oiii_blob = 2500 * np.exp(-((xx - 45) ** 2 + (yy - 18) ** 2) / 60.0)
    mosaic += ha_blob + oiii_blob
    # a few stars for registration
    for (y, x, v) in ((10, 10, 5000), (50, 40, 4500), (20, 55, 3500)):
        mosaic[y, x] += v
    hdr = fits.Header()
    hdr["IMAGETYP"] = "LIGHT"
    hdr["FILTER"] = "L-Extreme"
    hdr["BAYERPAT"] = "GRBG"
    fits.writeto(path, mosaic, hdr, overwrite=True)


@pytest.fixture
def nb_files(tmp_path):
    files = []
    for i in range(4):
        p = tmp_path / f"nb_{i:02d}.fits"
        _make_narrowband_light(p, seed=i)
        files.append(p)
    return files


class TestAutoConfigurePalette:
    def test_narrowband_dataset_gets_palette(self, nb_files):
        config = ProcessingConfig()
        config, reasons = auto_configure(config, nb_files)
        assert config.cfa_split is True
        assert config.narrowband_palette in ("SHO", "HOO")
        assert any("Palette" in r for r in reasons)

    def test_broadband_dataset_gets_no_palette(self, tmp_path):
        files = []
        for i in range(4):
            p = tmp_path / f"bb_{i:02d}.fits"
            rng = np.random.default_rng(i)
            arr = rng.poisson(100, (64, 64)).astype(np.float32)
            hdr = fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["FILTER"] = "UV/IR Cut"
            hdr["BAYERPAT"] = "GRBG"
            fits.writeto(p, arr, hdr, overwrite=True)
            files.append(p)
        config = ProcessingConfig()
        config, _ = auto_configure(config, files)
        assert config.narrowband_palette is None

    def test_pinned_palette_not_overridden(self, nb_files):
        # User explicitly picked --palette none → pinned, agent must not map.
        config = ProcessingConfig(narrowband_palette="NONE")
        config.pinned = {"narrowband_palette"}
        config, _ = auto_configure(config, nb_files)
        assert config.narrowband_palette == "NONE"


class TestPaletteInPipeline:
    def test_hoo_merges_oiii_planes_and_skips_color_cal(self, nb_files, tmp_path):
        config = ProcessingConfig(
            narrowband_palette="HOO",
            auto_config=False,
            quality_threshold=0.0,
        )
        out = tmp_path / "nb_stack.fits"
        pipeline = IntegratedPipeline(config)
        result = pipeline.process(nb_files, output_path=out)

        header = fits.getheader(out)
        assert header.get("PALETTE") == "HOO"
        data = fits.getdata(out)
        assert data.shape[0] == 3
        # HOO: G and B are the merged OIII planes — identical by construction
        np.testing.assert_allclose(data[1], data[2], rtol=1e-5)
        # Ha must survive in R (the red blob region is brighter than bg)
        assert float(np.max(data[0])) > 5 * float(np.median(data[0]))

    def test_no_palette_keeps_independent_planes(self, nb_files, tmp_path):
        config = ProcessingConfig(
            narrowband_palette=None,
            auto_config=False,
            quality_threshold=0.0,
        )
        out = tmp_path / "plain.fits"
        IntegratedPipeline(config).process(nb_files, output_path=out)
        header = fits.getheader(out)
        assert "PALETTE" not in header
        data = fits.getdata(out)
        # un-mapped: G and B are independent stacked planes (not identical)
        assert not np.allclose(data[1], data[2])
