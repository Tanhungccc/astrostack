"""Field-rotation gate tests: real rotation with strong consensus must be
accepted (long unguided sessions); garbage matches with plausible-looking
rotation must still be rejected (the wedge-artifact protection)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage as nd

from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
)


def _star_field(size: int, n_stars: int, seed: int = 0):
    """Irregular star field with realistic Gaussian PSFs (FWHM ~3.8 px)."""
    rng = np.random.default_rng(seed)
    img = rng.poisson(300.0, (size, size)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n_stars):
        x, y = rng.uniform(15, size - 15, size=2)
        amp = rng.uniform(6000, 10000)
        img += (amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2))).astype(np.float32)
    return img, rng


def _fits(path, arr):
    hdr = fits.Header()
    hdr["IMAGETYP"] = "LIGHT"
    hdr["BAYERPAT"] = "GRBG"
    fits.writeto(path, arr, hdr, overwrite=True)
    return path


class TestRotationGate:
    def test_real_rotation_with_consensus_accepted(self, tmp_path):
        """5 deg field rotation + drift, 30 stars: must be registered and
        stacked — this is the long-unguided-session case."""
        img, _ = _star_field(256, 30, seed=0)
        rot = nd.rotate(img, 5.0, order=3, reshape=False, mode="nearest")
        mov = nd.shift(rot, (4.0, -7.0), order=3, mode="nearest")

        f0 = _fits(tmp_path / "r0.fits", img)
        f1 = _fits(tmp_path / "r1.fits", mov)
        pipeline = IntegratedPipeline(
            ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
        )
        result = pipeline.process([f0, f1], output_path=tmp_path / "s.fits")
        assert result.processed_count == 2, result.warnings
        # rotation was applied, not just translation: check the per-frame
        # matrix actually rotates
        mat = result.metadata["per_frame"][1]["registration_matrix"]
        assert mat is not None
        lin = np.asarray(mat)[:2, :2]
        measured = float(np.degrees(np.arctan2(lin[1, 0], lin[0, 0])))
        assert 4.0 < measured < 6.0, f"rotation not fitted: {measured:.2f} deg"

    def test_rotation_without_consensus_rejected(self, tmp_path):
        """5 deg rotation but only ~5 stars: no consensus — must be
        rejected, not stacked with a guessed transform."""
        img, _ = _star_field(256, 5, seed=1)
        rot = nd.rotate(img, 5.0, order=3, reshape=False, mode="nearest")
        mov = nd.shift(rot, (2.0, 3.0), order=3, mode="nearest")

        f0 = _fits(tmp_path / "r0.fits", img)
        f1 = _fits(tmp_path / "r1.fits", mov)
        pipeline = IntegratedPipeline(
            ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
        )
        result = pipeline.process([f0, f1], output_path=tmp_path / "s.fits")
        # frame 1 must be rejected (registration), only reference stacks
        assert result.processed_count == 1
        reasons = " ".join(
            m.get("rejection_reason") or ""
            for m in result.metadata["per_frame"]
        )
        assert "Registration" in reasons or result.rejected_count >= 1

    def test_extreme_rotation_rejected(self, tmp_path):
        """30 deg rotation is beyond the plausibility cap — rejected even
        with many stars (tripod bump / wrong-frame protection)."""
        img, _ = _star_field(256, 30, seed=2)
        mov = nd.rotate(img, 30.0, order=3, reshape=False, mode="nearest")

        f0 = _fits(tmp_path / "r0.fits", img)
        f1 = _fits(tmp_path / "r1.fits", mov)
        pipeline = IntegratedPipeline(
            ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
        )
        result = pipeline.process([f0, f1], output_path=tmp_path / "s.fits")
        assert result.processed_count == 1

    def test_translation_drift_still_accepted(self, tmp_path):
        """Pure translation (the common case) unaffected by the new gate."""
        img, _ = _star_field(256, 30, seed=3)
        mov = nd.shift(img, (-6.3, 9.1), order=3, mode="nearest")

        f0 = _fits(tmp_path / "r0.fits", img)
        f1 = _fits(tmp_path / "r1.fits", mov)
        pipeline = IntegratedPipeline(
            ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
        )
        result = pipeline.process([f0, f1], output_path=tmp_path / "s.fits")
        assert result.processed_count == 2
