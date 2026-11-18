"""AP-27 (card 62): ``equalize_cfa`` stops locking the engines out.

The clauses are gone (fused-unsupported, v2 eligibility, v2 unsupported —
pinned in ``tests/test_pilot_plan.py``), and the gains ride the new sites in
the tiled path's order: **calibrate → CFA gains → cosmetic/debayer**.

* fused: ``fused_gpu.prep_frames_with_gains`` (module-level so the
  composition is testable without a GPU — the fused route itself is
  CUDA-only and its end-to-end equalise acceptance stays deferred per
  doctrine #10, card 62 §3).
* drizzle v2: ``drizzle_io.drizzle_fits_reference(frame_gains_for=...)``
  applies the per-frame site-class gains after calibration and before the
  normalize coefficients.
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits

from astrostack.backends import CpuBackend
from astrostack.cfa import RegistrationEstimate
from astrostack.stacking.drizzle_core import DrizzleParams
from astrostack.stacking.drizzle_io import drizzle_fits_reference
from astrostack.stacking.fused_gpu import prep_frames_with_gains

GAINS = {"R": 2.0, "G1": 1.0, "G2": 1.0, "B": 0.5}


def _raw_mosaic(seed=0, size=32):
    rng = np.random.default_rng(seed)
    m = (1000 + 50 * rng.random((size, size))).astype(np.float32)
    # distinct class levels so gains are observable per parity
    m[0::2, 0::2] += 500.0   # G1 sites for GRBG
    m[0::2, 1::2] += 1500.0  # R
    m[1::2, 0::2] += 2500.0  # B
    m[1::2, 1::2] += 500.0   # G2
    return m


class _RecorderBackend:
    """CpuBackend's calibration + a recording prep_rgb_lum (GPU-free)."""

    def __init__(self):
        self._cpu = CpuBackend()
        self.captured = []

    def calibrate_frame(self, frame, **kw):
        return self._cpu.calibrate_frame(frame, **kw)

    def prep_rgb_lum(self, frames, **kw):
        self.captured.append((np.asarray(frames).copy(), kw))
        return "RGB", "LUM"


def test_fused_prep_without_gains_is_the_historical_call():
    raw = [_raw_mosaic()]
    bias = np.full((32, 32), 10.0, dtype=np.float32)
    rec = _RecorderBackend()
    prep_frames_with_gains(
        raw, ["f0"], backend=rec, bias=bias, dark=None,
        dark_bias_subtracted=False, flat=None, flat_mean=None,
        cfa="GRBG", warm_fraction=0.0, gains_for=None,
    )
    frames, kw = rec.captured[0]
    np.testing.assert_array_equal(frames[0], raw[0])
    assert kw["bias"] is bias, "the equalise-off route must keep its calib args"


def test_fused_prep_gains_follow_the_tiled_order():
    """calibrate → gains (not gains → calibrate): a non-trivial bias makes
    the two orders differ, and the recorded input must match the tiled one."""
    from astrostack.fits_stack import _apply_cfa_gains_inplace

    raw = [_raw_mosaic(seed=1)]
    bias = np.full((32, 32), 10.0, dtype=np.float32)
    rec = _RecorderBackend()
    prep_frames_with_gains(
        raw, ["f0"], backend=rec, bias=bias, dark=None,
        dark_bias_subtracted=False, flat=None, flat_mean=None,
        cfa="GRBG", warm_fraction=0.0, gains_for=lambda p: GAINS,
    )
    frames, kw = rec.captured[0]

    want = CpuBackend().calibrate_frame(
        raw[0], bias=bias, dark=None, dark_bias_subtracted=False,
        flat=None, flat_mean=None,
    )
    _apply_cfa_gains_inplace(want, "GRBG", GAINS)
    wrong_arr = raw[0].copy()
    _apply_cfa_gains_inplace(wrong_arr, "GRBG", GAINS)  # in-place (returns None)
    wrong_order = CpuBackend().calibrate_frame(
        wrong_arr, bias=bias, dark=None, dark_bias_subtracted=False,
        flat=None, flat_mean=None,
    )
    np.testing.assert_array_equal(frames[0], want)
    assert not np.array_equal(frames[0], wrong_order), (
        "gains→calibrate matched calibrate→gains — the order test is vacuous "
        "for this fixture")
    assert kw["bias"] is None, "calibration must not run twice"


def test_drizzle_frame_gains_apply_per_class(tmp_path):
    """drizzle_fits_reference gains land per site class, after calibration."""
    size = 32
    raw = _raw_mosaic(seed=2, size=size).astype(np.uint16)
    paths = []
    for i in range(2):
        p = tmp_path / f"f{i}.fit"
        hdu = fits.PrimaryHDU(data=raw)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(p, overwrite=True)
        paths.append(p)
    estimates = [
        RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=1.0, method="IDENTITY", dx=0.0, dy=0.0,
        )
        for _ in paths
    ]
    params = DrizzleParams(scale=1.0, units="counts", cfa="GRBG")

    base = tmp_path / "base.fits"
    gained = tmp_path / "gained.fits"
    drizzle_fits_reference(paths, estimates, base, (size, size), params,
                           backend="core", overwrite=True)
    drizzle_fits_reference(paths, estimates, gained, (size, size), params,
                           frame_gains_for=lambda p: GAINS,
                           backend="core", overwrite=True)

    a = np.asarray(fits.getdata(base), dtype=np.float64)
    b = np.asarray(fits.getdata(gained), dtype=np.float64)
    assert a.ndim == 3 and a.shape[0] == 3, a.shape  # CFA routed per plane
    # plane ratios == the site-class gains (G1 = G2 = 1.0 pools into G)
    for plane, cls in ((0, "R"), (1, "G1"), (2, "B")):
        ratio = b[plane] / a[plane]
        ok = np.isfinite(ratio)
        assert ok.any(), (cls, "no finite drops")
        assert np.allclose(ratio[ok], GAINS[cls], rtol=1e-6), (
            cls, float(np.median(ratio[ok])))
    assert fits.getheader(gained)["EQCFA"] is True
    assert "EQCFA" not in fits.getheader(base)
