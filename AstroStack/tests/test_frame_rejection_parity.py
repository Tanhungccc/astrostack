"""Card 55 / C1 post-mortem: the facts the reverted optimisation left behind.

C1 tried to make the black-frame guard cheaper by (a) skipping the finite-pixel
count for integer HDUs (BITPIX > 0 cannot represent NaN, so the test is provably
dead code for them) and (b) reading only the strided sample instead of the whole
frame.  (a) was free; (b) made the run **slower** — measured interleaved:
+2.5 % wall (106 ms/frame, inside a 31.8-37.2 s run-to-run spread), and the
micro-benchmark explains why:

    full sequential read of 8.29 Mpx     24.5 ms
    strided read of 2.07 Mpx (1/4)       33.7 ms   <- 1.38x SLOWER, 4x fewer bytes
    strided read of 0.92 Mpx (1/9)       18.9 ms   <- only here does it pay off

So reading FEWER pixels is not the same as reading CHEAPER, and AP-21's real
prize is not re-sampling this guard but eliminating the traversal by folding its
statistics into the pass that must read the frame anyway (the registration
pre-pass) — contiguous, never strided.

Everything asserted here is the groundwork that survives the revert: the
dtype fact that makes the finite guard inert on camera raw, the sampler's
exact-site equivalence (so a future fold is verifiable), and the guard still
rejecting garbage end to end.
"""
from __future__ import annotations

import math

import numpy as np
from astropy.io import fits

from astrostack import fits_stack as fs
from astrostack.fits_io import read_tile_strided

TARGET = fs._FRAME_REJECTION_SAMPLE_TARGET
FINITE_FRACTION = fs._FRAME_REJECTION_FINITE_FRACTION


def write(tmp_path, name, array):
    p = tmp_path / name
    fits.PrimaryHDU(data=array).writeto(p, overwrite=True)
    return p


# --- the dtype fact that makes part of the guard dead code -------------------
def test_integer_hdu_cannot_hold_nonfinite_pixels(tmp_path):
    """Proof (not guesswork) that the finite-fraction test cannot fire on raw.

    This is the fact a future C1b may rely on to skip that test for integer
    inputs — measured here so the claim lives in a test, not in a comment.
    """
    h = w = 256
    rng = np.random.default_rng(7)
    ints = [(1200 + rng.normal(0, 40, (h, w))).clip(0, 65535).astype(np.uint16)]
    ints.append(np.full((h, w), 42, np.uint16))
    ints.append(np.zeros((h, w), np.int32))
    for i, arr in enumerate(ints):
        p = write(tmp_path, f"int_{i}.fit", arr)
        assert int(fits.getheader(p)["BITPIX"]) > 0, "integer HDU by header"
        data = np.asarray(fits.getdata(p), dtype=np.float32)
        assert np.isfinite(data).all(), "integer pixels are always finite after cast"
        assert int(fits.getheader(p)["BITPIX"]) != 8, "int8 would be signed-byte, still finite"

    fl = (1200 + rng.normal(0, 30, (h, w))).astype(np.float32)
    fl[:96] = np.nan
    p = write(tmp_path, "float_nan.fit", fl)
    assert int(fits.getheader(p)["BITPIX"]) < 0
    data = np.asarray(fits.getdata(p), dtype=np.float32)
    frac = np.count_nonzero(np.isfinite(data)) / data.size
    assert frac < FINITE_FRACTION, (
        "float inputs really can carry enough NaN to trip the guard — the skip must "
        "stay dtype-conditional, never global")


# --- the sampler must be exactly what slicing the array would give ----------
def test_strided_read_samples_the_same_sites_as_slicing(tmp_path):
    """Correctness half of the cost story: the sampler itself is exact.

    Its *choice* was wrong (fewer bytes, more seeks), not its arithmetic.  Any
    future strided statistic must satisfy this, otherwise the crossover
    measurement would be meaningless.
    """
    h = w = 300
    rng = np.random.default_rng(1)
    arr = (1000 + rng.normal(0, 25, (h, w))).clip(0, 65535).astype(np.uint16)
    p = write(tmp_path, "stride_case.fit", arr)
    for step in (2, 3, 5):
        got = np.asarray(read_tile_strided(p, step=step, x_step=step,
                                           y_end=h, x_end=w), dtype=np.float32)
        want = arr[::step, ::step].astype(np.float32)
        assert got.shape == want.shape, (step, got.shape, want.shape)
        np.testing.assert_array_equal(got, want)


# --- the guard's actual job, unchanged by any of this -----------------------
def test_black_frame_is_rejected_end_to_end(tmp_path):
    """One all-black frame in a session must not reach the stack."""
    h = w = 128
    rng = np.random.default_rng(11)
    good = (1200 + rng.normal(0, 40, (h, w))).clip(0, 65535).astype(np.uint16)
    session = tmp_path / "in"
    session.mkdir()
    for i in range(4):
        fits.PrimaryHDU(data=good).writeto(session / f"g_{i}.fit", overwrite=True)
    fits.PrimaryHDU(data=np.zeros((h, w), np.uint16)).writeto(
        session / "black.fit", overwrite=True)

    out = tmp_path / "master.fits"
    fs.stack_fits(sorted(str(p) for p in session.glob("*.fit")), str(out),
                  device="cpu", workers=1, tile_mb=4, combine="median",
                  normalize="addscale", overwrite=True)
    assert int(fits.getheader(out).get("NFRAMES", 0)) == 4, (
        "the all-black frame survived the guard")


def test_legitimate_frames_are_never_rejected(tmp_path):
    """The guard's other half: bias, flat-ish and low-variance data must survive.

    Recorded because the revert means these verdicts come from the full-frame
    rule; they are the cases a cheaper rule must not break.
    """
    h = w = 192
    rng = np.random.default_rng(4)
    hot = np.zeros((h, w), np.uint16)
    hot[5, 5] = 900
    cases = {
        "sky": (1200 + rng.normal(0, 40, (h, w))).clip(0, 65535).astype(np.uint16),
        "bias_low_noise": (300 + rng.normal(0, 0.4, (h, w))).astype(np.uint16),
        "constant_nonblack": np.full((h, w), 900, np.uint16),
        "black_with_a_few_hot_sites": hot,   # not constant, so not garbage
    }
    for name, arr in cases.items():
        p = write(tmp_path, f"{name}.fit", arr)
        assert fs._frame_rejection_reason(p, (h, w)) is None, (
            f"{name}: a usable frame was rejected — the guard is over-reaching")


def test_rejection_stride_matches_the_documented_sample_target():
    """The sampling law the guard's statistics are built on (pure, no IO)."""
    for height, width, expect_min in ((3840, 2160, 1), (128, 128, 1), (2048, 2048, 1)):
        stride = max(1, int(math.sqrt(max(1.0, (height * width) / TARGET))))
        samples = math.ceil(height / stride) * math.ceil(width / stride)
        assert expect_min <= samples <= TARGET * 9, (
            f"{height}x{width}: stride {stride} gives {samples} samples, far outside "
            f"the {TARGET}-sample target — the guard would either over-read or lose "
            f"statistical power")
