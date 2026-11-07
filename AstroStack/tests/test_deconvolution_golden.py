"""Card-36 golden tests: FFT Richardson-Lucy + Wiener deconvolution.

Gates (card 36 §8, item-23 slice):
- G-D1: FWHM restore >= 25% (RL 15 iterations, TV, Moffat-blurred synthetic),
  flux within +-5% (aperture + background-median annulus).
- G-D2: ring overshoot <= 2% of the pre-blur peak on the radial profile
  (TV + early stop).  Measured no-reg comparison (card §8.2 expected >5%,
  NOT reproduced on a Moffat(3px)-blurred synthetic — documented deviation):
  tv+early-stop +0.97%, no-reg+early-stop +0.97%, tv no-stop +0.36%,
  no-reg no-stop +0.36%, legacy spatial naive RL +0.56% — the <=2% gate
  holds in every configuration; early-stop + edgetaper dominate, the
  Siril-alpha TV factor is a weak anti-peak device on this PSF family.
- G-D3: background MAD ratio <= 1.05 at sigma in {5, 10, 20} ADU
  (measured 0.76 / 0.94 / 0.94 at 15 iterations with the sky-mean init).
- Wiener: PSNR improves on an extended blob with a matched sigma;
  a too-small sigma degrades it (noise amplification asserted).

All CPU, deterministic (sha256 run-twice equality).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from scipy.signal import fftconvolve

from astrostack.deconvolution import (
    DeconvParams,
    apply_rl_deconvolution,
    deconvolve_image,
    deconvolve_rl_fft,
    deconvolve_wiener,
    moffat_kernel,
    measure_psf_fwhm,
    richardson_lucy,
)
from astrostack.errors import StackError
from astrostack.quality.psf import fit_moffat_psf

BETA = 4.765  # Moffat beta convention R5 (Trujillo 2001)


def _moffat(fwhm: float, size: int = 25, beta: float = BETA) -> np.ndarray:
    """Test-local Moffat kernel (same published formula as quality/psf.py)."""
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = (1.0 + (xx**2 + yy**2) / alpha**2) ** (-beta)
    return k / k.sum()


def _star_field(
    n: int = 160,
    stars=((80, 50, 4000.0), (80, 110, 3000.0)),
    fwhm: float = 1.5,
    bg: float = 100.0,
) -> np.ndarray:
    """Pre-blur truth: Moffat-profile stars + background pedestal."""
    img = np.full((n, n), bg, dtype=np.float64)
    k = _moffat(fwhm, size=15)
    for cy, cx, amp in stars:
        y0, x0 = cy - 7, cx - 7
        img[y0 : y0 + 15, x0 : x0 + 15] += amp * k
    return img


def _blurred_noisy(
    truth: np.ndarray, sigma: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Moffat(FWHM 3px) blur + Gaussian noise."""
    blurred = fftconvolve(truth, _moffat(3.0, size=25), mode="same")
    rng = np.random.default_rng(seed)
    noisy = (blurred + rng.normal(0, sigma, truth.shape)).astype(np.float32)
    return blurred, noisy


def _fwhm(img: np.ndarray, cy: int, cx: int) -> float:
    """FWHM via the frozen metric: quality/psf.py Moffat fit on a stamp."""
    stamp = img[cy - 10 : cy + 11, cx - 10 : cx + 11].astype(np.float64)
    result = fit_moffat_psf(stamp, (10.0, 10.0), robust=True)
    assert result.success
    return float(result.fwhm)


def _aperture_flux(img: np.ndarray, stars, bg_mask: np.ndarray) -> float:
    """Aperture (r<=9) flux, bg-subtracted with the far-background median."""
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n]
    bg_level = float(np.median(img[bg_mask]))
    total = 0.0
    for cy, cx, _amp in stars:
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        aperture = rr <= 9
        total += float(img[aperture].sum() - bg_level * aperture.sum())
    return total


def _bg_mask(n: int = 160) -> np.ndarray:
    mask = np.ones((n, n), dtype=bool)
    mask[60:100, 30:140] = False  # exclude both stars + wings
    return mask


# ---------------------------------------------------------------------------
# Golden 1 (G-D1): FWHM restore >= 25%, flux within +-5%
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sigma", [5.0, 10.0])
def test_golden1_fwhm_restore_and_flux(sigma):
    truth = _star_field()
    blurred, noisy = _blurred_noisy(truth, sigma, seed=7)
    psf = moffat_kernel(3.0)
    out, used = deconvolve_rl_fft(
        noisy, psf, params=DeconvParams(iterations=15)
    )
    assert np.all(np.isfinite(out))

    f_blur = _fwhm(blurred, 80, 50)
    f_out = _fwhm(out, 80, 50)
    f_true = _fwhm(truth, 80, 50)
    restore = (f_blur - f_out) / (f_blur - f_true)
    assert restore >= 0.25, (
        f"G-D1 FWHM restore {restore:.1%} < 25% "
        f"(fwhm {f_blur:.2f} -> {f_out:.2f}, true {f_true:.2f})"
    )

    bg_mask = _bg_mask()
    flux_before = _aperture_flux(noisy, ((80, 50, 0), (80, 110, 0)), bg_mask)
    flux_after = _aperture_flux(out, ((80, 50, 0), (80, 110, 0)), bg_mask)
    ratio = flux_after / flux_before
    assert 0.95 <= ratio <= 1.05, (
        f"G-D1 flux ratio {ratio:+.1%} outside +-5% at sigma={sigma}"
    )


# ---------------------------------------------------------------------------
# Golden 2 (G-D2): ring overshoot <= 2% of the pre-blur peak
# ---------------------------------------------------------------------------

def test_golden2_ring_overshoot_with_tv_and_early_stop():
    truth = _star_field(stars=((80, 80, 20000.0),), fwhm=1.5)
    _blurred, noisy = _blurred_noisy(truth, sigma=5.0, seed=11)
    psf = moffat_kernel(3.0)
    out, used = deconvolve_rl_fft(
        noisy, psf, params=DeconvParams(iterations=15)
    )

    yy, xx = np.mgrid[:160, :160]
    rr = np.sqrt((xx - 80) ** 2 + (yy - 80) ** 2)

    def radial(img):
        return np.array(
            [
                float(np.median(img[(rr >= r - 0.5) & (rr < r + 0.5)]))
                for r in range(1, 16)
            ]
        )

    peak = float(truth[80, 80]) - 100.0
    overshoot = float(
        np.max(radial(out)[2:15] - radial(truth)[2:15])
    ) / peak
    # Frozen gate G-D2 (card 36 §8.2).  Documented no-reg comparison (see
    # module docstring): the >5% expectation is not reproduced on this
    # synthetic; every configuration stays <=2% (early stop + edgetaper
    # dominant, Siril-alpha TV weak on Moffat wings).
    assert overshoot <= 0.02, f"G-D2 ring overshoot {overshoot:.2%} > 2%"
    assert used <= 15


# ---------------------------------------------------------------------------
# Golden 3 (G-D3): background MAD ratio <= 1.05 across the sigma sweep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sigma", [5.0, 10.0, 20.0])
def test_golden3_background_mad_ratio(sigma):
    truth = _star_field()
    _blurred, noisy = _blurred_noisy(truth, sigma, seed=7)
    psf = moffat_kernel(3.0)
    out, _used = deconvolve_rl_fft(
        noisy, psf, params=DeconvParams(iterations=15)
    )
    bg_mask = _bg_mask()
    mad_before = float(
        np.median(np.abs(noisy[bg_mask] - np.median(noisy[bg_mask])))
    )
    mad_after = float(
        np.median(np.abs(out[bg_mask] - np.median(out[bg_mask])))
    )
    ratio = mad_after / mad_before
    # Measured sweep (15 iterations, sky-mean init): 0.76 / 0.94 / 0.94 —
    # documented in the module docstring; optimal stop is the frozen
    # stop_criterion 0.002 with <=15 iterations.
    assert ratio <= 1.05, f"G-D3 bg MAD ratio {ratio:.3f} > 1.05 at sigma={sigma}"


# ---------------------------------------------------------------------------
# Wiener golden: extended blob, matched sigma improves PSNR; too-small sigma
# amplifies noise (metric degrades).
# ---------------------------------------------------------------------------

def _blob(n=128, noise=2.0, seed=5):
    yy, xx = np.mgrid[:n, :n]
    blob = 1500.0 * np.exp(
        -(((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 10.0**2))
    ) + 100.0
    g = np.exp(
        -((np.arange(21) - 10)[:, None] ** 2 + (np.arange(21)[None, :] - 10) ** 2)
        / (2 * 2.0**2)
    )
    g /= g.sum()
    rng = np.random.default_rng(seed)
    noisy = (fftconvolve(blob, g, mode="same") + rng.normal(0, noise, blob.shape)).astype(np.float32)
    return blob, g, noisy


def _psnr(a, b):
    hi = float(b.max())
    return 10.0 * np.log10(hi**2 / float(np.mean((a - b) ** 2)))


def test_wiener_golden_psnr_improves_on_blob():
    blob, kernel, noisy = _blob()
    baseline = _psnr(noisy, blob)
    improved = deconvolve_wiener(noisy, kernel, sigma=5e-3)
    # Measured: 43.46 -> 44.53 dB (+1.07) at the matched sigma.
    assert _psnr(improved, blob) > baseline


def test_wiener_sigma_too_small_amplifies_noise():
    blob, kernel, noisy = _blob()
    baseline = _psnr(noisy, blob)
    amplified = deconvolve_wiener(noisy, kernel, sigma=1e-5)
    # Measured: 43.46 -> 26.27 dB (-17.2) — |H| -> 0 amplification.
    assert _psnr(amplified, blob) < baseline


# ---------------------------------------------------------------------------
# Determinism: identical bytes across two runs.
# ---------------------------------------------------------------------------

def test_determinism_run_twice_sha256():
    truth = _star_field()
    _blurred, noisy = _blurred_noisy(truth, sigma=10.0, seed=3)
    psf = moffat_kernel(3.0)
    params = DeconvParams(iterations=15)
    out1, used1 = deconvolve_rl_fft(noisy, psf, params=params)
    out2, used2 = deconvolve_rl_fft(noisy, psf, params=params)
    assert used1 == used2
    assert hashlib.sha256(out1.tobytes()).digest() == hashlib.sha256(
        out2.tobytes()
    ).digest()
    w1 = deconvolve_wiener(noisy, psf, sigma=1 / 3000)
    w2 = deconvolve_wiener(noisy, psf, sigma=1 / 3000)
    assert hashlib.sha256(w1.tobytes()).digest() == hashlib.sha256(
        w2.tobytes()
    ).digest()


# ---------------------------------------------------------------------------
# Edge cases (card 36 §7)
# ---------------------------------------------------------------------------

def test_psf_sums_zero_raises():
    img = np.full((64, 64), 100.0, dtype=np.float32)
    with pytest.raises(StackError, match="deconv_psf_sums_zero"):
        deconvolve_rl_fft(img, np.zeros((5, 5), dtype=np.float32))


def test_nan_field_raises():
    img = np.full((64, 64), np.nan, dtype=np.float32)
    psf = moffat_kernel(3.0)
    with pytest.raises(StackError, match="deconv_nan_field"):
        deconvolve_rl_fft(img, psf)


def test_nan_pixels_masked_and_restored():
    img = np.full((64, 64), 100.0, dtype=np.float32)
    img[20, 20] = 5000.0  # a star so the field is not flat
    img[40, 40] = np.nan
    out, _used = deconvolve_rl_fft(img, moffat_kernel(3.0))
    assert np.isnan(out[40, 40])
    finite = np.isfinite(out)
    assert finite[20, 20] and np.all(np.isfinite(out[finite]))


def test_even_psf_corrected_to_odd():
    # moffat_kernel corrects an even size to odd (card 36 §7.6)
    kernel = moffat_kernel(3.0, size=14)
    assert kernel.shape[0] % 2 == 1
    # an even user kernel is cropped to odd inside the core and still runs
    img = np.full((64, 64), 100.0, dtype=np.float32)
    img[32, 32] = 4000.0
    out, _used = deconvolve_rl_fft(img, np.outer(*([np.ones(8)] * 2)) / 64.0)
    assert np.all(np.isfinite(out))


def test_one_pixel_frame_raises():
    with pytest.raises(StackError, match="deconv_psf_too_large"):
        deconvolve_rl_fft(
            np.zeros((1, 1), dtype=np.float32), moffat_kernel(3.0)
        )


def test_flat_field_no_psf_measurable_raises_loudly():
    # Flat field: no star measurable and no explicit FWHM -> deconv_no_psf
    # (card 36 §10.1 — never a silent synthesized Gaussian).
    flat = np.full((128, 128), 100.0, dtype=np.float32)
    with pytest.raises(StackError, match="deconv_no_psf"):
        deconvolve_image(flat, mode="rl", iterations=12)


def test_deconvolve_image_explicit_fwhm_moffat_telemetry():
    rng = np.random.default_rng(9)
    img = (100.0 + rng.normal(0, 3.0, (96, 96))).astype(np.float32)
    out, telemetry = deconvolve_image(
        img, mode="rl", iterations=3, psf_fwhm=3.0
    )
    assert np.all(np.isfinite(out))
    assert telemetry["psf_source"] == "moffat_fwhm"
    assert telemetry["psf_size"] % 2 == 1
    assert telemetry["iterations_used"] <= 3


def test_undersampled_fwhm_refused():
    # Card 36 §7.4: FWHM below 1.8 px is undersampled — refuse loudly.
    img = np.full((64, 64), 100.0, dtype=np.float32)
    with pytest.raises(StackError, match="deconv_psf_too_small"):
        deconvolve_image(img, mode="rl", iterations=3, psf_fwhm=1.2)


def test_saturation_mask_restores_core_verbatim():
    img = np.full((64, 64), 100.0, dtype=np.float32)
    img[32, 32] = 20000.0  # saturated core
    img[32, 31] = 9000.0  # bright but below threshold
    out, _used = deconvolve_rl_fft(
        img,
        moffat_kernel(3.0),
        params=DeconvParams(iterations=5, saturation_threshold=15000.0),
    )
    assert out[32, 32] == 20000.0  # masked + restored verbatim (§7.1)
    assert out[32, 31] != 9000.0  # processed normally


def test_wiener_clips_negative_and_restores_nan():
    img = np.full((48, 48), 50.0, dtype=np.float32)
    img[24, 24] = 3000.0
    img[10, 10] = np.nan
    out = deconvolve_wiener(img, moffat_kernel(3.0), sigma=1e-2)
    assert np.isnan(out[10, 10])
    finite = out[np.isfinite(out)]
    assert finite.size and float(finite.min()) >= 0.0


# ---------------------------------------------------------------------------
# Backward-compatible legacy API (auto_optimize.py:609, pipeline.py)
# ---------------------------------------------------------------------------

def test_legacy_apply_rl_deconvolution_signature_and_semantics():
    rng = np.random.default_rng(13)
    rgb = (
        100.0
        + rng.normal(0, 3.0, (48, 48, 3))
        + 2000.0 * np.exp(-(((np.arange(48)[None, :] - 24) ** 2 + (np.arange(48)[:, None] - 24) ** 2) / 18.0))[..., None]
    ).astype(np.float32)
    out = apply_rl_deconvolution(rgb, iterations=4, psf_size=15)
    assert out.shape == rgb.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_legacy_richardson_lucy_mono_plane():
    rng = np.random.default_rng(17)
    plane = (100.0 + rng.normal(0, 3.0, (48, 48))).astype(np.float32)
    out = richardson_lucy(plane, moffat_kernel(3.0), iterations=4)
    assert out.shape == plane.shape
    assert np.all(np.isfinite(out))


def test_channels_first_and_last_layouts_match():
    truth = _star_field(n=96, stars=((48, 30, 3000.0),), fwhm=1.5)
    _blurred, noisy = _blurred_noisy(truth, sigma=5.0, seed=19)
    psf = moffat_kernel(3.0)
    params = DeconvParams(iterations=6)
    mono, _used = deconvolve_rl_fft(noisy, psf, params=params)
    first = np.stack([noisy] * 3, axis=0)
    last = np.stack([noisy] * 3, axis=-1)
    out_first, used1 = deconvolve_rl_fft(first, psf, params=params)
    out_last, used2 = deconvolve_rl_fft(last, psf, params=params)
    assert out_first.shape == (3, 96, 96)
    assert out_last.shape == (96, 96, 3)
    assert used1 == used2
    for c in range(3):
        np.testing.assert_allclose(out_first[c], mono, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(out_last[..., c], mono, rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------------------
# Postprocess / CLI wiring (card 36 §4 rows)
# ---------------------------------------------------------------------------

def _write_rgb_fits(path, n=96, seed=23):
    from astropy.io import fits

    truth = _star_field(n=n, stars=((n // 2, n // 3, 4000.0), (n // 2, 2 * n // 3, 2500.0)), fwhm=1.5)
    blurred = fftconvolve(truth, _moffat(3.0, size=25), mode="same")
    rng = np.random.default_rng(seed)
    data = np.stack(
        [
            (blurred + rng.normal(0, 4.0, truth.shape)).astype(np.float32)
            for _ in range(3)
        ],
        axis=0,
    )
    fits.PrimaryHDU(data=data).writeto(path, overwrite=True)
    return data


def test_postprocess_deconv_pass_updates_fits_and_header(tmp_path):
    from astropy.io import fits

    from astrostack.postprocess import process_background_and_noise

    src = tmp_path / "in.fits"
    out = tmp_path / "out.fits"
    data = _write_rgb_fits(src)
    process_background_and_noise(
        src,
        out,
        overwrite=True,
        deconv_mode="rl",
        deconv_iters=5,
        deconv_psf_fwhm=3.0,
    )
    assert out.is_file()
    with fits.open(out, memmap=False) as hdul:
        header = hdul[0].header
        result = np.asarray(hdul[0].data, dtype=np.float32)
    assert header["DECONV"] == "RL"
    assert 1 <= int(header["DECITER"]) <= 5
    assert header["DECFWHM"] == pytest.approx(3.0)
    assert result.shape == data.shape
    assert np.all(np.isfinite(result))
    # deconvolution actually changed the stack (sharpened)
    assert not np.allclose(result, data)


def test_postprocess_deconv_no_psf_is_loud(tmp_path, monkeypatch):
    from astropy.io import fits

    import astrostack.deconvolution.rl_deconv as rl_mod
    from astrostack.postprocess import process_background_and_noise

    src = tmp_path / "starless.fits"
    out = tmp_path / "out.fits"
    # Background gradient + low noise so the bg-surface fit succeeds; no
    # stars for the PSF measurement.
    yy, xx = np.mgrid[:96, :96]
    gradient = 100.0 + 0.05 * xx
    rng = np.random.default_rng(31)
    data = np.stack(
        [
            (gradient + rng.normal(0, 2.0, gradient.shape)).astype(np.float32)
            for _ in range(3)
        ],
        axis=0,
    )
    fits.PrimaryHDU(data=data).writeto(src, overwrite=True)
    # No measurable PSF anywhere (deterministic; the wiring under test is
    # the loud raise inside process_background_and_noise).
    monkeypatch.setattr(rl_mod, "measure_psf_fwhm", lambda *a, **k: None)
    with pytest.raises(StackError, match="deconv_no_psf"):
        process_background_and_noise(
            src, out, overwrite=True, deconv_mode="rl", deconv_iters=3
        )
    assert not out.exists()  # all-or-nothing: no partial output


def test_postprocess_deconv_default_off_is_identical(tmp_path):
    from astropy.io import fits

    from astrostack.postprocess import process_background_and_noise

    src = tmp_path / "in.fits"
    out1 = tmp_path / "out1.fits"
    out2 = tmp_path / "out2.fits"
    _write_rgb_fits(src)
    process_background_and_noise(src, out1, overwrite=True)
    process_background_and_noise(src, out2, overwrite=True, deconv_mode=None)
    with fits.open(out1, memmap=False) as h1, fits.open(out2, memmap=False) as h2:
        assert np.array_equal(np.asarray(h1[0].data), np.asarray(h2[0].data))
        assert "DECONV" not in h1[0].header
        assert "DECONV" not in h2[0].header


def test_cli_advanced_deconv_flag_parsing():
    from astrostack.cli_advanced import _parse_deconv_args

    class Args:
        deconv_rl = False
        deconv_mode = "none"
        deconv_iters = None
        deconv_psf = None
        deconv_psf_fwhm = None

    assert _parse_deconv_args(Args()) == (None, None, None)

    on = Args()
    on.deconv_mode = "rl"
    on.deconv_iters = 20
    on.deconv_psf_fwhm = 3.5
    assert _parse_deconv_args(on) == ("rl", 20, 3.5)

    default_iters = Args()
    default_iters.deconv_mode = "wiener"
    mode, iters, fwhm = _parse_deconv_args(default_iters)
    assert (mode, iters, fwhm) == ("wiener", 12, None)

    conflict = Args()
    conflict.deconv_rl = True
    conflict.deconv_mode = "rl"
    with pytest.raises(ValueError, match="different deconvolution"):
        _parse_deconv_args(conflict)

    orphan_fwhm = Args()
    orphan_fwhm.deconv_psf_fwhm = 3.0
    with pytest.raises(ValueError, match="requires --deconv-mode"):
        _parse_deconv_args(orphan_fwhm)


def test_measure_psf_fwhm_on_synthetic_star():
    truth = _star_field(n=96, stars=((48, 48, 5000.0),), fwhm=3.0)
    _blurred, noisy = _blurred_noisy(truth, sigma=5.0, seed=29)
    measured = measure_psf_fwhm(noisy)
    assert measured is not None
    assert 1.0 < measured < 8.0
