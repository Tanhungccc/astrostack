"""Wave-3 lucky-imaging + RL-deconvolution wiring tests."""
import numpy as np
import pytest
from astropy.io import fits as pyfits

from astrostack.denoise.lucky_imaging import sharpness, lucky_stack
from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
    ProcessingMode,
    StackingMethod,
    improved_rl_deconvolution,
)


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


# --- lucky imaging unit tests ----------------------------------------------

def test_sharpness_ranks_blurred_below_sharp():
    sharp_img = _star_field(blur=0.0, seed=1)
    blurred = _star_field(blur=3.0, seed=1)
    assert sharpness(sharp_img) > sharpness(blurred)


def test_lucky_stack_selects_sharper_frame_and_preserves_shape():
    sharp_img = _star_field(blur=0.0, seed=1)
    blurred = _star_field(blur=3.0, seed=1)
    sel = lucky_stack([sharp_img, blurred], top_fraction=0.5)
    assert sel.shape == sharp_img.shape
    assert np.allclose(sel, sharp_img)  # top 1 of 2 = the sharp frame


# --- improved RL unit tests -------------------------------------------------

def test_improved_rl_sharpens_blurred_star_and_stays_finite():
    from scipy import ndimage

    img = _star_field(blur=0.0, seed=2)
    blurred = ndimage.gaussian_filter(img, 2.5).astype(np.float32)
    rgb = np.stack([blurred] * 3, axis=-1)
    out, used = improved_rl_deconvolution(rgb, iterations=20, psf_size=15)
    assert np.all(np.isfinite(out))
    assert 0 < used <= 20
    assert float(out[..., 0].max()) > float(blurred.max())


def test_improved_rl_treats_grayscale_input():
    img = _star_field(blur=2.0, seed=3)
    out, used = improved_rl_deconvolution(img, iterations=9, psf_size=11)
    assert out.ndim == 2
    assert np.all(np.isfinite(out))


def test_rl_parameter_guards_clamp_in_range():
    img = _star_field(blur=1.0, seed=4)
    rgb = np.stack([img] * 3, axis=-1)
    out, used = improved_rl_deconvolution(rgb, iterations=9999, psf_size=8)
    assert np.all(np.isfinite(out))
    assert used <= 200


# --- pipeline config hook (GUI honors the same ProcessingConfig) ------------

def test_pipeline_honors_wave3_config_dict(tmp_path):
    d = _write_synthetic_frames(tmp_path, n=4)
    files = sorted(d.glob("*.fits"))
    out = tmp_path / "wave3.fits"
    config = ProcessingConfig(
        mode=ProcessingMode.FAST,
        stacking_method=StackingMethod.AVERAGE,
        quality_threshold=0.0,
        use_cuda=False,
        auto_config=False,
        deblend=True,
        lucky_fraction=0.5,
        rl_iters=10,
        rl_psf_size=11,
    )
    res = IntegratedPipeline(config).process(files, output_path=out)
    assert res.metadata["deblend"]["sources"] >= 1
    assert res.metadata["rl_deconv"]["iterations_used"] >= 1
    assert res.metadata["lucky"]["fraction"] == 0.5
    assert any("kept 2/4" in w for w in res.warnings)
    assert out.exists()
    assert (tmp_path / "wave3_sources.fits").exists()
    assert np.all(np.isfinite(res.stacked_image))


# --- CLI smoke (flags off / on, guards) -------------------------------------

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


def test_cli_stack_flags_off_and_on(tmp_path, capsys, monkeypatch):
    _pin_self_check(monkeypatch)
    d = _write_synthetic_frames(tmp_path)
    # all flags off → plain stack, no auxiliary files
    out0 = tmp_path / "off.fits"
    assert _run_cli(
        ["stack", str(d), "-o", str(out0), "--no-auto-config", "--no-gpu"]
    ) == 0
    assert out0.exists()
    assert not (tmp_path / "off_sources.fits").exists()
    # --lucky selects frames on the RAM StreamingStack only: the pilot door
    # refuses it loudly instead of serving it from the old path (card 57 §3)
    with pytest.raises(SystemExit) as exc:
        _run_cli(
            ["stack", str(d), "-o", str(tmp_path / "lucky.fits"),
             "--lucky", "--lucky-fraction", "0.5",
             "--no-auto-config", "--no-gpu"]
        )
    assert "pilot door" in str(exc.value) and "--lucky" in str(exc.value)
    assert not (tmp_path / "lucky.fits").exists(), "refusal must fire before I/O"
    # --deconv-rl applies the improved RL
    out2 = tmp_path / "rl.fits"
    assert _run_cli(
        ["stack", str(d), "-o", str(out2),
         "--deconv-rl", "--deconv-iters", "10", "--deconv-psf", "9",
         "--no-auto-config", "--no-gpu"]
    ) == 0
    assert out2.exists()
    assert "RL deconvolution:" in capsys.readouterr().out


def test_cli_rl_guard_rejects_out_of_range(tmp_path):
    d = _write_synthetic_frames(tmp_path)
    rc = _run_cli(
        ["stack", str(d), "-o", str(tmp_path / "x.fits"),
         "--deconv-rl", "--deconv-iters", "0",
         "--no-auto-config", "--no-gpu"]
    )
    assert rc != 0
    rc = _run_cli(
        ["stack", str(d), "-o", str(tmp_path / "y.fits"),
         "--deconv-rl", "--deconv-psf", "8",
         "--no-auto-config", "--no-gpu"]
    )
    assert rc != 0


def test_cli_lucky_fraction_ge_one_falls_back(tmp_path, capsys, monkeypatch):
    _pin_self_check(monkeypatch)
    d = _write_synthetic_frames(tmp_path)
    out = tmp_path / "fb.fits"
    rc = _run_cli(
        ["stack", str(d), "-o", str(out),
         "--lucky", "--lucky-fraction", "1.0",
         "--no-auto-config", "--no-gpu"]
    )
    assert rc == 0
    assert out.exists()
    assert "falling back" in capsys.readouterr().out
