"""AP-39: Parity and regression suite for Rust-accelerated 4K auto-finish & display stretch kernels.

Verifies exact or <= 1e-4 (<= 0.05 ADU end-to-end on 65k linear masters) parity
between ``astrostack_core_rs.finish`` and the ``ASTROSTACK_DISABLE_RUST=1``
pure-Python reference paths, including NaN coverage state and FITS provenance.
"""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest


def _plant_synthetic_rgb(
    h: int = 192,
    w: int = 256,
    *,
    seed: int = 7,
    pedestal: float = 1200.0,
    with_nan: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = pedestal + 18.0 * (yy / h - 0.5) - 12.0 * (xx / w - 0.5)
    img = np.stack(
        [
            bg * 0.98 + rng.normal(0.0, 3.0, (h, w)),
            bg + rng.normal(0.0, 2.5, (h, w)),
            bg * 1.03 + rng.normal(0.0, 3.2, (h, w)),
        ],
        axis=-1,
    ).astype(np.float32)
    # Extended emission nebula patch
    neb = np.exp(-(((yy - h * 0.55) / 26.0) ** 2 + ((xx - w * 0.45) / 34.0) ** 2))
    img[..., 0] += 180.0 * neb
    img[..., 1] += 60.0 * neb
    img[..., 2] += 45.0 * neb
    # Field stars with slight chromatic fringe + DAR shift on R
    for sy in range(28, h - 24, 34):
        for sx in range(28, w - 24, 38):
            amp = 1400.0 + float(rng.uniform(0.0, 3500.0))
            g = np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.7**2))
            r = np.exp(-((yy - (sy + 0.25)) ** 2 + (xx - (sx - 0.30)) ** 2) / (2.0 * 1.7**2))
            b = np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 2.0**2))
            img[..., 0] += amp * 1.02 * r
            img[..., 1] += amp * g
            img[..., 2] += amp * 1.05 * b
    if with_nan:
        img[:4, :5, :] = np.nan
    return img


def test_median_mad_and_percentile_rust_parity() -> None:
    import astrostack_core_rs as r

    f = getattr(r, "finish", None)
    if f is None:
        pytest.skip("astrostack_core_rs.finish extension not built")

    rng = np.random.default_rng(123)
    arr = rng.normal(250.0, 14.5, size=(129, 257)).astype(np.float32)
    arr[0, :7] = np.nan
    arr[10, 11] = np.inf

    med_rs, mad_rs = f.median_mad_f32_rs(arr)
    fin = arr[np.isfinite(arr)]
    med_py = float(np.median(fin))
    mad_py = 1.4826 * float(np.median(np.abs(fin - med_py)))
    assert abs(med_rs - med_py) <= 1e-4
    assert abs(mad_rs - mad_py) <= 1e-4

    for q in (0.0, 20.0, 50.0, 65.0, 70.0, 99.85, 100.0):
        p_rs = f.percentile_f32_rs(arr, q)
        p_py = float(np.percentile(fin, q))
        assert abs(p_rs - p_py) <= 1e-3, f"q={q}: rs={p_rs}, py={p_py}"


def test_despike_isolated_impulses_rust_vs_python_parity(monkeypatch) -> None:
    from astrostack.color_calib import despike_isolated_impulses

    img = _plant_synthetic_rgb()
    img[50, 70, 0] += 8000.0
    img[95, 120, 2] -= 5000.0

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    out_rs, n_rs = despike_isolated_impulses(img, sigma_thr=12.0)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    out_py, n_py = despike_isolated_impulses(img, sigma_thr=12.0)

    assert n_rs == n_py
    assert n_rs >= 2
    assert np.isnan(out_rs[:4, :5, :]).all()
    np.testing.assert_allclose(
        np.nan_to_num(out_rs, nan=-999.0),
        np.nan_to_num(out_py, nan=-999.0),
        atol=1e-4,
    )


def test_align_rgb_and_fringe_clamp_rust_vs_python_parity(monkeypatch) -> None:
    from astrostack.color_calib import (
        align_rgb_channels_subpixel,
        suppress_star_chromatic_fringe,
    )

    img = _plant_synthetic_rgb(256, 256, seed=42)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    aln_rs, info_rs = align_rgb_channels_subpixel(img)
    fr_rs, n_fr_rs = suppress_star_chromatic_fringe(aln_rs)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    aln_py, info_py = align_rgb_channels_subpixel(img)
    fr_py, n_fr_py = suppress_star_chromatic_fringe(aln_py)

    assert info_rs["applied"] == info_py["applied"] is True
    assert abs(info_rs["n_stars"] - info_py["n_stars"]) <= 1
    assert abs(n_fr_rs - n_fr_py) <= 2
    assert np.isnan(fr_rs[:4, :5, :]).all()
    np.testing.assert_allclose(
        np.nan_to_num(fr_rs, nan=-999.0),
        np.nan_to_num(fr_py, nan=-999.0),
        atol=5e-3,
    )


def test_tiled_background_and_in_memory_parity(tmp_path: Path, monkeypatch) -> None:
    from astrostack.background import tiled_background
    from astrostack.postprocess import (
        apply_tiled_background_in_memory,
        extended_object_mask,
        process_background_and_noise,
    )

    img = _plant_synthetic_rgb(256, 320, seed=11, with_nan=False)
    chw = np.ascontiguousarray(np.moveaxis(img, -1, 0), dtype=np.float32)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    mask_py = extended_object_mask(chw[0])
    bg_py = tiled_background(chw[0], tile_size=64, mask=mask_py)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    mask_rs = extended_object_mask(chw[0])
    bg_rs = tiled_background(chw[0], tile_size=64, mask=mask_rs)
    np.testing.assert_allclose(bg_rs, bg_py, atol=5e-2)

    # In-memory tiled BE matches disk process_background_and_noise(background_model='tiled')
    in_p = tmp_path / "in.fits"
    out_p = tmp_path / "out.fits"
    hdr = fits.Header({"SIMPLE": True, "OBJECT": "SYNTH"})
    fits.PrimaryHDU(chw, header=hdr).writeto(in_p, overwrite=True)

    process_background_and_noise(
        in_p,
        out_p,
        tile_mb=256,
        denoise=False,
        background_model="tiled",
        background_tile=64,
    )
    with fits.open(out_p, memmap=False) as hdu:
        disk_arr = np.asarray(hdu[0].data, dtype=np.float32)
        disk_hdr = hdu[0].header

    mem_arr, mem_hdr = apply_tiled_background_in_memory(chw, hdr, background_tile=64)
    np.testing.assert_allclose(mem_arr, disk_arr, atol=1e-4)
    for k in ("BGPROC", "NOISEMTH", "GHSTMASK", "TRNSMASK", "BGX1", "BGY1"):
        assert mem_hdr[k] == disk_hdr[k]


def test_chroma_denoise_and_auto_ghs_rust_vs_python_parity(monkeypatch) -> None:
    from astrostack.stretch import (
        auto_ghs_stretch,
        chroma_denoise_mid,
        denoise_nebula_chroma_fine,
    )

    img = _plant_synthetic_rgb(192, 256, seed=99)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    c1_rs = chroma_denoise_mid(img, sigma_px=12.0, strength=0.75)
    c2_rs = denoise_nebula_chroma_fine(c1_rs, sigma_px=3.5, strength=0.72)
    ghs_rs = auto_ghs_stretch(c2_rs, contrast_d=1.2, sat_boost=1.18)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    c1_py = chroma_denoise_mid(img, sigma_px=12.0, strength=0.75)
    c2_py = denoise_nebula_chroma_fine(c1_py, sigma_px=3.5, strength=0.72)
    ghs_py = auto_ghs_stretch(c2_py, contrast_d=1.2, sat_boost=1.18)

    np.testing.assert_allclose(
        np.nan_to_num(c1_rs, nan=-999.0),
        np.nan_to_num(c1_py, nan=-999.0),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.nan_to_num(c2_rs, nan=-999.0),
        np.nan_to_num(c2_py, nan=-999.0),
        atol=1e-4,
    )
    assert np.isnan(ghs_rs[:4, :5, :]).all()
    np.testing.assert_allclose(
        np.nan_to_num(ghs_rs, nan=-999.0),
        np.nan_to_num(ghs_py, nan=-999.0),
        atol=2e-4,
    )


def test_run_auto_finish_end_to_end_rust_vs_python_parity(tmp_path: Path, monkeypatch) -> None:
    from astrostack.integration.services import run_auto_finish

    img = _plant_synthetic_rgb(288, 352, seed=55, pedestal=1100.0, with_nan=False)
    chw = np.ascontiguousarray(np.moveaxis(img, -1, 0), dtype=np.float32)

    p_rs = tmp_path / "rs" / "stack.fits"
    p_py = tmp_path / "py" / "stack.fits"
    p_rs.parent.mkdir()
    p_py.parent.mkdir()
    fits.PrimaryHDU(chw).writeto(p_rs, overwrite=True)
    fits.PrimaryHDU(chw).writeto(p_py, overwrite=True)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    out_rs = run_auto_finish(p_rs, chw.shape, finish_denoiser="auto", crop_edges=False)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    out_py = run_auto_finish(p_py, chw.shape, finish_denoiser="auto", crop_edges=False)

    with fits.open(out_rs, memmap=False) as h1, fits.open(out_py, memmap=False) as h2:
        d_rs = np.asarray(h1[0].data, dtype=np.float32)
        d_py = np.asarray(h2[0].data, dtype=np.float32)
        for card in ("FINCHAIN", "WBMETH", "BGPROC", "BGMODEL", "FRINGESU"):
            assert h1[0].header.get(card) == h2[0].header.get(card), f"Card mismatch {card}"
        assert abs(float(h1[0].header["FINPED"]) - float(h2[0].header["FINPED"])) <= 0.05
        max_diff = float(np.max(np.abs(d_rs - d_py)))
        assert max_diff <= 0.05, f"End-to-end auto finish diff too large: {max_diff}"
