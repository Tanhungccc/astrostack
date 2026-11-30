from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.errors import StackError
from astrostack.preview import create_preview
from astrostack.preview import prepare_display_image, render_display_uint8


def test_rgb_preview_is_bounded_and_does_not_modify_fits_pixels(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "stack.fits"
    output_path = tmp_path / "preview.png"
    y, x = np.indices((96, 64), dtype=np.float32)
    rgb = np.stack(
        (
            100 + 0.5 * y + 20 * np.exp(-((x - 20) ** 2 + (y - 35) ** 2) / 8),
            150 + 0.4 * y + 30 * np.exp(-((x - 35) ** 2 + (y - 50) ** 2) / 8),
            200 + 0.3 * y + 40 * np.exp(-((x - 45) ** 2 + (y - 70) ** 2) / 8),
        )
    ).astype(np.float32)
    fits.PrimaryHDU(data=rgb).writeto(input_path)

    create_preview(input_path, output_path, max_size=64)

    rendered = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    assert rendered is not None
    assert max(rendered.shape[:2]) <= 64
    assert rendered.std() > 0
    with fits.open(input_path, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, rgb)


def test_grayscale_preview_can_be_created_through_cli(tmp_path: Path) -> None:
    input_path = tmp_path / "gray.fits"
    output_path = tmp_path / "gray-preview.png"
    y, x = np.indices((80, 48), dtype=np.float32)
    fits.PrimaryHDU(data=10 + y + np.exp(-((x - 24) ** 2 + (y - 40) ** 2) / 12)).writeto(
        input_path
    )

    assert main(
        [
            "preview",
            str(input_path),
            str(output_path),
            "--max-size",
            "64",
        ]
    ) == 0
    rendered = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    assert rendered is not None
    assert max(rendered.shape[:2]) <= 64


def test_preview_defaults_to_linear_stretch(tmp_path: Path) -> None:
    input_path = tmp_path / "stack.fits"
    default_path = tmp_path / "default.png"
    linear_path = tmp_path / "linear.png"
    y, x = np.indices((96, 64), dtype=np.float32)
    image = 100 + 0.5 * y + 20 * np.exp(-((x - 20) ** 2 + (y - 35) ** 2) / 8)
    fits.PrimaryHDU(data=image).writeto(input_path)

    create_preview(input_path, default_path, max_size=64)
    create_preview(input_path, linear_path, max_size=64, stretch="linear")

    default = cv2.imread(str(default_path), cv2.IMREAD_COLOR)
    linear = cv2.imread(str(linear_path), cv2.IMREAD_COLOR)
    assert default is not None
    assert linear is not None
    np.testing.assert_array_equal(default, linear)


def test_preview_rejects_output_overwrite_without_permission(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "stack.fits"
    output_path = tmp_path / "preview.png"
    fits.PrimaryHDU(data=np.arange(16, dtype=np.float32).reshape(4, 4)).writeto(
        input_path
    )
    output_path.write_bytes(b"existing preview")

    with pytest.raises(StackError, match="Use --overwrite"):
        create_preview(input_path, output_path)


def test_singleton_mono_planes_are_not_rendered_as_one_column() -> None:
    image = np.arange(48, dtype=np.float32).reshape(1, 6, 8)
    normalized = prepare_display_image(image)
    assert normalized.shape == (6, 8)
    rendered = render_display_uint8(normalized)
    assert rendered.shape == (6, 8)


@pytest.mark.parametrize(
    ("shape", "layout"),
    [
        ((3, 6, 8), "channels-first"),
        ((6, 8, 3), "channels-last"),
        ((1, 6, 8), "auto"),
        ((6, 8, 1), "auto"),
    ],
)
def test_preview_layouts_are_explicit_and_spatially_preserved(shape, layout) -> None:
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    from astrostack.representation import normalize_image_layout

    normalized, _ = normalize_image_layout(data, layout=layout)
    assert normalized.shape in {(6, 8), (6, 8, 3)}


def test_ghs_display_white_point_default_keeps_hot_pixels_below_clip() -> None:
    """Display default white point must not clip raw-frame hot pixels to solid white.

    Regression pin for the ASIFitsView comparison finding: the display chain
    defaults to highlights_percentile=99.99 so isolated hot pixels stay below
    clipping (measured 7270 -> 779 px >= 245 on a real Seestar raw), while the
    export path keeps its tuned 99.9 default.
    """
    rng = np.random.default_rng(7)
    frame = rng.normal(0.10, 0.01, size=(512, 512, 3)).astype(np.float32)
    hot_y = rng.integers(0, 512, size=200)
    hot_x = rng.integers(0, 512, size=200)
    frame[hot_y, hot_x] = rng.uniform(1.0, 50.0, size=200).astype(np.float32)[:, None]

    def clipped(img: np.ndarray) -> int:
        grey = img if img.ndim == 2 else img.mean(axis=2)
        return int((grey >= 255).sum())

    strict = render_display_uint8(frame, stretch="ghs", highlights_percentile=99.9)
    default = render_display_uint8(frame, stretch="ghs")
    exact = render_display_uint8(frame, stretch="ghs", highlights_percentile=99.99)
    assert clipped(default) < clipped(strict)
    assert np.array_equal(default, exact)


def test_export_stretch_keeps_p99_9_white_point_default() -> None:
    """The export path (stretch.py) keeps its tuned 99.9 white point."""
    import inspect

    from astrostack.stretch import color_preserving_stretch

    default = inspect.signature(color_preserving_stretch).parameters[
        "highlights_percentile"
    ].default
    assert default == 99.9


def test_channel_stats_reports_per_channel_min_max_avg_std() -> None:
    """channel_stats keys are L (mono) / R,G,B (RGB) with (min, max, avg, std)."""
    from astrostack.preview import channel_stats

    rgb = np.zeros((8, 8, 3), dtype=np.float32)
    rgb[..., 0] = 10.0
    rgb[..., 1] = 20.0
    rgb[..., 2] = 30.0
    rgb[0, 0, 1] = 5000.0  # hot pixel: G max must report it
    stats = channel_stats(rgb)
    assert set(stats) == {"R", "G", "B"}
    assert stats["R"] == (10.0, 10.0, 10.0, 0.0)
    assert stats["G"][1] == 5000.0
    assert stats["G"][2] > 20.0
    mono = channel_stats(np.full((4, 4), 7.0, dtype=np.float32))
    assert set(mono) == {"L"}
    assert mono["L"] == (7.0, 7.0, 7.0, 0.0)


def test_asif_midtones_golden_from_rea_formula() -> None:
    """Golden vector: m = 0.85 t / (0.7 t + 0.15) (REA ZHistogram.dll FUN_180017700).

    Hand-computed from the reverse-engineered constants (q = 0.15):
    t=0.25 -> 0.2125/0.325 = 0.65384615...; t=0 -> Siril fallback 0.25.
    """
    from astrostack.preview import asif_midtones

    assert asif_midtones(0.25) == pytest.approx(0.2125 / 0.325)
    assert asif_midtones(0.0) == 0.25
    # All-saturated frames solve m -> 1, where the MTF LUT collapses to all
    # zeros (white frame renders black) — clamped per Siril (digest 48 A5).
    assert asif_midtones(1.0) == 0.98
    assert asif_midtones(5.0) == asif_midtones(1.0) == 0.98  # clipped input


def test_asif_auto_params_golden_median_minus_2p8_sigma_mad() -> None:
    """Histogram-based ASIF params: black = median - 2.8*1.4826*MAD, white = 1.0.

    Exact-binned synthetic: every pixel lands in histogram bin 1000
    (value 16000 = bin*16), MAD = 0 -> black = med_n, t = 0 -> m fallback.
    """
    from astrostack.preview import asif_auto_params

    flat = np.full((64, 64), 16000.0)
    black, mid, white = asif_auto_params(flat)
    assert black == pytest.approx(1000.0 / 4095.0, abs=1e-9)
    assert mid == 0.25  # t = 0 -> Siril fallback
    assert white == 1.0

    # Spread case: black tracks median - 2.8*sigma_MAD within bin resolution.
    rng = np.random.default_rng(11)
    lum = rng.normal(16000.0, 600.0, size=(256, 256))
    med_bin = np.median(lum) / 16.0
    mad_bin = 1.4826 * np.median(np.abs(lum - np.median(lum))) / 16.0
    black2, mid2, _ = asif_auto_params(lum)
    assert black2 == pytest.approx((med_bin - 2.8 * mad_bin) / 4095.0, abs=4 / 4095)
    t = med_bin / 4095.0 - black2
    assert 0.0 < t < 1.0
    # Binned median/MAD quantise t by ~1 bin; dm/dt ~ 5 at these levels, so
    # the midtones tolerance must absorb a few bins of histogram error.
    assert mid2 == pytest.approx(0.85 * t / (0.7 * t + 0.15), abs=8e-3)


def test_asif_auto_params_clips_outliers_before_histogram() -> None:
    """Out-of-range values are clipped, never silently dropped (digest 48 A7).

    np.histogram silently drops values outside its range; a lone 1e6 spike
    must therefore behave exactly like the clipped 65535 value — never
    shifting the solved params through the missing-count path.
    """
    from astrostack.preview import asif_auto_params

    rng = np.random.default_rng(17)
    lum = rng.normal(16000.0, 600.0, size=(256, 256))
    spike = lum.copy()
    spike[0, 0] = 1e6
    clipped_ref = lum.copy()
    clipped_ref[0, 0] = 65535.0
    black, mid, white = asif_auto_params(spike)
    assert (black, mid, white) == asif_auto_params(clipped_ref)
    assert 0.0 <= black <= 1.0
    assert 0.0 < mid <= 1.0
    assert white == 1.0


def test_asif_lut_endpoints_and_monotonic() -> None:
    """LUT: 0 -> 0, full scale -> 65535, non-decreasing (REA FUN_18000a620)."""
    from astrostack.preview import asif_lut

    lut = asif_lut(0.017, 0.011, 1.0)
    assert lut[0] == 0
    assert lut[65535] == 65535
    assert np.all(np.diff(lut.astype(np.int32)) >= 0)


def test_asif_12bit_scale_tightens_lut_window() -> None:
    """12-bit content (median < 4096) must use effective full scale 4095.75.

    ASIFitsView runtime log on a median-1300 Seestar raw: autoStretch
    min 18659 = (median - 2.8*sigma)*16 -> the LUT domain is the 16x-scaled
    data, i.e. raw white sits at ~4096, not 65535.  Without the scale the
    mid-glow (raw ~3000) renders near-black; with it, bright.
    """
    from astrostack.preview import render_display_asif

    rng = np.random.default_rng(13)
    frame = (rng.normal(1300.0, 45.0, size=(64, 64, 3))).astype(np.float32)
    frame[20, 20] = 3000.0  # mid-glow pixel at 73% of the 12-bit range
    out = render_display_asif(frame, stretch="auto", awb=True)
    glow = float(out[20, 20].mean())
    assert glow > 120.0  # bright with the 12-bit window
    sky = float(np.median(out[40:60, 40:60].mean(axis=2)))
    assert 20.0 < sky < 80.0  # median near the solved 15% level (+glow tail)
    # 16-bit content (median > 4096) must NOT trigger the 12-bit window:
    frame16 = (rng.normal(22000.0, 900.0, size=(64, 64, 3))).astype(np.float32)
    out16 = render_display_asif(frame16, stretch="auto", awb=True)
    sky16 = float(np.median(out16[10:30, 10:30].mean(axis=2)))
    assert sky16 < 80.0  # median still maps near 15%, not washed out


def test_auto_stretch_render_differs_from_linear_and_is_bounded() -> None:
    from astrostack.preview import render_display_asif

    rng = np.random.default_rng(5)
    frame = (rng.normal(1200.0, 30.0, size=(64, 64, 3))).astype(np.float32)
    frame[30, 30] = 20000.0  # a star
    auto = render_display_asif(frame, stretch="auto")
    assert auto.shape == (64, 64, 3)
    assert auto.dtype == np.uint8
    # Sky sits near the solved 15% screen level but the star stays bright —
    # the ASIFitsView "nebula visible on open" property.
    sky_auto = float(np.median(auto[10:20, 10:20].mean(axis=2)))
    star_auto = float(auto[30, 30].mean())
    assert 15.0 < sky_auto < 70.0
    assert star_auto > 180.0

    mono = render_display_asif(frame, stretch="auto", mono=True)
    assert mono.ndim == 2  # mono toggle collapses to grayscale

    manual = render_display_asif(
        frame, stretch="manual", manual_lo_pct=1.0, manual_hi_pct=99.5
    )
    assert manual.shape == (64, 64, 3)
    assert int(manual.min()) >= 0 and int(manual.max()) <= 255


def test_asif_awb_neutralizes_color_cast_before_stretch() -> None:
    """AWB (gray-world, REA FUN_1800173b0) balances channel means pre-stretch."""
    from astrostack.preview import render_display_asif

    rng = np.random.default_rng(9)
    frame = (rng.normal(1200.0, 30.0, size=(64, 64, 3))).astype(np.float32)
    frame[..., 0] *= 2.0  # strong red cast
    plain = render_display_asif(frame, stretch="auto", awb=False)
    balanced = render_display_asif(frame, stretch="auto", awb=True)
    # With the red cast, the red plane renders visibly hotter than green;
    # gray-world AWB pulls the channel means together on screen.
    gap_plain = float(plain[..., 0].mean()) - float(plain[..., 1].mean())
    gap_bal = float(balanced[..., 0].mean()) - float(balanced[..., 1].mean())
    assert gap_plain > 30.0
    assert abs(gap_bal) < abs(gap_plain) / 2.0
    # mono + awb combination stays grayscale and bounded
    mono_awb = render_display_asif(frame, stretch="auto", mono=True, awb=True)
    assert mono_awb.ndim == 2


def test_asif_float_domain_not_black() -> None:
    """Normalized [0,1] float FITS must not map to all-black (digest 48 A1)."""
    from astrostack.preview import render_display_asif

    rng = np.random.default_rng(17)
    frame = rng.normal(0.35, 0.02, size=(64, 64, 3)).astype(np.float32)
    frame = np.clip(frame, 0.0, 1.0)
    for stretch in ("native", "auto", "manual"):
        out = render_display_asif(frame, stretch=stretch, awb=True)
        assert float(out.mean()) > 20.0, f"{stretch}: float domain rendered black"


def test_asif_nan_pixel_survives_awb() -> None:
    """One NaN pixel + AWB must not zero the R/B planes (digest 48 A4)."""
    from astrostack.preview import render_display_asif

    frame = np.full((32, 32, 3), 12000.0, dtype=np.float32)
    frame[5, 5] = np.nan
    out = render_display_asif(frame, stretch="native", awb=True)
    assert np.isfinite(out.astype(np.float32)).all()
    # Planes keep signal away from the masked pixel: 12000 >> 8 = 46.875
    # (the correct linear value — the old bug zeroed the whole plane).
    assert float(out[10:20, 10:20].mean()) > 40.0


def test_asif_palette_header_disables_awb() -> None:
    """Palette-mapped FITS: AWB must be OFF even in auto mode (digest 48 A3)."""
    import tempfile
    from pathlib import Path as _Path

    from astrostack.preview import _load_fits_preview
    from astropy.io import fits as _fits

    rng = np.random.default_rng(23)
    rgb = np.stack(
        [
            rng.normal(20000, 200, size=(48, 48)),
            rng.normal(10000, 200, size=(48, 48)),
            rng.normal(10000, 200, size=(48, 48)),
        ],
        axis=-1,
    ).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        path = _Path(td) / "pal.fits"
        hdr = _fits.Header({"PALETTE": "SHO"})
        _fits.PrimaryHDU(data=np.clip(rgb, 0, 65535), header=hdr).writeto(path)
        out = _load_fits_preview(path, stretch="auto", awb=True)
    # AWB skipped: the 2x red mean survives to screen (would be flattened
    # toward green if gray-world ran).
    gap = float(out[..., 0].astype(np.float32).mean()) - float(
        out[..., 2].astype(np.float32).mean()
    )
    assert gap > 0.0


def test_native_mode_is_linear_identity_v_shift_8() -> None:
    """On-open mode = AWB + linear v>>8, NO stretch (REA identity + user stats).

    The user's ASIFitsView histogram panel proves the first paint: channel
    averages identical post-AWB (22743/22743/22743) and brightness matches
    v>>8 (avg -> 88/255).  Reproduce that mapping exactly.
    """
    from astrostack.preview import render_display_asif

    rng = np.random.default_rng(21)
    frame = (rng.normal(22743.0, 900.0, size=(64, 64, 3))).astype(np.float32)
    frame[..., 0] *= 1.8  # red cast, AWB must remove it
    native = render_display_asif(frame, stretch="native", awb=True)
    # After AWB the balanced means are equal; on screen each sits at v>>8.
    screen_mean = float(native.mean())
    # mean 22743-ish after AWB -> >>8 ~= 88 (the user's screenshot mid-gray)
    assert 70.0 < screen_mean < 110.0
    # Linear check on the GREEN plane (AWB's reference, untouched): 25700
    # must land within 1 LSB of 25700>>8 = 100.  (The planted R pixel gets
    # scaled by AWB like every pixel — that is correct behavior, so the
    # per-pixel mean is NOT 100.)
    frame2 = frame.copy()
    frame2[10, 10] = (25700.0, 25700.0, 25700.0)
    out2 = render_display_asif(frame2, stretch="native", awb=True)
    assert abs(int(out2[10, 10, 1]) - (25700 >> 8)) <= 1


def test_load_fits_preview_uses_area_downsample_not_point_stride(
    tmp_path: Path,
) -> None:
    """Large preview downsampling must use INTER_AREA rather than [::step, ::step].

    Point striding drops odd-row/col sub-2px stars completely and preserves 100%
    of single-pixel shot-noise variance. Area downsampling averages high-freq
    sky noise cleanly and keeps isolated signals at odd coordinates visible.
    """
    from astrostack.preview import _downsample_preview_area, _load_fits_preview

    rng = np.random.default_rng(77)
    sky = rng.normal(100.0, 10.0, size=(3, 256, 256)).astype(np.float32)
    # Plant a compact peak exclusively on an odd coordinate block that [::2, ::2] misses
    sky[:, 63, 63] = 900.0
    # Add one isolated corner NaN to confirm finite-safe area weighted mean
    sky[:, 255, 255] = np.nan

    path = tmp_path / "large_preview.fits"
    fits.PrimaryHDU(data=sky).writeto(path)

    # Direct area downsample must reduce sky std (~2x for 256->128) and retain (63,63) peak
    arr_hwc = np.transpose(sky, (1, 2, 0))
    ds = _downsample_preview_area(arr_hwc, max_dim=128)
    assert ds.shape == (128, 128, 3)
    assert np.isfinite(ds).all()
    assert float(ds[31, 31].mean()) > 200.0
    # 2x2 average cuts white noise std by ~2x (~5.0 vs raw ~10.0; point-stride would stay ~10.0)
    assert float(np.std(ds[64:, 64:, 1])) < 6.5

    # Full _load_fits_preview path stays bounded and preserves the odd-coordinate signal
    rendered = _load_fits_preview(path, max_dim=128, stretch="linear")
    assert rendered.shape == (128, 128, 3)
    assert rendered.dtype == np.uint8
    assert int(rendered[31, 31].max()) > int(np.median(rendered[64:, 64:])) + 30

