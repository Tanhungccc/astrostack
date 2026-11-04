import numpy as np
from astropy.io import fits

from astrostack.cfa import debayer_any_pattern
from astrostack.fits_io import detect_cfa_pattern
from astrostack.preview import prepare_display_image, render_display_uint8


def test_cfa_offsets_follow_declared_pattern() -> None:
    header = fits.Header()
    header["BAYERPAT"] = "RGGB"
    header["XBAYROFF"] = 1
    header["YBAYROFF"] = 0
    assert detect_cfa_pattern(header, image_shape=(8, 8)) == "GRBG"


def test_each_cfa_pattern_keeps_red_green_blue_channel_order() -> None:
    tiles = {
        "RGGB": np.array([[10, 20], [30, 40]], dtype=np.float32),
        "GRBG": np.array([[20, 10], [40, 30]], dtype=np.float32),
        "BGGR": np.array([[40, 20], [30, 10]], dtype=np.float32),
        "GBRG": np.array([[30, 40], [10, 20]], dtype=np.float32),
    }
    for pattern, tile in tiles.items():
        mosaic = np.tile(tile, (4, 4))
        rgb = debayer_any_pattern(mosaic, pattern)
        center = rgb[2:-2, 2:-2]
        assert float(np.mean(center[..., 0])) < float(np.mean(center[..., 1]))
        assert float(np.mean(center[..., 2])) > float(np.mean(center[..., 1]))


def test_display_calibration_preserves_neutral_background_and_red_nebula() -> None:
    y, x = np.mgrid[:80, :80]
    rgb = np.ones((80, 80, 3), dtype=np.float32)
    rgb *= np.array([100.0, 100.0, 100.0], dtype=np.float32)
    nebula = np.exp(-((x - 40) ** 2 + (y - 40) ** 2) / 300.0)
    rgb[..., 0] += 60.0 * nebula
    rgb[..., 1] += 25.0 * nebula
    rgb[..., 2] += 8.0 * nebula

    display = render_display_uint8(prepare_display_image(rgb))
    background = display[0:10, 0:10].mean(axis=(0, 1))
    core = display[35:45, 35:45].mean(axis=(0, 1))
    assert float(np.max(background) - np.min(background)) < 8.0
    # Red nebula: R rises 60 ADU above sky vs 8 ADU for B, so the core must
    # be strictly red-dominant (margin guards uint8 rounding).
    assert float(core[0]) > float(core[2]) + 1.0
