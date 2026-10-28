"""Integration test: stacking with GRBG debayering."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from astrostack.cli import main


def test_stack_with_color_calib_flag(tmp_path: Path):
    """Test CLI --register-grbg flag with synthetic GRBG Bayer frames."""
    # Make 3 synthetic 2D GRBG Bayer pattern FITS files
    np.random.seed(0)
    for i in range(3):
        # Create 2D Bayer pattern (GRBG: top-left is Green)
        img = np.ones((100, 100), dtype=np.float32) * 0.1

        # Plant 8 stars with Bayer pattern simulation
        for x, y in [(20, 20), (80, 20), (50, 50), (20, 80),
                     (80, 80), (50, 15), (90, 90), (15, 50)]:
            yy, xx = np.mgrid[max(0, y-5):min(100, y+5),
                              max(0, x-5):min(100, x+5)]
            star = np.exp(-((xx-x)**2 + (yy-y)**2) / 8.0)
            # GRBG pattern: even/even=G, even/odd=R, odd/even=B, odd/odd=G
            # Simulate by adding different intensities
            img[max(0, y-5):min(100, y+5),
                max(0, x-5):min(100, x+5)] += star

        # Add slight shift
        if i == 1:
            img = np.roll(img, shift=(2, 1), axis=(0, 1))
        elif i == 2:
            img = np.roll(img, shift=(-1, 2), axis=(0, 1))

        path = tmp_path / f"light_{i:03d}.fits"
        hdu = fits.PrimaryHDU(img)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(path)

    out = tmp_path / "stacked.fits"
    # Stack with debayering GRBG → RGB
    rc = main([
        "stack", str(tmp_path), str(out),
        "--register-grbg",
        "--registration-model", "translation",
        "--overwrite",
    ])
    assert rc == 0

    # Verify output has RGB shape (3, H, W)
    with fits.open(out) as hdus:
        assert hdus[0].data.shape[0] == 3, f"Expected RGB output, got shape {hdus[0].data.shape}"
        # After debayering, BAYERPAT should be removed/replaced
        assert "COLORORD" in hdus[0].header or "BAYERPAT" not in hdus[0].header


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_stack_with_color_calib_flag(Path(td))
        print("Integration test passed!")
