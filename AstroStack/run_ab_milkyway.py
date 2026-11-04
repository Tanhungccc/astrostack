"""A/B: 10-frame simulated RGGB Milky Way stack — debayer vs warm repair vs split."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from astrostack.fits_stack import stack_fits

ROOT = Path("ab_milkyway")
ROOT.mkdir(exist_ok=True)


def make_frame(rng, index, H, W, hot_frac=0.003, warm_frac=0.015):
    """Simulate one RGGB light frame: sky + structure + hot+warm defects."""
    sky = 8.0 + rng.normal(0, 2.0, (H, W)).astype(np.float32)
    # faint spiral structure (the 'faint stuff' we want to extract)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((yy - H / 2) / (H / 4), (xx - W / 2) / (W / 3))
    phi = np.arctan2((yy - H / 2) / (H / 4), (xx - W / 2) / (W / 3))
    arms = 2.0 + 0.6 * np.cos(3 * phi - 2.5 * r)
    arms *= np.exp(-(r - 1.1) ** 2 / 0.6)
    arms *= 600.0
    structure = sky + arms
    # thermal gradient across sensor
    gradient = 5.0 + 0.02 * yy
    mosaic = structure + gradient
    # hot pixels: single-site spikes (dark current)
    hot = rng.random((H, W)) < hot_frac
    mosaic[hot] = rng.uniform(2000, 8000, hot.sum())
    # warm rows: whole columns thermally elevated (the classic defect pattern)
    for _ in range(3):
        col = rng.integers(0, W, size=8)
        level = rng.uniform(60, 120)
        mosaic[:, col] += level
    # RGGB pattern
    mosaic[0::2, 0::2] -= 0.0          # G1
    mosaic[0::2, 1::2] -= 0.0          # R
    mosaic[1::2, 0::2] -= 0.0          # B
    mosaic[1::2, 1::2] -= 0.0          # G2
    hdu = fits.PrimaryHDU(mosaic.astype(np.float32))
    hdu.header["BAYERPAT"] = "RGGB"
    hdu.writeto(ROOT / f"light_{index:04d}.fit", overwrite=True)


def main() -> int:
    H, W = 384, 512
    rng = np.random.default_rng(20261029)
    n = 10
    print(f"Generating {n} frames {H}x{W}...", flush=True)
    for i in range(n):
        make_frame(rng, i, H, W)

    outputs = {}
    # A: plain debayer (baseline)
    outputs["A_debayer"] = ROOT / "A_debayer.fits"
    print("A: debayer stack ...", flush=True)
    stack_fits([ROOT / f"light_{i:04d}.fit" for i in range(n)],
               outputs["A_debayer"], cfa_pattern="RGGB",
               register_grbg=True, registration_model="translation",
               combine="sigma-clip", sigma_low=3.0, sigma_high=3.0,
               sigma_iterations=3, overwrite=True)
    # B: debayer + warm repair (prevents the thermal columns from polluting RGB)
    outputs["B_warm"] = ROOT / "B_warm.fits"
    print("B: debayer + warm_fraction=0.45 ...", flush=True)
    stack_fits([ROOT / f"light_{i:04d}.fit" for i in range(n)],
               outputs["B_warm"], cfa_pattern="RGGB",
               register_grbg=True, registration_model="translation",
               combine="sigma-clip", sigma_low=3.0, sigma_high=3.0,
               sigma_iterations=3, warm_fraction=0.45, overwrite=True)
    # C: super-pixel split + warm repair (narrowband-safe; no cross-colour bleed)
    outputs["C_split"] = ROOT / "C_split.fits"
    print("C: cfa_split + warm_fraction=0.45 ...", flush=True)
    stack_fits([ROOT / f"light_{i:04d}.fit" for i in range(n)],
               outputs["C_split"], cfa_pattern="RGGB",
               register_grbg=True, registration_model="translation",
               combine="sigma-clip", sigma_low=3.0, sigma_high=3.0,
               sigma_iterations=3, warm_fraction=0.45, cfa_split=True,
               overwrite=True)

    with fits.open(outputs["A_debayer"]) as h:
        A = h[0].data
    with fits.open(outputs["B_warm"]) as h:
        B = h[0].data
    with fits.open(outputs["C_split"]) as h:
        C = h[0].data

    print(f"\nShapes: A={A.shape} B={B.shape} C={C.shape}", flush=True)
    for name, arr in (("A", A), ("B", B), ("C", C)):
        print(f"  {name} R(0)/G(1)/B(2) means: %.4f / %.4f / %.4f | std: %.4f / %.4f / %.4f" % (
            np.nanmean(arr[0]), np.nanmean(arr[1]), np.nanmean(arr[2]),
            np.nanstd(arr[0]), np.nanstd(arr[1]), np.nanstd(arr[2])), flush=True)

    # Reference structure: ideal noise-free signal component (same RNG seed family)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((yy - H / 2) / (H / 4), (xx - W / 2) / (W / 3))
    phi = np.arctan2((yy - H / 2) / (H / 4), (xx - W / 2) / (W / 3))
    struct = 2.0 + 0.6 * np.cos(3 * phi - 2.5 * r)
    struct *= np.exp(-(r - 1.1) ** 2 / 0.6) * 600.0

    def rms(ref, est):
        m = np.isfinite(est)
        return float(np.sqrt(np.mean((ref[m] - est[m]) ** 2)))

    print(f"\nRMSE vs ideal structure (nan-safe):")
    print(f"  A debayer   : {rms(struct, A[0]):.3f} (R) | {rms(struct, A[2]):.3f} (B)")
    print(f"  B warm      : {rms(struct, B[0]):.3f} (R) | {rms(struct, B[2]):.3f} (B)")
    struct_c = cv2.resize(struct, (256, 192))
    print(f"  C split+warm: {rms(struct_c, C[0]):.3f} (R) | {rms(struct_c, C[2]):.3f} (B)")

    # Colour purity: in the ideal image, all three channels should have near-equal
    # means (single-colour RGB). Report the R/B mean ratio — deviations flag
    # hot/warm bleed or split artefacts.
    for name, arr in (("A", A), ("B", B), ("C", C)):
        ratio = np.nanmean(arr[0]) / max(np.nanmean(arr[2]), 1e-9)
        print(f"  {name} R/B mean ratio: {ratio:.4f} (1.000 = balanced)")

    print("\nWrite comparison previews to PNG:", flush=True)
    def stretch_for_png(arr):
        img = np.moveaxis(arr, 0, -1)          # (3,H,W) -> (H,W,3)
        flat = img.reshape(-1, 3)
        lo, hi = np.nanpercentile(flat, (3, 99))
        out = (img - lo) / np.maximum(hi - lo, 1e-9)
        out = np.nan_to_num(np.clip(out, 0, 1))
        return (out * 255).astype(np.uint8)

    for name, arr in (("A", A), ("B", B), ("C", C)):
        p = ROOT / f"preview_{name}.png"
        cv2.imwrite(str(p), cv2.cvtColor(stretch_for_png(arr), cv2.COLOR_RGB2BGR))
        print(f"  {name} -> {p}", flush=True)

    print("\nDone.", flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    raise SystemExit(main())
