"""Prototype: recover denoiser-eaten stars via registered high-percentile stack.

Hypothesis (NGC 7293 LP dataset): Seestar per-frame AI denoise crushes star
flux ~3-10x in most frames but a few frames keep stars intact. MEAN stacks
converge to the eaten state; a per-pixel high percentile over REGISTERED
frames should recover star cores, blended over the mean stack for background.
"""
import sys
sys.path.insert(0, r"D:/tapcode/AstroStack/src")
import numpy as np
from astropy.io import fits
from pathlib import Path
from astrostack.cfa import debayer_any_pattern
from astrostack.export import save_jpg_preview

SRC = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
N = 30

def phase_shift(ref, img):
    """Translation (dy,dx) maximizing normalized cross-correlation."""
    a = ref - ref.mean(); b = img - img.mean()
    F = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    c = np.fft.irfft2(F / (np.abs(F) + 1e-9), s=a.shape)
    k = np.unravel_index(np.argmax(c), c.shape)
    dy, dx = k
    if dy > a.shape[0]//2: dy -= a.shape[0]
    if dx > a.shape[1]//2: dx -= a.shape[1]
    return dy, dx

def shift(img, dy, dx):
    out = np.roll(np.roll(img, -dy, axis=0), -dx, axis=1)
    return out

files = sorted(SRC.glob("*.fit"))[:N]
cube = []
for i, f in enumerate(files):
    raw = fits.getdata(str(f)).astype(np.float64)
    rgb = debayer_any_pattern(raw, "GRBG")
    if i == 0:
        ref_lum = rgb.mean(axis=2)
        cube.append(rgb)
        print("ref frame 0", flush=True)
        continue
    dy, dx = phase_shift(ref_lum, rgb.mean(axis=2))
    cube.append(shift(rgb, dy, dx))
    if i % 10 == 0: print(f"registered {i+1}/{N} shift=({dy},{dx})", flush=True)

cube = np.stack(cube)  # (N,H,W,3)
mean = cube.mean(axis=0)
p90 = np.percentile(cube, 90, axis=0)

# blend: background from mean, star cores from p90 where p90 significantly exceeds mean
diff = p90 - mean
mask = diff > (8.0 * mean.std())  # star-core threshold
blend = mean + np.where(mask, diff, 0.0)

for name, img in [("mean", mean), ("p90", p90), ("blend", blend)]:
    save_jpg_preview(img, f"proto_{name}.jpg")
    print("saved proto_%s.jpg" % name)

fits.writeto("proto_blend.fits", np.transpose(blend, (2, 0, 1)).astype(np.float32), overwrite=True)

# star flux check on the same test star (helix region coords in full frame)
lum_m = mean.mean(axis=2); lum_b = blend.mean(axis=2)
for tag, l in [("mean30", lum_m), ("blend", lum_b)]:
    sub = l[1590+245:1590+263, 870+321:870+339]
    bg = np.median(l[1590+213:1590+293, 870+289:870+369])
    print("%s: starA peak=%.0f flux=%.0f" % (tag, sub.max(), np.clip(sub-bg,0,None).sum()))
