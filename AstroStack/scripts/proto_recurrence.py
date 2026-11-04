"""Photon-recurrence star protection prototype v2.

mean stack = smooth background. For each output pixel, recurrence score =
fraction of registered frames where the pixel exceeds its frame background by
3 sigma. Sky-fixed stars recur every frame (even denoiser-eaten, they stay
slightly above local bg); sensor-fixed hot pixels are scattered by
registration and do not recur. At high-recurrence pixels, combine using the
top frames (p95) instead of the mean.
"""
import sys
sys.path.insert(0, r"D:/tapcode/AstroStack/src")
import numpy as np
from astropy.io import fits
from pathlib import Path
from astrostack.cfa import debayer_any_pattern
from astrostack.export import save_jpg_preview
from scipy.ndimage import median_filter, binary_dilation

SRC = Path(r"D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub")
N = 30

def phase_shift(ref, img):
    a = ref - ref.mean(); b = img - img.mean()
    F = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    r = F / (np.abs(F) + 1e-9)
    c = np.fft.irfft2(r, s=a.shape)
    k = np.unravel_index(np.argmax(c), c.shape)
    dy, dx = k
    if dy > a.shape[0]//2: dy -= a.shape[0]
    if dx > a.shape[1]//2: dx -= a.shape[1]
    return dy, dx

files = sorted(SRC.glob("*.fit"))[:N]
cube, rec_hits = [], None
for i, f in enumerate(files):
    raw = fits.getdata(str(f)).astype(np.float64)
    rgb = debayer_any_pattern(raw, "GRBG")
    lum = rgb.mean(axis=2)
    if i == 0:
        ref_lum = lum; H, W = lum.shape
    else:
        dy, dx = phase_shift(ref_lum, lum)
        rgb = np.roll(np.roll(rgb, -dy, axis=0), -dx, axis=1)
        lum = rgb.mean(axis=2)
    bg = median_filter(lum, size=31)
    resid = lum - bg
    sig = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    hit = (resid > 3.0 * sig).astype(np.float32)
    rec_hits = hit if rec_hits is None else rec_hits + hit
    cube.append(rgb)
    if i % 10 == 0: print("frame", i, flush=True)

cube = np.stack(cube)
rec = rec_hits / len(cube)                     # recurrence score 0..1
star_mask = binary_dilation(rec > 0.8, iterations=2)
print("recurrence>0.8 pixels: %d (%.3f%%)" % ((rec > 0.8).sum(), 100*(rec>0.8).mean()))

mean = cube.mean(axis=0)
p95 = np.percentile(cube, 95, axis=0)
blend = np.where(star_mask[..., None], p95, mean)

save_jpg_preview(mean, "proto_v2_mean.jpg")
save_jpg_preview(blend, "proto_v2_blend.jpg")
fits.writeto("proto_v2_blend.fits", np.transpose(blend, (2,0,1)).astype(np.float32), overwrite=True)

# star metrics
for tag, im in [("mean30", mean), ("blend_v2", blend)]:
    l = im.mean(axis=2)
    sub = l[1590+245:1590+263, 870+321:870+339]
    bg = np.median(l[1590+213:1590+293, 870+289:870+369])
    patch = l[600:700, 200:300]
    print("%s: starA peak=%.0f flux=%.0f | bg patch std=%.2f" % (tag, sub.max(), np.clip(sub-bg,0,None).sum(), np.std(patch)))

# recurrence sanity: hot pixels should NOT recur
print("rec at starA: %.2f | max rec outside dilated mask: %.2f" % (rec[1590+253, 870+329], rec[star_mask==0].max()))
