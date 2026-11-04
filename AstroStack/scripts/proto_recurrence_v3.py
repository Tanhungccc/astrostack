"""Photon-recurrence star protection v3.

Per-frame detection uses an aperture-summed residual (Gaussian conv sigma=1.5)
so a denoiser-eaten star (~1.3 sigma per pixel) becomes ~4 sigma per frame.
Recurrence = fraction of registered frames the pixel exceeds 2 sigma of the
convolved residual. Stars recur; noise (symmetric) recurs at ~2.3% per pixel;
hot pixels are scattered by registration.
"""
import sys
sys.path.insert(0, r"D:/tapcode/AstroStack/src")
import numpy as np
from astropy.io import fits
from pathlib import Path
from astrostack.cfa import debayer_any_pattern
from astrostack.export import save_jpg_preview
from scipy.ndimage import gaussian_filter, zoom, binary_dilation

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

def local_bg(lum):
    small = zoom(lum, 0.25)
    return zoom(gaussian_filter(small, 6), 4.0, order=1)[:lum.shape[0], :lum.shape[1]]

files = sorted(SRC.glob("*.fit"))[:N]
cube, rec_hits = [], None
for i, f in enumerate(files):
    raw = fits.getdata(str(f)).astype(np.float64)
    rgb = debayer_any_pattern(raw, "GRBG")
    lum = rgb.mean(axis=2)
    if i > 0:
        dy, dx = phase_shift(ref_lum, lum)
        rgb = np.roll(np.roll(rgb, -dy, axis=0), -dx, axis=1)
        lum = rgb.mean(axis=2)
    else:
        ref_lum = lum
    resid = lum - local_bg(lum)
    resid_c = gaussian_filter(resid, 1.5)
    sig = 1.4826 * np.median(np.abs(resid_c - np.median(resid_c)))
    hit = (resid_c > 2.0 * sig).astype(np.float32)
    rec_hits = hit if rec_hits is None else rec_hits + hit
    cube.append(rgb)
    if i % 10 == 0: print("frame", i, flush=True)

cube = np.stack(cube)
rec = rec_hits / len(cube)
star_mask = binary_dilation(rec > 0.6, iterations=2)
print("recurrence>0.6 pixels: %d (%.4f%%)" % ((rec > 0.6).sum(), 100*(rec>0.6).mean()))

mean = cube.mean(axis=0)
p95 = np.percentile(cube, 95, axis=0)
blend = np.where(star_mask[..., None], p95, mean)

save_jpg_preview(mean, "proto_v3_mean.jpg")
save_jpg_preview(blend, "proto_v3_blend.jpg")
fits.writeto("proto_v3_blend.fits", np.transpose(blend, (2,0,1)).astype(np.float32), overwrite=True)

for tag, im in [("mean30", mean), ("blend_v3", blend)]:
    l = im.mean(axis=2)
    sub = l[1590+245:1590+263, 870+321:870+339]
    bg = np.median(l[1590+213:1590+293, 870+289:870+369])
    patch = l[600:700, 200:300]
    print("%s: starA peak=%.0f flux=%.0f | bg patch std=%.2f" % (tag, sub.max(), np.clip(sub-bg,0,None).sum(), np.std(patch)))
print("rec at starA: %.2f | rec at blank pixel: %.2f | p99 rec: %.2f" % (
    rec[1590+253, 870+329], rec[700, 300], np.percentile(rec, 99)))
