"""v4: detect stars on the COMPOSITE, not per-frame.

p95 over registered frames is bright exactly where rare intact frames kept
stars -> detect compact peaks there (local-max ∧ resid > 6 sigma), then blend
max-combine inside the mask (recovers intact flux), mean outside (mịn nền).
Extended nebula structure is excluded by the strict local-maximum test.
"""
import sys
sys.path.insert(0, r"D:/tapcode/AstroStack/src")
import numpy as np
from astropy.io import fits
from pathlib import Path
from astrostack.cfa import debayer_any_pattern
from astrostack.export import save_jpg_preview
from scipy.ndimage import gaussian_filter, zoom, maximum_filter, binary_dilation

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
cube = []
for i, f in enumerate(files):
    raw = fits.getdata(str(f)).astype(np.float64)
    rgb = debayer_any_pattern(raw, "GRBG")
    lum = rgb.mean(axis=2)
    if i > 0:
        dy, dx = phase_shift(ref_lum, lum)
        rgb = np.roll(np.roll(rgb, -dy, axis=0), -dx, axis=1)
    else:
        ref_lum = lum
    cube.append(rgb)
    if i % 10 == 0: print("frame", i, flush=True)

cube = np.stack(cube)
mean = cube.mean(axis=0)
p95 = np.percentile(cube, 95, axis=0)
mx = cube.max(axis=0)

# --- star detection on the p95 composite ---
p95_lum = p95.mean(axis=2)
bg = local_bg(p95_lum)
resid = p95_lum - bg
sig = 1.4826 * np.median(np.abs(resid - np.median(resid)))
islocalmax = maximum_filter(resid, size=5) == resid
mask = (resid > 6.0 * sig) & islocalmax
mask = binary_dilation(mask, iterations=3)
print("star-mask pixels: %d (%.4f%%)  sig=%.1f" % (mask.sum(), 100*mask.mean(), sig))

# feathered blend: max inside, mean outside
mf = gaussian_filter(mask.astype(np.float64), 1.0)
blend = mean * (1 - mf[..., None]) + mx * mf[..., None]

save_jpg_preview(mean, "proto_v4_mean.jpg")
save_jpg_preview(blend, "proto_v4_blend.jpg")
fits.writeto("proto_v4_blend.fits", np.transpose(blend, (2,0,1)).astype(np.float32), overwrite=True)

for tag, im in [("mean30", mean), ("blend_v4", blend)]:
    l = im.mean(axis=2)
    sub = l[1590+245:1590+263, 870+321:870+339]
    bgm = np.median(l[1590+213:1590+293, 870+289:870+369])
    patch = l[600:700, 200:300]
    print("%s: starA peak=%.0f flux=%.0f | bg patch std=%.2f" % (tag, sub.max(), np.clip(sub-bgm,0,None).sum(), np.std(patch)))
print("starA in mask: %s" % mask[1590+253, 870+329])
