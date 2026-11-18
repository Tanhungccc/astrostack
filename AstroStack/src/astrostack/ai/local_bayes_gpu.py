"""local_bayes_gpu — CuPy twin of `astrostack.ai.local_bayes` (doctrine #10).

Contract: the GPU path is a FAST PATH, never a replacement.  The CPU reference
(`lab_local_bayes.denoise_rgb`) stays the definition; this module must reproduce it
on the gate axes (noise within 5 % relative, faint/star within 5e-3) and must beat the
CPU fast path by a measured factor before anyone is allowed to prefer it.  Any
fallback is loud: `gpu_available()` is checked by the caller, there is no silent
try/except around the kernels.

Both paths share the *math*: a-trous starlet (B3 spline), local BayesShrink
T = gain*sigma_j^2/sigma_x(p), mean-preserving restore, source-footprint mask,
|out-in| <= 3 sigma guard.  Only the array backend differs.
"""
from __future__ import annotations

import numpy as np

B3 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
GAUSS_TRUNCATE = 2.5


def gpu_available() -> bool:
    """True when CuPy imports and a device answers. Never swallows a failure silently:
    callers print which branch they took."""
    try:
        import cupy as cp

        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1).sum()
        return True
    except Exception:
        return False


def _robust_sigma(cp, x):
    med = cp.median(x)
    return float(1.4826 * cp.median(cp.abs(x - med)).get())


def _starlet(cp, cnd, img, j_levels):
    coarse, details = [img], []
    for j in range(j_levels):
        step = 2 ** j
        kernel = cp.asarray(np.pad(B3, (0, B3.size * step - (step - 1) - B3.size))[::step]
                            if step > 0 else B3, dtype=cp.float32)
        # dilated B3: place taps every `step` samples
        kd = np.zeros(B3.size * step - (step - 1), np.float32)
        kd[::step] = B3
        kernel = cp.asarray(kd)
        c = cnd.convolve1d(cnd.convolve1d(coarse[-1], kernel, axis=0, mode="reflect"),
                           kernel, axis=1, mode="reflect")
        details.append(coarse[-1] - c)
        coarse.append(c)
    return details, coarse[-1]


def denoise_rgb_gpu(rgb: np.ndarray, *, j_levels=None, win=None, gain=None,
                    radius=None, k_sigma=None, mean_preserve=None,
                    mean_preserve_weight=None, mean_preserve_scales=None,
                    feather=None) -> np.ndarray:
    """Run the card-61 estimator on the GPU. Returns a float32 HWC array.

    Every default is None and resolved from ``lab_local_bayes.CANONICAL``. The twin
    used to carry its own copies of radius/k_sigma/feather; when the canonical mask
    changed (10/3/2.5 -> 6/4/1.5) the GPU silently kept the old numbers and the
    parity test read +10 % noise. One dictionary, one truth.
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cnd
    from astrostack.ai.local_bayes import CANONICAL

    def _pick(value, key):
        return CANONICAL[key] if value is None else value

    j_levels = _pick(j_levels, "j_levels")
    win = _pick(win, "win")
    gain = _pick(gain, "gain")
    radius = _pick(radius, "radius")
    k_sigma = _pick(k_sigma, "k_sigma")
    mean_preserve = _pick(mean_preserve, "mean_preserve")
    mean_preserve_weight = _pick(mean_preserve_weight, "mean_preserve_weight")
    feather = _pick(feather, "feather")
    rgb32 = np.ascontiguousarray(rgb, np.float32)
    g = cp.asarray(rgb32)
    lum = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]

    # source-footprint mask (matched filter -> peaks -> dilate -> feather)
    matched = cnd.gaussian_filter(lum, 1.2)
    sky = cp.median(matched)
    # Same noise-scale definition as the CPU reference (high-pass calibrated); a scalar
    # transfer per call (~10 ms on 4K) is cheaper than duplicating the estimator's
    # semantics and risking silent drift between the two paths.
    from astrostack.ai.local_bayes import matched_noise_sigma

    sig_m = matched_noise_sigma(cp.asnumpy(matched))
    peaks = (matched == cnd.maximum_filter(matched, 5)) & (matched > sky + k_sigma * sig_m)
    # cupyx only implements brute-force dilation, so build the square footprint once
    # and run a single iteration (identical result to CPU's iterations=radius with the
    # default cross structure only for radius=1; here the disk footprint is explicit).
    r_i = int(max(radius, 1))
    yy, xx = np.mgrid[-r_i:r_i + 1, -r_i:r_i + 1]
    struct = cp.asarray((np.hypot(yy, xx) <= r_i))
    mask_b = cnd.binary_dilation(peaks, structure=struct)
    fw = feather if feather is not None else max(radius / 2.0, 0.6)
    mask = cnd.gaussian_filter(mask_b.astype(cp.float32), max(fw, 0.3))

    def smooth(a):
        return cnd.gaussian_filter(a, win / 2.0, truncate=GAUSS_TRUNCATE)

    out = cp.empty_like(g)
    for ch in range(3):
        # contiguous: cupyx convolve1d on a strided channel view diverged from the CPU
        # path by ~0.5 ADU mean (parity test caught it); the copy costs microseconds.
        x = cp.ascontiguousarray(g[..., ch])
        details, coarse = _starlet(cp, cnd, x, j_levels)
        rec = coarse.copy()
        for j, w in enumerate(details):
            sig = _robust_sigma(cp, w)
            mean = smooth(w)
            var = smooth(w * w) - mean * mean
            sigma_x = cp.sqrt(cp.maximum(var, sig * sig))
            thr = gain * (sig * sig) / cp.maximum(sigma_x, 1e-12)
            sh = cp.sign(w) * cp.maximum(cp.abs(w) - thr, 0.0)
            if mean_preserve and (mean_preserve_scales is None or j < mean_preserve_scales):
                sh = sh + mean_preserve_weight * smooth(w - sh)
            rec = rec + sh
        sig_x = _robust_sigma(cp, x)
        rec = cp.clip(rec, x - 3.0 * sig_x, x + 3.0 * sig_x)
        out[..., ch] = mask * x + (1.0 - mask) * rec
    return cp.asnumpy(out)
