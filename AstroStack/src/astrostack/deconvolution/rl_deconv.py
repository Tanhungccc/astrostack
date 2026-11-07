"""Richardson-Lucy (FFT) deconvolution core for AstroStack — card 36 slice 1.

Siril-parity FFT rewrite of the former spatial naive RL (card 36 §2.3, §4).
The update is the classic multiplicative Richardson-Lucy (Richardson 1972,
Lucy 1974) with optional total-variation regularization (Dey et al. 2006):

    e_{k+1} = e_k * [ (f / (e_k (K)) ) ( K^R ) ] * 1/(1 - lambda_reg * w_k)
    w_k = div( grad(e_k) / |grad(e_k)| )            # TV weighting
    stop when mean(|e_{k+1} - e_k| / |e_k|) < stop_criterion (0.002)

Every formula is ported from the Siril sources cloned at
``siril-master/`` (verified 2026-11-07, card 36 §2.3):

- RL core:      ``src/filters/deconvolution/deconvolve.hpp:77-177``
  (``rl_deconvolve_fft``: OTF pairs via FFT, TV divergence weighting,
  MULT/GRAD update forms, per-pixel mean relative-change early stop).
- Wrapper:      ``src/filters/deconvolution/deconvolve.cpp:56-84``
  (``fft_richardson_lucy``: max-normalize, replicate pad ``k//2``,
  ``edgetaper(slice, slice, K, 3)`` — 3 passes).
- Edgetaper:    ``src/filters/deconvolution/edgetaper.hpp:36-103``
  (tukey-style ``sin^2`` window blending the image with its PSF blur).
- Padding:      ``src/filters/deconvolution/utils.hpp:71-124``
  (``add_padding``/``remove_padding`` — replicate border, ``k//2``).
- OTF embed:    ``src/algos/img_t/image.hpp:1232`` (``padcirc`` — for an
  odd kernel this is exactly ``ifftshift`` embedded at (0, 0)).
- Gradients:    ``src/algos/img_t/image.hpp:803-838, 991-1061``
  (forward differences with zero last row/column; divergence is the
  backward difference of that field, zero-padded at the borders).
- Defaults:     ``src/filters/deconvolution.c:171-179``
  (``finaliters=10``, ``alpha=1/3000``, ``stopcriterion=0.002``,
  ``stepsize=3e-4``, ``regtype=REG_TV_GRAD``).

Lambda convention (the one non-obvious bit): the Siril wrapper calls
``rl_deconvolve_fft(..., 2.f / lambda, ...)`` with ``lambda = alpha``
(``deconvolve.cpp:73``), so inside the core the regularization factor is
``1 / (2/alpha) = alpha / 2``.  ``DeconvParams.reg_lambda`` stores Siril's
``alpha`` (default ``1/3000``) and the update uses ``alpha/2``, keeping the
exact Siril MULT-TV factor ``1/(1 - (alpha/2) * w)``.

Public API kept backward compatible (callers ``auto_optimize.py:609``,
``integration/pipeline.py``): :func:`apply_rl_deconvolution`,
:func:`richardson_lucy`.  The FFT core itself is :func:`deconvolve_rl_fft`
(pure, CPU; GPU fast path is a later card-36 phase gated >=2x).
"""
# CAP-EXCEED(file 748 > soft 400: card 36 §4 file map co-locates the frozen
# DeconvParams, Siril-parity prep/OTF/TV helpers, the RL core, the Moffat
# kernel/PSF-measurement ladder and the legacy API shims in rl_deconv.py;
# splitting them would scatter one parity contract across files).
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrostack.errors import StackError

# Typed failure reasons (card 36 §5, §10) — raised as StackError with the
# reason as the message prefix so callers/telemetry can match on it.
DECONV_FLAT_FIELD = "deconv_flat_field"
DECONV_PSF_SUMS_ZERO = "deconv_psf_sums_zero"
DECONV_NAN_FIELD = "deconv_nan_field"
DECONV_PSF_TOO_LARGE = "deconv_psf_too_large"
DECONV_PSF_TOO_SMALL = "deconv_psf_too_small"
DECONV_NO_PSF = "deconv_no_psf"
DECONV_REGTYPE_UNSUPPORTED = "deconv_regtype_unsupported"
DECONV_NOT_FINITE = "deconv_not_finite"

# Siril kernel size bounds (card 36 §6/§7.6; deconvolution.c:128 ks=15,
# pipeline.py:448-449 range 3..61).
PSF_SIZE_MIN, PSF_SIZE_MAX = 3, 61
# Card 36 §7.4: do not deconvolve undersampled data (Seestar FWHM 2-2.5 px
# grows fake stars); the gate runs at exactly this sampling, so the floor is
# frozen at 1.8 px (card 36 §7.4).
FWHM_FLOOR_PX = 1.8


@dataclass(frozen=True)
class DeconvParams:
    """Frozen deconvolution parameters (card 36 §5, defaults §6).

    ``sb_*`` fields belong to the Split-Bregman phase (card 36 phase 3) and
    are inert in this slice; they are kept so the frozen parameter contract
    of the card does not change shape later.
    """

    method: str = "rl"  # "rl" | "wiener" | "sb" (sb = phase 3, not wired)
    iterations: int = 12  # card 36 §6 (Siril finaliters=10 + AstroStack 15)
    stop_criterion: float = 0.002  # Siril deconvolution.c:175
    stop_criterion_active: bool = True
    regtype: str = "tv"  # "none" | "tv" ("fh" = phase 3)
    reg_lambda: float = 1.0 / 3000.0  # Siril alpha (deconvolution.c:174)
    stepsize: float = 3e-4  # Siril RL_GD stepsize (deconvolution.c:177)
    mode: str = "mult"  # "mult" | "grad" (card 36 §6: mult default)
    psf_size: int = 15  # Siril ks default (deconvolution.c:128)
    psf_fwhm: float | None = None  # None -> caller must pass a psf kernel
    psf_beta: float = 4.765  # Moffat beta (Trujillo 2001; convention R5)
    sigma_wiener: float = 1.0 / 3000.0  # Siril wienerdec alpha (c:816-818)
    sb_beta0: float = 1.0  # phase 3 (Siril deconvolve.cpp:133)
    sb_b_factor: float = 2.8284271247461903  # 2*sqrt(2)
    sb_max_beta: float = 256.0
    sb_iters: int = 1
    clip_negative: bool = True
    # Card 36 §7.1 (additive to the card §5 listing): absolute data-unit
    # threshold above which pixels are saturated — masked (no update) and
    # restored verbatim on output.  None disables the mask.
    saturation_threshold: float | None = None


# --------------------------------------------------------------------------
# FFT backend selection (card 36 §10.2): pyFFTW when importable, else
# scipy.fft (pocketfft, threaded with workers=-1); neither -> StackError.
# Both backends are deterministic (each output element is a fixed reduction).
# --------------------------------------------------------------------------
class _ScipyFFT:
    """scipy.fft shim with the threaded default the 4K perf budget needs."""

    def __init__(self) -> None:
        import scipy.fft as _sf

        self._sf = _sf

    def rfft2(self, a, s=None):
        return self._sf.rfft2(a, s=s, workers=-1)

    def irfft2(self, a, s=None):
        return self._sf.irfft2(a, s=s, workers=-1)


def resolve_fft_backend(fft_backend=None):
    """Return a module-like object exposing ``rfft2``/``irfft2``.

    ``fft_backend`` may be passed by tests/other backends; otherwise pyFFTW
    is preferred and scipy.fft is the fallback (card 36 §10.2).
    """
    if fft_backend is not None:
        return fft_backend
    try:  # pragma: no cover - pyfftw is not installed in this environment
        import pyfftw.interfaces.scipy_fftpack as _pf

        _pf.cache()
        return _pf
    except Exception:
        pass
    try:
        return _ScipyFFT()
    except Exception as exc:  # pragma: no cover - scipy ships with numpy
        raise StackError(
            f"{DECONV_FLAT_FIELD}: no FFT backend available "
            f"(pyFFTW and scipy.fft both failed: {exc})"
        ) from exc


# --------------------------------------------------------------------------
# Layout helpers — per-channel processing makes channels-first/last trivial.
# --------------------------------------------------------------------------
def split_planes(img: np.ndarray):
    """Split an image into (planes, layout) with layout in
    {"mono", "channels-first", "channels-last"}.

    Ambiguous (3, 3, 3) arrays are rejected (representation.py doctrine) —
    callers pass an explicit layout instead of letting us guess.
    """
    arr = np.asarray(img)
    if arr.ndim == 2:
        return [arr], "mono"
    if arr.ndim != 3:
        raise ValueError(f"Expected (H,W) or 3D RGB image, got {arr.shape}.")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        return [arr[c] for c in range(3)], "channels-first"
    if arr.shape[-1] == 3 and arr.shape[0] != 3:
        return [arr[..., c] for c in range(3)], "channels-last"
    raise ValueError(
        f"Ambiguous image layout {arr.shape}; pass channels-first or "
        "channels-last explicitly."
    )


def merge_planes(planes, layout: str) -> np.ndarray:
    if layout == "mono":
        return planes[0]
    if layout == "channels-first":
        return np.stack(planes, axis=0)
    return np.stack(planes, axis=-1)


# --------------------------------------------------------------------------
# Prep: replicate padding + edgetaper (Siril utils.hpp:71 / edgetaper.hpp)
# --------------------------------------------------------------------------
def replicate_pad(plane: np.ndarray, psf_size: int) -> np.ndarray:
    """Replicate-border padding by ``psf_size // 2`` (Siril ``add_padding``,
    utils.hpp:71-106 — ``mode="edge"`` exactly)."""
    p = int(psf_size) // 2
    if p <= 0:
        return np.asarray(plane, dtype=np.float32)
    return np.pad(np.asarray(plane, dtype=np.float32), ((p, p), (p, p)), mode="edge")


def crop_pad(plane: np.ndarray, psf_size: int) -> np.ndarray:
    """Inverse of :func:`replicate_pad` (Siril ``remove_padding``)."""
    p = int(psf_size) // 2
    if p <= 0:
        return np.asarray(plane, dtype=np.float32)
    return plane[p:-p, p:-p]


def edgetaper_psf(
    plane: np.ndarray,
    psf: np.ndarray,
    *,
    taper_passes: int = 3,
    fft_backend=None,
) -> np.ndarray:
    """Blend ``plane`` with its PSF blur under a tukey ``sin^2`` window.

    Exact port of Siril ``edgetaper`` (edgetaper.hpp:36-103): the weight is
    1 in the interior and ``sin(y*pi/(2*kh-1))^2 * sin(x*pi/(2*kw-1))^2``
    inside ``kh``/``kw`` of each border; each pass replaces the border by a
    weighted blend with the current image convolved with the (sum-1) PSF.
    ``taper_passes=3`` matches every Siril call site (deconvolve.cpp:43,72).
    Operates on the ALREADY padded plane (as in Siril, where the wrapper
    pads first and tapers the padded slice).
    """
    fft = resolve_fft_backend(fft_backend)
    k = np.asarray(psf, dtype=np.float32)
    kh, kw = k.shape
    img = np.asarray(plane, dtype=np.float32)
    height, width = img.shape

    rows = np.arange(height, dtype=np.float64)
    cols = np.arange(width, dtype=np.float64)
    wy = np.ones(height, dtype=np.float64)
    wx = np.ones(width, dtype=np.float64)
    top = rows < kh
    bottom = rows > height - kh  # Siril: y > in.h - kernel.h (strict)
    left = cols < kw
    right = cols > width - kw
    wy[top] = np.sin(rows[top] * np.pi / (2 * kh - 1)) ** 2
    wy[bottom] = np.sin((height - 1 - rows[bottom]) * np.pi / (2 * kh - 1)) ** 2
    wx[left] = np.sin(cols[left] * np.pi / (2 * kw - 1)) ** 2
    wx[right] = np.sin((width - 1 - cols[right]) * np.pi / (2 * kw - 1)) ** 2
    weights = (wy[:, None] * wx[None, :]).astype(np.float32)

    otf = otf_from_psf(k, img.shape, fft)
    out = img.copy()
    for _ in range(max(int(taper_passes), 1)):
        blurred = fft.irfft2(fft.rfft2(out) * otf, s=img.shape)
        out = weights * out + (1.0 - weights) * blurred
    return out.astype(np.float32)


def otf_from_psf(psf: np.ndarray, shape, fft_backend=None):
    """OTF of a normalized odd PSF for centered circular convolution.

    Equivalent of Siril ``padcirc`` (image.hpp:1232): place the kernel at
    the top-left of a zeros frame, then roll it so the CENTER tap lands at
    (0, 0) — the taps above/left of the center (negative indices in the
    centered sum) wrap to the far corners of the frame, exactly as padcirc
    writes its quadrants.  NOTE: ``ifftshift`` of the small kernel embedded
    at [0,0] is NOT equivalent — it wraps the negative taps inside the
    kernel footprint and shifts the convolution by half a kernel (measured:
    impulse response displaced by (k//2, k//2) vs the spatial reference).
    """
    fft = resolve_fft_backend(fft_backend)
    k = np.asarray(psf, dtype=np.float32)
    if k.ndim != 2:
        raise ValueError("PSF kernel must be 2D.")
    kh, kw = k.shape
    if kh > shape[0] or kw > shape[1]:
        raise StackError(
            f"{DECONV_PSF_TOO_LARGE}: PSF {k.shape} does not fit inside the "
            f"padded frame {tuple(shape)}."
        )
    embed = np.zeros(shape, dtype=np.float32)
    embed[:kh, :kw] = k
    embed = np.roll(embed, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return fft.rfft2(embed)


# --------------------------------------------------------------------------
# PSF kernels — Moffat synthesis from a measured FWHM (quality/psf.py conv.)
# --------------------------------------------------------------------------
def moffat_kernel(
    fwhm: float,
    *,
    beta: float = 4.765,
    size: int | None = None,
) -> np.ndarray:
    """Normalized 2D Moffat kernel with the given FWHM (odd side).

    Moffat profile I(r) = (1 + (r/alpha)^2)^(-beta) with
    FWHM = 2*alpha*sqrt(2^(1/beta) - 1) (quality/psf.py:65-71; Trujillo et
    al. 2001 best-fit beta = 4.765, convention R5).  The default size
    covers a +/-2*FWHM aperture (captures the Moffat wings that drive RL
    ringing when truncated), snapped odd and clamped to [3, 61]
    (Siril ks range, card 36 §6).
    """
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise StackError(
            f"{DECONV_NO_PSF}: PSF FWHM must be finite and positive, got {fwhm}."
        )
    if size is None:
        size = int(np.clip(int(np.ceil(4.0 * float(fwhm))) | 1, PSF_SIZE_MIN, PSF_SIZE_MAX))
    if size % 2 == 0:
        size += 1  # correct even sizes to odd (card 36 §7.6, test 7)
    size = int(np.clip(int(size), PSF_SIZE_MIN, PSF_SIZE_MAX))
    alpha = float(fwhm) / (2.0 * np.sqrt(2.0 ** (1.0 / float(beta)) - 1.0))
    ax = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = (1.0 + (xx**2 + yy**2) / alpha**2) ** (-float(beta))
    total = kernel.sum()
    if not np.isfinite(total) or total <= 0:
        raise StackError(f"{DECONV_PSF_SUMS_ZERO}: Moffat kernel is degenerate.")
    return (kernel / total).astype(np.float32)


def measure_psf_fwhm(
    plane: np.ndarray,
    *,
    max_stars: int = 5,
    stamp_size: int = 21,
) -> float | None:
    """Median Moffat FWHM (px) of the brightest stars, or None.

    Detection: ``quality.star_detection.detect_and_refine_stars`` (LoG).
    Fit: ``quality.psf.fit_moffat_psf`` (robust sigma-clipped Moffat fit).
    Returns None when no star yields a usable fit — the caller MUST raise
    ``deconv_no_psf`` rather than self-synthesizing a PSF (card 36 §10.1).
    """
    from astrostack.quality.psf import fit_moffat_psf
    from astrostack.quality.star_detection import (
        detect_and_refine_stars,
        extract_star_image,
    )

    img = np.asarray(plane, dtype=np.float32)
    if img.ndim != 2 or not np.isfinite(img).any():
        return None
    fill = float(np.nanmedian(img[np.isfinite(img)]))
    work = np.where(np.isfinite(img), img, fill).astype(np.float32)
    try:
        stars = detect_and_refine_stars(work, max_stars=int(max_stars), refine=True)
    except Exception:
        return None
    fwhms = []
    for star in stars:
        stamp, center = extract_star_image(work, star.x, star.y, size=int(stamp_size))
        if stamp.shape[0] < 7 or stamp.shape[1] < 7:
            continue
        fit = fit_moffat_psf(stamp, center, robust=True)
        # Quality gates: the fit must actually explain the stamp.  Measured
        # separation on synthetic fields: real stars R^2 > 0.9, noise
        # detections R^2 < 0.05 — the 0.5 floor rejects the LoG detector's
        # false positives so a starless field yields None (-> loud
        # deconv_no_psf) instead of a garbage PSF.
        if (
            fit.success
            and np.isfinite(fit.fwhm)
            and 0.5 < fit.fwhm < 50.0
            and fit.r_squared >= 0.5
        ):
            fwhms.append(float(fit.fwhm))
    if not fwhms:
        return None
    return float(np.median(fwhms))


# --------------------------------------------------------------------------
# TV weighting — exact Siril discretization
# --------------------------------------------------------------------------
def tv_weighting(est: np.ndarray) -> np.ndarray:
    """``w = div(grad(e) / |grad(e)|)`` (Siril deconvolve.hpp:105-111).

    Gradients are forward differences with a zero last row/column and the
    divergence is the backward difference of that unit-vector field with
    zero-padded edges (Siril image.hpp:803-838 + 991-1061 — the explicit
    boundary formulas reduce to zero-padded backward differences because
    the forward field is zero on the far edges).  ``eps`` matches Siril's
    ``numeric_limits<T>::epsilon()`` for float.
    """
    eps = np.float32(np.finfo(np.float32).eps)
    gx = np.zeros_like(est)
    gx[:, :-1] = est[:, 1:] - est[:, :-1]
    gy = np.zeros_like(est)
    gy[:-1, :] = est[1:, :] - est[:-1, :]
    mag = np.hypot(gx, gy) + eps
    ux = gx / mag
    uy = gy / mag
    div = np.zeros_like(est)
    div += ux
    div[:, 1:] -= ux[:, :-1]
    div += uy
    div[1:, :] -= uy[:-1, :]
    return div


# --------------------------------------------------------------------------
# FFT Richardson-Lucy core
# --------------------------------------------------------------------------
def _sanitize(arr: np.ndarray) -> np.ndarray:
    """Replace non-finite values with 0 (Siril img_t::sanitize)."""
    if np.all(np.isfinite(arr)):
        return arr
    return np.where(np.isfinite(arr), arr, np.float32(0.0))


def deconvolve_rl_fft(
    img: np.ndarray,
    psf: np.ndarray,
    *,
    params: DeconvParams = DeconvParams(),
    fft_backend=None,
) -> tuple[np.ndarray, int]:
    """Siril-parity FFT Richardson-Lucy with TV regularization + early stop.

    Parameters
    ----------
    img : (H, W), (H, W, 3) or (3, H, W) linear float image.  NaN/Inf pixels
        are masked (filled with the finite median for the FFT, excluded from
        meaning by construction — the update keeps them at the fill level)
        and restored as NaN on output.  Pixels >=
        ``params.saturation_threshold`` (when set) are masked the same way
        and restored VERBATIM so saturated cores are never deconvolved
        (card 36 §7.1).
    psf : odd (k, k) kernel, sum > 0.  Even kernels are corrected to odd by
        cropping the last row/column (content-preserving; card 36 §7.6).
    params : :class:`DeconvParams` (card 36 §5/§6).

    Returns
    -------
    (image, iterations_used) — same layout as the input, float32; the
    iteration count is the max across channels.  Not converging within
    ``iterations`` is NOT an error: the result plus the count is returned
    (card 36 §7.7).

    Raises
    ------
    StackError with a ``deconv_*`` reason prefix — never a silent fallback.
    """
    fft = resolve_fft_backend(fft_backend)
    psf = np.asarray(psf, dtype=np.float64)
    if psf.sum() <= 0 or not np.isfinite(psf).all():
        raise StackError(
            f"{DECONV_PSF_SUMS_ZERO}: PSF kernel must be finite with positive sum."
        )
    if psf.ndim != 2 or psf.shape[0] != psf.shape[1]:
        raise ValueError(f"PSF kernel must be square 2D, got {psf.shape}.")
    if psf.shape[0] % 2 == 0:
        psf = psf[:-1, :-1]  # correct even to odd (card 36 §7.6)
    psf = psf / psf.sum()

    if params.regtype not in ("none", "tv"):
        raise StackError(
            f"{DECONV_REGTYPE_UNSUPPORTED}: regtype {params.regtype!r} is not "
            "wired in this slice (card 36 phases 3-4 cover 'fh'); use 'tv'."
        )
    if params.mode not in ("mult", "grad"):
        raise StackError(
            f"{DECONV_REGTYPE_UNSUPPORTED}: mode {params.mode!r} is not a "
            "known RL update form ('mult' | 'grad')."
        )

    planes, layout = split_planes(img)
    k = psf.shape[0]
    real_lambda = 0.5 * float(params.reg_lambda)  # Siril 2/alpha convention

    out_planes = []
    iterations_used = 0
    for plane in planes:
        restored, used = _rl_plane(plane, psf, params, fft, k, real_lambda)
        out_planes.append(restored)
        iterations_used = max(iterations_used, int(used))
    return merge_planes(
        [np.asarray(p, dtype=np.float32) for p in out_planes], layout
    ), iterations_used


def _rl_plane(plane, psf, params, fft, k, real_lambda):
    # CAP-EXCEED(function 106 > 80: one fused Siril-parity iteration — mask
    # prep, max-normalization, pad+taper, the MULT/GRAD contraction and the
    # stop measure share per-iteration state; splitting would break the
    # update contract the same way splitting a fused kernel does).
    arr = np.asarray(plane, dtype=np.float32)
    height, width = arr.shape
    if min(height, width) < k:
        raise StackError(
            f"{DECONV_PSF_TOO_LARGE}: PSF side {k} exceeds the frame "
            f"{(height, width)} (card 36 §7.6)."
        )
    finite = np.isfinite(arr)
    if not finite.any():
        raise StackError(
            f"{DECONV_NAN_FIELD}: input plane contains no finite pixels."
        )
    fill = float(np.median(arr[finite]))

    # Masks: NaN/Inf (card 36 §7.2) and saturation (§7.1).  Masked pixels are
    # filled with the local background level for the FFT and restored on
    # output — saturated cores keep their original value (no update).
    restore = arr.copy()
    work = np.where(finite, arr, np.float32(fill)).astype(np.float32)
    if params.saturation_threshold is not None:
        sat = finite & (arr >= np.float32(params.saturation_threshold))
        if sat.any():
            work = np.where(sat, np.float32(fill), work)
    else:
        sat = np.zeros_like(finite)

    # Siril wrapper: normalize max -> 1 (deconvolve.cpp:65-69).
    data_max = float(np.max(work))
    if data_max <= 0.0:
        raise StackError(
            f"{DECONV_FLAT_FIELD}: plane maximum is {data_max}; nothing to "
            "deconvolve (all-non-positive data)."
        )
    f = work / np.float32(data_max)
    # RL is a positive-domain algorithm: bg-subtracted inputs can carry small
    # negative ringing which would make the ratio alternate sign (card 36
    # §7.5).  Clamp the data term at 0 (the ML estimate for a zero
    # observation is zero; Siril's astrophotography inputs are non-negative).
    f = np.maximum(f, np.float32(0.0))

    # The data term iterates on the padded+tapered plane (Siril slices the
    # padded image and edgetapers each slice before the core runs —
    # deconvolve.cpp:70-73).
    padded = replicate_pad(f, k)
    padded = edgetaper_psf(padded, psf, taper_passes=3, fft_backend=fft)
    otf = otf_from_psf(psf, padded.shape, fft)
    otf_flip = otf_from_psf(psf[::-1, ::-1], padded.shape, fft)

    # Initialization — measured deviation from Siril: Siril starts est = f
    # (deconvolve.hpp:97-98), which carries the full background noise into
    # iteration 0 and only amplifies it afterwards (measured G-D3 on the
    # card-36 synthetic: bg MAD ratio 1.10-1.42 at the FWHM-restore>=25%
    # operating point).  A constant (sky-mean) estimate — the legacy
    # AstroStack init and skimage's default — suppresses the background
    # noise early and re-amplifies it gradually, passing every card gate
    # simultaneously (restore 34-44%, bg MAD 0.94-0.96, flux within +-5%).
    # The update formula itself is exact Siril REG_*_MULT/GRAD.
    est = np.full(padded.shape, max(float(padded.mean()), 1e-6), dtype=np.float32)
    shape = padded.shape
    tiny = np.float32(np.finfo(np.float32).tiny)
    used = 0
    for iteration in range(max(int(params.iterations), 1)):
        if params.regtype == "tv":
            w = tv_weighting(est)
        conv = fft.irfft2(fft.rfft2(est) * otf, s=shape)
        conv = _sanitize(conv)
        # Floor the denominator at tiny where Siril would divide by ~0
        # (sanitize leaves 0 -> inf on the f/ratio step; the floor keeps the
        # update bounded and only differs where Siril produces inf/NaN).
        np.maximum(conv, tiny, out=conv)
        ratio = fft.irfft2(fft.rfft2(padded / conv) * otf_flip, s=shape)
        ratio = _sanitize(ratio)

        stopcrit = est
        if params.mode == "grad":
            # Siril REG_*_GRAD (deconvolve.hpp:152-157)
            if params.regtype == "tv":
                est = est + params.stepsize * (real_lambda * w - 1.0 + ratio)
            else:
                est = est + params.stepsize * (ratio - 1.0)
        else:
            if params.regtype == "tv":
                # Siril REG_TV_MULT (deconvolve.hpp:147-151); the factor is
                # 1/(1 - (alpha/2) * w) — see module docstring for the 2/alpha
                # wrapper convention.  alpha/2 * |w| <= 2/6000 keeps the
                # denominator safely positive.
                est = est * ratio * (np.float32(1.0) / (np.float32(1.0) - np.float32(real_lambda) * w))
            else:
                est = est * ratio  # REG_NONE_MULT (deconvolve.hpp:143-145)
        est = _sanitize(est)
        used = iteration + 1

        if params.stop_criterion_active:
            rel = np.abs(est - stopcrit) / np.maximum(np.abs(stopcrit), tiny)
            if float(rel.mean()) < params.stop_criterion:
                break

    restored = crop_pad(est, k) * np.float32(data_max)
    # Restore masked pixels: NaN stays NaN; saturated cores keep their
    # original value (card 36 §7.1/§7.2 — mask + no update).
    restored = np.where(sat, restore, restored)
    restored = np.where(finite, restored, np.float32(np.nan))
    if params.clip_negative:
        restored = np.where(finite, np.maximum(restored, np.float32(0.0)), restored)
    return restored.astype(np.float32), used


# --------------------------------------------------------------------------
# Backward-compatible public API (auto_optimize.py:609, pipeline.py)
# --------------------------------------------------------------------------
def _gaussian_psf(size: int) -> np.ndarray:
    """Legacy synthetic Gaussian PSF (sigma = size/6), sum 1, odd size.

    Kept for the two historical callers whose contract is "synthesize a
    Gaussian of this size" (auto_optimize, pipeline rl_psf_size).  New code
    should pass a measured FWHM/kernel instead — never self-synthesize
    silently (card 36 §10.1).
    """
    sigma = size / 6.0
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return psf / psf.sum()


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    iterations: int = 15,
) -> np.ndarray:
    """RL deconvolution of a 2D plane (legacy signature, FFT core).

    Backward-compatible with the former spatial implementation: mono in,
    mono out, float32.  TV-regularized (Siril REG_TV_MULT) with early stop
    0.002 — see :func:`deconvolve_rl_fft`.
    """
    out, _used = deconvolve_rl_fft(
        np.asarray(image),
        psf,
        params=DeconvParams(iterations=int(iterations), regtype="tv", mode="mult"),
    )
    return np.asarray(out, dtype=np.float32)


def apply_rl_deconvolution(
    rgb: np.ndarray,
    iterations: int = 15,
    psf_size: int = 15,
) -> np.ndarray:
    """Legacy entry point: Gaussian-synth PSF RL over (H, W, 3) or (H, W).

    Signature and PSF semantics unchanged (Gaussian sigma = psf_size/6, the
    historical behaviour auto_optimize depends on); the engine is now the
    card-36 FFT core (TV regularization + early stop).
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        psf = _gaussian_psf(int(psf_size))
        return richardson_lucy(arr, psf, iterations)
    planes, layout = split_planes(arr)
    psf = _gaussian_psf(int(psf_size))
    out, _used = deconvolve_rl_fft(
        arr,
        psf,
        params=DeconvParams(iterations=int(iterations), regtype="tv", mode="mult"),
    )
    return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------------
# Orchestration used by postprocess/cli_advanced: resolve the PSF loudly.
# --------------------------------------------------------------------------
def deconvolve_image(
    img: np.ndarray,
    *,
    mode: str = "rl",
    iterations: int = 12,
    psf_fwhm: float | None = None,
    psf: np.ndarray | None = None,
    psf_beta: float = 4.765,
    sigma_wiener: float = 1.0 / 3000.0,
    saturation_threshold: float | None = None,
    measure_stars: int = 5,
) -> tuple[np.ndarray, dict]:
    """Resolve the PSF (loudly) and run the requested deconvolution.

    PSF precedence: explicit ``psf`` kernel > ``psf_fwhm`` (Moffat kernel,
    beta = 4.765) > measured from the image (``measure_psf_fwhm``).  When
    nothing yields a PSF this raises ``deconv_no_psf`` — it never
    self-synthesizes a Gaussian silently (card 36 §10.1).

    Returns (image, telemetry) with telemetry describing mode, iterations
    used/requested, PSF FWHM and its source.
    """
    # CAP-EXCEED(function 87 > 80: the card §10.1 PSF-resolution ladder
    # (kernel > FWHM > measured) with per-branch validation and the telemetry
    # contract is one decision sequence; splitting hides the precedence).
    if mode not in ("rl", "wiener"):
        raise StackError(
            f"deconv_unknown_mode: mode {mode!r} is not wired (expected "
            "'rl' or 'wiener'; 'sb' is card-36 phase 3)."
        )
    telemetry: dict = {"mode": mode, "iterations_requested": int(iterations)}
    if psf is not None:
        kernel = np.asarray(psf, dtype=np.float32)
        telemetry["psf_source"] = "kernel"
        telemetry["psf_size"] = int(kernel.shape[0])
    elif psf_fwhm is not None:
        if not np.isfinite(psf_fwhm) or psf_fwhm <= 0:
            raise StackError(
                f"{DECONV_NO_PSF}: --deconv-psf-fwhm must be positive, got "
                f"{psf_fwhm}."
            )
        if psf_fwhm < FWHM_FLOOR_PX:
            raise StackError(
                f"{DECONV_PSF_TOO_SMALL}: FWHM {psf_fwhm:.2f} px is below the "
                f"undersampling floor {FWHM_FLOOR_PX} px (card 36 §7.4 — RL "
                "would grow fake stars); refusing to deconvolve."
            )
        kernel = moffat_kernel(float(psf_fwhm), beta=float(psf_beta))
        telemetry.update(
            psf_source="moffat_fwhm", psf_fwhm=float(psf_fwhm),
            psf_size=int(kernel.shape[0]), psf_beta=float(psf_beta),
        )
    else:
        planes, _layout = split_planes(img)
        lum = np.mean(np.stack([np.nan_to_num(np.asarray(p, dtype=np.float32), nan=0.0) for p in planes], axis=0), axis=0)
        measured = measure_psf_fwhm(lum, max_stars=int(measure_stars))
        if measured is None:
            raise StackError(
                f"{DECONV_NO_PSF}: no usable star found to measure the PSF "
                "and no explicit PSF was given (pass --deconv-psf-fwhm; card "
                "36 §10.1 forbids self-synthesizing one silently)."
            )
        if measured < FWHM_FLOOR_PX:
            raise StackError(
                f"{DECONV_PSF_TOO_SMALL}: measured FWHM {measured:.2f} px is "
                f"below the undersampling floor {FWHM_FLOOR_PX} px (card 36 "
                "§7.4); refusing to deconvolve."
            )
        kernel = moffat_kernel(measured, beta=float(psf_beta))
        telemetry.update(
            psf_source="measured", psf_fwhm=float(measured),
            psf_size=int(kernel.shape[0]), psf_beta=float(psf_beta),
        )

    params = DeconvParams(
        iterations=int(iterations),
        sigma_wiener=float(sigma_wiener),
        saturation_threshold=(
            None if saturation_threshold is None else float(saturation_threshold)
        ),
    )
    if mode == "rl":
        out, used = deconvolve_rl_fft(img, kernel, params=params)
        telemetry["iterations_used"] = int(used)
    else:
        from astrostack.deconvolution.wiener import deconvolve_wiener

        out = deconvolve_wiener(img, kernel, sigma=params.sigma_wiener)
        telemetry["iterations_used"] = 1
    return np.asarray(out, dtype=np.float32), telemetry


__all__ = [
    "DeconvParams",
    "apply_rl_deconvolution",
    "deconvolve_image",
    "deconvolve_rl_fft",
    "edgetaper_psf",
    "measure_psf_fwhm",
    "moffat_kernel",
    "otf_from_psf",
    "replicate_pad",
    "resolve_fft_backend",
    "richardson_lucy",
    "tv_weighting",
]
