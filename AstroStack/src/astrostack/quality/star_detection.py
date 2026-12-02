"""
Star detection module using LoG (Laplacian of Gaussian).

Detects point sources (stars) and refines centroids to sub-pixel accuracy.
Reference: Siril quality.c - blob detection algorithms
"""

import os
from pathlib import Path
import threading
import numpy as np
from scipy.ndimage import laplace, gaussian_filter, median_filter, zoom
from typing import List, Tuple, Optional
import warnings


def _rust_star_detect():
    """Return ``astrostack_core_rs.quality`` with ``detect_and_refine_stars`` unless disabled."""
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None and hasattr(mod, "detect_and_refine_stars"):
            return mod
    except Exception:
        pass
    import sys as _sys

    rs_py = Path(__file__).resolve().parents[3] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "quality", None)
            if mod is not None and hasattr(mod, "detect_and_refine_stars"):
                return mod
        except Exception:
            return None
    return None

_GPU_MEDIAN_LOCK = threading.Lock()


def _coarse_median_filter(small: np.ndarray, k_small: int) -> np.ndarray:
    """Exact 2D reflect median filter; uses CuPy when available for large float fields."""
    if (
        small.size >= 16_384
        and k_small > 5
        and small.dtype.kind == "f"
        and os.environ.get("ASTROSTACK_BG_DEVICE", "").strip().lower() != "cpu"
        and np.isfinite(small).all()
    ):
        try:
            from astrostack.gpu import gpu_available, get_cupy

            if gpu_available():
                import cupyx.scipy.ndimage as _cnd

                cp = get_cupy()
                with _GPU_MEDIAN_LOCK:
                    dev = cp.asarray(small)
                    return cp.asnumpy(_cnd.median_filter(dev, size=k_small))
        except Exception as exc:
            warnings.warn(
                f"estimate_background GPU median_filter failed ({exc}); using CPU",
                RuntimeWarning,
                stacklevel=2,
            )
    return median_filter(small, size=k_small)


class StarDetection:
    """Result of star detection."""
    
    def __init__(self, x: float, y: float, brightness: float, background: float,
                 snr: Optional[float] = None):
        self.x = x
        self.y = y
        self.brightness = brightness
        self.background = background
        self.snr = snr  # Signal-to-noise ratio
    
    def __repr__(self):
        return f"Star(x={self.x:.2f}, y={self.y:.2f}, brightness={self.brightness:.1f}, SNR={self.snr:.2f})"


def estimate_background(image: np.ndarray, window_size: int = 50,
                        *, coarse: bool | None = None,
                        fast_4x: bool = False) -> np.ndarray:
    """
    Estimate background using median filtering.

    Parameters:
    - image: input image
    - window_size: size of median filter window
    - coarse: None = the environment default (on, card 77)

    ``coarse=True`` (card 77, 2026-11-19): the median filter runs on a
    2x2-blockmean grid with half the window and interpolates back — the
    background is low-frequency by construction.  Measured on a 3840x2160
    luminance: 28.1 s -> 2.6 s (11x) with 98.9 % of detections within
    1.5 px and a 0.1 % star-count difference (925 vs 924 at 5 sigma — the
    flipped stars are all threshold-marginal).  Kill switch:
    ``ASTROSTACK_BG_COARSE=0`` runs the exact full-resolution filter.
    NaN semantics follow the exact filter (scipy's rank filter sorts NaN
    last, so a single NaN does not poison an odd-sized median window; a
    NaN-majority region poisons both paths) — callers should pre-fill
    finite values for a clean map (the production consumers all do).
    """
    if coarse is None:
        import os

        coarse = os.environ.get(
            "ASTROSTACK_BG_COARSE", "1").strip() not in {"0", "off", "false"}
    image = np.asarray(image)
    if not coarse or min(image.shape) < 64:
        return median_filter(image, size=window_size)
    height, width = image.shape[:2]
    # Opt-in 4x4 + OpenCV medianBlur(k=5) path (used by make_star_mask on 2K-4K
    # images; keeps quality-gate thresholds exact on the default 2x2 path).
    if (
        fast_4x
        and min(height, width) >= 512
        and window_size >= 15
        and np.isfinite(image).all()
    ):
        try:
            import cv2 as _cv2

            h4, w4 = (height // 4) * 4, (width // 4) * 4
            small4 = (
                image[:h4, :w4]
                .astype(np.float32, copy=False)
                .reshape(h4 // 4, 4, w4 // 4, 4)
                .mean(axis=(1, 3))
            )
            k4 = max(3, (int(window_size) // 4) | 1)
            if k4 <= 5:
                bg4 = _cv2.medianBlur(small4, int(k4))
            else:
                bg4 = median_filter(small4, size=max(3, int(window_size) // 4))
            background = _cv2.resize(
                bg4, (width, height), interpolation=_cv2.INTER_LINEAR
            )
            if image.dtype.kind == "f":
                return background.astype(image.dtype, copy=False)
            return background.astype(np.float32, copy=False)
        except Exception:
            pass
    h2, w2 = height // 2 * 2, width // 2 * 2
    small = image[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
    bg_small = _coarse_median_filter(small, max(3, window_size // 2))
    background = zoom(bg_small, 2.0, order=1, mode="nearest")
    if background.shape[0] < height or background.shape[1] < width:
        background = np.pad(
            background,
            ((0, max(0, height - background.shape[0])),
             (0, max(0, width - background.shape[1]))),
            mode="edge",
        )
    background = background[:height, :width]
    if image.dtype.kind == "f":
        return background.astype(image.dtype, copy=False)
    return background.astype(np.float32, copy=False)


def detect_stars_log(image: np.ndarray, sigma: float = 2.0,
                     threshold: float = 3.0, min_separation: int = 5,
                     max_stars: Optional[int] = None,
                     *, xp=None, fast_bg: bool = False) -> List[StarDetection]:
    """
    Detect stars using Laplacian of Gaussian (LoG).

    Parameters:
    - image: input image
    - sigma: standard deviation of Gaussian kernel
    - threshold: detection threshold in units of background standard deviation
    - min_separation: minimum pixel separation between detected stars
    - max_stars: maximum number of stars to return (brightest first)
    - xp: array module — ``None``/numpy (the reference) or cupy.  Card
      114: THIS is the one detection definition for both quality
      scorers (doctrine rule 3: a math core is xp-compatible), so the
      GPU quality path cannot drift from the CPU's.  The background
      estimate runs on the host for BOTH (its ``zoom(order=1)`` coarse
      path has no device equivalent, and the frame is small) — parity
      by construction there, transfers at the boundary.

    Returns:
    - list of StarDetection objects
    """
    if xp is None:
        xp = np

    # Estimate background (host code for both modules — see the docstring)
    host_image = image if xp is np else xp.asnumpy(image)
    bg_kwargs = {"fast_4x": True} if fast_bg else {}
    background = estimate_background(host_image,
                                     window_size=int(sigma * 5) * 2 + 1,
                                     **bg_kwargs)
    background_std = float(np.std(host_image - background))
    if xp is not np:
        background = xp.asarray(background)
        image = xp.asarray(image)

    # Subtract background
    image_sub = image - background

    # Compute Laplacian of Gaussian
    # LoG = -d²G/dr² where G is Gaussian
    if xp is np:
        from scipy.ndimage import gaussian_filter as _gauss
        from scipy.ndimage import laplace as _laplace
    else:
        from cupyx.scipy.ndimage import gaussian_filter as _gauss
        from cupyx.scipy.ndimage import laplace as _laplace
    gaussian = _gauss(image_sub, sigma=sigma)
    log = -_laplace(gaussian)

    # Threshold relative to LoG statistics (not image-sub statistics):
    # the LoG response is much smaller than the raw image residuals, so
    # using background_std here would miss every real detection.
    log_median = xp.median(log)
    log_std = xp.median(xp.abs(log - log_median)) / 0.6744897501960817
    if log_std <= 0:
        # Uniform background (MAD == 0): fall back to the image noise floor so a
        # synthetic flat field with a star still registers.
        log_std = max(float(xp.std(log)), 1e-6)
    detection_threshold = log_median + threshold * log_std
    detected = log > detection_threshold

    # Find connected components and their vectorised statistics
    if xp is np:
        from scipy.ndimage import label
    else:
        from cupyx.scipy.ndimage import label

    labeled, num_features = label(detected)
    num_features = int(num_features)

    if num_features == 0:
        return []

    h, w = log.shape
    flat_labels = labeled.ravel()
    weights = log.ravel()
    size = num_features + 1

    if xp is np:
        nz = np.nonzero(flat_labels)[0]
        nz_labels = flat_labels[nz]
        nz_w = weights[nz]
        counts = np.bincount(nz_labels, minlength=size)[1:]
        sum_w = np.bincount(nz_labels, weights=nz_w, minlength=size)[1:]
        nz_y, nz_x = np.divmod(nz, w)
        sum_wy = np.bincount(nz_labels, weights=nz_w * nz_y, minlength=size)[1:]
        sum_wx = np.bincount(nz_labels, weights=nz_w * nz_x, minlength=size)[1:]
    else:
        counts = xp.bincount(flat_labels, minlength=size)[1:]
        sum_w = xp.bincount(flat_labels, weights=weights, minlength=size)[1:]
        pixel_idx = xp.arange(flat_labels.size, dtype=xp.float64)
        sum_wy = xp.bincount(flat_labels, weights=weights * (pixel_idx // w),
                             minlength=size)[1:]
        sum_wx = xp.bincount(flat_labels, weights=weights * (pixel_idx % w),
                             minlength=size)[1:]

    # Back to host for the small star list (both paths: identical code)
    if xp is not np:
        counts = xp.asnumpy(counts)
        sum_w = xp.asnumpy(sum_w)
        sum_wx = xp.asnumpy(sum_wx)
        sum_wy = xp.asnumpy(sum_wy)
        host_image = xp.asnumpy(image)
        background = xp.asnumpy(background)

    valid = (counts > 0) & (sum_w != 0)
    safe_w = np.where(sum_w == 0, 1.0, sum_w)
    y_com = sum_wy / safe_w
    x_com = sum_wx / safe_w

    y_int = np.clip(np.rint(y_com).astype(np.int64), 0, h - 1)
    x_int = np.clip(np.rint(x_com).astype(np.int64), 0, w - 1)
    brightness_arr = host_image[y_int, x_int]
    bg_arr = background[y_int, x_int]
    if background_std > 0:
        snr_arr = (brightness_arr - bg_arr) / background_std
    else:
        snr_arr = np.zeros(num_features)

    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return []
    # Stable descending brightness sort matching list.sort(reverse=True) tie order.
    order = valid_idx[np.argsort(-brightness_arr[valid_idx], kind="mergesort")]
    sep2 = float(min_separation) * float(min_separation)
    kept_indices: list[int] = []
    if sep2 <= 0.0:
        kept_indices = [int(i) for i in (order[:max_stars] if max_stars is not None else order)]
    else:
        cell_size = float(min_separation)
        inv_cell = 1.0 / cell_size
        grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
        x_list = x_com.tolist()
        y_list = y_com.tolist()
        for idx_np in order:
            idx = int(idx_np)
            sx = float(x_list[idx])
            sy = float(y_list[idx])
            gx = int(sx * inv_cell)
            gy = int(sy * inv_cell)
            too_close = False
            for nx in (gx - 1, gx, gx + 1):
                for ny in (gy - 1, gy, gy + 1):
                    bucket = grid.get((nx, ny))
                    if bucket is None:
                        continue
                    for kx, ky in bucket:
                        dx = sx - kx
                        dy = sy - ky
                        if dx * dx + dy * dy < sep2:
                            too_close = True
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if not too_close:
                kept_indices.append(idx)
                grid.setdefault((gx, gy), []).append((sx, sy))
                if max_stars is not None and len(kept_indices) >= max_stars:
                    break

    return [
        StarDetection(
            float(x_com[i]), float(y_com[i]),
            float(brightness_arr[i]), float(bg_arr[i]), float(snr_arr[i]),
        )
        for i in kept_indices
    ]



def refine_centroid(image: np.ndarray, x: float, y: float,
                    window_size: int = 15) -> Tuple[float, float]:
    """
    Refine a star centroid to sub-pixel accuracy — THE shared definition
    (card 116: Design B, the user's decision).

    Intensity-weighted centroid polish inside a ``window_size`` window
    (two rounds; the background is the window's P25 and the weights are
    the clipped excess).  This replaced scipy's ``minimize(Powell)``
    Gaussian fit, which cost 20 ms per star and was GIL-bound: sharing
    it with the device twin moved the analysis wall 2.3 -> 13.2 s
    (card 115 measured it).  Both quality scorers run THIS function, so
    the fwhm they report is identical by construction — the parity goal
    of card 111 holds at zero wall cost, and the values shift (on both
    paths together) from the historical 3.7727 to this polish's reading.

    Parameters:
    - image: input image
    - x, y: initial centroid estimate (pixels)
    - window_size: size of window around centroid for refinement

    Returns:
    - refined (x, y) centroid
    """
    h, w = image.shape
    win = max(2, window_size // 2)
    xi = int(round(x))
    yi = int(round(y))
    x0, x1 = max(0, xi - win), min(w, xi + win + 1)
    y0, y1 = max(0, yi - win), min(h, yi + win + 1)
    patch = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
    if patch.size < 9:
        return x, y
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy = x, y
    for _ in range(2):
        bg = float(np.percentile(patch, 25))
        weights = np.clip(patch - bg, 0.0, None)
        total = weights.sum()
        if total <= 0:
            return cx, cy
        cx = float((weights * xx).sum() / total)
        cy = float((weights * yy).sum() / total)
    return cx, cy



def detect_stars_matched(image: np.ndarray, *, sigma_psf: float = 2.0,
                         threshold_sigma: float = 4.5,
                         min_separation: Optional[int] = None,
                         max_stars: Optional[int] = None,
                         border: int = 3,
                         xp=None) -> List[StarDetection]:
    """
    Matched-filter star detection (AP-19 path 2, card 138).

    The optimal linear detector for a point source of known PSF ``k`` is
    the normalised cross-correlation with that PSF (the matched filter):

        S(x) = ((I - B) ⋆ k)(x) / (sigma_n * ||k||_2),   sum(k) = 1

    with the flux-conserving normalisation (sum k = 1), the robust noise
    ``sigma_n = 1.4826·MAD(I - B)`` over the finite samples (the same
    finite-sample statistic the beauty metrics use) and ``||k||_2 =
    sqrt(sum(k^2))`` taken from the ACTUAL filter kernel (the delta
    impulse formula below — no analytic approximation).

    Unlike the LoG (which matches the second derivative of the profile
    and responds to curvature) the matched filter integrates the whole
    source flux: at a fixed false-positive rate it recovers fainter
    stars — the near-threshold population card 61 §6b measured as the
    n_stars deficit (a ~2 % peak deficit amplified ~4× into missing
    stars in dense fields).

    Two structural choices (card 138 §2):
    - for a Gaussian PSF the matched filter IS a Gaussian smoothing with
      the same sigma (the kernel is its own reflection), so the cost is
      one ``gaussian_filter`` pass;
    - the detection is by LOCAL MAXIMA (``maximum_filter``), not
      connected components — components merge close stars in dense
      fields and silently lose them.

    ``threshold_sigma`` is the S (SNR) threshold; the default 4.5 is
    measured against the LoG's noise-only false-positive rate (card 138
    §4/§5).  The centroid start is the S-weighted 3x3 centre; the width
    is NOT measured here — callers run the shared ``refine_centroid``
    (Design B, card 116), so the FWHM definition is untouched.
    """
    if xp is None:
        xp = np
    if not np.isfinite(sigma_psf) or sigma_psf <= 0:
        raise ValueError(f"sigma_psf must be finite and > 0, got {sigma_psf!r}.")
    if min_separation is None:
        min_separation = max(1, int(round(1.5 * sigma_psf)))
    if min_separation < 1:
        raise ValueError(f"min_separation must be >= 1, got {min_separation!r}.")

    host_image = image if xp is np else xp.asnumpy(image)
    background = estimate_background(host_image,
                                     window_size=int(sigma_psf * 5) * 2 + 1)
    residual = np.asarray(host_image - background, dtype=np.float64)
    finite = residual[np.isfinite(residual)]
    if finite.size == 0:
        return []
    med = float(np.median(finite))
    sigma_n = 1.4826 * float(np.median(np.abs(finite - med)))
    if not np.isfinite(sigma_n) or sigma_n <= 0:
        return []

    # The flux-conserving matched kernel and its L2 norm: the Gaussian
    # with sum 1 over the same radius the filter uses (truncate 4 sigma,
    # scipy's default), so `gaussian_filter` below is exactly the
    # correlation with this kernel and `norm` is its true norm.
    radius = max(1, int(round(4.0 * sigma_psf)))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-(yy.astype(np.float64) ** 2
                      + xx.astype(np.float64) ** 2) / (2.0 * sigma_psf ** 2))
    kernel /= kernel.sum()
    norm = float(np.sqrt((kernel * kernel).sum()))
    if not np.isfinite(norm) or norm <= 0:
        return []

    if xp is np:
        from scipy.ndimage import gaussian_filter, maximum_filter
    else:
        from cupyx.scipy.ndimage import gaussian_filter, maximum_filter

    filtered = gaussian_filter(np.where(np.isfinite(residual), residual, 0.0),
                               sigma_psf, mode="nearest", truncate=4.0)
    resp = filtered / (sigma_n * norm)

    sep = int(min_separation)
    peaks = ((resp >= maximum_filter(resp, size=sep, mode="nearest"))
             & (resp > float(threshold_sigma)))
    peaks[:border] = False
    peaks[-border:] = False
    peaks[:, :border] = False
    peaks[:, -border:] = False
    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        return []

    height, width = resp.shape
    stars: List[StarDetection] = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1 = max(y - 1, 0), min(y + 2, height)
        x0, x1 = max(x - 1, 0), min(x + 2, width)
        w = resp[y0:y1, x0:x1]
        wsum = float(w.sum())
        if not np.isfinite(wsum) or wsum <= 0:
            continue
        cy = float((w * np.arange(y0, y1)[:, None]).sum() / wsum)
        cx = float((w * np.arange(x0, x1)[None, :]).sum() / wsum)
        yi = int(np.clip(np.rint(cy), 0, height - 1))
        xi = int(np.clip(np.rint(cx), 0, width - 1))
        brightness = float(host_image[yi, xi])
        bg = float(background[yi, xi])
        stars.append(StarDetection(
            cx, cy, brightness, bg, (brightness - bg) / sigma_n))

    stars.sort(key=lambda s: s.brightness, reverse=True)

    # the same brightest-first separation rule the LoG path applies
    filtered_stars: List[StarDetection] = []
    sep2 = float(min_separation * min_separation)
    for star in stars:
        too_close = False
        for kept in filtered_stars:
            dx = star.x - kept.x
            dy = star.y - kept.y
            if dx * dx + dy * dy < sep2:
                too_close = True
                break
        if not too_close:
            filtered_stars.append(star)
            if max_stars is not None and len(filtered_stars) >= max_stars:
                break
    return filtered_stars


def detect_and_refine_stars(image: np.ndarray, sigma: float = 2.0,
                           threshold: float = 3.0, min_separation: int = 5,
                           max_stars: Optional[int] = None,
                           refine: bool = True,
                           *, method: str = "log", xp=None,
                           count_out: Optional[List[int]] = None,
                           candidates_out: Optional[List[StarDetection]] = None,
                           fast_bg: bool = False) -> List[StarDetection]:
    """
    Detect stars and optionally refine centroids.

    ``method`` (card 138): ``"log"`` (the default — unchanged until the
    F48 matrix gate passes) or ``"matched"`` (AP-19 path 2: the
    SNR-optimal matched filter, whose ``threshold`` is read as the S
    (SNR) threshold in the same units the LoG's threshold uses its
    response sigma).

    When ``refine`` is True and ``max_stars`` is set, detection is first run
    without a cap and the brightest ``max_stars`` candidates are refined;
    this bounds the per-star Powell fit cost.  If ``count_out`` is supplied,
    the separation-filtered pre-truncation star count is recorded as
    ``count_out[:] = [total_count]`` so callers (e.g. ``pilot.regime`` crowding)
    still observe true field density even when FWHM sampling caps ``max_stars``.

    Card 115: THIS is the one detection+refine definition for BOTH
    quality scorers (the doctrine's rule 3).  ``xp`` reaches the
    detection (card 114's device twin); the refine is
    :func:`refine_centroid` — scipy's Powell Gaussian fit — on the host
    image for both paths, so the star lists (and therefore the fwhm the
    shared estimator reads from them) are identical by construction.
    """
    rs_q = _rust_star_detect()
    if rs_q is not None and method == "log" and xp is None and not fast_bg:
        arr = np.asarray(image)
        if arr.ndim == 2 and np.isfinite(arr).all():
            coarse = os.environ.get("ASTROSTACK_BG_COARSE", "1").strip() not in {
                "0", "off", "false",
            }
            if arr.dtype == np.float32:
                res = rs_q.detect_and_refine_stars(
                    arr,
                    sigma=float(sigma),
                    threshold=float(threshold),
                    min_separation=max(0, int(min_separation)),
                    max_stars=None if max_stars is None else int(max_stars),
                    refine=bool(refine),
                    coarse=bool(coarse),
                )
            else:
                arr64 = arr if arr.dtype == np.float64 else np.asarray(arr, dtype=np.float64)
                res = rs_q.detect_and_refine_stars_f64(
                    arr64,
                    sigma=float(sigma),
                    threshold=float(threshold),
                    min_separation=max(0, int(min_separation)),
                    max_stars=None if max_stars is None else int(max_stars),
                    refine=bool(refine),
                    coarse=bool(coarse),
                )
            if count_out is not None:
                count_out[:] = [int(res["total_count"])]
            if candidates_out is not None:
                candidates_out[:] = [
                    StarDetection(float(x), float(y), float(b), float(bg), float(s))
                    for x, y, b, bg, s in res["candidates_out"]
                ]
            return [
                StarDetection(float(x), float(y), float(b), float(bg), float(s))
                for x, y, b, bg, s in res["stars"]
            ]

    if (refine or count_out is not None) and max_stars is not None:
        all_candidates = _detect_stars(image, sigma, threshold, min_separation,
                                       max_stars=None, method=method, xp=xp,
                                       fast_bg=fast_bg)
        total_count = len(all_candidates)
        candidates = all_candidates[:max_stars]
    else:
        candidates = _detect_stars(image, sigma, threshold, min_separation,
                                  max_stars=max_stars, method=method, xp=xp,
                                  fast_bg=fast_bg)
        total_count = len(candidates)
    if count_out is not None:
        count_out[:] = [int(total_count)]
    if candidates_out is not None:
        candidates_out[:] = list(all_candidates[:120]) if (refine or count_out is not None) and max_stars is not None else list(candidates[:120])

    if refine:
        # The Powell fit runs on the HOST float64 values for BOTH paths
        # (card 115): scipy's optimizer converges differently on float32
        # windows — one star's centroid moved 0.18 px and the median fwhm
        # 3.77 -> 4.58 when the device path fed its float32 array.
        if xp is None:
            host_image = np.asarray(image, dtype=np.float64)
        else:
            host_image = xp.asnumpy(image).astype(np.float64)
        for star in candidates:
            refined_x, refined_y = refine_centroid(host_image, star.x, star.y,
                                                    window_size=15)
            star.x = refined_x
            star.y = refined_y

    return candidates


def _detect_stars(image, sigma, threshold, min_separation, *, max_stars,
                  method, xp, fast_bg: bool = False):
    """The detection dispatch (card 138): one place routes the method."""
    if method == "log":
        return detect_stars_log(image, sigma, threshold, min_separation,
                                max_stars=max_stars, xp=xp, fast_bg=fast_bg)
    if method == "matched":
        return detect_stars_matched(
            image, sigma_psf=sigma, threshold_sigma=threshold,
            min_separation=min_separation, max_stars=max_stars, xp=xp)
    raise ValueError(f"Unknown detection method: {method!r}.")


def extract_star_image(image: np.ndarray, x: float, y: float, 
                      size: int = 32) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Extract a square region around a star centroid.
    
    Parameters:
    - image: input image
    - x, y: centroid coordinates
    - size: size of square region (should be even)
    
    Returns:
    - (star_image, center_in_image) where center_in_image is the centroid position
      relative to the extracted region
    """
    h, w = image.shape
    half_size = size // 2

    y_min = int(round(y)) - half_size
    x_min = int(round(x)) - half_size
    # Shift the window fully inside the image; padding with edge values would
    # fabricate a flat shoulder and corrupt FWHM/eccentricity near borders.
    y_min = min(max(y_min, 0), max(h - size, 0))
    x_min = min(max(x_min, 0), max(w - size, 0))
    y_max = y_min + size
    x_max = x_min + size

    star_image = image[y_min:y_max, x_min:x_max]

    # Center position in extracted image
    center_x = x - x_min
    center_y = y - y_min

    return star_image, (center_x, center_y)
